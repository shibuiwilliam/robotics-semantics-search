"""Public client of the ER agent attempt runner (ADR-0023 addendum A-18, A-20, A-21).

One attempt = the whole scripted controller of a task's scenario, run from ``t = 0`` with the four
knobs the model chose (everything else, including control noise, waypoint jitter and the
disturbance, is fixed by the scene and its seed), then four frames of ``third_person_cam`` at
320 x 240 at the stored times nearest to ``0, T/3, 2T/3, T``. An attempt is a pure function of
``(scene specification, knobs)``.

Process rules (A-18 rule 1, ADR-0007), which are the reason this module exists:

* This module and everything it imports leave ``mujoco`` and ``glfw`` out of ``sys.modules`` (a unit
  test checks it in a subprocess). The physics rollout and the render run in a **spawned**
  ``multiprocessing.Process`` per attempt (``sim._pass2.shards.run_shards``: spawn, a deadline, the
  parent kills and joins leftovers, one GL context on the worker's main thread). Never ``fork``,
  never a thread, never the loop process.
* **Sealed outcomes** (rule 2): the worker writes the physics outcome to
  ``agent_sealed/<attempt_key>.json`` and nothing in this module can read it: the client imports
  neither ``storage.agent_store`` (the module that can open a sealed file) nor anything derived
  from an outcome, and its return value (:class:`AttemptResult`) has no outcome field. The
  experiment harness reads it after ``finish`` through ``storage.agent_store.SealedOutcomeVault``.

The returned :class:`AttemptResult` is what ``agentic.base.AttemptObservation`` holds (frames and
``attempt_key``); the harness adapter converts :class:`AttemptFrame` to ``providers.base.ERFrame``
(``sim`` never imports ``providers`` or ``agentic``, contracts C2) and wraps
:class:`AttemptRunError` into ``AttemptInfrastructureError``.

``SpawnedAttemptRunner.render_initial`` renders the initial frame ``I0`` of a scene (before any
motion, no rollout, no sealed outcome) in a spawned worker as well, stored per scene.

Frames of an attempt are cached in the lake by ``attempt_key``: the same knobs on the same scene
(two arms, a re-run) reuse one physics result and spawn nothing.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from robosearch.schemas.er import RunAttemptArgs
from robosearch.sim._attempt.entry import attempt_entry
from robosearch.sim._attempt.frames_io import (
    FramesIOError,
    StoredFrames,
    frames_committed,
    read_attempt_frames,
)
from robosearch.sim._attempt.spec import (
    ATTEMPT_CAMERA,
    ATTEMPT_FRAME_COUNT,
    ATTEMPT_HEIGHT,
    ATTEMPT_TASK_TYPES,
    ATTEMPT_WIDTH,
    KNOB_ORDER,
    AttemptInputError,
    AttemptPayload,
    AttemptScene,
    attempt_key,
    draw_scene,
    initial_frame_key,
    rgb_sha256,
)
from robosearch.sim._pass2.shards import ShardJob, ShardReport, ShardStatus, ShardTarget, run_shards
from robosearch.sim.er_keyframes import decode_png_rgb8
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists

__all__ = [
    "ATTEMPT_CAMERA",
    "ATTEMPT_FRAME_COUNT",
    "ATTEMPT_HEIGHT",
    "ATTEMPT_TASK_TYPES",
    "ATTEMPT_WIDTH",
    "AttemptFrame",
    "AttemptInputError",
    "AttemptResult",
    "AttemptRunError",
    "AttemptScene",
    "SpawnedAttemptRunner",
    "TaskLike",
    "attempt_key_for",
    "draw_scene",
    "initial_frame_key_for",
    "load_attempt_frames",
]

DEFAULT_DEADLINE_SEC: Final[float] = 600.0
"""Wall-clock limit of one worker (scene build, 10 s of physics, four renders); the parent kills
and joins it when exceeded (ADR-0007)."""

_ABS_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w:/.~-])/[^\s'\"`<>|)\]},;:]+")


class AttemptRunError(RuntimeError):
    """The attempt worker failed (crash, deadline, unreadable result): an infrastructure failure,
    not a model failure (the harness re-runs the pair once). Never raised for bad arguments."""


class TaskLike(Protocol):
    """What the runner needs of a task: ``agentic.base.AgentTask`` satisfies it structurally."""

    @property
    def scene(self) -> Mapping[str, JsonValue]: ...

    @property
    def params_sha256(self) -> str: ...


@dataclass(frozen=True, slots=True, eq=False)
class AttemptFrame:
    """One rendered frame: ``image`` ``(H, W, 3)`` uint8 RGB (read-only copy), the stored time
    ``t_sec`` (invariant 2), the camera and the label ``A<k>F<j>``."""

    image: NDArray[np.uint8]  # shape: (H, W, 3), RGB
    t_sec: float
    camera: str
    label: str

    def __post_init__(self) -> None:
        frozen = np.array(self.image, dtype=np.uint8, copy=True)
        frozen.setflags(write=False)
        object.__setattr__(self, "image", frozen)

    @property
    def image_sha256(self) -> str:
        """Pixel digest, equal to ``providers.base.ERFrame.image_sha256`` of the same pixels."""
        return rgb_sha256(self.image)


@dataclass(frozen=True, slots=True, eq=False)
class AttemptResult:
    """What an attempt shows the model: the labelled frames and the attempt key. **No outcome.**

    ``cached`` is ``True`` when the frames came from the lake without spawning a worker.
    """

    frames: tuple[AttemptFrame, ...]
    attempt_key: str
    cached: bool = False

    @property
    def frame_times_sec(self) -> tuple[float, ...]:
        return tuple(f.t_sec for f in self.frames)

    @property
    def frame_sha256s(self) -> tuple[str, ...]:
        return tuple(f.image_sha256 for f in self.frames)


def _scrub(text: str) -> str:
    return _ABS_PATH.sub("<path>", text)[:400]


def _knobs(args: RunAttemptArgs) -> tuple[float, float, float, float]:
    values = tuple(float(getattr(args, name)) for name in KNOB_ORDER)
    return (values[0], values[1], values[2], values[3])


def _scene_of(task: TaskLike) -> AttemptScene:
    try:
        scene = AttemptScene.model_validate(dict(task.scene))
    except ValueError as exc:
        raise AttemptInputError(f"invalid scene: {type(exc).__name__}") from None
    if scene.params_sha256() != task.params_sha256:
        raise AttemptInputError("params_sha256 is not the digest of the scene specification")
    return scene


def _validated(args: RunAttemptArgs) -> RunAttemptArgs:
    """``args`` re-validated against the schema bounds (a ``model_construct`` bypass is caught)."""
    try:
        return RunAttemptArgs.model_validate(args.model_dump())
    except ValueError as exc:
        raise AttemptInputError(f"invalid knobs: {type(exc).__name__}") from None


def attempt_key_for(task: TaskLike, args: RunAttemptArgs | None) -> str:
    """The key of ``(task scene, knobs)``; ``args=None`` names the reference run (scene knobs).

    Pure: no process, no file access.
    """
    scene = _scene_of(task)
    return attempt_key(scene.params_sha256(), None if args is None else _validated(args))


def initial_frame_key_for(task: TaskLike) -> str:
    """The key of the initial frame of ``task``'s scene (never equal to an attempt key). Pure."""
    return initial_frame_key(_scene_of(task).params_sha256())


def _frames_of(stored: StoredFrames, attempt_index: int) -> tuple[AttemptFrame, ...]:
    out: list[AttemptFrame] = []
    for j, frame in enumerate(stored.frames):
        try:
            image = decode_png_rgb8(frame.png)
        except ValueError as exc:
            raise AttemptRunError(f"stored frame {j} is unreadable: {_scrub(str(exc))}") from None
        if rgb_sha256(image) != frame.rgb_sha256:
            raise AttemptRunError(f"stored frame {j} does not match its recorded digest")
        out.append(AttemptFrame(image, frame.t_sec, stored.camera, f"A{attempt_index}F{j}"))
    return tuple(out)


def load_attempt_frames(
    lake: LakePaths | str,
    attempt_key_: str,
    *,
    attempt_index: int = 1,
    width: int = ATTEMPT_WIDTH,
    height: int = ATTEMPT_HEIGHT,
    camera: str | None = None,
) -> tuple[AttemptFrame, ...] | None:
    """The stored frames of an attempt (for the audit and the report), ``None`` if not committed.

    The camera is not part of the attempt key: with ``camera`` given, a set rendered by another
    camera is "not committed" (``None``).

    Raises:
        AttemptRunError: the stored set is inconsistent or a frame does not match its digest.
    """
    paths = lake if isinstance(lake, LakePaths) else LakePaths(root=lake)
    try:
        stored = read_attempt_frames(paths, attempt_key_, width, height, camera=camera)
    except FramesIOError as exc:
        raise AttemptRunError(_scrub(str(exc))) from None
    return None if stored is None else _frames_of(stored, attempt_index)


class SpawnedAttemptRunner:
    """Runs attempts in spawned worker processes and returns frames (never an outcome).

    ``lake`` is the lake root (a ``StorageURI`` or ``LakePaths``): the worker writes the sealed
    outcome and the frames under it. Satisfies ``agentic.base.AttemptRunner`` through the harness
    adapter (module docs). Not thread-safe; one attempt at a time (the machine renders one GL
    context per process; the heavy lock is the caller's).

    ``worker_target`` is a test seam (a fake spawn target); the default is the real worker.
    """

    def __init__(
        self,
        lake: LakePaths | str,
        *,
        camera: str = ATTEMPT_CAMERA,
        width: int = ATTEMPT_WIDTH,
        height: int = ATTEMPT_HEIGHT,
        deadline_sec: float = DEFAULT_DEADLINE_SEC,
        worker_target: ShardTarget | None = None,
    ) -> None:
        if deadline_sec <= 0.0:
            raise ValueError("deadline_sec must be > 0")
        if width < 2 or height < 2:
            raise ValueError("width and height must be at least 2")
        self._lake = lake if isinstance(lake, LakePaths) else LakePaths(root=lake)
        self._camera = camera
        self._width = width
        self._height = height
        self._deadline_sec = deadline_sec
        self._target: ShardTarget = attempt_entry if worker_target is None else worker_target

    # ------------------------------------------------------------------------------ the attempt
    def run(self, task: TaskLike, args: RunAttemptArgs, *, attempt_index: int = 1) -> AttemptResult:
        """Run one attempt of ``task`` with ``args``; frames are labelled ``A<attempt_index>F<j>``.

        A committed attempt of the same key (same scene, same knobs) is read from the lake and no
        process is spawned.

        Raises:
            AttemptInputError: the scene or the knobs are invalid (nothing ran).
            AttemptRunError: the worker crashed, hit the deadline or left no frames.
        """
        scene = _scene_of(task)
        checked = _validated(args)
        key = attempt_key(scene.params_sha256(), checked)
        cached = self._cached(key, attempt_index)
        if cached is not None:
            return cached
        self._spawn("attempt", scene, _knobs(checked), key)
        stored = self._read(key)
        if stored is None:
            raise AttemptRunError("the worker finished but left no committed frames")
        return AttemptResult(_frames_of(stored, attempt_index), key, cached=False)

    def run_reference(self, task: TaskLike) -> str:
        """Arm S: the scene's own scripted controller (its own knobs), physics only, no render.

        Writes the sealed outcome of the reference run and returns its key
        (``attempt_key_for(task, None)``); the harness reveals it through the vault. A sealed
        outcome that already exists is reused.

        Raises:
            AttemptInputError, AttemptRunError: as :meth:`run`.
        """
        scene = _scene_of(task)
        key = attempt_key(scene.params_sha256(), None)
        if exists(self._lake.agent_sealed(key)):
            return key
        self._spawn("reference", scene, None, key)
        if not exists(self._lake.agent_sealed(key)):
            raise AttemptRunError("the worker finished but left no sealed outcome")
        return key

    def render_initial(self, task: TaskLike) -> AttemptFrame:
        """The initial frame ``I0`` of ``task``'s scene: the home-keyframe state, ``mj_forward``,
        one render of the attempt camera at the attempt size, at its stored time ``t = 0.0``.

        It is byte-identical to frame ``F0`` of any attempt of the same scene (both render row 0).
        No rollout runs and no sealed outcome is written. The frame is stored under the scene's
        own key (``initial_frame_key_for``) and reused when committed: nothing is spawned then.
        The label is ``I0``.

        Raises:
            AttemptInputError: the scene is invalid (nothing ran).
            AttemptRunError: the worker crashed, hit the deadline or left no frame.
        """
        scene = _scene_of(task)
        key = initial_frame_key(scene.params_sha256())
        stored = self._read_initial(key) if self._initial_committed(key) else None
        if stored is None:
            self._spawn("initial", scene, None, key)
            stored = self._read_initial(key)
        if stored is None or len(stored.frames) != 1:
            raise AttemptRunError("the worker finished but left no committed initial frame")
        (frame,) = stored.frames
        try:
            image = decode_png_rgb8(frame.png)
        except ValueError as exc:
            raise AttemptRunError(
                f"stored initial frame is unreadable: {_scrub(str(exc))}"
            ) from None
        if rgb_sha256(image) != frame.rgb_sha256:
            raise AttemptRunError("stored initial frame does not match its recorded digest")
        return AttemptFrame(image, frame.t_sec, stored.camera, "I0")

    # -------------------------------------------------------------------------------- internals
    def _initial_committed(self, key: str) -> bool:
        return frames_committed(
            self._lake, key, self._width, self._height, initial=True, camera=self._camera
        )

    def _read_initial(self, key: str) -> StoredFrames | None:
        try:
            return read_attempt_frames(
                self._lake, key, self._width, self._height, initial=True, camera=self._camera
            )
        except FramesIOError as exc:
            raise AttemptRunError(_scrub(str(exc))) from None

    def _read(self, key: str) -> StoredFrames | None:
        try:
            return read_attempt_frames(
                self._lake, key, self._width, self._height, camera=self._camera
            )
        except FramesIOError as exc:
            raise AttemptRunError(_scrub(str(exc))) from None

    def _cached(self, key: str, attempt_index: int) -> AttemptResult | None:
        # presence checks only: the sealed file is never opened here
        if not exists(self._lake.agent_sealed(key)):
            return None
        if not frames_committed(self._lake, key, self._width, self._height, camera=self._camera):
            return None
        stored = self._read(key)
        if stored is None:
            return None
        return AttemptResult(_frames_of(stored, attempt_index), key, cached=True)

    def _spawn(
        self,
        mode: Literal["attempt", "reference", "initial"],
        scene: AttemptScene,
        knobs: tuple[float, float, float, float] | None,
        key: str,
    ) -> None:
        payload = AttemptPayload(
            mode=mode,
            lake_root=str(self._lake.root),
            scene_json=scene.canonical_json(),
            knobs=knobs,
            attempt_key=key,
            camera=self._camera,
            width=self._width,
            height=self._height,
            parent_pid=os.getpid(),
        )
        invalid: list[str] = []

        def on_message(_shard_id: str, message: object) -> None:
            if not isinstance(message, tuple):
                return
            parts = cast("tuple[Any, ...]", message)
            if len(parts) == 3 and parts[0] == "invalid":
                invalid.append(str(parts[2]))

        reports: list[ShardReport] = run_shards(
            [
                ShardJob(
                    f"{'initial' if mode == 'initial' else 'attempt'}-{key[:16]}",
                    payload,
                    self._deadline_sec,
                )
            ],
            self._target,
            max_workers=1,
            on_message=on_message,
        )
        if invalid:
            raise AttemptInputError(_scrub(invalid[0]))
        report = reports[0]
        if report.status is not ShardStatus.OK:
            detail = _scrub(report.error or "no detail")
            raise AttemptRunError(f"attempt worker {report.status.value}: {detail}")
