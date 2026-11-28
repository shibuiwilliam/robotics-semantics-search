"""Pass 2: replay stored physics and render RGB / depth / segmentation (CLAUDE.md 4.2 Pass 2).

L2 (``sim``): imports ``schemas``, ``settings``, ``storage`` and ``sim`` siblings only; MuJoCo
only through :func:`robosearch.sim.import_mujoco` (invariant 4).

Per episode (:func:`render_episode`, runs on a worker's main thread)::

    read model.xml + telemetry.zarr (time, qpos, qvel, act, ctrl, mocap)
    plan_frames: frame k -> nearest stored step to k / fps (searchsorted on ``time``)
    with mujoco.Renderer(...):                      # one fresh MjModel + Renderer per episode
        per frame:   assign qpos/qvel/act/ctrl/(mocap) and data.time = time[idx]
        per camera:  mj_forward -> update_scene -> render rgb, depth, segmentation
    <cam>.mp4, <cam>_depth.zarr, <cam>_seg.zarr   atomically published
    frame_timestamps_sec/<cam> = time[idx]        exact stored values, float64

Invariants. 2: ``time`` is the sync key (no 500 Hz <-> 30 fps integer arithmetic; the persisted
timestamps are the stored values, checked by ``write_frame_timestamps``). 5: ``mj_forward`` runs
before **every** ``update_scene`` (once per frame *and camera*; it is cheap next to a render).
10: the ``Renderer`` lives in a ``with`` block on the main thread of a dedicated worker process;
:func:`render_episode` refuses to run on any other thread. 3/9: nothing is buffered from mjData
views and nothing is random.

Stored encodings (documented here because the storage layer is encoding-agnostic):

* depth: float metres -> ``uint16`` millimetres via ``depth_m_to_mm``; background pixels (the far
  plane, or any pixel the segmentation pass marks as background) are stored as ``0``. MuJoCo
  reports a limited-accuracy depth buffer on macOS (ARB_clip_control unavailable, ADR-0007: 0.3%
  / ~3.5 mm at 1.17 m).
* segmentation: ``int32`` per pixel = geom id for geom pixels, ``-1`` background, ``-2`` for any
  other object type (MuJoCo returns an ``(id, objtype)`` pair per pixel; only ids of geoms are
  meaningful across the store).

Process model (ADR-0007, :func:`run_pass2`): selection -> shards of at most ``shard_episodes``
episodes -> one spawned ``multiprocessing.Process`` per shard (``_pass2.shards``) with a
deadline; leftovers are killed and joined and their not-yet-started episodes re-queued. The catalog
``rendered=True`` flip happens in the parent only after the worker reported the files complete.
Resumable: episodes already ``rendered`` in the catalog are never re-rendered; per-episode claims
and failed-attempt counts (a poison episode is retired after ``max_attempts``) live in the
``pass2-<run_id>`` run manifest.

Orphan safety (RV-1 A-1, see ``_pass2.shards``): ``SIGTERM`` / ``SIGHUP`` / ``SIGINT`` on the
parent kill and join every worker (``run_pass2``'s ``finally`` then releases the claims and sweeps
the shard temp dirs) and the process exits non-zero; a ``SIGKILL`` of the parent is caught by each
worker's parent-death watchdog thread (monitoring only, never rendering), which ends the worker
and its ffmpeg group within ``PARENT_WATCH_SEC``.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator, model_validator

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.schemas.raw import TIMESTEP_SEC_DEFAULT
from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings, get_settings
from robosearch.sim import import_mujoco
from robosearch.sim._pass2.frames import plan_frames
from robosearch.sim._pass2.shards import (
    ShardJob,
    ShardReport,
    ShardStatus,
    ShardTarget,
    run_shards,
)
from robosearch.sim.episode_ids import check_run_id
from robosearch.sim.mjcf_builder import load_model
from robosearch.sim.pass2_select import (
    DEFAULT_CONFIG_PATH,
    Pass2SelectConfig,
    select_for_render,
)
from robosearch.storage import run_manifest as rm
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import CAMERA_PATTERN, LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.uri import size as uri_size
from robosearch.storage.video_io import DepthWriter, SegWriter, VideoWriter, depth_m_to_mm
from robosearch.storage.zarr_store import (
    open_telemetry,
    sweep_temp_entries,
    write_frame_timestamps,
)

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "DivergedEpisodeError",
    "EpisodeRenderResult",
    "Pass2Config",
    "Pass2RenderConfig",
    "Pass2Summary",
    "load_pass2_config",
    "render_episode",
    "render_shard",
    "run_pass2",
    "split_shards",
]

SEG_BACKGROUND: Final[int] = -1
SEG_OTHER_OBJECT: Final[int] = -2
_FAR_PLANE_TOL: Final[float] = 1e-4  # relative: depth >= far * (1 - tol) is background
_STATE_ARRAYS: Final[tuple[str, ...]] = ("qpos", "qvel", "ctrl", "act")

U8 = NDArray[np.uint8]
F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
I32 = NDArray[np.int32]


class DivergedEpisodeError(RuntimeError):
    """Diverged episode (``failure_mode == divergence`` or non-finite states): never rendered."""


# ------------------------------------------------------------------------------------ config
class Pass2RenderConfig(BaseModel):
    """The ``render:`` section of ``configs/sim/pass2.yaml`` (see the file for the semantics)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fps: float = Field(default=30.0, gt=0.0, allow_inf_nan=False)
    width: int = Field(default=320, ge=2)
    height: int = Field(default=240, ge=2)
    cameras: tuple[str, ...] = ("wrist_cam", "third_person_cam")
    workers: int | None = Field(default=None, ge=1)
    max_workers: int = Field(default=8, ge=1)
    shard_episodes: int = Field(default=40, ge=1)
    shard_deadline_base_sec: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    episode_deadline_sec: float = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    stall_timeout_sec: float | None = Field(default=300.0, gt=0.0, allow_inf_nan=False)
    max_rounds: int = Field(default=3, ge=1)
    write_batch_frames: int = Field(default=8, ge=1)
    catalog_batch_episodes: int = Field(default=8, ge=1)
    menagerie_root: str | None = None

    @field_validator("width", "height")
    @classmethod
    def _even(cls, value: int) -> int:
        if value % 2:
            raise ValueError("width and height must be even (yuv420p)")
        return value

    @model_validator(mode="after")
    def _cameras(self) -> Pass2RenderConfig:
        if not self.cameras or len(set(self.cameras)) != len(self.cameras):
            raise ValueError("cameras must be a non-empty list without duplicates")
        pattern = re.compile(CAMERA_PATTERN)
        for name in self.cameras:
            if not pattern.fullmatch(name):
                raise ValueError(f"camera {name!r} must match {CAMERA_PATTERN}")
        return self


class Pass2Config(BaseModel):
    """Both sections of ``configs/sim/pass2.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selection: Pass2SelectConfig
    render: Pass2RenderConfig = Field(default_factory=Pass2RenderConfig)


def load_pass2_config(path: Path | None = None) -> Pass2Config:
    """Load ``selection:`` + ``render:`` (default ``configs/sim/pass2.yaml``)."""
    source = DEFAULT_CONFIG_PATH if path is None else path
    loaded: object = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict) or "selection" not in loaded:
        raise ValueError(f"{source.name}: missing top-level 'selection' section")
    return Pass2Config.model_validate(loaded)


# --------------------------------------------------------------------------- render one episode
@dataclass(frozen=True)
class EpisodeRenderResult:
    """What one rendered episode produced (picklable; sent from the worker to the parent)."""

    episode_id: str
    n_frames: int
    cameras: tuple[str, ...]
    n_dropped_frames: int
    max_ts_error_sec: float  # max |frame_timestamps_sec[k] - k / fps|
    timestep_sec: float
    mp4_bytes: int
    depth_bytes: int
    seg_bytes: int
    render_sec: float


def _tree_bytes(uri: str) -> int:
    """Bytes of a file, or of every file below a directory (``file://`` stores)."""
    path = local_path_from_uri(uri)
    if path.is_file():
        return uri_size(uri)
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _read_state(uri: str) -> tuple[F64, dict[str, F32], F32 | None, F32 | None, float]:
    """Read the replay arrays (whole arrays; 500 Hz x ~30 dims is a few MB per 10 s)."""
    with open_telemetry(uri) as reader:
        time_sec = np.array(reader.time, dtype=np.float64, copy=True)
        timestep = float(cast("float", reader.attrs.get("timestep_sec", TIMESTEP_SEC_DEFAULT)))
        state: dict[str, F32] = {n: cast("F32", reader.read_array(n)) for n in _STATE_ARRAYS}
        mocap_pos = (
            cast("F32", reader.read_array("mocap_pos")) if reader.has_array("mocap_pos") else None
        )
        mocap_quat = (
            cast("F32", reader.read_array("mocap_quat")) if reader.has_array("mocap_quat") else None
        )
    return time_sec, state, mocap_pos, mocap_quat, timestep


@contextlib.contextmanager
def _scratch_cwd() -> Generator[None]:
    """Run with the system temp dir as cwd (main thread only).

    MuJoCo appends GL warnings (``ARB_clip_control unavailable ...``) to ``MUJOCO_LOG.TXT`` in
    the *current directory*; it cannot be redirected, so renders must not run from the repo root.
    Every path this module uses is an absolute ``file://`` URI, so the cwd is irrelevant to it.
    """
    previous = Path.cwd()
    os.chdir(tempfile.gettempdir())
    try:
        yield
    finally:
        os.chdir(previous)


def render_episode(
    episode_id: str,
    lake_paths: LakePaths,
    cameras: Sequence[str] = ("wrist_cam", "third_person_cam"),
    fps: float = 30.0,
    size: tuple[int, int] = (320, 240),
    *,
    failure_mode: FailureMode | None = None,
    write_batch_frames: int = 8,
    menagerie_root: Path | None = None,
    mujoco_module: Any | None = None,
    model_loader: Callable[[str], Any] | None = None,
) -> EpisodeRenderResult:
    """Replay ``episode_id`` from the lake and write its videos, depth, segmentation, timestamps.

    Args:
        episode_id: ULID of an episode with ``model.xml`` and ``telemetry.zarr`` in the lake.
        lake_paths: lake layout (output URIs come from ``LakePaths.video`` per camera).
        cameras: camera names defined in the stored MJCF (builder: ``wrist_cam``,
            ``third_person_cam``).
        fps: video frame rate; frame ``k`` targets ``k / fps`` seconds.
        size: ``(width, height)``, both even.
        failure_mode: the catalog outcome; ``divergence`` is refused (never rendered).
        write_batch_frames: depth/segmentation frames per Zarr append.
        menagerie_root: checkout resolving ``{{MENAGERIE_ROOT}}`` (default: the submodule).
        mujoco_module / model_loader: test seams (a spy module / a fake model factory).

    Outputs are atomic: nothing is published unless every frame rendered; a failure leaves
    previous outputs untouched. Must run on the main thread (GL contexts are thread-bound; a
    non-main thread aborts the process under GLFW, ADR-0007).

    Raises:
        RuntimeError: called from a non-main thread.
        DivergedEpisodeError: diverged episode or non-finite stored states.
        ValueError: unknown camera, MJCF/telemetry shape mismatch, invalid size, frame 0 outside
            ``timestep / 2`` of a stored step.
    """
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("render_episode must run on the main thread of a render worker process")
    if failure_mode is FailureMode.divergence:
        raise DivergedEpisodeError(
            f"episode {episode_id} diverged; diverged episodes are not rendered"
        )
    width, height = size
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError(f"size must be positive and even, got {size}")
    cams = tuple(cameras)
    if not cams or len(set(cams)) != len(cams):
        raise ValueError("cameras must be non-empty and unique")
    batch = max(1, write_batch_frames)

    telemetry_uri = lake_paths.telemetry_zarr(episode_id)
    time_sec, state, mocap_pos, mocap_quat, timestep = _read_state(telemetry_uri)
    for name, arr in state.items():
        if not bool(np.isfinite(arr).all()):
            raise DivergedEpisodeError(f"episode {episode_id}: non-finite {name} in telemetry")
    plan = plan_frames(time_sec, fps, timestep)

    mj: Any = import_mujoco() if mujoco_module is None else mujoco_module
    xml_text = read_bytes(lake_paths.mjcf(episode_id)).decode("utf-8")
    model: Any = (
        model_loader(xml_text) if model_loader is not None else load_model(xml_text, menagerie_root)
    )
    _check_model(mj, model, episode_id, cams, state, mocap_pos, mocap_quat)
    glob = model.vis.global_
    glob.offwidth = max(int(glob.offwidth), width)
    glob.offheight = max(int(glob.offheight), height)
    far = float(model.vis.map.zfar) * float(model.stat.extent)
    geom_type = int(mj.mjtObj.mjOBJ_GEOM)

    data: Any = mj.MjData(model)
    started = time.perf_counter()
    sweep_temp_entries(lake_paths.episode_dir(episode_id))  # leftovers of a killed worker
    with ExitStack() as stack:
        writers = {
            cam: (
                stack.enter_context(
                    VideoWriter(lake_paths.video(episode_id, cam, "rgb"), width, height, fps)
                ),
                stack.enter_context(
                    DepthWriter(
                        lake_paths.video(episode_id, cam, "depth"), height=height, width=width
                    )
                ),
                stack.enter_context(
                    SegWriter(lake_paths.video(episode_id, cam, "seg"), height=height, width=width)
                ),
            )
            for cam in cams
        }
        depth_buf: dict[str, list[NDArray[np.uint16]]] = {c: [] for c in cams}
        seg_buf: dict[str, list[I32]] = {c: [] for c in cams}
        with _scratch_cwd(), mj.Renderer(model, height=height, width=width) as renderer:
            for k in range(plan.n_frames):
                idx = int(plan.step_index[k])
                _assign_state(
                    data, state, mocap_pos, mocap_quat, idx, float(plan.timestamps_sec[k])
                )
                for cam in cams:
                    video, depth_writer, seg_writer = writers[cam]
                    mj.mj_forward(model, data)  # invariant 5: before every update_scene/render
                    renderer.update_scene(data, camera=cam)
                    rgb = renderer.render()
                    renderer.enable_depth_rendering()
                    depth = renderer.render()
                    renderer.disable_depth_rendering()
                    renderer.enable_segmentation_rendering()
                    seg2 = renderer.render()
                    renderer.disable_segmentation_rendering()

                    ids = _segmentation_ids(np.asarray(cast("NDArray[np.int32]", seg2)), geom_type)
                    video.write(np.ascontiguousarray(rgb, dtype=np.uint8))
                    depth_buf[cam].append(
                        _depth_mm(np.asarray(cast("NDArray[np.float32]", depth)), ids, far)
                    )
                    seg_buf[cam].append(ids)
                    if len(depth_buf[cam]) >= batch:
                        _flush(depth_writer, seg_writer, depth_buf[cam], seg_buf[cam])
        for cam in cams:
            _, depth_writer, seg_writer = writers[cam]
            _flush(depth_writer, seg_writer, depth_buf[cam], seg_buf[cam])
    render_sec = time.perf_counter() - started

    for cam in cams:  # after every file is published; checks the sync SLA again at write time
        write_frame_timestamps(telemetry_uri, cam, plan.timestamps_sec, fps=fps)

    mp4 = sum(_tree_bytes(lake_paths.video(episode_id, c, "rgb")) for c in cams)
    depth_bytes = sum(_tree_bytes(lake_paths.video(episode_id, c, "depth")) for c in cams)
    seg_bytes = sum(_tree_bytes(lake_paths.video(episode_id, c, "seg")) for c in cams)
    return EpisodeRenderResult(
        episode_id=episode_id,
        n_frames=plan.n_frames,
        cameras=cams,
        n_dropped_frames=plan.n_dropped,
        max_ts_error_sec=plan.max_abs_error_sec,
        timestep_sec=timestep,
        mp4_bytes=mp4,
        depth_bytes=depth_bytes,
        seg_bytes=seg_bytes,
        render_sec=render_sec,
    )


def _check_model(
    mj: Any,
    model: Any,
    episode_id: str,
    cams: Sequence[str],
    state: Mapping[str, F32],
    mocap_pos: F32 | None,
    mocap_quat: F32 | None,
) -> None:
    for cam in cams:
        if int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, cam)) < 0:
            raise ValueError(f"episode {episode_id}: camera {cam!r} is not defined in model.xml")
    expected = {"qpos": model.nq, "qvel": model.nv, "ctrl": model.nu, "act": model.na}
    for name, dim in expected.items():
        got = int(state[name].shape[1])
        if got != int(dim):
            raise ValueError(
                f"episode {episode_id}: telemetry {name} has {got} columns but model.xml has "
                f"{int(dim)}; the stored MJCF does not match the telemetry"
            )
    nmocap = int(model.nmocap)
    stored = 0 if mocap_pos is None else int(mocap_pos.shape[1])
    if stored != nmocap or (mocap_quat is not None and int(mocap_quat.shape[1]) != nmocap):
        raise ValueError(
            f"episode {episode_id}: telemetry has {stored} mocap bodies, model.xml has {nmocap}"
        )


def _assign_state(
    data: Any,
    state: Mapping[str, F32],
    mocap_pos: F32 | None,
    mocap_quat: F32 | None,
    idx: int,
    time_sec: float,
) -> None:
    """Copy stored step ``idx`` into ``data`` (``data.time`` = that step's exact stored time)."""
    data.time = time_sec
    data.qpos[:] = state["qpos"][idx]
    data.qvel[:] = state["qvel"][idx]
    if state["ctrl"].shape[1]:
        data.ctrl[:] = state["ctrl"][idx]
    if state["act"].shape[1]:
        data.act[:] = state["act"][idx]
    if mocap_pos is not None and mocap_quat is not None:
        data.mocap_pos[:] = mocap_pos[idx]
        data.mocap_quat[:] = mocap_quat[idx]


def _segmentation_ids(seg2: NDArray[np.integer[Any]], geom_type: int) -> I32:
    """``(H, W, 2)`` (id, objtype) -> ``(H, W)`` int32: geom id, -1 background, -2 other."""
    obj_id = seg2[..., 0]
    obj_type = seg2[..., 1]
    ids = np.where(
        obj_type == geom_type, obj_id, np.where(obj_id < 0, SEG_BACKGROUND, SEG_OTHER_OBJECT)
    )
    return ids.astype(np.int32)


def _depth_mm(depth_m: NDArray[np.floating[Any]], ids: I32, far_m: float) -> NDArray[np.uint16]:
    """Float metres -> uint16 mm with background (far plane / segmentation background) = 0."""
    depth = np.array(depth_m, dtype=np.float32, copy=True)
    background = (ids == SEG_BACKGROUND) | (depth >= np.float32(far_m * (1.0 - _FAR_PLANE_TOL)))
    depth[background] = 0.0
    return depth_m_to_mm(depth)


def _flush(
    depth_writer: DepthWriter,
    seg_writer: SegWriter,
    depth_buf: list[NDArray[np.uint16]],
    seg_buf: list[I32],
) -> None:
    if not depth_buf:
        return
    depth_writer.append(np.stack(depth_buf))
    seg_writer.append(np.stack(seg_buf))
    depth_buf.clear()
    seg_buf.clear()


# ------------------------------------------------------------------------------- worker side
@dataclass(frozen=True)
class _ShardPayload:
    """Everything a spawned worker needs (picklable; no parent state is assumed)."""

    lake_root: str
    episodes: tuple[tuple[str, str | None], ...]  # (episode_id, failure_mode value)
    cameras: tuple[str, ...]
    fps: float
    width: int
    height: int
    write_batch_frames: int
    menagerie_root: str | None
    tmp_dir: str
    parent_pid: int


def render_shard(payload: _ShardPayload, send: Callable[[object], None]) -> None:
    """Worker target: render the shard's episodes one by one, reporting each to the parent.

    Messages: ``("start", id)``, ``("ok", id, EpisodeRenderResult)``, ``("error", id, text)``.
    Runs on the worker process's main thread (spawn); a fresh model and ``Renderer`` per episode.
    """
    tempfile.tempdir = payload.tmp_dir  # ffmpeg scratch dirs land where the parent can sweep them
    paths = LakePaths(root=payload.lake_root)
    root = None if payload.menagerie_root is None else Path(payload.menagerie_root)
    for episode_id, mode in payload.episodes:
        if os.getppid() != payload.parent_pid:  # the parent died: stop instead of orphan-rendering
            return
        send(("start", episode_id))
        try:
            result = render_episode(
                episode_id,
                paths,
                payload.cameras,
                payload.fps,
                (payload.width, payload.height),
                failure_mode=None if mode is None else FailureMode(mode),
                write_batch_frames=payload.write_batch_frames,
                menagerie_root=root,
            )
        except Exception as exc:
            send(("error", episode_id, f"{type(exc).__name__}: {exc}"))
        else:
            send(("ok", episode_id, result))


# ------------------------------------------------------------------------------ parent side
@dataclass(frozen=True)
class Pass2Summary:
    """Outcome of one :func:`run_pass2` call."""

    run_id: str
    selected: int  # episodes chosen to render in this call (after skips)
    rendered: tuple[str, ...]
    skipped_rendered: int  # already rendered in the catalog
    skipped_diverged: int
    skipped_missing: int  # explicit ids that are not in the catalog
    skipped_not_claimable: int  # held by another live run or out of attempts
    failed: Mapping[str, str]
    unprocessed: tuple[str, ...]  # re-queue rounds exhausted
    shard_reports: tuple[ShardReport, ...]
    workers: int
    n_shards: int
    frames: int
    wall_sec: float
    mp4_bytes: int
    depth_bytes: int
    seg_bytes: int
    max_ts_error_sec: float
    results: tuple[EpisodeRenderResult, ...] = field(default=())

    @property
    def killed_shards(self) -> int:
        return sum(1 for r in self.shard_reports if r.killed)

    @property
    def frames_per_sec(self) -> float:
        return self.frames / self.wall_sec if self.wall_sec > 0 else 0.0

    @property
    def episodes_per_sec(self) -> float:
        return len(self.rendered) / self.wall_sec if self.wall_sec > 0 else 0.0

    def bytes_per_episode(self) -> dict[str, float]:
        n = max(1, len(self.rendered))
        return {
            "mp4": self.mp4_bytes / n,
            "depth": self.depth_bytes / n,
            "seg": self.seg_bytes / n,
        }


def split_shards(
    episode_ids: Sequence[str], *, shard_episodes: int, workers: int
) -> list[list[str]]:
    """Distribute ``episode_ids`` round-robin over shards of at most ``shard_episodes`` each.

    ``n_shards = max(ceil(n / shard_episodes), min(workers, n))`` so that a small job still uses
    every worker; round-robin keeps each shard a stratified slice of the (interleaved) order.
    """
    if shard_episodes < 1 or workers < 1:
        raise ValueError("shard_episodes and workers must be >= 1")
    n = len(episode_ids)
    if n == 0:
        return []
    n_shards = max(math.ceil(n / shard_episodes), min(workers, n))
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    for i, episode_id in enumerate(episode_ids):
        shards[i % n_shards].append(episode_id)
    return shards


def _resolve_run_id(settings: Settings, run_id: str) -> str:
    """``latest`` -> the newest run; any other id is validated before a path is built from it."""
    return (
        rm.resolve_run_id(settings.runs_dir, run_id) if run_id == "latest" else check_run_id(run_id)
    )


def _open_manifest(settings: Settings, run_id: str, config: Pass2RenderConfig) -> rm.RunManifest:
    identity: dict[str, JsonValue] = {
        "fps": config.fps,
        "width": config.width,
        "height": config.height,
        "cameras": list(config.cameras),
    }
    run_dir = settings.runs_dir / f"pass2-{run_id}"
    if (run_dir / rm.MANIFEST_NAME).is_file():
        return rm.open_run(run_dir, identity, allow_config_change=True)
    return rm.create_run(settings.runs_dir, "pass2", identity, run_id=f"pass2-{run_id}")


def _workers_for(config: Pass2RenderConfig, settings: Settings) -> int:
    return (
        config.workers if config.workers is not None else min(config.max_workers, settings.workers)
    )


def run_pass2(
    config: Pass2Config,
    *,
    run_id: str,
    settings: Settings | None = None,
    episode_ids: Sequence[str] | None = None,
    max_render: int | None = None,
    shard_target: ShardTarget = render_shard,
) -> Pass2Summary:
    """Select episodes and render them in spawned worker processes (see the module docs).

    Args:
        config: ``selection:`` + ``render:`` sections.
        run_id: the Pass 1 run whose catalog episodes are candidates (``"latest"`` resolves via
            the runs directory). Per-episode Pass 2 state lives in the ``pass2-<run_id>`` manifest.
        settings: defaults to ``get_settings()`` (lake and runs directories).
        episode_ids: render exactly these instead of running the selection (diverged and already
            rendered ones are skipped, unknown ones counted).
        max_render: cap on episodes rendered by this call (selection order is stratified, so
            any prefix is balanced).
        shard_target: worker entry point; a test seam (must be importable by ``spawn``).

    Idempotent and resumable: a second call renders nothing new; killed or failed episodes are
    retried by the next call until the manifest's attempt limit is reached.
    """
    cfg = config.render
    cfg_settings = settings or get_settings()
    resolved = _resolve_run_id(cfg_settings, run_id)
    paths = LakePaths.from_settings(cfg_settings)
    catalog = Catalog(paths)
    episodes = catalog.query_episodes(run_id=resolved)
    by_id = {e.episode_id: e for e in episodes}

    skipped_rendered = skipped_diverged = skipped_missing = 0
    chosen: list[str]
    if episode_ids is None:
        chosen = list(select_for_render(episodes, config.selection).episode_ids)
    else:
        chosen = []
        for eid in dict.fromkeys(episode_ids):
            found = by_id.get(eid) or catalog.get_episode(eid)
            if found is None:
                skipped_missing += 1
                continue
            by_id[eid] = found
            if found.failure_mode is FailureMode.divergence:
                skipped_diverged += 1
            elif found.rendered:
                skipped_rendered += 1
            else:
                chosen.append(eid)
    if max_render is not None:
        chosen = chosen[: max(0, max_render)]

    manifest = _open_manifest(cfg_settings, resolved, cfg)
    workers = _workers_for(cfg, cfg_settings)
    state = _RunState(paths=paths, catalog=catalog, manifest=manifest, by_id=by_id, cfg=cfg)
    started = time.perf_counter()
    n_selected = 0
    n_shards_total = 0
    unprocessed: tuple[str, ...] = ()
    try:
        todo = [e for e in chosen if not by_id[e].rendered]
        skipped_rendered += len(chosen) - len(todo)
        n_selected = len(todo)
        claimable = manifest.pending(todo)
        skipped_not_claimable = len(todo) - len(claimable)
        todo = claimable
        for _round in range(cfg.max_rounds):
            todo = state.claim(todo, cfg)
            if not todo:
                break
            shards = split_shards(todo, shard_episodes=cfg.shard_episodes, workers=workers)
            n_shards_total += len(shards)
            todo = state.run_round(shards, shard_target, workers, cfg_settings)
        unprocessed = tuple(todo)
        state.flush_catalog()
    finally:
        state.flush_catalog()
        state.release_all()
        manifest.close()
    wall = time.perf_counter() - started

    results = tuple(state.results)
    return Pass2Summary(
        run_id=resolved,
        selected=n_selected,
        rendered=tuple(r.episode_id for r in results),
        skipped_rendered=skipped_rendered,
        skipped_diverged=skipped_diverged,
        skipped_missing=skipped_missing,
        skipped_not_claimable=skipped_not_claimable,
        failed=dict(state.failed),
        unprocessed=unprocessed,
        shard_reports=tuple(state.reports),
        workers=workers,
        n_shards=n_shards_total,
        frames=sum(r.n_frames * len(r.cameras) for r in results),
        wall_sec=wall,
        mp4_bytes=sum(r.mp4_bytes for r in results),
        depth_bytes=sum(r.depth_bytes for r in results),
        seg_bytes=sum(r.seg_bytes for r in results),
        max_ts_error_sec=max((r.max_ts_error_sec for r in results), default=0.0),
        results=results,
    )


class _RunState:
    """Mutable bookkeeping of one :func:`run_pass2` call (parent process only)."""

    def __init__(
        self,
        *,
        paths: LakePaths,
        catalog: Catalog,
        manifest: rm.RunManifest,
        by_id: dict[str, EpisodeRecord],
        cfg: Pass2RenderConfig,
    ) -> None:
        self.paths = paths
        self.catalog = catalog
        self.manifest = manifest
        self.by_id = by_id
        self.cfg = cfg
        self.results: list[EpisodeRenderResult] = []
        self.failed: dict[str, str] = {}
        self.reports: list[ShardReport] = []
        self.claimed: set[str] = set()
        self._unflushed: list[EpisodeRenderResult] = []

    # -- claims
    def claim(self, episode_ids: Sequence[str], cfg: Pass2RenderConfig) -> list[str]:
        ttl = cfg.shard_deadline_base_sec + cfg.episode_deadline_sec * cfg.shard_episodes + 120.0
        won = [e for e in episode_ids if self.manifest.claim(e, ttl_sec=ttl)]
        self.claimed.update(won)
        return won

    def release(self, episode_id: str) -> None:
        self.claimed.discard(episode_id)
        self.manifest.release(episode_id)

    def release_all(self) -> None:
        """Give back every claim still held (interrupt / error): no attempt is counted."""
        for episode_id in sorted(self.claimed):
            self.manifest.release(episode_id)
        self.claimed.clear()

    # -- one round of shards
    def run_round(
        self,
        shards: list[list[str]],
        shard_target: ShardTarget,
        workers: int,
        settings: Settings,
    ) -> list[str]:
        cfg = self.cfg
        in_progress: dict[str, str | None] = {}
        reported: dict[str, set[str]] = {}
        sweep: list[Path] = []
        jobs: list[ShardJob] = []
        members: dict[str, list[str]] = {}
        try:
            for i, ids in enumerate(shards):
                shard_id = f"shard-{i:04d}-{ids[0]}"
                tmp = Path(tempfile.mkdtemp(prefix="robosearch-pass2-"))
                sweep.append(tmp)
                in_progress[shard_id] = None
                reported[shard_id] = set()
                members[shard_id] = list(ids)
                payload = _ShardPayload(
                    lake_root=str(self.paths.root),
                    episodes=tuple(
                        (
                            e,
                            None
                            if self.by_id[e].failure_mode is FailureMode.none
                            else self.by_id[e].failure_mode.value,
                        )
                        for e in ids
                    ),
                    cameras=cfg.cameras,
                    fps=cfg.fps,
                    width=cfg.width,
                    height=cfg.height,
                    write_batch_frames=cfg.write_batch_frames,
                    menagerie_root=cfg.menagerie_root,
                    tmp_dir=str(tmp),
                    parent_pid=os.getpid(),
                )
                jobs.append(
                    ShardJob(
                        shard_id,
                        payload,
                        cfg.shard_deadline_base_sec + cfg.episode_deadline_sec * len(ids),
                    )
                )

            def on_message(shard_id: str, message: object) -> None:
                if not isinstance(message, tuple) or not message:
                    return
                kind = cast("tuple[Any, ...]", message)
                if kind[0] == "start":
                    in_progress[shard_id] = str(kind[1])
                elif kind[0] == "ok":
                    result = cast("EpisodeRenderResult", kind[2])
                    reported[shard_id].add(result.episode_id)
                    in_progress[shard_id] = None
                    self._unflushed.append(result)
                    if len(self._unflushed) >= cfg.catalog_batch_episodes:
                        self.flush_catalog()
                elif kind[0] == "error":
                    eid = str(kind[1])
                    reported[shard_id].add(eid)
                    in_progress[shard_id] = None
                    self._fail(eid, str(kind[2]))

            reports = run_shards(
                jobs,
                shard_target,
                max_workers=workers,
                on_message=on_message,
                stall_sec=cfg.stall_timeout_sec,
            )
            self.reports.extend(reports)
            return self._leftovers(reports, members, in_progress, reported)
        finally:
            try:
                self.flush_catalog()
            finally:  # a failing flush must not leak the shard temp dirs (RV-1 N3)
                for tmp in sweep:
                    _rmtree(tmp)

    def _leftovers(
        self,
        reports: Sequence[ShardReport],
        members: Mapping[str, list[str]],
        in_progress: Mapping[str, str | None],
        reported: Mapping[str, set[str]],
    ) -> list[str]:
        """Fail the culprit of every non-OK shard; release and re-queue its unstarted episodes."""
        requeue: list[str] = []
        for rep in reports:
            missing = [e for e in members[rep.shard_id] if e not in reported[rep.shard_id]]
            if not missing:
                continue
            culprit = in_progress[rep.shard_id] or missing[0]
            reason = f"worker {rep.status.value}"
            if rep.status is ShardStatus.OK:
                reason = "worker finished without reporting the episode"
            if rep.error:
                reason = f"{reason}: {rep.error}"
            for eid in missing:
                if eid == culprit:
                    self._fail(eid, reason)
                else:
                    self.release(eid)
                    requeue.append(eid)
        return requeue

    def _fail(self, episode_id: str, error: str) -> None:
        self.failed[episode_id] = error
        self.claimed.discard(episode_id)
        self.manifest.mark_failed(episode_id, error)

    def flush_catalog(self) -> None:
        """Catalog ``rendered=True`` upsert (parent only), then ``done`` in the manifest."""
        if not self._unflushed:
            return
        batch, self._unflushed = self._unflushed, []
        rows = [self.by_id[r.episode_id].model_copy(update={"rendered": True}) for r in batch]
        self.catalog.append_episodes(rows)
        for r, row in zip(batch, rows, strict=True):
            self.by_id[r.episode_id] = row
            self.results.append(r)
            # The catalog (source of truth, invariant 1) now says rendered; the manifest claim is
            # released, not marked done: ``done`` is terminal and would block a deliberate
            # re-render after the flag is reset (e.g. a new resolution).
            self.release(r.episode_id)


def _rmtree(path: Path) -> None:
    with contextlib.suppress(OSError):
        shutil.rmtree(path, ignore_errors=True)
