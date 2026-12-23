"""Scene specification, attempt key and wire payload of an ER agent attempt (no ``mujoco``).

An attempt is a pure function of ``(scene specification, knobs)`` (ADR-0023 A-21):

* :class:`AttemptScene` is the scene specification: a row of the Phase 6 scenario sampler
  (``configs/sim/scenarios/<task_type>.yaml``) plus the episode seed that fixes everything the
  knobs do not: control noise, waypoint jitter, the disturbance and the layout of the scene.
* :func:`attempt_key` = ``sha256(canonical({params_sha256, knobs}))``: it depends on the scene and
  the knobs only, never on an outcome, so it can be shown to the model.
* :class:`AttemptPayload` is the picklable message of the spawned worker.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Final, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictInt,
    StrictStr,
    field_validator,
)

from robosearch.schemas.er import RunAttemptArgs, canonical_json_bytes
from robosearch.sim.robot_descriptor import repo_root
from robosearch.sim.sampler import CategoricalParam, SamplerSpec, load_sampler_spec, sample

__all__ = [
    "ATTEMPT_CAMERA",
    "ATTEMPT_FRAME_COUNT",
    "ATTEMPT_HEIGHT",
    "ATTEMPT_TASK_TYPES",
    "ATTEMPT_WIDTH",
    "KNOB_ORDER",
    "SCENE_SCHEMA",
    "AttemptInputError",
    "AttemptPayload",
    "AttemptScene",
    "attempt_key",
    "draw_scene",
    "frame_targets",
    "initial_frame_key",
    "rgb_sha256",
]

SCENE_SCHEMA: Final = "er-attempt-scene-v1"
ATTEMPT_CAMERA: Final[str] = "third_person_cam"
ATTEMPT_WIDTH: Final[int] = 320
ATTEMPT_HEIGHT: Final[int] = 240
ATTEMPT_FRAME_COUNT: Final[int] = 4
"""Frames per attempt: the stored times nearest to ``0, T/3, 2T/3, T`` (A-21)."""

ATTEMPT_TASK_TYPES: Final[tuple[str, ...]] = (
    "bin_place",
    "cluttered_pick",
    "lift_and_hold_with_disturbance",
    "pick_and_place",
    "push_slide",
    "shelf_place",
    "stack",
)
"""The seven scenarios of the Phase 6 corpora in name order (the quota order of A-21)."""

KNOB_ORDER: Final[tuple[str, ...]] = (
    "grasp_strength",
    "approach_speed_mps",
    "lift_speed_mps",
    "ik_gain_per_sec",
)
"""The four knobs of ``RunAttemptArgs`` and ``ControllerParams``, in the wire order."""


class AttemptInputError(ValueError):
    """The scene specification or the knobs of an attempt are invalid (a caller mistake, not an
    infrastructure failure): nothing was run."""


_SCENARIO_DIR: Final[Path] = Path("configs") / "sim" / "scenarios"
_REQUIRED_PARAMS: Final[tuple[str, ...]] = ("robot_model", "task_type", "target_object")

_Value = Annotated[StrictInt | FiniteFloat | StrictStr, Field(union_mode="left_to_right")]


class AttemptScene(BaseModel):
    """The scene specification of a task instance: a scenario sampler row and its episode seed.

    ``params`` is exactly the row ``sim.pass1_physics`` would run (``robot_model``, ``task_type``,
    ``target_object``, the material and style coordinates, ``ctrl_noise_std``, ...); the worker
    resolves it with the scenario library of this checkout and builds the scene as Pass 1 does.
    JSON key of ``scene_schema``: ``schema``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    scene_schema: Literal["er-attempt-scene-v1"] = Field(default=SCENE_SCHEMA, alias="schema")
    episode_seed: int = Field(ge=0, lt=2**63)
    params: dict[str, _Value]

    @field_validator("params")
    @classmethod
    def _identity_present(cls, value: dict[str, _Value]) -> dict[str, _Value]:
        for key in _REQUIRED_PARAMS:
            if not isinstance(value.get(key), str):
                raise ValueError(f"params must hold the string {key!r}")
        if value["task_type"] not in ATTEMPT_TASK_TYPES:
            raise ValueError(f"task_type must be one of {ATTEMPT_TASK_TYPES}")
        return value

    @property
    def robot_model(self) -> str:
        return str(self.params["robot_model"])

    @property
    def task_type(self) -> str:
        return str(self.params["task_type"])

    @property
    def target_shape(self) -> str:
        return str(self.params["target_object"])

    def to_json_object(self) -> dict[str, object]:
        """The scene as a JSON object (what ``AgentTask.scene`` holds)."""
        return self.model_dump(mode="json", by_alias=True)

    def canonical_json(self) -> str:
        return canonical_json_bytes(self.to_json_object()).decode("utf-8")

    def params_sha256(self) -> str:
        """Identity of the scene: sha256 of the canonical JSON of the whole specification."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def sampled_params_sha256(self) -> str:
        """sha256 of the canonical JSON of the sampler row alone (the ``sampled_params`` of a
        corpus episode's ``ground_truth.json``), for the fresh-scene check against a corpus."""
        return hashlib.sha256(canonical_json_bytes(dict(self.params))).hexdigest()


def attempt_key(params_sha256: str, args: RunAttemptArgs | None) -> str:
    """``sha256(canonical({params_sha256, knobs}))``; ``args=None`` names the reference run, which
    uses the scene's own knobs (arm S). Depends on nothing else, in particular on no outcome."""
    knobs = None if args is None else {name: float(getattr(args, name)) for name in KNOB_ORDER}
    body = canonical_json_bytes({"knobs": knobs, "params_sha256": params_sha256})
    return hashlib.sha256(body).hexdigest()


INITIAL_FRAME_KIND: Final[str] = "er-initial-frame-v1"


def initial_frame_key(params_sha256: str) -> str:
    """Key of the initial frame of a scene: ``sha256(canonical({kind, params_sha256}))``.

    The preimage carries ``kind`` and no ``knobs``, so it never equals an :func:`attempt_key`; the
    frames also live under ``agent_initial/`` (``LakePaths.agent_initial_frames``).
    """
    body = canonical_json_bytes({"kind": INITIAL_FRAME_KIND, "params_sha256": params_sha256})
    return hashlib.sha256(body).hexdigest()


def rgb_sha256(image: NDArray[np.uint8]) -> str:  # shape: (H, W, 3), RGB
    """Digest of decoded pixels: ``sha256(b"RGB" || H || W || bytes)``, the formula of
    ``ERFrame.image_sha256`` (a test compares them)."""
    arr = np.ascontiguousarray(image, dtype=np.uint8)
    height, width = int(arr.shape[0]), int(arr.shape[1])
    digest = hashlib.sha256()
    digest.update(b"RGB")
    digest.update(height.to_bytes(4, "big"))
    digest.update(width.to_bytes(4, "big"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def frame_targets(duration_sec: float) -> tuple[float, ...]:
    """The four target times ``0, T/3, 2T/3, T`` of an attempt of duration ``T``."""
    if not math.isfinite(duration_sec) or duration_sec < 0.0:
        raise ValueError(f"duration must be finite and >= 0, got {duration_sec}")
    return tuple(duration_sec * k / 3.0 for k in range(ATTEMPT_FRAME_COUNT))


def _scenario_sampler(task_type: str, robot_model: str) -> SamplerSpec:
    if task_type not in ATTEMPT_TASK_TYPES:
        raise ValueError(f"unknown task_type {task_type!r}; expected one of {ATTEMPT_TASK_TYPES}")
    spec = load_sampler_spec(repo_root() / _SCENARIO_DIR / f"{task_type}.yaml")
    param = spec.params.get("robot_model")
    if not isinstance(param, CategoricalParam) or robot_model not in param.choices:
        raise ValueError(f"{task_type} cannot be sampled for robot {robot_model!r}")
    params = dict(spec.params)
    params["robot_model"] = CategoricalParam(kind="categorical", choices=(robot_model,))
    return SamplerSpec(description=spec.description, params=params)


def draw_scene(task_type: str, robot_model: str, rng: np.random.Generator) -> AttemptScene:
    """One fresh scene of ``task_type`` for ``robot_model``, drawn from ``rng`` (invariant 9).

    The row comes from the scenario's own sampler spec (the Phase 6 sampler, one Sobol point
    scrambled by ``rng``) and its episode seed is the sampler's child seed. Pure given the state
    of ``rng``; imports no ``mujoco``. The harness draws with
    ``np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, i)))`` (A-21).
    """
    drawn = sample(_scenario_sampler(task_type, robot_model), 1, rng)[0]
    return AttemptScene.model_validate(
        {"episode_seed": drawn.episode_seed, "params": dict(drawn.params)}
    )


@dataclass(frozen=True)
class AttemptPayload:
    """Everything the spawned worker needs (picklable; no parent state is assumed).

    ``mode`` is ``attempt`` (physics, four frames, sealed outcome), ``reference`` (arm S: physics
    with the scene's own knobs, sealed outcome, no render) or ``initial`` (the initial state of the
    scene, one frame at ``t = 0``, no rollout and no sealed outcome; ``attempt_key`` then holds the
    :func:`initial_frame_key`). ``knobs`` is the four values in :data:`KNOB_ORDER` for ``attempt``
    and ``None`` otherwise.
    """

    mode: Literal["attempt", "reference", "initial"]
    lake_root: str
    scene_json: str
    knobs: tuple[float, float, float, float] | None
    attempt_key: str
    camera: str
    width: int
    height: int
    parent_pid: int
