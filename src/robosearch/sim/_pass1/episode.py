"""One Pass 1 episode: build, step, buffer, score, store (CLAUDE.md 4.2 Pass 1 steps 2-6).

L2 (``sim``). MuJoCo is obtained only through :func:`robosearch.sim.import_mujoco`.

The state is advanced by a :class:`~robosearch.sim.base.PhysicsEngine` (ADR-0018):
``config.physics_backend`` selects the reference (CPU MuJoCo, ``sim._engine.reference``) or MJX
(``sim.pass1_mjx``). Everything else -- controller, outcome monitor, buffers, canonical recorder,
divergence checks, stability score, storage -- is this one shared code path reading the engine's
host view. A non-reference episode carries its
:class:`~robosearch.schemas.physics.PhysicsProvenance` in ``controller_params``,
``ground_truth.json`` and the Zarr root attributes, and no episode is ever overwritten by
another backend (:class:`PhysicsBackendConflictError`).

:func:`run_episode` is a pure function of ``(job, config)``: the scene is built from the sampled
parameters (``build_scene`` -> ``load_model``), the controller is reset from
``np.random.default_rng(job.seed)``, and the production loop below is the single permitted
Python loop over 500 Hz steps (CLAUDE.md 9.1)::

    row 0 : engine.reset(home keyframe) -> StepBuffers.store (copies) -> canonical.record
    row k : controller.control -> engine.step -> StepBuffers.store (copies) -> canonical.record
            -> divergence checks

Row 0 is the INITIAL state (``time[0] == 0.0``, ``qvel == 0``), recorded before any controller
or ``mj_step`` call, so every array has ``T = n_steps + 1`` rows and Pass 2 can place video
frame 0 within ``timestep / 2`` of ``t = 0`` (CLAUDE.md 1.3 sync SLA). Row ``k >= 1`` is the
state after physics step ``k``. The derived ``mjData`` arrays of row 0 (``qacc``,
``actuator_force``, ``sensordata``, contacts, ``cvel``) come from ``mj_forward`` of the initial
state, not from an ``mj_step``; ``ctrl`` is the keyframe's. The canonical recorder's one-step lag
(see ``sim.canonical``) therefore makes row 1's contact / velocity channels describe the same
state as row 0. The layout is versioned (:data:`PASS1_LAYOUT_VERSION`).

Buffers are preallocated and filled by slice assignment (``buf[i] = data.qpos`` copies); nothing
ever keeps a view of ``mjData`` (invariant 3).

Divergence (``failure_mode = divergence``, ``task_success = False``) is declared when, after a
step, any of these holds, and the PARTIAL episode (``T`` = steps taken + 1) is stored:

* ``nan`` / ``penetration``: :func:`robosearch.sim.controllers.diverged` -- NaN in ``qpos`` /
  ``qvel`` or contact penetration deeper than ``config.max_penetration_m``;
* ``engine_reset``: MuJoCo's own reaction to NaN / huge values is to ``mj_resetData`` the state
  (time restarts at ``dt``), logging ``mjWARN_BADQPOS/BADQVEL/BADQACC``. ``diverged`` cannot see
  that (the reset state is finite), so the loop also checks those warning counters and that
  ``data.time`` still increases. A reset row at ``i > 0`` is *not* stored (it would break the
  strictly increasing ``time``); at ``i == 0`` the row is valid (``time == dt``) and is kept.
  (``i`` indexes the physics steps; row ``i + 1`` of the buffers.) An engine without a reset
  (MJX) raises the same counters by a host rule, so the episode ends the same way and the same
  rows are kept.

``ground_truth.json`` is written LAST (after ``model.xml`` and ``telemetry.zarr``) and embeds the
episode record (minus ``mjcf_uri``, rebuilt from the lake paths so the file is relocatable): its
presence is the per-episode commit marker, which is what lets a resumed run recover finished
episodes without re-simulating (:func:`load_committed`).

Scenario corpora (ADR-0021 D-2 to D-6; ``Pass1Config.is_scenario_corpus``). The scenario context
(specs and library) is loaded once per process and corpus (:func:`scenario_context`; the object
library's ``shape_volume_m3`` is the single volume source of the mass resolution). Per episode:
``ScenarioContext.resolve(job.params)`` -> ``plan_layout`` (layout stream of the episode seed) ->
``build_scene(..., layout=...)``; the controllers, the outcome monitor and the canonical recorder
get the layout's descriptor (``scenario_descriptor``) and its part bodies (``OTHER_OBJECT``).
``place_direction_rad`` follows the pick-and-place side rule: it is the world angle for a target
starting at ``y >= 0`` and is mirrored (``-angle``) for a target starting at ``y < 0``. A
scenario episode adds the D-4 keys (``ResolvedScenario.controller_params()`` plus
``place_height_m`` for bin, shelf and stack) to ``controller_params`` and a top-level ``scenario``
block (resolved parameters and the layout) to ``ground_truth.json``. A legacy corpus takes exactly
the pre-Phase-6 path (no scenario key anywhere).

ER-planned episodes (ADR-0023 A-22, :mod:`robosearch.sim._pass1.er_plan`). A job whose plan
resolves (from ``config.er_plan`` through the lake's ``.plan.json`` records, or handed with the job
for a replay) runs the ``er_planned`` controller: ``er_plan`` and ``er_plan_sha256`` are merged into
the controller parameters, the digest is recomputed and a mismatch refused
(``ERPlanDigestMismatchError``) before the scene is built or any state is stepped, and the stored
``controller_id`` is ``er_planned``. A job without plan keeps the unchanged scripted path, whose
``controller_params`` are byte-identical to the pre-Phase-7 dump. The episode directory of a slot
may already hold the derived ``er`` and ``er_frames`` entries (Pass 0, the plan stage); Pass 1
treats it as "not done" and publishes its own files next to them.

Only a missing object (``FileNotFoundError``) or unusable content (torn JSON, another run) means
"not committed". Every other storage error propagates and fails the shard: reading it as "not
committed" would delete a finished episode's commit markers and simulate it again. Presence is
therefore established by reading (``read_bytes`` / ``size``), never by ``exists``, which answers
``False`` for some errors (a local ``PermissionError`` among them).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast, get_args

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue, ValidationError

from robosearch.schemas.episode import EpisodeRecord, FailureMode, platform_token
from robosearch.schemas.physics import (
    PHYSICS_BACKEND_KEY,
    PhysicsBackend,
    PhysicsProvenance,
    physics_provenance_of,
)
from robosearch.schemas.uri import is_local, local_path_from_uri
from robosearch.sim import _engine, import_mujoco
from robosearch.sim._mjcf.params import RUNTIME_PARAM_KEYS
from robosearch.sim._mjcf.scenario_parts import (
    ScenarioLayout,
    load_object_library,
    plan_layout,
    scenario_descriptor,
    shape_volume_m3,
)
from robosearch.sim._pass1.config import (
    PASS1_LAYOUT_VERSION,
    Pass1Config,
    controller_configs_sha256,
)
from robosearch.sim._pass1.er_plan import JobPlan, resolve_job_plan
from robosearch.sim._pass1.stability import StabilityBreakdown, stability_breakdown, total_energy_j
from robosearch.sim.base import EpisodeEngine, PhysicsEngine
from robosearch.sim.canonical import CanonicalRecorder
from robosearch.sim.controllers import (
    Controller,
    ControllerParams,
    Outcome,
    diverged,
    make_controller,
)
from robosearch.sim.controllers.tasks import SceneTask, load_task_library
from robosearch.sim.mjcf_builder import BuiltScene, SceneParams, build_scene, load_model
from robosearch.sim.robot_descriptor import (
    ObjectShape,
    RobotDescriptor,
    load_robot_descriptor,
)
from robosearch.sim.sampler import ParamValue
from robosearch.sim.scenario import (
    SCENARIO_SHAPES,
    ResolvedScenario,
    ScenarioContext,
    load_scenario_context,
    load_scenario_library,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import ZARR_MARKER, join, read_bytes, size, write_bytes
from robosearch.storage.zarr_store import EpisodeArrays, sweep_temp_entries, write_episode

__all__ = [
    "GROUND_TRUTH_SCHEMA",
    "ControllerFactory",
    "EpisodeJob",
    "EpisodeResult",
    "JobScene",
    "NoAcceptedPlanError",
    "PhysicsBackendConflictError",
    "ScenarioEpisode",
    "StepBuffers",
    "committed_backend",
    "compile_job_scene",
    "load_committed",
    "plan_episode_layout",
    "refuse_other_backend",
    "run_episode",
    "scenario_context",
]

mj: Any = import_mujoco()

GROUND_TRUTH_SCHEMA: Final[str] = "robosearch-ground-truth-v1"

type ControllerFactory = Callable[[str, str, Mapping[str, object]], Controller]
"""``(robot_model, task_type, sampled params) -> Controller``; default ``make_controller``."""
type F32 = NDArray[np.float32]
type F64 = NDArray[np.float64]

_ENGINE_WARNINGS: Final[tuple[str, ...]] = ("mjWARN_BADQPOS", "mjWARN_BADQVEL", "mjWARN_BADQACC")
_BUFFERED_FIELDS: Final[tuple[str, ...]] = (
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
)


# ------------------------------------------------------------------------------- data types
@dataclass(frozen=True)
class EpisodeJob:
    """One episode to run: its index in the corpus, identity and sampled parameters."""

    index: int
    episode_id: str
    seed: int  # sampler child seed (Episode.random_seed)
    params: dict[str, ParamValue]
    # ER-planned replay (ADR-0023 A-22): the stored ``controller_params["er_plan"]`` and its
    # digest, handed back to re-run a stored episode without the lake's plan record
    er_plan: dict[str, JsonValue] | None = None
    er_plan_sha256: str | None = None


@dataclass(frozen=True)
class EpisodeResult:
    """What a worker returns for one episode (the parent appends ``record`` to the catalog)."""

    record: EpisodeRecord
    telemetry_bytes: int
    recovered: bool  # True: read back from a committed ground_truth.json, not simulated


# ------------------------------------------------------------------------------ the buffers
class StepBuffers:
    """Preallocated per-row arrays; :meth:`store` copies the live ``mjData`` fields (inv. 3)."""

    def __init__(
        self,
        *,
        n_rows: int,
        nq: int,
        nv: int,
        nu: int,
        na: int,
        nsensordata: int,
        nmocap: int,
    ) -> None:
        self.time: F64 = np.zeros(n_rows, dtype=np.float64)
        self.qpos: F32 = np.zeros((n_rows, nq), dtype=np.float32)
        self.qvel: F32 = np.zeros((n_rows, nv), dtype=np.float32)
        self.qacc: F32 = np.zeros((n_rows, nv), dtype=np.float32)
        self.ctrl: F32 = np.zeros((n_rows, nu), dtype=np.float32)
        self.act: F32 = np.zeros((n_rows, na), dtype=np.float32)
        self.actuator_force: F32 = np.zeros((n_rows, nu), dtype=np.float32)
        self.sensordata: F32 = np.zeros((n_rows, nsensordata), dtype=np.float32)
        self.solver_niter: NDArray[np.int32] = np.zeros(n_rows, dtype=np.int32)
        self.mocap_pos: F32 | None = None
        self.mocap_quat: F32 | None = None
        if nmocap > 0:
            self.mocap_pos = np.zeros((n_rows, nmocap, 3), dtype=np.float32)
            self.mocap_quat = np.zeros((n_rows, nmocap, 4), dtype=np.float32)

    def store(self, i: int, data: Any) -> None:
        """Copy row ``i``'s state out of ``data`` (slice assignment copies; no view is kept)."""
        self.time[i] = data.time
        self.qpos[i] = data.qpos
        self.qvel[i] = data.qvel
        self.qacc[i] = data.qacc
        self.ctrl[i] = data.ctrl
        self.act[i] = data.act
        self.actuator_force[i] = data.actuator_force
        self.sensordata[i] = data.sensordata
        islands = max(1, int(data.nisland))
        self.solver_niter[i] = int(np.max(data.solver_niter[:islands]))
        if self.mocap_pos is not None and self.mocap_quat is not None:
            self.mocap_pos[i] = data.mocap_pos
            self.mocap_quat[i] = data.mocap_quat


# ---------------------------------------------------------------------------- the step loop
@dataclass(frozen=True)
class _LoopResult:
    steps: int  # physics steps taken; rows recorded = steps + 1 (row 0 = initial state)
    diverged: bool
    reason: str | None  # "engine_reset" | "nan" | "penetration" | None


def _engine_reset(data: Any, warning_ids: tuple[int, ...], previous_time: float) -> bool:
    """MuJoCo reset the state after NaN / huge values (see the module docstring)."""
    if not float(data.time) > previous_time:
        return True
    return any(int(data.warning[w].number) > 0 for w in warning_ids)


def _divergence_reason(data: Any, engine_reset: bool) -> str:
    if engine_reset:
        return "engine_reset"
    finite = bool(np.isfinite(np.asarray(data.qpos)).all() and np.isfinite(data.qvel).all())
    return "penetration" if finite else "nan"


def _step_loop(
    model: Any,
    episode: EpisodeEngine,
    desc: RobotDescriptor,
    controller: Controller,
    rng: np.random.Generator,
    n_steps: int,
    buffers: StepBuffers,
    recorder: CanonicalRecorder,
    max_penetration_m: float,
) -> _LoopResult:
    """The production loop: the sole permitted Python loop over 500 Hz samples."""
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe))
    episode.reset(key if key >= 0 else None)
    data = episode.view  # the same object for the whole episode
    buffers.store(0, data)  # row 0: the initial state (time 0.0), before any control / step
    recorder.record(data)
    controller.reset(model, data, rng)

    warning_ids = tuple(int(getattr(mj.mjtWarning, name)) for name in _ENGINE_WARNINGS)
    previous_time = 0.0
    steps = 0
    for i in range(n_steps):
        controller.control(model, data)
        episode.step()
        reset = _engine_reset(data, warning_ids, previous_time)
        if reset and i > 0:
            return _LoopResult(steps, True, "engine_reset")
        buffers.store(i + 1, data)
        recorder.record(data)
        steps = i + 1
        previous_time = float(data.time)
        if reset or diverged(data, max_penetration_m):
            return _LoopResult(steps, True, _divergence_reason(data, reset))
    return _LoopResult(steps, False, None)


# --------------------------------------------------------------------------- scene assembly
def _split_params(params: Mapping[str, ParamValue]) -> tuple[ControllerParams, SceneParams]:
    """Controller and scene parameters of a sampler row (the object shape follows the target)."""
    if "object_shape" in params:
        raise ValueError("object_shape is derived from target_object; remove it from the DR spec")
    controller = ControllerParams.from_sampled(params)
    ignore = RUNTIME_PARAM_KEYS | set(ControllerParams.model_fields)
    scene = SceneParams.from_sampled(
        {**params, "object_shape": controller.target_object}, ignore=ignore
    )
    return controller, scene


def _apply_servo_scales(
    model: Any, desc: RobotDescriptor, kp_scale: float, kd_scale: float
) -> None:
    """Arm servo gain / damping scales (runtime; the builder does not bake them into the XML)."""
    for name in desc.arm_actuators:
        a = int(model.actuator(name).id)
        model.actuator_gainprm[a, 0] *= kp_scale
        model.actuator_biasprm[a, 1] *= kp_scale
        model.actuator_biasprm[a, 2] *= kd_scale


def _scale(params: Mapping[str, ParamValue], key: str) -> float:
    value = params.get(key, 1.0)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def _with_plan(
    params: Mapping[str, ParamValue], plan_params: Mapping[str, object]
) -> Mapping[str, object]:
    """``params`` plus the plan keys; ``params`` itself (unchanged) when there is no plan."""
    return {**params, **plan_params} if plan_params else params


def _json_safe(value: object) -> JsonValue:
    """Deep copy of ``value`` as strict JSON: tuples -> lists, non-finite floats -> ``None``."""
    if isinstance(value, np.generic):
        return _json_safe(cast("object", value.item()))
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, Mapping):
        mapping = cast("Mapping[object, object]", value)
        items = {str(k): _json_safe(v) for k, v in mapping.items()}
        return dict(sorted(items.items()))
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in cast("Sequence[object]", value)]
    raise ValueError(f"not JSON serializable: {type(value).__name__}")


def _dir_bytes(uri: str) -> int:
    """Total size of the files below ``uri`` (local lakes only; 0 for other schemes)."""
    if not is_local(uri):
        return 0
    root = local_path_from_uri(uri)
    return sum(
        os.path.getsize(os.path.join(base, name))
        for base, _dirs, names in os.walk(root)
        for name in names
    )


def _canonical_json(value: object) -> bytes:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("utf-8")


# ------------------------------------------------------------------------------- the episode
def _ground_truth(
    *,
    job: EpisodeJob,
    run_id: str,
    record: EpisodeRecord,
    built: BuiltScene,
    outcome_metrics: Mapping[str, float],
    loop: _LoopResult,
    stability: StabilityBreakdown,
    n_steps: int,  # physics steps taken (rows = n_steps + 1)
    controller_params: dict[str, JsonValue],
    provenance: PhysicsProvenance | None,
    scenario: ScenarioEpisode | None = None,
) -> dict[str, JsonValue]:
    episode = record.model_dump(mode="json")
    episode.pop("mjcf_uri")  # rebuilt from the lake layout: keeps the file relocatable
    extra: dict[str, JsonValue] = (
        {} if provenance is None else {PHYSICS_BACKEND_KEY: provenance.to_json()}
    )
    if scenario is not None:  # ADR-0021 D-3: the one extra top-level key of a scenario episode
        extra["scenario"] = _json_safe(scenario.ground_truth_block())
    return {
        **extra,
        "schema": GROUND_TRUTH_SCHEMA,
        "pass1_layout_version": PASS1_LAYOUT_VERSION,
        "episode_id": job.episode_id,
        "run_id": run_id,
        "outcome": _json_safe(
            {
                "task_success": record.task_success,
                "failure_mode": record.failure_mode.value,
                "metrics": dict(outcome_metrics),
                "diverged": loop.diverged,
                "divergence_reason": loop.reason,
                "n_steps": n_steps,
                "n_rows": n_steps + 1,
            }
        ),
        "controller": _json_safe(
            {
                "controller_id": record.controller_id,
                "config_sha256": controller_params.get("controller_configs_sha256"),
                "params": controller_params,
            }
        ),
        "sensor_layout": _json_safe([s.model_dump(mode="json") for s in built.sensor_layout]),
        "applied_params": _json_safe(built.applied.model_dump(mode="json")),
        "sampled_params": _json_safe(job.params),
        "stability": _json_safe(stability.as_json()),
        "episode": _json_safe(episode),
    }


# ------------------------------------------------------------------------- the job's scene
@dataclass(frozen=True)
class ScenarioEpisode:
    """The scenario side of one episode (ADR-0021): resolution, layout and their records."""

    resolved: ResolvedScenario
    layout: ScenarioLayout
    place_direction_world_rad: float | None  # after the side rule (module docstring)

    def scene_task(self) -> SceneTask:
        """Scene facts for the controller (thresholds from ``tasks.yaml``)."""
        return SceneTask.from_layout(
            self.layout,
            load_task_library(),
            push_direction_rad=self.resolved.push_direction_rad,
            push_distance_m=self.resolved.push_distance_m,
        )

    def controller_params(self) -> dict[str, JsonValue]:
        """The D-4 ``controller_params`` keys (``place_height_m`` from the layout)."""
        out = self.resolved.controller_params()
        if self.layout.place_height_m is not None:
            out["place_height_m"] = float(self.layout.place_height_m)
        return out

    def ground_truth_block(self) -> dict[str, object]:
        """The ``scenario`` block of ``ground_truth.json`` (D-3)."""
        return {
            "resolved": self.resolved.model_dump(mode="json", exclude={"params"}),
            "place_direction_world_rad": self.place_direction_world_rad,
            "layout": self.layout.model_dump(mode="json"),
        }


@dataclass(frozen=True)
class JobScene:
    """The compiled scene of one job, exactly as the episode simulates it.

    ``desc`` is the robot descriptor the controller, the monitor and the recorder use (for a
    scenario episode the in-memory one whose ``objects`` holds exactly the layout's target).
    """

    controller_params: ControllerParams
    scene_params: SceneParams
    kp_scale: float
    kd_scale: float
    built: BuiltScene
    desc: RobotDescriptor
    model: Any  # compiled mujoco.MjModel with the runtime servo scales applied
    scenario: ScenarioEpisode | None = None


_SCENARIO_CONTEXTS: dict[str, ScenarioContext] = {}


def scenario_context(config: Pass1Config) -> ScenarioContext:
    """The scenario context of a scenario corpus, loaded once per process and config.

    ``load_scenario_context`` validates the specs; its library is replaced by one whose shape
    volumes come from the object library (``shape_volume_m3``, the single volume source).

    Raises:
        ValueError: a legacy config or an invalid scenario spec / library.
    """
    key = config.model_dump_json()
    ctx = _SCENARIO_CONTEXTS.get(key)
    if ctx is None:
        base = load_scenario_context(config)
        volumes = {s: shape_volume_m3(_shape(s)) for s in SCENARIO_SHAPES}
        library = load_scenario_library(shape_volumes_m3=volumes)
        ctx = base.model_copy(update={"library": library})
        _SCENARIO_CONTEXTS.clear()  # one corpus per worker process
        _SCENARIO_CONTEXTS[key] = ctx
    return ctx


def _shape(name: str) -> ObjectShape:
    if name not in get_args(ObjectShape.__value__):
        raise ValueError(f"unknown object shape {name!r}")
    return cast("ObjectShape", name)


def plan_episode_layout(resolved: ResolvedScenario, episode_seed: int) -> ScenarioEpisode:
    """The layout of one resolved scenario episode (pure; see the module docstring).

    Raises:
        LayoutError: the parameters admit no layout (scenario specs are tuned so that this
            never happens over their ranges; ``tests/unit/sim/test_scenario_episode.py``).
    """
    shape = _shape(resolved.target_object)
    direction = resolved.place_direction_rad
    if direction is not None:
        slot = load_object_library().shapes[shape].slot
        start_y = load_robot_descriptor(resolved.robot_model).objects[slot].home_pos_m[1]
        if start_y < 0.0:
            direction = -direction
    layout = plan_layout(
        resolved.robot_model,
        target_shape=shape,
        episode_seed=episode_seed,
        place_target=resolved.place_target,
        place_offset_m=resolved.place_offset_m,
        place_direction_rad=direction,
        shelf_height_m=resolved.shelf_height_m,
        n_stack_base=resolved.n_stack_base or 0,
        n_distractors=resolved.n_distractors,
        n_obstacles=resolved.n_obstacles,
    )
    return ScenarioEpisode(resolved=resolved, layout=layout, place_direction_world_rad=direction)


def compile_job_scene(job: EpisodeJob, config: Pass1Config) -> JobScene:
    """Build and compile ``job``'s scene (also what the engine preflight asks about).

    A scenario corpus resolves the job's row first and builds the scene of its layout.

    Raises:
        ValueError: invalid sampled parameters, or the built scene's timestep differs from
            ``config.timestep_sec``.
        LayoutError: a scenario row admits no layout.
    """
    scenario: ScenarioEpisode | None = None
    params = job.params
    if config.is_scenario_corpus:
        resolved = scenario_context(config).resolve(params)
        scenario = plan_episode_layout(resolved, job.seed)
        params = resolved.params
    robot_model = str(params["robot_model"])
    controller_params, scene_params = _split_params(params)
    kp_scale = _scale(params, "controller_kp_scale")
    kd_scale = _scale(params, "controller_kd_scale")

    if scenario is None:
        built = build_scene(robot_model, scene_params, cameras=config.cameras)
    else:
        built = build_scene(
            robot_model, scene_params, cameras=config.cameras, layout=scenario.layout
        )
    model = load_model(built)
    if abs(float(model.opt.timestep) - config.timestep_sec) > 1e-12:
        raise ValueError(
            f"scene timestep {float(model.opt.timestep)} != configured {config.timestep_sec}"
        )
    desc = load_robot_descriptor(robot_model)
    _apply_servo_scales(model, desc, kp_scale, kd_scale)
    if scenario is not None:
        desc = scenario_descriptor(desc, scenario.layout)
    return JobScene(
        controller_params, scene_params, kp_scale, kd_scale, built, desc, model, scenario
    )


class NoAcceptedPlanError(RuntimeError):
    """An ER-planned corpus was asked to run a slot that has no accepted plan record.

    :func:`robosearch.sim.pass1_physics.run_shard` skips such slots; only a direct
    :func:`run_episode` call can meet this.
    """


# ----------------------------------------------------------------------- one backend per file
class PhysicsBackendConflictError(RuntimeError):
    """An episode committed by another physics backend would be overwritten (ADR-0018)."""


def _read_if_present(uri: str) -> bytes | None:
    """The content of ``uri``, ``None`` only when it does not exist; other errors propagate."""
    try:
        return read_bytes(uri)
    except FileNotFoundError:
        return None


def committed_backend(paths: LakePaths, episode_id: str) -> str | None:
    """The backend recorded by the commit marker of ``episode_id``, ``None`` without a marker.

    A marker without a provenance entry is a reference episode (``"mujoco"``); a present but
    malformed or contradictory entry gives ``"unknown"`` (never read as the reference). A file
    that is not a ground-truth document (torn, foreign) is not a commit marker.

    Raises:
        OSError, StorageError: the marker could not be read for a reason other than its absence.
    """
    raw = _read_if_present(paths.ground_truth(episode_id))
    if raw is None:
        return None
    try:
        truth: object = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(truth, dict):
        return None
    document = cast("dict[str, object]", truth)
    if not str(document.get("schema", "")).startswith("robosearch-ground-truth"):
        return None
    holders: list[dict[str, object]] = [document]
    episode = document.get("episode")
    if isinstance(episode, dict):
        params = cast("dict[str, object]", episode).get("controller_params")
        if isinstance(params, dict):
            holders.append(cast("dict[str, object]", params))
    found: set[str] = set()
    for holder in holders:
        if PHYSICS_BACKEND_KEY in holder:
            try:
                entry = PhysicsProvenance.model_validate(holder[PHYSICS_BACKEND_KEY])
            except ValidationError:
                return "unknown"
            found.add(entry.backend.value)
    if not found:
        return PhysicsBackend.mujoco.value
    return found.pop() if len(found) == 1 else "unknown"


def refuse_other_backend(paths: LakePaths, episode_id: str, backend: PhysicsBackend) -> None:
    """Raise :class:`PhysicsBackendConflictError` if another backend committed ``episode_id``."""
    found = committed_backend(paths, episode_id)
    if found is not None and found != backend.value:
        raise PhysicsBackendConflictError(
            f"episode {episode_id} in this lake was committed by the {found!r} physics backend; "
            f"the {backend.value!r} backend never overwrites it (use another data directory, "
            "run_seed or episode_epoch_ms)"
        )


# ------------------------------------------------------------------------------ the episode
def run_episode(
    job: EpisodeJob,
    config: Pass1Config,
    paths: LakePaths,
    *,
    run_id: str,
    controller_factory: ControllerFactory | None = None,
    engine: PhysicsEngine | None = None,
    plan: JobPlan | None = None,
) -> EpisodeResult:
    """Simulate ``job`` and store ``model.xml``, ``telemetry.zarr`` and ``ground_truth.json``.

    Always simulates (and atomically replaces earlier files of the same episode written by the
    same physics backend); resumable callers use :func:`load_committed` first. Deterministic:
    the same ``(job, config)`` gives the same stored arrays on the same platform and backend.
    ``engine`` defaults to the engine of ``config.physics_backend``. ``plan`` is the job's
    already resolved ER plan (``run_shard`` passes it); ``None`` resolves it here.

    Raises:
        ValueError: invalid sampled parameters, the built scene's timestep differs from
            ``config.timestep_sec``, or ``engine`` is not of the configured backend.
        ERPlanDigestMismatchError: the job's plan does not match its digest (before any step).
        NoAcceptedPlanError: ``config.er_plan`` is set and the slot has no accepted plan.
        KeyError: no controller registered for the sampled ``(robot_model, task_type)``.
        PhysicsBackendConflictError: another backend committed this episode (nothing is written).
        UnsupportedPhysicsError: the engine cannot simulate the scene (nothing is written).
    """
    if engine is None:
        engine = _engine.create_engine(config.physics_backend)
    if engine.backend is not config.physics_backend:
        raise ValueError(
            f"engine backend {engine.backend.value!r} does not match "
            f"config.physics_backend {config.physics_backend.value!r}"
        )
    refuse_other_backend(paths, job.episode_id, engine.backend)
    provenance = engine.provenance()
    job_plan = resolve_job_plan(job, config, paths) if plan is None else plan  # digest refusal
    if job_plan is None and config.er_plan is not None:
        raise NoAcceptedPlanError(f"slot {job.episode_id} has no accepted ER plan record")
    plan_params: dict[str, object] = {} if job_plan is None else job_plan.params()

    params = job.params
    robot_model = str(params["robot_model"])
    task_type = str(params["task_type"])
    scene = compile_job_scene(job, config)
    controller_params, scene_params = scene.controller_params, scene.scene_params
    built, desc, model = scene.built, scene.desc, scene.model
    scenario = scene.scenario

    if scenario is None:
        factory: ControllerFactory = (
            make_controller if controller_factory is None else controller_factory
        )
        controller = factory(robot_model, task_type, _with_plan(params, plan_params))
    elif controller_factory is None:
        controller = make_controller(
            robot_model,
            task_type,
            _with_plan(scenario.resolved.params, plan_params),
            desc=desc,
            scene=scenario.scene_task(),
        )
    else:  # test seam: a scenario-unaware factory gets the resolved row
        controller = controller_factory(
            robot_model, task_type, _with_plan(scenario.resolved.params, plan_params)
        )
    n_steps = max(1, round(controller.duration_sec / float(model.opt.timestep)))
    if config.max_steps is not None:
        n_steps = min(n_steps, config.max_steps)
    n_rows = n_steps + 1  # row 0 = initial state
    buffers = StepBuffers(
        n_rows=n_rows,
        nq=int(model.nq),
        nv=int(model.nv),
        nu=int(model.nu),
        na=int(model.na),
        nsensordata=int(model.nsensordata),
        nmocap=int(model.nmocap),
    )
    if scenario is None:
        # the builder removes the inactive object body; the recorder looks every listed object up
        active = scene_params.object_shape
        recorder_desc = desc.model_copy(update={"objects": {active: desc.objects[active]}})
        recorder = CanonicalRecorder(model, recorder_desc, n_rows)
    else:  # the scenario descriptor lists exactly the target; parts are OTHER_OBJECT
        recorder = CanonicalRecorder(
            model, desc, n_rows, other_object_bodies=scenario.layout.part_bodies
        )
    rng = np.random.default_rng(job.seed)
    with engine.open_episode(model) as episode_engine:
        loop = _step_loop(
            model,
            episode_engine,
            desc,
            controller,
            rng,
            n_steps,
            buffers,
            recorder,
            config.max_penetration_m,
        )
        # the controller judges the episode from the engine's view: inside the context
        outcome: Outcome | None = None if loop.diverged else controller.outcome()

    rows = loop.steps + 1
    canon = recorder.finalize()
    arrays = EpisodeArrays.from_buffers(
        time=buffers.time[:rows],
        qpos=buffers.qpos[:rows],
        qvel=buffers.qvel[:rows],
        qacc=buffers.qacc[:rows],
        ctrl=buffers.ctrl[:rows],
        act=buffers.act[:rows],
        actuator_force=buffers.actuator_force[:rows],
        sensordata=buffers.sensordata[:rows],
        canonical=canon.canonical,
        contact_summary=canon.contact_summary,
        mocap_pos=None if buffers.mocap_pos is None else buffers.mocap_pos[:rows],
        mocap_quat=None if buffers.mocap_quat is None else buffers.mocap_quat[:rows],
    )

    task_success = outcome is not None and outcome.task_success
    failure_mode = FailureMode.divergence if outcome is None else outcome.failure_mode
    breakdown = stability_breakdown(
        qpos=arrays.qpos,
        qvel=arrays.qvel,
        contact_summary=arrays.contact_summary,
        solver_niter=buffers.solver_niter[:rows],
        solver_iteration_limit=int(model.opt.iterations),
        engine_reset=loop.reason == "engine_reset",
        diverged=loop.diverged or failure_mode is FailureMode.divergence,
    )
    ctrl_params: dict[str, JsonValue] = dict(controller.controller_params())
    ctrl_params["controller_kp_scale"] = scene.kp_scale
    ctrl_params["controller_kd_scale"] = scene.kd_scale
    ctrl_params["controller_configs_sha256"] = controller_configs_sha256()  # RV-1 B-3
    if scenario is not None:  # ADR-0021 D-4 keys: scenario episodes only
        ctrl_params.update(scenario.controller_params())
    if provenance is not None:
        ctrl_params[PHYSICS_BACKEND_KEY] = provenance.to_json()

    episode_id = job.episode_id
    record = EpisodeRecord(
        episode_id=episode_id,
        run_id=run_id,
        mjcf_sha256=built.mjcf_sha256,
        asset_manifest_sha256=built.asset_manifest_sha256,
        menagerie_commit=built.menagerie_commit,
        mjcf_uri=paths.mjcf(episode_id),
        mujoco_version=str(mj.__version__),
        platform=platform_token(),
        random_seed=job.seed,
        controller_id=controller.controller_id,
        controller_params=ctrl_params,
        policy_checkpoint_uri=None,
        robot_model=robot_model,
        task_type=task_type,
        object_mass_kg=scene_params.object_mass_kg,
        surface_friction=scene_params.surface_friction,
        gravity_mps2=scene_params.gravity_mps2,
        ctrl_mode=scene_params.ctrl_mode,
        lighting_preset=scene_params.lighting_preset,
        disturbance_force_n=controller_params.disturbance_force_n,
        duration_sec=float(arrays.time[-1]),
        task_success=task_success,
        failure_mode=failure_mode,
        total_energy_j=total_energy_j(arrays.canonical, float(model.opt.timestep)),
        physics_stability_score=breakdown.score,
        rendered=False,
    )

    sweep_temp_entries(paths.episode_dir(episode_id))  # leftovers of a killed worker
    write_bytes(paths.mjcf(episode_id), built.xml_text.encode("utf-8"))
    telemetry_uri = paths.telemetry_zarr(episode_id)
    attrs: dict[str, JsonValue] = {"run_id": run_id, "mjcf_sha256": built.mjcf_sha256}
    if provenance is not None:
        attrs[PHYSICS_BACKEND_KEY] = provenance.to_json()
    write_episode(
        telemetry_uri,
        arrays,
        episode_id=episode_id,
        timestep_sec=float(model.opt.timestep),
        extra_attrs=attrs,
    )
    truth = _ground_truth(
        job=job,
        run_id=run_id,
        record=record,
        built=built,
        outcome_metrics={} if outcome is None else outcome.metrics,
        loop=loop,
        stability=breakdown,
        n_steps=loop.steps,
        controller_params=ctrl_params,
        provenance=provenance,
        scenario=scenario,
    )
    write_bytes(paths.ground_truth(episode_id), _canonical_json(truth))  # the commit marker
    return EpisodeResult(record=record, telemetry_bytes=_dir_bytes(telemetry_uri), recovered=False)


# ----------------------------------------------------------------------------------- recovery
def load_committed(
    job: EpisodeJob,
    paths: LakePaths,
    *,
    run_id: str,
    provenance: PhysicsProvenance | None = None,
    er_plan_sha256: str | None = None,
) -> EpisodeResult | None:
    """The finished episode of ``job`` from disk, or ``None`` when it must be (re)simulated.

    An episode is *committed* when ``ground_truth.json`` parses, its embedded record validates
    and matches ``(episode_id, run_id, random_seed, sampled parameters)``, it carries the current
    ``pass1_layout_version``, and ``model.xml`` and
    ``telemetry.zarr`` exist, and its physics provenance equals ``provenance`` (the calling
    engine's: ``None`` for the reference) and, for an ER-planned slot, the stored
    ``er_plan_sha256`` equals ``er_plan_sha256`` (a changed plan is simulated again). Anything
    else (missing or torn files, a stale file from
    another run or parameter set, another engine) returns ``None`` and the caller simulates again,
    atomically replacing the leftovers -- except that :func:`run_episode` refuses to replace an
    episode of another physics backend. ``telemetry.zarr`` exists when its root ``zarr.json``
    does.

    Raises:
        OSError, StorageError: an object could not be read for a reason other than its absence
            (permissions, server failure, time-out); nothing is modified and the shard fails.
    """
    episode_id = job.episode_id
    try:
        raw = read_bytes(paths.ground_truth(episode_id))
        size(paths.mjcf(episode_id))
        size(join(paths.telemetry_zarr(episode_id), ZARR_MARKER))
    except FileNotFoundError:
        return None
    try:
        truth: object = json.loads(raw)
        if not isinstance(truth, dict) or truth.get("schema") != GROUND_TRUTH_SCHEMA:  # pyright: ignore[reportUnknownMemberType]
            return None
        if truth.get("pass1_layout_version") != PASS1_LAYOUT_VERSION:  # pyright: ignore[reportUnknownMemberType]
            return None  # written under another stored-array layout: simulate again
        episode: object = truth.get("episode")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        if not isinstance(episode, dict):
            return None
        record = EpisodeRecord.model_validate({**episode, "mjcf_uri": paths.mjcf(episode_id)})  # pyright: ignore[reportUnknownArgumentType]
        recorded = physics_provenance_of(record.controller_params)
    except ValueError:  # torn or foreign content (pydantic's ValidationError is a ValueError)
        return None
    expected = None if provenance is None else provenance.to_json()
    if recorded != provenance or truth.get(PHYSICS_BACKEND_KEY) != expected:  # pyright: ignore[reportUnknownMemberType]
        return None
    if (
        record.episode_id != episode_id
        or record.run_id != run_id
        or record.random_seed != job.seed
        or truth.get("sampled_params") != _json_safe(job.params)  # pyright: ignore[reportUnknownMemberType]
    ):
        return None
    if er_plan_sha256 is not None and record.controller_params.get("er_plan_sha256") != (
        er_plan_sha256
    ):
        return None  # committed under another plan (or a scripted run): simulate again
    return EpisodeResult(
        record=record,
        telemetry_bytes=_dir_bytes(paths.telemetry_zarr(episode_id)),
        recovered=True,
    )
