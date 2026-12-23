"""Per-episode ground truth of ER-Sim-Bench, computed from the lake and never from ER.

L3 (``pipeline``), ADR-0023 D-2 and D-3 (spec 4.8.7). :class:`GroundTruthReader` opens one episode
once (stored model, telemetry, segmentation and depth or an ``er_frames`` keyframe set,
``ground_truth.json``, ``annotation.json``) and answers, per frame or per cut time:

* **spatial** (:class:`FrameGroundTruth`): entity masks, boxes, visibility; counts; the point-hit
  and box-match tests; the 2D trajectory validity tests; plus, on the reader, the projected
  contact point and the 3D lift of a point through the stored depth;
* **temporal**: the goal-predicate series ``G(t)``, the completion time, the failure time (the
  simulator's monitor onset, and the detector's event time separately for the audit), the
  progress bucket at a cut, the ER outcome mapping.

Time is always stored time (invariant 2): a frame is addressed by index or by an exact stored
``frame_timestamps_sec`` value (:meth:`GroundTruthReader.frame_index_at_time` refuses ``k / fps``),
and every returned time is a value of the telemetry ``time`` array. No renderer runs here (no GL
context, invariant 10); frames at other sizes come from an ``er_frames`` set made by
:mod:`robosearch.sim.er_keyframes` and passed as ``er_frames``.

Layers: imports ``schemas``, ``storage``, ``sim`` (camera model, entity map, robot descriptor and
the simulator's goal YAML files) and sibling ``pipeline`` modules; MuJoCo only through
``sim.import_mujoco``. ``sim.controllers`` (which imports MuJoCo at import time) is imported
lazily, only when the goal thresholds are read from the lake.

Guards: an episode without a rendered camera answers temporal questions and refuses spatial ones
with :class:`GtUnavailableError` (``no_rendered_camera``); empty masks, a target out of view, no
contact, NaN or missing depth, an episode without annotation and a timeout episode all give a
defined answer (``None``, ``False``, a status), never NaN.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._er.config import GeometryConfig, GtConfig, TaskConfig, load_gt_config
from robosearch.pipeline._er.errors import (
    ConfigMismatchError,
    GroundTruthError,
    GtUnavailableError,
)
from robosearch.pipeline._er.geometry import (
    BoxMatchResult,
    EntityObservation,
    ProjectedPixel,
    ReturnedBox,
    TrajectoryChecks,
    TruthBox,
    box_to_pixel,
    check_trajectory_2d,
    distance_to_mask,
    entity_kind,
    label_family,
    lift_pixel,
    match_boxes,
    normalized_to_pixel,
    observe_entities,
    point_hit,
    project_point,
    scaled_hit_dilation_px,
    scaled_min_visible_px,
)
from robosearch.pipeline._er.temporal import (
    GoalInputs,
    GoalSpec,
    GoalThresholds,
    PhaseWindow,
    ProgressResult,
    PushProgress,
    completion_index,
    detector_failure_time,
    failure_time_from_metrics,
    goal_series,
    progress_bucket,
    push_fraction,
    snap_to_stored,
    tilt_deg_from_quaternion,
)
from robosearch.pipeline.physics_events import (
    default_physics_event_config,
    detect_episode_events,
)
from robosearch.schemas.er import ERBox, ERTrajectoryStep
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.raw import CONTACT_SUMMARY_COLUMNS
from robosearch.schemas.segment import SegmentType
from robosearch.sim.camera import (
    CameraView,
    GeomEntityMap,
    TelemetryState,
    build_geom_entity_map,
    camera_view,
    classify_for_episode,
    contact_points_at_step,
    load_episode_model,
    restore_step,
)
from robosearch.sim.er_keyframes import KeyframeSet
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists, read_bytes
from robosearch.storage.video_io import read_depth_mm, read_seg_ids
from robosearch.storage.zarr_store import open_telemetry

__all__ = [
    "ArrayFrames",
    "CameraService",
    "CompletionResult",
    "CompletionStatus",
    "ContactPixel",
    "EntityCounts",
    "EpisodeFacts",
    "FailureTimes",
    "FrameGroundTruth",
    "FrameSource",
    "GroundTruthReader",
    "KeyframeFrames",
    "LayoutPart",
    "MujocoCameraService",
    "StoredEvent",
    "StoredFrames",
    "build_goal_spec",
    "controller_configs_sha256",
    "detector_event_times",
    "facts_from_ground_truth",
    "read_goal_thresholds",
    "target_region_entities",
    "verify_config_hashes",
]

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
I64 = NDArray[np.int64]
U16 = NDArray[np.uint16]
BoolArr = NDArray[np.bool_]

_OBJECT_PREFIX: Final[str] = "object_"
_COL_EE_CONTACT: Final[int] = CONTACT_SUMMARY_COLUMNS.index("ee_contact_flag")
_KIND_FAMILY: Final[dict[str, str]] = {
    "obstacle": "obstacle",
    "bin": "bin",
    "shelf_board": "shelf",
    "table_top": "table",
    "robot": "robot",
}
_MJ_JOINT_FREE: Final[int] = 0
_FRAME_CACHE: Final[int] = 8


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above ground_truth.py")


# ===================================================================================== facts
@dataclass(frozen=True)
class LayoutPart:
    """One environment part of ``ground_truth.json`` ``scenario.layout.parts``."""

    name: str
    kind: str
    shape: str
    pos_m: tuple[float, float, float]
    size_m: tuple[float, ...]
    free: bool = False


@dataclass(frozen=True)
class EpisodeFacts:
    """What the ground truth needs from ``ground_truth.json`` (no raw dumps, no paths).

    ``object_body`` is the target's body in the stored model (``object_<shape>``);
    ``target_slot`` the robot-descriptor key (``box`` / ``cylinder``) that ``sim._collision``
    classifies by; ``metrics`` the monitor's ``outcome.metrics``.
    """

    episode_id: str
    task_type: str
    robot_model: str
    task_success: bool
    failure_mode: str
    object_body: str
    target_shape: str
    target_slot: str = ""
    metrics: Mapping[str, float] = field(default_factory=lambda: {})
    layout_parts: tuple[LayoutPart, ...] = ()
    place_xy_m: tuple[float, float] | None = None
    place_height_m: float | None = None
    push_direction_rad: float | None = None
    push_distance_m: float | None = None
    controller_configs_sha256: str | None = None
    scenario_config_sha256: str | None = None


def _num(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _pair(value: object) -> tuple[float, float] | None:
    if isinstance(value, list | tuple) and len(cast("Sequence[object]", value)) == 2:
        a, b = (_num(v) for v in cast("Sequence[object]", value))
        if a is not None and b is not None:
            return (a, b)
    return None


def _mapping(value: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", value) if isinstance(value, dict) else {}


def _part(raw: Mapping[str, Any]) -> LayoutPart:
    pos = cast("Sequence[float]", raw["pos_m"])
    return LayoutPart(
        name=str(raw["name"]),
        kind=str(raw["kind"]),
        shape=str(raw.get("shape", "")),
        pos_m=(float(pos[0]), float(pos[1]), float(pos[2])),
        size_m=tuple(float(v) for v in cast("Sequence[float]", raw.get("size_m", ()))),
        free=bool(raw.get("free", False)),
    )


def facts_from_ground_truth(doc: Mapping[str, Any]) -> EpisodeFacts:
    """:class:`EpisodeFacts` of a parsed ``ground_truth.json``.

    A legacy episode (no ``scenario`` block) takes its place point and target slot from the
    controller parameters. Raises ``ValueError`` when the document has no ``episode`` record.
    """
    episode = _mapping(doc.get("episode"))
    if not episode:
        raise ValueError("ground_truth.json has no 'episode' record")
    params = {
        **_mapping(_mapping(doc.get("controller")).get("params")),
        **_mapping(episode.get("controller_params")),
    }
    scenario = _mapping(doc.get("scenario"))
    layout = _mapping(scenario.get("layout"))
    resolved = _mapping(scenario.get("resolved"))
    target = _mapping(layout.get("target"))
    slot = str(target.get("slot") or params.get("target_object") or "")
    shape = str(target.get("shape") or params.get("target_object") or slot)
    metrics_raw = _mapping(_mapping(doc.get("outcome")).get("metrics"))
    metrics = {k: float(v) for k, v in metrics_raw.items() if _num(v) is not None}
    parts = tuple(_part(_mapping(p)) for p in cast("Sequence[object]", layout.get("parts") or ()))
    place_xy = _pair(layout.get("place_xy_m")) or _pair(params.get("place_xy_m"))
    place_height = _num(layout.get("place_height_m"))
    if place_height is None:
        place_height = _num(params.get("place_height_m"))
    object_body = str(_mapping(doc.get("applied_params")).get("object_body") or "")
    if not object_body and shape:
        object_body = f"{_OBJECT_PREFIX}{shape}"
    return EpisodeFacts(
        episode_id=str(episode.get("episode_id") or doc.get("episode_id") or ""),
        task_type=str(episode["task_type"]),
        robot_model=str(episode["robot_model"]),
        task_success=bool(episode["task_success"]),
        failure_mode=str(episode["failure_mode"]),
        object_body=object_body,
        target_shape=shape,
        target_slot=slot,
        metrics=metrics,
        layout_parts=parts,
        place_xy_m=place_xy,
        place_height_m=place_height,
        push_direction_rad=_num(resolved.get("push_direction_rad")),
        push_distance_m=_num(resolved.get("push_distance_m")),
        controller_configs_sha256=_opt_str(params.get("controller_configs_sha256")),
        scenario_config_sha256=_opt_str(params.get("scenario_config_sha256")),
    )


def _opt_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


# ============================================================================ config hashes
def controller_configs_sha256(directory: Path | None = None) -> str:
    """sha256 over the sorted ``(file sha256, file name)`` lines of ``configs/sim/controllers``.

    The same value ``controller_params.controller_configs_sha256`` holds (``sim`` computes it
    privately in Pass 1; the definition is the public one of its docstring).
    """
    base = _repo_root() / "configs" / "sim" / "controllers" if directory is None else directory
    lines = "".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
        for p in sorted(base.glob("*.yaml"))
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _current_scenario_sha256(task_type: str) -> str:
    from robosearch.sim.scenario import scenario_config_sha256

    spec = _repo_root() / "configs" / "sim" / "scenarios" / f"{task_type}.yaml"
    if not spec.is_file():
        raise ConfigMismatchError(f"no scenario spec for task type {task_type!r}")
    return scenario_config_sha256(spec)


def verify_config_hashes(
    facts: EpisodeFacts, *, controller_sha256: str, scenario_sha256: str
) -> None:
    """Refuse (``gt_config_mismatch``) unless the stored hashes equal the current files' hashes.

    The goal thresholds are read from the current YAML files; an episode the simulator ran with
    other ones would be scored against the wrong goal. A missing stored hash cannot be verified
    and fails closed.
    """
    for what, stored, current in (
        ("controller_configs_sha256", facts.controller_configs_sha256, controller_sha256),
        ("scenario_config_sha256", facts.scenario_config_sha256, scenario_sha256),
    ):
        label = "controller" if what.startswith("controller") else "scenario"
        if stored is None:
            raise ConfigMismatchError(f"no stored {what} on episode {facts.episode_id}")
        if stored != current:
            raise ConfigMismatchError(
                f"{label} config files changed since episode {facts.episode_id} was simulated "
                f"({what} differs)"
            )


# ========================================================================= goal construction
def read_goal_thresholds(robot_model: str) -> GoalThresholds:
    """Goal thresholds from the simulator's own files: ``configs/sim/controllers/<robot>.yaml``
    (``outcome``) and ``configs/sim/library/tasks.yaml``. Imported lazily (MuJoCo)."""
    from robosearch.sim.controllers.registry import controller_config_for
    from robosearch.sim.controllers.tasks import load_task_library

    config = controller_config_for(robot_model)
    if config is None:
        raise GtUnavailableError("unknown_robot", f"no controller config for {robot_model!r}")
    out, lib = config.outcome, load_task_library()
    return GoalThresholds(
        place_tol_m=out.place_tol_m,
        rest_height_tol_m=out.rest_height_tol_m,
        rest_speed_mps=out.rest_speed_mps,
        hold_min_height_m=out.hold_min_height_m,
        lifted_height_m=out.lifted_height_m,
        grasp_confirm_sec=out.grasp_confirm_sec,
        contact_loss_sec=out.contact_loss_sec,
        bin_footprint_margin_m=lib.bin_place.footprint_margin_m,
        shelf_place_tol_m=lib.shelf_place.place_tol_m,
        shelf_rest_height_tol_m=lib.shelf_place.rest_height_tol_m,
        stack_centre_tol_m=lib.stack.centre_tol_m,
        stack_rest_height_tol_m=lib.stack.rest_height_tol_m,
        stack_base_displacement_max_m=lib.stack.base_displacement_max_m,
        stack_base_tilt_max_deg=lib.stack.base_tilt_max_deg,
        push_place_tol_m=lib.push_slide.place_tol_m,
        push_success_tilt_max_deg=lib.push_slide.success_tilt_max_deg,
        push_topple_tilt_deg=lib.push_slide.topple_tilt_deg,
    )


def build_goal_spec(
    facts: EpisodeFacts,
    task: TaskConfig,
    thresholds: GoalThresholds,
    *,
    table_top_z_m: float,
    start_pos_m: NDArray[np.floating[Any]],
) -> GoalSpec:
    """The goal of one episode from its scene facts (the goals of ``sim.controllers``).

    ``start_pos_m`` is the target's position at the first stored sample (its rest pose).
    """
    kind = task.goal
    place = facts.place_xy_m
    if kind == "hold":
        return GoalSpec(kind="hold", thresholds=thresholds)
    if kind == "push":
        if facts.push_direction_rad is None or facts.push_distance_m is None:
            raise GtUnavailableError("no_push_command", "push_slide without direction/distance")
        d = facts.push_distance_m
        target = (
            float(start_pos_m[0]) + math.cos(facts.push_direction_rad) * d,
            float(start_pos_m[1]) + math.sin(facts.push_direction_rad) * d,
        )
        return GoalSpec(
            kind="push",
            thresholds=thresholds,
            place_xy_m=target,
            check_tilt=facts.target_shape != "sphere",
        )
    if kind == "stack":
        bases = [p for p in facts.layout_parts if p.kind == "stack_base"]
        if facts.place_height_m is None or not bases:
            raise GtUnavailableError("no_stack_layout", "stack without bases or place height")
        return GoalSpec(
            kind="stack",
            thresholds=thresholds,
            stack_top_offset_m=(facts.place_height_m - table_top_z_m) / (2.0 * len(bases)),
            stack_rest_offset_m=float(start_pos_m[2]) - table_top_z_m,
        )
    if place is None:
        raise GtUnavailableError("no_place_point", f"{facts.task_type} has no place point")
    if kind == "place":
        return GoalSpec(kind="place", thresholds=thresholds, place_xy_m=place)
    if kind == "shelf":
        if facts.place_height_m is None:
            raise GtUnavailableError("no_place_height", "shelf_place without place_height_m")
        return GoalSpec(
            kind="shelf",
            thresholds=thresholds,
            place_xy_m=place,
            shelf_rest_height_m=facts.place_height_m - table_top_z_m,
        )
    bins = [p for p in facts.layout_parts if p.kind == "bin"]
    if not bins or len(bins[0].size_m) < 5:
        raise GtUnavailableError("no_bin_layout", "bin_place without a bin part")
    ihx, ihy, wall_h, _wall_t, floor_t = bins[0].size_m[:5]
    return GoalSpec(
        kind="bin",
        thresholds=thresholds,
        place_xy_m=place,
        bin_inner_half_m=(ihx, ihy),
        bin_wall_top_z_m=bins[0].pos_m[2] + floor_t + wall_h,
    )


def target_region_entities(task_type: str, parts: Sequence[LayoutPart]) -> tuple[str, ...]:
    """Entity names of the target region of a trajectory's end (D-3): the bin, the shelf board or
    the top stack base (highest ``z``); none for the other tasks (no end test)."""
    if task_type == "bin_place":
        return tuple(p.name for p in parts if p.kind == "bin")[:1]
    if task_type == "shelf_place":
        return tuple(p.name for p in parts if p.kind == "shelf")[:1]
    if task_type == "stack":
        bases = [p for p in parts if p.kind == "stack_base"]
        if not bases:
            return ()
        return (max(bases, key=lambda p: (p.pos_m[2], p.name)).name,)
    return ()


# ============================================================================ frame sources
class FrameSource(Protocol):
    """Frames of one camera at one size: timestamps (stored times), steps, seg and depth."""

    @property
    def camera(self) -> str: ...

    @property
    def width(self) -> int: ...

    @property
    def height(self) -> int: ...

    @property
    def timestamps_sec(self) -> F64: ...

    @property
    def step_index(self) -> I64: ...

    def seg_frame(self, j: int) -> I32: ...

    def depth_frame(self, j: int) -> U16 | None: ...


@dataclass(frozen=True, eq=False)
class ArrayFrames:
    """In-memory frames (tests, and any caller that already holds the arrays)."""

    camera: str
    timestamps_sec: F64  # shape: (F,), stored times, strictly increasing
    step_index: I64  # shape: (F,), index of each frame's step in the stored time axis
    seg: I32  # shape: (F, H, W)
    depth_mm: U16 | None = None  # shape: (F, H, W)

    def __post_init__(self) -> None:
        n = int(self.timestamps_sec.shape[0])
        if self.step_index.shape != (n,) or self.seg.ndim != 3 or self.seg.shape[0] != n:
            raise ValueError("frames: timestamps, step_index and seg must agree on F")
        if self.depth_mm is not None and self.depth_mm.shape != self.seg.shape:
            raise ValueError("frames: depth must have the shape of seg")
        if n > 1 and not bool((np.diff(self.timestamps_sec) > 0.0).all()):
            raise ValueError("frames: timestamps must be strictly increasing")

    @property
    def width(self) -> int:
        return int(self.seg.shape[2])

    @property
    def height(self) -> int:
        return int(self.seg.shape[1])

    def seg_frame(self, j: int) -> I32:
        return np.asarray(self.seg[j], dtype=np.int32)

    def depth_frame(self, j: int) -> U16 | None:
        return None if self.depth_mm is None else np.asarray(self.depth_mm[j], dtype=np.uint16)


class _LruFrames:
    """A tiny least-recently-used cache of decoded frames."""

    def __init__(self, size: int = _FRAME_CACHE) -> None:
        self._size = size
        self._items: dict[int, NDArray[Any]] = {}

    def get(self, j: int, load: Callable[[int], NDArray[Any]]) -> NDArray[Any]:
        value = self._items.pop(j) if j in self._items else load(j)
        self._items[j] = value
        while len(self._items) > self._size:
            self._items.pop(next(iter(self._items)))
        return value


class StoredFrames:
    """The Pass 2 segmentation and depth stores of one camera (read per frame, read-only).

    ``timestamps_sec`` are the persisted ``frame_timestamps_sec`` and must be values of the
    stored ``time`` array; the segmentation and depth stores must hold one frame per timestamp
    (asserted on first read, ADR-0023 D-2).
    """

    def __init__(
        self,
        *,
        camera: str,
        timestamps_sec: F64,
        time_sec: F64,
        seg_uri: str,
        depth_uri: str | None,
    ) -> None:
        stamps = np.asarray(timestamps_sec, dtype=np.float64)
        idx = np.clip(np.searchsorted(time_sec, stamps), 0, time_sec.shape[0] - 1).astype(np.int64)
        if not bool((time_sec[idx] == stamps).all()):
            raise GroundTruthError("frame_timestamps_sec holds a value that is not a stored time")
        self._camera = camera
        self._stamps = stamps
        self._steps = idx
        self._seg_uri = seg_uri
        self._depth_uri = depth_uri
        self._size: tuple[int, int] | None = None
        self._seg = _LruFrames()
        self._depth = _LruFrames()

    @property
    def camera(self) -> str:
        return self._camera

    @property
    def timestamps_sec(self) -> F64:
        return self._stamps

    @property
    def step_index(self) -> I64:
        return self._steps

    def _verify(self) -> tuple[int, int]:
        if self._size is None:
            n = int(self._stamps.shape[0])
            last = read_seg_ids(self._seg_uri, n - 1, n)
            beyond = read_seg_ids(self._seg_uri, n, n + 1)
            if last.shape[0] != 1 or beyond.shape[0] != 0:
                raise GroundTruthError(
                    "segmentation store and frame_timestamps_sec disagree on the frame count"
                )
            self._size = (int(last.shape[2]), int(last.shape[1]))
        return self._size

    @property
    def width(self) -> int:
        return self._verify()[0]

    @property
    def height(self) -> int:
        return self._verify()[1]

    def seg_frame(self, j: int) -> I32:
        self._verify()
        return cast(
            "I32",
            self._seg.get(j, lambda k: np.asarray(read_seg_ids(self._seg_uri, k, k + 1)[0])),
        )

    def depth_frame(self, j: int) -> U16 | None:
        if self._depth_uri is None:
            return None
        uri = self._depth_uri
        return cast(
            "U16", self._depth.get(j, lambda k: np.asarray(read_depth_mm(uri, k, k + 1)[0]))
        )


class KeyframeFrames:
    """An ``er_frames`` keyframe set (:mod:`robosearch.sim.er_keyframes`) as a frame source."""

    def __init__(self, keyframes: KeyframeSet) -> None:
        self._set = keyframes
        self._seg: I32 | None = None
        self._depth: U16 | None = None

    @property
    def camera(self) -> str:
        return self._set.camera

    @property
    def width(self) -> int:
        return int(self._set.width)

    @property
    def height(self) -> int:
        return int(self._set.height)

    @property
    def timestamps_sec(self) -> F64:
        return self._set.frame_timestamps_sec

    @property
    def step_index(self) -> I64:
        return self._set.step_index

    def seg_frame(self, j: int) -> I32:
        if self._seg is None:
            self._seg = self._set.seg()
        return np.asarray(self._seg[j], dtype=np.int32)

    def depth_frame(self, j: int) -> U16 | None:
        if self._depth is None:
            self._depth = self._set.depth_mm()
        return np.asarray(self._depth[j], dtype=np.uint16)


# ================================================================================ camera model
class CameraService(Protocol):
    """Camera pose and contact positions at a stored step (no renderer)."""

    def view_at(self, step: int, width: int, height: int) -> CameraView: ...

    def contact_world_xyz(self, step: int) -> F64 | None:
        """Mean world position of the active gripper-target contacts at ``step``, else ``None``."""
        ...


class MujocoCameraService:
    """:class:`CameraService` over the stored model: restore a step, ``mj_forward``, read.

    Uses :func:`robosearch.sim.camera.restore_step` (``mj_forward`` before every read,
    invariant 5) on one private ``MjData``; nothing is rendered and every returned value is a
    copy (invariant 3).

    The contacts are the gripper-target contacts of ``classification``
    (:func:`robosearch.sim.camera.classify_for_episode`: the same target class Pass 1 used).
    """

    def __init__(
        self,
        model: Any,
        state: TelemetryState,
        classification: Any,
        camera: str,
    ) -> None:
        from robosearch.sim import import_mujoco

        self._model = model
        self._state = state
        self._classification = classification
        self._camera = camera
        self._data: Any = import_mujoco().MjData(model)
        self._views: dict[tuple[int, int, int], CameraView] = {}

    def view_at(self, step: int, width: int, height: int) -> CameraView:
        key = (step, width, height)
        if key not in self._views:
            restore_step(self._model, self._data, self._state, step)
            self._views[key] = camera_view(
                self._model, self._data, self._camera, width=width, height=height
            )
        return self._views[key]

    def contact_world_xyz(self, step: int) -> F64 | None:
        contacts = contact_points_at_step(
            self._model, self._data, self._state, step, self._classification
        )
        if contacts.n == 0:
            return None
        return np.asarray(contacts.world_xyz.mean(axis=0), dtype=np.float64)


# ================================================================================ result types
class CompletionStatus(StrEnum):
    """``ok``: a completion time exists; ``not_applicable``: a failed episode (none by
    definition); ``gt_unavailable``: a success whose goal does not hold at the last sample."""

    ok = "ok"
    not_applicable = "not_applicable"
    gt_unavailable = "gt_unavailable"


@dataclass(frozen=True)
class CompletionResult:
    status: CompletionStatus
    time_sec: float | None
    index: int | None


@dataclass(frozen=True)
class StoredEvent:
    """A detector event at a stored time."""

    token: PhysicsEventType
    t_sec: float
    magnitude: float


@dataclass(frozen=True)
class FailureTimes:
    """Failure times of one episode.

    ``monitor_sec`` is the ground truth (the simulator's monitor onset, snapped to the stored
    axis); ``detector_sec`` is the detector's event time the audit compares ER with;
    ``detector_gap_candidate`` marks a failed episode the monitor flagged and the detector did not.
    """

    failure_mode: str
    monitor_sec: float | None
    monitor_key: str | None
    detector_sec: float | None
    detector_token: PhysicsEventType | None
    detector_gap_candidate: bool


@dataclass(frozen=True)
class EntityCounts:
    """Visible scene objects of a frame (D-3 ``count``): the target, distractors, obstacles and
    stack bases; never the robot, table, bin or shelf."""

    target: int
    distractors: int
    obstacles: int
    stack_bases: int

    @property
    def total(self) -> int:
        return self.target + self.distractors + self.obstacles + self.stack_bases


@dataclass(frozen=True)
class ContactPixel:
    """The projected gripper-target contact: pixel, its 0..1000 form and an in-image flag."""

    u: float
    v: float
    y: float
    x: float
    in_image: bool


# ================================================================================ frame truth
@dataclass(frozen=True, eq=False)
class FrameGroundTruth:
    """Ground truth of one frame: every entity with mask, box and visibility (module docs)."""

    frame: int
    t_sec: float
    step: int
    width: int
    height: int
    min_visible_px: int
    hit_dilation_px: float
    entities: tuple[EntityObservation, ...]
    geometry: GeometryConfig
    region_names: tuple[str, ...] = ()

    def entity(self, name: str) -> EntityObservation | None:
        for e in self.entities:
            if e.name == name:
                return e
        return None

    @property
    def target(self) -> EntityObservation | None:
        """The manipulated object (kind ``object``), even when it has no pixel in this frame."""
        for e in self.entities:
            if e.kind == "object":
                return e
        return None

    def counts(self) -> EntityCounts:
        """Visible (>= ``min_visible_px``) objects of the configured count kinds."""
        kinds = set(self.geometry.count_kinds)
        by: dict[str, int] = {}
        for e in self.entities:
            if e.visible and e.kind in kinds:
                by[e.kind] = by.get(e.kind, 0) + 1
        return EntityCounts(
            target=by.get("object", 0),
            distractors=by.get("distractor", 0),
            obstacles=by.get("obstacle", 0),
            stack_bases=by.get("stack_base", 0),
        )

    def point_hit(self, entity: str, y: float, x: float) -> bool:
        """Whether the ER point ``[y, x]`` (0..1000) is on ``entity`` dilated by the hit radius."""
        e = self.entity(entity)
        if e is None:
            return False
        u, v = normalized_to_pixel(y, x, self.height, self.width)
        return point_hit(e.mask, u, v, self.hit_dilation_px)

    def point_distance(self, entity: str, y: float, x: float) -> float | None:
        """Pixel distance from the ER point to the entity's nearest pixel (``None``: no pixel)."""
        e = self.entity(entity)
        if e is None:
            return None
        u, v = normalized_to_pixel(y, x, self.height, self.width)
        return distance_to_mask(e.mask, u, v)

    def truth_boxes(self) -> tuple[TruthBox, ...]:
        """Visible entities of the configured box kinds as ground-truth boxes."""
        kinds = set(self.geometry.box_truth_kinds)
        return tuple(
            TruthBox(box=e.box, family=e.family, name=e.name)
            for e in self.entities
            if e.visible and e.kind in kinds and e.box is not None
        )

    def match_boxes(self, boxes: Sequence[ERBox]) -> BoxMatchResult:
        """Hungarian IoU matching of returned boxes against :meth:`truth_boxes`."""
        returned = [
            ReturnedBox(box=box_to_pixel(b, self.width, self.height), label=b.label) for b in boxes
        ]
        return match_boxes(returned, self.truth_boxes(), self.geometry)

    def region_mask(self) -> BoolArr | None:
        """Pixels of the target region of the task (``None``: the task has no end target)."""
        if not self.region_names:
            return None
        out = np.zeros((self.height, self.width), dtype=np.bool_)
        for name in self.region_names:
            e = self.entity(name)
            if e is not None:
                out |= e.mask
        return out

    def blocker_mask(self) -> BoolArr:
        """Pixels of the obstacle and distractor entities (any pixel, visible or not)."""
        kinds = set(self.geometry.trajectory_blocker_kinds)
        out = np.zeros((self.height, self.width), dtype=np.bool_)
        for e in self.entities:
            if e.kind in kinds:
                out |= e.mask
        return out

    def validate_trajectory(self, steps: Sequence[ERTrajectoryStep]) -> TrajectoryChecks:
        """The 2D validity tests (D-3) of an ER trajectory on this frame."""
        ordered = sorted(steps, key=lambda s: s.step)
        points = (
            np.array([normalized_to_pixel(s.y, s.x, self.height, self.width) for s in ordered])
            if ordered
            else np.zeros((0, 2))
        )
        target = self.target
        start = (
            target.mask
            if target is not None
            else np.zeros((self.height, self.width), dtype=np.bool_)
        )
        return check_trajectory_2d(
            points,
            start_mask=start,
            end_mask=self.region_mask(),
            blocker_mask=self.blocker_mask(),
            dilation_px=self.hit_dilation_px,
            sample_px=float(self.geometry.trajectory_sample_px),
        )


# ======================================================================================= reader
class GroundTruthReader:
    """Ground truth of one episode (module docs). Build with :meth:`open` (lake) or
    :meth:`from_parts` (arrays in memory); use as a context manager."""

    def __init__(
        self,
        *,
        config: GtConfig,
        facts: EpisodeFacts,
        time_sec: F64,
        goal_spec: GoalSpec,
        goal_inputs: GoalInputs,
        phase_windows: Sequence[PhaseWindow],
        events_provider: Callable[[], Sequence[TimedPhysicsEvent]],
        frames: FrameSource | None,
        entity_map: GeomEntityMap | None,
        camera_service: CameraService | None,
    ) -> None:
        time = np.array(time_sec, dtype=np.float64, copy=True)
        if time.ndim != 1 or time.shape[0] < 1 or not bool(np.isfinite(time).all()):
            raise ValueError("time_sec must be 1-D, non-empty and finite")
        if time.shape[0] > 1 and not bool((np.diff(time) > 0.0).all()):
            raise ValueError("time_sec must be strictly increasing")
        if int(goal_inputs.time_sec.shape[0]) != int(time.shape[0]):
            raise ValueError(
                f"goal_inputs has {goal_inputs.time_sec.shape[0]} rows, time_sec has "
                f"{time.shape[0]}"
            )
        time.flags.writeable = False
        self._config = config
        self.facts = facts
        self._time: F64 = time
        self._goal_spec = goal_spec
        self._inputs = goal_inputs
        self._windows = tuple(phase_windows)
        self._events_provider = events_provider
        self._frames: FrameSource | None = frames
        self._entity_map = entity_map
        self._camera = camera_service
        self._goal: BoolArr | None = None
        self._completion: CompletionResult | None = None
        self._events: tuple[StoredEvent, ...] | None = None
        self._frame_cache: dict[int, FrameGroundTruth] = {}
        self._parts = {p.name: p for p in facts.layout_parts}
        self._closed = False

    # ---------------------------------------------------------------------------- builders
    @classmethod
    def from_parts(
        cls,
        *,
        config: GtConfig,
        facts: EpisodeFacts,
        time_sec: F64,
        goal_spec: GoalSpec,
        goal_inputs: GoalInputs,
        phase_windows: Sequence[PhaseWindow] = (),
        events: Sequence[TimedPhysicsEvent] = (),
        frames: FrameSource | None = None,
        entity_map: GeomEntityMap | None = None,
        camera_service: CameraService | None = None,
    ) -> GroundTruthReader:
        """A reader over arrays in memory. ``phase_windows`` and ``events`` use annotation
        seconds (relative to ``time_sec[0]``), as ``annotation.json`` and the detector do."""
        return cls(
            config=config,
            facts=facts,
            time_sec=time_sec,
            goal_spec=goal_spec,
            goal_inputs=goal_inputs,
            phase_windows=phase_windows,
            events_provider=lambda: tuple(events),
            frames=frames,
            entity_map=entity_map,
            camera_service=camera_service,
        )

    @classmethod
    def open(
        cls,
        lake: LakePaths | str,
        episode_id: str,
        *,
        config: GtConfig | None = None,
        camera: str | None = None,
        er_frames: KeyframeSet | None = None,
    ) -> GroundTruthReader:
        """Open one episode of the lake (read-only; nothing is written, nothing is rendered).

        ``er_frames`` replaces the stored Pass 2 frames (another size, or a frame Pass 2 never
        rendered). Raises :class:`ConfigMismatchError` when the stored config hashes differ from
        the current files and :class:`GtUnavailableError` for a task without a goal definition.
        """
        return _open_episode(
            lake if isinstance(lake, LakePaths) else LakePaths(root=lake),
            episode_id,
            load_gt_config() if config is None else config,
            camera,
            er_frames,
        )

    # --------------------------------------------------------------------------- lifecycle
    def close(self) -> None:
        """Drop the frame and model references (idempotent)."""
        self._closed = True
        self._frames = None
        self._camera = None
        self._frame_cache.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------------ basic access
    @property
    def config(self) -> GtConfig:
        return self._config

    @property
    def time_sec(self) -> F64:
        """The stored time axis (read-only)."""
        return self._time

    @property
    def episode_id(self) -> str:
        return self.facts.episode_id

    # --------------------------------------------------------------------------- temporal
    def goal_series(self) -> BoolArr:
        """``G(t)`` at every stored sample (cached)."""
        if self._goal is None:
            self._goal = goal_series(
                self._goal_spec, self._inputs, atol_sec=self._config.temporal.time_atol_sec
            )
        return self._goal

    def completion(self) -> CompletionResult:
        """The completion time (D-3): defined for ``task_success`` episodes only."""
        if self._completion is None:
            self._completion = self._compute_completion()
        return self._completion

    def _compute_completion(self) -> CompletionResult:
        if not self.facts.task_success:
            return CompletionResult(CompletionStatus.not_applicable, None, None)
        g = self.goal_series()
        tcfg = self._config.temporal
        idx = completion_index(g, self._time, hold_sec=tcfg.hold_sec, atol_sec=tcfg.time_atol_sec)
        if idx is None or not bool(g[-1]):
            return CompletionResult(CompletionStatus.gt_unavailable, None, None)
        return CompletionResult(CompletionStatus.ok, float(self._time[idx]), idx)

    def _snap(self, t_sec: float) -> float | None:
        if not self._config.temporal.failure_time_snap:
            return float(t_sec) if math.isfinite(t_sec) else None
        return snap_to_stored(self._time, t_sec, max_gap_sec=None)

    def detector_events(self) -> tuple[StoredEvent, ...]:
        """The detector's events at stored times (the annotation's events, recomputed)."""
        if self._events is None:
            self._events = _stored_events(self._time, self._events_provider())
        return self._events

    def first_event_time(self, token: PhysicsEventType) -> float | None:
        """Stored time of the first detector event of ``token`` (``None``: there is none)."""
        times = [e.t_sec for e in self.detector_events() if e.token is token]
        return min(times) if times else None

    def failure_times(self) -> FailureTimes:
        """Monitor onset (ground truth) and detector event time (audit) of the failure."""
        mode = self.facts.failure_mode
        ft_cfg = self._config.failure_time
        monitor = (
            None
            if self.facts.task_success
            else failure_time_from_metrics(self.facts.metrics, mode, ft_cfg)
        )
        monitor_sec = None if monitor is None else self._snap(monitor[1])
        monitor_key = None if monitor is None or monitor_sec is None else monitor[0]
        detected = (
            None
            if self.facts.task_success
            else detector_failure_time(self.detector_events(), mode, ft_cfg)
        )
        detector_sec = None if detected is None else detected[1]
        return FailureTimes(
            failure_mode=mode,
            monitor_sec=monitor_sec,
            monitor_key=monitor_key,
            detector_sec=detector_sec,
            detector_token=None if detected is None else detected[0],
            detector_gap_candidate=monitor_sec is not None and detected is None,
        )

    def object_position_at(self, step: int) -> F64:
        """World position (m) of the target object at stored step ``step`` (a copy)."""
        if not 0 <= step < self._time.shape[0]:
            raise ValueError(f"step {step} is outside 0..{self._time.shape[0] - 1}")
        return np.array(self._inputs.obj_pos_m[step], dtype=np.float64, copy=True)

    def _stored_index(self, t_sec: float) -> int:
        idx = int(np.searchsorted(self._time, t_sec, side="left"))
        if not math.isfinite(t_sec) or idx >= self._time.shape[0] or self._time[idx] != t_sec:
            raise ValueError(f"t = {t_sec!r} s is not a stored time value")
        return idx

    def progress_at(self, t_cut_sec: float) -> ProgressResult:
        """Ground-truth progress bucket at a cut whose last frame is at the stored ``t_cut_sec``.

        Raises:
            ValueError: ``t_cut_sec`` is not a stored time (invariant 2).
            GtUnavailableError: ``unknown_task_type`` or ``no_phase_window``.
        """
        step = self._stored_index(float(t_cut_sec))
        try:
            task = self._config.task(self.facts.task_type)
        except KeyError:
            raise GtUnavailableError("unknown_task_type", self.facts.task_type) from None
        t0 = float(self._time[0])
        windows = tuple(
            PhaseWindow(w.start_sec + t0, w.end_sec + t0, w.phase) for w in self._windows
        )
        losses = tuple(
            e.t_sec for e in self.detector_events() if e.token in self._config.progress.loss_events
        )
        push = self._push_state(step) if task.progress == "push" else None
        return progress_bucket(
            task=task,
            cfg=self._config.progress,
            t_cut_sec=float(t_cut_sec),
            completion_time_sec=self.completion().time_sec,
            windows=windows,
            loss_times_sec=losses,
            push=push,
            atol_sec=self._config.temporal.window_atol_sec,
        )

    def _push_state(self, step: int) -> PushProgress:
        f = self.facts
        if f.push_direction_rad is None or f.push_distance_m is None:
            raise GtUnavailableError("no_push_command", "push_slide without direction/distance")
        pos = np.asarray(self._inputs.obj_pos_m, dtype=np.float64)
        fraction = push_fraction(pos[0, :2], pos[step, :2], f.push_direction_rad, f.push_distance_m)
        toppled = False
        if self._goal_spec.check_tilt:
            tilt = np.asarray(self._inputs.obj_tilt_deg, dtype=np.float64)[: step + 1]
            toppled = bool((tilt > self._goal_spec.thresholds.push_topple_tilt_deg).any())
        return PushProgress(fraction=fraction, toppled=toppled)

    # ----------------------------------------------------------------------------- frames
    def _require_frames(self) -> FrameSource:
        if self._frames is None:
            raise GtUnavailableError("no_rendered_camera", self.facts.episode_id)
        return self._frames

    @property
    def has_frames(self) -> bool:
        return self._frames is not None

    @property
    def frame_count(self) -> int:
        return int(self._require_frames().timestamps_sec.shape[0])

    @property
    def frame_timestamps_sec(self) -> F64:
        """The persisted ``frame_timestamps_sec`` (stored times) of the frame source."""
        return self._require_frames().timestamps_sec

    def frame_step(self, j: int) -> int:
        """Index of frame ``j``'s step in the stored time axis."""
        return int(self._require_frames().step_index[self._check_frame(j)])

    def _check_frame(self, j: int) -> int:
        n = self.frame_count
        if not 0 <= j < n:
            raise ValueError(f"frame {j} is outside 0..{n - 1}")
        return int(j)

    def frame_index_at_time(self, t_sec: float) -> int:
        """Frame whose persisted timestamp equals ``t_sec`` exactly (``ValueError`` otherwise)."""
        stamps = self._require_frames().timestamps_sec
        idx = int(np.searchsorted(stamps, t_sec, side="left"))
        if not math.isfinite(t_sec) or idx >= stamps.shape[0] or stamps[idx] != t_sec:
            raise ValueError(f"t = {t_sec!r} s is not a stored frame timestamp")
        return idx

    def nearest_frame_index(self, t_sec: float) -> int:
        """Frame with the stored timestamp nearest to ``t_sec`` (ties: lowest; clamps)."""
        stamps = self._require_frames().timestamps_sec
        if not math.isfinite(t_sec):
            raise ValueError(f"t_sec must be finite, got {t_sec!r}")
        pos = int(np.searchsorted(stamps, t_sec, side="left"))
        lo, hi = max(pos - 1, 0), min(pos, stamps.shape[0] - 1)
        return lo if abs(float(stamps[lo]) - t_sec) <= abs(float(stamps[hi]) - t_sec) else hi

    def _family_of(self, name: str) -> str | None:
        geometry = self._config.geometry
        kind = entity_kind(name)
        if kind == "object":
            return label_family(name[len(_OBJECT_PREFIX) :], geometry)
        if kind in ("distractor", "stack_base"):
            part = self._parts.get(name)
            return label_family(part.shape, geometry) if part is not None else None
        return _KIND_FAMILY.get(kind)

    def frame_ground_truth(self, j: int) -> FrameGroundTruth:
        """Entities, masks, boxes and visibility of frame ``j`` (cached)."""
        frames = self._require_frames()
        idx = self._check_frame(j)
        cached = self._frame_cache.get(idx)
        if cached is not None:
            return cached
        if self._entity_map is None:
            raise GtUnavailableError("no_entity_map", self.facts.episode_id)
        geometry = self._config.geometry
        width, height = frames.width, frames.height
        min_px = scaled_min_visible_px(geometry, width, height)
        entity_image = self._entity_map.entity_index_image(frames.seg_frame(idx))
        entities = observe_entities(
            entity_image,
            self._entity_map.entity_names,
            min_visible_px=min_px,
            family_of=self._family_of,
        )
        result = FrameGroundTruth(
            frame=idx,
            t_sec=float(frames.timestamps_sec[idx]),
            step=int(frames.step_index[idx]),
            width=width,
            height=height,
            min_visible_px=min_px,
            hit_dilation_px=scaled_hit_dilation_px(geometry, width),
            entities=entities,
            geometry=geometry,
            region_names=target_region_entities(self.facts.task_type, self.facts.layout_parts),
        )
        self._frame_cache[idx] = result
        return result

    # ----------------------------------------------------------------- contact point, lift
    def _require_camera(self) -> CameraService:
        if self._camera is None:
            raise GtUnavailableError("no_camera_model", self.facts.episode_id)
        return self._camera

    def contact_pixel(self, j: int) -> ContactPixel | None:
        """Projected gripper-target contact at frame ``j``'s step: ``None`` without contact or when
        the point is not in front of the camera; ``in_image`` tells whether it lies in the image.
        The point is the projection of the mean of the active contacts' positions (D-2)."""
        frames = self._require_frames()
        idx = self._check_frame(j)
        camera = self._require_camera()
        step = int(frames.step_index[idx])
        xyz = camera.contact_world_xyz(step)
        if xyz is None or not bool(np.isfinite(xyz).all()):
            return None
        px: ProjectedPixel | None = project_point(
            xyz, camera.view_at(step, frames.width, frames.height)
        )
        if px is None:
            return None
        return ContactPixel(
            u=px.u,
            v=px.v,
            y=px.v / frames.height * 1000.0,
            x=px.u / frames.width * 1000.0,
            in_image=px.in_image,
        )

    def lift_point(self, j: int, y: float, x: float) -> F64 | None:
        """World point of the ER point ``[y, x]`` through frame ``j``'s stored depth (``None``
        where there is no depth measurement)."""
        frames = self._require_frames()
        idx = self._check_frame(j)
        depth = frames.depth_frame(idx)
        if depth is None:
            raise GtUnavailableError("no_depth", self.facts.episode_id)
        u, v = normalized_to_pixel(y, x, frames.height, frames.width)
        view = self._require_camera().view_at(
            int(frames.step_index[idx]), frames.width, frames.height
        )
        xyz = lift_pixel(depth, u, v, view)
        return xyz if bool(np.isfinite(xyz).all()) else None


# ===================================================================== opening a lake episode
def _open_episode(
    lake: LakePaths,
    episode_id: str,
    config: GtConfig,
    camera: str | None,
    er_frames: KeyframeSet | None,
) -> GroundTruthReader:
    doc = cast("Mapping[str, Any]", json.loads(read_bytes(str(lake.ground_truth(episode_id)))))
    facts = facts_from_ground_truth(doc)
    if facts.episode_id != episode_id:
        raise GroundTruthError(f"ground_truth.json of {episode_id} names another episode")
    try:
        task = config.task(facts.task_type)
    except KeyError:
        raise GtUnavailableError("unknown_task_type", facts.task_type) from None
    if config.temporal.verify_config_hashes:
        verify_config_hashes(
            facts,
            controller_sha256=controller_configs_sha256(),
            scenario_sha256=_current_scenario_sha256(facts.task_type),
        )
    cam_name = config.temporal.camera if camera is None else camera
    telemetry_uri = str(lake.telemetry_zarr(episode_id))
    with open_telemetry(telemetry_uri) as reader:
        time = np.array(reader.time, dtype=np.float64, copy=True)
        names = ("qpos", "qvel", "ctrl", "act")
        arrays = {n: np.asarray(reader.read_array(n)) for n in names}
        has_mocap = reader.has_array("mocap_pos")
        mocap_pos = np.asarray(reader.read_array("mocap_pos")) if has_mocap else None
        mocap_quat = np.asarray(reader.read_array("mocap_quat")) if has_mocap else None
        contact = np.asarray(reader.read_array("contact_summary"))
        timestep = float(reader.attrs.get("timestep_sec", 0.002))  # pyright: ignore[reportArgumentType]
        stamps = (
            reader.read_frame_timestamps(cam_name) if cam_name in reader.camera_names() else None
        )
    for name, arr in arrays.items():
        if not bool(np.isfinite(arr).all()):
            raise GroundTruthError(f"{episode_id}: non-finite {name} in telemetry")
    state = TelemetryState.from_arrays(
        time,
        qpos=arrays["qpos"],
        qvel=arrays["qvel"],
        ctrl=arrays["ctrl"],
        act=arrays["act"],
        mocap_pos=mocap_pos,
        mocap_quat=mocap_quat,
        timestep_sec=timestep,
    )
    model = load_episode_model(lake, episode_id)
    obj_qadr, obj_dadr = _free_joint_addresses(model, facts.object_body)
    qpos, qvel = arrays["qpos"], arrays["qvel"]
    bases = (
        [p.name for p in facts.layout_parts if p.kind == "stack_base"]
        if task.goal == "stack"
        else []
    )
    base_pos = np.zeros((time.shape[0], len(bases), 3))
    base_tilt = np.zeros((time.shape[0], len(bases)))
    for k, name in enumerate(bases):
        qadr, _ = _free_joint_addresses(model, name)
        base_pos[:, k, :] = qpos[:, qadr : qadr + 3]
        base_tilt[:, k] = tilt_deg_from_quaternion(qpos[:, qadr + 3 : qadr + 7])
    inputs = GoalInputs(
        time_sec=time,
        obj_pos_m=np.asarray(qpos[:, obj_qadr : obj_qadr + 3], dtype=np.float64),
        obj_vel_mps=np.asarray(qvel[:, obj_dadr : obj_dadr + 3], dtype=np.float64),
        obj_tilt_deg=tilt_deg_from_quaternion(qpos[:, obj_qadr + 3 : obj_qadr + 7]),
        ee_contact=np.asarray(contact[:, _COL_EE_CONTACT] > 0.5, dtype=np.bool_),
        base_pos_m=base_pos,
        base_tilt_deg=base_tilt,
    )
    from robosearch.sim.robot_descriptor import load_robot_descriptor

    table_z = float(load_robot_descriptor(facts.robot_model).table_top_z_m)
    spec = build_goal_spec(
        facts,
        task,
        read_goal_thresholds(facts.robot_model),
        table_top_z_m=table_z,
        start_pos_m=inputs.obj_pos_m[0],
    )
    support = None if facts.place_height_m is None else facts.place_height_m - table_z
    frames = _open_frames(lake, episode_id, cam_name, er_frames, stamps, time)
    classification = classify_for_episode(model, facts.robot_model, facts.target_slot)
    entity_map = build_geom_entity_map(model)
    return GroundTruthReader(
        config=config,
        facts=facts,
        time_sec=time,
        goal_spec=spec,
        goal_inputs=inputs,
        phase_windows=_read_windows(lake, episode_id),
        events_provider=lambda: _detect_events(telemetry_uri, support),
        frames=frames,
        entity_map=entity_map,
        camera_service=MujocoCameraService(model, state, classification, cam_name),
    )


def _stored_events(time: F64, events: Sequence[TimedPhysicsEvent]) -> tuple[StoredEvent, ...]:
    """Detector events (annotation seconds, relative to ``time[0]``) at stored times."""
    t0 = float(time[0])
    out: list[StoredEvent] = []
    for e in events:
        snapped = snap_to_stored(time, t0 + e.t_sec, max_gap_sec=None)
        out.append(
            StoredEvent(
                token=e.token,
                t_sec=snapped if snapped is not None else t0 + e.t_sec,
                magnitude=float(e.magnitude),
            )
        )
    return tuple(out)


def detector_event_times(lake: LakePaths | str, episode_id: str) -> tuple[float, ...]:
    """Stored times (s) of the detector events of one lake episode, in detector order.

    A light accessor for consumers that need only *when* events happened (the frames-only ER
    judge's event-first frame rule). It reads ``ground_truth.json`` and the telemetry and runs the
    detector exactly as :meth:`GroundTruthReader.detector_events` does, but it builds no goal
    specification and therefore does NOT verify ``controller_configs_sha256`` /
    ``scenario_config_sha256``: the events depend on the stored telemetry, the pipeline's physics
    event config and the stored place height, never on the goal thresholds of the controller and
    scenario files. Every consumer that scores a goal predicate must keep using
    :meth:`GroundTruthReader.open`, which fails closed on a missing or differing hash.
    """
    lake_paths = lake if isinstance(lake, LakePaths) else LakePaths(root=lake)
    doc = cast(
        "Mapping[str, Any]", json.loads(read_bytes(str(lake_paths.ground_truth(episode_id))))
    )
    facts = facts_from_ground_truth(doc)
    if facts.episode_id != episode_id:
        raise GroundTruthError(f"ground_truth.json of {episode_id} names another episode")
    telemetry_uri = str(lake_paths.telemetry_zarr(episode_id))
    with open_telemetry(telemetry_uri) as reader:
        time = np.array(reader.time, dtype=np.float64, copy=True)
    if time.ndim != 1 or time.shape[0] < 1 or not bool(np.isfinite(time).all()):
        raise GroundTruthError(f"{episode_id}: the stored time axis is not 1-D, non-empty, finite")
    support: float | None = None
    if facts.place_height_m is not None:
        from robosearch.sim.robot_descriptor import load_robot_descriptor

        support = facts.place_height_m - float(
            load_robot_descriptor(facts.robot_model).table_top_z_m
        )
    return tuple(e.t_sec for e in _stored_events(time, _detect_events(telemetry_uri, support)))


def _free_joint_addresses(model: Any, body_name: str) -> tuple[int, int]:
    """``(qpos address, dof address)`` of the free joint of a body of the stored model."""
    try:
        body = int(model.body(body_name).id)
    except KeyError:
        raise GroundTruthError(f"the stored model has no body {body_name!r}") from None
    jnt = int(model.body_jntadr[body])
    if jnt < 0 or int(model.jnt_type[jnt]) != _MJ_JOINT_FREE:
        raise GroundTruthError(f"body {body_name!r} has no free joint")
    return int(model.jnt_qposadr[jnt]), int(model.jnt_dofadr[jnt])


def _open_frames(
    lake: LakePaths,
    episode_id: str,
    camera: str,
    er_frames: KeyframeSet | None,
    stamps: F64 | None,
    time: F64,
) -> FrameSource | None:
    if er_frames is not None:
        return KeyframeFrames(er_frames)
    seg_uri = str(lake.video(episode_id, camera, "seg"))
    if stamps is None or not exists(seg_uri):
        return None
    depth_uri = str(lake.video(episode_id, camera, "depth"))
    return StoredFrames(
        camera=camera,
        timestamps_sec=stamps,
        time_sec=time,
        seg_uri=seg_uri,
        depth_uri=depth_uri if exists(depth_uri) else None,
    )


def _read_windows(lake: LakePaths, episode_id: str) -> tuple[PhaseWindow, ...]:
    record = AnnotationStore(lake).read(episode_id)
    if record is None:
        return ()
    phases = sorted(
        (s for s in record.segments if s.segment_type is SegmentType.event_phase),
        key=lambda s: s.start_sec,
    )
    return tuple(
        PhaseWindow(s.start_sec, s.end_sec, s.phase_label) for s in phases if s.phase_label
    )


def _detect_events(
    telemetry_uri: str, support_height_m: float | None
) -> tuple[TimedPhysicsEvent, ...]:
    """The detector's events of the episode (the same call as ``annotate_episode``)."""
    with open_telemetry(telemetry_uri) as reader:
        arrays: dict[str, NDArray[Any]] = {
            "time": np.array(reader.time, dtype=np.float64, copy=True),
            "contact_summary": reader.read_array("contact_summary"),
            "canonical": reader.read_array("canonical"),
        }
    config = default_physics_event_config()
    events = (
        detect_episode_events(arrays, config)
        if support_height_m is None
        else detect_episode_events(arrays, config, support_height_m=support_height_m)
    )
    return tuple(events)
