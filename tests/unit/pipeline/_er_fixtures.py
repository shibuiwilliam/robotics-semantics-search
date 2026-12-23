"""Tiny deterministic synthetic episodes for the ER ground-truth tests (no lake, no MuJoCo).

Everything is built with NumPy from an explicit ``np.random.Generator`` (invariant 9). The time
axis is deliberately irregular (``t[i] != i * dt``) so a test fails if the code ever does index
arithmetic instead of using the stored ``time`` (invariant 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._er import (
    ArrayFrames,
    EpisodeFacts,
    GoalInputs,
    GoalSpec,
    GoalThresholds,
    GroundTruthReader,
    GtConfig,
    LayoutPart,
    PhaseWindow,
    load_gt_config,
)
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel
from robosearch.sim.camera import (
    CameraIntrinsics,
    CameraPose,
    CameraView,
    GeomEntityMap,
)

F64 = NDArray[np.float64]
FloatArr = NDArray[np.floating[Any]]
BoolArr = NDArray[np.bool_]

TABLE_TOP_Z_M: Final[float] = 0.4005
EPISODE_ID: Final[str] = "01KB3W4W0KHD0FKY7GT3Q1EV48"
WIDTH: Final[int] = 320
HEIGHT: Final[int] = 240


def thresholds() -> GoalThresholds:
    """The goal thresholds of ``configs/sim`` (values copied; the real loader is tested apart)."""
    return GoalThresholds(
        place_tol_m=0.05,
        rest_height_tol_m=0.01,
        rest_speed_mps=0.05,
        hold_min_height_m=0.05,
        lifted_height_m=0.03,
        grasp_confirm_sec=0.1,
        contact_loss_sec=0.1,
        bin_footprint_margin_m=0.01,
        shelf_place_tol_m=0.04,
        shelf_rest_height_tol_m=0.01,
        stack_centre_tol_m=0.02,
        stack_rest_height_tol_m=0.01,
        stack_base_displacement_max_m=0.02,
        stack_base_tilt_max_deg=30.0,
        push_place_tol_m=0.035,
        push_success_tilt_max_deg=30.0,
        push_topple_tilt_deg=45.0,
    )


def irregular_time(n: int, *, dt: float = 0.002, seed: int = 11) -> F64:
    """Strictly increasing float64 axis from 0 with steps ``dt * U(0.9, 1.1)`` (seeded)."""
    rng = np.random.default_rng(seed)
    steps = dt * rng.uniform(0.9, 1.1, size=n - 1)
    return np.concatenate([[0.0], np.cumsum(steps)])


def goal_inputs(
    time_sec: FloatArr,
    pos: FloatArr,
    *,
    contact: BoolArr | None = None,
    tilt: FloatArr | None = None,
    base_pos: FloatArr | None = None,
    base_tilt: FloatArr | None = None,
) -> GoalInputs:
    """GoalInputs with the velocity taken from the position (``np.gradient`` over the time)."""
    t = len(time_sec)
    vel = np.gradient(pos, time_sec, axis=0)
    return GoalInputs(
        time_sec=time_sec,
        obj_pos_m=pos,
        obj_vel_mps=vel,
        obj_tilt_deg=np.zeros(t) if tilt is None else tilt,
        ee_contact=np.zeros(t, dtype=np.bool_) if contact is None else contact,
        base_pos_m=np.zeros((t, 0, 3)) if base_pos is None else base_pos,
        base_tilt_deg=np.zeros((t, 0)) if base_tilt is None else base_tilt,
    )


def _interp(time_sec: F64, knots: Sequence[tuple[float, float]]) -> F64:
    xs = np.array([k[0] for k in knots])
    ys = np.array([k[1] for k in knots])
    return np.asarray(np.interp(time_sec, xs, ys), dtype=np.float64)


@dataclass(frozen=True)
class PickPlaceTrace:
    """A synthetic successful pick-and-place: grasp at 1.0, release at 3.5 (``contact`` ends)."""

    time_sec: F64
    pos: F64
    contact: BoolArr
    place_xy: tuple[float, float] = (0.40, 0.20)
    last_contact_sec: float = 3.5


def pick_place_trace(
    *, duration: float = 6.0, seed: int = 11, drop_at_end: bool = False
) -> PickPlaceTrace:
    """Object rests, is lifted (1..2 s), carried (2..3 s), lowered (3..3.5 s), released, at rest.

    ``drop_at_end`` pushes the object off the place point in the last second (goal false at the
    end although it held earlier).
    """
    n = int(duration / 0.002)
    time_sec = irregular_time(n, seed=seed)
    z0, zl = 0.4305, 0.55
    x = _interp(time_sec, [(0.0, 0.55), (2.0, 0.55), (3.0, 0.40), (duration + 1, 0.40)])
    y = _interp(time_sec, [(0.0, -0.12), (2.0, -0.12), (3.0, 0.20), (duration + 1, 0.20)])
    z = _interp(
        time_sec, [(0.0, z0), (1.0, z0), (2.0, zl), (3.0, zl), (3.5, z0), (duration + 1, z0)]
    )
    if drop_at_end:
        x = np.where(time_sec > duration - 1.0, 0.0, x)
    contact = (time_sec >= 1.0) & (time_sec <= 3.5)
    return PickPlaceTrace(time_sec, np.stack([x, y, z], axis=1), np.asarray(contact))


# ---------------------------------------------------------------------------------- the reader
ENTITY_NAMES: Final[tuple[str, ...]] = (
    "object_cylinder",  # 0 target
    "table_top",  # 1
    "robot",  # 2
    "distractor_1",  # 3
    "obstacle_1",  # 4
    "bin",  # 5
    "floor",  # 6
)


def entity_map() -> GeomEntityMap:
    """One geom per entity: segmentation id k is entity k."""
    return GeomEntityMap(
        entity_names=ENTITY_NAMES, geom_entity=np.arange(len(ENTITY_NAMES), dtype=np.int32)
    )


def seg_frame(**rects: tuple[int, int, int, int]) -> NDArray[np.int32]:
    """``(H, W)`` frame of -1 with rectangles ``name=(row0, row1, col0, col1)`` of entity ids."""
    out = np.full((HEIGHT, WIDTH), -1, dtype=np.int32)
    for name, (r0, r1, c0, c1) in rects.items():
        out[r0:r1, c0:c1] = ENTITY_NAMES.index(name)
    return out


def camera_view() -> CameraView:
    """Camera 1 m above the origin looking straight down (identity rotation), fovy 45 deg."""
    pose = CameraPose(position=np.array([0.0, 0.0, 1.0]), rotation=np.eye(3))
    return CameraView(
        "third_person_cam", CameraIntrinsics.from_fovy(45.0, width=WIDTH, height=HEIGHT), pose
    )


@dataclass
class FakeCameraService:
    """Camera service double: a fixed view, an optional contact point per step."""

    contact_by_step: dict[int, F64] = field(default_factory=lambda: {})
    calls: list[int] = field(default_factory=lambda: [])

    def view_at(self, step: int, width: int, height: int) -> CameraView:
        self.calls.append(step)
        return camera_view()

    def contact_world_xyz(self, step: int) -> F64 | None:
        return self.contact_by_step.get(step)


def layout_parts() -> tuple[LayoutPart, ...]:
    return (
        LayoutPart("obstacle_1", "obstacle", "box", (0.5, 0.0, 0.45), (0.04, 0.04, 0.05)),
        LayoutPart("distractor_1", "distractor", "sphere", (0.6, 0.0, 0.43), (0.03,), free=True),
        LayoutPart("bin", "bin", "box", (0.4, 0.2, 0.4), (0.08, 0.08, 0.06, 0.006, 0.006)),
    )


def facts(
    *,
    task_type: str = "pick_and_place",
    task_success: bool = True,
    failure_mode: str = "none",
    metrics: dict[str, float] | None = None,
    parts: tuple[LayoutPart, ...] = (),
    place_xy: tuple[float, float] | None = (0.40, 0.20),
) -> EpisodeFacts:
    return EpisodeFacts(
        episode_id=EPISODE_ID,
        task_type=task_type,
        robot_model="franka_panda",
        task_success=task_success,
        failure_mode=failure_mode,
        object_body="object_cylinder",
        target_shape="cylinder",
        target_slot="cylinder",
        metrics={} if metrics is None else metrics,
        layout_parts=parts,
        place_xy_m=place_xy,
    )


def place_spec() -> GoalSpec:
    return GoalSpec(kind="place", thresholds=thresholds(), place_xy_m=(0.40, 0.20))


def default_windows() -> tuple[PhaseWindow, ...]:
    return (
        PhaseWindow(0.0, 1.0, PhaseLabel.APPROACH),
        PhaseWindow(1.0, 1.2, PhaseLabel.CONTACT),
        PhaseWindow(1.2, 2.5, PhaseLabel.GRASP_LIFT),
        PhaseWindow(2.5, 3.5, PhaseLabel.MANIPULATE),
        PhaseWindow(3.5, 6.0, PhaseLabel.RELEASE),
    )


def make_reader(
    *,
    trace: PickPlaceTrace | None = None,
    task_success: bool = True,
    failure_mode: str = "none",
    metrics: dict[str, float] | None = None,
    events: Sequence[TimedPhysicsEvent] = (),
    windows: Sequence[PhaseWindow] | None = None,
    frames: ArrayFrames | None = None,
    camera: FakeCameraService | None = None,
    parts: tuple[LayoutPart, ...] = (),
    config: GtConfig | None = None,
    task_type: str = "pick_and_place",
) -> GroundTruthReader:
    """A reader over a synthetic pick-and-place episode (no lake)."""
    tr = pick_place_trace() if trace is None else trace
    return GroundTruthReader.from_parts(
        config=load_gt_config() if config is None else config,
        facts=facts(
            task_type=task_type,
            task_success=task_success,
            failure_mode=failure_mode,
            metrics=metrics,
            parts=parts,
        ),
        time_sec=tr.time_sec,
        goal_spec=place_spec(),
        goal_inputs=goal_inputs(tr.time_sec, tr.pos, contact=tr.contact),
        phase_windows=default_windows() if windows is None else tuple(windows),
        events=tuple(events),
        frames=frames,
        entity_map=entity_map() if frames is not None else None,
        camera_service=camera,
    )


def make_frames(
    time_sec: F64,
    steps: Sequence[int],
    segs: Sequence[NDArray[np.int32]],
    depth_mm: NDArray[np.uint16] | None = None,
) -> ArrayFrames:
    """Frames at the given stored steps: timestamps are exactly ``time_sec[steps]``."""
    idx = np.asarray(steps, dtype=np.int64)
    depth = (
        np.full((len(segs), HEIGHT, WIDTH), 1000, dtype=np.uint16) if depth_mm is None else depth_mm
    )
    return ArrayFrames(
        camera="third_person_cam",
        timestamps_sec=time_sec[idx],
        step_index=idx,
        seg=np.stack(segs, axis=0),
        depth_mm=depth,
    )


def event(token: PhysicsEventType, t_sec: float) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=t_sec, token=token, magnitude=1.0)
