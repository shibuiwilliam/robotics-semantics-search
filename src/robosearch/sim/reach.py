"""Plan feasibility geometry of ER-planned rollouts: IK reachability and static path clearance.

L2 (``sim``), ADR-0023 A-22 blocking checks (d) and (e). Kinematics only: no renderer, no GL
context, no physics step, no randomness; safe in any process. The plan stage (``pipeline``) calls
:func:`check_reachability` and :func:`check_path_clearance`; depth validity, workspace bounds and
the surface band (checks a to c) are plain arithmetic over the boxes and tolerances of
:mod:`robosearch.sim.controllers.workspace` and live in the plan stage. Frame ``world``; SI units.

**Reachability.** Which hover pose a plan point stands for is not guessed: the function builds the
scripted program of the task from the true scene (the same ``build_program`` the controller runs)
and reads its heights, so the check cannot drift from the controller:

* ``pick`` -> the ``approach`` target height (grasp height + hover height);
* ``via`` and ``place`` -> the ``lift`` target height (the transit height).

From the robot's home configuration the existing
:class:`~robosearch.sim.controllers.ik.DifferentialIK` (the controller's own damped-least-squares
step, gains, joint-limit margin and tool-down orientation) is iterated waypoint after waypoint with
the joints set directly (no dynamics): ``q := q_cmd`` after every step, then ``mj_kinematics`` and
``mj_comPos``. The iteration budget per waypoint is the controller's own move budget
(``timeout_factor * nominal + settle_timeout_sec``, the nominal time being distance over
``approach_speed_mps``). A waypoint is reached when the tool-site error is within the tolerance
(``workspace.yaml`` ``ik_tolerance_m``, 0.01 m) and the rotation error within ``rot_tol_rad``;
``DifferentialIK`` clips the joints to their range minus ``joint_limit_margin_rad``, so a target
that needs a joint beyond the margin is not reached. A non-finite point is never reached.

**Path clearance.** A transit segment at the carried object's height crosses an obstacle or
distractor when its xy distance to the part's footprint circle (horizontal bounding radius) is
below ``radius + margin`` and the part's top (+ margin) is above the carried object's bottom. The
margin is ``workspace.yaml`` ``path_margin_m`` (0.02 m). Parts come from the scenario layout or
from the Pass 0 scene facts.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco
from robosearch.sim._mjcf.scenario_parts import (
    ScenarioLayout,
    geom_half_height_m,
    geom_horizontal_radius_m,
    scenario_descriptor,
)
from robosearch.sim._pass0.facts import SceneFacts
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob, compile_job_scene
from robosearch.sim.controllers import ControllerParams, make_controller
from robosearch.sim.controllers.fsm import MoveStep, ProgramController
from robosearch.sim.controllers.ik import DifferentialIK, rotation_error
from robosearch.sim.controllers.registry import controller_config_for
from robosearch.sim.controllers.tasks import SceneTask, load_task_library
from robosearch.sim.controllers.workspace import load_workspace_library
from robosearch.sim.mjcf_builder import SceneParams, build_scene, load_model
from robosearch.sim.robot_descriptor import load_robot_descriptor

__all__ = [
    "Obstacle",
    "PathClearanceReport",
    "ReachWaypoint",
    "ReachabilityReport",
    "WaypointReach",
    "check_job_reachability",
    "check_path_clearance",
    "check_reachability",
    "obstacles_from_facts",
    "obstacles_from_layout",
]

type Vec = NDArray[np.float64]

_PATH_KINDS: Final[frozenset[str]] = frozenset({"obstacle", "distractor"})
_DEFAULT_DT_SEC: Final[float] = 0.02
_MAX_ITERATIONS: Final[int] = 5000


# ------------------------------------------------------------------------------- reachability
@dataclass(frozen=True)
class ReachWaypoint:
    """One plan point to check: its kind and its world xy (the height is the controller's)."""

    kind: Literal["pick", "via", "place"]
    xy_m: tuple[float, float]


@dataclass(frozen=True)
class WaypointReach:
    """The outcome of one waypoint: the hover pose tried and how close the IK came."""

    kind: str
    xy_m: tuple[float, float]
    z_m: float  # tool-site height of the hover pose
    position_error_m: float  # inf for a non-finite point
    rotation_error_rad: float
    reached: bool


@dataclass(frozen=True)
class ReachabilityReport:
    """Per-waypoint results (plan order), the first failure and the heights of the program.

    ``carried_bottom_z_m`` is the height of the carried object's lowest point during transit
    (input of :func:`check_path_clearance`).
    """

    results: tuple[WaypointReach, ...]
    pick_hover_z_m: float
    transit_z_m: float
    carried_bottom_z_m: float

    @property
    def ok(self) -> bool:
        return all(r.reached for r in self.results)

    @property
    def first_failure(self) -> int | None:
        return next((i for i, r in enumerate(self.results) if not r.reached), None)

    @property
    def worst_error_m(self) -> float:
        return max((r.position_error_m for r in self.results), default=0.0)


def check_reachability(
    robot_model: str,
    scene_params: SceneParams | None,
    waypoints: Sequence[ReachWaypoint],
    *,
    task_type: str,
    layout: ScenarioLayout | None = None,
    seed: int = 0,
    dt_sec: float = _DEFAULT_DT_SEC,
    tolerance_m: float | None = None,
) -> ReachabilityReport:
    """Inverse-kinematics reachability of the plan's hover poses (module docs).

    ``scene_params`` and ``layout`` describe the scene (``scene_params.object_shape`` must equal
    the layout's target shape; ``layout=None`` is a legacy scene). ``waypoints`` are in plan order
    (pick, via points, place). ``tolerance_m`` defaults to ``workspace.yaml`` ``ik_tolerance_m``.

    Raises:
        KeyError: no controller for ``(robot_model, task_type)``.
        ValueError: an invalid scene, ``dt_sec`` not positive, or an unknown robot.
    """
    if not (math.isfinite(dt_sec) and dt_sec > 0.0):
        raise ValueError(f"dt_sec must be finite and > 0, got {dt_sec!r}")
    params = SceneParams() if scene_params is None else scene_params
    tol = load_workspace_library().ik_tolerance_m if tolerance_m is None else tolerance_m
    mj: Any = import_mujoco()
    built = build_scene(robot_model, params, layout=layout)
    model: Any = load_model(built)
    desc = load_robot_descriptor(robot_model)
    if layout is not None:
        desc = scenario_descriptor(desc, layout)
    cfg = controller_config_for(robot_model)
    if cfg is None:
        raise KeyError(f"no controller config for {robot_model!r}")

    data: Any = mj.MjData(model)
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe))
    if key >= 0:
        mj.mj_resetDataKeyframe(model, data, key)
    else:
        mj.mj_resetData(model, data)
    mj.mj_forward(model, data)

    scene = None if layout is None else SceneTask.from_layout(layout, load_task_library())
    controller_params = ControllerParams(target_object=params.object_shape)
    scripted = make_controller(
        robot_model,
        task_type,
        controller_params,
        np.random.default_rng(seed),
        desc=desc,
        scene=scene,
    )
    if not isinstance(scripted, ProgramController):
        raise TypeError("the scripted controller of the task is not a program controller")
    scripted.reset(model, data, np.random.default_rng(seed))
    program = scripted.program
    approach = next(s for s in program if isinstance(s, MoveStep) and s.name == "approach")
    lift = next(s for s in program if isinstance(s, MoveStep) and s.name == "lift")
    pick_z, transit_z = float(approach.target_m[2]), float(lift.target_m[2])
    obj_z = float(data.xpos[int(model.body(desc.objects[params.object_shape].body).id)][2])
    rest_offset = obj_z - float(desc.table_top_z_m)
    carried_bottom = transit_z - float(cfg.motion.grasp_z_offset_m) - rest_offset

    # restart from the home configuration (the controller's reset only forwarded)
    if key >= 0:
        mj.mj_resetDataKeyframe(model, data, key)
    else:
        mj.mj_resetData(model, data)
    joint_ids = np.array([int(model.joint(j).id) for j in desc.arm_joints], dtype=np.intp)
    qadr = np.asarray(model.jnt_qposadr, dtype=np.intp)[joint_ids]
    ee_site = int(model.site(desc.ee_site).id)
    ik = DifferentialIK(
        model, ee_site, joint_ids, cfg.ik, np.asarray(desc.home_arm_qpos, dtype=np.float64)
    )
    r_des: Vec = np.asarray(cfg.tool_down_rotation, dtype=np.float64).reshape(3, 3)
    gain = controller_params.ik_gain_per_sec
    speed = controller_params.approach_speed_mps

    def kinematics() -> None:
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)

    kinematics()
    q_cmd: Vec = ik.joint_positions(data)
    results: list[WaypointReach] = []
    for wp in waypoints:
        z = pick_z if wp.kind == "pick" else transit_z
        x, y = float(wp.xy_m[0]), float(wp.xy_m[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            results.append(WaypointReach(wp.kind, wp.xy_m, z, math.inf, math.inf, False))
            continue
        target: Vec = np.array([x, y, z], dtype=np.float64)
        start, _ = ik.site_pose(data)
        move_sec = max(float(np.linalg.norm(target - start)) / speed, cfg.motion.min_move_sec)
        budget_sec = cfg.motion.timeout_factor * move_sec + cfg.motion.settle_timeout_sec
        n_iter = min(_MAX_ITERATIONS, max(1, math.ceil(budget_sec / dt_sec)))
        pos_err, rot_err = math.inf, math.inf
        for _ in range(n_iter):
            pos, rot = ik.site_pose(data)
            pos_err = float(np.linalg.norm(target - pos))
            rot_err = float(np.linalg.norm(rotation_error(rot, r_des)))
            if pos_err <= tol and rot_err <= cfg.motion.rot_tol_rad:
                break
            q_cmd, _dq = ik.step(model, data, q_cmd, target, r_des, np.zeros(3), dt_sec, gain)
            data.qpos[qadr] = q_cmd
            kinematics()
        else:
            pos, rot = ik.site_pose(data)
            pos_err = float(np.linalg.norm(target - pos))
            rot_err = float(np.linalg.norm(rotation_error(rot, r_des)))
        reached = pos_err <= tol and rot_err <= cfg.motion.rot_tol_rad
        results.append(WaypointReach(wp.kind, (x, y), z, pos_err, rot_err, reached))
    return ReachabilityReport(
        results=tuple(results),
        pick_hover_z_m=pick_z,
        transit_z_m=transit_z,
        carried_bottom_z_m=float(carried_bottom),
    )


def check_job_reachability(
    config: Pass1Config,
    job: EpisodeJob,
    waypoints: Sequence[ReachWaypoint],
    *,
    dt_sec: float = _DEFAULT_DT_SEC,
    tolerance_m: float | None = None,
) -> ReachabilityReport:
    """:func:`check_reachability` for a corpus slot: scene, layout and task come from ``job``.

    The plan stage knows a slot as ``(Pass1Config, EpisodeJob)`` (``sim.pass0.pass0_slots``); this
    rebuilds the scene exactly as Pass 1 does (``compile_job_scene``) and checks the plan points.
    """
    scene = compile_job_scene(job, config)
    layout = None if scene.scenario is None else scene.scenario.layout
    return check_reachability(
        str(job.params["robot_model"]),
        scene.scene_params,
        waypoints,
        task_type=str(job.params["task_type"]),
        layout=layout,
        seed=job.seed,
        dt_sec=dt_sec,
        tolerance_m=tolerance_m,
    )


# --------------------------------------------------------------------------- path clearance
@dataclass(frozen=True)
class Obstacle:
    """A part that can block a transit: footprint circle and top height (world frame)."""

    name: str
    centre_xy_m: tuple[float, float]
    radius_m: float
    top_z_m: float


@dataclass(frozen=True)
class PathClearanceReport:
    """Blocked segments: ``(segment index, obstacle name)``; segment ``i`` joins point ``i`` and
    ``i + 1`` of the transit polyline."""

    blocked: tuple[tuple[int, str], ...]
    min_clearance_m: float  # smallest xy clearance to a relevant obstacle (inf if none)

    @property
    def ok(self) -> bool:
        return not self.blocked


def obstacles_from_layout(layout: ScenarioLayout) -> tuple[Obstacle, ...]:
    """``obstacle_<n>`` and ``distractor_<n>`` parts of a scenario layout."""
    out: list[Obstacle] = []
    for part in layout.parts:
        if part.kind not in _PATH_KINDS:
            continue
        radius = geom_horizontal_radius_m(part.shape, part.size_m)
        top = float(part.pos_m[2]) + geom_half_height_m(part.shape, part.size_m)
        out.append(
            Obstacle(
                part.name,
                (float(part.pos_m[0]), float(part.pos_m[1])),
                float(radius),
                float(top),
            )
        )
    return tuple(out)


def obstacles_from_facts(facts: SceneFacts) -> tuple[Obstacle, ...]:
    """The same obstacles from the Pass 0 scene facts (no layout needed)."""
    out: list[Obstacle] = []
    for e in facts.entities:
        if e.kind not in _PATH_KINDS or e.size_m is None:
            continue
        radius = geom_horizontal_radius_m(e.shape, e.size_m)
        top = float(e.pos_m[2]) + geom_half_height_m(e.shape, e.size_m)
        out.append(Obstacle(e.name, (float(e.pos_m[0]), float(e.pos_m[1])), float(radius), top))
    return tuple(out)


def _segment_distance(p: Vec, a: Vec, b: Vec) -> float:
    """Distance from point ``p`` to the segment ``a``-``b`` (all ``(2,)``)."""
    ab = b - a
    denom = float(ab @ ab)
    t = 0.0 if denom <= 0.0 else float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def check_path_clearance(
    points_xy_m: Sequence[tuple[float, float]],
    obstacles: Sequence[Obstacle],
    *,
    carried_bottom_z_m: float,
    margin_m: float | None = None,
) -> PathClearanceReport:
    """Whether any transit segment of the polyline ``points_xy_m`` crosses an obstacle.

    ``points_xy_m`` is the transit polyline in plan order (pick, via points, place). An obstacle
    blocks a segment when its footprint circle expanded by ``margin_m`` (default
    ``workspace.yaml`` ``path_margin_m``) touches the segment in xy and its top, raised by the
    margin, is above ``carried_bottom_z_m``. A polyline with fewer than two points has no
    segment.
    """
    margin = load_workspace_library().path_margin_m if margin_m is None else margin_m
    pts = [np.asarray(p, dtype=np.float64) for p in points_xy_m]
    blocked: list[tuple[int, str]] = []
    clearance = math.inf
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        for ob in obstacles:
            if ob.top_z_m + margin <= carried_bottom_z_m:
                continue  # the carried object passes above it
            gap = (
                _segment_distance(np.asarray(ob.centre_xy_m, dtype=np.float64), a, b) - ob.radius_m
            )
            clearance = min(clearance, gap)
            if gap < margin:
                blocked.append((i, ob.name))
    return PathClearanceReport(blocked=tuple(blocked), min_clearance_m=float(clearance))
