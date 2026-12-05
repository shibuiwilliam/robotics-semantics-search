"""Phase 6 scenario controllers and outcome goals (ADR-0021 D-2; task P6-A3).

Covers the registry entries, the widened ``target_object``, ``tasks.yaml``, the scene-place and
push program geometry, scripted successes on clean parameters, and the normative failure mapping
of the new goals (collapse / topple -> ``drop``, missed target -> ``timeout``, environment parts ->
``OTHER_OBJECT`` -> ``collision``) at the monitor level with teleported states. The legacy goals
keep their metrics and classification (the existing controller tests cover their behaviour).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.schemas.episode import FailureMode
from robosearch.sim import import_mujoco
from robosearch.sim._collision import (
    CLS_ARM,
    CLS_FINGER,
    CLS_HAND,
    CLS_OTHER_OBJECT,
    CLS_TARGET,
    classify_geoms,
)
from robosearch.sim._mjcf.scenario_parts import ScenarioLayout
from robosearch.sim.controllers import (
    ControllerParams,
    list_controllers,
    load_controller_config,
    make_controller,
    rollout,
)
from robosearch.sim.controllers.fsm import ProgramController
from robosearch.sim.controllers.outcomes import (
    BinGoal,
    OutcomeMonitor,
    PlaceGoal,
    PushGoal,
    StackGoal,
    SurfaceGoal,
)
from robosearch.sim.controllers.push_slide import (
    _half_turn,  # pyright: ignore[reportPrivateUsage]
    support_extent_m,
)
from robosearch.sim.controllers.scene_place import ShelfPlaceController
from robosearch.sim.controllers.tasks import SceneTask, TaskLibrary, load_task_library
from robosearch.sim.mjcf_builder import (
    SceneParams,
    build_scene,
    load_model,
    plan_layout,
    scenario_descriptor,
)
from robosearch.sim.robot_descriptor import ObjectShape, RobotDescriptor, load_robot_descriptor

mj: Any = import_mujoco()

ROBOTS = ("franka_panda", "ur5e_2f85")
NEW_TASKS = ("cluttered_pick", "bin_place", "shelf_place", "stack", "push_slide")
CONFIG_FILE = {"franka_panda": "franka.yaml", "ur5e_2f85": "ur5e_2f85.yaml"}
DIR = math.radians(140.0)
LEGACY_METRICS = {
    "max_object_height_m",
    "max_grasp_displacement_m",
    "collision_sec",
    "collision_peak_force_n",
    "grasp_established",
}
LAYOUTS: dict[str, dict[str, Any]] = {
    "cluttered_pick": {"place_target": "table", "n_distractors": 3, "n_obstacles": 1},
    "bin_place": {"place_target": "bin", "place_offset_m": 0.21, "place_direction_rad": DIR},
    "shelf_place": {
        "place_target": "shelf",
        "place_offset_m": 0.22,
        "place_direction_rad": DIR,
        "shelf_height_m": 0.12,
    },
    "stack": {
        "place_target": "stack",
        "place_offset_m": 0.16,
        "place_direction_rad": DIR,
        "n_stack_base": 2,
    },
    "push_slide": {"place_target": "table"},
}
PUSH = {"push_direction_rad": math.radians(30.0), "push_distance_m": 0.12}


class Episode:
    """A compiled scenario scene plus the inputs of its controller."""

    def __init__(
        self,
        robot: str,
        task: str,
        shape: ObjectShape = "cylinder",
        *,
        seed: int = 1,
        mass: float = 0.2,
        friction: float = 0.8,
        layout: dict[str, Any] | None = None,
        push: dict[str, float] | None = None,
    ) -> None:
        self.robot = robot
        self.task = task
        self.layout: ScenarioLayout = plan_layout(
            robot, target_shape=shape, episode_seed=seed, **(layout or LAYOUTS[task])
        )
        built = build_scene(
            robot,
            SceneParams(object_shape=shape, object_mass_kg=mass, surface_friction=friction),
            layout=self.layout,
        )
        self.model: Any = load_model(built)
        self.data: Any = mj.MjData(self.model)
        self.desc: RobotDescriptor = scenario_descriptor(load_robot_descriptor(robot), self.layout)
        extra = (push or PUSH) if task == "push_slide" else {}
        self.scene = SceneTask.from_layout(self.layout, load_task_library(), **extra)
        self.shape = shape

    def controller(self, **params: object) -> ProgramController:
        ctrl = make_controller(
            self.robot,
            self.task,
            {"target_object": self.shape, **params},
            desc=self.desc,
            scene=self.scene,
        )
        assert isinstance(ctrl, ProgramController)
        return ctrl

    def home(self) -> None:
        mj.mj_resetDataKeyframe(self.model, self.data, int(self.model.key("home").id))
        mj.mj_forward(self.model, self.data)

    def teleport(self, body: str, pos: tuple[float, float, float], quat: Any = None) -> None:
        joint = int(self.model.body(body).jntadr[0])
        adr = int(self.model.jnt_qposadr[joint])
        self.data.qpos[adr : adr + 3] = pos
        if quat is not None:
            self.data.qpos[adr + 3 : adr + 7] = quat

    def monitor(self, goal: Any) -> OutcomeMonitor:
        cfg = load_controller_config(CONFIG_FILE[self.robot])
        return OutcomeMonitor(
            self.model,
            self.desc,
            self.shape,
            goal,
            cfg.outcome,
            other_object_bodies=self.layout.part_bodies,
        )


CLEAN = {
    "waypoint_jitter_m": 0.0,
    "ctrl_noise_std": 0.0,
    "disturbance_force_n": 0.0,
    "grasp_strength": 1.0,
    "approach_speed_mps": 0.3,
    "lift_speed_mps": 0.2,
    "ik_gain_per_sec": 6.0,
}


# ------------------------------------------------------------------------- registry / params
def test_every_new_task_is_registered_for_both_robots() -> None:
    pairs = set(list_controllers())
    for robot in ROBOTS:
        for task in (*NEW_TASKS, "pick_and_place", "lift_and_hold_with_disturbance"):
            assert (robot, task) in pairs


@pytest.mark.parametrize("shape", ["box", "cylinder", "sphere", "capsule", "ellipsoid"])
def test_target_object_accepts_the_five_shapes(shape: str) -> None:
    assert ControllerParams.from_sampled({"target_object": shape}).target_object == shape


def test_target_object_rejects_other_shapes() -> None:
    with pytest.raises(ValidationError):
        ControllerParams.from_sampled({"target_object": "cone"})


def test_task_library_loads_with_a_pusher_per_robot() -> None:
    lib = load_task_library()
    assert isinstance(lib, TaskLibrary)
    for robot in ROBOTS:
        assert lib.push_slide.pusher(robot).face_half_width_m > 0.0
    with pytest.raises(KeyError, match="pushers lacks"):
        lib.push_slide.pusher("no_such_robot")
    assert lib.stack.base_displacement_max_m == pytest.approx(0.02)  # D-2: 20 mm
    assert lib.stack.base_tilt_max_deg == pytest.approx(30.0)  # D-2: 30 deg
    assert lib.push_slide.success_tilt_max_deg == pytest.approx(30.0)
    assert lib.push_slide.topple_tilt_deg == pytest.approx(45.0)
    assert lib.bin_place.footprint_margin_m == pytest.approx(0.01)  # D-2: 10 mm


@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack", "push_slide"])
def test_scene_programs_refuse_to_run_without_scene_facts(task: str) -> None:
    model = load_model(build_scene("franka_panda", SceneParams(object_shape="box")))
    data = mj.MjData(model)
    ctrl = make_controller("franka_panda", task, {"target_object": "box"})
    with pytest.raises(ValueError, match="scene"):
        ctrl.reset(model, data, np.random.default_rng(0))


def test_descriptor_override_must_match_the_robot() -> None:
    desc = load_robot_descriptor("ur5e_2f85")
    with pytest.raises(ValueError, match="descriptor"):
        make_controller("franka_panda", "pick_and_place", {}, desc=desc)


# ------------------------------------------------------------------------------- geometry
def test_support_extent_of_each_primitive() -> None:
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    x = np.array([1.0, 0.0, 0.0])
    z = np.array([0.0, 0.0, 1.0])
    diag = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0])
    box = np.array([0.03, 0.02, 0.01])
    assert support_extent_m(6, box, ident, x) == pytest.approx(0.03)
    assert support_extent_m(6, box, ident, diag) == pytest.approx(0.05 * math.sqrt(0.5))
    assert support_extent_m(2, np.array([0.03, 0, 0]), ident, diag) == pytest.approx(0.03)
    cyl = np.array([0.03, 0.04, 0.0])
    assert support_extent_m(5, cyl, ident, x) == pytest.approx(0.03)
    assert support_extent_m(5, cyl, ident, z) == pytest.approx(0.04)
    assert support_extent_m(3, np.array([0.025, 0.03, 0]), ident, z) == pytest.approx(0.055)
    # ellipsoid resting on its local y axis (objects.yaml upright_axis: y)
    upright_y = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    ell = np.array([0.035, 0.028, 0.03])
    assert support_extent_m(4, ell, upright_y, z) == pytest.approx(0.028)
    assert support_extent_m(4, ell, upright_y, x) == pytest.approx(0.035)
    assert support_extent_m(4, ell, upright_y, np.array([0, 1.0, 0])) == pytest.approx(0.03)
    with pytest.raises(ValueError, match="geom type"):
        support_extent_m(0, box, ident, x)


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi, 0.0),
        (0.75 * math.pi, -0.25 * math.pi),
        (-0.6 * math.pi, 0.4 * math.pi),
    ],
)
def test_half_turn_wraps_into_minus_to_plus_half_pi(angle: float, expected: float) -> None:
    assert _half_turn(angle) == pytest.approx(expected)


@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack"])
@pytest.mark.parametrize("robot", ROBOTS)
def test_scene_place_program_lowers_onto_the_support_surface(robot: str, task: str) -> None:
    ep = Episode(robot, task, "box")
    ctrl = ep.controller(**CLEAN)
    ep.home()
    obj_z0 = float(ep.data.body(ep.layout.target.body).xpos[2])
    ctrl.reset(ep.model, ep.data, np.random.default_rng(0))
    params = ctrl.controller_params()
    lib = load_task_library()
    motion = ctrl.config.motion
    release, hover = {
        "bin_place": (lib.bin_place.release_clearance_m, lib.bin_place.transit_hover_m),
        "shelf_place": (lib.shelf_place.release_clearance_m, lib.shelf_place.transit_hover_m),
        "stack": (lib.stack.release_clearance_m, lib.stack.transit_hover_m),
    }[task]
    assert ep.layout.place_height_m is not None and ep.layout.place_xy_m is not None
    want = (
        ep.layout.place_height_m
        + (obj_z0 - ep.desc.table_top_z_m)
        + motion.grasp_z_offset_m
        + motion.place_drop_clearance_m
        + release
    )
    assert params["place_tool_z_m"] == pytest.approx(want)
    transit = params["transit_z_m"]
    assert isinstance(transit, float)
    assert transit >= want + hover - 1e-12
    assert transit >= obj_z0 + motion.grasp_z_offset_m + motion.lift_height_m - 1e-12
    assert params["place_xy_m"] == pytest.approx(list(ep.layout.place_xy_m))
    assert params["controller_id"] == f"scripted_ik_{task}_{robot}_v1"


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", ["box", "capsule"])
def test_push_program_geometry(robot: str, shape: ObjectShape) -> None:
    ep = Episode(robot, "push_slide", shape)
    ctrl = ep.controller(**CLEAN)
    ep.home()
    obj = np.array(ep.data.body(ep.layout.target.body).xpos, copy=True)
    ctrl.reset(ep.model, ep.data, np.random.default_rng(0))
    params = ctrl.controller_params()
    pusher = load_task_library().push_slide.pusher(robot)
    theta = PUSH["push_direction_rad"]
    d = np.array([math.cos(theta), math.sin(theta)])
    target = np.asarray(params["push_target_xy_m"], dtype=np.float64)
    start = np.asarray(params["push_start_xy_m"], dtype=np.float64)
    end = np.asarray(params["push_end_xy_m"], dtype=np.float64)
    assert target == pytest.approx(obj[:2] + PUSH["push_distance_m"] * d)
    contact = params["push_contact_offset_m"]
    assert isinstance(contact, float)
    assert float((obj[:2] - start) @ d) == pytest.approx(contact + 0.03)  # standoff_m
    assert float((end - obj[:2]) @ d) == pytest.approx(PUSH["push_distance_m"] - contact)
    yaw = params["push_tool_yaw_rad"]
    assert isinstance(yaw, float)
    assert -math.pi / 2 <= yaw < math.pi / 2
    assert math.sin(theta - pusher.narrow_axis_yaw_rad - yaw) == pytest.approx(0.0, abs=1e-12)
    tool_z = params["push_tool_z_m"]
    assert isinstance(tool_z, float)
    assert tool_z - pusher.tip_below_tool_m > ep.desc.table_top_z_m  # fingers above the table


# ------------------------------------------------------------------- scripted clean episodes
@pytest.mark.parametrize(
    ("robot", "task"),
    [
        ("franka_panda", "bin_place"),
        ("franka_panda", "shelf_place"),
        ("franka_panda", "stack"),
        ("franka_panda", "push_slide"),
        ("franka_panda", "cluttered_pick"),
        ("ur5e_2f85", "bin_place"),
        ("ur5e_2f85", "stack"),
        ("ur5e_2f85", "push_slide"),
    ],
)
def test_clean_scripted_episode_succeeds(robot: str, task: str) -> None:
    ep = Episode(robot, task, "box")
    ctrl = ep.controller(duration_sec=14.0, **CLEAN)
    rollout(ep.model, ep.data, ctrl, np.random.default_rng(3), ctrl.duration_sec)
    out = ctrl.outcome()
    assert out.task_success, (out.failure_mode, dict(out.metrics))
    assert out.failure_mode is FailureMode.none
    if task != "cluttered_pick":
        assert out.metrics["final_xy_error_m"] < 0.04


def test_same_seed_gives_identical_outcome_and_trajectory() -> None:
    def run() -> tuple[Any, Any]:
        ep = Episode("franka_panda", "stack", "cylinder", seed=5)
        ctrl = ep.controller(waypoint_jitter_m=0.02, ctrl_noise_std=0.01)
        rollout(ep.model, ep.data, ctrl, np.random.default_rng(9), 6.0)
        return np.array(ep.data.qpos, copy=True), ctrl.outcome()

    (q1, o1), (q2, o2) = run(), run()
    assert np.array_equal(q1, q2)
    assert o1 == o2


# ---------------------------------------------------------------------- monitor: mapping
def test_environment_parts_are_other_objects_and_robot_contacts_with_them_are_unexpected() -> None:
    ep = Episode("franka_panda", "cluttered_pick", "box")
    mon = ep.monitor(PlaceGoal((0.4, 0.2)))
    cls = classify_geoms(ep.model, ep.desc, "box", other_object_bodies=ep.layout.part_bodies)
    for name in ep.layout.part_bodies:
        body = int(ep.model.body(name).id)
        geoms = np.flatnonzero(cls.geom_body == body)
        assert geoms.size > 0
        assert np.all(cls.geom_class[geoms] == CLS_OTHER_OBJECT)
    for robot_cls in (CLS_ARM, CLS_HAND, CLS_FINGER):
        assert cls.unexpected[robot_cls, CLS_OTHER_OBJECT]
    assert not cls.unexpected[CLS_TARGET, CLS_OTHER_OBJECT]  # the target may touch them
    ep.home()
    mon.reset(ep.data)
    assert set(mon.result(ep.data).metrics) == LEGACY_METRICS  # PlaceGoal: legacy metrics only


def test_stack_collapse_is_a_drop() -> None:
    ep = Episode("franka_panda", "stack", "box")
    lib = load_task_library().stack
    goal = StackGoal(
        base_bodies=ep.scene.stack_base_bodies,
        top_offset_m=0.03,
        rest_offset_m=0.03,
        centre_tol_m=lib.centre_tol_m,
        rest_height_tol_m=lib.rest_height_tol_m,
        base_displacement_max_m=lib.base_displacement_max_m,
        base_tilt_max_deg=lib.base_tilt_max_deg,
    )
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    mon.observe(ep.model, ep.data)
    assert mon.collapse_onset is None
    top = ep.scene.stack_base_bodies[-1]
    x, y, z = (float(v) for v in ep.data.body(top).xpos)
    ep.teleport(top, (x + 0.03, y, z))
    ep.data.time = 0.05
    mj.mj_forward(ep.model, ep.data)
    mon.observe(ep.model, ep.data)
    assert mon.collapse_onset == pytest.approx(0.05)
    out = mon.result(ep.data)
    assert out.failure_mode is FailureMode.drop
    assert out.metrics["collapse_onset_sec"] == pytest.approx(0.05)
    assert out.metrics["max_base_displacement_m"] >= 0.02


@pytest.mark.parametrize(("shape", "toppled"), [("cylinder", True), ("sphere", False)])
def test_push_topple_is_a_drop_and_a_sphere_never_topples(
    shape: ObjectShape, toppled: bool
) -> None:
    ep = Episode("franka_panda", "push_slide", shape)
    lib = load_task_library().push_slide
    goal = PushGoal(
        target_xy_m=(0.6, 0.1),
        place_tol_m=lib.place_tol_m,
        success_tilt_max_deg=lib.success_tilt_max_deg,
        topple_tilt_deg=lib.topple_tilt_deg,
        check_tilt=shape != "sphere",
    )
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    body = ep.layout.target.body
    x, y, z = (float(v) for v in ep.data.body(body).xpos)
    half = math.radians(60.0) / 2.0  # 60 deg about world x
    ep.teleport(body, (x, y, z + 0.02), (math.cos(half), math.sin(half), 0.0, 0.0))
    ep.data.time = 0.1
    mj.mj_forward(ep.model, ep.data)
    mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert not out.task_success
    if toppled:
        assert mon.topple_onset == pytest.approx(0.1)
        assert out.failure_mode is FailureMode.drop
        assert out.metrics["max_object_tilt_deg"] == pytest.approx(60.0, abs=1e-6)
    else:
        assert mon.topple_onset is None
        assert out.failure_mode is FailureMode.timeout  # missed target, no event
    assert out.failure_mode is not FailureMode.slip


def test_push_at_the_target_upright_and_at_rest_is_a_success() -> None:
    ep = Episode("franka_panda", "push_slide", "box")
    lib = load_task_library().push_slide
    ep.home()
    x, y, _ = (float(v) for v in ep.data.body(ep.layout.target.body).xpos)
    goal = PushGoal((x + 0.01, y), lib.place_tol_m, lib.success_tilt_max_deg, lib.topple_tilt_deg)
    mon = ep.monitor(goal)
    mon.reset(ep.data)
    mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert out.task_success and out.failure_mode is FailureMode.none
    assert out.metrics["final_xy_error_m"] == pytest.approx(0.01, abs=1e-6)


def test_bin_target_never_reached_is_a_timeout() -> None:
    ep = Episode("ur5e_2f85", "bin_place", "sphere")
    assert ep.scene.bin_inner_half_m is not None and ep.scene.bin_wall_top_z_m is not None
    assert ep.layout.place_xy_m is not None
    goal = BinGoal(
        centre_xy_m=ep.layout.place_xy_m,
        inner_half_m=ep.scene.bin_inner_half_m,
        margin_m=0.01,
        wall_top_z_m=ep.scene.bin_wall_top_z_m,
    )
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert out.failure_mode is FailureMode.timeout
    assert out.metrics["final_xy_error_m"] > 0.1


# ------------------------------------------------------------------- monitor: SurfaceGoal
def _shelf_goal(ep: Episode) -> SurfaceGoal:
    """The goal the shelf_place controller builds for ``ep`` (production wiring)."""
    ctrl = ep.controller(**CLEAN)
    assert isinstance(ctrl, ShelfPlaceController)
    assert ep.layout.place_xy_m is not None
    goal = ctrl.place_goal(ep.scene, ep.layout.place_xy_m, 0.03)
    assert isinstance(goal, SurfaceGoal)
    return goal


def _board_top_z_m(ep: Episode) -> float:
    """World z of the shelf board's top face (from the compiled model, not the layout)."""
    body = int(ep.model.body("shelf_board").id)
    geoms = np.flatnonzero(np.asarray(ep.model.geom_bodyid) == body)
    assert geoms.size == 1
    g = int(geoms[0])
    return float(ep.data.geom_xpos[g][2]) + float(ep.model.geom_size[g][2])


def _plant_released_after_lift(mon: OutcomeMonitor, ep: Episode, *, released: bool = True) -> None:
    """Plant the grasp history a real place leaves behind: lifted, then released (or held).

    Teleporting cannot reproduce a pinch, so the grasp state machine is set directly; the
    goal geometry under test is then evaluated on the planted object pose. A planted ``held``
    grasp takes the current object pose as its reference, so it does not read as a slip.
    """
    mon._ever_lifted = True  # pyright: ignore[reportPrivateUsage]
    mon._grasp_t = 0.0  # pyright: ignore[reportPrivateUsage]
    mon._state = "released" if released else "held"  # pyright: ignore[reportPrivateUsage]
    obj = np.asarray(ep.data.body(ep.layout.target.body).xpos, dtype=np.float64)
    mon._ref_rel = mon._tool_frame_offset(ep.data, obj)  # pyright: ignore[reportPrivateUsage]


def test_surface_goal_thresholds_and_rest_height_sign() -> None:
    """``rest_height_m`` = board top - table top (m, > 0); thresholds from ``tasks.yaml``."""
    ep = Episode("franka_panda", "shelf_place", "box")
    goal = _shelf_goal(ep)
    lib = load_task_library().shelf_place
    assert goal.place_tol_m == pytest.approx(lib.place_tol_m)
    assert goal.rest_height_tol_m == pytest.approx(lib.rest_height_tol_m)
    assert ep.layout.place_xy_m is not None
    assert goal.target_xy_m == pytest.approx(ep.layout.place_xy_m)
    ep.home()
    board_top = _board_top_z_m(ep)
    assert goal.rest_height_m > 0.0  # the board is above the table, not below it
    assert goal.rest_height_m == pytest.approx(board_top - ep.desc.table_top_z_m, abs=1e-12)
    assert goal.rest_height_m == pytest.approx(LAYOUTS["shelf_place"]["shelf_height_m"])
    assert goal.rest_height_m < 1.0  # metres, not millimetres


@pytest.mark.parametrize(
    ("dx_m", "dz_m", "released", "success"),
    [
        (0.0, 0.0, True, True),  # centred on the place point, at the board rest height
        (0.03, 0.005, True, True),  # inside place_tol_m (0.04) and rest_height_tol_m (0.01)
        (0.05, 0.0, True, False),  # still on the board (half 0.10 x 0.08) but beyond place_tol_m
        (0.0, 0.02, True, False),  # hovering above the board beyond rest_height_tol_m
        (0.0, 0.0, False, False),  # at the goal pose but never released
    ],
)
def test_surface_goal_planted_states(
    dx_m: float, dz_m: float, released: bool, success: bool
) -> None:
    ep = Episode("franka_panda", "shelf_place", "box")
    goal = _shelf_goal(ep)
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    rest_z = float(ep.data.body(ep.layout.target.body).xpos[2])
    gx, gy = goal.target_xy_m
    ep.teleport(ep.layout.target.body, (gx + dx_m, gy, rest_z + goal.rest_height_m + dz_m))
    ep.data.time = 0.1
    mj.mj_forward(ep.model, ep.data)
    _plant_released_after_lift(mon, ep, released=released)
    mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert out.task_success is success
    assert out.failure_mode is (FailureMode.none if success else FailureMode.timeout)
    assert out.metrics["final_xy_error_m"] == pytest.approx(dx_m, abs=1e-9)
    assert mon.collision_onset is None


def test_surface_goal_object_off_the_board_is_a_timeout() -> None:
    """Released and at rest on the table (its start pose), never on the board: ``timeout``."""
    ep = Episode("franka_panda", "shelf_place", "box")
    goal = _shelf_goal(ep)
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    ep.data.time = 0.1
    mj.mj_forward(ep.model, ep.data)
    _plant_released_after_lift(mon, ep)
    mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert not out.task_success
    assert out.failure_mode is FailureMode.timeout
    assert out.metrics["final_xy_error_m"] > 0.1


@pytest.mark.parametrize("robot_cls", [CLS_HAND, CLS_FINGER])
def test_surface_goal_hand_or_finger_touching_the_board_is_a_collision(robot_cls: int) -> None:
    """The board is an environment part (``OTHER_OBJECT``): a hand / finger contact is unexpected.

    The (static) board is moved onto a collision geom of the class under test; on the Franka
    home pose this touches only that class, so the collision is attributable to it.
    """
    ep = Episode("franka_panda", "shelf_place", "box")
    goal = _shelf_goal(ep)
    mon = ep.monitor(goal)
    ep.home()
    mon.reset(ep.data)
    cls = classify_geoms(ep.model, ep.desc, "box", other_object_bodies=ep.layout.part_bodies)
    contype = np.asarray(ep.model.geom_contype)
    conaff = np.asarray(ep.model.geom_conaffinity)
    geoms = np.flatnonzero((cls.geom_class == robot_cls) & ((contype != 0) | (conaff != 0)))
    assert geoms.size > 0
    board = int(ep.model.body("shelf_board").id)
    ep.model.body_pos[board] = np.array(ep.data.geom_xpos[int(geoms[0])], copy=True)
    period = load_controller_config(CONFIG_FILE["franka_panda"]).outcome.monitor_period_sec
    for k in range(1, 11):  # 0.1 s of samples: beyond collision_duration_sec (0.05 s)
        ep.data.time = k * period
        mj.mj_forward(ep.model, ep.data)
        if k == 1:
            n = int(ep.data.ncon)
            assert n > 0
            g1 = np.asarray(ep.data.contact.geom1[:n], dtype=np.intp)
            g2 = np.asarray(ep.data.contact.geom2[:n], dtype=np.intp)
            pairs = {
                frozenset((int(cls.geom_class[a]), int(cls.geom_class[b])))
                for a, b in zip(g1, g2, strict=True)
            }
            assert pairs == {frozenset((CLS_OTHER_OBJECT, robot_cls))}
        mon.observe(ep.model, ep.data)
    out = mon.result(ep.data)
    assert not out.task_success
    assert mon.collision_onset is not None
    assert out.failure_mode is FailureMode.collision
    assert out.metrics["collision_sec"] > 0.0


def test_scene_task_from_layout_reads_the_bin_and_the_stack() -> None:
    bin_ep = Episode("franka_panda", "bin_place", "box")
    assert bin_ep.scene.bin_inner_half_m == pytest.approx((0.08, 0.08))
    assert bin_ep.layout.place_height_m is not None and bin_ep.scene.bin_wall_top_z_m is not None
    assert bin_ep.scene.bin_wall_top_z_m == pytest.approx(bin_ep.layout.place_height_m + 0.06)
    stack_ep = Episode("franka_panda", "stack", "box")
    assert stack_ep.scene.stack_base_bodies == ("stack_base_1", "stack_base_2")
    assert stack_ep.scene.part_bodies == stack_ep.layout.part_bodies
    with pytest.raises(ValueError, match="together"):
        SceneTask.from_layout(stack_ep.layout, load_task_library(), push_direction_rad=0.1)
