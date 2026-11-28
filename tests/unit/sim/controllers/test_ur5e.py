"""UR5e + Robotiq 2F-85 scripted controllers (task P1-07b): behaviour against ground truth.

The analogues of the Franka behaviour tests in ``test_behavior.py`` / ``test_ik.py``; written
BEFORE the UR5e configuration and registry entries existed. Embodiment facts that matter here:
the arm is six position servos, the gripper command is ``0`` = open ... ``255`` = closed (the
opposite sense of the Panda hand), the fingers close along world y at the home tool
orientation, and the stock gripper force limit is +-5 N (scaled by the descriptor's
``gripper_force_scale``).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.sim import import_mujoco
from robosearch.sim.controllers import (
    Controller,
    ControllerParams,
    Outcome,
    list_controllers,
    load_controller_config,
    make_controller,
    rollout,
)
from robosearch.sim.controllers.base import MjData
from robosearch.sim.controllers.fsm import MoveStep, ProgramContext, Step
from robosearch.sim.controllers.ik import DifferentialIK, rotation_error
from robosearch.sim.controllers.outcomes import Goal, PlaceGoal
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.robot_descriptor import load_robot_descriptor
from tests.unit.sim.controllers.conftest import HOLD, PICK
from tests.unit.sim.controllers.support import PhysicsParams, Scene

mj = import_mujoco()

ROBOT = "ur5e_2f85"
REPO_ROOT = Path(__file__).resolve().parents[4]

PICK_ORDER = ["approach", "descend", "grasp", "lift", "transport", "lower", "release", "retreat"]
HOLD_ORDER = ["approach", "descend", "grasp", "lift", "hold"]
NOISY = {"waypoint_jitter_m": 0.02, "ctrl_noise_std": 0.02, "disturbance_force_n": 5.0}

type RunFn = Callable[..., tuple[Controller, Outcome]]


@pytest.fixture(scope="module")
def scene() -> Scene:  # overrides the Franka scene of conftest.py
    return Scene(ROBOT)


@pytest.fixture(scope="module")
def run_episode(scene: Scene) -> RunFn:  # overrides the Franka runner of conftest.py
    def _run(
        task: str,
        seed: int = 0,
        mass: float = 0.1,
        mu: float = 1.2,
        obj: str = "cylinder",
        **params: object,
    ) -> tuple[Controller, Outcome]:
        scene.apply(obj, PhysicsParams(object_mass_kg=mass, surface_friction=mu))
        ctrl = make_controller(ROBOT, task, {"target_object": obj, **params})
        rollout(scene.model, scene.data, ctrl, np.random.default_rng(seed), ctrl.duration_sec)
        return ctrl, ctrl.outcome()

    return _run


# ------------------------------------------------------------------------ registry / config
def test_registry_lists_both_ur5e_tasks_and_keeps_franka() -> None:
    pairs = list_controllers()
    assert (ROBOT, PICK) in pairs and (ROBOT, HOLD) in pairs
    assert ("franka_panda", PICK) in pairs


def test_make_controller_builds_protocol_objects() -> None:
    for task in (PICK, HOLD):
        c = make_controller(ROBOT, task, {})
        assert isinstance(c, Controller)
        assert task in c.controller_id and ROBOT in c.controller_id
        assert c.phase == "init" and not c.done
        with pytest.raises(RuntimeError, match="reset"):
            c.outcome()


def test_config_matches_the_descriptor_and_rejects_unknown_keys(tmp_path: Path) -> None:
    cfg = load_controller_config("ur5e_2f85.yaml")
    assert cfg.robot_model == load_robot_descriptor(ROBOT).robot_model
    raw = json.loads(json.dumps(cfg.model_dump()))
    raw["motion"]["bogus"] = 1
    (tmp_path / "bad.yaml").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_controller_config("bad.yaml", tmp_path)


def test_params_validation_is_shared_with_franka() -> None:
    with pytest.raises(ValueError, match="grasp_strenght"):
        make_controller(ROBOT, PICK, {"grasp_strenght": 0.5})
    with pytest.raises(ValueError, match="position"):
        make_controller(ROBOT, PICK, {"ctrl_mode": "torque"})
    with pytest.raises(ValueError):
        make_controller(ROBOT, PICK, {"grasp_strength": 1.5})


# ------------------------------------------------------------------------------------- IK
def _make_ik(scene: Scene) -> tuple[DifferentialIK, np.ndarray]:
    cfg = load_controller_config("ur5e_2f85.yaml")
    desc, model = scene.desc, scene.model
    joint_ids = np.array([int(model.joint(j).id) for j in desc.arm_joints], dtype=np.intp)
    ik = DifferentialIK(
        model,
        int(model.site(desc.ee_site).id),
        joint_ids,
        cfg.ik,
        np.asarray(desc.home_arm_qpos, dtype=np.float64),
    )
    return ik, np.asarray(cfg.tool_down_rotation, dtype=np.float64).reshape(3, 3)


def _kinematic_converge(
    scene: Scene, target: np.ndarray, r_des: np.ndarray, ik: DifferentialIK, steps: int
) -> np.ndarray:
    model, data = scene.model, scene.data
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    q_cmd = ik.joint_positions(data)
    qadr = np.array([int(model.jnt_qposadr[int(model.joint(j).id)]) for j in scene.desc.arm_joints])
    for _ in range(steps):
        q_cmd, _ = ik.step(model, data, q_cmd, target, r_des, np.zeros(3), 0.002, 10.0)
        data.qpos[qadr] = q_cmd
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
    return q_cmd


def test_ik_reaches_target_pose_within_tolerance(scene: Scene) -> None:
    ik, r_des = _make_ik(scene)
    target = np.array([0.5, 0.0, 0.55])
    _kinematic_converge(scene, target, r_des, ik, steps=1500)
    pos, rot = ik.site_pose(scene.data)
    assert np.linalg.norm(pos - target) < 1e-3
    assert np.linalg.norm(rotation_error(rot, r_des)) < 1e-2


def test_ik_targets_stay_inside_joint_limits_when_unreachable(scene: Scene) -> None:
    ik, r_des = _make_ik(scene)
    q = _kinematic_converge(scene, np.array([1.8, 1.0, 1.6]), r_des, ik, steps=800)
    joint_ids = np.array([int(scene.model.joint(j).id) for j in scene.desc.arm_joints])
    assert np.all(q >= scene.model.jnt_range[joint_ids, 0])
    assert np.all(q <= scene.model.jnt_range[joint_ids, 1])
    assert np.all(np.isfinite(q))


def test_servo_closed_loop_reaches_the_hover_pose(scene: Scene) -> None:
    """Full dynamics: UR5e position servos + IK finish the approach phase over the object."""
    scene.apply("cylinder", PhysicsParams())
    ctrl = make_controller(ROBOT, PICK, {"target_object": "cylinder"})
    model, data = scene.model, scene.data
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    ctrl.reset(model, data, np.random.default_rng(0))
    ee = int(model.site(scene.desc.ee_site).id)
    reached = False
    for _ in range(int(3.0 / 0.002)):
        ctrl.control(model, data)
        mj.mj_step(model, data)
        if ctrl.phase == "descend":
            reached = True
            break
    assert reached, "approach must complete (settle check passed) within 3 s"
    obj = data.xpos[int(model.body(scene.desc.objects["cylinder"].body).id)]
    assert abs(data.site_xpos[ee][0] - obj[0]) < 5e-3
    assert abs(data.site_xpos[ee][1] - obj[1]) < 5e-3


# --------------------------------------------------------------------------- phase order
def _phases(scene: Scene, task: str, **params: object) -> list[str]:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    ctrl = make_controller(ROBOT, task, {"target_object": "cylinder", **params})
    seen: list[str] = []

    def watch(_: int, __: object) -> None:
        if not seen or seen[-1] != ctrl.phase:
            seen.append(ctrl.phase)

    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), ctrl.duration_sec, watch)
    return seen


def test_pick_and_place_phase_order(scene: Scene) -> None:
    assert _phases(scene, PICK) == [*PICK_ORDER, "done"]


def test_lift_and_hold_phase_order(scene: Scene) -> None:
    assert _phases(scene, HOLD) == [*HOLD_ORDER, "done"]


def test_gripper_command_sense_is_open_zero_closed_255(scene: Scene) -> None:
    """ctrl 0 = open before the grasp, 255 = closed during it, back to 0 after the release."""
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    ctrl = make_controller(ROBOT, PICK, {"target_object": "cylinder", "grasp_strength": 1.0})
    grip = int(scene.model.actuator(scene.desc.gripper_actuators[0]).id)
    log: list[tuple[str, float]] = []
    rollout(
        scene.model,
        scene.data,
        ctrl,
        np.random.default_rng(0),
        ctrl.duration_sec,
        lambda _i, d: log.append((ctrl.phase, float(d.ctrl[grip]))),
    )
    by_phase = {p: [v for q, v in log if q == p] for p in {q for q, _ in log}}
    assert max(by_phase["approach"]) == pytest.approx(0.0)
    assert min(by_phase["transport"]) == pytest.approx(255.0)
    assert by_phase["retreat"][-1] == pytest.approx(0.0)


# ---------------------------------------------------------------------------- outcomes
@pytest.mark.parametrize("obj", ["cylinder", "box"])
@pytest.mark.parametrize("task", [PICK, HOLD])
def test_scripted_successful_grasp_is_detected(run_episode: RunFn, task: str, obj: str) -> None:
    ctrl, out = run_episode(task, obj=obj)
    assert out.task_success and out.failure_mode is FailureMode.none, out
    assert out.metrics["grasp_established"] == 1.0
    assert out.metrics["max_object_height_m"] > 0.08
    assert ctrl.done


@pytest.mark.parametrize("task", [PICK, HOLD])
def test_low_friction_is_classified_as_slip(run_episode: RunFn, task: str) -> None:
    _, out = run_episode(task, mass=0.3, mu=0.08)
    assert not out.task_success
    assert out.failure_mode is FailureMode.slip, out
    assert out.metrics["max_grasp_displacement_m"] > 0.015


def test_weak_grasp_command_never_succeeds(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, grasp_strength=0.15, mass=0.5)
    assert not out.task_success
    assert out.failure_mode in (FailureMode.slip, FailureMode.drop)


def test_big_disturbance_knocks_object_out_of_grasp_as_drop(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, seed=0, mass=0.1, mu=0.5, disturbance_force_n=15.0)
    assert out.failure_mode is FailureMode.drop, out
    assert "drop_onset_sec" in out.metrics
    assert out.metrics["max_object_height_m"] > 0.03  # it had been lifted first


def test_small_disturbance_is_survived(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, seed=0, disturbance_force_n=3.0)
    assert out.task_success


def test_object_too_heavy_for_the_gripper_never_succeeds(run_episode: RunFn) -> None:
    _, out = run_episode(PICK, mass=5.0, mu=0.4)
    assert not out.task_success
    assert out.failure_mode in (FailureMode.slip, FailureMode.timeout)


class _TopPressController(PickPlaceController):
    """Descends with a lateral offset so one finger lands on top of the object."""

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        x, y, z = (float(v) for v in ctx.obj_pos_m)
        zg = z + self.config.motion.grasp_z_offset_m
        # fingers close along world y: shift by ~one half opening so a pad sits over the object
        steps: list[Step] = [
            MoveStep("approach", (x, y + 0.05, zg + 0.14), 0.3),
            MoveStep("descend", (x, y + 0.05, zg - 0.01), 0.15),
        ]
        return steps, PlaceGoal((x, y))


def test_finger_pressing_on_object_is_a_collision(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1))
    ctrl = _TopPressController(
        load_robot_descriptor(ROBOT), load_controller_config("ur5e_2f85.yaml"), ControllerParams()
    )
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 5.0)
    out = ctrl.outcome()
    assert out.failure_mode is FailureMode.collision, out
    assert out.metrics["collision_sec"] > 0.0


def test_phase_budget_overrun_is_a_timeout(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams())
    cfg = load_controller_config("ur5e_2f85.yaml")
    impossible = cfg.model_copy(
        update={"motion": cfg.motion.model_copy(update={"fine_tol_m": 1e-9, "pos_tol_m": 1e-9})}
    )
    ctrl = PickPlaceController(load_robot_descriptor(ROBOT), impossible, ControllerParams())
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 6.0)
    assert ctrl.phase == "failed" and ctrl.done
    assert ctrl.outcome().failure_mode is FailureMode.timeout


# -------------------------------------------------------------------------- determinism
def _trace(scene: Scene, task: str, seed: int, **params: object) -> tuple[bytes, str]:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.2, surface_friction=0.9))
    ctrl = make_controller(ROBOT, task, {"target_object": "cylinder", **params})
    qpos: list[np.ndarray] = []
    ctrls: list[np.ndarray] = []

    def keep(_: int, data: MjData) -> None:
        qpos.append(np.array(data.qpos, copy=True))
        ctrls.append(np.array(data.ctrl, copy=True))

    rollout(scene.model, scene.data, ctrl, np.random.default_rng(seed), 4.0, keep)
    blob = np.stack(qpos).tobytes() + np.stack(ctrls).tobytes()
    return blob, json.dumps(ctrl.controller_params(), sort_keys=True)


@pytest.mark.parametrize("task", [PICK, HOLD])
def test_same_params_and_seed_reproduce_trajectory_exactly(scene: Scene, task: str) -> None:
    assert _trace(scene, task, 7, **NOISY) == _trace(scene, task, 7, **NOISY)


def test_different_seed_changes_the_trajectory(scene: Scene) -> None:
    assert _trace(scene, PICK, 7, **NOISY)[0] != _trace(scene, PICK, 8, **NOISY)[0]


def test_identical_trajectory_across_processes(scene: Scene) -> None:
    blob, _ = _trace(scene, PICK, 11, **NOISY)
    local = hashlib.sha256(blob).hexdigest()
    code = (
        "import hashlib\n"
        "from tests.unit.sim.controllers.test_ur5e import _trace, NOISY\n"
        "from tests.unit.sim.controllers.support import Scene\n"
        "blob, _ = _trace(Scene('ur5e_2f85'), 'pick_and_place', 11, **NOISY)\n"
        "print(hashlib.sha256(blob).hexdigest())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src") + ":" + str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == local


def test_controller_params_are_json_and_name_the_robot(scene: Scene) -> None:
    _, params_json = _trace(scene, PICK, 3, **NOISY)
    params = json.loads(params_json)
    assert params["robot_model"] == ROBOT and params["task_type"] == PICK
    json.dumps(params, allow_nan=False)
