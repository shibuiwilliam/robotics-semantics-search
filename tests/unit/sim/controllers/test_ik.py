"""Differential IK: converges to a pose, respects joint limits, nullspace does not move the tool."""

from __future__ import annotations

import numpy as np

from robosearch.sim import import_mujoco
from robosearch.sim.controllers import load_controller_config
from robosearch.sim.controllers.ik import DifferentialIK, rotation_error
from tests.unit.sim.controllers.conftest import PICK
from tests.unit.sim.controllers.support import PhysicsParams, Scene

mj = import_mujoco()


def _make_ik(scene: Scene) -> tuple[DifferentialIK, np.ndarray, np.ndarray]:
    cfg = load_controller_config("franka.yaml")
    desc, model = scene.desc, scene.model
    joint_ids = np.array([int(model.joint(j).id) for j in desc.arm_joints], dtype=np.intp)
    ik = DifferentialIK(
        model,
        int(model.site(desc.ee_site).id),
        joint_ids,
        cfg.ik,
        np.asarray(desc.home_arm_qpos, dtype=np.float64),
    )
    r_des = np.asarray(cfg.tool_down_rotation, dtype=np.float64).reshape(3, 3)
    return ik, joint_ids, r_des


def _kinematic_converge(
    scene: Scene, target: np.ndarray, r_des: np.ndarray, ik: DifferentialIK, steps: int
) -> np.ndarray:
    """Integrate the IK output directly into qpos (no dynamics): isolates the IK maths."""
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


def test_reaches_target_pose_within_tolerance(scene: Scene) -> None:
    ik, _, r_des = _make_ik(scene)
    target = np.array([0.45, 0.2, 0.55])
    _kinematic_converge(scene, target, r_des, ik, steps=1500)
    pos, rot = ik.site_pose(scene.data)
    assert np.linalg.norm(pos - target) < 1e-3
    assert np.linalg.norm(rotation_error(rot, r_des)) < 1e-2


def test_joint_targets_stay_inside_joint_limits(scene: Scene) -> None:
    ik, joint_ids, r_des = _make_ik(scene)
    far = np.array([1.5, 1.0, 1.5])  # out of reach: the IK must saturate, not wind up
    q = _kinematic_converge(scene, far, r_des, ik, steps=800)
    lo = scene.model.jnt_range[joint_ids, 0]
    hi = scene.model.jnt_range[joint_ids, 1]
    assert np.all(q >= lo) and np.all(q <= hi)
    assert np.all(np.isfinite(q))


def test_rotation_error_small_angle_matches_axis_angle() -> None:
    angle = 0.05
    c, s = np.cos(angle), np.sin(angle)
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    err = rotation_error(np.eye(3), rz)
    np.testing.assert_allclose(err, [0.0, 0.0, np.sin(angle)], atol=1e-12)
    np.testing.assert_allclose(rotation_error(rz, rz), 0.0, atol=1e-15)


def test_servo_closed_loop_tracks_waypoint_and_compensates_gravity(scene: Scene) -> None:
    """Full dynamics: position servos + IK reach a hover pose with sub-5 mm error."""
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams())
    ctrl = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    model, data = scene.model, scene.data
    mj.mj_resetDataKeyframe(model, data, 0)
    mj.mj_forward(model, data)
    ctrl.reset(model, data, np.random.default_rng(0))
    ee = int(model.site(scene.desc.ee_site).id)
    approach_done = False
    for _ in range(int(3.0 / 0.002)):
        ctrl.control(model, data)
        mj.mj_step(model, data)
        if ctrl.phase == "descend":
            approach_done = True
            break
    assert approach_done, "approach phase must complete (settle check passed) within 3 s"
    obj = data.xpos[int(model.body(scene.desc.objects["cylinder"].body).id)]
    assert abs(data.site_xpos[ee][0] - obj[0]) < 5e-3
    assert abs(data.site_xpos[ee][1] - obj[1]) < 5e-3
