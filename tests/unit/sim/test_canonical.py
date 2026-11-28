"""Unit tests for ``robosearch.sim.canonical`` (P1-06): 16-channel extractor + contact summary.

Known-signal tests on tiny synthetic MJCF scenes (free body, resting / sliding box, hinge arm with
motors) plus smoke tests on the two real scenes of ``configs/sim/scenes`` through their robot
descriptors. ``mujoco`` is only obtained through ``robosearch.sim.import_mujoco``.
"""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml

from robosearch.schemas.raw import (
    C_CANON,
    CANONICAL_CHANNELS,
    CONTACT_SUMMARY_COLUMNS,
)
from robosearch.sim import import_mujoco
from robosearch.sim._collision import (
    DEFAULT_COLLISION_POLICY,
    CollisionPolicy,
    collision_flags,
)
from robosearch.sim.canonical import CanonicalRecorder, ee_jerk_norm
from robosearch.sim.robot_descriptor import (
    DESCRIPTOR_DIR,
    RobotDescriptor,
    load_robot_descriptor,
)
from robosearch.storage.zarr_store import block_mean_downsample

mj: Any = import_mujoco()

CH = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
CS = {name: i for i, name in enumerate(CONTACT_SUMMARY_COLUMNS)}
G = 9.81

ROBOT_STATIC = """
<body name="base" pos="-3 0 1">
  <geom type="sphere" size="0.05" contype="0" conaffinity="0"/>
  <site name="ee" size="0.01"/>
  <body name="hand" pos="0 0 0.1">
    <geom name="hand_geom" type="sphere" size="0.05" contype="0" conaffinity="0"/>
  </body>
</body>
"""
OBJECT_BOX = """
<body name="obj" pos="0 0 0.1">
  <freejoint/>
  <geom name="obj_geom" type="box" size="0.1 0.1 0.1" mass="1" friction="0.5 0.005 0.0001"/>
</body>
"""


def scene(worldbody: str, extra: str = "", option: str = "") -> str:
    """Tiny scene: floor + far-away table geom + ``worldbody`` + optional extra top-level XML."""
    return f"""
<mujoco>
  <option timestep="0.002" cone="elliptic" impratio="10" gravity="0 0 -9.81" {option}/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.5 0.005 0.0001"/>
    <geom name="table_top" type="box" pos="20 20 0.1" size="0.1 0.1 0.1"/>
    {worldbody}
  </worldbody>
  {extra}
</mujoco>
"""


def descriptor(
    arm_joints: tuple[str, ...] = (),
    arm_actuators: tuple[str, ...] = (),
    arm_nm: tuple[float, ...] = (),
    **overrides: object,
) -> RobotDescriptor:
    """A valid descriptor re-pointed at the names used by the tiny scenes."""
    loaded = yaml.safe_load((DESCRIPTOR_DIR / "franka_panda.yaml").read_text(encoding="utf-8"))
    raw = cast("dict[str, Any]", loaded)
    raw.update(
        arm_joints=list(arm_joints),
        arm_actuators=list(arm_actuators),
        home_arm_qpos=[0.0] * len(arm_joints),
        gripper_joints=[],
        base_body="base",
        ee_site="ee",
        hand_body="hand",
        floor_geom="floor",
        table_geom="table_top",
        objects={
            "box": {
                "body": "obj",
                "joint": "obj_joint",
                "geom": "obj_geom",
                "shape": "box",
                "home_pos_m": [0.0, 0.0, 0.1],
            }
        },
    )
    raw["torque_limits"] = {
        "source": "actuator_forcerange",
        "arm_nm": list(arm_nm),
        "gripper_n": raw["torque_limits"]["gripper_n"],
    }
    raw.update(overrides)
    return RobotDescriptor.model_validate(raw)


def build(xml: str) -> tuple[Any, Any]:
    model = mj.MjModel.from_xml_string(xml)
    return model, mj.MjData(model)


def run(model: Any, data: Any, rec: CanonicalRecorder, steps: int) -> None:
    for _ in range(steps):
        mj.mj_step(model, data)
        rec.record(data)


def last_row(rec: CanonicalRecorder) -> tuple[Any, Any]:
    res = rec.finalize()
    return res.canonical[-1], res.contact_summary[-1]


# --------------------------------------------------------------------------- free-body signals
FREE_BODY = """
<body name="base" pos="0 0 1">
  <freejoint name="base_free"/>
  <geom type="sphere" size="0.05" mass="2" contype="0" conaffinity="0"/>
  <site name="ee" size="0.01"/>
  <body name="hand" pos="0.2 0 0">
    <geom type="sphere" size="0.05" mass="1" contype="0" conaffinity="0"/>
  </body>
</body>
"""


def test_constant_velocity_free_body_gives_constant_linear_and_zero_angular() -> None:
    model, data = build(scene(FREE_BODY + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')))
    model.opt.gravity[:] = 0.0
    data.qvel[:3] = (0.3, -0.2, 0.1)
    rec = CanonicalRecorder(model, descriptor(), 200)
    run(model, data, rec, 200)
    res = rec.finalize()
    assert res.canonical.shape == (200, C_CANON)
    assert res.canonical.dtype == np.float32
    np.testing.assert_allclose(
        res.canonical[:, 0:3], np.tile((0.3, -0.2, 0.1), (200, 1)), atol=1e-6
    )
    np.testing.assert_allclose(res.canonical[:, 3:6], 0.0, atol=1e-7)
    # the site is at the body origin, the CoM is shifted by the hand: both move rigidly
    np.testing.assert_allclose(res.canonical[:, 6:9], res.canonical[:, 0:3], atol=1e-6)
    assert not np.any(res.canonical[:, 9:15])  # no contacts, no actuators
    np.testing.assert_allclose(res.canonical[:, CH["ee_jerk_norm_mps3"]], 0.0, atol=1e-5)


def test_rotating_body_matches_mujoco_object_velocity_and_subtree_velocity() -> None:
    xml = scene(
        FREE_BODY.replace('<site name="ee" size="0.01"/>', '<site name="ee" pos="0 0.3 0.1"/>')
        + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')
    )
    model, data = build(xml)
    model.opt.gravity[:] = 0.0
    data.qvel[:6] = (0.3, -0.2, 0.1, 0.5, -0.4, 0.7)
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, descriptor(), 4)
    rec.record(data)
    row = rec.finalize().canonical[0]

    site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, "ee")
    oracle = np.zeros(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_SITE, site, oracle, 0)  # world frame
    np.testing.assert_allclose(row[0:3], oracle[3:6], atol=1e-6)  # linear
    np.testing.assert_allclose(row[3:6], oracle[0:3], atol=1e-6)  # angular

    mj.mj_subtreeVel(model, data)
    base = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
    np.testing.assert_allclose(row[6:9], data.subtree_linvel[base], atol=1e-6)
    assert np.linalg.norm(row[0:3] - row[6:9]) > 0.05  # EE and CoM velocity really differ


def test_zero_contact_episode_has_no_nan_and_zero_summary() -> None:
    model, data = build(scene(FREE_BODY + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')))
    rec = CanonicalRecorder(model, descriptor(), 50)
    run(model, data, rec, 50)  # free fall, nothing to touch
    res = rec.finalize()
    assert res.canonical.shape == (50, C_CANON)
    assert res.contact_summary.shape == (50, len(CONTACT_SUMMARY_COLUMNS))
    assert np.isfinite(res.canonical).all()
    assert np.isfinite(res.contact_summary).all()
    assert not res.contact_summary.any()
    assert res.canonical[-1, CH["ee_lin_vel_z"]] < -0.5  # it really fell


# --------------------------------------------------------------------------- contact mechanics
def test_resting_box_total_normal_force_equals_weight() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    rec = CanonicalRecorder(model, descriptor(), 600)
    run(model, data, rec, 600)
    canon, summary = last_row(rec)
    assert summary[CS["n_contacts"]] == 4
    assert canon[CH["total_normal_force_n"]] == pytest.approx(1.0 * G, rel=0.01)
    assert summary[CS["total_normal_frc_n"]] == pytest.approx(canon[CH["total_normal_force_n"]])
    assert summary[CS["max_normal_frc_n"]] == pytest.approx(G / 4, rel=0.05)
    assert canon[CH["total_tangent_force_n"]] < 1e-3
    assert canon[CH["max_slip_vel_mps"]] < 1e-3
    assert summary[CS["total_tangent_frc_n"]] == pytest.approx(canon[CH["total_tangent_force_n"]])
    assert 0.0 <= summary[CS["max_penetration_m"]] < 1e-3
    assert summary[CS["ee_contact_flag"]] == 0.0
    assert summary[CS["unexpected_collision_flag"]] == 0.0


def test_sliding_box_has_kinetic_friction_and_slip_speed() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    for _ in range(300):  # settle onto the floor first (an exactly-touching start bounces)
        mj.mj_step(model, data)
    data.qvel[0] = 1.0
    steps = 60  # v0 = 1 m/s, deceleration mu*g = 4.9 m/s^2: still sliding after 0.12 s
    rec = CanonicalRecorder(model, descriptor(), steps)
    speed_pre = np.zeros(steps)  # contacts are evaluated at the pre-step state
    for k in range(steps):
        speed_pre[k] = data.qvel[0]
        mj.mj_step(model, data)
        rec.record(data)
    res = rec.finalize()
    normal = res.canonical[:, CH["total_normal_force_n"]]
    tangent = res.canonical[:, CH["total_tangent_force_n"]]
    slip = res.canonical[:, CH["max_slip_vel_mps"]]
    active = normal > 1.0  # the box hops, so some steps have no contact at all
    assert active.sum() >= 8
    # kinetic friction: |F_t| = mu |F_n| per step (mu = 0.5, max of the pair), cone is saturated
    np.testing.assert_allclose(tangent[active], 0.5 * normal[active], rtol=1e-3)
    # sliding at the body speed (translation only)
    assert slip[active][0] == pytest.approx(speed_pre[active][0], rel=0.01)  # flat box
    np.testing.assert_allclose(slip[active], speed_pre[active], rtol=0.25)  # hops add pitch
    # impulse balance: the time-averaged normal force carries the weight
    assert normal.mean() == pytest.approx(G, rel=0.05)
    assert not slip[~active].any()
    np.testing.assert_allclose(res.contact_summary[:, CS["max_slip_vel_mps"]], slip)


def _hand_variant(pos: str, joint: str = "") -> str:
    """ROBOT_STATIC whose hand is a 0.2 m box at ``pos`` (relative to the base) with ``joint``."""
    return ROBOT_STATIC.replace(
        '<body name="hand" pos="0 0 0.1">', f'<body name="hand" pos="{pos}">{joint}'
    ).replace(
        '<geom name="hand_geom" type="sphere" size="0.05" contype="0" conaffinity="0"/>',
        '<geom name="hand_geom" type="box" size="0.1 0.1 0.1"/>',
    )


FINGER_JOINT = '<joint name="finger_joint" type="slide" axis="0 1 0"/>'


def _summary_at_rest(xml: str, desc: RobotDescriptor, target_object: str | None = None) -> Any:
    model, data = build(scene(xml))
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, desc, 40, target_object=target_object)
    for _ in range(30):  # the collision flag needs a sustained contact (collision_flags gate)
        rec.record(data)
    return rec.finalize().contact_summary[0]


def test_palm_pressing_object_is_ee_contact_and_unexpected() -> None:
    # the hand body proper (no gripper joint below it) is not a finger: touching the target with
    # it is a collision for the outcome monitor and therefore for the flag
    summary = _summary_at_rest(_hand_variant("3 0 -0.72") + OBJECT_BOX, descriptor())
    assert summary[CS["ee_contact_flag"]] == 1.0
    assert summary[CS["unexpected_collision_flag"]] == 1.0
    assert summary[CS["max_penetration_m"]] > 0.01


def test_finger_pinching_object_from_the_side_is_not_unexpected() -> None:
    # finger box overlaps the object's +x face by 1 cm: contact normal along x (a pinch)
    xml = _hand_variant("3.19 0 -0.85", FINGER_JOINT) + OBJECT_BOX
    summary = _summary_at_rest(xml, descriptor(gripper_joints=["finger_joint"]))
    assert summary[CS["n_contacts"]] > 0
    assert summary[CS["ee_contact_flag"]] == 1.0
    assert summary[CS["max_normal_frc_n"]] > 5.0  # above the collision threshold: only the pair
    assert summary[CS["unexpected_collision_flag"]] == 0.0  # makes it expected


def test_finger_pressing_object_from_above_is_unexpected() -> None:
    xml = _hand_variant("3 0 -0.72", FINGER_JOINT) + OBJECT_BOX
    summary = _summary_at_rest(xml, descriptor(gripper_joints=["finger_joint"]))
    assert summary[CS["ee_contact_flag"]] == 1.0
    assert summary[CS["unexpected_collision_flag"]] == 1.0


def test_finger_touching_the_other_object_is_unexpected_but_the_target_is_fine() -> None:
    far_box = OBJECT_BOX.replace('"obj"', '"obj2"').replace("obj_geom", "obj2_geom")
    far_box = far_box.replace('pos="0 0 0.1"', 'pos="9 9 0.1"')
    xml = _hand_variant("3.19 0 -0.85", FINGER_JOINT) + OBJECT_BOX + far_box
    desc = descriptor(gripper_joints=["finger_joint"])
    box = desc.objects["box"]
    second = box.model_copy(
        update={"body": "obj2", "joint": "obj2_joint", "geom": "obj2_geom", "shape": "cylinder"}
    )
    two = desc.model_copy(update={"objects": {"box": box, "cylinder": second}})
    # the finger pinches "obj": fine while it is the target, a collision when it is the other one
    assert _summary_at_rest(xml, two, target_object="box")[CS["unexpected_collision_flag"]] == 0.0
    flagged = _summary_at_rest(xml, two, target_object="cylinder")
    assert flagged[CS["unexpected_collision_flag"]] == 1.0


def test_collision_flag_needs_the_normal_force_threshold() -> None:
    xml = _hand_variant("3 0 -0.95").replace(
        'name="base" pos="-3 0 1">', 'name="base" pos="-3 0 1"><freejoint/>'
    )
    xml += OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')
    flagged = _summary_at_rest(xml, descriptor())
    assert flagged[CS["unexpected_collision_flag"]] == 1.0
    model, data = build(scene(xml))
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(
        model, descriptor(), 40, collision=replace(DEFAULT_COLLISION_POLICY, force_n=1e9)
    )
    for _ in range(30):
        rec.record(data)
    quiet = rec.finalize().contact_summary[0]
    assert quiet[CS["n_contacts"]] > 0
    assert quiet[CS["unexpected_collision_flag"]] == 0.0


def test_collision_flags_gate_blips_duration_and_peak() -> None:
    policy = CollisionPolicy(
        force_n=5.0, top_normal_z=0.7, duration_sec=0.05, peak_force_n=40.0, monitor_period_sec=0.01
    )
    dt = 0.002  # one monitor sample per 5 physics steps

    def flags(forces: list[float]) -> list[bool]:
        return collision_flags(np.array(forces), policy, dt).tolist()

    # a 20 ms run holds at most 4 monitor samples (< 5) and is below the peak: a blip
    assert not any(flags([0.0] * 3 + [20.0] * 10 + [0.0] * 3))
    # 21 steps hold up to ceil(21 / 5) = 5 samples: the duration criterion is reachable
    run = [0.0] + [6.0] * 21 + [0.0]
    assert flags(run) == [False, *[True] * 21, False]
    assert not any(flags([0.0] + [6.0] * 20 + [0.0]))  # ceil(20 / 5) = 4 samples
    # isolated single steps each count one sample; five of them reach the criterion
    assert sum(flags([6.0, 0.0] * 5)) == 5
    assert sum(flags([6.0, 0.0] * 4)) == 0
    assert flags([0.0, 0.0, 41.0, 0.0]) == [False, False, True, False]  # one step above the peak
    assert flags([0.0, 40.0, 0.0]) == [False] * 3  # the peak criterion is strict (> 40 N)
    # the force threshold is strict and non-finite forces never count
    assert not any(flags([5.0] * 100))
    assert not any(flags([float("nan")] * 100))
    assert flags([]) == []
    with pytest.raises(ValueError, match="timestep_sec"):
        collision_flags(np.zeros(3), policy, 0.0)


def test_hand_pressing_the_floor_hard_is_unexpected() -> None:
    xml = _hand_variant("3 0 -0.95").replace(
        'name="base" pos="-3 0 1">', 'name="base" pos="-3 0 1"><freejoint/>'
    )
    summary = _summary_at_rest(
        xml + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"'), descriptor()
    )
    assert summary[CS["n_contacts"]] > 0
    assert summary[CS["ee_contact_flag"]] == 0.0
    assert summary[CS["unexpected_collision_flag"]] == 1.0


ARM_CHAIN = """
<body name="base" pos="0 0 1">
  <geom name="base_geom" type="sphere" size="0.1" contype="0" conaffinity="0"/>
  <site name="ee" size="0.01"/>
  <body name="link1" pos="0 0 0.05">
    <joint name="j1" type="hinge" axis="0 1 0"/>
    <geom name="link1_geom" type="sphere" size="0.1" {c1}/>
    <body name="link2" pos="0 0 0.05">
      <joint name="j2" type="hinge" axis="0 1 0"/>
      <geom name="link2_geom" type="sphere" size="0.1" {c2}/>
      <body name="link3" pos="0 0 0.05">
        <joint name="j3" type="hinge" axis="0 1 0"/>
        <geom name="link3_geom" type="sphere" size="0.1" {c3}/>
        <body name="hand" pos="0 0 0.05">
          <joint name="g1" type="slide" axis="1 0 0"/>
          <geom name="hand_geom" type="sphere" size="0.05" contype="0" conaffinity="0"/>
        </body>
      </body>
    </body>
  </body>
</body>
"""
ARM_ACTUATORS = """
<actuator>
  <motor name="a1" joint="j1" forcerange="-10 10" ctrlrange="-10 10"/>
  <motor name="a2" joint="j2" gear="2" forcerange="-20 20" ctrlrange="-20 20"/>
  <motor name="a3" joint="j3" ctrlrange="-100 100"/>
  <motor name="grip" joint="g1" forcerange="-4 4" ctrlrange="-4 4"/>
</actuator>
"""
NO_COLLIDE = 'contype="0" conaffinity="0"'


def arm_scene(c1: str = NO_COLLIDE, c2: str = NO_COLLIDE, c3: str = NO_COLLIDE) -> str:
    chain = ARM_CHAIN.format(c1=c1, c2=c2, c3=c3)
    return scene(chain + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"'), ARM_ACTUATORS)


ARM_DESC = descriptor(
    arm_joints=("j1", "j2", "j3"), arm_actuators=("a1", "a2", "a3"), arm_nm=(10.0, 40.0, 50.0)
)


def test_torque_load_ratios_and_power_for_known_actuator_forces() -> None:
    model, data = build(arm_scene())
    model.opt.gravity[:] = 0.0
    data.ctrl[:] = (
        5.0,
        4.0,
        30.0,
        4.0,
    )  # a1: 5/10, a2: 4/20, a3 (unlimited): 30*1/50, grip excluded
    qv = {
        n: model.jnt_dofadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)]
        for n in ("j1", "j2", "j3")
    }
    data.qvel[qv["j1"]] = 0.7
    data.qvel[qv["j2"]] = -0.3
    data.qvel[qv["j3"]] = 0.2
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    row = rec.finalize().canonical[0]
    assert row[CH["max_torque_load_ratio"]] == pytest.approx(0.6, rel=1e-5)
    assert row[CH["mean_torque_load_ratio"]] == pytest.approx((0.5 + 0.2 + 0.6) / 3, rel=1e-5)
    # joint torques: 5, 4 * gear 2 = 8, 30; power = |5*0.7| + |8*-0.3| + |30*0.2|
    assert row[CH["mechanical_power_w"]] == pytest.approx(3.5 + 2.4 + 6.0, rel=1e-5)


def test_unlimited_geared_actuator_ratio_is_joint_torque_over_descriptor_limit() -> None:
    """Non-force-limited actuator: ratio = |force| * |gear| / arm_nm (joint torque / limit)."""
    xml = arm_scene().replace(
        '<motor name="a3" joint="j3" ctrlrange="-100 100"/>',
        '<motor name="a3" joint="j3" gear="3" ctrlrange="-100 100"/>',
    )
    model, data = build(xml)
    model.opt.gravity[:] = 0.0
    data.ctrl[:] = (0.0, 0.0, 10.0, 0.0)  # a3 force 10 -> joint torque 30 of arm_nm 50
    dof = int(model.jnt_dofadr[mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, "j3")])
    data.qvel[dof] = 0.5
    mj.mj_forward(model, data)
    assert (
        float(model.actuator_gear[mj.mj_name2id(model, mj.mjtObj.mjOBJ_ACTUATOR, "a3")][0]) == 3.0
    )
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    row = rec.finalize().canonical[0]
    assert row[CH["max_torque_load_ratio"]] == pytest.approx(30.0 / 50.0, rel=1e-5)
    assert row[CH["mean_torque_load_ratio"]] == pytest.approx(30.0 / 50.0 / 3, rel=1e-5)
    assert row[CH["mechanical_power_w"]] == pytest.approx(30.0 * 0.5, rel=1e-5)


def test_arm_link_floor_contact_is_unexpected() -> None:
    free_air = arm_scene()
    model, data = build(free_air)
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    quiet = rec.finalize().contact_summary[0]
    assert quiet[CS["n_contacts"]] == 0 and quiet[CS["unexpected_collision_flag"]] == 0.0

    # a colliding link sunk into the floor (link bodies sit at z = 1.05 / 1.1 / 1.15 in the world)
    sunk = arm_scene(c1="").replace(
        '<body name="base" pos="0 0 1">', '<body name="base" pos="0 0 -0.95">'
    )
    model, data = build(sunk)
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    summary = rec.finalize().contact_summary[0]
    assert summary[CS["n_contacts"]] >= 1
    assert summary[CS["unexpected_collision_flag"]] == 1.0
    assert summary[CS["ee_contact_flag"]] == 0.0


def test_arm_self_collision_flag_only_beyond_adjacent_links() -> None:
    # link1 and link3 (two links apart) overlap: unexpected. link1 / link2 are adjacent
    # (parent/child) and only collide through an explicit <pair>: expected, not flagged.
    far = arm_scene(c1="", c2=NO_COLLIDE, c3="")
    far = far.replace('<body name="link2" pos="0 0 0.05">', '<body name="link2" pos="0 0 0.0">')
    far = far.replace('<body name="link3" pos="0 0 0.05">', '<body name="link3" pos="0 0 0.0">')
    model, data = build(far)
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    assert rec.finalize().contact_summary[0, CS["unexpected_collision_flag"]] == 1.0

    adjacent = arm_scene(c1=NO_COLLIDE, c2=NO_COLLIDE, c3=NO_COLLIDE)
    adjacent = adjacent.replace(
        "<actuator>",
        '<contact><pair geom1="link1_geom" geom2="link2_geom"/></contact><actuator>',
    )
    model, data = build(adjacent)
    mj.mj_forward(model, data)
    rec = CanonicalRecorder(model, ARM_DESC, 2)
    rec.record(data)
    summary = rec.finalize().contact_summary[0]
    assert summary[CS["n_contacts"]] >= 1
    assert summary[CS["unexpected_collision_flag"]] == 0.0


# --------------------------------------------------------------------------- jerk / downsample
def test_jerk_of_known_signals() -> None:
    dt = 0.002
    t = np.arange(100) * dt
    quad = np.stack([0.5 * 3.0 * t**2, np.zeros_like(t), np.zeros_like(t)], axis=1)
    jerk = ee_jerk_norm(quad, dt)
    assert jerk.shape == (100,)
    assert jerk[0] == 0.0 and jerk[-1] == 0.0  # padded edges
    np.testing.assert_allclose(jerk[1:-1], 3.0, rtol=1e-6)

    w = 2 * np.pi * 5.0
    sine = np.stack([np.zeros_like(t), 2.0 * np.sin(w * t), np.zeros_like(t)], axis=1)
    jerk = ee_jerk_norm(sine, dt)
    np.testing.assert_allclose(
        jerk[1:-1], 2.0 * w**2 * np.abs(np.sin(w * t[1:-1])), rtol=1e-3, atol=1.0
    )

    assert not ee_jerk_norm(np.zeros((2, 3)), dt).any()  # too short to differentiate
    assert ee_jerk_norm(np.zeros((0, 3)), dt).shape == (0,)
    with pytest.raises(ValueError, match="timestep"):
        ee_jerk_norm(quad, 0.0)


def test_jerk_channel_of_force_ramp_on_a_free_mass() -> None:
    model, data = build(scene(FREE_BODY + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')))
    model.opt.gravity[:] = 0.0
    base = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, "base")
    mass = float(model.body_subtreemass[base])  # 2 + 1 kg
    k = 6.0  # force ramp N/s along x: da/dt = k / mass is the jerk
    rec = CanonicalRecorder(model, descriptor(), 100)
    for n in range(100):
        data.xfrc_applied[base, 0] = k * n * model.opt.timestep
        mj.mj_step(model, data)
        rec.record(data)
    # a force applied at the body origin (not the CoM) also torques the body: compare |jerk|
    # of the ee velocity only along the linear channels via the world-frame x force
    res = rec.finalize()
    j = res.canonical[2:-2, CH["ee_jerk_norm_mps3"]]
    assert np.isfinite(j).all()
    assert j.mean() == pytest.approx(k / mass, rel=0.1)


def test_canonical_50hz_is_block_mean_of_canonical() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    data.qvel[0] = 1.0
    rec = CanonicalRecorder(model, descriptor(), 107)
    run(model, data, rec, 107)
    res = rec.finalize()
    assert res.canonical_50hz.shape == (10, C_CANON)
    assert res.canonical_50hz.dtype == np.float32
    np.testing.assert_array_equal(res.canonical_50hz, block_mean_downsample(res.canonical))


# --------------------------------------------------------------------------- robustness
def test_buffers_are_independent_of_later_mjdata_mutation() -> None:
    model, data = build(scene(FREE_BODY + OBJECT_BOX.replace('pos="0 0 0.1"', 'pos="9 9 9"')))
    data.qvel[:3] = (0.3, 0.0, 0.0)  # free fall: rows keep changing
    rec = CanonicalRecorder(model, descriptor(), 40)
    run(model, data, rec, 20)
    before = rec.finalize()
    # clobber every mjData field the recorder could be viewing, then keep going
    mj.mj_resetData(model, data)
    data.qvel[:] = 123.0
    data.cvel[:] = 55.0
    data.efc_force[:] = 77.0
    again = rec.finalize()
    np.testing.assert_array_equal(before.canonical, again.canonical)
    np.testing.assert_array_equal(before.contact_summary, again.contact_summary)
    # results own their memory: mutating one does not change the next finalize()
    before.canonical[:] = -1.0
    np.testing.assert_array_equal(rec.finalize().canonical, again.canonical)
    # consecutive rows are not identical (a missing copy would freeze them)
    assert not np.array_equal(again.canonical[0], again.canonical[-1])


def test_partial_recording_returns_only_recorded_rows() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    rec = CanonicalRecorder(model, descriptor(), 100)
    run(model, data, rec, 30)  # e.g. Pass 1 aborted on divergence
    assert rec.n_recorded == 30
    res = rec.finalize()
    assert res.canonical.shape == (30, C_CANON)
    assert res.canonical_50hz.shape == (3, C_CANON)


def test_zero_recorded_steps_finalize_without_error() -> None:
    model, _ = build(scene(ROBOT_STATIC + OBJECT_BOX))
    res = CanonicalRecorder(model, descriptor(), 5).finalize()
    assert res.canonical.shape == (0, C_CANON)
    assert res.contact_summary.shape == (0, 8)
    assert res.canonical_50hz.shape == (0, C_CANON)


def test_recording_past_capacity_raises() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    rec = CanonicalRecorder(model, descriptor(), 2)
    run(model, data, rec, 2)
    with pytest.raises(IndexError, match="n_steps"):
        rec.record(data)


def test_nan_state_does_not_crash_record_or_finalize() -> None:
    model, data = build(scene(ROBOT_STATIC + OBJECT_BOX))
    rec = CanonicalRecorder(model, descriptor(), 30)
    run(model, data, rec, 10)
    data.qvel[:] = np.nan
    data.cvel[:] = np.nan
    data.actuator_force[:] = np.nan
    rec.record(data)
    res = rec.finalize()
    assert res.canonical.shape == (11, C_CANON)
    assert res.canonical_50hz.shape == (1, C_CANON)


def test_constructor_rejects_bad_inputs() -> None:
    model, _ = build(scene(ROBOT_STATIC + OBJECT_BOX))
    with pytest.raises(ValueError, match="n_steps"):
        CanonicalRecorder(model, descriptor(), 0)
    with pytest.raises(ValueError, match="no_such_site"):
        CanonicalRecorder(model, descriptor(ee_site="no_such_site"), 5)
    pyramidal, _ = build(
        scene(ROBOT_STATIC + OBJECT_BOX).replace('cone="elliptic"', 'cone="pyramidal"')
    )
    with pytest.raises(ValueError, match="elliptic"):
        CanonicalRecorder(pyramidal, descriptor(), 5)
    arm_model, _ = build(arm_scene())
    wrong = descriptor(
        arm_joints=("j2", "j1", "j3"), arm_actuators=("a1", "a2", "a3"), arm_nm=(1.0, 1.0, 1.0)
    )
    with pytest.raises(ValueError, match="actuator"):
        CanonicalRecorder(arm_model, wrong, 5)


# --------------------------------------------------------------------------- real scenes
REAL_MODELS = ("franka_panda", "ur5e_2f85")


def load_real(robot_model: str) -> tuple[Any, Any, RobotDescriptor]:
    desc = load_robot_descriptor(robot_model)
    model = mj.MjModel.from_xml_path(str(desc.resolve(desc.scene_file)))
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(
        model, data, mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe)
    )
    data.ctrl[:] = model.key_ctrl[0]
    return model, data, desc


@pytest.mark.parametrize("robot_model", REAL_MODELS)
def test_real_scene_objects_at_rest_on_the_table(robot_model: str) -> None:
    model, data, desc = load_real(robot_model)
    steps = 400
    rec = CanonicalRecorder(model, desc, steps)
    run(model, data, rec, steps)
    res = rec.finalize()
    assert res.canonical.shape == (steps, C_CANON)
    assert np.isfinite(res.canonical).all()
    assert np.isfinite(res.contact_summary).all()
    # cylinder (0.15 kg) + box (0.1 kg) rest on the table; the arm holds the home pose
    weight = (0.15 + 0.1) * G
    assert res.canonical[-1, CH["total_normal_force_n"]] == pytest.approx(weight, rel=0.05)
    assert res.contact_summary[-1, CS["n_contacts"]] >= 2
    assert res.contact_summary[:, CS["unexpected_collision_flag"]].max() == 0.0
    assert res.contact_summary[:, CS["ee_contact_flag"]].max() == 0.0
    assert (res.canonical[:, CH["max_torque_load_ratio"]] > 0).any()
    assert (
        res.canonical[:, CH["max_torque_load_ratio"]]
        >= res.canonical[:, CH["mean_torque_load_ratio"]]
    ).all()
    assert (res.canonical[:, CH["max_torque_load_ratio"]] <= 1.0 + 1e-4).all()  # forcerange clamp
    assert res.canonical[-1, CH["mechanical_power_w"]] >= 0.0


@pytest.mark.parametrize("robot_model", REAL_MODELS)
def test_real_scene_moving_arm_has_velocity_and_power(robot_model: str) -> None:
    model, data, desc = load_real(robot_model)
    rec = CanonicalRecorder(model, desc, 300)
    base_ctrl = np.array(data.ctrl, copy=True)
    for k in range(300):
        data.ctrl[: len(desc.arm_actuators)] = base_ctrl[: len(desc.arm_actuators)] + 0.2 * np.sin(
            0.02 * k + np.arange(len(desc.arm_actuators))
        )
        mj.mj_step(model, data)
        rec.record(data)
    res = rec.finalize()
    assert np.linalg.norm(res.canonical[:, 0:3], axis=1).max() > 0.01
    assert np.linalg.norm(res.canonical[:, 6:9], axis=1).max() > 0.001
    assert res.canonical[:, CH["mechanical_power_w"]].max() > 0.0
    assert np.isfinite(res.canonical).all()

    # moving multi-body chain: EE twist and CoM velocity agree with MuJoCo's own helpers
    mj.mj_forward(model, data)
    probe = CanonicalRecorder(model, desc, 1)
    probe.record(data)
    row = probe.finalize().canonical[0]
    site = mj.mj_name2id(model, mj.mjtObj.mjOBJ_SITE, desc.ee_site)
    twist = np.zeros(6)
    mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_SITE, site, twist, 0)
    np.testing.assert_allclose(row[0:3], twist[3:6], atol=1e-6)
    np.testing.assert_allclose(row[3:6], twist[0:3], atol=1e-6)
    mj.mj_subtreeVel(model, data)
    base = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, desc.base_body)
    np.testing.assert_allclose(row[6:9], data.subtree_linvel[base], atol=1e-6)


def test_record_cost_on_the_franka_scene_is_small() -> None:
    model, data, desc = load_real("franka_panda")
    steps = 1500
    rec = CanonicalRecorder(model, desc, steps)
    run(model, data, rec, 50)  # warm up (numba compile / cache load, first contacts)
    rec = CanonicalRecorder(model, desc, steps)
    total = 0.0
    for _ in range(steps):
        mj.mj_step(model, data)
        t0 = time.perf_counter()
        rec.record(data)
        total += time.perf_counter() - t0
    per_call_us = total / steps * 1e6
    print(f"canonical record(): {per_call_us:.1f} us/call on franka_panda ({data.ncon} contacts)")
    assert per_call_us < 5 * 150.0  # target 150 us; loose 5x bound (CI noise)


def test_descriptor_helper_points_at_real_files() -> None:
    # guards the helper itself: the descriptor file the tests clone must exist
    assert Path(DESCRIPTOR_DIR / "franka_panda.yaml").is_file()
