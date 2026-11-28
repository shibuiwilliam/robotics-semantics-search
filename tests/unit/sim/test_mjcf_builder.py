"""Tests for ``robosearch.sim.mjcf_builder`` (task P1-05).

Hermetic and headless: no GL, no rendering, no network. Every physical claim is verified on the
COMPILED model (``mujoco.MjModel.from_xml_string`` of the stored text), never on the XML alone.
MuJoCo is imported only through ``robosearch.sim.import_mujoco()``; ``os.environ``, the repository
and ``~/.cache`` are left untouched (a dedicated test checks this).
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pytest

from robosearch.schemas.episode import CtrlMode
from robosearch.sim import configure_mujoco_gl, import_mujoco
from robosearch.sim._mjcf.flatten import flatten_scene
from robosearch.sim._mjcf.xmlutil import to_canonical_xml
from robosearch.sim.mjcf_builder import (
    FALLBACK_JOINT_DAMPING_NM_S_PER_RAD,
    LIGHTING_PRESETS,
    MENAGERIE_ROOT_PLACEHOLDER,
    OBJECT_CONTACT_PRIORITY,
    VELOCITY_CTRL_LIMIT_RADPS,
    BuiltScene,
    CameraConfig,
    MenagerieCommitError,
    MenagerieCommitMismatch,
    SceneParams,
    build_scene,
    compute_asset_manifest_sha256,
    load_model,
    read_menagerie_head,
)
from robosearch.sim.robot_descriptor import RobotDescriptor, load_robot_descriptor, repo_root

ROBOTS = ("franka_panda", "ur5e_2f85")
REPO = repo_root()
PINNED = "79a68d43c43bf2a2b281495be4c0fe7759506db2"
MENAGERIE = REPO / "third_party" / "mujoco_menagerie"
SHA = r"^[0-9a-f]{64}$"


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    with pytest.MonkeyPatch.context() as patch:
        # The repo's own auto-selection (respects an existing MUJOCO_GL; glfw on macOS, egl or
        # osmesa on Linux); patch.setenv records the original value so it is restored afterwards.
        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))
        yield import_mujoco()


@cache
def _build(
    robot: str,
    *,
    mass: float = 0.15,
    friction: float = 1.0,
    gravity: float = 9.81,
    damping: float = 1.0,
    light: str = "default",
    mode: str = "position",
    shape: str = "cylinder",
    cams: tuple[tuple[str, int, int, float], ...] = (),
) -> BuiltScene:
    params = SceneParams(
        object_mass_kg=mass,
        surface_friction=friction,
        gravity_mps2=gravity,
        joint_damping_scale=damping,
        lighting_preset=light,  # type: ignore[arg-type]
        ctrl_mode=CtrlMode(mode),
        object_shape=shape,  # type: ignore[arg-type]
    )
    cameras = {n: CameraConfig(width_px=w, height_px=h, fovy_deg=f) for n, w, h, f in cams}
    return build_scene(robot, params, cameras=cameras or None)


_MODELS: dict[str, Any] = {}


def _model(built: BuiltScene) -> Any:
    """Compiled model of a built scene, memoized by ``mjcf_sha256`` (tests never mutate it)."""
    if built.mjcf_sha256 not in _MODELS:
        _MODELS[built.mjcf_sha256] = load_model(built)
    return _MODELS[built.mjcf_sha256]


def _id(mj: Any, model: Any, obj: str, name: str) -> int:
    found = int(mj.mj_name2id(model, getattr(mj.mjtObj, f"mjOBJ_{obj.upper()}"), name))
    assert found >= 0, f"{obj} {name!r} missing"
    return found


def _base_model(mj: Any, robot: str) -> Any:
    """The hand-written scene (with MJCF ``<attach>``) compiled straight from the repo files."""
    desc = load_robot_descriptor(robot)
    return mj.MjModel.from_xml_path(str(desc.resolve(desc.scene_file)))


def _desc(robot: str) -> RobotDescriptor:
    return load_robot_descriptor(robot)


# ------------------------------------------------------------------------ flattening
@pytest.mark.parametrize("robot", ROBOTS)
def test_flattened_scene_equals_attach_scene(mj: Any, robot: str) -> None:
    """The self-contained XML (no include / attach / model asset) is the same model."""
    desc = _desc(robot)
    flat_text = to_canonical_xml(
        flatten_scene(desc.resolve(desc.scene_file), desc.resolve(desc.menagerie_root))
    )
    for needle in ("<include", "<attach", "<model "):
        assert needle not in flat_text
    flat = load_model(flat_text)
    base = _base_model(mj, robot)
    for attr in ("nq", "nv", "nu", "nbody", "ngeom", "njnt", "nsite", "ntendon", "neq", "nmesh"):
        assert getattr(flat, attr) == getattr(base, attr), attr
    counts = {
        "BODY": "nbody",
        "JOINT": "njnt",
        "GEOM": "ngeom",
        "SITE": "nsite",
        "ACTUATOR": "nu",
        "TENDON": "ntendon",
        "MESH": "nmesh",
        "MATERIAL": "nmat",
    }
    for kind, count_attr in counts.items():
        count = int(getattr(base, count_attr))
        a = [mj.mj_id2name(flat, getattr(mj.mjtObj, f"mjOBJ_{kind}"), i) for i in range(count)]
        b = [mj.mj_id2name(base, getattr(mj.mjtObj, f"mjOBJ_{kind}"), i) for i in range(count)]
        assert a == b, kind
    for arr in (
        "qpos0",
        "body_mass",
        "body_pos",
        "body_quat",
        "body_inertia",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_friction",
        "geom_priority",
        "geom_contype",
        "geom_conaffinity",
        "jnt_range",
        "jnt_axis",
        "dof_damping",
        "dof_armature",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_ctrlrange",
        "actuator_forcerange",
        "eq_data",
        "key_qpos",
        "key_ctrl",
    ):
        np.testing.assert_allclose(getattr(flat, arr), getattr(base, arr), atol=1e-12, err_msg=arr)


# ------------------------------------------------------------------- applied parameters
@pytest.mark.parametrize("robot", ROBOTS)
def test_mass_gravity_friction_applied_on_compiled_model(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    built = _build(robot, mass=0.321, friction=0.37, gravity=3.7)
    model = _model(built)
    obj = desc.objects["cylinder"]
    body = _id(mj, model, "body", obj.body)
    geom = _id(mj, model, "geom", obj.geom)
    table = _id(mj, model, "geom", desc.table_geom)
    assert model.body_mass[body] == pytest.approx(0.321, rel=1e-12)
    np.testing.assert_allclose(model.opt.gravity, [0.0, 0.0, -3.7], atol=1e-12)
    assert model.geom_friction[geom][0] == pytest.approx(0.37, rel=1e-12)
    assert model.geom_friction[table][0] == pytest.approx(0.37, rel=1e-12)
    # torsional / rolling components keep the scene values
    np.testing.assert_allclose(model.geom_friction[geom][1:], [0.005, 0.0001])
    assert model.geom_priority[geom] == OBJECT_CONTACT_PRIORITY
    others = np.delete(model.geom_priority, geom)
    assert int(others.max()) < OBJECT_CONTACT_PRIORITY
    assert built.applied.friction_geoms == (obj.geom, desc.table_geom)


@pytest.mark.parametrize("robot", ROBOTS)
def test_everything_else_is_untouched(mj: Any, robot: str) -> None:
    """Only the documented geoms/joints change; the rest equals the hand-written scene."""
    desc = _desc(robot)
    built = _build(robot, mass=0.4, friction=0.6, gravity=9.81, damping=1.0)
    model = _model(built)
    base = _base_model(mj, robot)
    inactive = desc.objects["box"]
    drop = _id(mj, base, "geom", inactive.geom)
    expected = np.delete(np.array(base.geom_friction), drop, axis=0)
    got = np.array(model.geom_friction)
    keep = np.ones(len(got), dtype=bool)
    for name in (desc.objects["cylinder"].geom, desc.table_geom):
        keep[_id(mj, model, "geom", name)] = False
    np.testing.assert_allclose(got[keep], expected[keep])
    np.testing.assert_allclose(
        np.delete(np.array(base.geom_size), drop, axis=0), np.array(model.geom_size)
    )


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_joint_damping_scale_applied_to_arm_joints_only(mj: Any, robot: str, scale: float) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, damping=scale))
    base = _base_model(mj, robot)
    arm = {n for n in desc.arm_joints}
    for j in range(model.njnt):
        name = mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, j)
        dof = model.jnt_dofadr[j]
        if name in arm:
            nominal = base.dof_damping[base.jnt_dofadr[_id(mj, base, "joint", name)]]
            if nominal <= 0.0:
                nominal = FALLBACK_JOINT_DAMPING_NM_S_PER_RAD
            assert model.dof_damping[dof] == pytest.approx(nominal * scale, rel=1e-12), name
        elif name in desc.gripper_joints:
            bj = _id(mj, base, "joint", name)
            assert model.dof_damping[dof] == pytest.approx(base.dof_damping[base.jnt_dofadr[bj]])


@pytest.mark.parametrize("robot", ROBOTS)
def test_object_choice_removes_the_inactive_object(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    base = _base_model(mj, robot)
    pairs: tuple[tuple[Literal["cylinder", "box"], Literal["cylinder", "box"]], ...] = (
        ("cylinder", "box"),
        ("box", "cylinder"),
    )
    for shape, other in pairs:
        built = _build(robot, shape=shape)
        model = _model(built)
        assert model.nq == base.nq - 7
        assert int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, desc.objects[shape].body)) >= 0
        assert int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, desc.objects[other].body)) == -1
        assert int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, desc.home_keyframe)) >= 0
        assert built.applied.object_body == desc.objects[shape].body
        # home keyframe puts the active object at its resting pose
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, _id(mj, model, "key", desc.home_keyframe))
        jid = _id(mj, model, "joint", desc.objects[shape].joint)
        adr = model.jnt_qposadr[jid]
        np.testing.assert_allclose(data.qpos[adr : adr + 3], desc.objects[shape].home_pos_m)


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("preset", sorted(LIGHTING_PRESETS))
def test_lighting_presets_applied(mj: Any, robot: str, preset: str) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, light=preset))
    spec = LIGHTING_PRESETS[preset]
    for name in desc.lights:
        lid = _id(mj, model, "light", name)
        np.testing.assert_allclose(model.light_diffuse[lid], spec.light_diffuse)
        np.testing.assert_allclose(model.light_specular[lid], spec.light_specular)
    head = model.vis.headlight
    np.testing.assert_allclose(head.diffuse, spec.headlight_diffuse)
    np.testing.assert_allclose(head.ambient, spec.headlight_ambient)
    np.testing.assert_allclose(head.specular, spec.headlight_specular)


def test_lighting_presets_are_distinct() -> None:
    assert set(LIGHTING_PRESETS) == {"default", "dim", "bright", "warm", "cool"}
    assert len({repr(v) for v in LIGHTING_PRESETS.values()}) == 5


def test_default_lighting_matches_the_scene_it_replaces(mj: Any) -> None:
    for robot in ROBOTS:
        model = _model(_build(robot, light="default"))
        base = _base_model(mj, robot)
        np.testing.assert_allclose(model.light_diffuse, base.light_diffuse)
        np.testing.assert_allclose(model.light_specular, base.light_specular)
        np.testing.assert_allclose(model.vis.headlight.diffuse, base.vis.headlight.diffuse)
        np.testing.assert_allclose(model.vis.headlight.ambient, base.vis.headlight.ambient)


# ------------------------------------------------------------------ effective contact friction
def _contacts_between(
    mj: Any, model: Any, data: Any, geom: int, other_bodies: set[int]
) -> list[Any]:
    hits: list[Any] = []
    for i in range(data.ncon):
        c = data.contact[i]
        pair = (int(c.geom1), int(c.geom2))
        if geom in pair:
            peer = pair[1] if pair[0] == geom else pair[0]
            if int(model.geom_bodyid[peer]) in other_bodies:
                hits.append(c)
    return hits


def _descendants(model: Any, root_body: int) -> set[int]:
    found = {root_body}
    for b in range(model.nbody):
        chain = b
        while chain != 0:
            if chain == root_body:
                found.add(b)
                break
            chain = int(model.body_parentid[chain])
    return found


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("friction", [0.25, 1.4])
def test_effective_contact_friction_is_the_parameter(mj: Any, robot: str, friction: float) -> None:
    """Every contact of the object (table, finger pads, hand) uses exactly ``surface_friction``.

    MuJoCo normally takes the max of the two geoms; ``priority`` on the object makes its own
    friction authoritative, so the gripper pads cannot mask the parameter.
    """
    desc = _desc(robot)
    built = _build(robot, friction=friction)
    model = _model(built)
    obj = desc.objects["cylinder"]
    geom = _id(mj, model, "geom", obj.geom)
    hand = _descendants(model, _id(mj, model, "body", desc.hand_body))
    table_body = int(model.geom_bodyid[_id(mj, model, "geom", desc.table_geom)])

    # (a) resting on the table at the home pose
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, _id(mj, model, "key", desc.home_keyframe))
    for _ in range(100):
        data.ctrl[:] = model.key_ctrl[_id(mj, model, "key", desc.home_keyframe)]
        mj.mj_step(model, data)
    on_table = _contacts_between(mj, model, data, geom, {table_body})
    assert on_table, "object does not touch the table"
    assert all(float(c.friction[0]) == pytest.approx(friction) for c in on_table)

    # (b) squeezed between the closed fingers, gravity off so it stays in the grasp region
    model.opt.gravity[:] = 0.0
    data = mj.MjData(model)
    key = _id(mj, model, "key", desc.home_keyframe)
    mj.mj_resetDataKeyframe(model, data, key)
    mj.mj_forward(model, data)
    jid = _id(mj, model, "joint", obj.joint)
    adr = model.jnt_qposadr[jid]
    data.qpos[adr : adr + 3] = data.site_xpos[_id(mj, model, "site", desc.ee_site)]
    ctrl = np.array(model.key_ctrl[key])
    gripper = _id(mj, model, "actuator", desc.gripper_actuators[0])
    ctrl[gripper] = desc.gripper_closed_ctrl
    for _ in range(300):
        data.ctrl[:] = ctrl
        mj.mj_step(model, data)
    grasp = _contacts_between(mj, model, data, geom, hand)
    assert grasp, "gripper never touched the object"
    assert all(float(c.friction[0]) == pytest.approx(friction) for c in grasp)
    # the touch sensors on the pads feel it
    touch = [s for s in built.sensor_layout if s.kind == "touch"]
    assert len(touch) == 2
    assert sum(float(data.sensordata[s.adr]) for s in touch) > 0.0


# --------------------------------------------------------------------------- ctrl_mode
def _arm_rows(mj: Any, model: Any, desc: RobotDescriptor) -> list[int]:
    return [_id(mj, model, "actuator", n) for n in desc.arm_actuators]


@pytest.mark.parametrize("robot", ROBOTS)
def test_position_mode_keeps_the_menagerie_servos(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, mode="position"))
    base = _base_model(mj, robot)
    k = desc.gripper_force_scale  # the gripper force is scaled by the descriptor (tested below)
    for name in (*desc.arm_actuators, *desc.gripper_actuators):
        a, b = _id(mj, model, "actuator", name), _id(mj, base, "actuator", name)
        scale = k if name in desc.gripper_actuators else 1.0
        for arr in (
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_ctrlrange",
            "actuator_forcerange",
            "actuator_biastype",
            "actuator_gaintype",
        ):
            want = np.array(getattr(base, arr)[b])
            if arr == "actuator_forcerange":
                want = want * scale
            elif arr == "actuator_gainprm":
                want[0] *= scale
            elif arr == "actuator_biasprm":
                want[1:3] *= scale
            np.testing.assert_allclose(getattr(model, arr)[a], want, err_msg=name)
    forcerange = np.array([model.actuator_forcerange[a][1] for a in _arm_rows(mj, model, desc)])
    np.testing.assert_allclose(forcerange, desc.torque_limits.arm_nm)


def test_velocity_ctrl_limit_value_is_pinned() -> None:
    """The velocity-mode ctrl limit is part of the scene contract: changing it is a decision."""
    assert VELOCITY_CTRL_LIMIT_RADPS == 2.0


def test_asset_outside_asset_dirs_raises() -> None:
    """Every ``file=`` reference must lie in a hashed asset dir (else the manifest hash lies)."""
    from robosearch.sim.mjcf_builder import (
        _check_assets_are_covered,  # pyright: ignore[reportPrivateUsage]
    )

    root = MENAGERIE_ROOT_PLACEHOLDER
    inside = f'<mesh file="{root}/robot/assets/link0.stl"/>'
    _check_assets_are_covered(inside, ("robot/assets",))  # covered: no error
    _check_assets_are_covered("<mujoco/>", ("robot/assets",))  # no references: no error
    outside = f'<mesh file="{root}/other_robot/assets/link0.stl"/>'
    with pytest.raises(ValueError, match="outside the descriptor asset_dirs"):
        _check_assets_are_covered(outside, ("robot/assets",))
    with pytest.raises(ValueError, match="outside the descriptor asset_dirs"):
        _check_assets_are_covered(inside + outside, ("robot/assets",))
    with pytest.raises(ValueError, match="outside the descriptor asset_dirs"):
        _check_assets_are_covered('<mesh file="/abs/elsewhere/x.stl"/>', ("robot/assets",))
    # a sibling directory sharing the prefix of an asset dir is not covered either
    sibling = f'<mesh file="{root}/robot/assets_extra/x.stl"/>'
    with pytest.raises(ValueError, match="outside the descriptor asset_dirs"):
        _check_assets_are_covered(sibling, ("robot/assets",))


@pytest.mark.parametrize("robot", ROBOTS)
def test_velocity_mode_arm_actuators_are_velocity_servos(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, mode="velocity"))
    base = _base_model(mj, robot)
    for name in desc.arm_actuators:
        a, b = _id(mj, model, "actuator", name), _id(mj, base, "actuator", name)
        kv = -float(base.actuator_biasprm[b][2])
        assert kv > 0.0
        assert model.actuator_gainprm[a][0] == pytest.approx(kv)
        np.testing.assert_allclose(model.actuator_biasprm[a][:3], [0.0, 0.0, -kv])
        assert model.actuator_biastype[a] == mj.mjtBias.mjBIAS_AFFINE
        np.testing.assert_allclose(
            model.actuator_ctrlrange[a], [-VELOCITY_CTRL_LIMIT_RADPS, VELOCITY_CTRL_LIMIT_RADPS]
        )
        np.testing.assert_allclose(model.actuator_forcerange[a], base.actuator_forcerange[b])


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("mode", ["torque", "impedance"])
def test_torque_and_impedance_modes_are_motors(mj: Any, robot: str, mode: str) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, mode=mode))
    for name, limit in zip(desc.arm_actuators, desc.torque_limits.arm_nm, strict=True):
        a = _id(mj, model, "actuator", name)
        assert model.actuator_gainprm[a][0] == 1.0
        assert not np.any(model.actuator_gainprm[a][1:])
        assert not np.any(model.actuator_biasprm[a])
        assert model.actuator_biastype[a] == mj.mjtBias.mjBIAS_NONE
        assert model.actuator_gaintype[a] == mj.mjtGain.mjGAIN_FIXED
        np.testing.assert_allclose(model.actuator_forcerange[a], [-limit, limit])
        np.testing.assert_allclose(model.actuator_ctrlrange[a], [-limit, limit])


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("mode", ["velocity", "torque", "impedance"])
def test_gripper_actuator_is_identical_in_every_mode(mj: Any, robot: str, mode: str) -> None:
    desc = _desc(robot)
    ref = _model(_build(robot, mode="position"))
    model = _model(_build(robot, mode=mode))
    for name in desc.gripper_actuators:
        a = _id(mj, model, "actuator", name)
        for arr in (
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_ctrlrange",
            "actuator_forcerange",
            "actuator_biastype",
        ):
            np.testing.assert_array_equal(getattr(model, arr)[a], getattr(ref, arr)[a])


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("mode", ["position", "velocity", "torque", "impedance"])
def test_500_steps_at_home_are_finite(mj: Any, robot: str, mode: str) -> None:
    desc = _desc(robot)
    model = _model(_build(robot, mode=mode))
    data = mj.MjData(model)
    key = _id(mj, model, "key", desc.home_keyframe)
    mj.mj_resetDataKeyframe(model, data, key)
    for _ in range(500):
        data.ctrl[:] = model.key_ctrl[key]
        mj.mj_step(model, data)
        assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.sensordata).all()
    if mode == "position":
        arm = desc.home_arm_qpos
        qadr = [model.jnt_qposadr[_id(mj, model, "joint", j)] for j in desc.arm_joints]
        np.testing.assert_allclose(data.qpos[qadr], arm, atol=0.05)


@pytest.mark.parametrize("robot", ROBOTS)
def test_home_ctrl_is_zero_for_non_position_arm_modes(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    for mode in ("velocity", "torque"):
        model = _model(_build(robot, mode=mode))
        key = _id(mj, model, "key", desc.home_keyframe)
        rows = _arm_rows(mj, model, desc)
        assert not np.any(np.array(model.key_ctrl[key])[rows])


# ----------------------------------------------------------------------------- cameras
@pytest.mark.parametrize("robot", ROBOTS)
def test_cameras_sit_on_the_mount_sites(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    built = _build(robot)
    model = _model(built)
    assert built.camera_names == ("wrist_cam", "third_person_cam")
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, _id(mj, model, "key", desc.home_keyframe))
    mj.mj_forward(model, data)
    for cam, mount in (
        ("wrist_cam", desc.wrist_cam_mount),
        ("third_person_cam", desc.third_person_cam_mount),
    ):
        cid, sid = _id(mj, model, "camera", cam), _id(mj, model, "site", mount)
        np.testing.assert_allclose(data.cam_xpos[cid], data.site_xpos[sid], atol=1e-9)
        np.testing.assert_allclose(data.cam_xmat[cid], data.site_xmat[sid], atol=1e-9)
        assert tuple(model.cam_resolution[cid]) == (320, 240)
    wrist = _id(mj, model, "camera", "wrist_cam")
    assert int(model.cam_bodyid[wrist]) == _id(mj, model, "body", desc.wrist_cam_mount_body)
    assert int(model.cam_bodyid[_id(mj, model, "camera", "third_person_cam")]) == 0


@pytest.mark.parametrize("robot", ROBOTS)
def test_camera_resolution_and_fovy_are_configurable(mj: Any, robot: str) -> None:
    built = _build(
        robot, cams=(("wrist_cam", 640, 480, 70.0), ("third_person_cam", 1280, 720, 35.5))
    )
    model = _model(built)
    w, t = _id(mj, model, "camera", "wrist_cam"), _id(mj, model, "camera", "third_person_cam")
    assert tuple(model.cam_resolution[w]) == (640, 480)
    assert tuple(model.cam_resolution[t]) == (1280, 720)
    assert model.cam_fovy[w] == pytest.approx(70.0)
    assert model.cam_fovy[t] == pytest.approx(35.5)
    # the offscreen buffer must fit the largest requested render
    assert model.vis.global_.offwidth >= 1280 and model.vis.global_.offheight >= 720
    assert {c.name: (c.width_px, c.height_px) for c in built.cameras} == {
        "wrist_cam": (640, 480),
        "third_person_cam": (1280, 720),
    }


# ----------------------------------------------------------------------------- sensors
EXPECTED_KINDS = (
    "accelerometer",
    "gyro",
    "force",
    "torque",
    "touch",
    "jointpos",
    "jointvel",
    "actuatorfrc",
    "framepos",
    "framequat",
    "rangefinder",
)
SENSOR_TYPE = {
    "accelerometer": "mjSENS_ACCELEROMETER",
    "gyro": "mjSENS_GYRO",
    "force": "mjSENS_FORCE",
    "torque": "mjSENS_TORQUE",
    "touch": "mjSENS_TOUCH",
    "jointpos": "mjSENS_JOINTPOS",
    "jointvel": "mjSENS_JOINTVEL",
    "actuatorfrc": "mjSENS_ACTUATORFRC",
    "framepos": "mjSENS_FRAMEPOS",
    "framequat": "mjSENS_FRAMEQUAT",
    "rangefinder": "mjSENS_RANGEFINDER",
}


@pytest.mark.parametrize("robot", ROBOTS)
def test_sensor_layout_matches_the_compiled_model(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    built = _build(robot)
    model = _model(built)
    assert model.nsensordata == built.nsensordata
    assert model.nsensor == len(built.sensor_layout)
    for i, s in enumerate(built.sensor_layout):
        assert mj.mj_id2name(model, mj.mjtObj.mjOBJ_SENSOR, i) == s.name
        assert int(model.sensor_adr[i]) == s.adr
        assert int(model.sensor_dim[i]) == s.dim
        assert int(model.sensor_type[i]) == int(getattr(mj.mjtSensor, SENSOR_TYPE[s.kind]))
    assert built.sensor_layout[-1].adr + built.sensor_layout[-1].dim == built.nsensordata
    assert {s.kind for s in built.sensor_layout} == set(EXPECTED_KINDS)
    names = [s.name for s in built.sensor_layout]
    assert len(set(names)) == len(names)
    assert built.sensor_slice("ee_force") == slice(
        next(s.adr for s in built.sensor_layout if s.name == "ee_force"),
        next(s.adr for s in built.sensor_layout if s.name == "ee_force") + 3,
    )
    kinds = [s.kind for s in built.sensor_layout]
    n_joints = len(desc.arm_joints) + len(desc.gripper_joints)
    assert kinds.count("jointpos") == kinds.count("jointvel") == n_joints
    assert kinds.count("actuatorfrc") == len(desc.arm_actuators) + len(desc.gripper_actuators)
    assert kinds.count("framepos") == kinds.count("framequat") == 2


@pytest.mark.parametrize("robot", ROBOTS)
def test_sensor_layout_is_stable_across_parameters(robot: str) -> None:
    ref = _build(robot).sensor_layout
    for other in (
        _build(robot, mass=0.9, friction=0.3, gravity=9.2, damping=2.0, light="dim"),
        _build(robot, mode="torque"),
        _build(robot, shape="box"),
        _build(robot, cams=(("wrist_cam", 640, 480, 70.0),)),
    ):
        assert other.sensor_layout == ref


def test_sensor_counts_per_robot_are_pinned() -> None:
    assert _build("franka_panda").nsensordata == 55
    assert _build("ur5e_2f85").nsensordata == 64


@pytest.mark.parametrize("robot", ROBOTS)
def test_sensor_data_is_physical_at_rest(mj: Any, robot: str) -> None:
    desc = _desc(robot)
    built = _build(robot)
    model = _model(built)
    data = mj.MjData(model)
    key = _id(mj, model, "key", desc.home_keyframe)
    mj.mj_resetDataKeyframe(model, data, key)
    for _ in range(200):
        data.ctrl[:] = model.key_ctrl[key]
        mj.mj_step(model, data)
    # accelerometer at rest reads ~ +g (specific force), gyro ~ 0
    accel = np.asarray(data.sensordata[built.sensor_slice("ee_accel")], dtype=np.float64)
    gyro = np.asarray(data.sensordata[built.sensor_slice("ee_gyro")], dtype=np.float64)
    assert abs(float(np.linalg.norm(accel)) - 9.81) < 0.5
    assert float(np.linalg.norm(gyro)) < 0.05
    ee = data.sensordata[built.sensor_slice("ee_pos")]
    np.testing.assert_allclose(ee, data.site_xpos[_id(mj, model, "site", desc.ee_site)], atol=1e-9)
    obj = data.sensordata[built.sensor_slice("object_pos")]
    np.testing.assert_allclose(
        obj, data.xpos[_id(mj, model, "body", desc.objects["cylinder"].body)], atol=1e-9
    )
    rng = float(data.sensordata[built.sensor_slice("wrist_range")][0])
    assert 0.0 < rng < 2.0, "rangefinder must look along the camera view axis"


# ----------------------------------------------------------------- hashes and determinism
def test_build_is_deterministic_and_hashes_look_right() -> None:
    for robot in ROBOTS:
        a = build_scene(robot, SceneParams(object_mass_kg=0.2, surface_friction=0.9))
        b = build_scene(robot, SceneParams(object_mass_kg=0.2, surface_friction=0.9))
        assert a.xml_text == b.xml_text
        assert a == b
        import re

        assert re.match(SHA, a.mjcf_sha256) and re.match(SHA, a.asset_manifest_sha256)
        assert a.menagerie_commit == PINNED
        assert a.robot_model == robot


def test_hash_matches_sha256_of_the_stored_text() -> None:
    import hashlib

    built = _build("franka_panda")
    assert built.mjcf_sha256 == hashlib.sha256(built.xml_text.encode("utf-8")).hexdigest()


def test_xml_text_is_self_describing_and_location_independent() -> None:
    for robot in ROBOTS:
        text = _build(robot).xml_text
        assert MENAGERIE_ROOT_PLACEHOLDER in text
        assert str(REPO) not in text and "/Users" not in text and "/home" not in text
        assert "<!--" not in text
        for needle in ("<include", "<attach", "<model ", "meshdir", "texturedir"):
            assert needle not in text
        assert text.endswith("\n") and "\r" not in text


@pytest.mark.parametrize("seed", ["0", "1", "random"])
def test_hashes_are_independent_of_hash_seed_and_cwd(tmp_path: Path, seed: str) -> None:
    code = (
        "import json\n"
        "from robosearch.sim.mjcf_builder import SceneParams, build_scene\n"
        "out = {}\n"
        "for r in ('franka_panda', 'ur5e_2f85'):\n"
        "    b = build_scene(r, SceneParams(object_mass_kg=0.77, surface_friction=0.45,\n"
        "                    gravity_mps2=9.1, lighting_preset='warm', ctrl_mode='torque',\n"
        "                    object_shape='box', joint_damping_scale=1.7))\n"
        "    out[r] = [b.mjcf_sha256, b.asset_manifest_sha256, len(b.xml_text)]\n"
        "print(json.dumps(out))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "MUJOCO_GL"}
    env["PYTHONHASHSEED"] = seed
    run = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=110,
    )
    got = cast("dict[str, list[Any]]", json.loads(run.stdout.strip().splitlines()[-1]))
    for robot in ROBOTS:
        local = build_scene(
            robot,
            SceneParams(
                object_mass_kg=0.77,
                surface_friction=0.45,
                gravity_mps2=9.1,
                lighting_preset="warm",
                ctrl_mode=CtrlMode.torque,
                object_shape="box",
                joint_damping_scale=1.7,
            ),
        )
        assert got[robot] == [local.mjcf_sha256, local.asset_manifest_sha256, len(local.xml_text)]
    assert not list(tmp_path.iterdir())


def test_mjcf_hash_is_sensitive_to_every_parameter() -> None:
    for robot in ROBOTS:
        base = _build(robot)
        variants = {
            "mass": _build(robot, mass=0.16),
            "friction": _build(robot, friction=1.01),
            "gravity": _build(robot, gravity=9.0),
            "damping": _build(robot, damping=1.1),
            "light": _build(robot, light="cool"),
            "mode_velocity": _build(robot, mode="velocity"),
            "mode_torque": _build(robot, mode="torque"),
            "mode_impedance": _build(robot, mode="impedance"),
            "shape": _build(robot, shape="box"),
            "camera_res": _build(robot, cams=(("wrist_cam", 320, 241, 45.0),)),
            "camera_fovy": _build(robot, cams=(("third_person_cam", 320, 240, 50.0),)),
        }
        hashes = {k: v.mjcf_sha256 for k, v in variants.items()}
        assert base.mjcf_sha256 not in hashes.values(), hashes
        assert len(set(hashes.values())) == len(hashes), "two different variants collide"
        # asset files did not change, so the manifest does not depend on the parameters
        assert {v.asset_manifest_sha256 for v in variants.values()} == {base.asset_manifest_sha256}


def test_ctrl_mode_is_recorded_in_the_stored_text(mj: Any) -> None:
    for mode in ("position", "velocity", "torque", "impedance"):
        built = _build("franka_panda", mode=mode)
        assert (
            'name="robosearch_ctrl_mode"' in built.xml_text and f'data="{mode}"' in built.xml_text
        )
        model = _model(built)
        assert mj.mj_id2name(model, mj.mjtObj.mjOBJ_TEXT, 0) == "robosearch_ctrl_mode"
        assert bytes(model.text_data).split(b"\0")[0].decode() == mode


def test_robots_hash_differently() -> None:
    a, b = _build("franka_panda"), _build("ur5e_2f85")
    assert a.mjcf_sha256 != b.mjcf_sha256
    assert a.asset_manifest_sha256 != b.asset_manifest_sha256


def test_disturbance_force_is_a_runtime_force_and_never_baked_in() -> None:
    sampled = {
        "robot_model": "franka_panda",
        "task_type": "pick_and_place",
        "object_mass_kg": 0.3,
        "surface_friction": 0.8,
        "gravity_mps2": 9.5,
        "ctrl_mode": "position",
        "lighting_preset": "bright",
        "joint_damping_scale": 1.2,
        "controller_kp_scale": 1.1,
        "controller_kd_scale": 0.9,
        "waypoint_jitter_m": 0.01,
        "ctrl_noise_std": 0.01,
    }
    a = build_scene(
        "franka_panda", SceneParams.from_sampled({**sampled, "disturbance_force_n": 0.0})
    )
    b = build_scene(
        "franka_panda", SceneParams.from_sampled({**sampled, "disturbance_force_n": 12.5})
    )
    assert a.xml_text == b.xml_text
    assert "disturbance" not in a.xml_text
    assert a.applied.params.surface_friction == 0.8 and a.applied.params.lighting_preset == "bright"


def test_from_sampled_rejects_unknown_keys() -> None:
    with pytest.raises(ValueError, match="mystery"):
        SceneParams.from_sampled({"object_mass_kg": 0.3, "mystery": 1.0})
    assert SceneParams.from_sampled({"mystery": 1.0}, ignore={"mystery"}) == SceneParams()


# ------------------------------------------------------------------------ asset manifest
def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_asset_manifest_hash_semantics(tmp_path: Path) -> None:
    root = tmp_path / "m"
    _write(root / "robot_a" / "assets" / "a.stl", b"aaa")
    _write(root / "robot_a" / "assets" / "sub" / "b.obj", b"bbb")
    _write(root / "robot_a" / "assets" / ".DS_Store", b"junk")
    base = compute_asset_manifest_sha256(["robot_a/assets"], root)
    assert compute_asset_manifest_sha256(["robot_a/assets"], root) == base
    # hidden OS junk does not leak into the hash
    _write(root / "robot_a" / "assets" / ".DS_Store", b"other junk")
    assert compute_asset_manifest_sha256(["robot_a/assets"], root) == base
    # content change, same size
    _write(root / "robot_a" / "assets" / "a.stl", b"aab")
    changed = compute_asset_manifest_sha256(["robot_a/assets"], root)
    assert changed != base
    # added / renamed file
    _write(root / "robot_a" / "assets" / "c.obj", b"")
    assert compute_asset_manifest_sha256(["robot_a/assets"], root) != changed
    # the tree can live anywhere: same relative layout + content => same hash
    copy = tmp_path / "elsewhere"
    for p in (root / "robot_a" / "assets").rglob("*"):
        if p.is_file() and not p.name.startswith("."):
            _write(copy / p.relative_to(root), p.read_bytes())
    assert compute_asset_manifest_sha256(["robot_a/assets"], copy) == compute_asset_manifest_sha256(
        ["robot_a/assets"], root
    )
    # order of the directory list does not matter
    _write(root / "robot_b" / "assets" / "x.stl", b"x")
    assert compute_asset_manifest_sha256(
        ["robot_a/assets", "robot_b/assets"], root
    ) == compute_asset_manifest_sha256(["robot_b/assets", "robot_a/assets"], root)


def test_asset_manifest_memo_notices_edits_of_equal_size(tmp_path: Path) -> None:
    root = tmp_path / "m"
    f = root / "d" / "a.bin"
    _write(f, b"1234")
    h1 = compute_asset_manifest_sha256(["d"], root)
    os.utime(f, ns=(1, 1))
    f.write_bytes(b"1235")
    os.utime(f, ns=(2_000_000_000, 2_000_000_000))
    assert compute_asset_manifest_sha256(["d"], root) != h1


def test_asset_manifest_rejects_bad_dirs(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        compute_asset_manifest_sha256(["missing"], tmp_path)
    with pytest.raises(ValueError, match="no files"):
        compute_asset_manifest_sha256(["empty"], tmp_path)
    with pytest.raises(ValueError, match="relative"):
        compute_asset_manifest_sha256(["../escape"], tmp_path)


def _fake_menagerie(tmp_path: Path, dirs: tuple[str, ...]) -> Path:
    """A symlink forest of real Menagerie directories (cheap; the originals are never edited)."""
    fake = tmp_path / "fake_menagerie"
    for name in dirs:
        src = MENAGERIE / name
        for p in src.rglob("*"):
            if p.is_file():
                dst = fake / name / p.relative_to(src)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(p)
    return fake


def test_changed_asset_file_changes_only_the_asset_manifest(tmp_path: Path) -> None:
    fake = _fake_menagerie(tmp_path, ("franka_emika_panda",))
    params = SceneParams(object_mass_kg=0.3)
    real = build_scene("franka_panda", params)
    same = build_scene(
        "franka_panda", params, menagerie_root=fake, observed_menagerie_commit=PINNED
    )
    # same content at another location: identical manifest AND identical mjcf hash
    assert same.asset_manifest_sha256 == real.asset_manifest_sha256
    assert same.mjcf_sha256 == real.mjcf_sha256
    assert same.xml_text == real.xml_text
    # touch one text mesh in the TEMP copy (never in Menagerie)
    victim = fake / "franka_emika_panda" / "assets" / "link1.obj"
    original = victim.read_bytes()
    victim.unlink()
    victim.write_bytes(original + b"# edited\n")
    edited = build_scene(
        "franka_panda", params, menagerie_root=fake, observed_menagerie_commit=PINNED
    )
    assert edited.asset_manifest_sha256 != real.asset_manifest_sha256
    assert edited.mjcf_sha256 == real.mjcf_sha256


def test_load_model_resolves_the_placeholder_against_another_checkout(
    mj: Any, tmp_path: Path
) -> None:
    fake = _fake_menagerie(tmp_path, ("franka_emika_panda",))
    built = _build("franka_panda")
    model = load_model(built, menagerie_root=fake, observed_menagerie_commit=PINNED)
    assert model.nq == _model(built).nq


# ----------------------------------------------------------------------- menagerie commit
def test_real_submodule_head_is_the_pinned_commit() -> None:
    assert read_menagerie_head(MENAGERIE) == PINNED


def test_commit_mismatch_raises_a_clear_error() -> None:
    with pytest.raises(MenagerieCommitMismatch, match=PINNED[:12]):
        build_scene("franka_panda", observed_menagerie_commit="a" * 40)
    with pytest.raises(MenagerieCommitMismatch):
        load_model(_build("franka_panda"), observed_menagerie_commit="b" * 40)
    assert issubclass(MenagerieCommitMismatch, MenagerieCommitError)


def test_undeterminable_head_fails_closed(tmp_path: Path) -> None:
    fake = _fake_menagerie(tmp_path, ("franka_emika_panda",))
    assert read_menagerie_head(fake) is None
    with pytest.raises(MenagerieCommitError, match="observed_menagerie_commit"):
        build_scene("franka_panda", menagerie_root=fake)


def test_read_menagerie_head_layouts(tmp_path: Path) -> None:
    sha = "0123456789abcdef0123456789abcdef01234567"
    other = "fedcba9876543210fedcba9876543210fedcba98"
    # plain repo, detached HEAD
    a = tmp_path / "a"
    _write(a / ".git" / "HEAD", (sha + "\n").encode())
    assert read_menagerie_head(a) == sha
    # branch with a loose ref
    b = tmp_path / "b"
    _write(b / ".git" / "HEAD", b"ref: refs/heads/main\n")
    _write(b / ".git" / "refs" / "heads" / "main", (other + "\n").encode())
    assert read_menagerie_head(b) == other
    # branch only in packed-refs
    c = tmp_path / "c"
    _write(c / ".git" / "HEAD", b"ref: refs/heads/main\n")
    _write(c / ".git" / "packed-refs", f"# pack-refs\n{sha} refs/heads/main\n".encode())
    assert read_menagerie_head(c) == sha
    # submodule layout: .git is a file pointing at the real git dir
    d = tmp_path / "d" / "sub"
    _write(tmp_path / "d" / "gitdirs" / "sub" / "HEAD", (other + "\n").encode())
    _write(d / ".git", b"gitdir: ../gitdirs/sub\n")
    assert read_menagerie_head(d) == other
    # garbage
    e = tmp_path / "e"
    _write(e / ".git" / "HEAD", b"nonsense\n")
    assert read_menagerie_head(e) is None
    assert read_menagerie_head(tmp_path / "does-not-exist") is None


# ------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "bad",
    [
        {"object_mass_kg": 0.0},
        {"object_mass_kg": -1.0},
        {"object_mass_kg": math.nan},
        {"object_mass_kg": math.inf},
        {"surface_friction": -0.1},
        {"surface_friction": math.nan},
        {"gravity_mps2": -1.0},
        {"gravity_mps2": 100.5},
        {"gravity_mps2": math.inf},
        {"joint_damping_scale": 0.0},
        {"joint_damping_scale": math.nan},
        {"lighting_preset": "disco"},
        {"ctrl_mode": "teleport"},
        {"object_shape": "sphere"},
        {"unknown_parameter": 1.0},
    ],
)
def test_invalid_parameters_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        SceneParams.model_validate(bad)


def test_invalid_build_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="unknown robot_model"):
        build_scene("not_a_robot")
    with pytest.raises(ValueError, match="unknown robot_model"):
        build_scene("../etc/passwd")
    with pytest.raises(ValueError, match="camera"):
        build_scene("franka_panda", cameras={"rear_cam": CameraConfig()})
    with pytest.raises(ValueError):
        CameraConfig(width_px=0)
    with pytest.raises(ValueError):
        CameraConfig(fovy_deg=math.nan)
    with pytest.raises(ValueError):
        CameraConfig(fovy_deg=180.0)
    with pytest.raises(ValueError):
        CameraConfig(height_px=100_000)


# --------------------------------------------------------------------- purity / round trip
def test_build_and_load_leave_environment_and_filesystem_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home / ".cache"))
    monkeypatch.chdir(cwd)
    before = dict(os.environ)
    built = build_scene("ur5e_2f85", SceneParams(object_mass_kg=0.42))
    load_model(built)
    assert dict(os.environ) == before
    assert not any(home.iterdir()) and not any(cwd.iterdir())
    assert (
        built.mjcf_sha256 == build_scene("ur5e_2f85", SceneParams(object_mass_kg=0.42)).mjcf_sha256
    )
    # the same inputs from another cwd give byte-identical output
    other = build_scene("ur5e_2f85", SceneParams(object_mass_kg=0.42))
    assert other.xml_text == built.xml_text


@pytest.mark.parametrize("robot", ROBOTS)
def test_stored_text_round_trips_into_an_identical_model(
    mj: Any, robot: str, tmp_path: Path
) -> None:
    built = _build(robot, mass=0.5, friction=0.7, mode="velocity", shape="box")
    stored = tmp_path / "model.xml"
    stored.write_text(built.xml_text, encoding="utf-8")
    a = _model(built)
    b = load_model(stored.read_text(encoding="utf-8"))
    for attr in ("nq", "nv", "nu", "nsensordata", "nbody", "ngeom", "ncam", "nkey"):
        assert getattr(a, attr) == getattr(b, attr), attr
    np.testing.assert_array_equal(a.qpos0, b.qpos0)
    np.testing.assert_array_equal(a.body_mass, b.body_mass)
    np.testing.assert_array_equal(a.geom_friction, b.geom_friction)
    np.testing.assert_array_equal(a.sensor_adr, b.sensor_adr)
    # canonical text is a fixed point: re-serialising the stored text changes nothing
    from robosearch.sim._mjcf.xmlutil import canonicalize_text

    assert canonicalize_text(built.xml_text) == built.xml_text


def test_applied_record_describes_what_was_applied() -> None:
    built = _build("ur5e_2f85", mass=0.25, friction=0.55, gravity=9.2, damping=2.0, mode="torque")
    rec = built.applied
    assert rec.params.object_mass_kg == 0.25
    assert rec.gravity_vector_mps2 == (0.0, 0.0, -9.2)
    assert rec.object_body == "object_cylinder" and rec.object_geom == "object_cylinder_geom"
    assert rec.removed_object_body == "object_box"
    assert rec.object_geom_priority == OBJECT_CONTACT_PRIORITY
    assert rec.ctrl_mode == "torque"
    assert len(rec.arm_joint_damping_nm_s_per_rad) == 6
    assert all(
        d == FALLBACK_JOINT_DAMPING_NM_S_PER_RAD * 2.0 for d in rec.arm_joint_damping_nm_s_per_rad
    )
    # JSON-serialisable (goes into run metadata)
    json.dumps(built.model_dump(mode="json"))


# ------------------------------------------------------------------- gripper force scale
_GRIPPER_ARRAYS = ("actuator_gainprm", "actuator_biasprm", "actuator_forcerange")


def _build_with_gripper_scale(robot: str, scale: float, **kw: Any) -> BuiltScene:
    """Build with ``gripper_force_scale`` replaced in the descriptor (shipped YAML untouched)."""
    from robosearch.sim import mjcf_builder

    real = load_robot_descriptor(robot)
    patched = real.model_copy(update={"gripper_force_scale": scale})
    with pytest.MonkeyPatch.context() as patch:

        def fake_descriptor(_name: str) -> RobotDescriptor:
            return patched

        patch.setattr(mjcf_builder, "_descriptor", fake_descriptor)
        params = SceneParams(**kw) if kw else None
        return build_scene(robot, params)


def _gripper_rows(mj: Any, model: Any, desc: RobotDescriptor) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in desc.gripper_actuators:
        a = _id(mj, model, "actuator", name)
        out[name] = {arr: np.array(getattr(model, arr)[a]) for arr in _GRIPPER_ARRAYS}
        out[name]["forcelimited"] = int(model.actuator_forcelimited[a])
    return out


def test_shipped_descriptor_scales() -> None:
    assert _desc("franka_panda").gripper_force_scale == 5.0
    # tuned by P1-07b: the stock Robotiq (+-5 N) is too strong for the default DR
    assert _desc("ur5e_2f85").gripper_force_scale == 0.1


@pytest.mark.parametrize("mode", ["position", "velocity", "torque", "impedance"])
def test_franka_gripper_actuator_is_the_stock_one_times_five(mj: Any, mode: str) -> None:
    desc = _desc("franka_panda")
    stock = _gripper_rows(mj, _base_model(mj, "franka_panda"), desc)
    got = _gripper_rows(mj, _model(_build("franka_panda", mode=mode)), desc)
    k = desc.gripper_force_scale
    assert k == 5.0
    for name, rows in stock.items():
        g = got[name]
        assert g["actuator_gainprm"][0] == rows["actuator_gainprm"][0] * k
        np.testing.assert_array_equal(g["actuator_gainprm"][1:], rows["actuator_gainprm"][1:])
        assert g["actuator_biasprm"][0] == rows["actuator_biasprm"][0]
        assert g["actuator_biasprm"][1] == rows["actuator_biasprm"][1] * k
        assert g["actuator_biasprm"][2] == rows["actuator_biasprm"][2] * k
        np.testing.assert_array_equal(g["actuator_biasprm"][3:], rows["actuator_biasprm"][3:])
        assert g["forcelimited"] == rows["forcelimited"]
        np.testing.assert_array_equal(g["actuator_forcerange"], rows["actuator_forcerange"] * k)
        assert g["actuator_forcerange"][1] > rows["actuator_forcerange"][1]


def test_ur5e_gripper_actuator_is_the_stock_one_times_the_descriptor_scale(mj: Any) -> None:
    desc = _desc("ur5e_2f85")
    k = desc.gripper_force_scale
    stock = _gripper_rows(mj, _base_model(mj, "ur5e_2f85"), desc)
    got = _gripper_rows(mj, _model(_build("ur5e_2f85")), desc)
    for name, rows in stock.items():
        g = got[name]
        assert g["actuator_gainprm"][0] == rows["actuator_gainprm"][0] * k
        assert g["actuator_biasprm"][1] == rows["actuator_biasprm"][1] * k
        assert g["actuator_biasprm"][2] == rows["actuator_biasprm"][2] * k
        np.testing.assert_array_equal(g["actuator_forcerange"], rows["actuator_forcerange"] * k)
        np.testing.assert_array_equal(g["actuator_gainprm"][1:], rows["actuator_gainprm"][1:])


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("mode", ["position", "torque"])
def test_patched_scale_two_doubles_the_gripper_force(mj: Any, robot: str, mode: str) -> None:
    desc = _desc(robot)
    stock = _gripper_rows(mj, _base_model(mj, robot), desc)
    built = _build_with_gripper_scale(robot, 2.0, ctrl_mode=CtrlMode(mode))
    got = _gripper_rows(mj, load_model(built), desc)
    for name, rows in stock.items():
        g = got[name]
        assert g["actuator_gainprm"][0] == rows["actuator_gainprm"][0] * 2.0
        assert g["actuator_biasprm"][1] == rows["actuator_biasprm"][1] * 2.0
        assert g["actuator_biasprm"][2] == rows["actuator_biasprm"][2] * 2.0
        np.testing.assert_array_equal(g["actuator_forcerange"], rows["actuator_forcerange"] * 2.0)
    assert built.applied.gripper_force_scale == 2.0


def test_scaling_touches_only_the_gripper_actuator(mj: Any) -> None:
    desc = _desc("ur5e_2f85")
    ref = _model(_build("ur5e_2f85"))
    scaled = load_model(_build_with_gripper_scale("ur5e_2f85", 3.0))
    gripper = {_id(mj, ref, "actuator", n) for n in desc.gripper_actuators}
    others = [i for i in range(int(ref.nu)) if i not in gripper]
    assert others
    for arr in (*_GRIPPER_ARRAYS, "actuator_ctrlrange"):
        np.testing.assert_array_equal(getattr(scaled, arr)[others], getattr(ref, arr)[others])
    np.testing.assert_array_equal(scaled.actuator_ctrlrange, ref.actuator_ctrlrange)


def test_mjcf_hash_depends_on_the_gripper_force_scale() -> None:
    for robot in ROBOTS:
        hashes = {k: _build_with_gripper_scale(robot, k).mjcf_sha256 for k in (1.0, 1.5, 2.0, 5.0)}
        assert len(set(hashes.values())) == len(hashes), hashes
    # the shipped scale is what build_scene uses by default
    assert (
        _build("franka_panda").mjcf_sha256
        == _build_with_gripper_scale("franka_panda", 5.0).mjcf_sha256
    )
    ur5e_k = _desc("ur5e_2f85").gripper_force_scale
    assert (
        _build("ur5e_2f85").mjcf_sha256
        == _build_with_gripper_scale("ur5e_2f85", ur5e_k).mjcf_sha256
    )


def _actuator_attrs(xml_text: str, name: str) -> dict[str, str]:
    from robosearch.sim._mjcf.xmlutil import parse_text

    hits = [e for e in parse_text(xml_text).iter("general") if e.get("name") == name]
    assert len(hits) == 1
    return dict(hits[0].attrib)


@pytest.mark.parametrize("robot", ROBOTS)
def test_scale_one_leaves_the_stock_xml_byte_identical(robot: str) -> None:
    """k = 1: the gripper actuator text is the flattened stock scene's and nothing else moved."""
    from robosearch.sim._mjcf.xmlutil import PLACEHOLDER

    desc = _desc(robot)
    built = _build_with_gripper_scale(robot, 1.0)
    # golden: the flattened (parameter-free) stock scene
    tree = flatten_scene(desc.resolve(desc.scene_file), desc.resolve(desc.menagerie_root))
    stock_xml = to_canonical_xml(tree)
    assert PLACEHOLDER in stock_xml
    for name in desc.gripper_actuators:
        stock = _actuator_attrs(stock_xml, name)
        got = _actuator_attrs(built.xml_text, name)
        for attr in ("gainprm", "biasprm", "forcerange", "ctrlrange", "tendon"):
            assert got.get(attr) == stock.get(attr), (name, attr)
    # a scaled build differs from the k = 1 build only inside the gripper actuator elements
    scaled = _build_with_gripper_scale(robot, 4.0)
    ref_lines = built.xml_text.splitlines()
    got_lines = scaled.xml_text.splitlines()
    assert len(ref_lines) == len(got_lines)
    changed = [(a, b) for a, b in zip(ref_lines, got_lines, strict=True) if a != b]
    assert len(changed) == len(desc.gripper_actuators)
    for a, b in changed:
        assert "<general" in a and any(f'name="{n}"' in a for n in desc.gripper_actuators)
        assert b != a


def test_scale_is_recorded_in_the_applied_record() -> None:
    assert _build("franka_panda").applied.gripper_force_scale == 5.0
    assert _build("ur5e_2f85").applied.gripper_force_scale == _desc("ur5e_2f85").gripper_force_scale
    assert _build("franka_panda").applied.scaled_gripper_actuators == ("hand_actuator8",)
    assert _build("ur5e_2f85").applied.scaled_gripper_actuators == ("robotiq_fingers_actuator",)
    json.dumps(_build("franka_panda").model_dump(mode="json"))


def test_builder_agrees_with_the_runtime_tuning_helper(mj: Any) -> None:
    """The controller tuning scaled the stock compiled scene at runtime; the builder must match."""
    from tests.unit.sim.controllers.support import PhysicsParams, Scene

    scene = Scene("franka_panda")
    scene.apply("cylinder", PhysicsParams())  # runtime-scaled stock scene (gripper x5)
    desc = _desc("franka_panda")
    built = _model(_build("franka_panda"))
    for name in desc.gripper_actuators:
        rt = _id(mj, scene.model, "actuator", name)
        bt = _id(mj, built, "actuator", name)
        np.testing.assert_array_equal(built.actuator_gainprm[bt], scene.model.actuator_gainprm[rt])
        np.testing.assert_array_equal(built.actuator_biasprm[bt], scene.model.actuator_biasprm[rt])
