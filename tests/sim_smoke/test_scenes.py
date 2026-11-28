"""P1-00: base scenes and robot descriptors for the two MVP embodiments.

Hermetic and headless: no GL, no rendering, no network. Every scene under ``configs/sim/scenes``
must compile with ``MjModel.from_xml_path``, expose the stable attachment points that the MJCF
builder (P1-05) and the controllers (P1-07a/b) rely on, and hold its objects at rest on the
table for 1000 physics steps with the robot parked at its ``home`` keyframe.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_CONFIG_DIR = REPO_ROOT / "configs" / "sim"
ROBOTS_DIR = SIM_CONFIG_DIR / "robots"
SCENES_DIR = SIM_CONFIG_DIR / "scenes"
ROBOT_NAMES = ("franka_panda", "ur5e_2f85")
N_STEPS = 1000
TIMESTEP_SEC = 0.002
MESH_SUFFIXES = {".stl", ".obj", ".msh", ".png", ".jpg"}


@dataclass(frozen=True)
class Robot:
    """A compiled scene together with its YAML descriptor."""

    name: str
    descriptor: dict[str, Any]
    model: Any  # mujoco.MjModel (mujoco is untyped, see CLAUDE.md section 6)


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    """Import mujoco through the sanctioned entry point without leaking ``MUJOCO_GL``."""
    with pytest.MonkeyPatch.context() as patch:
        # The repo's own auto-selection (respects an existing MUJOCO_GL); recorded by the patch so
        # the original (usually unset) value is restored afterwards.
        from robosearch.sim import configure_mujoco_gl, import_mujoco

        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))

        yield import_mujoco()


def _load_descriptor(name: str) -> dict[str, Any]:
    text = (ROBOTS_DIR / f"{name}.yaml").read_text(encoding="utf-8")
    return cast("dict[str, Any]", yaml.safe_load(text))


@pytest.fixture(scope="module", params=ROBOT_NAMES)
def robot(request: pytest.FixtureRequest, mj: Any) -> Robot:
    name = cast("str", request.param)
    descriptor = _load_descriptor(name)
    scene = REPO_ROOT / cast("str", descriptor["scene_file"])
    return Robot(name=name, descriptor=descriptor, model=mj.MjModel.from_xml_path(str(scene)))


def _id(mj: Any, model: Any, obj: str, name: str) -> int:
    kind = "KEY" if obj == "keyframe" else obj.upper()
    found = int(mj.mj_name2id(model, getattr(mj.mjtObj, f"mjOBJ_{kind}"), name))
    assert found >= 0, f"{obj} {name!r} missing from the compiled scene"
    return found


def _reset_home(mj: Any, robot: Robot) -> tuple[Any, int]:
    model = robot.model
    data = mj.MjData(model)
    key_id = _id(mj, model, "keyframe", cast("str", robot.descriptor["home_keyframe"]))
    mj.mj_resetDataKeyframe(model, data, key_id)
    mj.mj_forward(model, data)
    return data, key_id


def _joint_qpos_adr(mj: Any, model: Any, name: str) -> int:
    return int(model.jnt_qposadr[_id(mj, model, "joint", name)])


def test_descriptor_core_fields(robot: Robot) -> None:
    d = robot.descriptor
    assert d["robot_model"] == robot.name
    assert re.fullmatch(r"[0-9a-f]{40}", d["menagerie_commit"])
    assert d["menagerie_commit"] == "79a68d43c43bf2a2b281495be4c0fe7759506db2"
    assert (REPO_ROOT / d["scene_file"]).is_file()
    assert d["timestep_sec"] == TIMESTEP_SEC
    assert d["torque_limits"]["source"] == "actuator_forcerange"
    assert len(d["torque_limits"]["arm_nm"]) == len(d["arm_actuators"]) == len(d["arm_joints"])
    for source in d["source_models"]:
        assert (REPO_ROOT / d["menagerie_root"] / source["dir"] / "LICENSE").is_file()
        assert source["license"]
    for asset_dir in d["asset_dirs"]:
        path = REPO_ROOT / asset_dir
        assert path.is_dir()
        assert any(path.iterdir())


def test_model_timestep_and_no_injected_elements(mj: Any, robot: Robot) -> None:
    model = robot.model
    assert model.opt.timestep == pytest.approx(TIMESTEP_SEC)
    # Cameras and sensors are injected by the MJCF builder (P1-05); the base scene has none.
    assert model.ncam == 0
    assert model.nsensor == 0
    assert model.nkey >= 1
    assert model.njnt > 0


def test_camera_mounts_and_named_elements(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    wrist = _id(mj, model, "site", d["wrist_cam_mount"])
    third = _id(mj, model, "site", d["third_person_cam_mount"])
    ee = _id(mj, model, "site", d["ee_site"])
    # The wrist mount rides on the hand; the third-person mount is fixed to the world.
    assert int(model.site_bodyid[wrist]) == _id(mj, model, "body", d["wrist_cam_mount_body"])
    assert int(model.site_bodyid[third]) == 0
    assert int(model.site_bodyid[ee]) == _id(mj, model, "body", d["ee_body"])
    for joint in (*d["arm_joints"], *d["gripper_joints"]):
        _id(mj, model, "joint", joint)
    for light in d["lights"]:
        _id(mj, model, "light", light)
    _id(mj, model, "geom", d["floor_geom"])
    _id(mj, model, "geom", d["table_geom"])


def test_actuators_cover_arm_and_gripper(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    arm_ids = [_id(mj, model, "actuator", name) for name in d["arm_actuators"]]
    gripper_ids = [_id(mj, model, "actuator", name) for name in d["gripper_actuators"]]
    assert len(arm_ids) >= 6
    assert len(gripper_ids) >= 1
    assert model.nu == len(arm_ids) + len(gripper_ids)
    # The torque-load-ratio channels (canonical 12-13) need a finite per-actuator limit.
    for idx, limit in zip(arm_ids, d["torque_limits"]["arm_nm"], strict=True):
        assert int(model.actuator_forcelimited[idx]) == 1
        assert model.actuator_forcerange[idx][1] == pytest.approx(limit)
        assert model.actuator_forcerange[idx][0] == pytest.approx(-limit)
    # Arm actuators drive exactly the arm joints, in the documented order.
    for actuator, joint in zip(arm_ids, d["arm_joints"], strict=True):
        assert int(model.actuator_trnid[actuator][0]) == _id(mj, model, "joint", joint)


def test_objects_have_free_joints_and_placeholders(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    assert set(d["objects"]) == {"cylinder", "box"}
    for spec in d["objects"].values():
        body = _id(mj, model, "body", spec["body"])
        joint = _id(mj, model, "joint", spec["joint"])
        geom = _id(mj, model, "geom", spec["geom"])
        assert int(model.jnt_type[joint]) == int(mj.mjtJoint.mjJNT_FREE)
        assert int(model.geom_bodyid[geom]) == body
        assert float(model.body_mass[body]) > 0.0
        assert float(model.geom_friction[geom][0]) > 0.0


def test_home_keyframe_and_gripper_open(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    data, _ = _reset_home(mj, robot)
    arm_q = [float(data.qpos[_joint_qpos_adr(mj, model, j)]) for j in d["arm_joints"]]
    assert arm_q == pytest.approx(d["home_arm_qpos"], abs=1e-3)
    gripper_ctrl = [float(data.ctrl[_id(mj, model, "actuator", a)]) for a in d["gripper_actuators"]]
    assert gripper_ctrl == pytest.approx([d["gripper_open_ctrl"]] * len(gripper_ctrl))
    # The end effector hovers above the table at home and does not start in contact.
    table_geom = _id(mj, model, "geom", d["table_geom"])
    table_top = float(data.geom_xpos[table_geom][2] + model.geom_size[table_geom][2])
    ee_z = float(data.site_xpos[_id(mj, model, "site", d["ee_site"])][2])
    assert ee_z > table_top + 0.02
    robot_root = int(
        model.body_rootid[model.jnt_bodyid[_id(mj, model, "joint", d["arm_joints"][0])]]
    )
    for pair in data.contact.geom[: int(data.ncon)]:
        roots = {int(model.body_rootid[model.geom_bodyid[g]]) for g in pair}
        assert robot_root not in roots, "robot is in contact at the home keyframe"


def test_one_thousand_steps_are_finite_and_objects_rest_on_table(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    data, _ = _reset_home(mj, robot)
    table_geom = _id(mj, model, "geom", d["table_geom"])
    table_top = float(data.geom_xpos[table_geom][2] + model.geom_size[table_geom][2])
    start: dict[str, Any] = {}
    for key, spec in d["objects"].items():
        start[key] = data.xpos[_id(mj, model, "body", spec["body"])].copy()
    home_q = data.qpos.copy()
    home_ctrl = data.ctrl.copy()

    for _ in range(N_STEPS):
        data.ctrl[:] = home_ctrl
        mj.mj_step(model, data)
        assert np.isfinite(data.qpos).all()

    assert np.isfinite(data.qpos).all()
    assert np.isfinite(data.qvel).all()
    assert data.time == pytest.approx(N_STEPS * TIMESTEP_SEC)

    for key, spec in d["objects"].items():
        geom = _id(mj, model, "geom", spec["geom"])
        half_height = float(model.geom_size[geom][1 if spec["shape"] == "cylinder" else 2])
        pos = data.xpos[_id(mj, model, "body", spec["body"])]
        dofadr = int(model.jnt_dofadr[_id(mj, model, "joint", spec["joint"])])
        # Resting on the table: body origin sits half a height above the table top ...
        assert float(pos[2]) == pytest.approx(table_top + half_height, abs=3e-3), key
        # ... it did not drift, and it is (almost) motionless.
        assert float(abs(pos[2] - start[key][2])) < 3e-3, key
        lateral = np.asarray(pos[:2] - start[key][:2], dtype=np.float64)
        lin_vel = np.asarray(data.qvel[dofadr : dofadr + 3], dtype=np.float64)
        assert float(np.linalg.norm(lateral)) < 1e-2, key
        assert float(np.linalg.norm(lin_vel)) < 5e-2, key

    # The position-controlled robot holds its home pose (gravity and contacts included).
    arm_adr = [_joint_qpos_adr(mj, model, j) for j in d["arm_joints"]]
    assert float(np.max(np.abs(data.qpos[arm_adr] - home_q[arm_adr]))) < 0.05


def test_rollout_is_deterministic(mj: Any, robot: Robot) -> None:
    """Same model, same initial state, same controls give bit-identical qpos (same platform)."""
    model = robot.model
    finals: list[Any] = []
    for _ in range(2):
        data, _ = _reset_home(mj, robot)
        ctrl = data.ctrl.copy()
        for _ in range(200):
            data.ctrl[:] = ctrl
            mj.mj_step(model, data)
        finals.append(data.qpos.copy())
    np.testing.assert_array_equal(finals[0], finals[1])


def test_scene_loads_from_a_relative_path(
    mj: Any, robot: Robot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MuJoCo mis-resolves ``<model file>`` of an included file for relative main paths; the
    scenes declare the attached sub-model themselves so a cwd-relative path must also work."""
    monkeypatch.chdir(REPO_ROOT)
    model = mj.MjModel.from_xml_path(cast("str", robot.descriptor["scene_file"]))
    assert int(model.nq) == int(robot.model.nq)


def test_gripper_closes_without_blowing_up(mj: Any, robot: Robot) -> None:
    model, d = robot.model, robot.descriptor
    data, _ = _reset_home(mj, robot)
    gripper = _id(mj, model, "actuator", d["gripper_actuators"][0])
    for _ in range(500):
        data.ctrl[gripper] = d["gripper_closed_ctrl"]
        mj.mj_step(model, data)
    assert np.isfinite(data.qpos).all()
    adr = _joint_qpos_adr(mj, model, d["gripper_joints"][0])
    open_q = float(_reset_home(mj, robot)[0].qpos[adr])
    assert abs(float(data.qpos[adr]) - open_q) > 0.01  # the fingers actually moved


def test_menagerie_assets_are_referenced_not_copied() -> None:
    copied = [
        p for p in SIM_CONFIG_DIR.rglob("*") if p.is_file() and p.suffix.lower() in MESH_SUFFIXES
    ]
    assert copied == []
    for xml in [*ROBOTS_DIR.glob("*.xml"), *SCENES_DIR.glob("*.xml")]:
        text = xml.read_text(encoding="utf-8")
        if "meshdir" in text:
            assert "third_party/mujoco_menagerie" in text, xml.name


def test_license_notes_cover_menagerie_and_chosen_models() -> None:
    notes = (SIM_CONFIG_DIR / "LICENSE_NOTES.md").read_text(encoding="utf-8")
    for needle in (
        "mujoco_menagerie",
        "79a68d43c43bf2a2b281495be4c0fe7759506db2",
        "franka_emika_panda",
        "universal_robots_ur5e",
        "robotiq_2f85",
        "Apache",
        "BSD",
    ):
        assert needle in notes, needle
