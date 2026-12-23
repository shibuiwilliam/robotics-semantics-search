"""``classify_for_episode`` on scenario scenes: the renamed ``object_<shape>`` target (P7-S1f1).

A scenario scene names its single target ``object_<shape>`` (box, cylinder, sphere, capsule or
ellipsoid) in either template slot, while the loaded robot descriptor lists only the legacy
``box`` / ``cylinder`` bodies. The classification of a stored episode must equal the one Pass 1
used (``scenario_descriptor`` + the layout's part bodies), and gripper-target contacts must be
found for every shape and both robots.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

from robosearch.sim import configure_mujoco_gl, import_mujoco
from robosearch.sim._collision import (
    CLS_FINGER,
    CLS_HAND,
    CLS_OTHER_OBJECT,
    CLS_TARGET,
    classify_geoms,
)
from robosearch.sim.camera import classify_for_episode, contact_points
from robosearch.sim.mjcf_builder import (
    SceneParams,
    build_scene,
    load_model,
    plan_layout,
    scenario_descriptor,
)
from robosearch.sim.robot_descriptor import OBJECT_SHAPES, ObjectShape, load_robot_descriptor

ROBOTS = ("franka_panda", "ur5e_2f85")


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))
        yield import_mujoco()


def _scene(robot: str, shape: ObjectShape, **layout: Any) -> tuple[Any, Any]:
    lay = plan_layout(robot, target_shape=shape, episode_seed=11, **layout)
    params = SceneParams(object_shape=shape, object_mass_kg=0.3, surface_friction=0.6)
    return lay, load_model(build_scene(robot, params, layout=lay))


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_target_is_classified_for_every_shape_and_robot(robot: str, shape: ObjectShape) -> None:
    lay, model = _scene(robot, shape, place_target="table")
    cls = classify_for_episode(model, robot, lay.target.slot)
    target_geom = int(model.geom(f"object_{shape}_geom").id)
    assert int(cls.geom_class[target_geom]) == CLS_TARGET
    assert np.flatnonzero(cls.geom_class == CLS_TARGET).tolist() == [target_geom]
    assert CLS_OTHER_OBJECT not in set(cls.geom_class.tolist())  # nothing else is an object
    assert CLS_FINGER in set(cls.geom_class.tolist())


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_same_classification_as_pass1_whatever_the_target_argument(
    robot: str, shape: ObjectShape
) -> None:
    lay, model = _scene(robot, shape, place_target="table", n_distractors=3, n_obstacles=2)
    pass1 = classify_geoms(
        model,
        scenario_descriptor(load_robot_descriptor(robot), lay),
        shape,
        other_object_bodies=lay.part_bodies,
    )
    assert CLS_OTHER_OBJECT in set(pass1.geom_class.tolist())  # the parts are there
    for target_object in (lay.target.slot, shape):  # template slot (catalog) or the shape itself
        cls = classify_for_episode(model, robot, target_object)
        assert np.array_equal(cls.geom_class, pass1.geom_class)
        assert np.array_equal(cls.geom_body, pass1.geom_body)
        assert np.array_equal(cls.adjacent, pass1.adjacent)
        assert np.array_equal(cls.unexpected, pass1.unexpected)


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_gripper_target_contact_is_found(mj: Any, robot: str, shape: ObjectShape) -> None:
    lay, model = _scene(robot, shape, place_target="table")
    cls = classify_for_episode(model, robot, lay.target.slot)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, int(model.key("home").id))
    mj.mj_forward(model, data)
    assert contact_points(model, data, cls).n == 0  # resting on the table, fingers apart
    # put the target into a finger pad: a gripper-target contact must be reported
    gripper = np.flatnonzero(np.isin(cls.geom_class, (CLS_FINGER, CLS_HAND)))
    found = 0
    adr = int(model.joint(f"object_{shape}_joint").qposadr[0])
    for g in gripper:
        if int(model.geom_contype[g]) == 0 and int(model.geom_conaffinity[g]) == 0:
            continue
        data.qpos[adr : adr + 3] = np.asarray(data.geom_xpos[g], dtype=np.float64)
        mj.mj_forward(model, data)
        pts = contact_points(model, data, cls)
        if pts.n:
            found += 1
            target = int(model.geom(f"object_{shape}_geom").id)
            assert (pts.geom_pairs[:, 1] == target).all()
            assert np.isin(pts.geom_pairs[:, 0], gripper).all()
            assert np.isfinite(pts.world_xyz).all()
            break
    assert found == 1


def test_environment_parts_stay_other_objects() -> None:
    lay, model = _scene(
        "franka_panda", "capsule", place_target="bin", place_offset_m=0.17, place_direction_rad=2.6
    )
    cls = classify_for_episode(model, "franka_panda", lay.target.slot)
    part_bodies = {int(model.body(n).id) for n in lay.part_bodies}
    mask = np.isin(cls.geom_body, list(part_bodies))
    assert mask.any()
    assert set(cls.geom_class[mask].tolist()) == {CLS_OTHER_OBJECT}


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_legacy_scene_is_classified_as_before(robot: str, shape: ObjectShape) -> None:
    model = load_model(build_scene(robot, SceneParams(object_shape=shape)))
    desc = load_robot_descriptor(robot)
    want = classify_geoms(model, desc, shape)
    got = classify_for_episode(model, robot, shape)
    assert np.array_equal(got.geom_class, want.geom_class)
    assert int(got.geom_class[int(model.geom(f"object_{shape}_geom").id)]) == CLS_TARGET
