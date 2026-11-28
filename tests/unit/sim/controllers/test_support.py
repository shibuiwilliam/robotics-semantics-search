"""``support.Scene.apply`` takes the gripper force scale from the descriptor (P1-07b).

The MJCF builder applies ``RobotDescriptor.gripper_force_scale`` to ``gainprm[0]``,
``biasprm[1:3]`` and ``forcerange`` of the gripper actuators; the runtime helper must apply the
same rule so controller tuning and builder models agree.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.sim.controllers.base import MjModel
from tests.unit.sim.controllers.support import PhysicsParams, Scene


def _gripper_rows(scene: Scene, model: MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = [int(model.actuator(a).id) for a in scene.desc.gripper_actuators]
    return (
        np.array(model.actuator_gainprm[ids, 0], copy=True),
        np.array(model.actuator_biasprm[ids, :3], copy=True),
        np.array(model.actuator_forcerange[ids], copy=True),
    )


def test_default_physics_params_defer_to_the_descriptor() -> None:
    assert PhysicsParams().gripper_scale is None


@pytest.mark.parametrize("robot", ["franka_panda", "ur5e_2f85"])
def test_default_scale_is_the_descriptor_value_on_gain_bias_and_forcerange(robot: str) -> None:
    scene = Scene(robot)
    stock = _gripper_rows(scene, scene.model)
    k = scene.desc.gripper_force_scale
    scene.apply("cylinder", PhysicsParams())
    gain, bias, frc = _gripper_rows(scene, scene.model)
    np.testing.assert_allclose(gain, stock[0] * k)
    np.testing.assert_allclose(bias[:, 0], stock[1][:, 0])  # biasprm[0] is not a gain
    np.testing.assert_allclose(bias[:, 1:], stock[1][:, 1:] * k)
    np.testing.assert_allclose(frc, stock[2] * k)


def test_explicit_scale_overrides_the_descriptor_and_apply_is_idempotent() -> None:
    scene = Scene("ur5e_2f85")
    stock = _gripper_rows(scene, scene.model)
    scene.apply("cylinder", PhysicsParams(gripper_scale=3.0))
    scene.apply("cylinder", PhysicsParams(gripper_scale=3.0))
    gain, _, frc = _gripper_rows(scene, scene.model)
    np.testing.assert_allclose(gain, stock[0] * 3.0)
    np.testing.assert_allclose(frc, stock[2] * 3.0)
    scene.apply("cylinder", PhysicsParams())
    np.testing.assert_allclose(
        _gripper_rows(scene, scene.model)[2], stock[2] * scene.desc.gripper_force_scale
    )
