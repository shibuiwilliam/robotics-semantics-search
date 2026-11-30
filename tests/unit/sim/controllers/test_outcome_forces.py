"""``OutcomeMonitor`` reads contact normal forces from the constraint rows (ADR-0018).

The monitor is shared by every Pass 1 backend, so it uses only host-view fields
(``efc_force[contact.efc_address[i]]``) and never ``mj_contactForce``. On CPU MuJoCo data, with
elliptic cones and no contact adhesion, the two are the same number, which is what keeps the
reference labels unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from robosearch.sim import import_mujoco
from robosearch.sim.controllers import load_controller_config, make_controller, rollout
from robosearch.sim.controllers.outcomes import HoldGoal, OutcomeMonitor
from robosearch.sim.robot_descriptor import load_robot_descriptor
from tests.unit.sim.controllers.support import PhysicsParams, Scene

mj: Any = import_mujoco()

pytestmark = pytest.mark.sim

CFG = load_controller_config("franka.yaml")
DESC = load_robot_descriptor("franka_panda")


def _monitor(model: Any) -> OutcomeMonitor:
    return OutcomeMonitor(model, DESC, "box", HoldGoal(), CFG.outcome)


def test_monitor_forces_equal_mj_contact_force_on_a_grasp_rollout() -> None:
    scene = Scene("franka_panda")
    scene.apply("box", PhysicsParams(object_mass_kg=0.2, surface_friction=1.0))
    controller = make_controller(
        "franka_panda",
        "pick_and_place",
        {"target_object": "box", "duration_sec": 6.0, "approach_speed_mps": 0.4},
    )
    buf = np.zeros(6)
    seen = {"contacts": 0, "loaded": 0}

    def check(_step: int, data: Any) -> None:
        for i in range(int(data.ncon)):
            mj.mj_contactForce(scene.model, data, i, buf)
            adr = int(data.contact.efc_address[i])
            row = float(data.efc_force[adr]) if adr >= 0 else 0.0
            assert row == float(buf[0])  # bit-identical: the reference labels cannot change
            seen["contacts"] += 1
            seen["loaded"] += int(row > 1.0)

    rollout(scene.model, scene.data, controller, np.random.default_rng(0), 6.0, check)
    assert seen["contacts"] > 1000 and seen["loaded"] > 100, seen


def test_monitor_does_not_call_mj_contact_force(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*_args: Any) -> None:
        raise AssertionError("OutcomeMonitor must read efc_force, not call mj_contactForce")

    scene = Scene("franka_panda")
    scene.apply("box", PhysicsParams(object_mass_kg=0.2, surface_friction=1.0))
    controller = make_controller(
        "franka_panda",
        "pick_and_place",
        {"target_object": "box", "duration_sec": 6.0, "approach_speed_mps": 0.4},
    )
    monkeypatch.setattr(mj, "mj_contactForce", forbidden)
    rollout(scene.model, scene.data, controller, np.random.default_rng(0), 6.0)
    assert controller.outcome().metrics["grasp_established"] == 1.0


def test_monitor_refuses_a_pyramidal_cone() -> None:
    scene = Scene("franka_panda")
    scene.model.opt.cone = mj.mjtCone.mjCONE_PYRAMIDAL
    with pytest.raises(ValueError, match="elliptic"):
        _monitor(scene.model)


def test_monitor_refuses_contact_adhesion() -> None:
    """With adhesion the normal force is not ``efc_force`` alone: refuse, never mislabel."""
    scene = Scene("franka_panda")
    scene.model.geom_adhesion[int(scene.model.geom(DESC.objects["box"].geom).id)] = 1.0
    with pytest.raises(ValueError, match="adhesion"):
        _monitor(scene.model)
