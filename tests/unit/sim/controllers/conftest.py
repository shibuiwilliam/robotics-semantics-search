"""Shared fixtures for the controller tests (compiled scene is built once per module)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.sim.controllers import Controller, Outcome, make_controller, rollout
from tests.unit.sim.controllers.support import PhysicsParams, Scene

pytestmark = pytest.mark.sim

PICK = "pick_and_place"
HOLD = "lift_and_hold_with_disturbance"


@pytest.fixture(scope="module")
def scene() -> Scene:
    return Scene("franka_panda")


type RunFn = Callable[..., tuple[Controller, Outcome]]


@pytest.fixture(scope="module")
def run_episode(scene: Scene) -> RunFn:
    """``run_episode(task, seed=0, mass=0.1, mu=1.2, obj='cylinder', **controller_params)``."""

    def _run(
        task: str,
        seed: int = 0,
        mass: float = 0.1,
        mu: float = 1.2,
        obj: str = "cylinder",
        **params: object,
    ) -> tuple[Controller, Outcome]:
        scene.apply(obj, PhysicsParams(object_mass_kg=mass, surface_friction=mu))
        ctrl = make_controller("franka_panda", task, {"target_object": obj, **params})
        rollout(scene.model, scene.data, ctrl, np.random.default_rng(seed), ctrl.duration_sec)
        return ctrl, ctrl.outcome()

    return _run


def modes(outcome: Outcome) -> FailureMode:
    return outcome.failure_mode
