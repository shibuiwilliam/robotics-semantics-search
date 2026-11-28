"""RV-1 B-5: ``diverged`` finite-checks every per-step field, not just qpos / qvel."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from robosearch.sim.controllers import diverged, make_controller, rollout
from robosearch.sim.controllers.base import MjData, MjModel
from tests.unit.sim.controllers.conftest import PICK
from tests.unit.sim.controllers.support import PhysicsParams, Scene

pytestmark = pytest.mark.sim

FIELDS = ("qpos", "qvel", "qacc", "act", "ctrl", "actuator_force", "cvel")


def fake(**overrides: object) -> SimpleNamespace:
    """A finite fake ``mjData`` with one (default) contact; overrides replace whole fields."""
    base: dict[str, object] = {name: np.zeros(3) for name in FIELDS}
    base["cvel"] = np.zeros((2, 6))
    base["ncon"] = 1
    base["contact"] = SimpleNamespace(dist=np.array([-0.001]))
    base.update(overrides)
    return SimpleNamespace(**base)


def test_finite_state_is_not_diverged() -> None:
    assert not diverged(fake(), 0.1)
    assert not diverged(fake(ncon=0), 0.1)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_value_in_any_field_is_divergence(field: str, bad: float) -> None:
    arr = np.zeros((2, 6)) if field == "cvel" else np.zeros(3)
    arr[-1] = bad
    assert diverged(fake(**{field: arr}), 0.1), field


def test_deep_penetration_is_divergence() -> None:
    assert diverged(fake(ncon=2, contact=SimpleNamespace(dist=np.array([0.0, -0.2]))), 0.1)
    assert not diverged(fake(ncon=2, contact=SimpleNamespace(dist=np.array([0.0, -0.05]))), 0.1)
    # only the first ``ncon`` entries are live contacts
    assert not diverged(fake(ncon=1, contact=SimpleNamespace(dist=np.array([0.0, -0.2]))), 0.1)


def test_empty_arrays_are_finite() -> None:
    assert not diverged(fake(act=np.zeros(0), ncon=0), 0.1)


class _NanCtrl:
    """Wraps a real controller and poisons ``ctrl`` from the ``at``-th call on."""

    def __init__(self, inner: object, at: int) -> None:
        self._inner = inner
        self._at = at
        self._calls = 0

    def __getattr__(self, name: str) -> object:
        return getattr(self._inner, name)

    def control(self, model: MjModel, data: MjData) -> None:
        self._inner.control(model, data)  # type: ignore[attr-defined]
        self._calls += 1
        if self._calls >= self._at:
            data.ctrl[0] = float("nan")


def test_nan_ctrl_stops_the_rollout_and_is_classified_divergence(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams())
    inner = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    steps_done = rollout(
        scene.model,
        scene.data,
        _NanCtrl(inner, 50),  # type: ignore[arg-type]
        np.random.default_rng(0),
        3.0,
    )
    assert steps_done < 1500  # stopped early instead of running the 3 s out
    assert diverged(scene.data, 0.1) or not np.isfinite(scene.data.ctrl).all()
