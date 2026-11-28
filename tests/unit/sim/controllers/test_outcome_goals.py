"""Outcome goal / collision-onset rules pinned against specific mutations (RV-1 test gaps).

Each test constructs the one situation where a single clause of the success or collision rule is
decisive; the clause named in the docstring is what the test kills.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.sim.controllers import (
    ControllerConfig,
    ControllerParams,
    Outcome,
    load_controller_config,
    make_controller,
    rollout,
)
from robosearch.sim.controllers.base import Controller
from robosearch.sim.controllers.fsm import ProgramContext, Step
from robosearch.sim.controllers.lift_hold import LiftHoldController
from robosearch.sim.controllers.outcomes import Goal, PlaceGoal
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.robot_descriptor import load_robot_descriptor
from tests.unit.sim.controllers.conftest import HOLD, PICK
from tests.unit.sim.controllers.support import PhysicsParams, Scene
from tests.unit.sim.controllers.test_collision_consistency import _TopPressController  # pyright: ignore[reportPrivateUsage]

pytestmark = pytest.mark.sim

CFG = load_controller_config("franka.yaml")
DESC = load_robot_descriptor("franka_panda")


def _run(scene: Scene, ctrl: Controller, duration_sec: float | None = None) -> Outcome:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    rollout(
        scene.model,
        scene.data,
        ctrl,
        np.random.default_rng(0),
        ctrl.duration_sec if duration_sec is None else duration_sec,
    )
    return ctrl.outcome()


def _with_outcome(**update: float) -> ControllerConfig:
    return CFG.model_copy(update={"outcome": CFG.outcome.model_copy(update=update)})


class _ShiftedGoal(PickPlaceController):
    """Normal program, but the goal asks for a place position ``dx_m`` away from the real one."""

    dx_m = 0.0

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        steps, goal = super().build_program(ctx)
        assert isinstance(goal, PlaceGoal)
        gx, gy = goal.target_xy_m
        return steps, PlaceGoal((gx + self.dx_m, gy))


class _FarGoal(_ShiftedGoal):
    dx_m = 5.0 * CFG.outcome.place_tol_m


class _NearGoal(_ShiftedGoal):
    dx_m = 0.5 * CFG.outcome.place_tol_m


class _NoRelease(PickPlaceController):
    """Stops after ``lower``: the object rests at the target but the hand never lets go."""

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        steps, goal = super().build_program(ctx)
        return [s for s in steps if s.name not in ("release", "retreat")], goal


def test_place_within_tolerance_still_succeeds(scene: Scene) -> None:
    out = _run(scene, _NearGoal(DESC, CFG, ControllerParams()))
    assert out.task_success, out


def test_place_far_from_target_is_not_success(scene: Scene) -> None:
    """Kills: place goal ignoring ``place_tol_m`` (object at target + 5 * tol)."""
    out = _run(scene, _FarGoal(DESC, CFG, ControllerParams()))
    assert not out.task_success
    assert out.failure_mode is FailureMode.timeout, out


def test_place_while_still_held_is_not_success(scene: Scene) -> None:
    """Kills: dropping the ``released`` requirement of the place goal."""
    out = _run(scene, _NoRelease(DESC, CFG, ControllerParams()))
    assert out.metrics["grasp_established"] == 1.0
    assert out.metrics["max_object_height_m"] > 0.03
    assert not out.task_success
    assert out.failure_mode is FailureMode.timeout, out


def test_place_with_residual_speed_is_not_success(scene: Scene) -> None:
    """Kills: dropping the ``rest_speed_mps`` clause (a still-moving object is not placed)."""
    ctrl = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    assert _run(scene, ctrl).task_success
    spec = DESC.objects["cylinder"]
    dof = int(scene.model.jnt_dofadr[int(scene.model.joint(spec.joint).id)])
    scene.data.qvel[dof : dof + 3] = (0.0, 0.0, 0.0)
    assert ctrl.outcome().task_success  # at rest
    scene.data.qvel[dof : dof + 3] = (2.0 * CFG.outcome.rest_speed_mps, 0.0, 0.0)
    out = ctrl.outcome()
    assert not out.task_success
    assert out.failure_mode is FailureMode.timeout, out


def test_hold_without_lift_is_not_success(scene: Scene) -> None:
    """Kills: dropping ``ever_lifted`` from the hold goal (held and high, but never lifted by the
    monitor's own criterion: ``lifted_height_m`` raised above the reachable height)."""
    cfg = _with_outcome(lifted_height_m=5.0)
    assert cfg.outcome.hold_min_height_m < 5.0
    out = _run(scene, LiftHoldController(DESC, cfg, ControllerParams()))
    assert out.metrics["grasp_established"] == 1.0
    assert out.metrics["max_object_height_m"] > cfg.outcome.hold_min_height_m
    assert not out.task_success
    assert out.failure_mode is FailureMode.timeout, out


def test_hold_with_normal_thresholds_succeeds(scene: Scene) -> None:
    ctrl = make_controller("franka_panda", HOLD, {"target_object": "cylinder"})
    assert _run(scene, ctrl).task_success


def test_collision_by_peak_force_alone_sets_collision(scene: Scene) -> None:
    """Kills: collision onset = duration AND peak (it is duration OR peak)."""
    cfg = _with_outcome(collision_duration_sec=1000.0, collision_peak_force_n=6.0)
    out = _run(scene, _TopPressController(DESC, cfg, ControllerParams()), 5.0)
    assert out.metrics["collision_peak_force_n"] > 6.0
    assert out.metrics["collision_sec"] < 1000.0
    assert out.failure_mode is FailureMode.collision, out


def test_collision_by_duration_alone_sets_collision(scene: Scene) -> None:
    """Kills: collision onset = peak only (a long moderate contact is a collision too)."""
    cfg = _with_outcome(collision_peak_force_n=1.0e9)
    out = _run(scene, _TopPressController(DESC, cfg, ControllerParams()), 5.0)
    assert out.metrics["collision_peak_force_n"] < 1.0e9
    assert out.failure_mode is FailureMode.collision, out


def test_neither_duration_nor_peak_means_no_collision(scene: Scene) -> None:
    cfg = _with_outcome(collision_duration_sec=1000.0, collision_peak_force_n=1.0e9)
    out = _run(scene, _TopPressController(DESC, cfg, ControllerParams()), 5.0)
    assert out.failure_mode is not FailureMode.collision, out
