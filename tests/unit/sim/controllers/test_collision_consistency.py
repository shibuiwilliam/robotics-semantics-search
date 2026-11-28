"""RV-1 B-1: ``failure_mode == collision`` and contact_summary col 7 share one classifier.

A scripted episode is rolled out with a :class:`CanonicalRecorder` attached to the same ``data``;
the outcome monitor (label) and the recorder (per-step flag) must agree about unexpected contacts.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.raw import CONTACT_SUMMARY_COLUMNS
from robosearch.sim._pass1.stability import stability_breakdown
from robosearch.sim.canonical import CanonicalRecorder
from robosearch.sim.controllers import ControllerParams, load_controller_config, rollout
from robosearch.sim.controllers.base import Controller, MjData, Outcome
from robosearch.sim.controllers.fsm import MoveStep, ProgramContext, Step
from robosearch.sim.controllers.outcomes import Goal, PlaceGoal
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.robot_descriptor import load_robot_descriptor
from tests.unit.sim.controllers.conftest import PICK, RunFn
from tests.unit.sim.controllers.support import PhysicsParams, Scene

pytestmark = pytest.mark.sim

COL = CONTACT_SUMMARY_COLUMNS.index("unexpected_collision_flag")


class _TopPressController(PickPlaceController):
    """Descends with a lateral offset so a finger lands on top of the object."""

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        x, y, z = (float(v) for v in ctx.obj_pos_m)
        zg = z + self.config.motion.grasp_z_offset_m
        steps: list[Step] = [
            MoveStep("approach", (x + 0.03, y, zg + 0.14), 0.3),
            MoveStep("descend", (x + 0.03, y, zg - 0.01), 0.15),
        ]
        return steps, PlaceGoal((x, y))


def _rollout_with_recorder(
    scene: Scene, controller: Controller, duration_sec: float
) -> tuple[Outcome, np.ndarray, np.ndarray]:
    """(outcome, contact_summary (T, 8), time (T,)) of one rollout recorded step by step."""
    rec = CanonicalRecorder(scene.model, scene.desc, round(duration_sec / 0.002) + 1)
    times: list[float] = []

    def on_step(_: int, data: MjData) -> None:
        rec.record(data)
        times.append(float(data.time))

    rollout(
        scene.model,
        scene.data,
        controller,
        np.random.default_rng(0),
        duration_sec,
        on_step,
    )
    return controller.outcome(), rec.finalize().contact_summary, np.asarray(times)


def test_collision_label_has_the_unexpected_flag_over_its_interval(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1))
    ctrl = _TopPressController(
        load_robot_descriptor("franka_panda"),
        load_controller_config("franka.yaml"),
        ControllerParams(),
    )
    out, summary, times = _rollout_with_recorder(scene, ctrl, 5.0)
    assert out.failure_mode is FailureMode.collision, out
    flag = summary[:, COL] > 0.5
    assert flag.any()
    onset = out.metrics["collision_onset_sec"]
    # the flag is raised at the physics step of the onset (+- one step for the observe/record order)
    k = int(np.argmin(np.abs(times - onset)))
    assert flag[max(k - 1, 0) : k + 2].any()
    # every contributing monitor sample (10 ms) sits on a flagged physics step, so the flagged
    # time covers at least one physics step per accumulated monitor sample
    assert flag.sum() >= round(out.metrics["collision_sec"] / 0.01)
    # ... and the stability score sees it (documented policy in _pass1/stability.py)
    breakdown = stability_breakdown(
        qpos=np.zeros((len(summary), 1)),
        qvel=np.zeros((len(summary), 1)),
        contact_summary=summary,
        solver_niter=np.zeros(len(summary)),
        solver_iteration_limit=100,
        engine_reset=False,
        diverged=False,
    )
    assert breakdown.unexpected_collision_fraction == pytest.approx(flag.mean())
    assert breakdown.score < 1.0


def test_clean_grasp_never_raises_the_flag(run_episode: RunFn, scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    from robosearch.sim.controllers import make_controller

    ctrl = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    out, summary, _ = _rollout_with_recorder(scene, ctrl, ctrl.duration_sec)
    assert out.task_success and out.failure_mode is FailureMode.none
    assert summary[:, COL].sum() == 0.0
    assert summary[:, CONTACT_SUMMARY_COLUMNS.index("ee_contact_flag")].max() == 1.0


class _TableCrashController(PickPlaceController):
    """Drives the tool far below the table top: fingers / hand are pushed into the table."""

    def build_program(self, ctx: ProgramContext) -> tuple[list[Step], Goal]:
        x, y, z = (float(v) for v in ctx.obj_pos_m)
        steps: list[Step] = [
            MoveStep("approach", (x - 0.15, y, z + 0.2), 0.3),
            MoveStep("descend", (x - 0.15, y, z - 0.08), 0.2),
        ]
        return steps, PlaceGoal((x, y))


def test_pushing_the_hand_into_the_table_is_labelled_and_flagged(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1))
    ctrl = _TableCrashController(
        load_robot_descriptor("franka_panda"),
        load_controller_config("franka.yaml"),
        ControllerParams(),
    )
    out, summary, times = _rollout_with_recorder(scene, ctrl, 5.0)
    assert out.failure_mode is FailureMode.collision, out
    flag = summary[:, COL] > 0.5
    k = int(np.argmin(np.abs(times - out.metrics["collision_onset_sec"])))
    assert flag[max(k - 1, 0) : k + 2].any()
