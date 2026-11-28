"""FSM phase order, ground-truth outcomes, disturbance pulses, determinism, RNG hygiene."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.sim.controllers import (
    ControllerParams,
    diverged,
    load_controller_config,
    rollout,
)
from robosearch.sim.controllers.base import MjData
from robosearch.sim.controllers.fsm import MoveStep, ProgramContext, Step
from robosearch.sim.controllers.outcomes import Goal, PlaceGoal
from robosearch.sim.controllers.pick_place import PickPlaceController
from robosearch.sim.robot_descriptor import load_robot_descriptor
from tests.unit.sim.controllers.conftest import HOLD, PICK, RunFn
from tests.unit.sim.controllers.support import PhysicsParams, Scene

REPO_ROOT = Path(__file__).resolve().parents[4]

PICK_ORDER = ["approach", "descend", "grasp", "lift", "transport", "lower", "release", "retreat"]
HOLD_ORDER = ["approach", "descend", "grasp", "lift", "hold"]


def _phases(scene: Scene, task: str, **params: object) -> list[str]:
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    ctrl = make_controller("franka_panda", task, {"target_object": "cylinder", **params})
    seen: list[str] = []

    def watch(_: int, __: object) -> None:
        if not seen or seen[-1] != ctrl.phase:
            seen.append(ctrl.phase)

    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), ctrl.duration_sec, watch)
    return seen


def test_pick_and_place_phase_order(scene: Scene) -> None:
    assert _phases(scene, PICK) == [*PICK_ORDER, "done"]


def test_lift_and_hold_phase_order(scene: Scene) -> None:
    assert _phases(scene, HOLD) == [*HOLD_ORDER, "done"]


# --------------------------------------------------------------------------------- outcomes
@pytest.mark.parametrize("obj", ["cylinder", "box"])
@pytest.mark.parametrize("task", [PICK, HOLD])
def test_scripted_successful_grasp_is_detected(run_episode: RunFn, task: str, obj: str) -> None:
    ctrl, out = run_episode(task, obj=obj)
    assert out.task_success and out.failure_mode is FailureMode.none, out
    assert out.metrics["grasp_established"] == 1.0
    assert out.metrics["max_object_height_m"] > 0.08
    assert ctrl.done


@pytest.mark.parametrize("task", [PICK, HOLD])
def test_low_friction_is_classified_as_slip(run_episode: RunFn, task: str) -> None:
    _, out = run_episode(task, mass=0.3, mu=0.08)
    assert not out.task_success
    assert out.failure_mode is FailureMode.slip
    assert out.metrics["max_grasp_displacement_m"] > 0.015
    assert "drop_onset_sec" not in out.metrics  # displaced, no free fall


def test_weak_grasp_command_is_classified_as_slip(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, grasp_strength=0.3)
    assert out.failure_mode is FailureMode.slip


def test_big_disturbance_knocks_object_out_of_grasp_as_drop(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, seed=0, disturbance_force_n=15.0)
    assert out.failure_mode is FailureMode.drop, out
    assert "drop_onset_sec" in out.metrics
    assert out.metrics["max_object_height_m"] > 0.03  # it had been lifted first


def test_small_disturbance_is_survived(run_episode: RunFn) -> None:
    _, out = run_episode(HOLD, seed=0, disturbance_force_n=3.0)
    assert out.task_success


def test_object_too_heavy_for_the_hand_never_succeeds(run_episode: RunFn) -> None:
    _, out = run_episode(PICK, mass=5.0, mu=0.4)
    assert not out.task_success
    assert out.failure_mode in (FailureMode.slip, FailureMode.timeout)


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


def test_finger_pressing_on_object_is_a_collision(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1))
    desc = load_robot_descriptor("franka_panda")
    ctrl = _TopPressController(desc, load_controller_config("franka.yaml"), ControllerParams())
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 5.0)
    out = ctrl.outcome()
    assert out.failure_mode is FailureMode.collision, out
    assert out.metrics["collision_sec"] > 0.0


def test_phase_budget_overrun_is_a_timeout(scene: Scene) -> None:
    scene.apply("cylinder", PhysicsParams())
    cfg = load_controller_config("franka.yaml")
    impossible = cfg.model_copy(
        update={"motion": cfg.motion.model_copy(update={"fine_tol_m": 1e-9, "pos_tol_m": 1e-9})}
    )
    ctrl = PickPlaceController(
        load_robot_descriptor("franka_panda"), impossible, ControllerParams()
    )
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 6.0)
    assert ctrl.phase == "failed" and ctrl.done
    out = ctrl.outcome()
    assert out.failure_mode is FailureMode.timeout
    assert out.metrics["timeout_onset_sec"] > 0.0


def test_episode_cut_short_is_a_timeout(scene: Scene) -> None:
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams())
    ctrl = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 2.0)
    assert not ctrl.done
    assert ctrl.outcome().failure_mode is FailureMode.timeout


def test_outcome_requires_consistent_success_and_mode() -> None:
    from robosearch.sim.controllers import Outcome

    with pytest.raises(ValueError):
        Outcome(True, FailureMode.slip)
    with pytest.raises(ValueError):
        Outcome(False, FailureMode.none)


def test_diverged_detects_nan_and_deep_penetration() -> None:
    def fake(qpos: float, dist: list[float]) -> SimpleNamespace:
        return SimpleNamespace(
            qpos=np.array([qpos, 0.0]),
            qvel=np.zeros(2),
            qacc=np.zeros(2),
            act=np.zeros(0),
            ctrl=np.zeros(2),
            actuator_force=np.zeros(2),
            cvel=np.zeros((2, 6)),
            ncon=len(dist),
            contact=SimpleNamespace(dist=np.array(dist, dtype=np.float64)),
        )

    assert not diverged(fake(0.0, [-0.001, 0.0]), 0.1)
    assert not diverged(fake(0.0, []), 0.1)
    assert diverged(fake(float("nan"), []), 0.1)
    assert diverged(fake(0.0, [-0.2]), 0.1)


# ---------------------------------------------------------------------------- disturbances
def test_disturbance_pulse_is_applied_through_xfrc_applied_then_cleared(scene: Scene) -> None:
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1, surface_friction=1.2))
    ctrl = make_controller(
        "franka_panda",
        HOLD,
        {"target_object": "cylinder", "disturbance_force_n": 4.0, "disturbance_duration_sec": 0.1},
    )
    body = int(scene.model.body(scene.desc.objects["cylinder"].body).id)
    mags: list[float] = []
    phases: list[str] = []

    def watch(_: int, data: MjData) -> None:
        mags.append(
            float(np.linalg.norm(np.asarray(data.xfrc_applied, dtype=np.float64)[body, :3]))
        )
        phases.append(ctrl.phase)

    rollout(scene.model, scene.data, ctrl, np.random.default_rng(1), ctrl.duration_sec, watch)
    arr = np.array(mags)
    on = arr > 0
    assert on.any()
    np.testing.assert_allclose(arr[on], 4.0, atol=1e-9)
    assert {p for p, o in zip(phases, on, strict=True) if o} == {"hold"}
    assert 0.09 <= on.sum() * 0.002 <= 0.11  # duration_sec = 0.1


def test_no_disturbance_force_when_param_is_zero(scene: Scene) -> None:
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.1))
    ctrl = make_controller("franka_panda", HOLD, {"target_object": "cylinder"})
    rollout(scene.model, scene.data, ctrl, np.random.default_rng(1), 4.0)
    assert float(np.abs(scene.data.xfrc_applied).max()) == 0.0


# --------------------------------------------------------------------------- determinism
def _trace(scene: Scene, task: str, seed: int, **params: object) -> tuple[bytes, str]:
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams(object_mass_kg=0.2, surface_friction=0.9))
    ctrl = make_controller("franka_panda", task, {"target_object": "cylinder", **params})
    qpos: list[np.ndarray] = []
    ctrls: list[np.ndarray] = []

    def keep(_: int, data: MjData) -> None:
        qpos.append(np.array(data.qpos, copy=True))
        ctrls.append(np.array(data.ctrl, copy=True))

    rollout(scene.model, scene.data, ctrl, np.random.default_rng(seed), 4.0, keep)
    blob = np.stack(qpos).tobytes() + np.stack(ctrls).tobytes()
    return blob, json.dumps(ctrl.controller_params(), sort_keys=True)


NOISY = {"waypoint_jitter_m": 0.02, "ctrl_noise_std": 0.02, "disturbance_force_n": 5.0}


@pytest.mark.parametrize("task", [PICK, HOLD])
def test_same_params_and_seed_reproduce_trajectory_exactly(scene: Scene, task: str) -> None:
    a = _trace(scene, task, 7, **NOISY)
    b = _trace(scene, task, 7, **NOISY)
    assert a == b


def test_different_seed_changes_the_trajectory(scene: Scene) -> None:
    assert _trace(scene, PICK, 7, **NOISY)[0] != _trace(scene, PICK, 8, **NOISY)[0]


def test_global_numpy_rng_state_is_neither_used_nor_modified(scene: Scene) -> None:
    np.random.seed(1)  # noqa: NPY002 - deliberately perturb the legacy global state
    before = np.random.get_state()[1].copy()  # noqa: NPY002
    a = _trace(scene, PICK, 5, **NOISY)
    after = np.random.get_state()[1]  # noqa: NPY002
    np.testing.assert_array_equal(before, after)
    np.random.seed(12345)  # noqa: NPY002
    assert _trace(scene, PICK, 5, **NOISY) == a


def test_identical_trajectory_across_processes(scene: Scene) -> None:
    """A fresh interpreter (own compiled model, own imports) gives the same digest."""
    blob, _ = _trace(scene, PICK, 11, **NOISY)
    local = hashlib.sha256(blob).hexdigest()
    code = (
        "import hashlib, sys\n"
        "import numpy as np\n"
        "from tests.unit.sim.controllers.test_behavior import _trace, NOISY\n"
        "from tests.unit.sim.controllers.support import Scene\n"
        "blob, _ = _trace(Scene('franka_panda'), 'pick_and_place', 11, **NOISY)\n"
        "print(hashlib.sha256(blob).hexdigest())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": str(REPO_ROOT / "src") + ":" + str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == local


# ------------------------------------------------------------------- records / invariants
def test_controller_params_are_json_and_fit_the_episode_record(scene: Scene) -> None:
    _, params_json = _trace(scene, PICK, 3, **NOISY)
    params = json.loads(params_json)
    assert params["task_type"] == PICK and params["controller_id"].startswith("scripted_ik_")
    assert {"place_xy_m", "grasp_offset_xy_m", "waypoint_jitter_m"} <= set(params)
    field = EpisodeRecord.model_fields["controller_params"]
    assert field.annotation is not None  # free-form JSON object; finite numbers only
    json.dumps(params, allow_nan=False)


def test_rollout_callback_data_must_be_copied(scene: Scene) -> None:
    """The ``on_step`` ``data`` is live: buffered copies differ step to step (invariant 3)."""
    from robosearch.sim.controllers import make_controller

    scene.apply("cylinder", PhysicsParams())
    ctrl = make_controller("franka_panda", PICK, {"target_object": "cylinder"})
    snaps: list[np.ndarray] = []
    rollout(
        scene.model,
        scene.data,
        ctrl,
        np.random.default_rng(0),
        0.5,
        lambda _i, d: snaps.append(np.array(d.qpos, copy=True)),
    )
    assert len(snaps) == 250
    assert not np.array_equal(snaps[10], snaps[200])
    assert not np.array_equal(snaps[100], snaps[101])


def test_rollout_rejects_non_positive_duration(scene: Scene) -> None:
    from robosearch.sim.controllers import make_controller

    ctrl = make_controller("franka_panda", PICK, {})
    with pytest.raises(ValueError, match="duration_sec"):
        rollout(scene.model, scene.data, ctrl, np.random.default_rng(0), 0.0)
