"""Physics core of the ER agent attempt (``robosearch.sim._attempt.rollout``; ADR-0023 A-21).

In-process (the test process is not the agent loop): ``mujoco`` physics of the whole scripted
controller, no renderer. Pinned: an attempt is a pure function of ``(scene, knobs)``; the scene's
own knobs reproduce the Pass 1 episode of the same row and seed exactly (so arm S is what a corpus
episode is); the four knobs change the trajectory; knobs outside the ``ControllerParams`` bounds are
rejected before a scene is built.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.schemas.er import RunAttemptArgs
from robosearch.schemas.uri import uri_from_local_path
from robosearch.sim._attempt.rollout import Rollout, initial_scene, run_rollout
from robosearch.sim._attempt.spec import AttemptInputError, AttemptScene, draw_scene
from robosearch.sim.camera import read_telemetry_state
from robosearch.sim.corpus import load_corpus_config
from robosearch.sim.pass1_physics import EpisodeJob, episode_jobs, run_episode
from robosearch.storage.lake_paths import LakePaths

pytestmark = pytest.mark.unit

KNOBS = (0.9, 0.3, 0.2, 6.0)


def _scene(index: int = 0, task_type: str = "pick_and_place") -> AttemptScene:
    rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, index)))
    return draw_scene(task_type, "franka_panda", rng)


def _same(a: Rollout, b: Rollout) -> bool:
    return (
        a.outcome == b.outcome
        and bool(np.array_equal(a.state.time_sec, b.state.time_sec))
        and bool(np.array_equal(a.state.qpos, b.state.qpos))
        and bool(np.array_equal(a.state.ctrl, b.state.ctrl))
    )


def test_same_scene_and_knobs_give_the_identical_attempt() -> None:
    scene = _scene()
    first, second = run_rollout(scene, KNOBS), run_rollout(scene, KNOBS)
    assert _same(first, second)
    assert first.mjcf_sha256 == second.mjcf_sha256
    # row 0 is the initial state; time is the strictly increasing float64 sync key (invariant 2)
    time_sec = first.state.time_sec
    assert time_sec[0] == 0.0 and bool((np.diff(time_sec) > 0.0).all())
    assert first.outcome.duration_sec == float(time_sec[-1])
    assert bool(np.isfinite(first.state.qpos).all())


def test_the_knobs_change_the_trajectory_and_the_seed_fixes_the_rest() -> None:
    scene = _scene()
    base = run_rollout(scene, KNOBS)
    slower = run_rollout(scene, (0.9, 0.15, 0.05, 6.0))
    assert not _same(base, slower)
    assert slower.state.time_sec[-1] >= base.state.time_sec[-1]
    # another scene with the same knobs is another attempt
    assert not _same(base, run_rollout(_scene(5), KNOBS))


@pytest.mark.parametrize("index", [0, 8, 12])
def test_the_scenes_own_knobs_reproduce_the_pass_1_episode(index: int, tmp_path: Path) -> None:
    """Arm S: ``knobs=None`` runs the scene exactly as ``run_episode`` of Pass 1 would."""
    config = load_corpus_config("bench-diverse-tiny").pass1
    job: EpisodeJob = episode_jobs(config)[index]
    paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    result = run_episode(job, config, paths, run_id="attempt-fidelity")
    stored = read_telemetry_state(paths.telemetry_zarr(job.episode_id))

    ours = run_rollout(
        AttemptScene.model_validate({"episode_seed": job.seed, "params": job.params}), None
    )

    assert ours.outcome.task_success is result.record.task_success
    assert ours.outcome.failure_mode is result.record.failure_mode
    assert ours.outcome.duration_sec == result.record.duration_sec
    assert bool(np.array_equal(ours.state.time_sec, stored.time_sec))
    assert bool(np.array_equal(ours.state.qpos.astype(np.float32), stored.qpos))
    assert bool(np.array_equal(ours.state.ctrl.astype(np.float32), stored.ctrl))


@pytest.mark.parametrize(
    "knobs",
    [
        (1.5, 0.3, 0.2, 6.0),
        (0.9, 0.01, 0.2, 6.0),
        (0.9, 0.3, 2.0, 6.0),
        (0.9, 0.3, 0.2, 0.5),
        (0.9, 0.3, 0.2, 31.0),
        (float("nan"), 0.3, 0.2, 6.0),
    ],
)
def test_knobs_outside_the_controller_bounds_are_rejected(
    knobs: tuple[float, float, float, float],
) -> None:
    with pytest.raises(AttemptInputError, match="invalid knobs"):
        run_rollout(_scene(), knobs)


def test_the_bounds_are_those_of_run_attempt_args() -> None:
    """The client validates with ``RunAttemptArgs``, the worker with ``ControllerParams``."""
    edge = (1.0, 1.0, 1.0, 30.0)
    low = (0.0, 0.05, 0.02, 1.0)
    for knobs in (edge, low):
        RunAttemptArgs(
            grasp_strength=knobs[0],
            approach_speed_mps=knobs[1],
            lift_speed_mps=knobs[2],
            ik_gain_per_sec=knobs[3],
        )
    run_rollout(_scene(), low)  # accepted by the worker too (the extreme corner may fail the task)


def test_an_unbuildable_scene_is_a_caller_error() -> None:
    scene = _scene()
    broken = AttemptScene.model_validate(
        {
            "episode_seed": scene.episode_seed,
            "params": {**scene.params, "material_class": "unobtainium"},
        }
    )
    with pytest.raises(AttemptInputError, match="invalid scene"):
        run_rollout(broken, KNOBS)
    unknown_robot = AttemptScene.model_validate(
        {
            "episode_seed": scene.episode_seed,
            "params": {**scene.params, "robot_model": "no_such_robot"},
        }
    )
    with pytest.raises(AttemptInputError, match="invalid scene"):
        run_rollout(unknown_robot, KNOBS)


def test_no_frame_or_state_row_is_ever_non_finite() -> None:
    state = run_rollout(_scene(3, "push_slide"), KNOBS).state
    for name in ("qpos", "qvel", "ctrl"):
        assert bool(np.isfinite(getattr(state, name)).all())


@pytest.mark.parametrize("task_type", ["pick_and_place", "push_slide", "stack"])
def test_initial_scene_is_row_zero_of_any_attempt(task_type: str) -> None:
    scene = _scene(task_type=task_type)
    initial = initial_scene(scene)
    for knobs in (KNOBS, None):
        attempt = run_rollout(scene, knobs)
        assert attempt.mjcf_sha256 == initial.mjcf_sha256
        for name in ("time_sec", "qpos", "qvel", "ctrl", "act"):
            assert np.array_equal(
                getattr(initial.state, name)[0], getattr(attempt.state, name)[0]
            ), name
        for name in ("mocap_pos", "mocap_quat"):
            got, want = getattr(initial.state, name), getattr(attempt.state, name)
            assert (got is None) == (want is None)
            if got is not None:
                assert np.array_equal(got[0], want[0]), name
    assert initial.state.n_steps == 1 and float(initial.state.time_sec[0]) == 0.0


def test_initial_scene_rejects_an_unknown_scene() -> None:
    bad = AttemptScene.model_validate(
        {"episode_seed": 1, "params": {**_scene().params, "robot_model": "no_such_robot"}}
    )
    with pytest.raises(AttemptInputError):
        initial_scene(bad)
