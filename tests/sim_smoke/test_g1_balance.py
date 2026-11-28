"""G1 bullet 7: success rate and failure-mode balance on a 200-episode Pass 1 run.

Own file so it can be run alone (``-m sim`` and roughly one to two minutes with 2 workers).
Spec: task P1-07a/P1-07b acceptance (docs/plans/tasks-phase-1.md): "on randomized params success
rate is between 30% and 80% and slip and drop failure modes each reach at least 5%";
CLAUDE.md 4.2: divergence is a recorded failure mode, but a sane scripted corpus has none.
"""

from __future__ import annotations

from collections import Counter

import pytest

from robosearch.schemas import EpisodeRecord
from robosearch.sim.pass1_physics import Pass1Config
from tests.sim_smoke._g1_corpus import ROBOTS, TASKS, Run, run_pass1_into

pytestmark = [pytest.mark.sim, pytest.mark.timeout(1500)]

N = 200


@pytest.fixture(scope="module")
def run200(tmp_path_factory: pytest.TempPathFactory) -> Run:
    config = Pass1Config(
        description="G1 balance: 200 episodes, both robots, both tasks",
        robot_models=ROBOTS,
        task_types=TASKS,
        n_episodes=N,
        run_seed=4242,
        shard_size=4,
        workers=2,
        catalog_batch_size=50,
    )
    return run_pass1_into(config, tmp_path_factory.mktemp("g1_balance"), "g1bal200", workers=2)


def _rates(eps: tuple[EpisodeRecord, ...] | list[EpisodeRecord]) -> tuple[float, Counter[str]]:
    n = len(eps)
    success = sum(e.task_success for e in eps) / n
    modes = Counter(e.failure_mode.value for e in eps)
    return success, modes


def test_run_completed_200_episodes(run200: Run) -> None:
    assert run200.summary.failed_shards == []
    assert len(run200.episodes) == N
    assert {e.robot_model for e in run200.episodes} == set(ROBOTS)
    assert {e.task_type for e in run200.episodes} == set(TASKS)


def test_overall_success_rate_between_30_and_80_percent(run200: Run) -> None:
    success, modes = _rates(run200.episodes)
    assert 0.30 <= success <= 0.80, f"success rate {success:.3f}; failure modes {dict(modes)}"


def test_slip_and_drop_each_at_least_5_percent(run200: Run) -> None:
    _, modes = _rates(run200.episodes)
    for mode in ("slip", "drop"):
        assert modes[mode] / N >= 0.05, f"{mode} share {modes[mode] / N:.3f}; modes {dict(modes)}"


def test_no_divergence(run200: Run) -> None:
    _, modes = _rates(run200.episodes)
    assert modes["divergence"] == 0, f"divergence episodes: {modes['divergence']} of {N}"


@pytest.mark.parametrize("robot", ROBOTS)
def test_per_robot_balance_matches_the_same_bounds(run200: Run, robot: str) -> None:
    """P1-07b: UR5e has the same acceptance as Franka (rates per robot)."""
    eps = [e for e in run200.episodes if e.robot_model == robot]
    assert len(eps) >= 50
    success, modes = _rates(eps)
    assert 0.30 <= success <= 0.80, f"{robot}: success {success:.3f}, modes {dict(modes)}"
    for mode in ("slip", "drop"):
        assert modes[mode] / len(eps) >= 0.05, (
            f"{robot}: {mode} share {modes[mode] / len(eps):.3f}; modes {dict(modes)}"
        )
