"""Scenario outcome probe (ADR-0021 D-2, G6-1 shape; task P6-A3).

One scenario corpus through the production ``run_pass1`` path: every scenario spec of
``configs/sim/scenarios/`` with 80 episodes (Sobol: 40 per robot), both arms, reference backend.
Checks, per task type: at least one success and one failure per robot, a success rate inside
[0.10, 0.90], no divergence beyond 1 %, failure modes from the D-2 mapping (``push_slide`` never
``slip``), the D-4 ``controller_params`` keys; and that rerunning an episode of each task with the
same seed reproduces its ``ground_truth.json`` and telemetry exactly. The probe table (task x
robot: n, successes, failure-mode histogram) is printed (``pytest -s``). Run under the heavy lock
(560 episodes, about 2-3 minutes with 4 workers)::

    uv run --no-sync python scripts/heavy_lock.py --label p6-a3 -- env OMP_NUM_THREADS=1 \\
        ROBOSEARCH_WORKERS=4 uv run --no-sync pytest -q -s -p no:cacheprovider \\
        tests/sim_smoke/test_scenario_outcomes.py
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest

from robosearch.schemas.episode import EpisodeRecord, FailureMode
from robosearch.settings import Settings, settings_override
from robosearch.sim.pass1_physics import Pass1Config, episode_jobs, run_episode, run_pass1
from robosearch.sim.scenario import SCENARIO_TASK_TYPES
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry

pytestmark = [pytest.mark.sim, pytest.mark.timeout(1500)]  # the probe fixture runs 560 episodes

ROBOTS: Final[tuple[str, ...]] = ("franka_panda", "ur5e_2f85")
PER_TASK: Final[int] = 80  # 40 per robot
RUN_SEED: Final[int] = 6301
RATE_BOUNDS: Final[tuple[float, float]] = (0.10, 0.90)  # G6-1
MAX_DIVERGENCE_SHARE: Final[float] = 0.01  # G6-1
D4_EVERY: Final[frozenset[str]] = frozenset(
    {"scenario_config_sha256", "controller_style", "n_distractors", "n_obstacles", "place_target"}
)


@dataclass(frozen=True)
class Probe:
    config: Pass1Config
    settings: Settings
    paths: LakePaths
    records: tuple[EpisodeRecord, ...]


def _config() -> Pass1Config:
    mix = [
        {"spec": f"configs/sim/scenarios/{task}.yaml", "n_episodes": PER_TASK}
        for task in SCENARIO_TASK_TYPES
    ]
    return Pass1Config.model_validate(
        {
            "description": "P6-A3 scenario outcome probe",
            "robot_models": list(ROBOTS),
            "scenario_mix": mix,
            "n_episodes": PER_TASK * len(SCENARIO_TASK_TYPES),
            "run_seed": RUN_SEED,
            "shard_size": 4,
            "catalog_batch_size": 64,
        }
    )


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Probe]:
    data_dir = tmp_path_factory.mktemp("scenario_probe")
    config = _config()
    with settings_override(data_dir=data_dir) as settings:
        summary = run_pass1(config, run_id="p6-a3-probe")
        assert summary.failed_shards == []
        paths = LakePaths.from_settings(settings)
        records = tuple(Catalog(paths).query_episodes())
        yield Probe(config, settings, paths, records)


def _table(records: tuple[EpisodeRecord, ...]) -> dict[tuple[str, str], Counter[str]]:
    table: dict[tuple[str, str], Counter[str]] = {}
    for rec in records:
        table.setdefault((rec.task_type, rec.robot_model), Counter())[rec.failure_mode.value] += 1
    return table


def test_probe_table(probe: Probe) -> None:
    table = _table(probe.records)
    lines = [f"{'task_type':32s} {'robot':13s} {'n':>3s} {'succ':>4s}  failure modes"]
    for (task, robot), modes in sorted(table.items()):
        n = sum(modes.values())
        fails = {k: v for k, v in sorted(modes.items()) if k != FailureMode.none.value}
        lines.append(f"{task:32s} {robot:13s} {n:3d} {modes[FailureMode.none.value]:4d}  {fails}")
    print("\n" + "\n".join(lines))
    assert len(probe.records) == PER_TASK * len(SCENARIO_TASK_TYPES)
    assert {t for t, _ in table} == set(SCENARIO_TASK_TYPES)


@pytest.mark.parametrize("task", SCENARIO_TASK_TYPES)
def test_each_task_has_a_success_and_a_failure_per_robot(probe: Probe, task: str) -> None:
    table = _table(probe.records)
    for robot in ROBOTS:
        modes = table[(task, robot)]
        n = sum(modes.values())
        successes = modes[FailureMode.none.value]
        assert successes >= 1, (task, robot, dict(modes))
        assert n - successes >= 1, (task, robot, dict(modes))


@pytest.mark.parametrize("task", SCENARIO_TASK_TYPES)
def test_success_rate_and_divergence_share_per_task_type(probe: Probe, task: str) -> None:
    mine = [r for r in probe.records if r.task_type == task]
    assert len(mine) == PER_TASK
    rate = sum(r.task_success for r in mine) / len(mine)
    assert RATE_BOUNDS[0] <= rate <= RATE_BOUNDS[1], (task, rate)
    diverged = sum(r.failure_mode is FailureMode.divergence for r in mine)
    assert diverged / len(mine) <= MAX_DIVERGENCE_SHARE, (task, diverged)


def test_failure_modes_and_recorded_keys_follow_the_adr(probe: Probe) -> None:
    for rec in probe.records:
        params = rec.controller_params
        assert set(params) >= D4_EVERY, rec.episode_id
        assert params["controller_id"] == f"scripted_ik_{rec.task_type}_{rec.robot_model}_v1"
        assert rec.task_success == (rec.failure_mode is FailureMode.none)
        if rec.task_type == "push_slide":
            assert rec.failure_mode is not FailureMode.slip  # no grasp, no slip (D-2)
        if rec.task_type == "stack":
            assert params["target_object"] in ("box", "cylinder")
        if rec.task_type in ("bin_place", "shelf_place", "stack"):
            assert isinstance(params["place_height_m"], float)
        else:
            assert "place_height_m" not in params
        if rec.task_type == "cluttered_pick":
            assert isinstance(params["n_distractors"], int) and params["n_distractors"] >= 2
            assert isinstance(params["n_obstacles"], int) and params["n_obstacles"] >= 1


def test_rerunning_an_episode_of_each_task_reproduces_it(probe: Probe, tmp_path: Path) -> None:
    jobs = episode_jobs(probe.config)
    rerun = LakePaths.from_settings(
        Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]
    )
    firsts = [jobs[i * PER_TASK] for i in range(len(SCENARIO_TASK_TYPES))]
    for job in firsts:
        run_episode(job, probe.config, rerun, run_id="p6-a3-probe")
        original = read_bytes(probe.paths.ground_truth(job.episode_id))
        again = read_bytes(rerun.ground_truth(job.episode_id))
        assert again == original, job.params["task_type"]
        truth: dict[str, Any] = json.loads(original)
        assert "scenario" in truth
        with (
            open_telemetry(probe.paths.telemetry_zarr(job.episode_id)) as a,
            open_telemetry(rerun.telemetry_zarr(job.episode_id)) as b,
        ):
            for name in ("qpos", "qvel", "ctrl", "canonical", "contact_summary"):
                assert np.array_equal(a.read_array(name), b.read_array(name)), name
