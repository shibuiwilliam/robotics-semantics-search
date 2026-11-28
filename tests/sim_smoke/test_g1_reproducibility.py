"""G1 bullet 5: the same `(mjcf + assets hash, seed)` reproduces `qpos` within 1e-6.

CLAUDE.md 1.3 Reproducibility: re-running `(mjcf_xml + asset manifest, seed, mujoco_version,
policy/controller id)` reproduces `qpos` within `1e-6` on the same platform. The same config and
seed are run into two different data dirs, once inline in the test process and once in a
separate spawned worker process, so process model and data dir cannot matter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.sim.pass1_physics import Pass1Config
from tests.sim_smoke._g1_corpus import (
    ROBOTS,
    TASKS,
    Run,
    local_path,
    read_arrays,
    run_pass1_into,
    sha256_file,
)

pytestmark = pytest.mark.sim

N = 4


def _config() -> Pass1Config:
    return Pass1Config(
        description="G1 reproducibility",
        robot_models=ROBOTS,
        task_types=TASKS,
        n_episodes=N,
        run_seed=2718,
        shard_size=2,
        catalog_batch_size=4,
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Run, Run]:
    a = run_pass1_into(
        _config().model_copy(update={"workers": 0}),
        tmp_path_factory.mktemp("g1_repro_inline"),
        "g1repro",
        workers=0,
    )
    b = run_pass1_into(
        _config().model_copy(update={"workers": 1}),
        tmp_path_factory.mktemp("g1_repro_spawned"),
        "g1repro",
        workers=1,
    )
    return a, b


def test_both_runs_completed(runs: tuple[Run, Run]) -> None:
    for run in runs:
        assert run.summary.failed_shards == []
        assert len(run.episodes) == N
    assert runs[0].data_dir != runs[1].data_dir


def test_episode_ids_and_identity_hashes_are_identical(runs: tuple[Run, Run]) -> None:
    a, b = runs
    assert [e.episode_id for e in a.episodes] == [e.episode_id for e in b.episodes]
    for ea, eb in zip(a.episodes, b.episodes, strict=True):
        assert ea.mjcf_sha256 == eb.mjcf_sha256
        assert ea.asset_manifest_sha256 == eb.asset_manifest_sha256
        assert ea.menagerie_commit == eb.menagerie_commit
        assert ea.mujoco_version == eb.mujoco_version
        assert ea.platform == eb.platform
        assert ea.random_seed == eb.random_seed
        assert ea.controller_id == eb.controller_id
        assert ea.controller_params == eb.controller_params
        for field in (
            "robot_model",
            "task_type",
            "object_mass_kg",
            "surface_friction",
            "gravity_mps2",
            "ctrl_mode",
            "lighting_preset",
            "disturbance_force_n",
        ):
            assert getattr(ea, field) == getattr(eb, field), field
        # outcomes are a function of the physics, so they reproduce too
        assert ea.task_success == eb.task_success
        assert ea.failure_mode == eb.failure_mode


def test_stored_model_xml_is_byte_identical_across_runs(runs: tuple[Run, Run]) -> None:
    a, b = runs
    for ea in a.episodes:
        pa = local_path(a.paths.mjcf(ea.episode_id))
        pb = local_path(b.paths.mjcf(ea.episode_id))
        assert sha256_file(pa) == sha256_file(pb), ea.episode_id


def test_qpos_reproduces_within_1e6(runs: tuple[Run, Run]) -> None:
    a, b = runs
    problems: list[str] = []
    for ea in a.episodes:
        eid = ea.episode_id
        xa = read_arrays(a.paths, eid, ("time", "qpos", "qvel", "ctrl"))
        xb = read_arrays(b.paths, eid, ("time", "qpos", "qvel", "ctrl"))
        if xa["qpos"].shape != xb["qpos"].shape:
            problems.append(f"{eid}: qpos shape {xa['qpos'].shape} vs {xb['qpos'].shape}")
            continue
        if not np.array_equal(xa["time"], xb["time"]):
            problems.append(f"{eid}: time differs")
        err = float(np.max(np.abs(xa["qpos"].astype(np.float64) - xb["qpos"].astype(np.float64))))
        if not err <= 1e-6:
            problems.append(f"{eid}: max |qpos diff| = {err}")
    assert not problems, "\n".join(problems)


def test_second_inline_run_in_a_third_data_dir_matches_too(
    runs: tuple[Run, Run], tmp_path: Path
) -> None:
    """A fresh inline re-run (no shared state with the first runs) reproduces episode 0."""
    a, _ = runs
    c = run_pass1_into(
        _config().model_copy(update={"workers": 0}), tmp_path / "c", "g1repro", workers=0
    )
    eid = a.episodes[0].episode_id
    assert c.episodes[0].episode_id == eid
    qa = read_arrays(a.paths, eid, ("qpos",))["qpos"].astype(np.float64)
    qc = read_arrays(c.paths, eid, ("qpos",))["qpos"].astype(np.float64)
    assert qa.shape == qc.shape
    assert float(np.max(np.abs(qa - qc))) <= 1e-6
