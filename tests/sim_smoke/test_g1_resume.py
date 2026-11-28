"""G1 bullet 8: idempotence and resumability of Pass 1 and Pass 2.

CLAUDE.md 2.1: "Every long stage is idempotent and resumable per episode (manifest of completed
shards under the run dir)"; section 8: stages are idempotent. Observable from outside: a rerun
of a finished stage changes no file, and an interrupted run resumes without redoing finished
shards and ends identical to an uninterrupted run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.sim.pass1_physics import Pass1Config, Pass1Progress, run_pass1
from robosearch.sim.pass2_render import load_pass2_config, run_pass2
from robosearch.storage.catalog import Catalog
from tests.sim_smoke._g1_corpus import (
    ROBOTS,
    TASKS,
    Corpus,
    local_path,
    pipeline_env,
    read_arrays,
    run_pass1_into,
    tree_digest,
)
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim

N = 6


def _config() -> Pass1Config:
    return Pass1Config(
        description="G1 resume",
        robot_models=ROBOTS,
        task_types=TASKS,
        n_episodes=N,
        run_seed=99,
        shard_size=2,
        catalog_batch_size=2,
        workers=0,
    )


def test_rerun_of_a_finished_pass1_run_changes_nothing(tmp_path: Path) -> None:
    run = run_pass1_into(_config(), tmp_path / "data", "g1resume", workers=0)
    assert len(run.episodes) == N and run.summary.failed_shards == []
    before = tree_digest(tmp_path / "data")
    assert before, "run wrote no files"
    with pipeline_env(tmp_path / "data", workers=0) as st:
        again = run_pass1(_config(), run_id="g1resume", settings=st)
    after = tree_digest(tmp_path / "data")
    assert after == before, (
        "rerun modified the data dir: "
        f"added={sorted(set(after) - set(before))[:5]} "
        f"removed={sorted(set(before) - set(after))[:5]} "
        f"changed={[k for k in before if k in after and before[k] != after[k]][:5]}"
    )
    assert again.episodes_done == N
    assert again.failed_shards == []
    assert again.shards_done == again.shards_total == N // 2


def test_latest_run_id_resumes_the_same_run(tmp_path: Path) -> None:
    run = run_pass1_into(_config(), tmp_path / "data", "g1latest", workers=0)
    before = tree_digest(tmp_path / "data")
    with pipeline_env(tmp_path / "data", workers=0) as st:
        again = run_pass1(_config(), run_id="latest", settings=st)
    assert again.run_id == run.run_id
    assert tree_digest(tmp_path / "data") == before


def test_interrupted_run_resumes_without_redoing_finished_shards(tmp_path: Path) -> None:
    class Stop(RuntimeError):
        pass

    seen: list[int] = []

    def stop_after_first_shard(_progress: Pass1Progress) -> None:
        seen.append(1)
        raise Stop

    data = tmp_path / "interrupted"
    with pipeline_env(data, workers=0) as st:
        with pytest.raises(Stop):
            run_pass1(_config(), run_id="g1int", settings=st, progress=stop_after_first_shard)
        from robosearch.storage.lake_paths import LakePaths

        paths = LakePaths.from_settings(st)
        partial = Catalog(paths).query_episodes(run_id="g1int")
        assert 0 < len(partial) < N, f"expected a partial catalog, got {len(partial)} rows"
        first_done = tree_digest(data / "lake" / "episodes")

        resumed = run_pass1(_config(), run_id="g1int", settings=st)
    assert resumed.episodes_done == N and resumed.failed_shards == []
    final = Catalog(paths).query_episodes(run_id="g1int")
    assert len(final) == N

    after = tree_digest(data / "lake" / "episodes")
    for rel, digest in first_done.items():
        assert after.get(rel) == digest, f"finished shard file was touched on resume: {rel}"

    # The resumed run equals an uninterrupted run of the same config + seed.
    straight = run_pass1_into(_config(), tmp_path / "straight", "g1int", workers=0)
    assert [e.episode_id for e in final] == [e.episode_id for e in straight.episodes]
    for e in final:
        qa = read_arrays(paths, e.episode_id, ("qpos",))["qpos"].astype(np.float64)
        qb = read_arrays(straight.paths, e.episode_id, ("qpos",))["qpos"].astype(np.float64)
        assert qa.shape == qb.shape
        assert float(np.max(np.abs(qa - qb))) <= 1e-6, e.episode_id


def test_pass2_skips_already_rendered_episodes(g1_corpus: Corpus) -> None:
    ids = g1_corpus.pass2_ids
    assert len(ids) == 4 and set(g1_corpus.rendered_ids) == set(ids), (
        f"corpus was not rendered; Pass 2 failures: {g1_corpus.pass2.failed}"
    )
    videos = [
        local_path(g1_corpus.paths.video(eid, cam, kind))
        for eid in ids
        for cam in ("wrist_cam", "third_person_cam")
        for kind in ("rgb", "depth", "seg")
    ]
    before = {p: tree_digest(p) if p.is_dir() else p.stat().st_mtime_ns for p in videos}
    with pipeline_env(g1_corpus.data_dir, workers=2) as st:
        again = run_pass2(
            load_pass2_config(), run_id=g1_corpus.run_id, settings=st, episode_ids=list(ids)
        )
    assert again.rendered == (), f"re-rendered {again.rendered}"
    assert again.skipped_rendered == len(ids)
    assert again.failed == {}
    after = {p: tree_digest(p) if p.is_dir() else p.stat().st_mtime_ns for p in videos}
    assert after == before, "Pass 2 rewrote artifacts of already rendered episodes"
    assert set(g1_corpus.rendered_ids) == set(ids)
