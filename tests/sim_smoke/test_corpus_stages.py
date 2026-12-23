"""Staged build of an ER-planned corpus on a REAL GL context and real workers (marker ``sim``).

Three ``bin_place`` slots: Pass 0 renders their t = 0 frames in a spawned worker, mock plan records
(accepted, rejected, accepted) are written, then ``build_corpus_stage`` runs Pass 1 (the rejected
slot produces no episode) and Pass 2 (both episodes rendered) and writes the corpus manifest. Run
under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/sim_smoke/test_corpus_stages.py -q -p no:cacheprovider
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.schemas.er import ERPlanRejectReason
from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim.corpus import (
    CorpusError,
    build_corpus_stage,
    corpus_fingerprint,
    load_corpus_config,
)
from robosearch.sim.pass0 import run_pass0
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import write_er_plan_record
from robosearch.storage.lake_paths import LakePaths
from tests.unit.sim._er_plan_support import plan_record, true_plan

pytestmark = pytest.mark.sim

NAME = "bench-erplan-smoke"


def _corpus_file(tmp_path: Path) -> Path:
    data: dict[str, Any] = {
        "name": NAME,
        "pass1": {
            "robot_models": ["franka_panda", "ur5e_2f85"],
            "scenario_mix": [
                {"spec": "configs/sim/er_plan/scenarios/bin_place.yaml", "n_episodes": 3}
            ],
            "n_episodes": 3,
            "run_seed": 7101,
            "workers": 0,
            "max_steps": 300,
            "shard_size": 2,
            "er_plan": {},
        },
        "pass2": {
            "selection": {
                "render_fraction": 1.0,
                "min_clean_fraction": 0.0,
                "stability_threshold": 0.9,
                "seed": 0,
            },
            "render": {
                "fps": 30.0,
                "width": 320,
                "height": 240,
                "cameras": ["wrist_cam", "third_person_cam"],
                "shard_episodes": 40,
            },
        },
    }
    path = tmp_path / f"{NAME}.yaml"
    path.write_text(json.dumps(data), encoding="utf-8")  # JSON is YAML
    return path


def test_the_staged_build_of_an_er_planned_corpus_end_to_end(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path / "data", workers=1)  # pyright: ignore[reportCallIssue]
    path = _corpus_file(tmp_path)
    cfg = load_corpus_config(path)
    jobs = episode_jobs(cfg.pass1)
    paths = LakePaths.from_settings(settings)

    # without Pass 0 and plans the stage refuses before it starts any worker
    with pytest.raises(CorpusError, match="plan stage"):
        build_corpus_stage(path, stage="pass1", settings=settings, target_accepted=2)

    batch = run_pass0(cfg.pass1, paths, max_workers=1)
    assert batch.failures == {}
    write_er_plan_record(paths, plan_record(jobs[0], true_plan(jobs[0], cfg.pass1, dx=0.01)))
    write_er_plan_record(
        paths, plan_record(jobs[1], None, reject_reason=ERPlanRejectReason.path_blocked)
    )
    write_er_plan_record(paths, plan_record(jobs[2], true_plan(jobs[2], cfg.pass1)))

    one = build_corpus_stage(path, stage="pass1", settings=settings)
    assert (one.n_candidate_slots, one.n_planned, one.n_rejected, one.n_unvisited) == (3, 2, 1, 0)
    assert one.n_executed == 2 and one.n_no_plan == 1 and one.report is None

    full = build_corpus_stage(path, stage="pass2", settings=settings)
    assert full.n_executed == 2 and full.n_rendered == 2 and full.report is not None
    assert full.report.fingerprint == corpus_fingerprint(NAME, settings)

    catalog = Catalog(paths)
    rows = catalog.query_episodes(run_id=NAME)
    assert sorted(r.episode_id for r in rows) == sorted(jobs[i].episode_id for i in (0, 2))
    assert all(r.rendered and r.controller_id == "er_planned" for r in rows)
    for row in rows:
        episode_dir = local_path_from_uri(paths.episode_dir(row.episode_id))
        names = {p.name for p in episode_dir.iterdir()}
        assert {"telemetry.zarr", "er_frames", "wrist_cam.mp4"} <= names  # derived dir kept
    rejected = local_path_from_uri(paths.episode_dir(jobs[1].episode_id))
    assert not (rejected / "telemetry.zarr").exists()  # no plan, no episode

    # a repeated call returns the stored report and touches nothing
    again = build_corpus_stage(path, stage="all", settings=settings)
    assert again.report == full.report
