"""Training-frame collection on the REAL bench-medium index and lake (P3-16; writes only to tmp).

A 12-query pilot (3 per profile, the first by ordinal of the Tier 1 qrels) goes through the real
search stack (router, three query-side embedders, the 44k-segment index, the DTW hook with a
prewarmed episode cache) with the LTR reranker in log-only mode; the logged features are joined with
the Tier 1 grades and verified: parity replay of >= 500 logged rows within 1e-6 against the stored
documents, no seed-episode / foreign-split candidate, ``assert_no_episode_leak``. A second run with
the same run id resumes (nothing is searched again) and yields identical training sets.

Needs the weights of the query-side embedders and opens ``data/index/bench-medium`` with its
EXCLUSIVE writer lock, so it is a ``models`` test and runs only under the machine-wide heavy lock
(which waits for other heavy jobs instead of skipping)::

    ROBOSEARCH_WORKERS=2 HF_HUB_OFFLINE=1 uv run --no-sync python scripts/heavy_lock.py \\
        --timeout 1800 --label p3-16-collect-test -- \\
        uv run --no-sync pytest -m "models and integration" -s \\
        tests/integration/test_collect_real.py

Skipped only when ``data/index/bench-medium`` or the lake is absent. The Tier 1 qrels are read from
``data/labels/tier1/bench-medium`` when present (read only), else generated into a temp directory.
Logs, frames and qrels of the test live under ``tmp_path``; nothing under ``data/`` is written.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from robosearch.ltr._collect.tier1 import Tier1Dir, ensure_tier1
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr._labels.tier1_qrels import MANIFEST_FILE, read_tier1_qrels
from robosearch.ltr._labels.tier1_table import load_corpus_table
from robosearch.ltr.collect import CollectResult, collect_frames, load_collect_config, load_frames
from robosearch.schemas import RankingProfile
from robosearch.settings import Settings
from robosearch.storage.lake_paths import LakePaths

DATA = Path(__file__).resolve().parents[2] / "data"
INDEX = DATA / "index" / "bench-medium"
CORPUS = "bench-medium"
PER_PROFILE_PILOT = 3

pytestmark = [
    pytest.mark.integration,
    pytest.mark.models,
    pytest.mark.timeout(3600),
    pytest.mark.skipif(
        not (INDEX / "index_manifest.json").is_file() or not (DATA / "lake" / "episodes").is_dir(),
        reason="data/index/bench-medium or data/lake is absent",
    ),
]


def _tier1(tmp_path: Path, settings: Settings) -> Tier1Dir:
    root = DATA / "labels" / "tier1" / CORPUS
    existing = sorted(root.glob("*/" + MANIFEST_FILE)) if root.is_dir() else []
    if existing:
        location = existing[-1].parent
        blob = existing[-1].read_bytes()
        return Tier1Dir(
            qrels=read_tier1_qrels(str(location)),
            version=location.name,
            location=location,
            manifest=json.loads(blob),
            manifest_sha256=hashlib.sha256(blob).hexdigest(),
            created=False,
        )
    t1 = load_tier1_config()
    table = load_corpus_table(
        LakePaths.from_settings(settings), CORPUS, phase_min_overlap_frac=t1.phase_min_overlap_frac
    )
    return ensure_tier1(
        table,
        tmp_path / "labels",
        seed=42,
        cfg=t1,
        per_profile={p: 20 for p in RankingProfile},
        with_leakage=False,
    )


@pytest.fixture(scope="module")
def pilot(tmp_path_factory: pytest.TempPathFactory) -> tuple[CollectResult, Path, Path, Tier1Dir]:
    tmp = tmp_path_factory.mktemp("collect-real")
    settings = Settings(data_dir=DATA, workers=2)
    tier1 = _tier1(tmp, settings)
    cfg = load_collect_config()
    result = collect_frames(
        cfg=cfg,
        settings=settings,
        run_id="real-pilot",
        limit_per_profile=PER_PROFILE_PILOT,
        tier1=tier1,
        episode_ids=_episodes(tier1),
        frames_root=tmp / "frames",
        logs_root=tmp / "logs",
    )
    return result, tmp, DATA, tier1


def _episodes(tier1: Tier1Dir) -> list[str]:
    import numpy as np

    return sorted({str(e) for e in np.unique(tier1.qrels.episode_ids)})[:300]


def test_real_pilot_collects_logs_joins_and_verifies(
    pilot: tuple[CollectResult, Path, Path, Tier1Dir],
) -> None:
    result, _, _, tier1 = pilot
    v = result.verify
    assert v.ok, v.problems
    assert v.replay_rows >= 500
    assert v.max_deviation <= 1e-6
    m = result.manifest
    assert m["collect"]["error"] == 0
    assert m["queries"]["selected"] == 4 * PER_PROFILE_PILOT
    recall = m["recall_settings"]
    assert all(r["recall_k"] == 200 and r["fuse_top_n"] == 300 for r in recall.values())
    for profile in RankingProfile:
        entry = m["profiles"][profile.value]
        assert entry["rows"] > 0, profile
        assert entry["dropped_seed"] >= 0 and entry["dropped_foreign"] > 0
        # all fused candidates were logged (<= fuse_top_n per query) and every one is accounted for
        assert (
            entry["logged_rows"] == entry["rows"] + entry["dropped_seed"] + entry["dropped_foreign"]
        )
        assert entry["logged_rows"] <= 300 * entry["queries"]
    assert m["qrels"]["version"] == tier1.version
    sets, _ = load_frames(result.frames_dir)
    assert set(sets) == set(RankingProfile)
    # routes: text kinds through the router, structured plans for events / parameters
    routes = m["queries"]["routes"]
    assert routes.get("text", 0) >= 2 * PER_PROFILE_PILOT and routes.get("structured", 0) >= 1


def test_real_rerun_resumes_without_searching_again(
    pilot: tuple[CollectResult, Path, Path, Tier1Dir],
) -> None:
    first, tmp, _, tier1 = pilot
    again = collect_frames(
        cfg=load_collect_config(),
        settings=Settings(data_dir=DATA, workers=2),
        run_id="real-pilot",
        limit_per_profile=PER_PROFILE_PILOT,
        tier1=tier1,
        episode_ids=(),
        frames_root=tmp / "frames",
        logs_root=tmp / "logs",
    )
    assert again.report.n_run == 0 and again.report.n_resumed == 4 * PER_PROFILE_PILOT
    a, _ = load_frames(first.frames_dir)
    b, _ = load_frames(again.frames_dir)
    assert {p: t.fingerprint() for p, t in a.items()} == {p: t.fingerprint() for p, t in b.items()}
