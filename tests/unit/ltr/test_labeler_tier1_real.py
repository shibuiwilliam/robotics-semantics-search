"""Tier 1 labeler on the real local ``bench-small`` lake (read only; skipped when absent)."""

from __future__ import annotations

import numpy as np
import pytest

import robosearch.ltr.labeler as facade
from robosearch.ltr.labeler import (
    LabelDataError,
    SegmentTable,
    episode_of_segment_id,
    episode_split,
    load_corpus_table,
    run_tier1,
)
from robosearch.schemas.ltr import RankingProfile
from robosearch.settings import Settings
from robosearch.storage.lake_paths import LakePaths

CORPUS = "bench-small"


@pytest.fixture(scope="module")
def table() -> SegmentTable:
    lake = LakePaths.from_settings(Settings())
    try:
        return load_corpus_table(lake, CORPUS)
    except (LabelDataError, OSError, ValueError) as exc:
        pytest.skip(f"no annotated {CORPUS} lake available: {exc}")


def test_facade_exports_exist() -> None:
    missing = [n for n in facade.__all__ if not hasattr(facade, n)]
    assert not missing


def test_bench_small_labels_are_large_deterministic_and_split_pure(table: SegmentTable) -> None:
    a = run_tier1(table, seed=42)
    b = run_tier1(table, seed=42)
    assert np.array_equal(a.qrels.segment_ids, b.qrels.segment_ids)
    assert np.array_equal(a.qrels.grades, b.qrels.grades)
    assert a.report is not None and b.report is not None
    assert a.report.to_json() == b.report.to_json()
    stats = a.qrels.stats
    assert sum(s.pairs for s in stats.values()) >= 50_000
    for p in RankingProfile:
        assert stats[p.value].n_queries > 0 and stats[p.value].positives > 0
    by_id = {q.query_id: q for q in a.queries}
    cfg_folds, cfg_seed = a.qrels.n_folds, a.qrels.fold_seed
    for qid, ep in zip(a.qrels.query_ids[::97], a.qrels.episode_ids[::97], strict=True):
        q = by_id[str(qid)]
        assert str(ep) != q.seed_episode_id
        assert episode_split(str(ep), cfg_folds, cfg_seed) == q.split
    for sid, ep in zip(a.qrels.segment_ids[::97], a.qrels.episode_ids[::97], strict=True):
        assert episode_of_segment_id(str(sid)) == str(ep)
    # a different seed gives different queries
    c = run_tier1(table, seed=43, with_leakage=False)
    assert {q.query_id for q in c.queries} != {q.query_id for q in a.queries}
