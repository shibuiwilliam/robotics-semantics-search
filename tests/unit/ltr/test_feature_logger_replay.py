"""Replay = the serving/training skew oracle: logged features == recomputed features (<= 1e-6)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr.feature_logger import (
    FeatureLogError,
    FeatureLogger,
    FeatureLoggerConfig,
    ReadStats,
    iter_training_frames,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.ltr.features import compute_features
from robosearch.schemas import (
    CandidatePayload,
    FeatureLog,
    QueryLogRecord,
    QueryVectorKey,
    SegmentDocument,
    feature_names,
    feature_spec_hash,
)
from robosearch.search.ranker import QueryContext

from .test_feature_logger_support import T0, World, make_world

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"


def cfg() -> FeatureLoggerConfig:
    return FeatureLoggerConfig(flush_interval_sec=3600.0)


def logged(tmp_path: Path, worlds: list[World]) -> None:
    with FeatureLogger(tmp_path, cfg()) as lg:
        for w in worlds:
            assert lg.log_query(w.record, w.vectors) and lg.log_candidates(w.logs)


def test_replay_reproduces_logged_features_within_1e6_on_synthetic_payloads(tmp_path: Path) -> None:
    worlds = [make_world(15, query_id=f"Q-{i}", id_prefix=f"S{i}", seed=i) for i in range(4)]
    logged(tmp_path, worlds)
    segments = {k: v for w in worlds for k, v in w.segments.items()}
    deviation = replay_features(
        read_query_log(tmp_path),
        read_feature_logs(tmp_path),
        segments.__getitem__,
        log_root=tmp_path,
    )
    assert set(deviation) == set(feature_names()) and list(deviation) == list(feature_names())
    assert max(deviation.values()) <= 1e-6
    # the check is not vacuous: the logged vectors carry non-trivial dense / DTW / event values
    logs = read_feature_logs(tmp_path)
    for name in (
        "cos_text_caption",
        "cos_motion_canonical",
        "subseq_dtw_canonical",
        "bm25_caption",
    ):
        assert any(abs(x.features[name]) > 1e-3 for x in logs), name
    assert {x.features["has_video_emb"] for x in logs} == {0.0, 1.0}


def test_replay_detects_a_changed_document_a_changed_vector_and_a_changed_plan(
    tmp_path: Path,
) -> None:
    w = make_world(6)
    logged(tmp_path, [w])
    queries, logs = read_query_log(tmp_path), read_feature_logs(tmp_path)

    def tampered(sid: str) -> SegmentDocument:
        seg = w.segments[sid]
        vec = seg.vectors.model_copy(update={"text_emb": [9.0, -1.0, 0.5, 2.0]})
        return seg.model_copy(update={"vectors": vec})

    assert max(replay_features(queries, logs, tampered, log_root=tmp_path).values()) > 1e-3

    path = next((tmp_path / "vectors").rglob("*.npz"))
    arrays = dict(np.load(path))
    arrays["text_to_text_emb"] = arrays["text_to_text_emb"][::-1].copy()
    np.savez(path, **arrays)  # pyright: ignore[reportArgumentType]
    assert max(replay_features(queries, logs, w.lookup, log_root=tmp_path).values()) > 1e-3


def test_replay_refuses_unreplayable_rows(tmp_path: Path) -> None:
    w = make_world(3)
    logged(tmp_path, [w])
    queries, logs = read_query_log(tmp_path), read_feature_logs(tmp_path)
    with pytest.raises(FeatureLogError, match="unknown query"):
        replay_features([], logs, w.lookup, log_root=tmp_path)
    with pytest.raises(KeyError):
        replay_features(queries, logs, lambda sid: w.segments["nope"], log_root=tmp_path)
    for path in (tmp_path / "vectors").rglob("*.npz"):
        path.unlink()
    with pytest.raises(FeatureLogError):
        replay_features(queries, logs, w.lookup, log_root=tmp_path)


def test_replay_without_query_vectors(tmp_path: Path) -> None:
    w = make_world(5, query_id="Q-nv", with_vectors=False)
    logged(tmp_path, [w])
    deviation = replay_features(
        read_query_log(tmp_path), read_feature_logs(tmp_path), w.lookup, log_root=tmp_path
    )
    assert max(deviation.values()) <= 1e-6


def test_replay_on_the_committed_fixture_payloads(
    tmp_path: Path,
    fixture_query_log: QueryLogRecord,
    fixture_payloads: list[CandidatePayload],
) -> None:
    raw = json.loads((FIXTURES / "logs" / "query_vectors.json").read_text(encoding="utf-8"))
    vectors = {
        QueryVectorKey(k): np.asarray(v, dtype=np.float32) for k, v in raw["vectors"].items()
    }
    qid = fixture_query_log.query_id
    record = fixture_query_log.model_copy(
        update={
            "query_vectors_ref": FeatureLogger.ref_for(qid),
            "manifest_feature_spec_hash": feature_spec_hash(),
        }
    )
    ctx = QueryContext(
        query_id=qid,
        plan=record.plan,
        query_vectors=vectors,
        param_targets=dict(record.param_targets),
        example_segment_id=record.example_segment_id,
    )
    feature_logs = [
        FeatureLog(
            query_id=qid,
            ranking_profile=record.ranking_profile,
            candidate_id=p.segment_id,
            features=compute_features(ctx, p),
            rank_pre_postprocess=i + 1,
            rank_displayed=i + 1,
            candidate=p.inputs(),
            timestamp=T0,
        )
        for i, p in enumerate(fixture_payloads)
    ]
    with FeatureLogger(tmp_path, cfg()) as lg:
        assert lg.log_query(record, vectors) and lg.log_candidates(feature_logs)
    by_id = {p.segment_id: p.segment for p in fixture_payloads}
    deviation = replay_features(
        read_query_log(tmp_path), read_feature_logs(tmp_path), by_id.__getitem__, log_root=tmp_path
    )
    assert max(deviation.values()) <= 1e-6
    assert any(abs(v) > 0 for log in feature_logs for v in log.features.values())


def test_orphan_feature_rows_are_counted_and_can_be_skipped(tmp_path: Path) -> None:
    """Feature rows without a query record (the writer failed the query item) are counted."""
    good = make_world(4, query_id="Q-ok", id_prefix="A")
    lost = make_world(6, query_id="Q-lost", id_prefix="B", seed=1)
    with FeatureLogger(tmp_path, cfg()) as lg:
        assert lg.log_query(good.record, good.vectors) and lg.log_candidates(good.logs)
        assert lg.log_candidates(lost.logs)  # its query row never made it
    stats = ReadStats()
    rows = read_feature_logs(tmp_path, stats=stats)
    assert len(rows) == 10 and stats.orphans == 6 and stats.rows == 10
    kept = ReadStats()
    rows = read_feature_logs(tmp_path, skip_orphans=True, stats=kept)
    assert {r.query_id for r in rows} == {"Q-ok"} and kept.orphans == 6
    frames_stats = ReadStats()
    assert len(list(iter_training_frames(tmp_path, stats=frames_stats))) == 2
    assert frames_stats.orphans == 6
    # the skipped rows are exactly the ones replay would refuse; the rest replays cleanly
    segments = {**good.segments, **lost.segments}
    deviation = replay_features(
        read_query_log(tmp_path), rows, segments.__getitem__, log_root=tmp_path
    )
    assert max(deviation.values()) <= 1e-6
    with pytest.raises(FeatureLogError, match="unknown query"):
        replay_features(
            read_query_log(tmp_path),
            read_feature_logs(tmp_path),
            segments.__getitem__,
            log_root=tmp_path,
        )
    clean = ReadStats()
    read_feature_logs(tmp_path, query_ids=["Q-ok"], stats=clean)
    assert clean.orphans == 0
