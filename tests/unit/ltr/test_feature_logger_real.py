"""Replay on payloads read from the REAL bench-small index (read-only; skipped if absent)."""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr.feature_logger import (
    FeatureLogger,
    FeatureLoggerConfig,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.ltr.features import compute_features
from robosearch.schemas import (
    CandidatePayload,
    EventQuery,
    FeatureLog,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    SegmentDocument,
    feature_spec_hash,
)
from robosearch.search.ranker import QueryContext

from .test_feature_logger_support import T0

pytestmark = pytest.mark.integration

_INDEX = Path(__file__).resolve().parents[3] / "data" / "index" / "bench-small-v2"
_VECTORS = {
    "text_emb": "v_text_emb",
    "video_emb_wrist": "v_video_emb_wrist",
    "video_emb_third_person": "v_video_emb_third_person",
    "motion_sensor_emb_canonical": "v_motion_sensor_emb_canonical",
    "motion_sensor_emb_robot": "v_motion_sensor_emb_robot",
}


def _documents(n: int = 80) -> list[SegmentDocument]:
    duckdb = pytest.importorskip("duckdb")
    db = _INDEX / "docs.duckdb"
    if not db.exists():
        pytest.skip(f"real index not built: {db.name}")
    try:
        con = duckdb.connect(str(db), read_only=True)
    except Exception as exc:  # locked by a writer
        pytest.skip(f"index database not readable right now: {exc}")
    try:
        cols = ", ".join(["doc_z", *_VECTORS.values()])
        rendered = con.execute(
            f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NOT NULL "
            f"ORDER BY ordinal LIMIT {n // 2}"
        ).fetchall()
        plain = con.execute(
            f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NULL "
            f"ORDER BY ordinal LIMIT {n // 2}"
        ).fetchall()
    finally:
        con.close()
    docs: list[SegmentDocument] = []
    for row in [*rendered, *plain]:
        data: dict[str, Any] = json.loads(zlib.decompress(row[0]))
        data["vectors"] = {
            field: None if blob is None else np.frombuffer(blob, dtype=np.float16).tolist()
            for field, blob in zip(_VECTORS, row[1:], strict=True)
        }
        docs.append(SegmentDocument.model_validate(data))
    if len(docs) < 4:
        pytest.skip("index holds too few documents")
    return docs


def test_real_lake_payloads_replay_within_1e6(tmp_path: Path) -> None:
    docs = _documents()
    anchor = next(d for d in docs if d.vectors.video_emb_wrist and d.vectors.video_emb_third_person)
    v = anchor.vectors
    assert v.video_emb_wrist is not None and v.video_emb_third_person is not None
    vectors = {
        QueryVectorKey.text_to_text_emb: np.asarray(v.text_emb, dtype=np.float32),
        QueryVectorKey.text_to_video_wrist: np.asarray(v.video_emb_wrist, dtype=np.float32),
        QueryVectorKey.text_to_video_third: np.asarray(v.video_emb_third_person, dtype=np.float32),
        QueryVectorKey.motion_to_canonical: np.asarray(
            v.motion_sensor_emb_canonical, dtype=np.float32
        ),
    }
    plan = ParsedSearchPlan(
        event_query=EventQuery(tokens=(PhysicsEventType.CONTACT_START,), max_gap=2)
    )
    ctx = QueryContext(
        query_id="real-1",
        plan=plan,
        query_vectors=vectors,
        param_targets={
            "object_mass_kg": anchor.params.object_mass_kg,
            "robot_model": anchor.params.robot_model,
        },
    )
    record = ctx.to_log_record(
        timestamp=T0,
        manifest_feature_spec_hash=feature_spec_hash(),
        model_version="real-v0",
        query_vectors_ref=FeatureLogger.ref_for("real-1"),
    )
    payloads = [
        CandidatePayload(
            segment=d,
            channel_scores={"bm25f": 1.0},
            channel_ranks={"bm25f": i + 1},
            channel_components={"bm25f": {"caption": 1.0 + i % 3, "entities": 0.5}},
            rrf_score=1.0 / (60 + i + 1),
        )
        for i, d in enumerate(docs)
    ]
    logs = [
        FeatureLog(
            query_id="real-1",
            ranking_profile=plan.ranking_profile,
            candidate_id=p.segment_id,
            features=compute_features(ctx, p),
            rank_pre_postprocess=i + 1,
            rank_displayed=i + 1,
            candidate=p.inputs(),
            timestamp=T0,
        )
        for i, p in enumerate(payloads)
    ]
    with FeatureLogger(tmp_path, FeatureLoggerConfig(flush_interval_sec=3600.0)) as lg:
        assert lg.log_query(record, vectors) and lg.log_candidates(logs)
    by_id = {p.segment_id: p.segment for p in payloads}
    deviation = replay_features(
        read_query_log(tmp_path), read_feature_logs(tmp_path), by_id.__getitem__, log_root=tmp_path
    )
    assert max(deviation.values()) <= 1e-6
    assert any(log.features["has_video_emb"] == 1.0 for log in logs)
    assert any(log.features["has_video_emb"] == 0.0 for log in logs)
