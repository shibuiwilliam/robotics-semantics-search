"""Features over payloads read from the REAL bench-small index (read-only; skipped if absent).

The index directory is opened with a plain read-only DuckDB connection, never through
`LocalIndexBackendFactory` (which takes the exclusive writer lock). Nothing is written.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr.features import compute_feature_matrix, compute_features
from robosearch.schemas import (
    CandidatePayload,
    EventQuery,
    PhysicsEventType,
    QueryVectorKey,
    SegmentDocument,
    feature_names,
    validate_feature_dict,
)
from robosearch.search.ranker import QueryContext

pytestmark = pytest.mark.integration

_INDEX = Path(__file__).resolve().parents[3] / "data" / "index" / "bench-small-v2"
_VECTOR_COLUMNS = {
    "text_emb": "v_text_emb",
    "video_emb_wrist": "v_video_emb_wrist",
    "video_emb_third_person": "v_video_emb_third_person",
    "motion_sensor_emb_canonical": "v_motion_sensor_emb_canonical",
    "motion_sensor_emb_robot": "v_motion_sensor_emb_robot",
}
_N_ROWS = 60


def _load_documents() -> list[SegmentDocument]:
    duckdb = pytest.importorskip("duckdb")
    db = _INDEX / "docs.duckdb"
    if not db.exists():
        pytest.skip(f"real index not built: {db}")
    try:
        con = duckdb.connect(str(db), read_only=True)
    except Exception as exc:  # locked by a writer / unreadable
        pytest.skip(f"index database not readable right now: {exc}")
    try:
        cols = ", ".join(["doc_z", *_VECTOR_COLUMNS.values()])
        # rendered rows first (so both wrist+third are exercised), then unrendered ones
        rendered = con.execute(
            f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NOT NULL "
            f"ORDER BY ordinal LIMIT {_N_ROWS // 2}"
        ).fetchall()
        plain = con.execute(
            f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NULL "
            f"ORDER BY ordinal LIMIT {_N_ROWS // 2}"
        ).fetchall()
    finally:
        con.close()
    docs: list[SegmentDocument] = []
    for row in [*rendered, *plain]:
        data: dict[str, Any] = json.loads(zlib.decompress(row[0]))
        vectors: dict[str, list[float] | None] = {}
        for (field, _), blob in zip(_VECTOR_COLUMNS.items(), row[1:], strict=True):
            vectors[field] = (
                None if blob is None else np.frombuffer(blob, dtype=np.float16).tolist()
            )
        data["vectors"] = vectors
        docs.append(SegmentDocument.model_validate(data))
    if len(docs) < 4:
        pytest.skip("index holds too few documents")
    return docs


def _f16_f64(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).astype(np.float64)


def _cos_ref(q: np.ndarray, d: list[float]) -> float:
    dv = _f16_f64(d)
    qv = q.astype(np.float64)
    denom = float(np.linalg.norm(dv) * np.linalg.norm(qv))
    return 0.0 if denom == 0.0 else float(dv @ qv / denom)


def test_real_index_payloads_validate_and_cosines_match_numpy() -> None:
    docs = _load_documents()
    anchor = next(d for d in docs if d.vectors.video_emb_wrist and d.vectors.video_emb_third_person)
    v = anchor.vectors
    assert v.video_emb_wrist is not None and v.video_emb_third_person is not None
    qvecs: dict[QueryVectorKey, np.ndarray] = {
        QueryVectorKey.text_to_text_emb: np.asarray(v.text_emb, dtype=np.float32),
        QueryVectorKey.text_to_video_wrist: np.asarray(v.video_emb_wrist, dtype=np.float32),
        QueryVectorKey.text_to_video_third: np.asarray(v.video_emb_third_person, dtype=np.float32),
        QueryVectorKey.example_video_to_video_wrist: np.asarray(
            v.video_emb_wrist, dtype=np.float32
        ),
        QueryVectorKey.motion_to_canonical: np.asarray(
            v.motion_sensor_emb_canonical, dtype=np.float32
        ),
    }
    from robosearch.schemas import ParsedSearchPlan

    plan = ParsedSearchPlan(
        event_query=EventQuery(tokens=(PhysicsEventType.CONTACT_START,), max_gap=2)
    )
    ctx = QueryContext(
        query_id="real-1",
        plan=plan,
        query_vectors=qvecs,
        param_targets={
            "object_mass_kg": anchor.params.object_mass_kg,
            "robot_model": anchor.params.robot_model,
        },
    )
    cands = [
        CandidatePayload(
            segment=d,
            channel_scores={"bm25f": 1.0},
            channel_ranks={"bm25f": i + 1},
            channel_components={"bm25f": {"caption": 1.0, "entities": 0.5}},
            rrf_score=1.0 / (60 + i + 1),
        )
        for i, d in enumerate(docs)
    ]
    n_video = n_plain = 0
    for cand in cands:
        out = compute_features(ctx, cand)
        validate_feature_dict(out)
        dv = cand.segment.vectors
        assert (
            abs(
                out["cos_text_caption"]
                - _cos_ref(qvecs[QueryVectorKey.text_to_text_emb], dv.text_emb)
            )
            <= 1e-6
        )
        assert (
            abs(
                out["cos_motion_canonical"]
                - _cos_ref(
                    qvecs[QueryVectorKey.motion_to_canonical], dv.motion_sensor_emb_canonical
                )
            )
            <= 1e-6
        )
        if dv.video_emb_wrist is not None:
            n_video += 1
            ref = _cos_ref(qvecs[QueryVectorKey.text_to_video_wrist], dv.video_emb_wrist)
            assert abs(out["cos_text_video_wrist"] - ref) <= 1e-6
            ref_ex = _cos_ref(
                qvecs[QueryVectorKey.example_video_to_video_wrist], dv.video_emb_wrist
            )
            assert abs(out["cos_video_video_wrist"] - ref_ex) <= 1e-6
        else:
            n_plain += 1
            assert out["has_video_emb"] == 0.0
            assert out["cos_text_video_wrist"] == 0.0
            assert out["cross_modal_gap_text_video_vs_motion"] == 0.0
        if dv.video_emb_third_person is not None:
            ref3 = _cos_ref(qvecs[QueryVectorKey.text_to_video_third], dv.video_emb_third_person)
            assert abs(out["cos_text_video_third"] - ref3) <= 1e-6
    assert n_video > 0 and n_plain > 0
    # the anchor against itself is the identity (up to float16/32 rounding)
    anchor_out = compute_features(
        ctx, cands[next(i for i, c in enumerate(cands) if c.segment is anchor)]
    )
    assert anchor_out["cos_text_caption"] == pytest.approx(1.0, abs=1e-6)
    assert anchor_out["cos_text_video_third"] == pytest.approx(1.0, abs=1e-6)
    assert anchor_out["robot_model_exact"] == 1.0
    assert anchor_out["delta_mass_abs"] == 0.0
    names, matrix = compute_feature_matrix(ctx, cands)
    assert names == feature_names()
    assert matrix.shape == (len(cands), len(names))
    assert np.isfinite(matrix).all()
