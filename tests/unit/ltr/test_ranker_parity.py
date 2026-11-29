"""Training-serving parity of ``LTRReranker`` (CLAUDE.md 1.3, 4.6; invariant 6; device cpu).

Online = the features and scores ``rerank`` returned. Offline = what the training side sees:
``replay_features`` (recomputes every feature with ``compute_features`` from the PERSISTED query
vectors and the stored documents) and ``score_logged_features`` (the model applied to the logged
feature matrix). The real-index test builds >= 300 candidates from REAL segment documents of the
bench-medium (else bench-small-v2) index, opened read-only; it skips when no index is readable.
"""

from __future__ import annotations

import dataclasses
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr.feature_logger import (
    FeatureLogger,
    iter_training_frames,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.ltr.ranker import LTRReranker, score_logged_features
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    C_CANON,
    CandidatePayload,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RankingProfile,
    SegmentDocument,
    TsMatch,
    feature_names,
)
from robosearch.search.ranker import QueryContext

from .test_ranker_support import PROFILE, logger_for, make_query, trained_model

CFG: dict[str, object] = {"reaper_interval_sec": 0.0}
FORCE = "total_normal_force_n"
_ROOT = Path(__file__).resolve().parents[3] / "data" / "index"
_VECTORS = {
    "text_emb": "v_text_emb",
    "video_emb_wrist": "v_video_emb_wrist",
    "video_emb_third_person": "v_video_emb_third_person",
    "motion_sensor_emb_canonical": "v_motion_sensor_emb_canonical",
    "motion_sensor_emb_robot": "v_motion_sensor_emb_robot",
}
_LOGGER_MODEL_TOL = 1e-6
_SCORE_TOL = 1e-9


def _check_parity(
    tmp_path: Path,
    model: TrainedModel,
    ctx: QueryContext,
    payloads: list[CandidatePayload],
    documents: dict[str, SegmentDocument],
) -> tuple[float, float, int]:
    """Serve, log, close, then recompute offline; returns (max feature gap, max score gap, n)."""
    logger: FeatureLogger = logger_for(tmp_path)
    reranker = LTRReranker({PROFILE: model}, logger, CFG)
    ranked = reranker.rerank(ctx, payloads)
    displayed = [r.candidate_id for r in ranked][: len(ranked) // 3]
    reranker.finalize(ctx, displayed)
    reranker.close()
    logger.close()
    assert logger.stats.dropped == 0 and logger.stats.errors == 0

    queries = read_query_log(tmp_path)
    logs = read_feature_logs(tmp_path)
    assert len(logs) == len(payloads)
    deviation = replay_features(queries, logs, documents.__getitem__, log_root=tmp_path)
    assert set(deviation) == set(feature_names())
    feature_gap = max(deviation.values())

    frames = list(iter_training_frames(tmp_path))
    assert len(frames) == 1
    offline = score_logged_features(model, frames)[ctx.query_id]
    frame = frames[0]
    online = {r.candidate_id: r.score for r in ranked}
    online_vec = np.asarray([online[c] for c in frame.candidate_ids], dtype=np.float64)
    assert offline.shape == online_vec.shape
    score_gap = float(np.max(np.abs(offline - online_vec)))
    # the logged candidate order IS the served order (rank_pre_postprocess)
    assert list(frame.candidate_ids) == [r.candidate_id for r in ranked]
    assert frame.rank_pre_postprocess.tolist() == list(range(1, len(ranked) + 1))
    shown = {c: int(r) for c, r in zip(frame.candidate_ids, frame.rank_displayed, strict=True)}
    assert [shown[c] for c in displayed] == list(range(1, len(displayed) + 1))
    return feature_gap, score_gap, len(logs)


def test_parity_on_synthetic_payloads(tmp_path: Path) -> None:
    ctx, payloads, world = make_query(320, query_id="Q-par", seed=11)
    feature_gap, score_gap, n = _check_parity(
        tmp_path, trained_model(), ctx, payloads, world.segments
    )
    print(f"\nsynthetic parity: n={n} max|feature gap|={feature_gap:.3e} score={score_gap:.3e}")
    assert n == 320 and feature_gap <= _LOGGER_MODEL_TOL and score_gap <= _SCORE_TOL


def test_score_logged_features_rejects_a_foreign_feature_layout(tmp_path: Path) -> None:
    ctx, payloads, _ = make_query(8, query_id="Q-lay")
    logger = logger_for(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    reranker.rerank(ctx, payloads)
    reranker.close()
    logger.close()
    (frame,) = iter_training_frames(tmp_path)
    names = frame.feature_names
    swapped = dataclasses.replace(frame, feature_names=(names[1], names[0], *names[2:]))
    with pytest.raises(ValueError, match="feature"):
        score_logged_features(trained_model(), [swapped])
    with pytest.raises(ValueError, match="profile"):
        score_logged_features(trained_model(RankingProfile.scene_discovery), [frame])
    assert score_logged_features(trained_model(), [frame])["Q-lay"].shape == (8,)


# ------------------------------------------------------------------------- real documents
def _real_documents(n: int) -> list[SegmentDocument]:
    duckdb = pytest.importorskip("duckdb")
    last: str = "no index found"
    for name in ("bench-medium", "bench-small-v2"):
        db = _ROOT / name / "docs.duckdb"
        if not db.exists():
            continue
        try:
            con = duckdb.connect(str(db), read_only=True)
        except Exception as exc:  # locked by a writer / unreadable
            last = f"{name} not readable right now: {exc}"
            continue
        try:
            cols = ", ".join(["doc_z", *_VECTORS.values()])
            half = n // 2
            rendered = con.execute(
                f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NOT NULL "
                f"ORDER BY ordinal LIMIT {half}"
            ).fetchall()
            plain = con.execute(
                f"SELECT {cols} FROM docs WHERE v_video_emb_wrist IS NULL "
                f"ORDER BY ordinal LIMIT {n - len(rendered)}"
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
        if len(docs) >= 300:
            return docs
        last = f"{name} holds only {len(docs)} usable documents"
    pytest.skip(last)


def _real_query(
    docs: list[SegmentDocument], seed: int
) -> tuple[QueryContext, list[CandidatePayload]]:
    rng = np.random.default_rng(seed)
    anchor = next(d for d in docs if d.vectors.video_emb_wrist and d.vectors.video_emb_third_person)
    v = anchor.vectors
    assert v.video_emb_wrist is not None and v.video_emb_third_person is not None
    vectors: dict[QueryVectorKey, np.ndarray] = {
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
    if v.motion_sensor_emb_robot is not None:
        vectors[QueryVectorKey.motion_to_robot] = np.asarray(
            v.motion_sensor_emb_robot, dtype=np.float32
        )
    wave = np.abs(rng.normal(size=(100, C_CANON))).astype(np.float32).tolist()
    plan = ParsedSearchPlan(
        event_query=EventQuery(
            tokens=(PhysicsEventType.CONTACT_START, PhysicsEventType.FORCE_SPIKE_Z), max_gap=3
        ),
        ts_query_waveform=wave,
        ranking_profile=PROFILE,
    )
    ctx = QueryContext(
        query_id="Q-real",
        plan=plan,
        query_vectors=vectors,
        param_targets={
            "object_mass_kg": anchor.params.object_mass_kg,
            "surface_friction": anchor.params.surface_friction,
            "robot_model": anchor.params.robot_model,
        },
    )
    payloads: list[CandidatePayload] = []
    for i, doc in enumerate(docs):
        legs = {"bm25f": int(rng.integers(1, 200)), "ann_text:text_to_text_emb": i + 1}
        ts = (
            TsMatch(
                distance=float(rng.uniform(0.05, 2.0)),
                match_start_sec=0.5,
                match_end_sec=0.5 + float(rng.uniform(0.5, 3.0)),
                channel_distances={FORCE: float(rng.uniform(0.0, 1.0))},
                xcorr_peak={FORCE: float(rng.uniform(-1.0, 1.0))},
            )
            if i % 3 == 0
            else None
        )
        payloads.append(
            CandidatePayload(
                segment=doc,
                channel_scores={leg: 1.0 / rank for leg, rank in legs.items()},
                channel_ranks=legs,
                channel_components={
                    "bm25f": {
                        "caption": float(rng.uniform(0, 8)),
                        "entities": float(rng.uniform(0, 3)),
                    }
                },
                rrf_score=sum(1.0 / (60 + rank) for rank in legs.values()),
                ts_match=ts,
            )
        )
    return ctx, payloads


@pytest.mark.integration
def test_parity_on_real_index_segments(tmp_path: Path) -> None:
    docs = _real_documents(320)
    ctx, payloads = _real_query(docs, seed=5)
    assert len(payloads) >= 300
    assert any(p.has_video_emb for p in payloads) and any(not p.has_video_emb for p in payloads)
    feature_gap, score_gap, n = _check_parity(
        tmp_path, trained_model(), ctx, payloads, {d.segment_id: d for d in docs}
    )
    print(
        f"\nreal-index parity: n={n} max|feature gap|={feature_gap:.3e} "
        f"max|score gap|={score_gap:.3e}"
    )
    assert n >= 300
    assert feature_gap <= _LOGGER_MODEL_TOL
    assert score_gap <= _SCORE_TOL
