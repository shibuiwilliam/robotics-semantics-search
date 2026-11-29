"""Shared builders for the feature-logger tests (no tests live here).

``make_world`` builds a self-consistent serving episode: a query context with persisted-style
query vectors, payloads whose features come from the REAL ``compute_features``, and the matching
``QueryLogRecord`` / ``FeatureLog`` rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr.features import compute_features
from robosearch.schemas import (
    C_CANON,
    CandidatePayload,
    EventQuery,
    FeatureLog,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryLogRecord,
    QueryVectorKey,
    SegmentDocument,
    TsMatch,
    feature_spec_hash,
)
from robosearch.search.ranker import QueryContext

from .test_features_builders import make_segment

K = QueryVectorKey
T0 = datetime(2026, 11, 27, 12, 0, 0, tzinfo=UTC)
FORCE = "total_normal_force_n"


@dataclass(frozen=True)
class World:
    ctx: QueryContext
    record: QueryLogRecord
    payloads: list[CandidatePayload]
    logs: list[FeatureLog]
    segments: dict[str, SegmentDocument]
    vectors: dict[QueryVectorKey, NDArray[np.float32]]

    def lookup(self, segment_id: str) -> SegmentDocument:
        return self.segments[segment_id]


def make_world(
    n_candidates: int = 12,
    *,
    query_id: str = "Q-1",
    seed: int = 0,
    ref: str | None = None,
    timestamp: datetime = T0,
    id_prefix: str = "SEG",
    model_version: str | None = "model-v1",
    with_vectors: bool = True,
) -> World:
    """A query with text/wrist/motion vectors, an event query, a waveform and param targets."""
    rng = np.random.default_rng(seed)
    vectors: dict[QueryVectorKey, NDArray[np.float32]] = {}
    if with_vectors:
        vectors = {
            K.text_to_text_emb: rng.normal(size=4).astype(np.float32),
            K.text_to_video_wrist: rng.normal(size=4).astype(np.float32),
            K.motion_to_canonical: rng.normal(size=3).astype(np.float32),
        }
    wave = np.abs(rng.normal(size=(100, C_CANON))).astype(np.float32).tolist()
    plan = ParsedSearchPlan(
        event_query=EventQuery(
            tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP),
            max_gap=2,
            ordered=True,
        ),
        ts_query_waveform=wave,
    )
    ctx = QueryContext(
        query_id=query_id,
        plan=plan,
        query_vectors=vectors,
        param_targets={"object_mass_kg": 0.4, "robot_model": "franka_emika_panda"},
    )
    segments: dict[str, SegmentDocument] = {}
    payloads: list[CandidatePayload] = []
    for i in range(n_candidates):
        sid = f"{id_prefix}-{i}"
        seg = make_segment(
            sid,
            text_emb=rng.normal(size=4).tolist(),
            motion=rng.normal(size=3).tolist(),
            wrist=rng.normal(size=4).tolist() if i % 2 == 0 else None,
            events="CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP" if i % 3 else "CONTACT_START",
            params={"object_mass_kg": 0.2 + 0.05 * i},
        )
        segments[sid] = seg
        ts = (
            TsMatch(
                distance=float(rng.uniform(0.1, 2.0)),
                match_start_sec=1.0 + i,
                match_end_sec=3.0 + i,
                channel_distances={FORCE: float(rng.uniform(0.0, 1.0))},
                xcorr_peak={FORCE: float(rng.uniform(0.0, 1.0))},
            )
            if i % 4 == 0
            else None
        )
        legs = {"bm25f": i + 1, "ann_text:text_to_text_emb": (i * 7) % 11 + 1}
        payloads.append(
            CandidatePayload(
                segment=seg,
                channel_scores={leg: 1.0 / r for leg, r in legs.items()},
                channel_ranks=legs,
                channel_components={
                    "bm25f": {"caption": float(rng.uniform(0, 5)), "entities": float(i)}
                },
                rrf_score=sum(1.0 / (60 + r) for r in legs.values()),
                ts_match=ts,
            )
        )
    if ref is None and with_vectors:
        from robosearch.ltr.feature_logger import query_vectors_ref_for

        ref = query_vectors_ref_for(query_id)
    record = ctx.to_log_record(
        timestamp=timestamp,
        manifest_feature_spec_hash=feature_spec_hash(),
        model_version=model_version,
        query_vectors_ref=ref if with_vectors else None,
        query_text="a heavy box slips after a force spike",
    )
    logs = [
        FeatureLog(
            query_id=query_id,
            ranking_profile=plan.ranking_profile,
            candidate_id=p.segment_id,
            features=compute_features(ctx, p),
            rank_pre_postprocess=i + 1,
            rank_displayed=i + 1 if i < n_candidates - 2 else None,
            candidate=p.inputs(),
            model_version=model_version,
            timestamp=timestamp + timedelta(milliseconds=i),
        )
        for i, p in enumerate(payloads)
    ]
    return World(ctx, record, payloads, logs, segments, vectors)
