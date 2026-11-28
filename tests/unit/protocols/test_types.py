"""Re-exports and the IdentityReranker / QueryContext behaviour (value types are tested in L1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

import robosearch.index.base as index_base
import robosearch.providers.base as providers_base
import robosearch.schemas as schemas
import robosearch.schemas.errors as errors
from robosearch.schemas import (
    C_CANON,
    CandidatePayload,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryLogRecord,
    QueryVectorKey,
    RankingProfile,
    query_hash_of,
)
from robosearch.search.ranker import (
    IdentityReranker,
    QueryContext,
    RerankedCandidate,
    Reranker,
)

from ._helpers import make_candidate

pytestmark = pytest.mark.unit


def test_reexports_are_the_l1_objects() -> None:
    for name in (
        "RecallChannel",
        "RecallRequest",
        "ScoredId",
        "TsMatch",
        "CandidatePayload",
        "FeedReport",
        "QueryVectorKey",
        "ManifestMismatchError",
        "BM25F_COMPONENTS",
        "SAX_COMPONENT_KEY",
        "COMPONENT_KEYS",
    ):
        assert getattr(index_base, name) is getattr(schemas, name)
    for name in (
        "ProviderError",
        "ProviderUnavailableError",
        "StructuredOutputError",
        "BudgetExceededError",
        "ApiNotAllowedError",
    ):
        assert getattr(providers_base, name) is getattr(errors, name)


def vec(n: int = 4) -> NDArray[np.float32]:
    return np.arange(1, n + 1, dtype=np.float32)


_DEFAULT_VECTORS: dict[QueryVectorKey, NDArray[np.float32]] = {
    QueryVectorKey.text_to_text_emb: vec()
}


def make_ctx(
    *,
    query_id: str = "q1",
    plan: ParsedSearchPlan | None = None,
    query_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None = None,
    param_targets: Mapping[str, float | str] | None = None,
    example_segment_id: str | None = None,
) -> QueryContext:
    return QueryContext(
        query_id=query_id,
        plan=plan or ParsedSearchPlan(),
        query_vectors=_DEFAULT_VECTORS if query_vectors is None else query_vectors,
        param_targets=param_targets or {},
        example_segment_id=example_segment_id,
    )


def plan_with_waveform(rows: int = 100, width: int = C_CANON) -> ParsedSearchPlan:
    return ParsedSearchPlan(ts_query_waveform=[[0.5] * width for _ in range(rows)])


def test_identity_reranker_orders_by_rrf_then_id() -> None:
    cands = [
        make_candidate("b", 0.5),
        make_candidate("c", 0.9),
        make_candidate("a", 0.5),
        make_candidate("d", 0.1),
    ]
    out = IdentityReranker().rerank(make_ctx(), cands)
    assert [r.candidate_id for r in out] == ["c", "a", "b", "d"]
    assert [r.score for r in out] == [0.9, 0.5, 0.5, 0.1]
    assert all(r.features is None and r.model_version is None for r in out)
    again = IdentityReranker().rerank(make_ctx(), list(reversed(cands)))
    assert [r.candidate_id for r in again] == ["c", "a", "b", "d"]
    assert IdentityReranker().rerank(make_ctx(), []) == []


def test_identity_reranker_keeps_all_candidates() -> None:
    cands = [make_candidate(f"s{i}", 0.0) for i in range(5)]
    out = IdentityReranker().rerank(make_ctx(), cands)
    assert sorted(r.candidate_id for r in out) == [f"s{i}" for i in range(5)]


def test_finalize_is_noop_and_in_protocol() -> None:
    identity: Reranker = IdentityReranker()
    assert identity.finalize(make_ctx(), ["a", "b"]) is None

    class NoFinalize:
        def rerank(
            self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
        ) -> list[RerankedCandidate]:
            return []

    assert not isinstance(NoFinalize(), Reranker)


class RecordingReranker:
    """Fake L5 reranker: remembers finalize calls (what writes rank_displayed)."""

    def __init__(self) -> None:
        self.finalized: list[tuple[str, tuple[str, ...]]] = []

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        return [RerankedCandidate("a", 1.0, {"f": 0.0}, model_version="m1")]

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.finalized.append((ctx.query_id, tuple(displayed_ids)))


# ------------------------------------------------------------------------------- QueryContext
def test_query_context_valid() -> None:
    ctx = make_ctx(
        plan=plan_with_waveform(),
        param_targets={"object_mass_kg": 0.35, "robot_model": "ur5e", "ctrl_mode": "impedance"},
        example_segment_id="seg-1",
    )
    wave = ctx.ts_query_waveform
    assert wave is not None and wave.shape == (100, C_CANON) and wave.dtype == np.float32
    assert ctx.param_targets["robot_model"] == "ur5e"
    assert make_ctx(query_vectors={}).query_vectors == {}
    assert make_ctx().ts_query_waveform is None


def test_ts_query_waveform_is_derived_from_the_plan_and_readonly() -> None:
    ctx = make_ctx(plan=plan_with_waveform(rows=7))
    wave = ctx.ts_query_waveform
    assert wave is not None and wave.shape == (7, C_CANON)
    assert wave.flags.writeable is False and wave.flags.c_contiguous
    with pytest.raises(ValueError, match="read-only"):
        wave[0, 0] = 1.0
    # a read-only property, not a stored field (the plan is the single source)
    assert isinstance(QueryContext.ts_query_waveform, property)
    assert "ts_query_waveform" not in {f.name for f in fields(QueryContext)}


def test_query_context_rejects_wrong_waveform_width() -> None:
    with pytest.raises(ValueError, match="16"):
        make_ctx(plan=plan_with_waveform(width=C_CANON - 1))


def test_query_vectors_are_copied_readonly_float32() -> None:
    src = np.arange(1, 5, dtype=np.float64)
    mapping: dict[QueryVectorKey, NDArray[np.float32]] = {
        QueryVectorKey.text_to_text_emb: src.astype(np.float32)
    }
    ctx = make_ctx(query_vectors=mapping)
    stored = ctx.query_vectors[QueryVectorKey.text_to_text_emb]
    assert stored.dtype == np.float32 and stored.flags.c_contiguous
    assert stored.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        stored[0] = 9.0
    # later mutation of the caller's array or dict does not leak into the context
    mapping[QueryVectorKey.text_to_text_emb][0] = 99.0
    mapping[QueryVectorKey.motion_to_canonical] = vec(3)
    assert stored[0] == 1.0
    assert list(ctx.query_vectors) == [QueryVectorKey.text_to_text_emb]
    assert isinstance(ctx.query_vectors, dict)


def test_query_vectors_dtype_is_coerced() -> None:
    v64: NDArray[np.float64] = np.ones(3, dtype=np.float64)
    ctx = QueryContext(
        query_id="q",
        plan=ParsedSearchPlan(),
        query_vectors=cast(
            "Mapping[QueryVectorKey, NDArray[np.float32]]", {QueryVectorKey.text_to_text_emb: v64}
        ),
    )
    assert ctx.query_vectors[QueryVectorKey.text_to_text_emb].dtype == np.float32


def test_query_context_is_frozen_and_identity_hashed() -> None:
    ctx = make_ctx()
    attr = "query_id"
    with pytest.raises(AttributeError):
        setattr(ctx, attr, "other")
    assert ctx == ctx and ctx != make_ctx()
    assert len({ctx, make_ctx()}) == 2


def test_query_context_rejects_bad_key_type() -> None:
    # plain strings, even equal-valued ones, are not QueryVectorKey members
    for bad in ("text_emb", "text_to_text_emb"):
        wrong: dict[Any, NDArray[np.float32]] = {bad: vec()}
        with pytest.raises(TypeError, match="QueryVectorKey"):
            make_ctx(query_vectors=wrong)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_query_context_rejects_non_finite_vector(bad: float) -> None:
    v = vec()
    v[1] = bad
    with pytest.raises(ValueError, match="finite"):
        make_ctx(query_vectors={QueryVectorKey.text_to_text_emb: v})


def test_query_context_rejects_bad_vector_shape() -> None:
    with pytest.raises(ValueError, match="1-D"):
        make_ctx(query_vectors={QueryVectorKey.text_to_text_emb: np.zeros((2, 2), np.float32)})
    with pytest.raises(ValueError, match="non-empty"):
        make_ctx(query_vectors={QueryVectorKey.text_to_text_emb: np.zeros(0, np.float32)})


@pytest.mark.parametrize(
    "targets",
    [
        {"params.object_mass_kg": 0.35},  # path instead of PARAM_TARGET_FEATURES key
        {"nonsense": 1.0},
        {"object_mass_kg": "heavy"},
        {"object_mass_kg": float("nan")},
        {"object_mass_kg": True},
        {"robot_model": 3.0},
        {"ctrl_mode": "not_a_mode"},
    ],
)
def test_query_context_rejects_bad_param_targets(targets: dict[str, float | str]) -> None:
    with pytest.raises(ValueError):
        make_ctx(param_targets=targets)


def test_param_targets_are_copied_and_int_coerced() -> None:
    src: dict[str, float | str] = {"object_mass_kg": 2}
    ctx = make_ctx(param_targets=src)
    src["object_mass_kg"] = 99.0
    assert ctx.param_targets["object_mass_kg"] == 2.0
    assert isinstance(ctx.param_targets["object_mass_kg"], float)


def test_query_context_rejects_empty_id() -> None:
    with pytest.raises(ValueError, match="query_id"):
        make_ctx(query_id="")


def test_to_log_record() -> None:
    plan = ParsedSearchPlan(
        event_query=EventQuery(
            tokens=(PhysicsEventType.FORCE_SPIKE_Z, PhysicsEventType.TANGENTIAL_SLIP)
        ),
        ranking_profile=RankingProfile.sensor_anomaly_debug,
    )
    ctx = make_ctx(
        plan=plan,
        query_vectors={
            QueryVectorKey.text_to_text_emb: vec(),
            QueryVectorKey.motion_to_canonical: vec(3),
        },
        param_targets={"object_mass_kg": 0.35},
        example_segment_id="seg-1",
    )
    ts = datetime(2026, 11, 27, tzinfo=UTC)
    rec = ctx.to_log_record(
        timestamp=ts,
        manifest_feature_spec_hash="a" * 64,
        model_version="lgbm-1",
        query_vectors_ref="file:///tmp/qv/q1.npz",
        query_text="  Slip AFTER force spike ",
    )
    assert isinstance(rec, QueryLogRecord)
    assert rec.query_id == "q1" and rec.timestamp == ts
    assert rec.vector_keys == (QueryVectorKey.text_to_text_emb, QueryVectorKey.motion_to_canonical)
    assert rec.ranking_profile == plan.ranking_profile == RankingProfile.sensor_anomaly_debug
    assert dict(rec.param_targets) == {"object_mass_kg": 0.35}
    assert rec.example_segment_id == "seg-1" and rec.model_version == "lgbm-1"
    assert rec.query_vectors_ref == "file:///tmp/qv/q1.npz"
    assert rec.query_text == "  Slip AFTER force spike "
    assert rec.query_hash == query_hash_of("slip after force spike")


def test_to_log_record_requires_ref_for_vectors() -> None:
    ts = datetime(2026, 11, 27, tzinfo=UTC)
    with pytest.raises(ValueError, match="query_vectors_ref"):
        make_ctx().to_log_record(
            timestamp=ts,
            manifest_feature_spec_hash="b" * 64,
            model_version=None,
            query_vectors_ref=None,
        )
    rec = make_ctx(query_vectors={}).to_log_record(
        timestamp=ts,
        manifest_feature_spec_hash="b" * 64,
        model_version=None,
        query_vectors_ref=None,
    )
    assert rec.query_vectors_ref is None and rec.model_version is None
    assert rec.query_text is None and rec.query_hash is None


# ------------------------------------------------------------------------------- Reranked
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_reranked_candidate_score_must_be_finite(bad: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        RerankedCandidate("a", bad)
    with pytest.raises(ValueError, match="candidate_id"):
        RerankedCandidate("", 1.0)


def test_identity_reranker_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        IdentityReranker().rerank(make_ctx(), [make_candidate("a", 1.0), make_candidate("a", 0.5)])


def test_recording_reranker_satisfies_protocol_and_gets_displayed_order() -> None:
    fake = RecordingReranker()
    r: Reranker = fake
    assert isinstance(r, Reranker)
    out = r.rerank(make_ctx(), [make_candidate("a")])
    assert out[0].model_version == "m1" and out[0].features == {"f": 0.0}
    r.finalize(make_ctx(), ["a", "c"])
    assert fake.finalized == [("q1", ("a", "c"))]
