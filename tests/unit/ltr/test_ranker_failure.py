"""Failure isolation of ``LTRReranker``: logging never breaks search; model errors follow policy."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr.feature_logger import FeatureLogger, read_feature_logs
from robosearch.ltr.ranker import LTRReranker, RerankerError
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import FeatureLog, QueryLogRecord, QueryVectorKey
from robosearch.search.ranker import IdentityReranker

from .test_ranker_support import PROFILE, logger_for, make_query, trained_model

CFG: dict[str, object] = {"reaper_interval_sec": 0.0}


class ExplodingLogger(FeatureLogger):
    """Producer calls raise (a bug or a broken disk must never reach the search path)."""

    explode_query = True
    explode_candidates = True

    def log_query(
        self,
        record: QueryLogRecord,
        query_vectors: Mapping[QueryVectorKey, Any] | None = None,
    ) -> bool:
        if self.explode_query:
            raise OSError("disk exploded")
        return super().log_query(record, query_vectors)

    def log_candidates(self, logs: Sequence[FeatureLog]) -> bool:
        if self.explode_candidates:
            raise OSError("disk exploded")
        return super().log_candidates(logs)


class CandidatesOnlyExploding(ExplodingLogger):
    explode_query = False


class RefusingLogger(FeatureLogger):
    """A logger whose queue is 'full': every record is dropped (returns False)."""

    refuse_query = True

    def log_query(
        self,
        record: QueryLogRecord,
        query_vectors: Mapping[QueryVectorKey, Any] | None = None,
    ) -> bool:
        if self.refuse_query:
            return False
        return super().log_query(record, query_vectors)

    def log_candidates(self, logs: Sequence[FeatureLog]) -> bool:
        return False


class CandidatesOnlyRefusing(RefusingLogger):
    refuse_query = False


def test_exploding_logger_never_breaks_rerank_finalize_or_close(tmp_path: Path) -> None:
    logger = ExplodingLogger(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    ctx, payloads, _ = make_query(8)
    plain = LTRReranker({PROFILE: trained_model()}).rerank(ctx, payloads)
    got = reranker.rerank(ctx, payloads)
    assert [(r.candidate_id, r.score) for r in got] == [(r.candidate_id, r.score) for r in plain]
    reranker.finalize(ctx, [got[0].candidate_id])
    reranker.close()
    logger.close()
    # the query record failed, so no candidate rows were parked or written
    assert reranker.stats.log_errors == 1 and reranker.pending_count == 0


def test_exploding_candidate_write_is_counted_at_finalize_and_at_close(tmp_path: Path) -> None:
    logger = CandidatesOnlyExploding(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    ctx, payloads, _ = make_query(5, query_id="Q-1")
    ctx2, payloads2, _ = make_query(5, query_id="Q-2", seed=1)
    got = reranker.rerank(ctx, payloads)
    reranker.rerank(ctx2, payloads2)  # never finalized: flushed at close
    assert reranker.pending_count == 2
    reranker.finalize(ctx, [got[0].candidate_id])  # must not raise
    assert reranker.stats.log_errors == 1
    reranker.close()  # must not raise
    logger.close()
    assert reranker.pending_count == 0 and reranker.stats.log_errors == 2


def test_a_full_queue_is_counted_and_never_breaks_rerank(tmp_path: Path) -> None:
    logger = RefusingLogger(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    ctx, payloads, _ = make_query(6)
    got = reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [r.candidate_id for r in got])
    reranker.close()
    logger.close()
    assert len(got) == 6
    assert reranker.stats.log_dropped == 1  # the query record; no rows without it
    assert reranker.pending_count == 0 and reranker.stats.finalize_unknown == 1


def test_a_full_queue_for_candidate_rows_is_counted(tmp_path: Path) -> None:
    logger = CandidatesOnlyRefusing(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    ctx, payloads, _ = make_query(6)
    got = reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [r.candidate_id for r in got])
    reranker.close()
    logger.close()
    assert len(got) == 6 and reranker.stats.log_dropped == 1


def test_a_really_full_logger_queue_drops_rows_but_search_is_unaffected(tmp_path: Path) -> None:
    logger = logger_for(tmp_path, queue_max_items=1, full_policy="drop")
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    for i in range(60):
        ctx, payloads, _ = make_query(30, query_id=f"Q-{i}", seed=i)
        ranked = reranker.rerank(ctx, payloads)
        assert len(ranked) == 30
        reranker.finalize(ctx, [r.candidate_id for r in ranked][:5])
    reranker.close()
    logger.close()
    # whether or not this machine's writer kept up, both sides agree on whether drops happened
    assert (reranker.stats.log_dropped > 0) == (logger.stats.dropped > 0)


def test_an_unloggable_query_is_counted_and_search_continues(tmp_path: Path) -> None:
    """A QueryLogRecord that cannot be built (here: a logger whose ref_for explodes)."""

    class BadRef(FeatureLogger):
        @staticmethod
        def ref_for(query_id: str) -> str:
            raise RuntimeError("no ref")

    logger = BadRef(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, CFG)
    ctx, payloads, _ = make_query(5)
    assert len(reranker.rerank(ctx, payloads)) == 5
    reranker.finalize(ctx, [payloads[0].segment_id])
    reranker.close()
    logger.close()
    assert reranker.stats.log_errors == 1 and reranker.pending_count == 0


# ------------------------------------------------------------------ model failures
def _model_with(predict: Any) -> TrainedModel:
    model = trained_model()

    @dataclasses.dataclass(frozen=True, eq=False)
    class Wrapped(TrainedModel):
        def predict(self, X: Any, *, num_threads: int | None = None) -> Any:
            return predict(self, X, num_threads)

    fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(TrainedModel)}
    return Wrapped(**fields)


def _boom(model: TrainedModel, X: Any, num_threads: int | None) -> Any:
    raise RuntimeError("lightgbm exploded")


def test_a_model_that_raises_fails_the_search_with_a_clear_error_by_default() -> None:
    reranker = LTRReranker({PROFILE: _model_with(_boom)}, config=CFG)
    ctx, payloads, _ = make_query(5)
    with pytest.raises(RerankerError, match="lightgbm exploded") as info:
        reranker.rerank(ctx, payloads)
    assert PROFILE.value in str(info.value)
    assert isinstance(info.value.__cause__, RuntimeError)


def test_model_error_policy_rrf_falls_back_to_the_rrf_order_and_counts_it(tmp_path: Path) -> None:
    logger = logger_for(tmp_path)
    reranker = LTRReranker({PROFILE: _model_with(_boom)}, logger, {**CFG, "on_model_error": "rrf"})
    ctx, payloads, _ = make_query(9, seed=2)
    got = reranker.rerank(ctx, payloads)
    want = IdentityReranker().rerank(ctx, payloads)
    assert [(r.candidate_id, r.score) for r in got] == [(r.candidate_id, r.score) for r in want]
    assert all(r.model_version is None for r in got)
    assert reranker.stats.model_fallbacks == 1
    reranker.finalize(ctx, [got[0].candidate_id])
    reranker.close()
    logger.close()
    assert {log.model_version for log in read_feature_logs(tmp_path)} == {None}


def test_wrong_prediction_shape_is_a_reranker_error() -> None:
    def short(model: TrainedModel, X: Any, num_threads: int | None) -> Any:
        return np.zeros(len(X) - 1)

    reranker = LTRReranker({PROFILE: _model_with(short)}, config=CFG)
    ctx, payloads, _ = make_query(5)
    with pytest.raises(RerankerError, match="shape"):
        reranker.rerank(ctx, payloads)


# ------------------------------------------------------------------ feature failures
def _mismatched_dims() -> tuple[Any, list[Any]]:
    ctx, payloads, _ = make_query(6)
    vectors = dict(ctx.query_vectors)
    vectors[QueryVectorKey.text_to_text_emb] = np.ones(9, dtype=np.float32)  # docs have 4 dims
    bad = type(ctx)(
        query_id=ctx.query_id,
        plan=ctx.plan,
        query_vectors=vectors,
        param_targets=dict(ctx.param_targets),
    )
    return bad, payloads


def test_feature_failure_in_model_mode_is_a_reranker_error() -> None:
    ctx, payloads = _mismatched_dims()
    with pytest.raises(RerankerError, match="feature"):
        LTRReranker({PROFILE: trained_model()}, config=CFG).rerank(ctx, payloads)


def test_feature_failure_in_rrf_mode_serves_rrf_and_logs_nothing(tmp_path: Path) -> None:
    logger = logger_for(tmp_path)
    reranker = LTRReranker(None, logger, CFG)
    ctx, payloads = _mismatched_dims()
    got = reranker.rerank(ctx, payloads)
    assert [(r.candidate_id, r.score) for r in got] == [
        (r.candidate_id, r.score) for r in IdentityReranker().rerank(ctx, payloads)
    ]
    assert all(r.features is None for r in got)
    assert reranker.stats.feature_errors == 1 and reranker.pending_count == 0
    reranker.finalize(ctx, [got[0].candidate_id])
    reranker.close()
    logger.close()
    assert read_feature_logs(tmp_path) == []
