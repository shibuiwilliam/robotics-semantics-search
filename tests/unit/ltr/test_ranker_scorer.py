"""The lexical-scorer binding of models in ``LTRReranker`` (ADR-0014, ``model_may_score``).

A model may rank only the candidates of a backend whose lexical scorer produced its training data.
A model without a recorded scorer is ``tantivy-bm25-v1``. A refused model behaves as absent: the
profile serves the RRF order, it is counted and logged once, never an error and never scored.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.ltr.feature_logger import read_feature_logs, read_query_log
from robosearch.ltr.ranker import LTRReranker, RankerConfigError, RerankerError
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    LEXICAL_SCORER_TANTIVY,
    LEXICAL_SCORER_VESPA,
    CandidatePayload,
    QueryVectorKey,
    RankingProfile,
)
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate

from .test_ranker_support import PROFILE, logger_for, make_query, trained_model

P = RankingProfile
CFG: Final[dict[str, object]] = {"reaper_interval_sec": 0.0}
LOGGER_NAME: Final[str] = "robosearch.ltr.ranker"
UNALLOWED: Final[tuple[str | None, ...]] = (LEXICAL_SCORER_VESPA, None, "other-scorer-v9", "")


class NeverScored(TrainedModel):
    """A refused model must not be touched: scoring it fails the test."""

    def predict(
        self, X: NDArray[np.float64], *, num_threads: int | None = None
    ) -> NDArray[np.float64]:
        raise AssertionError("a refused model was scored")


@dataclasses.dataclass(frozen=True, eq=False)
class Recorded(TrainedModel):
    """A model that records the lexical scorer of its training data."""

    lexical_scorer_id: object = None


def _fields(model: TrainedModel) -> dict[str, Any]:
    return {f.name: getattr(model, f.name) for f in dataclasses.fields(TrainedModel)}


def never_scored(profile: RankingProfile = PROFILE) -> NeverScored:
    return NeverScored(**_fields(trained_model(profile)))


def recorded(scorer: object, profile: RankingProfile = PROFILE) -> Recorded:
    return Recorded(**_fields(trained_model(profile)), lexical_scorer_id=scorer)


def rrf_reference(
    ctx: QueryContext, payloads: list[CandidatePayload]
) -> list[tuple[str, float, None]]:
    return [(r.candidate_id, r.score, None) for r in IdentityReranker().rerank(ctx, payloads)]


def observed(ranked: list[RerankedCandidate]) -> list[tuple[str, float, str | None]]:
    return [(r.candidate_id, r.score, r.model_version) for r in ranked]


def refusal_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "lexical scorer" in r.getMessage()]


# ------------------------------------------------------------------ unchanged on the local backend
@pytest.mark.parametrize("declared", [False, True])
def test_a_model_without_a_recorded_scorer_serves_the_local_backend_as_before(
    declared: bool, caplog: pytest.LogCaptureFixture
) -> None:
    model = trained_model()
    assert not hasattr(model, "lexical_scorer_id")  # no model records one today
    ctx, payloads, _ = make_query(12)
    with caplog.at_level(logging.WARNING, LOGGER_NAME):
        reranker = (
            LTRReranker({PROFILE: model}, backend_scorer_id=LEXICAL_SCORER_TANTIVY)
            if declared
            else LTRReranker({PROFILE: model})  # the default
        )
        got = reranker.rerank(ctx, payloads)
    version = reranker.model_version(PROFILE)
    assert version is not None and {r.model_version for r in got} == {version}
    matrix = np.array(
        [[r.features[n] for n in model.feature_names] for r in got if r.features is not None]
    )
    assert [r.score for r in got] == model.predict(matrix).tolist()
    assert reranker.stats.models_refused == 0
    assert reranker.stats.model_queries == 1
    assert dict(reranker.refused_models) == {}
    assert refusal_records(caplog) == []


# ------------------------------------------------------------------ refusal = absent
@pytest.mark.parametrize("backend", UNALLOWED)
def test_a_refused_model_serves_rrf_and_is_never_scored(backend: str | None) -> None:
    ctx, payloads, _ = make_query(12)
    reranker = LTRReranker({PROFILE: never_scored()}, backend_scorer_id=backend)
    got = reranker.rerank(ctx, payloads)
    assert observed(got) == rrf_reference(ctx, payloads)
    # the same as a reranker that was never given a model, features included
    absent = LTRReranker().rerank(ctx, payloads)
    assert [(r.candidate_id, r.score, r.features) for r in got] == [
        (r.candidate_id, r.score, r.features) for r in absent
    ]
    assert reranker.model_version(PROFILE) is None
    stats = reranker.stats
    assert (stats.queries, stats.rrf_queries, stats.model_queries) == (1, 1, 0)
    assert (stats.model_fallbacks, stats.feature_errors) == (0, 0)


def test_a_refused_model_is_counted_and_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    ctx, payloads, _ = make_query(6)
    models = {p: never_scored(p) for p in (P.sensor_anomaly_debug, P.training_data_mining)}
    with caplog.at_level(logging.DEBUG, LOGGER_NAME):
        reranker = LTRReranker(models, backend_scorer_id=LEXICAL_SCORER_VESPA)
        assert reranker.stats.models_refused == 2
        for i in range(5):
            reranker.rerank(dataclasses.replace(ctx, query_id=f"Q-{i}"), payloads)
        reranker.close()
    assert reranker.stats.models_refused == 2  # not per query
    records = refusal_records(caplog)
    assert [r.levelno for r in records] == [logging.WARNING] * 2
    messages = sorted(r.getMessage() for r in records)
    for message, profile in zip(
        messages, ("sensor_anomaly_debug", "training_data_mining"), strict=True
    ):
        assert profile in message
        assert LEXICAL_SCORER_TANTIVY in message and LEXICAL_SCORER_VESPA in message
        assert "RRF" in message
    assert set(reranker.refused_models) == set(models)
    assert LEXICAL_SCORER_VESPA in reranker.refused_models[P.sensor_anomaly_debug]


def test_an_undeclared_backend_is_named_as_such(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, LOGGER_NAME):
        reranker = LTRReranker({PROFILE: never_scored()}, backend_scorer_id=None)
    (record,) = refusal_records(caplog)
    assert "declares no lexical scorer" in record.getMessage()
    assert reranker.stats.models_refused == 1


def test_refused_models_is_a_copy() -> None:
    reranker = LTRReranker({PROFILE: never_scored()}, backend_scorer_id=None)
    view: Mapping[RankingProfile, str] = reranker.refused_models
    assert isinstance(view, dict)
    view.clear()
    assert list(reranker.refused_models) == [PROFILE]


def test_refusal_wins_over_on_missing_model_raise() -> None:
    """A refused model is never an error; a profile that never had a model still raises."""
    ctx, payloads, _ = make_query(8)
    reranker = LTRReranker(
        {PROFILE: never_scored()},
        config={"on_missing_model": "raise"},
        backend_scorer_id=LEXICAL_SCORER_VESPA,
    )
    assert observed(reranker.rerank(ctx, payloads)) == rrf_reference(ctx, payloads)
    other, other_payloads, _ = make_query(8, profile=P.scene_discovery, query_id="Q-2")
    with pytest.raises(RerankerError, match="no model loaded"):
        reranker.rerank(other, other_payloads)


def test_a_refused_model_that_would_be_rejected_is_not_an_error() -> None:
    """Absent models are not verified: a stale refused model must not stop the start."""
    stale = dataclasses.replace(trained_model(), spec_hash="0" * 64)
    with pytest.raises(RankerConfigError):
        LTRReranker({PROFILE: stale})  # unchanged where the model may score
    ctx, payloads, _ = make_query(5)
    reranker = LTRReranker({PROFILE: stale}, backend_scorer_id=LEXICAL_SCORER_VESPA)
    assert observed(reranker.rerank(ctx, payloads)) == rrf_reference(ctx, payloads)
    assert reranker.stats.models_refused == 1


def test_a_feature_failure_with_a_refused_model_is_not_an_error() -> None:
    """In model mode a vector of the wrong length raises; with the model refused it cannot."""
    ctx, payloads, _ = make_query(5)
    broken = dict(ctx.query_vectors)
    broken[QueryVectorKey.text_to_text_emb] = np.ones(7, dtype=np.float32)
    bad = dataclasses.replace(ctx, query_vectors=broken)
    with pytest.raises(RerankerError, match="feature computation failed"):
        LTRReranker({PROFILE: trained_model()}).rerank(bad, payloads)
    reranker = LTRReranker({PROFILE: never_scored()}, backend_scorer_id=LEXICAL_SCORER_VESPA)
    got = reranker.rerank(bad, payloads)
    assert [r.candidate_id for r in got] == [c for c, _, _ in rrf_reference(bad, payloads)]
    assert reranker.stats.feature_errors == 1


def test_a_refused_query_is_logged_like_a_query_without_a_model(tmp_path: Path) -> None:
    ctx, payloads, _ = make_query(7)
    logger = logger_for(tmp_path)
    reranker = LTRReranker(
        {PROFILE: never_scored()}, logger, CFG, backend_scorer_id=LEXICAL_SCORER_VESPA
    )
    got = reranker.rerank(ctx, payloads)
    reranker.finalize(ctx, [got[0].candidate_id])
    reranker.close()
    logger.close()
    records = read_query_log(tmp_path)
    rows = read_feature_logs(tmp_path)
    assert [r.model_version for r in records] == [None]
    assert len(rows) == 7 and {r.model_version for r in rows} == {None}


# ------------------------------------------------------------------ recorded scorer ids
@pytest.mark.parametrize(
    ("model_scorer", "backend", "served"),
    [
        (None, LEXICAL_SCORER_TANTIVY, True),
        (None, LEXICAL_SCORER_VESPA, False),
        (LEXICAL_SCORER_TANTIVY, LEXICAL_SCORER_TANTIVY, True),
        (LEXICAL_SCORER_TANTIVY, LEXICAL_SCORER_VESPA, False),
        (LEXICAL_SCORER_VESPA, LEXICAL_SCORER_VESPA, True),
        (LEXICAL_SCORER_VESPA, LEXICAL_SCORER_TANTIVY, False),
        (LEXICAL_SCORER_VESPA, None, False),
        # a record that is not a scorer name is never read as "not recorded"
        ("", LEXICAL_SCORER_TANTIVY, False),
        (7, LEXICAL_SCORER_TANTIVY, False),
    ],
)
def test_a_recorded_scorer_binds_the_model(
    model_scorer: object, backend: str | None, served: bool
) -> None:
    ctx, payloads, _ = make_query(8)
    reranker = LTRReranker({PROFILE: recorded(model_scorer)}, backend_scorer_id=backend)
    got = reranker.rerank(ctx, payloads)
    assert (reranker.model_version(PROFILE) is not None) is served
    assert {r.model_version for r in got} == {reranker.model_version(PROFILE)}
    assert reranker.stats.models_refused == (0 if served else 1)
    assert reranker.stats.model_queries == (1 if served else 0)


def test_the_binding_is_per_profile() -> None:
    vespa_trained = recorded(LEXICAL_SCORER_VESPA, P.training_data_mining)
    reranker = LTRReranker(
        {P.sensor_anomaly_debug: never_scored(), P.training_data_mining: vespa_trained},
        backend_scorer_id=LEXICAL_SCORER_VESPA,
    )
    assert reranker.model_version(P.sensor_anomaly_debug) is None
    assert reranker.model_version(P.training_data_mining) is not None
    assert list(reranker.refused_models) == [P.sensor_anomaly_debug]
    ctx, payloads, _ = make_query(8, profile=P.training_data_mining)
    assert {r.model_version for r in reranker.rerank(ctx, payloads)} != {None}
    other, other_payloads, _ = make_query(8, query_id="Q-2")
    assert observed(reranker.rerank(other, other_payloads)) == rrf_reference(other, other_payloads)
    assert (reranker.stats.model_queries, reranker.stats.rrf_queries) == (1, 1)
