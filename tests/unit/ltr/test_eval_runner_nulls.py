"""The null scorers of condition Z in the runner (ADR-0019 D-3) and the event-query note (D-4).

``RandomScorer`` orders by the hash of ``(query_id, segment_id)`` under its seed;
``SharedModelScorer`` is numerically ``ModelScorer`` but computes the features of a query once for
all the null models; both go through the same production NMS / MMR / top-K as every ranker.
"""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from robosearch.ltr import features as features_module
from robosearch.ltr._eval import runner as runner_module
from robosearch.ltr._eval.runner import (
    EVENT_QUERY_NOTE,
    ModelScorer,
    RandomScorer,
    SharedFeatureCache,
    SharedModelScorer,
    run_evaluation,
)
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._nulls import random_score
from robosearch.schemas import CandidatePayload, RankingProfile, query_hash_of
from robosearch.search.ranker import QueryContext

from .test_eval_runner import CFG, GradeScorer, _setup  # pyright: ignore[reportPrivateUsage]
from .test_promotion_support import trained

pytestmark = pytest.mark.unit
SCENE = RankingProfile.scene_discovery


class Recorder:
    """A scorer that keeps what it was given (the real context and candidates of the pool)."""

    def __init__(self, grades: dict[str, int]) -> None:
        self.inner = GradeScorer(grades)
        self.seen: list[tuple[QueryContext, tuple[CandidatePayload, ...]]] = []

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        self.seen.append((ctx, tuple(candidates)))
        return self.inner.scores(ctx, candidates)


def test_a_random_scorer_orders_by_the_hash_of_the_pair() -> None:
    _, stack, qrels, lq, _ = _setup()
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={
            "null_r_000": {SCENE: RandomScorer(30000)},
            "again": {SCENE: RandomScorer(30000)},
            "null_r_001": {SCENE: RandomScorer(30001)},
        },
    )
    (rec,) = run.records
    first, again, other = (rec.lists[n] for n in ("null_r_000", "again", "null_r_001"))
    assert first.ids == again.ids and first.ids != other.ids
    assert set(first.ids) <= set(rec.pool_ids) and first.ids != rec.lists["rrf"].ids
    # the displayed scores ARE the documented hash score of the pair, best first
    expected = [random_score(30000, rec.query_id, s) for s in first.ids]
    assert list(first.scores) == expected
    assert expected == sorted(expected, reverse=True)


def test_the_shared_scorers_equal_the_model_scorer_and_share_the_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = trained(SCENE, "strong", False)
    other = trained(SCENE, "weak", False)
    spy = Recorder(_setup()[4])
    _, stack, qrels, lq, _ = _setup()
    run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={"spy": {SCENE: spy}},
    )
    [(ctx, candidates)] = spy.seen
    real = ModelScorer(model).scores(ctx, candidates)
    real_other = ModelScorer(other).scores(ctx, candidates)

    calls: list[str] = []
    original = features_module.compute_features

    def counting(c: QueryContext, p: CandidatePayload) -> dict[str, float]:
        calls.append(p.segment_id)
        return original(c, p)

    monkeypatch.setattr(runner_module, "compute_features", counting)
    cache = SharedFeatureCache()
    a = SharedModelScorer(model, cache).scores(ctx, candidates)
    b = SharedModelScorer(other, cache).scores(ctx, candidates)
    c = SharedModelScorer(model, cache).scores(ctx, candidates)

    assert a == pytest.approx(real, abs=1e-12) and b == pytest.approx(real_other, abs=1e-12)
    assert a == c
    assert len(calls) == len(candidates)  # one feature computation per candidate for all three


def test_a_shared_scorer_refuses_a_non_finite_or_wrong_shaped_prediction() -> None:
    class Broken:
        profile = SCENE

        def predict(self, x: object) -> object:
            return [float("nan")]

    spy = Recorder(_setup()[4])
    _, stack, qrels, lq, _ = _setup()
    run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={"spy": {SCENE: spy}},
    )
    [(ctx, candidates)] = spy.seen
    scorer = SharedModelScorer(Broken(), SharedFeatureCache())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="null model"):
        scorer.scores(ctx, candidates)


def test_a_tier2_record_notes_whether_the_routed_plan_has_an_event_query() -> None:
    _, stack, qrels, _, _ = _setup()
    texts = {
        "plain": "franka grasp",
        "event": "force spike then slip",
    }
    notes: dict[str, tuple[str, ...]] = {}
    for key, text in texts.items():
        tq = Tier2Query(f"sd-en-{key}", "en", "scene_discovery", text, query_hash_of(text), {})
        run = run_evaluation(
            stack,  # type: ignore[arg-type]
            cfg=CFG,
            qrels=qrels,
            tier1_queries=[],
            tier2_queries=[tq],
            tier2_judged={tq.query_hash: {}},
            scorers={},
        )
        (rec,) = run.records
        notes[key] = rec.notes
    assert EVENT_QUERY_NOTE == "plan:event_query"
    assert notes["plain"] == ()
    assert notes["event"] == (EVENT_QUERY_NOTE,)
