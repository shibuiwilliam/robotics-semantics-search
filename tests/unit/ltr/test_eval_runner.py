"""The runner on the REAL ``SearchOrchestrator`` over a scripted backend (no models, no lake).

Checks the held-out filter (applied right after fusion, before rerank), the identical pools of all
rankers, the baseline == the orchestrator's own displayed list, the model list built from the
captured candidates, and a planted-signal comparison: a scorer that knows the grades beats the RRF
order that was planted to be bad.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._eval.groundtruth import GroundTruthIndex
from robosearch.ltr._eval.metrics import Display, episode_of
from robosearch.ltr._eval.quality import build_profile_quality
from robosearch.ltr._eval.runner import (
    HarnessMismatchError,
    PoolCapture,
    make_display,
    run_evaluation,
)
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._labels.queries import LabeledQuery, QueryIntent
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.schemas import CandidatePayload, RankingProfile, SegmentDocument, query_hash_of
from robosearch.search.query_router import default_router
from robosearch.search.ranker import QueryContext
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    hits,
    make_backend,
    make_orchestrator,
)

from .test_eval_support import cfg, spans

pytestmark = pytest.mark.unit
CFG = cfg()
N_FOLDS, FOLD_SEED = 5, 0


def _split(n: int) -> str:
    return episode_split(episode_id_of(n), N_FOLDS, FOLD_SEED)


TEST_EPS = [n for n in range(1, 400) if _split(n) == "test"][:14]
OTHER_EPS = [n for n in range(1, 400) if _split(n) != "test"][:6]
SEED_EP = TEST_EPS[0]


def _docs() -> list[SegmentDocument]:
    docs: list[SegmentDocument] = []
    for e in TEST_EPS + OTHER_EPS:
        for k, start in enumerate((0.0, 10.0)):  # two non-overlapping segments per episode
            docs.append(make_doc(e * 10 + k, episode=e, start_sec=start))
    return docs


@dataclass
class FakeStack:
    orchestrator: object
    capture: PoolCapture
    router: object
    similar: object
    waveform_maker: object = None


class GradeScorer:
    """A planted 'model': scores every candidate with its Tier 1 grade (knows the labels)."""

    def __init__(self, grades: dict[str, int]) -> None:
        self.profile = RankingProfile.scene_discovery
        self._g = grades

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        return {c.segment_id: float(self._g.get(c.segment_id, 0)) for c in candidates}


def _setup() -> tuple[FakeBackend, FakeStack, Qrels, LabeledQuery, dict[str, int]]:
    docs = _docs()
    by_id = {d.segment_id: d for d in docs}
    ids_test = [d.segment_id for d in docs if episode_of(d.segment_id) != episode_id_of(SEED_EP)]
    # grade: episodes late in the list are the good ones; the RRF order is the list order
    # reversed, so the baseline puts the best items last (a planted bad baseline)
    grades: dict[str, int] = {}
    held = [s for s in ids_test if _split_of_id(s) == "test"]
    for i, s in enumerate(held):
        grades[s] = 4 if i >= len(held) - 4 else (2 if i >= len(held) - 8 else 0)
    ranking = ids_test  # includes episodes of other splits and (below) the seed episode
    seed_ids = [d.segment_id for d in docs if episode_of(d.segment_id) == episode_id_of(SEED_EP)]
    script = {"bm25f": hits(*(seed_ids + ranking))}
    backend = make_backend(by_id.values(), script=script)
    capture = PoolCapture()
    orch = make_orchestrator(backend, reranker=capture)
    stack = FakeStack(orch, capture, default_router(), orch.profiles.similar)
    lq = LabeledQuery.build(
        profile=RankingProfile.scene_discovery,
        kind="text",
        intent=QueryIntent(failure_mode="drop"),
        seed_episode_id=episode_id_of(SEED_EP),
        seed_segment_id=seed_ids[0],
        split="test",
        fold=N_FOLDS - 1,
        ordinal=0,
        lang="en",
        text="franka grasp and drop",
    )
    positives = {s: g for s, g in grades.items() if g > 0}
    qrels = Qrels(
        corpus="fake",
        fingerprint="f",
        seed=0,
        config_sha256="c",
        n_folds=N_FOLDS,
        fold_seed=FOLD_SEED,
        pool_scope="split",
        exclude_seed_episode=True,
        n_episodes=len(TEST_EPS) + len(OTHER_EPS),
        n_segments=len(docs),
        episodes_per_split={},
        queries=(lq,),
        query_ids=np.array([lq.query_id] * len(positives), dtype=np.str_),
        segment_ids=np.array(sorted(positives), dtype=np.str_),
        episode_ids=np.array([episode_of(s) for s in sorted(positives)], dtype=np.str_),
        grades=np.array([positives[s] for s in sorted(positives)], dtype=np.int8),
        stats={},
    )
    return backend, stack, qrels, lq, grades


def _split_of_id(segment_id: str) -> str:
    return episode_split(episode_of(segment_id), N_FOLDS, FOLD_SEED)


def test_the_filter_runs_before_rerank_and_pools_are_identical_for_all_rankers() -> None:
    _, stack, qrels, lq, grades = _setup()
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={"model": {RankingProfile.scene_discovery: GradeScorer(grades)}},
    )
    (rec,) = run.records
    assert not rec.empty_pool
    pool_eps = {episode_of(s) for s in rec.pool_ids}
    assert episode_id_of(SEED_EP) not in pool_eps  # the seed episode is dropped
    assert all(_split_of_id(s) == "test" for s in rec.pool_ids)  # held-out episodes only
    assert rec.n_before_filter > len(rec.pool_ids)  # the filter removed other splits
    # every ranker's list is drawn from the SAME pool
    for name, lst in rec.lists.items():
        assert set(lst.ids) <= set(rec.pool_ids), name
    assert set(rec.lists["model"].ids) == set(rec.lists["rrf"].ids)  # no MMR, no cut: same set


def test_a_scorer_that_knows_the_grades_beats_the_planted_bad_rrf_order() -> None:
    _, stack, qrels, lq, grades = _setup()
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={"model": {RankingProfile.scene_discovery: GradeScorer(grades)}},
    )
    pq = build_profile_quality(
        profile="scene_discovery",
        records=run.records,
        dropped=run.dropped,
        cfg=CFG,
        spans=spans(),
        gt=GroundTruthIndex({}),
        tier2=None,
        mask_empty=False,
        div_random=None,
    )
    t1 = pq.block["tier1"]
    assert t1["model"]["ndcg@10"] == pytest.approx(1.0)  # NMS keeps both segments: no overlap
    assert t1["rrf"]["ndcg@10"] < 0.9
    assert t1["model"]["mrr"] == 1.0 and t1["rrf"]["mrr"] < 1.0
    assert t1["model"]["recall_episode@50"] >= t1["rrf"]["recall_episode@50"]
    rows = run.rows["scene_discovery"]
    rrf_rows = [r for r in rows if r[2] == "rrf"]
    assert [r[3] for r in rrf_rows] == list(range(1, len(rrf_rows) + 1))
    assert {r[2] for r in rows} == {"rrf", "rrf_nms_only", "model"}


def test_a_tier2_query_uses_the_same_pipeline_with_the_forced_profile() -> None:
    _, stack, qrels, _, _ = _setup()
    text = "franka grasp"
    tq = Tier2Query("sd-en-01", "en", "scene_discovery", text, query_hash_of(text), {})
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
    assert rec.tier == 2 and rec.cluster == "sd-01" and rec.lang == "en"
    # no seed exclusion on Tier 2, held-out episodes only
    assert all(_split_of_id(s) == "test" for s in rec.pool_ids)
    assert episode_id_of(SEED_EP) in {episode_of(s) for s in rec.pool_ids}


def test_tier2_scene_queries_get_the_video_legs_like_the_collection() -> None:
    """B-30: the harness runs the text-to-video legs of ``video_legs.yaml`` on Tier 2 too."""
    from robosearch.schemas import ParsedSearchPlan, QueryVectorKey

    _, stack, qrels, _, _ = _setup()
    real = stack.orchestrator
    seen: list[tuple[str, ParsedSearchPlan | None]] = []

    class Spy:
        profiles = real.profiles  # type: ignore[attr-defined]

        def search(self, text: str | None = None, **kwargs: Any) -> object:
            seen.append((kwargs["query_id"], kwargs.get("plan")))
            return real.search(text, **kwargs)  # type: ignore[attr-defined]

    stack.orchestrator = Spy()
    specs = [
        ("sd-en-01", "scene_discovery", "franka grasp"),
        ("tm-en-01", "training_data_mining", "clean demos"),
    ]
    tqs = [Tier2Query(i, "en", pr, tx, query_hash_of(tx), {}) for i, pr, tx in specs]
    run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[],
        tier2_queries=tqs,
        tier2_judged={t.query_hash: {} for t in tqs},
        scorers={},
    )
    plans = dict(seen)
    sd = plans["sd-en-01"]
    assert sd is not None and {v.key for v in sd.vector_queries} >= {
        QueryVectorKey.text_to_video_wrist,
        QueryVectorKey.text_to_video_third,
    }
    assert plans["tm-en-01"] is None  # other profiles: the orchestrator routes, as before


def test_a_query_without_any_held_out_candidate_is_an_empty_pool_record() -> None:
    backend, stack, qrels, lq, _ = _setup()
    # the backend only knows episodes of other splits
    only_other = [s for s in backend.docs if _split_of_id(s) != "test"]
    stack.orchestrator = make_orchestrator(  # type: ignore[assignment]
        make_backend(backend.docs.values(), script={"bm25f": hits(*only_other)}),
        reranker=stack.capture,
    )
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={},
    )
    (rec,) = run.records
    assert rec.empty_pool and rec.lists == {} and rec.n_before_filter > 0
    assert run.rows == {}


def test_a_failing_search_is_a_dropped_query_not_a_crash() -> None:
    _, stack, qrels, lq, _ = _setup()

    class Boom:
        profiles = stack.orchestrator.profiles  # type: ignore[attr-defined]

        def search(self, *args: object, **kwargs: object) -> object:
            raise RuntimeError("index unavailable")

    stack.orchestrator = Boom()
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={},
    )
    assert run.records == [] and run.dropped[0].reason.startswith("search_error")
    assert run.dropped[0].profile == "scene_discovery" and run.dropped[0].tier == 1


def test_a_post_processing_that_differs_from_production_is_refused() -> None:
    _, stack, qrels, lq, _ = _setup()
    # an orchestrator whose NMS threshold differs from the one the harness reads would diverge;
    # simulate by capturing, then asking make_display for another threshold
    run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=qrels,
        tier1_queries=[lq],
        tier2_queries=[],
        tier2_judged={},
        scorers={},
    )
    import robosearch.ltr._eval.runner as runner_mod

    original = runner_mod.make_display

    def other(by_id: Mapping[str, CandidatePayload], **kwargs: Any) -> Display:
        inner = original(by_id, **kwargs)

        def display(
            order: Sequence[str], scores: Mapping[str, float] | None, mmr: bool, k: int
        ) -> tuple[str, ...]:
            return tuple(reversed(inner(order, scores, mmr, k)))  # not what production displays

        return display

    runner_mod.make_display = other  # type: ignore[assignment]
    try:
        with pytest.raises(HarnessMismatchError):
            run_evaluation(
                stack,  # type: ignore[arg-type]
                cfg=CFG,
                qrels=qrels,
                tier1_queries=[lq],
                tier2_queries=[],
                tier2_judged={},
                scorers={},
            )
    finally:
        runner_mod.make_display = original


def test_make_display_applies_nms_then_optional_mmr() -> None:
    docs = [
        make_doc(1, episode=1, start_sec=0.0),
        make_doc(2, episode=1, start_sec=0.5),  # IoU 0.6 with the first: suppressed by NMS
        make_doc(3, episode=2, start_sec=0.0),
    ]
    from robosearch.schemas import CandidatePayload

    cands = {d.segment_id: CandidatePayload(segment=d, rrf_score=1.0) for d in docs}
    disp = make_display(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, nms_interval="segment")
    ids = [d.segment_id for d in docs]
    assert disp(ids, None, False, 10) == (ids[0], ids[2])
    assert disp(ids, None, False, 1) == (ids[0],)
    mm = make_display(cands, nms_iou_threshold=0.3, mmr_lambda=0.6, nms_interval="segment")
    with pytest.raises(ValueError, match="scores"):
        mm(ids, None, True, 10)
    assert len(mm(ids, {i: 1.0 for i in ids}, True, 10)) == 2


def test_rrf_nms_only_has_no_mmr_while_the_baseline_has_it_for_training_data_mining() -> None:
    """The diversity reference is RRF + NMS without MMR; the D-025 baseline keeps its MMR."""
    from dataclasses import replace

    _, stack, qrels, lq, _ = _setup()
    mq = LabeledQuery.build(
        profile=RankingProfile.training_data_mining,
        kind="text",
        intent=QueryIntent(failure_mode="none"),
        seed_episode_id=lq.seed_episode_id,
        seed_segment_id=lq.seed_segment_id,
        split="test",
        fold=N_FOLDS - 1,
        ordinal=0,
        lang="en",
        text="clean grasp and lift",
    )
    mq_qrels = replace(
        qrels,
        queries=(mq,),
        query_ids=np.array([mq.query_id] * len(qrels.query_ids), dtype=np.str_),
    )
    run = run_evaluation(
        stack,  # type: ignore[arg-type]
        cfg=CFG,
        qrels=mq_qrels,
        tier1_queries=[mq],
        tier2_queries=[],
        tier2_judged={},
        scorers={},
    )
    (rec,) = run.records
    nms_only = rec.lists["rrf_nms_only"].ids
    assert nms_only == rec.display(rec.pool_ids, None, False, CFG.top_k_eval)  # NMS, no MMR
    assert rec.lists["rrf"].ids != nms_only  # MMR (lambda 0.6) reorders the baseline
    assert set(rec.lists["rrf"].ids) == set(nms_only)  # same pool, same NMS survivors
