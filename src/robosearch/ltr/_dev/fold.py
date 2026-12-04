"""Scoring of the TRAIN or VAL fold over the evaluation stack (ADR-0019 D-1, D-5).

The frozen ``_eval/split.py`` knows only ``test`` and ``val``, so the development tool has its own
loop. It reuses, read-only, the pieces of the harness that define "production recall, default
filters, NMS and MMR": ``plan_tier1`` (the collection's planning rule), the orchestrator's
``candidate_filter`` (the fold's episodes minus the seed episode, applied right after fusion and
before DTW / rerank / post-processing), ``PoolCapture`` (the RRF order and the captured pool),
``make_display`` (the production NMS / MMR) and ``score_tier1_query`` (the metrics of ADR-0009).

Per query ONE search is made; every ranker (``rrf``, ``rrf_nms_only`` and any scorer: the LTR
model, its masked twin, the null rankers) is displayed from the SAME captured pool. The harness'
own RRF list is checked against the orchestrator's displayed list, so a stack that is not the
production one cannot go unnoticed. The test fold is refused here, at the lowest level, whatever
the caller does.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from robosearch.ltr._dev.guards import DevInputError, Fold, check_fold
from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.metrics import episode_of, rrf_positions, stable_order
from robosearch.ltr._eval.quality import Dropped
from robosearch.ltr._eval.runner import (
    HarnessMismatchError,
    ScorerLike,
    StackLike,
    make_display,
    plan_tier1,
)
from robosearch.ltr._eval.scoring import QueryRecord, RankedList, score_tier1_query
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.schemas import RankingProfile

__all__ = ["FoldRun", "Meta", "RankerValues", "ranker_values", "run_fold"]

_log = logging.getLogger(__name__)
Progress = Callable[[int, int, str], None]


@dataclass(frozen=True, slots=True, eq=False)
class FoldRun:
    """The per-query records and the dropped queries of one fold run."""

    records: tuple[QueryRecord, ...]
    dropped: tuple[Dropped, ...] = ()


@dataclass(frozen=True, slots=True)
class Meta:
    """What a query is: profile, seed-episode cluster, kind and language."""

    profile: str
    cluster: str
    kind: str | None
    lang: str | None


@dataclass(frozen=True, slots=True, eq=False)
class RankerValues:
    """Per-query NDCG@10 / MRR of every ranker; a query missing from a ranker's mapping is
    undefined (empty pool) or was not scored by that ranker."""

    ndcg: dict[str, dict[str, float | None]] = field(default_factory=lambda: {})
    mrr: dict[str, dict[str, float | None]] = field(default_factory=lambda: {})
    meta: dict[str, Meta] = field(default_factory=lambda: {})

    def metric(self, name: str) -> dict[str, dict[str, float | None]]:
        if name == "ndcg@10":
            return self.ndcg
        if name == "mrr":
            return self.mrr
        raise ValueError(f"unknown metric {name!r}")


def _keep(qrels: Qrels, seed_episode: str, fold: Fold) -> Callable[[str], bool]:
    cache: dict[str, bool] = {}

    def keep(segment_id: str) -> bool:
        ep = episode_of(segment_id)
        if ep == seed_episode:
            return False
        hit = cache.get(ep)
        if hit is None:
            hit = episode_split(ep, qrels.n_folds, qrels.fold_seed) == fold
            cache[ep] = hit
        return hit

    return keep


def run_fold(
    stack: StackLike,
    *,
    qrels: Qrels,
    queries: Sequence[LabeledQuery],
    fold: str,
    cfg: EvalConfig,
    scorers: Mapping[str, ScorerLike] | None = None,
    scorer_profile: RankingProfile | None = None,
    progress: Progress | None = None,
) -> FoldRun:
    """Run ``queries`` (all of ``fold``) once each and build the lists of every ranker.

    ``scorers`` maps a ranker name to a scorer; with ``scorer_profile`` they apply to the queries
    of that profile only (``None``: to every query). Queries are processed in sorted id order.
    """
    checked = check_fold(fold)
    wrong = sorted(q.query_id for q in queries if q.split != checked)
    if wrong:
        raise DevInputError(f"{len(wrong)} queries are not of the {checked} split: {wrong[0]}")
    records: list[QueryRecord] = []
    dropped: list[Dropped] = []
    ordered = sorted(queries, key=lambda q: q.query_id)
    for n, lq in enumerate(ordered, start=1):
        rec, drop = _one(stack, lq, qrels, checked, cfg, scorers or {}, scorer_profile)
        if rec is not None:
            records.append(rec)
        if drop is not None:
            dropped.append(drop)
        if progress is not None:
            progress(n, len(ordered), f"{lq.profile.value} {lq.query_id}")
    return FoldRun(tuple(records), tuple(dropped))


def _one(
    stack: StackLike,
    lq: LabeledQuery,
    qrels: Qrels,
    fold: Fold,
    cfg: EvalConfig,
    scorers: Mapping[str, ScorerLike],
    scorer_profile: RankingProfile | None,
) -> tuple[QueryRecord | None, Dropped | None]:
    profile = lq.profile
    call, plan_drop = plan_tier1(stack, lq)
    if call is None:
        return None, plan_drop
    keep = _keep(qrels, lq.seed_episode_id, fold)
    try:
        resp = stack.orchestrator.search(
            call.text,
            plan=call.plan,
            profile=call.profile,
            waveform=call.waveform,
            query_id=call.query_id,
            top_k=cfg.top_k_eval,
            candidate_filter=keep,
        )
    except Exception as exc:
        _log.warning("search failed for %s: %s", lq.query_id, exc)
        return None, Dropped(lq.query_id, 1, f"search_error: {type(exc).__name__}", profile.value)
    grades = qrels.positives_of(lq.query_id)
    relevant = frozenset(
        episode_of(s)
        for s, g in grades.items()
        if g >= cfg.relevance_threshold
        and episode_of(s) != lq.seed_episode_id
        and episode_split(episode_of(s), qrels.n_folds, qrels.fold_seed) == fold
    )

    def record(
        pool: tuple[str, ...],
        lists: Mapping[str, RankedList],
        display: Callable[[Sequence[str], Mapping[str, float] | None, bool, int], tuple[str, ...]],
    ) -> QueryRecord:
        return QueryRecord(
            tier=1,
            query_id=lq.query_id,
            profile=profile.value,
            cluster=lq.seed_episode_id,
            pool_ids=pool,
            n_before_filter=resp.n_fused_before_filter,
            lists=lists,
            display=display,
            kind=lq.kind,
            lang=lq.lang,
            grade_of=grades,
            relevant_episodes=relevant,
            param_targets=dict(lq.param_targets),
            seed_episode=lq.seed_episode_id,
            notes=call.notes,
        )

    captured = stack.capture.take(lq.query_id)
    if captured is None or not captured.candidates:
        return record((), {}, lambda order, scores, mmr, k: ()), None
    pool = [c.segment_id for c in captured.candidates]
    bad = [s for s in pool if not keep(s)]
    if bad:
        raise HarnessMismatchError(f"query {lq.query_id}: candidates outside the fold: {bad[:3]}")
    settings = stack.orchestrator.profiles.get(profile)
    by_id = {c.segment_id: c for c in captured.candidates}
    rrf_scores = {c.segment_id: float(c.rrf_score) for c in captured.candidates}
    display = make_display(
        by_id,
        nms_iou_threshold=settings.nms_iou_threshold,
        mmr_lambda=settings.mmr_lambda,
        nms_interval=settings.nms_interval,
    )
    k = cfg.top_k_eval
    mmr_on = settings.mmr_lambda < 1.0
    base_ids = display(pool, rrf_scores, mmr_on, k)
    if base_ids != resp.displayed_ids:
        raise HarnessMismatchError(
            f"query {lq.query_id}: the dev loop's RRF list differs from the orchestrator's "
            "displayed list (NMS / MMR / top-K are not the production ones)"
        )
    nms_only = display(pool, None, False, k)
    lists: dict[str, RankedList] = {
        "rrf": RankedList(base_ids, tuple(rrf_scores[i] for i in base_ids)),
        "rrf_nms_only": RankedList(nms_only, tuple(rrf_scores[i] for i in nms_only)),
    }
    if scorers and (scorer_profile is None or scorer_profile is profile):
        pos = rrf_positions(pool)
        for name in sorted(scorers):
            scores = scorers[name].scores(captured.ctx, captured.candidates)
            order = stable_order(pool, scores, pos)
            ids = display(order, scores, mmr_on, k)
            lists[name] = RankedList(ids, tuple(scores[i] for i in ids))
    return record(tuple(pool), lists, display), None


def ranker_values(run: FoldRun, cfg: EvalConfig) -> RankerValues:
    """Per-query NDCG@10 and MRR of every ranker of ``run`` (empty-pool queries have no value)."""
    out = RankerValues()
    for rec in run.records:
        out.meta[rec.query_id] = Meta(rec.profile, rec.cluster, rec.kind, rec.lang)
        if rec.empty_pool:
            continue
        score = score_tier1_query(rec, cfg)
        for name in rec.lists:
            out.ndcg.setdefault(name, {})[rec.query_id] = score.ndcg[name]
            out.mrr.setdefault(name, {})[rec.query_id] = score.mrr[name]
    return out
