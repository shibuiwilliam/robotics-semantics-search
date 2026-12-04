"""The evaluation runner: queries -> identical pools -> every ranker's displayed list (ADR-0009 D1).

Every query goes through ONE ``SearchOrchestrator.search`` call with production recall settings, the
profile forced, the held-out filter as ``candidate_filter`` (applied right after RRF fusion, BEFORE
DTW, rerank and post-processing) and ``top_k = 50``. The reranker injected into that orchestrator is
:class:`PoolCapture`: it returns the RRF order (so the orchestrator's own displayed list IS the
``IdentityReranker`` baseline with the same NMS / MMR) and keeps the context and the post-DTW
candidates it saw. The model and the masked model then score exactly those captured candidates with
the real ``LTRReranker`` (``compute_features`` from the logged query vectors, LightGBM), and every
list is shaped by the production ``postprocess_detailed`` with the profile's own NMS / MMR settings.
Running the stack once instead of three times makes "identical pools" true by construction (and
costs a third of the recall); the harness asserts that its own baseline list equals the
orchestrator's displayed list.

Nothing here writes to disk and no logger is attached to any reranker.

``held_out="corpus"`` is the gate-set mode of ADR-0013 D-8: EVERY episode of the corpus is held out
(only a Tier 1 query's seed episode is removed), queries of every split are evaluated and the qrels
must be corpus-scoped. The default ``split`` keeps the ADR-0009 held-out fold.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._collect.calls import (
    CollectCall,
    CollectCallError,
    RouterLike,
    plan_call,
    plan_text_query,
)
from robosearch.ltr._collect.calls import WaveformMaker as WaveformMakerT
from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.metrics import Display, episode_of, rrf_positions, stable_order
from robosearch.ltr._eval.quality import Dropped
from robosearch.ltr._eval.report import ListRow
from robosearch.ltr._eval.scoring import QueryRecord, RankedList
from robosearch.ltr._eval.split import EvalSplit, SplitError, check_split_inputs
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._labels.tier1_splits import episode_split
from robosearch.ltr._nulls.random_family import random_scores
from robosearch.ltr.features import compute_features
from robosearch.ltr.ranker import LTRReranker, RankerConfig
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    CandidatePayload,
    ParsedSearchPlan,
    RankingProfile,
)
from robosearch.schemas.ltr import feature_names
from robosearch.schemas.search import Waveform
from robosearch.search._orchestrator.config import ProfilesConfig, SimilarConfig
from robosearch.search.orchestrator import SearchResponse
from robosearch.search.postprocess import (
    IntervalKey,
    matched_interval_key,
    postprocess_detailed,
    segment_interval_key,
)
from robosearch.search.ranker import QueryContext, RerankedCandidate

__all__ = [
    "EVENT_QUERY_NOTE",
    "HarnessMismatchError",
    "HeldOut",
    "ModelScorer",
    "PlanStackLike",
    "PoolCapture",
    "RandomScorer",
    "RunResult",
    "ScorerLike",
    "SearchLike",
    "SharedFeatureCache",
    "SharedModelScorer",
    "StackLike",
    "make_display",
    "plan_tier1",
    "run_evaluation",
    "split_plannable",
]

HeldOut = Literal["split", "corpus"]
_log = logging.getLogger(__name__)
EVENT_QUERY_NOTE: Final[str] = "plan:event_query"
"""Note of a Tier 2 record whose routed plan has an event query (report-only diagnostics, D-4)."""
RANKER_CONFIG: Final[RankerConfig] = RankerConfig(
    log_only=False, on_missing_model="raise", on_model_error="raise", reaper_interval_sec=0.0
)


class HarnessMismatchError(RuntimeError):
    """The harness' own baseline list differs from the orchestrator's displayed list, or a pool
    contains a candidate outside the held-out set (the filter-before-rerank invariant broke)."""


class SearchLike(Protocol):
    """The part of ``SearchOrchestrator`` the runner calls."""

    @property
    def profiles(self) -> ProfilesConfig: ...

    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        top_k: int | None = None,
        profile: RankingProfile | str | None = None,
        waveform: Waveform | None = None,
        query_id: str | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
    ) -> SearchResponse: ...


class PlanStackLike(Protocol):
    """The planning part of a stack (router, similar settings, waveform maker)."""

    @property
    def router(self) -> RouterLike: ...
    @property
    def similar(self) -> SimilarConfig: ...
    @property
    def waveform_maker(self) -> WaveformMakerT | None: ...


class StackLike(Protocol):
    """What the runner needs from an opened stack (the real one or a test fake)."""

    @property
    def orchestrator(self) -> SearchLike: ...
    @property
    def capture(self) -> PoolCapture: ...
    @property
    def router(self) -> RouterLike: ...
    @property
    def similar(self) -> SimilarConfig: ...
    @property
    def waveform_maker(self) -> WaveformMakerT | None: ...


# ----------------------------------------------------------------------------------- capture
@dataclass(frozen=True, slots=True, eq=False)
class Captured:
    ctx: QueryContext
    candidates: tuple[CandidatePayload, ...]  # RRF order (identity order), post-DTW


class PoolCapture:
    """A ``Reranker`` that keeps the RRF order and records what it was given (per query id)."""

    def __init__(self) -> None:
        self._seen: dict[str, Captured] = {}

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        ids = [c.segment_id for c in candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate candidate ids")
        ordered = sorted(candidates, key=lambda c: (-c.rrf_score, c.segment_id))
        self._seen[ctx.query_id] = Captured(ctx, tuple(ordered))
        return [RerankedCandidate(c.segment_id, c.rrf_score) for c in ordered]

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        return None

    def take(self, query_id: str) -> Captured | None:
        """The capture of ``query_id`` (removed); ``None`` when the pool was empty."""
        return self._seen.pop(query_id, None)


class ScorerLike(Protocol):
    """What the runner needs from a model scorer (:class:`ModelScorer` or a test fake)."""

    def scores(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> dict[str, float]: ...


class ModelScorer:
    """Scores captured candidates with a trained model through the real ``LTRReranker``."""

    def __init__(self, model: TrainedModel) -> None:
        self.profile = model.profile
        self._reranker = LTRReranker(
            models={model.profile: model}, logger=None, config=RANKER_CONFIG
        )

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        ranked = self._reranker.rerank(ctx, candidates)
        return {r.candidate_id: float(r.score) for r in ranked}

    def close(self) -> None:
        self._reranker.close()


class SharedFeatureCache:
    """The feature matrix of the LAST scored query, shared by many scorers (the 99 null models of
    condition Z score the same candidates: the features are computed once, with the production
    ``compute_features``, in the row order of the candidates)."""

    def __init__(self) -> None:
        self._key: tuple[str, tuple[str, ...]] | None = None
        self._matrix: NDArray[np.float64] | None = None

    def matrix(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> NDArray[np.float64]:
        key = (ctx.query_id, tuple(c.segment_id for c in candidates))
        if self._matrix is None or key != self._key:
            names = feature_names()
            out = np.empty((len(candidates), len(names)), dtype=np.float64)
            for row, candidate in enumerate(candidates):
                feats = compute_features(ctx, candidate)
                out[row] = [feats[name] for name in names]
            self._key, self._matrix = key, out
        return self._matrix


class SharedModelScorer:
    """Scores captured candidates with one model from a :class:`SharedFeatureCache`.

    Numerically the same as :class:`ModelScorer` (same features, same ``predict``); many of them
    over one cache cost one feature computation per query instead of one per model.
    """

    def __init__(self, model: TrainedModel, cache: SharedFeatureCache) -> None:
        self.profile = model.profile
        self._model = model
        self._cache = cache

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        raw = np.asarray(self._model.predict(self._cache.matrix(ctx, candidates)), dtype=np.float64)
        if raw.shape != (len(candidates),) or not bool(np.isfinite(raw).all()):
            raise ValueError(
                "a null model returned a score vector of the wrong shape or not finite"
            )
        return {c.segment_id: float(v) for c, v in zip(candidates, raw, strict=True)}

    def close(self) -> None:
        return None


class RandomScorer:
    """The random null ranker of one seed (``ltr._nulls.random_family``): a hash of the pair."""

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        ids = [c.segment_id for c in candidates]
        values = random_scores(self.seed, [(ctx.query_id, i) for i in ids])
        return {i: float(v) for i, v in zip(ids, values, strict=True)}

    def close(self) -> None:
        return None


# ------------------------------------------------------------------------------------ display
def make_display(
    by_id: Mapping[str, CandidatePayload],
    *,
    nms_iou_threshold: float,
    mmr_lambda: float,
    nms_interval: str,
) -> Display:
    """The production NMS (+ MMR when asked and ``mmr_lambda < 1``) as a ``Display``."""
    nms_key: IntervalKey = (
        matched_interval_key if nms_interval == "matched" else segment_interval_key
    )

    def display(
        order: Sequence[str], scores: Mapping[str, float] | None, mmr: bool, k: int
    ) -> tuple[str, ...]:
        lam = mmr_lambda if mmr else 1.0
        if lam < 1.0 and scores is None:
            raise ValueError("MMR needs the ranker's scores")
        result = postprocess_detailed(
            [by_id[i] for i in order],
            nms_iou_threshold=nms_iou_threshold,
            mmr_lambda=lam,
            k=k,
            scores=scores,
            nms_key=nms_key,
        )
        return result.displayed_ids

    return display


# --------------------------------------------------------------------------------- the runner
@dataclass(slots=True)
class RunResult:
    records: list[QueryRecord] = field(default_factory=lambda: [])
    dropped: list[Dropped] = field(default_factory=lambda: [])
    rows: dict[str, list[ListRow]] = field(default_factory=lambda: {})  # per profile
    seconds: float = 0.0
    pool_episodes: dict[str, set[str]] = field(default_factory=lambda: {})  # per profile


Progress = Callable[[int, int, str], None]


@dataclass(frozen=True, slots=True)
class _Meta:
    """Identity and labels of one query (everything of a ``QueryRecord`` but the lists)."""

    tier: int
    query_id: str
    profile: str
    cluster: str
    kind: str | None = None
    lang: str | None = None
    grade_of: Mapping[str, int] = field(default_factory=lambda: {})
    relevant_episodes: frozenset[str] = frozenset()
    param_targets: Mapping[str, float | str] = field(default_factory=lambda: {})
    seed_episode: str | None = None
    judged: Mapping[str, int] = field(default_factory=lambda: {})
    intended_ranges: Mapping[str, Sequence[float]] = field(default_factory=lambda: {})
    notes: tuple[str, ...] = ()

    def record(
        self,
        pool_ids: tuple[str, ...],
        n_before_filter: int,
        lists: Mapping[str, RankedList],
        display: Display,
    ) -> QueryRecord:
        return QueryRecord(
            tier=self.tier,
            query_id=self.query_id,
            profile=self.profile,
            cluster=self.cluster,
            pool_ids=pool_ids,
            n_before_filter=n_before_filter,
            lists=lists,
            display=display,
            kind=self.kind,
            lang=self.lang,
            grade_of=self.grade_of,
            relevant_episodes=self.relevant_episodes,
            param_targets=self.param_targets,
            seed_episode=self.seed_episode,
            judged=self.judged,
            intended_ranges=self.intended_ranges,
            notes=self.notes,
        )


def _held_out_filter(
    qrels: Qrels, seed_episode: str | None, split: EvalSplit = "test", held_out: HeldOut = "split"
) -> Callable[[str], bool]:
    """Keeps the candidates of the episodes of ``split`` (minus the seed episode); in ``corpus``
    mode every episode but the seed episode."""
    cache: dict[str, bool] = {}
    if held_out == "corpus":
        return lambda segment_id: episode_of(segment_id) != seed_episode

    def keep(segment_id: str) -> bool:
        ep = episode_of(segment_id)
        if ep == seed_episode:
            return False
        hit = cache.get(ep)
        if hit is None:
            hit = episode_split(ep, qrels.n_folds, qrels.fold_seed) == split
            cache[ep] = hit
        return hit

    return keep


def _lists_for(
    captured: Captured,
    profile: RankingProfile,
    stack: StackLike,
    scorers: Mapping[str, Mapping[RankingProfile, ScorerLike]],
    resp: SearchResponse,
    cfg: EvalConfig,
) -> tuple[dict[str, RankedList], Display]:
    settings = stack.orchestrator.profiles.get(profile)
    by_id = {c.segment_id: c for c in captured.candidates}
    pool = [c.segment_id for c in captured.candidates]
    rrf_pos = rrf_positions(pool)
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
            f"query {captured.ctx.query_id}: the harness' RRF list differs from the orchestrator's "
            "displayed list (NMS / MMR / top-K are not the production ones)"
        )
    lists: dict[str, RankedList] = {
        "rrf": RankedList(base_ids, tuple(rrf_scores[i] for i in base_ids)),
        "rrf_nms_only": RankedList(
            (nms_only := display(pool, None, False, k)), tuple(rrf_scores[i] for i in nms_only)
        ),
    }
    for name, by_profile in scorers.items():
        scorer = by_profile.get(profile)
        if scorer is None:
            continue
        scores = scorer.scores(captured.ctx, captured.candidates)
        order = stable_order(pool, scores, rrf_pos)
        ids = display(order, scores, mmr_on, k)
        lists[name] = RankedList(ids, tuple(scores[i] for i in ids))
    return lists, display


def run_evaluation(
    stack: StackLike,
    *,
    cfg: EvalConfig,
    qrels: Qrels,
    tier1_queries: Sequence[LabeledQuery],
    tier2_queries: Sequence[Tier2Query],
    tier2_judged: Mapping[str, Mapping[str, int]],
    scorers: Mapping[str, Mapping[RankingProfile, ScorerLike]],
    progress: Progress | None = None,
    split: EvalSplit = "test",
    held_out: HeldOut = "split",
) -> RunResult:
    """Run every query once and build the ranked lists of all rankers (see the module docstring).

    ``scorers`` maps a ranker name (``model`` / ``masked``) to its per-profile scorers; a profile
    without a scorer simply has no list for that ranker. Queries are processed in sorted id order.
    ``split`` is the fold whose episodes are the candidates (``test``, or ``val`` for a sweep);
    ``tier1_queries`` must be the queries of that split, and a ``val`` run refuses Tier 2 queries.
    ``held_out="corpus"`` (gate sets): see the module docstring; it refuses split-scoped qrels.
    """
    check_split_inputs(split, bool(tier2_queries) or bool(tier2_judged))
    if held_out == "corpus":
        if qrels.pool_scope != "corpus" or split != "test":
            raise SplitError("the corpus mode needs corpus-scoped Tier 1 qrels and no val split")
    else:
        wrong = sorted(q.query_id for q in tier1_queries if q.split != split)
        if wrong:
            raise SplitError(
                f"{len(wrong)} Tier 1 queries are not of the {split} split: {wrong[0]}"
            )
    out = RunResult()
    t0 = time.perf_counter()
    jobs: list[tuple[int, str]] = [
        (1, q.query_id) for q in sorted(tier1_queries, key=lambda q: q.query_id)
    ]
    jobs += [(2, q.query_id) for q in sorted(tier2_queries, key=lambda q: q.query_id)]
    t1_by_id = {q.query_id: q for q in tier1_queries}
    t2_by_id = {q.query_id: q for q in tier2_queries}
    for n, (tier, qid) in enumerate(jobs, start=1):
        if tier == 1:
            lq = t1_by_id[qid]
            profile = lq.profile
            _one_tier1(stack, lq, qrels, cfg, scorers, out, split, held_out)
        else:
            tq = t2_by_id[qid]
            profile = RankingProfile(tq.profile)
            _one_tier2(stack, tq, qrels, tier2_judged, cfg, scorers, out, held_out)
        if progress is not None:
            progress(n, len(jobs), f"tier{tier} {profile.value} {qid}")
    out.seconds = time.perf_counter() - t0
    return out


def _record_rows(
    out: RunResult,
    tier: int,
    profile: str,
    qid: str,
    lists: Mapping[str, RankedList],
    grade: Callable[[str], int | None],
) -> None:
    rows = out.rows.setdefault(profile, [])
    for ranker in sorted(lists):
        lst = lists[ranker]
        for rank, (sid, score) in enumerate(zip(lst.ids, lst.scores, strict=True), start=1):
            rows.append((tier, qid, ranker, rank, sid, float(score), grade(sid)))


def plan_tier1(
    stack: PlanStackLike, lq: LabeledQuery
) -> tuple[CollectCall, None] | tuple[None, Dropped]:
    """Plan one Tier 1 query, or return the ``plan_error`` drop of the quality run.

    The ONE planning rule of the quality and the latency run: a query that cannot be planned (no
    text and no usable waveform, a router or waveform failure) is a ``plan_error``, never a crash.
    """
    profile = lq.profile
    try:
        call = plan_call(
            lq, router=stack.router, similar=stack.similar, waveform_maker=stack.waveform_maker
        )
    except CollectCallError as exc:
        return None, Dropped(lq.query_id, 1, f"plan_error: {exc}", profile.value)
    except Exception as exc:  # a router / waveform failure of one query must not end the run
        _log.warning("plan failed for %s: %s", lq.query_id, exc)
        return None, Dropped(lq.query_id, 1, f"plan_error: {type(exc).__name__}", profile.value)
    return call, None


def split_plannable(
    stack: PlanStackLike, queries: Sequence[LabeledQuery]
) -> tuple[list[LabeledQuery], list[Dropped]]:
    """``queries`` that can be planned (order kept) and the ``plan_error`` drops of the others."""
    plannable: list[LabeledQuery] = []
    dropped: list[Dropped] = []
    for q in queries:
        call, drop = plan_tier1(stack, q)
        if call is None:
            assert drop is not None
            dropped.append(drop)
        else:
            plannable.append(q)
    return plannable, dropped


def _one_tier1(
    stack: StackLike,
    lq: LabeledQuery,
    qrels: Qrels,
    cfg: EvalConfig,
    scorers: Mapping[str, Mapping[RankingProfile, ScorerLike]],
    out: RunResult,
    split: EvalSplit = "test",
    held_out: HeldOut = "split",
) -> None:
    profile = lq.profile
    call, plan_drop = plan_tier1(stack, lq)
    if call is None:
        assert plan_drop is not None
        out.dropped.append(plan_drop)
        return
    keep = _held_out_filter(qrels, lq.seed_episode_id, split, held_out)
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
        out.dropped.append(
            Dropped(lq.query_id, 1, f"search_error: {type(exc).__name__}", profile.value)
        )
        _log.warning("search failed for %s: %s", lq.query_id, exc)
        return
    grades = qrels.positives_of(lq.query_id)
    relevant_eps = frozenset(
        episode_of(s)
        for s, g in grades.items()
        if g >= cfg.relevance_threshold
        and episode_of(s) != lq.seed_episode_id
        and (
            held_out == "corpus"
            or episode_split(episode_of(s), qrels.n_folds, qrels.fold_seed) == split
        )
    )
    base = _Meta(
        tier=1,
        query_id=lq.query_id,
        profile=profile.value,
        cluster=lq.seed_episode_id,
        kind=lq.kind,
        lang=lq.lang,
        grade_of=grades,
        relevant_episodes=relevant_eps,
        param_targets=dict(lq.param_targets),
        seed_episode=lq.seed_episode_id,
        notes=call.notes,
    )
    _finish(stack, resp, profile, cfg, scorers, out, base, grades.get, keep)


def _one_tier2(
    stack: StackLike,
    tq: Tier2Query,
    qrels: Qrels,
    judged_by_hash: Mapping[str, Mapping[str, int]],
    cfg: EvalConfig,
    scorers: Mapping[str, Mapping[RankingProfile, ScorerLike]],
    out: RunResult,
    held_out: HeldOut = "split",
) -> None:
    profile = RankingProfile(tq.profile)
    keep = _held_out_filter(qrels, None, held_out=held_out)
    try:
        # same text-to-video legs rule as the collection (B-30); None = the orchestrator routes
        plan = plan_text_query(stack.router, tq.text, profile)
        resp = stack.orchestrator.search(
            tq.text,
            plan=plan,
            profile=profile,
            query_id=tq.query_id,
            top_k=cfg.top_k_eval,
            candidate_filter=keep,
        )
    except Exception as exc:
        out.dropped.append(
            Dropped(tq.query_id, 2, f"search_error: {type(exc).__name__}", profile.value)
        )
        _log.warning("search failed for %s: %s", tq.query_id, exc)
        return
    judged = dict(judged_by_hash.get(tq.query_hash, {}))
    ranges = cast("Mapping[str, Sequence[float]]", tq.intended.get("ranges") or {})
    base = _Meta(
        tier=2,
        query_id=tq.query_id,
        profile=profile.value,
        cluster=tq.cluster,
        lang=tq.lang,
        judged=judged,
        intended_ranges={str(k): tuple(float(x) for x in v) for k, v in ranges.items()},
        notes=(EVENT_QUERY_NOTE,) if _has_event_query(resp) else (),
    )
    _finish(stack, resp, profile, cfg, scorers, out, base, judged.get, keep)


def _has_event_query(resp: SearchResponse) -> bool:
    """Whether the routed plan of the response has an event query (never raises)."""
    plan: object = getattr(resp, "plan", None)
    return getattr(plan, "event_query", None) is not None


def _finish(
    stack: StackLike,
    resp: SearchResponse,
    profile: RankingProfile,
    cfg: EvalConfig,
    scorers: Mapping[str, Mapping[RankingProfile, ScorerLike]],
    out: RunResult,
    base: _Meta,
    grade: Callable[[str], int | None],
    keep: Callable[[str], bool],
) -> None:
    qid = base.query_id
    captured = stack.capture.take(qid)
    if captured is None or not captured.candidates:
        out.records.append(
            base.record((), resp.n_fused_before_filter, {}, lambda order, scores, mmr, k: ())
        )
        return
    pool = [c.segment_id for c in captured.candidates]
    bad = [s for s in pool if not keep(s)]
    if bad:
        raise HarnessMismatchError(f"query {qid}: candidates outside the held-out set: {bad[:3]}")
    lists, display = _lists_for(captured, profile, stack, scorers, resp, cfg)
    out.records.append(base.record(tuple(pool), resp.n_fused_before_filter, lists, display))
    out.pool_episodes.setdefault(profile.value, set()).update(episode_of(s) for s in pool)
    _record_rows(out, base.tier, profile.value, qid, lists, grade)
