"""The two session streams of the simulator (ADR-0008 D-9).

**Feedback sessions** search, look at the hits, act per the click model on the ground-truth grades
and post the actions to ``/v1/feedback``. **Swap sessions** search, exchange the items at displayed
ranks 1 and ``r`` (``r`` uniform in ``1..min(max_rank, n)``) in what the user sees, record whether
the server's rank-1 item was clicked, and post NOTHING: the presented rank differs from the rank
the server recorded.

Determinism: every random draw comes from ``np.random.default_rng([seed, stream, ...])`` keyed by
the session itself, so the behaviour is a function of the configuration and of what the server
answers, independent of resumes. Server query ids differ between runs; event ids are derived from
them (a resubmission is a ``duplicate``, never a second label).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

import numpy as np

from robosearch.ltr._collect.calls import CollectCallError
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier3_clicks import ClickModel, SimulatedActions, simulate_actions
from robosearch.ltr._logging.layout import scrub_message
from robosearch.ltr._simulation.config import SimulatorConfig
from robosearch.ltr._simulation.journal import (
    FeedbackDone,
    FeedbackSearch,
    SessionError,
    SessionJournal,
    SwapSession,
)
from robosearch.ltr._simulation.transport import (
    ApiTransport,
    SearchFailedError,
    SearchReply,
    SimulationError,
    post_events,
    search,
)
from robosearch.ltr._simulation.world import GradeBook, PlanOf, QueryPool, search_body
from robosearch.schemas import (
    MAX_FEEDBACK_BATCH,
    FeedbackAction,
    FeedbackStatus,
    FeedbackSubmission,
    RankingProfile,
)

__all__ = [
    "STREAM_CODES",
    "Progress",
    "Stream",
    "StreamContext",
    "events_of",
    "feedback_key",
    "run_feedback_stream",
    "run_swap_stream",
    "swap_key",
]

Stream = Literal["feedback", "swap"]
Progress = Callable[[Stream, int, int], None]
"""``(stream, sessions finished, sessions planned)``."""

STREAM_CODES: Final[Mapping[str, int]] = {
    "query_order": 1,
    "clicks": 2,
    "watch": 3,
    "swap": 4,
    "bootstrap": 5,
}
"""Second element of every seed sequence ``[run seed, code, ...]``."""

_MIN_TOLERATED_FAILURES: Final[int] = 3
_ACKNOWLEDGED: Final[frozenset[FeedbackStatus]] = frozenset(
    {FeedbackStatus.accepted, FeedbackStatus.duplicate}
)


@dataclass(slots=True)
class StreamContext:
    """What both streams need; ``records`` are the journal records of earlier invocations."""

    config: SimulatorConfig
    click_model: ClickModel
    min_play_sec: float
    pool: QueryPool
    grades: GradeBook
    plan_of: PlanOf
    transport: ApiTransport
    journal: SessionJournal
    records: Sequence[object] = field(default_factory=lambda: [])
    progress: Progress | None = None


def feedback_key(profile: RankingProfile, index: int) -> str:
    return f"feedback:{profile.value}:{index:06d}"


def swap_key(attempt: int) -> str:
    return f"swap:{attempt:07d}"


class _FailureBudget:
    def __init__(self, share: float, planned: int) -> None:
        self.limit = max(_MIN_TOLERATED_FAILURES, math.floor(share * planned))
        self.count = 0

    def add(self, message: str) -> None:
        self.count += 1
        if self.count > self.limit:
            raise SimulationError(
                f"{self.count} searches failed (more than {self.limit} tolerated); last: {message}"
            )


def _event_id(query_id: str, segment_id: str, action: FeedbackAction) -> str:
    text = f"{query_id}|{segment_id}|{action.value}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def events_of(
    query_id: str,
    segment_ids: Sequence[str],
    actions: SimulatedActions,
    rng: np.random.Generator,
    *,
    min_play_sec: float,
    long_play_max_sec: float,
) -> tuple[FeedbackSubmission, ...]:
    """The events of the simulated actions, in rank order (play, bookmark, export).

    A click is a play: ``watched_sec`` uniform in ``[min_play_sec, long_play_max_sec]`` for a long
    play, in ``[0, min_play_sec)`` otherwise (millisecond grid). One uniform is drawn per shown
    item whatever happens, so watch times do not depend on the other items' outcomes.
    """
    if long_play_max_sec < min_play_sec:
        raise ValueError("long_play_max_sec must be at least min_play_sec")
    u = rng.random(len(segment_ids))
    out: list[FeedbackSubmission] = []
    for i, segment_id in enumerate(segment_ids):
        acted: list[tuple[FeedbackAction, float | None]] = []
        if bool(actions.clicked[i]):
            if bool(actions.long_play[i]):
                span = long_play_max_sec - min_play_sec
                watched = max(
                    min_play_sec, math.floor((min_play_sec + float(u[i]) * span) * 1000.0) / 1000.0
                )
            else:
                watched = math.floor(float(u[i]) * min_play_sec * 1000.0) / 1000.0
            acted.append((FeedbackAction.play, watched))
        if bool(actions.bookmarked[i]):
            acted.append((FeedbackAction.bookmark, None))
        if bool(actions.exported[i]):
            acted.append((FeedbackAction.export, None))
        out.extend(
            FeedbackSubmission(
                event_id=_event_id(query_id, segment_id, action),
                query_id=query_id,
                segment_id=segment_id,
                action=action,
                watched_sec=watched_sec,
            )
            for action, watched_sec in acted
        )
    return tuple(out)


def _search(ctx: StreamContext, query: LabeledQuery) -> SearchReply:
    body = search_body(ctx.plan_of(query), ctx.config.top_k)
    return search(ctx.transport, body, query.profile)


def _error(
    ctx: StreamContext, key: str, query: LabeledQuery, exc: Exception, *, retry: bool
) -> None:
    ctx.journal.append(
        SessionError(
            key=key,
            profile=query.profile,
            tier1_query_id=query.query_id,
            message=scrub_message(f"{type(exc).__name__}: {exc}", 300),
            retry=retry,
        ),
        durable=False,
    )


def _post(ctx: StreamContext, events: Sequence[FeedbackSubmission]) -> list[FeedbackStatus]:
    statuses: list[FeedbackStatus] = []
    for lo in range(0, len(events), MAX_FEEDBACK_BATCH):
        statuses.extend(post_events(ctx.transport, events[lo : lo + MAX_FEEDBACK_BATCH]))
    return statuses


def _done(ctx: StreamContext, key: str, query_id: str, statuses: Sequence[FeedbackStatus]) -> None:
    refused = sorted({s.value for s in statuses if s not in _ACKNOWLEDGED})
    if refused:
        raise SimulationError(
            f"the server refused events of query {query_id}: {', '.join(refused)} "
            "(unknown_query: its impression was dropped or the sink restarted without it)"
        )
    counts: dict[str, int] = {}
    for status in statuses:
        counts[status.value] = counts.get(status.value, 0) + 1
    ctx.journal.append(FeedbackDone(key=key, query_id=query_id, statuses=counts), durable=False)


# ------------------------------------------------------------------------------ feedback
def run_feedback_stream(ctx: StreamContext) -> None:
    """Run every unfinished feedback session (profiles interleaved)."""
    cfg = ctx.config
    done = {r.key for r in ctx.records if isinstance(r, FeedbackDone)}
    failed = {r.key for r in ctx.records if isinstance(r, SessionError) and not r.retry}
    pending = {r.key: r for r in ctx.records if isinstance(r, FeedbackSearch) and r.key not in done}
    profiles = [p for p in RankingProfile if p in cfg.feedback.profiles]
    planned = cfg.feedback.sessions_per_profile * len(profiles)
    budget = _FailureBudget(cfg.max_failed_share, planned)
    orders: dict[tuple[int, int], np.ndarray[tuple[int], np.dtype[np.int64]]] = {}
    finished = 0
    for index in range(cfg.feedback.sessions_per_profile):
        for profile in profiles:
            key = feedback_key(profile, index)
            finished += 1
            if key in done or key in failed:
                continue
            code = list(RankingProfile).index(profile)
            earlier = pending.get(key)
            if earlier is not None and _resume(ctx, earlier):
                continue
            pool = ctx.pool[profile]
            epoch, slot = divmod(index, len(pool))
            order = orders.get((code, epoch))
            if order is None:
                rng = np.random.default_rng([cfg.seed, STREAM_CODES["query_order"], code, epoch])
                order = orders[(code, epoch)] = rng.permutation(len(pool))
            _feedback_session(ctx, key, pool[int(order[slot])], code, index, budget)
            if ctx.progress is not None:
                ctx.progress("feedback", finished, planned)


def _resume(ctx: StreamContext, earlier: FeedbackSearch) -> bool:
    """Send the journaled events of an unacknowledged session again. False: run it afresh
    (the server no longer knows the impression, so no event of it was ever stored)."""
    statuses = _post(ctx, earlier.events)
    if statuses and all(s is FeedbackStatus.unknown_query for s in statuses):
        return False
    _done(ctx, earlier.key, earlier.query_id, statuses)
    return True


def _feedback_session(
    ctx: StreamContext,
    key: str,
    query: LabeledQuery,
    profile_code: int,
    index: int,
    budget: _FailureBudget,
) -> None:
    cfg = ctx.config
    try:
        reply = _search(ctx, query)
    except CollectCallError as exc:  # deterministic: nothing searchable in this query
        _error(ctx, key, query, exc, retry=False)
        return
    except SearchFailedError as exc:
        _error(ctx, key, query, exc, retry=exc.retryable)
        budget.add(str(exc))
        return
    ids = reply.segment_ids
    seq = [cfg.seed, STREAM_CODES["clicks"], profile_code, index]
    actions = simulate_actions(
        ctx.grades.grades(query, ids),
        np.arange(1, len(ids) + 1, dtype=np.int64),
        np.random.default_rng(seq),
        ctx.click_model,
    )
    watch = [cfg.seed, STREAM_CODES["watch"], profile_code, index]
    events = events_of(
        reply.query_id,
        ids,
        actions,
        np.random.default_rng(watch),
        min_play_sec=ctx.min_play_sec,
        long_play_max_sec=cfg.feedback.long_play_max_sec,
    )
    ctx.journal.append(
        FeedbackSearch(
            key=key,
            query_id=reply.query_id,
            profile=query.profile,
            tier1_query_id=query.query_id,
            seed_episode_id=query.seed_episode_id,
            model_version=reply.model_version,
            segment_ids=ids,
            events=events,
        ),
        durable=True,  # write-ahead: the seed is on record before any label can exist
    )
    _done(ctx, key, reply.query_id, _post(ctx, events))


# ------------------------------------------------------------------------------ swaps
def run_swap_stream(ctx: StreamContext) -> None:
    """Collect ``swap.impressions`` counted randomised impressions (bounded attempts)."""
    cfg = ctx.config
    swap = cfg.swap
    queries = [q for p in RankingProfile if p in swap.profiles for q in ctx.pool[p]]
    earlier = [r for r in ctx.records if isinstance(r, SwapSession)]
    seen = {r.attempt for r in earlier}
    seen |= {
        int(r.key.rpartition(":")[2])
        for r in ctx.records
        if isinstance(r, SessionError) and not r.retry and r.key.startswith("swap:")
    }
    counted = sum(r.counted for r in earlier)
    limit = math.ceil(swap.impressions * swap.max_attempts_factor)
    budget = _FailureBudget(cfg.max_failed_share, swap.impressions)
    attempt = -1
    while counted < swap.impressions and attempt + 1 < limit:
        attempt += 1
        if attempt in seen:
            continue
        key = swap_key(attempt)
        rng = np.random.default_rng([cfg.seed, STREAM_CODES["swap"], attempt])
        query = queries[int(rng.integers(len(queries)))]
        try:
            reply = _search(ctx, query)
        except CollectCallError as exc:
            _error(ctx, key, query, exc, retry=False)
            continue
        except SearchFailedError as exc:
            _error(ctx, key, query, exc, retry=exc.retryable)
            budget.add(str(exc))
            continue
        record = _swap_session(ctx, key, attempt, query, reply, rng)
        ctx.journal.append(record, durable=False)
        counted += record.counted
        if ctx.progress is not None:
            ctx.progress("swap", counted, swap.impressions)


def _swap_session(
    ctx: StreamContext,
    key: str,
    attempt: int,
    query: LabeledQuery,
    reply: SearchReply,
    rng: np.random.Generator,
) -> SwapSession:
    swap = ctx.config.swap
    shown = list(reply.segment_ids)
    n = len(shown)
    r: int | None = None
    probe: str | None = None
    clicked = False
    if n:
        r = int(rng.integers(1, min(swap.max_rank, n) + 1))
        probe = shown[0]
        shown[0], shown[r - 1] = shown[r - 1], shown[0]
        actions = simulate_actions(
            ctx.grades.grades(query, shown),
            np.arange(1, n + 1, dtype=np.int64),
            rng,
            ctx.click_model,
        )
        clicked = bool(actions.clicked[r - 1])
    return SwapSession(
        key=key,
        attempt=attempt,
        query_id=reply.query_id,
        profile=query.profile,
        tier1_query_id=query.query_id,
        seed_episode_id=query.seed_episode_id,
        model_version=reply.model_version,
        n_hits=n,
        r=r,
        probe_segment_id=probe,
        clicked=clicked,
        counted=n > 0 and (n >= swap.max_rank or not swap.require_full_depth),
    )
