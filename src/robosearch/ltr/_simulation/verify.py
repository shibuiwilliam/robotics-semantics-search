"""Do the server's logs hold exactly what the simulator saw and sent? (G4 item 1.)

Checked with the official join (``ltr.feedback_log.join_feedback``): every acknowledged feedback
session and every swap session with hits has an impression (same segments, same order), a query
record and a feature row per displayed item; the joined events of a feedback query are exactly the
events sent; a swap query has none; no event of a query of this run is an orphan. Sessions that
were searched but never acknowledged (a crash, then run again) are counted as ``unfinished``: they
are the only explained leftovers. A run with no query to check (an unknown run id, an empty journal,
no finished session with hits) is a failure, never a vacuous pass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from robosearch.ltr._simulation.journal import (
    FeedbackDone,
    FeedbackSearch,
    SwapSession,
    read_journal,
)
from robosearch.ltr.feedback_log import JoinedQuery, join_feedback

__all__ = ["LogVerification", "verify_session_logs"]

_MAX_PROBLEMS: Final[int] = 20


@dataclass(frozen=True, slots=True)
class LogVerification:
    """Counts of one run against the logs; ``ok`` iff ``problems`` is empty."""

    feedback_queries: int
    """Acknowledged feedback sessions that showed at least one hit."""
    feedback_joined: int
    swap_queries: int
    swap_joined: int
    events_expected: int
    events_joined: int
    orphan_events: int
    """Events of this run's queries that belong to no impression item."""
    unfinished_queries: int
    excluded: Mapping[str, int] = field(default_factory=lambda: {})
    """Join exclusion reasons among this run's queries."""
    problem_count: int = 0
    problems: tuple[str, ...] = ()
    """The first problems, as text."""

    @property
    def ok(self) -> bool:
        return self.problem_count == 0

    @property
    def nothing_to_verify(self) -> bool:
        """The journal names no query to check (more waiting for the logs cannot change that)."""
        return self.feedback_queries + self.swap_queries == 0

    def to_json(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "feedback_queries": self.feedback_queries,
            "feedback_joined": self.feedback_joined,
            "swap_queries": self.swap_queries,
            "swap_joined": self.swap_joined,
            "events_expected": self.events_expected,
            "events_joined": self.events_joined,
            "orphan_events": self.orphan_events,
            "unfinished_queries": self.unfinished_queries,
            "excluded": dict(self.excluded),
            "problem_count": self.problem_count,
            "problems": list(self.problems),
        }


def verify_session_logs(run_dir: Path, feedback_root: Path, search_root: Path) -> LogVerification:
    """Verify the run of ``run_dir`` against the feedback log and the search log."""
    records = read_journal(run_dir)
    acknowledged = {r.query_id for r in records if isinstance(r, FeedbackDone)}
    searched = [r for r in records if isinstance(r, FeedbackSearch)]
    feedback = [r for r in searched if r.query_id in acknowledged and r.segment_ids]
    swaps = [r for r in records if isinstance(r, SwapSession) and r.n_hits > 0]
    run_ids = {r.query_id for r in searched} | {r.query_id for r in swaps}

    joined: dict[str, JoinedQuery] = {}
    reasons: dict[str, str] = {}
    orphans: set[str] = set()
    for profile in sorted({r.profile for r in feedback} | {r.profile for r in swaps}):
        join = join_feedback(feedback_root, search_root, profile=profile)
        joined.update({q.query_id: q for q in join.queries if q.query_id in run_ids})
        reasons.update({e.query_id: e.reason.value for e in join.excluded if e.query_id in run_ids})
        orphans.update(o.event.event_id for o in join.orphan_events if o.event.query_id in run_ids)

    problems: list[str] = []
    if not feedback and not swaps:
        problems.append(
            "no query was verified: unknown run id, or the run has no finished session with hits"
        )
    events_expected = events_joined = feedback_joined = swap_joined = 0
    for session in feedback:
        events_expected += len(session.events)
        got = joined.get(session.query_id)
        if got is None:
            why = reasons.get(session.query_id, "no_impression")
            problems.append(f"feedback query {session.query_id} does not join: {why}")
            continue
        feedback_joined += 1
        events_joined += len(got.events)
        if tuple(i.segment_id for i in got.impression.items) != session.segment_ids:
            problems.append(f"impression of {session.query_id} differs from the list shown")
        if {e.event_id for e in got.events} != {e.event_id for e in session.events}:
            problems.append(f"events of {session.query_id} differ from the events sent")
    for swap in swaps:
        got = joined.get(swap.query_id)
        if got is None:
            why = reasons.get(swap.query_id, "no_impression")
            problems.append(f"swap query {swap.query_id} does not join: {why}")
            continue
        swap_joined += 1
        if got.events:
            problems.append(f"swap query {swap.query_id} has feedback events")
    if orphans:
        problems.append(f"{len(orphans)} orphan event(s) of this run's queries")
    excluded: dict[str, int] = {}
    for reason in reasons.values():
        excluded[reason] = excluded.get(reason, 0) + 1
    return LogVerification(
        feedback_queries=len(feedback),
        feedback_joined=feedback_joined,
        swap_queries=len(swaps),
        swap_joined=swap_joined,
        events_expected=events_expected,
        events_joined=events_joined,
        orphan_events=len(orphans),
        unfinished_queries=len({r.query_id for r in searched} - acknowledged),
        excluded=excluded,
        problem_count=len(problems),
        problems=tuple(problems[:_MAX_PROBLEMS]),
    )
