"""Read the feedback log and join it to the search log (ADR-0013 D-2, inputs of ADR-0008 D-4).

Duplicates follow the total order ``(timestamp, dt, file name, row index)``: impressions and
assignments keep the LAST row per ``query_id``, events the FIRST row per ``event_id``. Search-log
duplicates and the ``FEATURE_SPEC`` check are those of ``ltr/_logging/reader.py``.

:func:`join_feedback` only joins. The Tier 3 exclusions that need outside knowledge (training or
gate corpus, seed and example episodes, folds, grade map, usable queries) belong to the labeler.
The one training rule applied here is the rank check of ADR-0008 D-2: a query whose logged
``rank_displayed`` disagrees with the impression is excluded and counted.

``cutoff`` (inclusive) makes a build reproducible: events received after it are left out, and so
are impression and assignment ROWS stamped after it (a later duplicate cannot change an earlier
build). The search log is not cut.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._feedback.storage import (
    ASSIGNMENTS,
    EVENTS,
    IMPRESSIONS,
    LoggedRow,
    parse_record,
    scan_partition,
)
from robosearch.ltr._logging import layout
from robosearch.ltr._logging.reader import (
    NOT_DISPLAYED,
    ReadStats,
    TrainingFrame,
    iter_training_frames,
    read_query_log,
)
from robosearch.ltr._logging.rows import to_us
from robosearch.schemas import (
    AssignmentRecord,
    FeedbackEvent,
    ImpressionRecord,
    QueryLogRecord,
    RankingProfile,
)

__all__ = [
    "ExcludedQuery",
    "ExclusionReason",
    "FeedbackJoin",
    "FeedbackJoinStats",
    "FeedbackReadStats",
    "JoinedQuery",
    "OrphanEvent",
    "OrphanReason",
    "join_feedback",
    "read_assignments",
    "read_events",
    "read_impressions",
]


@dataclass(slots=True)
class FeedbackReadStats:
    """Filled in by the single-table readers (pass a fresh one in to inspect it)."""

    partitions: int = 0
    rows: int = 0
    duplicates: int = 0
    """Rows removed by de-duplication."""
    after_cutoff: int = 0
    """Impressions / assignments: rows after the cutoff. Events: unique events after it."""


def _cutoff_us(cutoff: datetime | None) -> int | None:
    if cutoff is None:
        return None
    if cutoff.utcoffset() is None:
        raise ValueError("cutoff must be timezone-aware")
    return to_us(cutoff)


def _scan(root: Path, kind: str, stats: FeedbackReadStats) -> list[LoggedRow]:
    out: list[LoggedRow] = []
    for path in layout.partition_files(root, kind):
        out.extend(scan_partition(path, kind))
        stats.partitions += 1
    stats.rows += len(out)
    return out


def _last_per_query(
    root: Path, kind: str, cutoff_us: int | None, stats: FeedbackReadStats
) -> list[LoggedRow]:
    best: dict[str, LoggedRow] = {}
    considered = 0
    for row in _scan(root, kind, stats):
        if cutoff_us is not None and row.ts_us > cutoff_us:
            stats.after_cutoff += 1
            continue
        considered += 1
        current = best.get(row.key)
        if current is None or row.ts_us >= current.ts_us:  # file order breaks ties
            best[row.key] = row
    stats.duplicates += considered - len(best)
    return sorted(best.values(), key=lambda r: (r.ts_us, r.key))


def read_impressions(
    root: Path | str, *, cutoff: datetime | None = None, stats: FeedbackReadStats | None = None
) -> list[ImpressionRecord]:
    """One impression per ``query_id`` (the last), ordered by ``(timestamp, query_id)``."""
    kept = _last_per_query(
        Path(root), IMPRESSIONS, _cutoff_us(cutoff), stats or FeedbackReadStats()
    )
    return [parse_record(ImpressionRecord, row) for row in kept]


def read_assignments(
    root: Path | str, *, cutoff: datetime | None = None, stats: FeedbackReadStats | None = None
) -> list[AssignmentRecord]:
    """One assignment per ``query_id`` (the last), ordered by ``(timestamp, query_id)``."""
    kept = _last_per_query(
        Path(root), ASSIGNMENTS, _cutoff_us(cutoff), stats or FeedbackReadStats()
    )
    return [parse_record(AssignmentRecord, row) for row in kept]


def read_events(
    root: Path | str, *, cutoff: datetime | None = None, stats: FeedbackReadStats | None = None
) -> list[FeedbackEvent]:
    """One event per ``event_id`` (the first), in the log's total order."""
    cut = _cutoff_us(cutoff)
    counts = stats or FeedbackReadStats()
    rows = _scan(Path(root), EVENTS, counts)
    rows.sort(key=lambda r: r.ts_us)  # stable: (timestamp, dt, file name, row index)
    first: dict[str, LoggedRow] = {}
    for row in rows:
        first.setdefault(row.key, row)
    counts.duplicates += len(rows) - len(first)
    kept = [r for r in first.values() if cut is None or r.ts_us <= cut]
    counts.after_cutoff += len(first) - len(kept)
    return [parse_record(FeedbackEvent, row) for row in kept]


# ------------------------------------------------------------------------------ join
class ExclusionReason(StrEnum):
    """Why an impression (a query) is left out of the join."""

    no_query_record = "no_query_record"
    no_feature_rows = "no_feature_rows"
    missing_item_rows = "missing_item_rows"
    """Some displayed items have no feature row."""
    profile_mismatch = "profile_mismatch"
    """Impression, query record and feature rows disagree on the ranking profile."""
    rank_mismatch = "rank_mismatch"
    """A logged ``rank_displayed`` differs from the impression rank (ADR-0008 D-2)."""


class OrphanReason(StrEnum):
    no_impression = "no_impression"
    not_displayed = "not_displayed"
    """The query has an impression but the segment is not one of its items."""


@dataclass(frozen=True, slots=True)
class ExcludedQuery:
    query_id: str
    reason: ExclusionReason


@dataclass(frozen=True, slots=True)
class OrphanEvent:
    event: FeedbackEvent
    reason: OrphanReason


@dataclass(frozen=True, slots=True, eq=False)
class JoinedQuery:
    """Everything logged about one displayed query."""

    impression: ImpressionRecord
    """Authoritative for the displayed ranks."""
    assignment: AssignmentRecord | None
    query: QueryLogRecord
    frame: TrainingFrame
    """ALL logged candidates of the query, features exactly as logged (so ``rrf_position`` is
    the full RRF baseline order)."""
    item_rows: NDArray[np.int64]  # shape: (n_items,)
    """``frame`` row of ``impression.items[k]``."""
    events: tuple[FeedbackEvent, ...]
    """De-duplicated events on displayed items, in the log's total order."""

    @property
    def query_id(self) -> str:
        return self.impression.query_id


@dataclass(frozen=True, slots=True)
class FeedbackJoinStats:
    """Counts after de-duplication and the cutoff.

    ``impressions == joined + impressions_other_profile + no_query_record + no_feature_rows +
    missing_item_rows + profile_mismatch + rank_mismatch`` and ``events == events_joined +
    events_other_profile + events_excluded_query + events_no_impression +
    events_not_displayed``.
    """

    impressions: int
    joined: int
    impressions_other_profile: int
    no_query_record: int
    no_feature_rows: int
    missing_item_rows: int
    profile_mismatch: int
    rank_mismatch: int
    events: int
    events_joined: int
    events_other_profile: int
    events_excluded_query: int
    events_no_impression: int
    events_not_displayed: int
    assignments: int
    assignments_no_impression: int
    assignments_profile_mismatch: int
    impression_duplicates: int
    assignment_duplicates: int
    event_duplicates: int
    impressions_after_cutoff: int
    assignments_after_cutoff: int
    events_after_cutoff: int
    query_log_duplicates: int
    feature_log_duplicates: int
    unlisted_displayed_rows: int
    """Informational: feature rows of joined queries that carry a ``rank_displayed`` although
    the impression does not list them (not excluded)."""


@dataclass(frozen=True, slots=True)
class FeedbackJoin:
    queries: tuple[JoinedQuery, ...]
    """Ordered by ``(impression timestamp, query_id)``."""
    excluded: tuple[ExcludedQuery, ...]
    orphan_events: tuple[OrphanEvent, ...]
    orphan_assignments: tuple[str, ...]
    """Query ids of assignments without an impression."""
    stats: FeedbackJoinStats


def _check_join(
    impression: ImpressionRecord, record: QueryLogRecord | None, frame: TrainingFrame | None
) -> ExclusionReason | tuple[QueryLogRecord, TrainingFrame, NDArray[np.int64]]:
    if record is None:
        return ExclusionReason.no_query_record
    if frame is None:
        return ExclusionReason.no_feature_rows
    profile = impression.ranking_profile
    if record.ranking_profile != profile or frame.ranking_profile != profile.value:
        return ExclusionReason.profile_mismatch
    index = {candidate: i for i, candidate in enumerate(frame.candidate_ids)}
    if any(item.segment_id not in index for item in impression.items):
        return ExclusionReason.missing_item_rows
    item_rows = np.asarray([index[item.segment_id] for item in impression.items], dtype=np.int64)
    logged = frame.rank_displayed[item_rows]
    shown = np.arange(1, len(impression.items) + 1, dtype=np.int64)  # ranks are exactly 1..n
    if bool(np.any((logged != NOT_DISPLAYED) & (logged != shown))):
        return ExclusionReason.rank_mismatch
    return record, frame, item_rows


def join_feedback(
    feedback_root: Path | str,
    search_root: Path | str,
    *,
    profile: RankingProfile | None = None,
    cutoff: datetime | None = None,
) -> FeedbackJoin:
    """Join impressions, assignments and events by ``query_id`` to the search log.

    ``profile`` restricts the joined queries; events and assignments without any impression have
    no profile and are always reported. Raises ``FeedbackLogError`` on a malformed feedback log
    and ``FeatureLogError`` / ``FeatureSpecMismatch`` from the search-log readers.
    """
    root = Path(feedback_root)
    imp_stats, asg_stats, ev_stats = FeedbackReadStats(), FeedbackReadStats(), FeedbackReadStats()
    impressions = {r.query_id: r for r in read_impressions(root, cutoff=cutoff, stats=imp_stats)}
    assignments = read_assignments(root, cutoff=cutoff, stats=asg_stats)
    events = read_events(root, cutoff=cutoff, stats=ev_stats)
    selected: Sequence[ImpressionRecord] = [
        r for r in impressions.values() if profile is None or r.ranking_profile == profile
    ]

    query_stats, feature_stats = ReadStats(), ReadStats()
    records: dict[str, QueryLogRecord] = {}
    frames: dict[str, TrainingFrame] = {}
    if selected:
        wanted = {r.query_id for r in selected}
        records = {
            r.query_id: r for r in read_query_log(search_root, query_ids=wanted, stats=query_stats)
        }
        frames = {
            f.query_id: f
            for f in iter_training_frames(search_root, query_ids=wanted, stats=feature_stats)
        }

    assigned: dict[str, AssignmentRecord] = {}
    orphan_assignments: list[str] = []
    assignment_mismatch = 0
    for assignment in assignments:
        shown = impressions.get(assignment.query_id)
        if shown is None:
            orphan_assignments.append(assignment.query_id)
        elif shown.ranking_profile != assignment.ranking_profile:
            assignment_mismatch += 1
        else:
            assigned[assignment.query_id] = assignment

    checked: dict[str, tuple[QueryLogRecord, TrainingFrame, NDArray[np.int64]]] = {}
    excluded: list[ExcludedQuery] = []
    for impression in selected:
        qid = impression.query_id
        result = _check_join(impression, records.get(qid), frames.get(qid))
        if isinstance(result, ExclusionReason):
            excluded.append(ExcludedQuery(qid, result))
        else:
            checked[qid] = result

    items = {q: {i.segment_id for i in r.items} for q, r in impressions.items()}
    joined_events: dict[str, list[FeedbackEvent]] = {q: [] for q in checked}
    orphan_events: list[OrphanEvent] = []
    other_profile = excluded_query = joined_count = 0
    for event in events:
        shown = impressions.get(event.query_id)
        if shown is None:
            orphan_events.append(OrphanEvent(event, OrphanReason.no_impression))
        elif profile is not None and shown.ranking_profile != profile:
            other_profile += 1
        elif event.segment_id not in items[event.query_id]:
            orphan_events.append(OrphanEvent(event, OrphanReason.not_displayed))
        elif event.query_id not in checked:
            excluded_query += 1
        else:
            joined_events[event.query_id].append(event)
            joined_count += 1

    queries: list[JoinedQuery] = []
    unlisted = 0
    for impression in selected:
        qid = impression.query_id
        if qid not in checked:
            continue
        record, frame, item_rows = checked[qid]
        listed = np.zeros(len(frame.candidate_ids), dtype=np.bool_)
        listed[item_rows] = True
        unlisted += int(np.count_nonzero((frame.rank_displayed != NOT_DISPLAYED) & ~listed))
        queries.append(
            JoinedQuery(
                impression=impression,
                assignment=assigned.get(qid),
                query=record,
                frame=frame,
                item_rows=item_rows,
                events=tuple(joined_events[qid]),
            )
        )

    def _count(reason: ExclusionReason) -> int:
        return sum(1 for e in excluded if e.reason is reason)

    def _orphans(reason: OrphanReason) -> int:
        return sum(1 for e in orphan_events if e.reason is reason)

    stats = FeedbackJoinStats(
        impressions=len(impressions),
        joined=len(queries),
        impressions_other_profile=len(impressions) - len(selected),
        no_query_record=_count(ExclusionReason.no_query_record),
        no_feature_rows=_count(ExclusionReason.no_feature_rows),
        missing_item_rows=_count(ExclusionReason.missing_item_rows),
        profile_mismatch=_count(ExclusionReason.profile_mismatch),
        rank_mismatch=_count(ExclusionReason.rank_mismatch),
        events=len(events),
        events_joined=joined_count,
        events_other_profile=other_profile,
        events_excluded_query=excluded_query,
        events_no_impression=_orphans(OrphanReason.no_impression),
        events_not_displayed=_orphans(OrphanReason.not_displayed),
        assignments=len(assignments),
        assignments_no_impression=len(orphan_assignments),
        assignments_profile_mismatch=assignment_mismatch,
        impression_duplicates=imp_stats.duplicates,
        assignment_duplicates=asg_stats.duplicates,
        event_duplicates=ev_stats.duplicates,
        impressions_after_cutoff=imp_stats.after_cutoff,
        assignments_after_cutoff=asg_stats.after_cutoff,
        events_after_cutoff=ev_stats.after_cutoff,
        query_log_duplicates=query_stats.duplicates,
        feature_log_duplicates=feature_stats.duplicates,
        unlisted_displayed_rows=unlisted,
    )
    return FeedbackJoin(
        queries=tuple(queries),
        excluded=tuple(excluded),
        orphan_events=tuple(orphan_events),
        orphan_assignments=tuple(orphan_assignments),
        stats=stats,
    )
