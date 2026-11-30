"""Feedback log of the LTR layer: the ``FeedbackSink`` implementation and its readers.

ADR-0013 D-1 to D-5 and D-12; the contract (models, statuses, layout) is
``robosearch.schemas.feedback``. ``api/serving.py`` builds one :class:`FeedbackLogSink` over
``settings.feedback_logs_dir``::

    <root>/impressions/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet   asynchronous
    <root>/assignments/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet   asynchronous
    <root>/events/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet        durable before the response

Durability:

* ``record_events`` writes ONE partition per accepted batch (temp file, fsync, ``os.replace``,
  directory fsync) before it returns. On a failure it raises ``FeedbackWriteError`` and remembers
  nothing of the batch.
* ``record_impression`` only validates and queues (never raises). An accepted impression is visible
  to ``record_events`` at once and durable after ``flush`` / ``close`` (also run at interpreter
  exit) or about ``flush_interval_sec`` later. A SIGKILL loses at most the queued impressions;
  events already acknowledged for them then show up as counted orphans in ``join_feedback``.

State and restarts: the sink reads the logs at construction. Every known ``event_id`` is kept in
memory (idempotency must be complete, so memory grows with the event log) and an unreadable event
partition makes construction FAIL (``FeedbackLogError``). The impression index holds the newest
``max_impression_index`` queries; an unreadable or invalid impression row is skipped and counted
(``load_errors``), so events for it are refused as ``unknown_query``.

The duplicate / conflict check holds per sink instance. Two processes on one root may both accept
an ``event_id``; the readers keep the first by ``received_at`` (ADR-0013 D-4).

Mirror hook (ADR-0016): ``on_partition`` is called with every ``impressions`` / ``assignments`` /
``events`` partition after it became visible and durable, outside the sink's locks (events: on the
``record_events`` thread, before it returns; the others: on the writer thread before ``flush`` can
return, or on the closing thread for what ``close`` writes itself). It must return immediately
(``LogShipper.submit``); its result is discarded and anything it raises is swallowed and counted
(``stats()["listener_errors"]``, present only with a listener). Without it nothing changes.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Final

from robosearch.ltr._feedback.reader import (
    ExcludedQuery,
    ExclusionReason,
    FeedbackJoin,
    FeedbackJoinStats,
    FeedbackReadStats,
    JoinedQuery,
    OrphanEvent,
    OrphanReason,
    join_feedback,
    read_assignments,
    read_events,
    read_impressions,
)
from robosearch.ltr._feedback.storage import (
    EVENTS,
    IMPRESSIONS,
    Compression,
    FeedbackLogError,
    LoggedRow,
    PartitionWriter,
    RateLimitedWarner,
    assignment_row,
    describe_error,
    event_row,
    impression_row,
    parse_record,
    scan_partition,
    sweep_stale_temps,
)
from robosearch.ltr._feedback.writer import AsyncImpressionWriter, PendingImpression
from robosearch.ltr._logging import layout
from robosearch.ltr._logging.notify import PartitionNotifier
from robosearch.ltr._logging.rows import dt_of_us, to_us
from robosearch.ltr.base import PartitionListener
from robosearch.schemas import (
    MAX_EVENTS_PER_QUERY,
    AssignmentRecord,
    FeedbackEvent,
    FeedbackOutcome,
    FeedbackStatus,
    FeedbackSubmission,
    FeedbackWriteError,
    ImpressionRecord,
    LogKind,
)

__all__ = [
    "ExcludedQuery",
    "ExclusionReason",
    "FeedbackJoin",
    "FeedbackJoinStats",
    "FeedbackLogError",
    "FeedbackLogSink",
    "FeedbackReadStats",
    "JoinedQuery",
    "OrphanEvent",
    "OrphanReason",
    "join_feedback",
    "read_assignments",
    "read_events",
    "read_impressions",
]

_LOG: Final[logging.Logger] = logging.getLogger("robosearch.ltr.feedback_log")
_CLIENT_FIELDS: Final[tuple[str, ...]] = tuple(FeedbackSubmission.model_fields)


@dataclass(frozen=True, slots=True)
class _Shown:
    """Index entry of one impression."""

    ts_us: int
    segment_ids: frozenset[str]


def _client_fields(event: FeedbackEvent) -> tuple[object, ...]:
    """What makes a resubmission a ``duplicate`` rather than a ``conflict``."""
    return tuple(getattr(event, name) for name in _CLIENT_FIELDS)


def _shown_of(record: ImpressionRecord) -> _Shown:
    return _Shown(to_us(record.timestamp), frozenset(item.segment_id for item in record.items))


def _checked_batch(
    events: Sequence[FeedbackEvent],
) -> tuple[list[tuple[FeedbackEvent, str]], str | None]:
    """Re-validated ``(event, record_json)`` pairs and their single UTC date.

    Validation runs on the Python dump: JSON would turn a NaN into a valid-looking ``null``.
    """
    checked: list[tuple[FeedbackEvent, str]] = []
    days: set[str] = set()
    for given in events:
        if not isinstance(given, FeedbackEvent):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("record_events takes FeedbackEvent records")
        try:
            event = FeedbackEvent.model_validate(given.model_dump(warnings="error"))
            blob = event.model_dump_json()
            days.add(dt_of_us(to_us(event.received_at)))
        except (ValueError, TypeError, OverflowError):
            raise ValueError("invalid FeedbackEvent in the batch") from None
        checked.append((event, blob))
    if len(days) > 1:
        raise ValueError("a batch is one partition: its received_at values must share a UTC date")
    return checked, next(iter(days), None)


class FeedbackLogSink:
    """Thread-safe ``FeedbackSink`` over Parquet partitions (see the module docstring)."""

    def __init__(
        self,
        root: Path,
        *,
        max_impression_index: int = 100_000,
        queue_max_items: int = 4096,
        max_rows_per_partition: int = 1000,
        flush_interval_sec: float = 1.0,
        close_timeout_sec: float = 30.0,
        compression: Compression = "zstd",
        stale_temp_after_sec: float = 3600.0,
        on_partition: PartitionListener | None = None,
    ) -> None:
        for name, value in (
            ("max_impression_index", max_impression_index),
            ("queue_max_items", queue_max_items),
            ("max_rows_per_partition", max_rows_per_partition),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        for name, seconds in (
            ("flush_interval_sec", flush_interval_sec),
            ("close_timeout_sec", close_timeout_sec),
        ):
            if not seconds > 0.0:
                raise ValueError(f"{name} must be positive")
        self._root = Path(root)
        self._max_index = max_impression_index
        self._close_timeout = close_timeout_sec
        self._warn = RateLimitedWarner(_LOG)
        self._notifier = PartitionNotifier(on_partition, self._warn)
        # lock order: _close_lock > _events_lock > _lock > the writer's condition
        self._close_lock = threading.Lock()
        self._events_lock = threading.Lock()  # one event batch at a time: check, write, remember
        self._lock = threading.Lock()  # index, event state, counters (never held during I/O)
        self._closed = False
        self._index: OrderedDict[str, _Shown] = OrderedDict()  # oldest first
        self._known: dict[str, tuple[object, ...]] = {}
        self._per_query: dict[str, int] = {}
        self._counts: dict[str, int] = dict.fromkeys(
            (
                "impressions_accepted",
                "impressions_dropped",
                "impressions_dropped_invalid",
                "impressions_dropped_queue_full",
                "impressions_dropped_closed",
                "impressions_dropped_writer_dead",
                "impression_index_evicted",
                *(f"events_{status.value}" for status in FeedbackStatus),
                "event_write_failures",
                "load_errors",
            ),
            0,
        )
        self._root.mkdir(parents=True, exist_ok=True)
        self._counts["swept_temps"] = sweep_stale_temps(
            self._root, stale_after_sec=stale_temp_after_sec
        )
        self._partitions = PartitionWriter(self._root, compression)
        self._load_events()
        self._load_impressions()
        self._writer = AsyncImpressionWriter(
            self._partitions,
            queue_max_items=queue_max_items,
            max_rows_per_partition=max_rows_per_partition,
            flush_interval_sec=flush_interval_sec,
            notifier=self._notifier,
        )

    @property
    def root(self) -> Path:
        return self._root

    def __enter__(self) -> FeedbackLogSink:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ startup
    def _load_events(self) -> None:
        """Every accepted ``event_id`` (first row wins). Fails closed on an unreadable log."""
        rows: list[LoggedRow] = []
        for path in layout.partition_files(self._root, EVENTS):
            rows.extend(scan_partition(path, EVENTS))
        rows.sort(key=lambda r: r.ts_us)  # stable: (timestamp, dt, file name, row index)
        for row in rows:
            if row.key in self._known:
                continue
            event = parse_record(FeedbackEvent, row)
            self._known[event.event_id] = _client_fields(event)
            self._per_query[event.query_id] = self._per_query.get(event.query_id, 0) + 1

    def _load_impressions(self) -> None:
        """Index the newest queries: whole dates, newest first, until the cap is reached."""
        by_day: dict[str, list[Path]] = {}
        for path in layout.partition_files(self._root, IMPRESSIONS):
            by_day.setdefault(path.parent.name, []).append(path)
        newest: list[tuple[str, _Shown]] = []
        seen: set[str] = set()
        for day in sorted(by_day, reverse=True):
            if len(newest) >= self._max_index:
                break
            best: dict[str, LoggedRow] = {}
            for path in by_day[day]:
                try:
                    rows = scan_partition(path, IMPRESSIONS)
                except FeedbackLogError as exc:
                    self._load_error(str(exc))
                    continue
                for row in rows:
                    current = best.get(row.key)
                    if current is None or row.ts_us >= current.ts_us:
                        best[row.key] = row
            for row in sorted(best.values(), key=lambda r: (r.ts_us, r.key), reverse=True):
                if len(newest) >= self._max_index:
                    break
                if row.key in seen:
                    continue
                seen.add(row.key)
                try:
                    record = parse_record(ImpressionRecord, row)
                except FeedbackLogError as exc:
                    self._load_error(str(exc))
                    continue
                newest.append((record.query_id, _shown_of(record)))
        for query_id, shown in reversed(newest):
            self._index[query_id] = shown

    def _load_error(self, message: str) -> None:
        self._counts["load_errors"] += 1
        self._warn(f"feedback log not fully loaded: {message}")

    # ------------------------------------------------------------------ impressions
    def record_impression(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None = None
    ) -> bool:
        """Queue one impression (and its assignment); never raises. False: dropped, counted."""
        try:
            try:
                query_id, shown, item = self._prepare(impression, assignment)
            except Exception as exc:
                self._drop("invalid", describe_error(exc))
                return False
            with self._lock:
                refused = "closed" if self._closed else self._writer.offer(item)
                if refused is None:
                    self._counts["impressions_accepted"] += 1
                    self._remember(query_id, shown)
            if refused is not None:
                self._drop(refused, "not queued")
                return False
            return True
        except Exception as exc:  # the contract: nothing may reach the search path
            self._warn(f"impression dropped: {describe_error(exc)}")
            return False

    def _prepare(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None
    ) -> tuple[str, _Shown, PendingImpression]:
        if not isinstance(impression, ImpressionRecord):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError("not an ImpressionRecord")
        record = ImpressionRecord.model_validate(impression.model_dump(warnings="error"))
        blob = record.model_dump_json()
        dt_of_us(to_us(record.timestamp))  # the partition date must exist
        assigned = None
        if assignment is not None:
            if not isinstance(assignment, AssignmentRecord):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError("not an AssignmentRecord")
            checked = AssignmentRecord.model_validate(assignment.model_dump(warnings="error"))
            if (
                checked.query_id != record.query_id
                or checked.ranking_profile != record.ranking_profile
            ):
                raise ValueError("assignment does not belong to the impression")
            dt_of_us(to_us(checked.timestamp))
            assigned = assignment_row(checked, checked.model_dump_json())
        item = PendingImpression(impression_row(record, blob), assigned)
        return record.query_id, _shown_of(record), item

    def _remember(self, query_id: str, shown: _Shown) -> None:
        """Add to the index (caller holds ``_lock``); the later impression of a query wins."""
        current = self._index.get(query_id)
        if current is not None and shown.ts_us < current.ts_us:
            return
        self._index[query_id] = shown
        self._index.move_to_end(query_id)
        while len(self._index) > self._max_index:
            self._index.popitem(last=False)
            self._counts["impression_index_evicted"] += 1

    def _drop(self, reason: str, detail: str) -> None:
        with self._lock:
            self._counts["impressions_dropped"] += 1
            self._counts[f"impressions_dropped_{reason}"] += 1
        self._warn(f"impression dropped ({reason}): {detail}")

    # ------------------------------------------------------------------ events
    def record_events(self, events: Sequence[FeedbackEvent]) -> tuple[FeedbackOutcome, ...]:
        """One outcome per event, in order; accepted events are durable on return.

        Raises ``FeedbackWriteError`` (write failure or closed sink; nothing is remembered), and
        ``TypeError`` / ``ValueError`` for a batch that is not made of valid ``FeedbackEvent``
        records of one UTC date (nothing is written).
        """
        batch, day = _checked_batch(events)
        published: Path | None = None
        with self._events_lock:
            if self._closed:
                raise FeedbackWriteError("the feedback sink is closed")
            with self._lock:
                statuses = self._classify(event for event, _ in batch)
            accepted = [
                pair
                for pair, status in zip(batch, statuses, strict=True)
                if status is FeedbackStatus.accepted
            ]
            if accepted:
                assert day is not None
                try:
                    published = self._partitions.write(
                        EVENTS, day, [event_row(e, b) for e, b in accepted]
                    )
                except Exception as exc:
                    detail = describe_error(exc)
                    with self._lock:
                        self._counts["event_write_failures"] += 1
                    self._warn(f"events partition write failed: {detail}")
                    raise FeedbackWriteError(
                        f"could not write the feedback events partition ({detail})"
                    ) from None
            with self._lock:
                for event, _ in accepted:
                    self._known[event.event_id] = _client_fields(event)
                    self._per_query[event.query_id] = self._per_query.get(event.query_id, 0) + 1
                for status in statuses:
                    self._counts[f"events_{status.value}"] += 1
        if published is not None:
            self._notifier.call(LogKind.events, published)
        return tuple(
            FeedbackOutcome(event_id=event.event_id, status=status)
            for (event, _), status in zip(batch, statuses, strict=True)
        )

    def _classify(self, events: Iterable[FeedbackEvent]) -> list[FeedbackStatus]:
        """The status precedence of the contract (caller holds ``_events_lock`` and ``_lock``)."""
        statuses: list[FeedbackStatus] = []
        fresh: dict[str, tuple[object, ...]] = {}  # accepted earlier in this batch
        fresh_per_query: dict[str, int] = {}
        for event in events:
            fields = _client_fields(event)
            known = self._known.get(event.event_id, fresh.get(event.event_id))
            shown = self._index.get(event.query_id)
            used = self._per_query.get(event.query_id, 0) + fresh_per_query.get(event.query_id, 0)
            if known is not None:
                status = FeedbackStatus.duplicate if known == fields else FeedbackStatus.conflict
            elif shown is None:
                status = FeedbackStatus.unknown_query
            elif event.segment_id not in shown.segment_ids:
                status = FeedbackStatus.not_displayed
            elif used >= MAX_EVENTS_PER_QUERY:
                status = FeedbackStatus.query_limit
            else:
                status = FeedbackStatus.accepted
                fresh[event.event_id] = fields
                fresh_per_query[event.query_id] = fresh_per_query.get(event.query_id, 0) + 1
            statuses.append(status)
        return statuses

    # ------------------------------------------------------------------ housekeeping
    def stats(self) -> Mapping[str, int]:
        """Counters since construction, plus the current sizes of the in-memory state."""
        with self._lock:
            out = dict(self._counts)
            out["impression_index_size"] = len(self._index)
            out["known_event_ids"] = len(self._known)
        out.update(self._writer.counters())
        out["partitions_written"] = self._partitions.partitions_written
        if self._notifier.enabled:
            out["listener_errors"] = self._notifier.errors
        return out

    def flush(self, timeout_sec: float = 30.0) -> bool:
        """``True`` iff everything accepted before the call is durable within ``timeout_sec``.

        Events are durable when ``record_events`` returns; this waits for the impressions. After a
        lost impression write it stays ``False``.
        """
        return self._writer.flush(timeout_sec)

    def close(self) -> None:
        """Refuse new records, write the queued impressions, stop the writer. Idempotent."""
        try:
            with self._close_lock:
                with self._events_lock, self._lock:  # waits for an event batch in progress
                    self._closed = True
                self._writer.close(self._close_timeout, deliver=False)
        finally:
            self._notifier.deliver()  # what close wrote itself: reported outside its lock
