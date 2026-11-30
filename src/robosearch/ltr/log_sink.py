"""Delivery of the local serving logs to an optional mirror (ADR-0016).

The local Parquet logs are the source of truth. A mirror (:class:`~robosearch.ltr.base.LogSink`)
receives copies of published partitions in two ways, and sending a partition again is harmless:

* **live:** the writers call ``LogShipper.submit`` (``FeatureLogger(..., on_partition=...)``,
  ``FeedbackLogSink(..., on_partition=...)``); one daemon thread reads each partition and writes
  it. The queue holds paths only and is bounded; a full queue drops the new partition.
* **backfill:** :func:`backfill` sends every visible partition. This is what recovers anything the
  live path dropped or failed to deliver (no ledger is kept).

Wiring order at shutdown: close the writers first (their last partitions are submitted), then the
shipper (bounded), then the sink (the shipper does not own it).

A process that exits with an open shipper: in either import order, the writers that have a
listener are first flushed (bounded; local writing never waits for the mirror, and the writers
stay open for their own exit handlers) and then the shipper drains for a bounded time. What a
later exit handler logs is written locally and reaches the mirror only by a backfill.

Nothing here writes to the local logs. Warnings name partitions relative to their log root and
error types, never an absolute path, a credential or a record value.
"""

from __future__ import annotations

import atexit
import logging
import math
import re
import threading
import time
import weakref
from collections import deque
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import TracebackType
from typing import Final

from robosearch.ltr._feedback.storage import RateLimitedWarner, parse_record, scan_partition
from robosearch.ltr._logging import layout
from robosearch.ltr._logging.layout import FeatureLogError
from robosearch.ltr._logging.notify import flush_mirrored
from robosearch.ltr._logging.reader import (
    FeatureSpecMismatch,
    read_feature_partition,
    read_query_partition,
)
from robosearch.ltr.base import LogSink, ShipperStats
from robosearch.schemas import (
    AssignmentRecord,
    FeedbackEvent,
    ImpressionRecord,
    LogEntry,
    LogKind,
    LogPosition,
    LogRecord,
)
from robosearch.schemas.errors import LogSinkError

__all__ = [
    "DEFAULT_BATCH_ROWS",
    "BackfillReport",
    "LogShipper",
    "backfill",
    "read_partition_entries",
]

_LOG: Final[logging.Logger] = logging.getLogger("robosearch.ltr.log_sink")
_DT_DIR_RE: Final[re.Pattern[str]] = re.compile(r"dt=(\d{4}-\d{2}-\d{2})")
_SEARCH_KINDS: Final[frozenset[LogKind]] = frozenset({LogKind.queries, LogKind.features})
_FEEDBACK_MODELS: Final[
    dict[LogKind, type[ImpressionRecord] | type[AssignmentRecord] | type[FeedbackEvent]]
] = {
    LogKind.impressions: ImpressionRecord,
    LogKind.assignments: AssignmentRecord,
    LogKind.events: FeedbackEvent,
}
_YIELD_EVERY_ROWS: Final[int] = 8
_MAX_BACKOFF_SEC: Final[float] = 30.0
_EXIT_FLUSH_SEC: Final[float] = 5.0
_EXIT_CLOSE_SEC: Final[float] = 2.0
_ABANDON_JOIN_SEC: Final[float] = 0.1
DEFAULT_BATCH_ROWS: Final[int] = 5_000
"""Rows :func:`backfill` gathers from consecutive partitions of a table before one write."""


def _relative_name(kind: LogKind, path: Path) -> str:
    return f"{kind.value}/{path.parent.name}/{path.name}"


def _error_text(exc: BaseException) -> str:
    """A ``LogSinkError`` message is free of credentials and content by contract; of anything else
    only the type is repeated."""
    if isinstance(exc, LogSinkError):
        return f"{type(exc).__name__}: {exc}"
    return type(exc).__name__


# ------------------------------------------------------------------------------ reading
def read_partition_entries(kind: LogKind, path: Path) -> list[LogEntry]:
    """The rows of one published partition in file order, with their positions.

    ``path`` is ``<log root>/<kind>/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet``. Rows are
    validated by the readers of the local logs and are not de-duplicated. Raises
    ``FeatureLogError`` (``FeedbackLogError``, ``FeatureSpecMismatch`` are subclasses).
    """
    path = Path(path)
    day = _DT_DIR_RE.fullmatch(path.parent.name)
    if day is None or not layout.is_partition_name(path.name):
        raise FeatureLogError(f"not a log partition: {path.name}")
    records: list[LogRecord] = []
    if kind is LogKind.queries:
        records.extend(read_query_partition(path))
    elif kind is LogKind.features:
        records.extend(read_feature_partition(path))
    else:
        model = _FEEDBACK_MODELS[kind]
        for i, row in enumerate(scan_partition(path, kind.value)):
            records.append(parse_record(model, row))
            if i % _YIELD_EVERY_ROWS == _YIELD_EVERY_ROWS - 1:
                time.sleep(0)  # let search threads take the GIL
    return [
        LogEntry(kind, LogPosition(dt=day.group(1), file=path.name, row=i), record)
        for i, record in enumerate(records)
    ]


# ------------------------------------------------------------------------------ live delivery
class LogShipper:
    """Bounded asynchronous delivery of published partitions to a ``LogSink``
    (:class:`~robosearch.ltr.base.PartitionShipper`).

    At most ``max_pending`` partition paths wait, plus the one being delivered, whose rows are the
    only ones in memory. A write that raises ``LogSinkError`` is repeated up to ``retries`` times
    with a doubling pause starting at ``backoff_sec``; any other failure is not repeated. Whether
    the tables are fit to be written is the sink's business, on this thread
    (``ClickHouseLogSink.write`` checks them before its first insert and after a failure), so
    :meth:`submit` never waits for it. The sink stays owned by the caller (:meth:`close` does not
    close it).
    """

    def __init__(
        self,
        sink: LogSink,
        *,
        max_pending: int = 256,
        retries: int = 2,
        backoff_sec: float = 0.5,
    ) -> None:
        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        if retries < 0:
            raise ValueError("retries must not be negative")
        if not (math.isfinite(backoff_sec) and backoff_sec >= 0.0):
            raise ValueError("backoff_sec must be finite and not negative")
        self._sink = sink
        self._max_pending = max_pending
        self._retries = retries
        self._backoff = backoff_sec
        self._warn = RateLimitedWarner(_LOG)
        self._cond = threading.Condition()  # never held during I/O or logging
        self._abandon = threading.Event()
        self._queue: deque[tuple[LogKind, Path]] = deque()
        self._closed = False
        self._accepted = 0
        self._shipped = 0
        self._failed = 0
        self._dropped = 0
        self._rows = 0
        self._dropped_reported = 0
        self._thread = threading.Thread(target=self._run, name="log-shipper", daemon=True)
        self._thread.start()
        _LIVE.add(self)

    def __enter__(self) -> LogShipper:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def closed(self) -> bool:
        """:meth:`close` was called: nothing more is accepted."""
        with self._cond:
            return self._closed

    # ------------------------------------------------------------------ producer side
    def submit(self, kind: LogKind, partition: Path) -> bool:
        """Queue one partition. Never blocks, never raises, does no I/O; ``False`` (counted in
        ``dropped``) when the queue is full, the shipper is closed or the input is unusable."""
        try:
            item: tuple[LogKind, Path] | None = (LogKind(kind), Path(partition))
        except Exception:
            item = None
        with self._cond:
            if item is None or self._closed or len(self._queue) >= self._max_pending:
                self._dropped += 1
                return False
            self._accepted += 1
            self._queue.append(item)
            self._cond.notify_all()
        return True

    def stats(self) -> ShipperStats:
        with self._cond:
            return self._stats_locked()

    def _stats_locked(self) -> ShipperStats:
        return ShipperStats(
            accepted=self._accepted,
            shipped=self._shipped,
            failed=self._failed,
            dropped=self._dropped,
            pending=self._accepted - self._shipped - self._failed,
            rows_shipped=self._rows,
        )

    def flush(self, timeout_sec: float) -> bool:
        """Wait until nothing is pending; ``False`` on timeout. See ``stats().failed``."""

        def idle() -> bool:
            return self._stats_locked().pending == 0

        def settled() -> bool:
            return idle() or not self._thread.is_alive()

        with self._cond:
            self._cond.wait_for(settled, _bounded(timeout_sec))
            return idle()

    def close(self, timeout_sec: float = 5.0) -> None:
        """Deliver what is queued for at most ``timeout_sec``, then give up the rest (counted in
        ``failed``; the partition in flight stays ``pending`` until its call returns). Idempotent;
        never raises."""
        try:
            with self._cond:
                finished = self._closed and not self._thread.is_alive()
                self._closed = True
                self._cond.notify_all()
            if finished or self._abandon.is_set():
                return
            self._thread.join(_bounded(timeout_sec))
            if self._thread.is_alive():
                self._abandon.set()  # ends a retry pause; no further retry
                with self._cond:
                    self._failed += len(self._queue)
                    self._queue.clear()
                    self._cond.notify_all()
                self._thread.join(_ABANDON_JOIN_SEC)
            stats = self.stats()
            if stats.failed or stats.dropped or stats.pending:
                _LOG.warning(  # once per shipper, so not rate-limited
                    "log mirror closed with undelivered partitions (failed=%d, dropped=%d, "
                    "pending=%d); the local log is complete and a backfill sends them",
                    stats.failed,
                    stats.dropped,
                    stats.pending,
                )
        except Exception as exc:
            self._warn(f"log shipper close failed: {type(exc).__name__}")

    # ------------------------------------------------------------------ worker thread
    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue:
                    return
                kind, path = self._queue.popleft()
            sent: int | None = None
            try:
                sent = self._deliver(kind, path)
            finally:
                with self._cond:
                    if sent is None:
                        self._failed += 1
                    else:
                        self._shipped += 1
                        self._rows += sent
                    dropped = self._dropped
                    self._cond.notify_all()
            if dropped > self._dropped_reported:
                self._dropped_reported = dropped
                self._warn(f"log mirror queue refused {dropped} partitions so far")

    def _deliver(self, kind: LogKind, path: Path) -> int | None:
        """Rows sent, or ``None`` if the partition was not delivered. Never raises: whatever the
        reader or the sink does, the worker goes on."""
        name = _relative_name(kind, path)
        try:
            entries = read_partition_entries(kind, path)
            attempt = 0
            while True:
                try:
                    return int(self._sink.write(kind, entries))
                except LogSinkError:
                    if attempt >= self._retries or self._abandon.is_set():
                        raise
                pause = min(self._backoff * 2.0 ** min(attempt, 30), _MAX_BACKOFF_SEC)
                if self._abandon.wait(pause):
                    self._warn(f"log mirror: gave up on {name} while closing")
                    return None
                attempt += 1
        except BaseException as exc:
            self._warn(
                f"log mirror: {name} was not delivered ({_error_text(exc)}); a backfill sends it"
            )
            return None


def _bounded(timeout_sec: float) -> float:
    """A wait timeout the ``threading`` primitives accept (negative and NaN mean zero)."""
    return min(timeout_sec, threading.TIMEOUT_MAX) if timeout_sec > 0 else 0.0


_LIVE: weakref.WeakSet[LogShipper] = weakref.WeakSet()


def _close_all_shippers() -> None:
    """At interpreter exit: let the mirrored writers publish what they hold, then stop the workers
    so that none is inside native code at finalization (bounded; a hung sink only costs this
    timeout because the thread is a daemon).

    The ``atexit`` order follows the import order, so this handler may run before the writers' own
    handlers; hence the flush. If it runs after them the flush returns at once.
    """
    shippers = list(_LIVE)
    try:
        if any(not shipper.closed for shipper in shippers):
            flush_mirrored(_EXIT_FLUSH_SEC)
    finally:
        for shipper in shippers:
            shipper.close(_EXIT_CLOSE_SEC)


atexit.register(_close_all_shippers)


# ------------------------------------------------------------------------------ backfill
@dataclass(frozen=True, slots=True)
class BackfillReport:
    """Result of :func:`backfill`. Partition names are relative to their log root
    (``<kind>/dt=YYYY-MM-DD/part-....parquet``)."""

    partitions: int
    """Partitions delivered."""
    rows: int
    """Rows sent (every local row of a delivered partition, duplicates included)."""
    failed: tuple[str, ...] = ()
    """Unreadable, or its write failed (running the backfill again retries them)."""
    skipped: tuple[str, ...] = ()
    """Features partitions written under another ``FEATURE_SPEC``."""


class _Backfill:
    """Accumulates the report; consecutive partitions of one table share a write."""

    def __init__(self, sink: LogSink, batch_rows: int) -> None:
        self._sink = sink
        self._batch_rows = batch_rows
        self._warn = RateLimitedWarner(_LOG)
        self._entries: list[LogEntry] = []
        self._names: list[str] = []
        self.partitions = 0
        self.rows = 0
        self.failed: list[str] = []
        self.skipped: list[str] = []

    def add(self, kind: LogKind, path: Path) -> None:
        name = _relative_name(kind, path)
        try:
            entries = read_partition_entries(kind, path)
        except FeatureSpecMismatch:
            self.skipped.append(name)
            return
        except Exception as exc:
            self.failed.append(name)
            self._warn(f"backfill: cannot read {name} ({type(exc).__name__})")
            return
        self._entries.extend(entries)
        self._names.append(name)
        if len(self._entries) >= self._batch_rows:
            self.write(kind)

    def write(self, kind: LogKind) -> None:
        if not self._names:
            return
        entries, names = self._entries, self._names
        self._entries, self._names = [], []
        try:
            self.rows += self._sink.write(kind, entries)
        except Exception as exc:
            self.failed.extend(names)
            self._warn(
                f"backfill: {len(names)} {kind.value} partitions not delivered ({_error_text(exc)})"
            )
        else:
            self.partitions += len(names)


def backfill(
    sink: LogSink,
    *,
    search_root: Path | str,
    feedback_root: Path | str,
    kinds: Collection[LogKind] | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    batch_rows: int = DEFAULT_BATCH_ROWS,
) -> BackfillReport:
    """Send every visible partition of the selected tables (all by default) and dates
    (inclusive) to ``sink``. Synchronous, read-only on the logs, and safe to repeat.

    The caller prepares the tables (``sink.ensure_schema()``). A partition that cannot be read or
    written is reported, never raised; the remaining partitions are still sent.
    """
    if batch_rows < 1:
        raise ValueError("batch_rows must be at least 1")
    wanted = set(LogKind) if kinds is None else set(kinds)
    low = None if date_from is None else date_from.isoformat()
    high = None if date_to is None else date_to.isoformat()
    run = _Backfill(sink, batch_rows)
    for kind in LogKind:
        if kind not in wanted:
            continue
        root = Path(search_root if kind in _SEARCH_KINDS else feedback_root)
        for path in layout.partition_files(root, kind.value, date_from=low, date_to=high):
            run.add(kind, path)
        run.write(kind)
    return BackfillReport(
        partitions=run.partitions,
        rows=run.rows,
        failed=tuple(run.failed),
        skipped=tuple(run.skipped),
    )
