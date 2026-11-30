"""Bounded background writer of impression and assignment partitions (ADR-0013 D-2).

One thread drains a bounded buffer: items are written when ``max_rows_per_partition`` are waiting,
the oldest is ``flush_interval_sec`` old, ``flush`` asks for them, or the writer closes. A full
buffer rejects the NEW item (queued ones are never discarded). Assignment partitions are written
BEFORE impression partitions, and an item whose assignment could not be written is not written as
an impression either: a visible impression never silently lacks its assignment.

Events do not pass through here: they are written synchronously before they are acknowledged.

Published partitions are reported to the ``PartitionNotifier`` (ADR-0016) by the writer thread
before ``flush`` can see them as done, or by ``close`` for what it writes itself.
"""

from __future__ import annotations

import atexit
import logging
import threading
import time
import weakref
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from robosearch.ltr._feedback.storage import (
    ASSIGNMENTS,
    IMPRESSIONS,
    PartitionWriter,
    RateLimitedWarner,
    Row,
    describe_error,
)
from robosearch.ltr._logging.notify import PartitionNotifier, register_mirrored
from robosearch.ltr._logging.rows import dt_of_us
from robosearch.schemas import LogKind

__all__ = ["AsyncImpressionWriter", "PendingImpression"]

_LOG: Final[logging.Logger] = logging.getLogger("robosearch.ltr.feedback_log")


@dataclass(frozen=True, slots=True)
class PendingImpression:
    impression: Row
    assignment: Row | None


@dataclass(frozen=True, slots=True)
class _Queued:
    seq: int
    arrival: float
    item: PendingImpression


class AsyncImpressionWriter:
    """Thread-safe; every method returns in bounded time."""

    def __init__(
        self,
        partitions: PartitionWriter,
        *,
        queue_max_items: int,
        max_rows_per_partition: int,
        flush_interval_sec: float,
        notifier: PartitionNotifier | None = None,
    ) -> None:
        self._partitions = partitions
        self._capacity = queue_max_items
        self._max_rows = max_rows_per_partition
        self._interval = flush_interval_sec
        self._warn = RateLimitedWarner(_LOG)
        self._notifier = notifier if notifier is not None else PartitionNotifier(None, self._warn)
        self._cond = threading.Condition()
        self._pending: deque[_Queued] = deque()
        self._inflight: list[_Queued] = []
        self._accepted = 0
        self._done = 0
        self._flush_target = 0
        self._first_failed: int | None = None
        self._impressions_written = 0
        self._assignments_written = 0
        self._errors = 0
        self._closing = False
        self._thread = threading.Thread(target=self._run, name="feedback-writer", daemon=True)
        self._thread.start()
        _LIVE.add(self)
        if self._notifier.enabled:
            register_mirrored(self)

    @property
    def thread(self) -> threading.Thread:
        return self._thread

    def offer(self, item: PendingImpression) -> str | None:
        """Queue ``item``; ``None`` if accepted, else why it was refused."""
        with self._cond:
            if self._closing:
                return "closed"
            if not self._thread.is_alive():
                return "writer_dead"
            if len(self._pending) + len(self._inflight) >= self._capacity:
                return "queue_full"
            self._accepted += 1
            self._pending.append(_Queued(self._accepted, time.monotonic(), item))
            if len(self._pending) == 1 or len(self._pending) >= self._max_rows:
                self._cond.notify_all()
            return None

    def counters(self) -> dict[str, int]:
        with self._cond:
            return {
                "impressions_written": self._impressions_written,
                "assignments_written": self._assignments_written,
                "impression_write_errors": self._errors,
                "impressions_pending": len(self._pending) + len(self._inflight),
            }

    def flush(self, timeout_sec: float) -> bool:
        """``True`` iff every item accepted before this call is durable within ``timeout_sec``."""
        timeout = min(max(timeout_sec, 0.0), threading.TIMEOUT_MAX)
        with self._cond:
            target = self._accepted
            self._flush_target = max(self._flush_target, target)
            self._cond.notify_all()
            self._cond.wait_for(
                lambda: self._done >= target or not self._thread.is_alive(), timeout
            )
            failed = self._first_failed is not None and self._first_failed <= target
            return self._done >= target and not failed

    def close(self, timeout_sec: float, *, deliver: bool = True) -> None:
        """Write what is queued and stop the thread (bounded by ``timeout_sec``); idempotent.

        ``deliver=False``: the caller holds a lock and calls ``notifier.deliver()`` itself.
        """
        try:
            self._close(timeout_sec)
        finally:
            if deliver:
                self._notifier.deliver()

    def _close(self, timeout_sec: float) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify_all()
        self._thread.join(timeout_sec)
        if self._thread.is_alive():
            self._warn("feedback writer did not finish within the close timeout")
            return
        self._recover_inline()

    # ------------------------------------------------------------------ writer thread
    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    while not self._due_locked():
                        if self._closing and not self._pending:
                            return
                        self._cond.wait(self._wait_sec_locked())
                    self._take_locked()
                self._write_inflight()
        except BaseException as exc:
            _LOG.error("feedback writer died: %s", describe_error(exc))
        finally:
            with self._cond:
                self._cond.notify_all()

    def _due_locked(self) -> bool:
        if not self._pending:
            return False
        return (
            self._closing
            or self._flush_target > self._done
            or len(self._pending) >= self._max_rows
            or time.monotonic() - self._pending[0].arrival >= self._interval
        )

    def _wait_sec_locked(self) -> float | None:
        if not self._pending:
            return None  # offer / flush / close notify
        due = self._pending[0].arrival + self._interval - time.monotonic()
        return min(max(due, 0.001), threading.TIMEOUT_MAX)

    def _take_locked(self) -> None:
        while self._pending and len(self._inflight) < self._max_rows:
            self._inflight.append(self._pending.popleft())

    # ------------------------------------------------------------------ writing
    def _write_kind(self, kind: str, entries: Sequence[tuple[int, Row]]) -> set[int]:
        """Write one partition per UTC date; return the sequence numbers that failed."""
        by_day: dict[str, list[tuple[int, Row]]] = {}
        failed: set[int] = set()
        for seq, row in entries:
            ts = row["timestamp"]
            assert isinstance(ts, int)
            try:
                by_day.setdefault(dt_of_us(ts), []).append((seq, row))
            except (OverflowError, ValueError):
                failed.add(seq)
        for day, group in by_day.items():
            try:
                path = self._partitions.write(kind, day, [row for _, row in group])
            except Exception as exc:
                failed.update(seq for seq, _ in group)
                self._warn(f"{kind} partition write failed: {describe_error(exc)}")
            else:
                self._notifier.add(LogKind(kind), path)
        return failed

    def _write_inflight(self) -> None:
        # A BaseException (a dying writer) leaves ``_inflight`` in place for close() to retry.
        batch = list(self._inflight)
        assigned = [(q.seq, q.item.assignment) for q in batch if q.item.assignment is not None]
        failed = self._write_kind(ASSIGNMENTS, assigned)
        assignments_ok = len(assigned) - len(failed)
        shown = [(q.seq, q.item.impression) for q in batch if q.seq not in failed]
        failed_shown = self._write_kind(IMPRESSIONS, shown)
        failed |= failed_shown
        if threading.current_thread() is self._thread:  # holds no lock here
            self._notifier.deliver()
        with self._cond:
            self._assignments_written += assignments_ok
            self._impressions_written += len(shown) - len(failed_shown)
            self._errors += len(failed)
            if failed:
                first = min(failed)
                if self._first_failed is None or first < self._first_failed:
                    self._first_failed = first
            self._done += len(batch)
            self._inflight.clear()
            self._cond.notify_all()

    def _recover_inline(self) -> None:
        """After the thread is gone: write what is left from the closing thread."""
        while True:
            with self._cond:
                if not self._inflight:
                    self._take_locked()
                if not self._inflight:
                    return
            try:
                self._write_inflight()
            except BaseException as exc:
                with self._cond:
                    lost = [*self._inflight, *self._pending]
                    self._errors += len(lost)
                    if lost and self._first_failed is None:
                        self._first_failed = lost[0].seq
                    self._done += len(lost)
                    self._inflight.clear()
                    self._pending.clear()
                    self._cond.notify_all()
                self._warn(f"impressions lost during close: {describe_error(exc)}")
                return


_LIVE: weakref.WeakSet[AsyncImpressionWriter] = weakref.WeakSet()


def _close_all_writers() -> None:
    for writer in list(_LIVE):
        writer.close(30.0)


atexit.register(_close_all_writers)
