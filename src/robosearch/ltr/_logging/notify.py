"""Exception-proof calls of a :data:`~robosearch.ltr.base.PartitionListener` (ADR-0016).

Shared by the search-log and the feedback-log writer. A writer calls the listener only after the
partition is visible and durable, and never while it holds one of its locks: where it cannot call
at once (it is inside a lock) it :meth:`~PartitionNotifier.add`\\ s the partition and calls
:meth:`~PartitionNotifier.deliver` after releasing it. Whatever the listener raises is swallowed
and counted. Without a listener every method does nothing.

Interpreter exit: a writer with a listener registers itself (:func:`register_mirrored`). Whoever
receives the partitions calls :func:`flush_mirrored` before it stops receiving, so that the order
of the ``atexit`` handlers (it follows the import order) does not decide what reaches the mirror.
This only FLUSHES: the writers stay open, and their own exit handlers close them as before,
mirror or not.
"""

from __future__ import annotations

import contextlib
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from robosearch.ltr.base import PartitionListener
from robosearch.schemas import LogKind

__all__ = ["MirroredWriter", "PartitionNotifier", "flush_mirrored", "register_mirrored"]


class MirroredWriter(Protocol):
    """A log writer whose published partitions go to a listener."""

    def flush(self, timeout_sec: float, /) -> object:
        """Publish what was accepted, waiting about ``timeout_sec`` per internal wait."""
        ...


_MIRRORED: weakref.WeakSet[MirroredWriter] = weakref.WeakSet()
_MIRRORED_LOCK = threading.Lock()


def register_mirrored(writer: MirroredWriter) -> None:
    """Include ``writer`` (held weakly) in :func:`flush_mirrored`."""
    with _MIRRORED_LOCK:
        _MIRRORED.add(writer)


def flush_mirrored(budget_sec: float) -> None:
    """Flush every live registered writer within about ``budget_sec`` in total. Never raises an
    ``Exception``; a writer that is closed returns at once and a stalled one costs at most its
    share of the budget."""
    deadline = time.monotonic() + budget_sec
    with _MIRRORED_LOCK:
        writers = list(_MIRRORED)
    for writer in writers:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return
        with contextlib.suppress(Exception):
            # half: ``FeatureLogger.flush`` waits up to its timeout twice (queue, then writer)
            writer.flush(remaining / 2.0)


class PartitionNotifier:
    """Thread-safe. ``warn`` receives one message per swallowed error (it should rate-limit)."""

    def __init__(self, listener: PartitionListener | None, warn: Callable[[str], None]) -> None:
        self._listener = listener
        self._warn = warn
        self._pending: deque[tuple[LogKind, Path]] = deque()
        self._lock = threading.Lock()  # only the error counter; never held around a call
        self._errors = 0

    @property
    def enabled(self) -> bool:
        return self._listener is not None

    @property
    def errors(self) -> int:
        """Listener calls that raised."""
        with self._lock:
            return self._errors

    def call(self, kind: LogKind, partition: Path) -> None:
        """Report one published partition now. The caller holds no writer lock. Never raises."""
        if self._listener is None:
            return
        try:
            self._listener(kind, partition)
        except BaseException as exc:  # the contract: nothing a mirror does reaches the writer
            with self._lock:
                self._errors += 1
            with contextlib.suppress(Exception):  # the type only: a message may hold anything
                self._warn(f"partition listener failed: {type(exc).__name__}")

    def add(self, kind: LogKind, partition: Path) -> None:
        """Remember a published partition for the next :meth:`deliver`."""
        if self._listener is not None:
            self._pending.append((kind, partition))

    def deliver(self) -> None:
        """Report everything :meth:`add`\\ ed. The caller holds no writer lock. Never raises."""
        while True:
            try:
                kind, partition = self._pending.popleft()
            except IndexError:
                return
            self.call(kind, partition)
