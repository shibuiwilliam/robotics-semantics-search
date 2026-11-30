"""A fair readers-writer lock.

Vespa search is not atomic per document during a replacing put (measured, ADR-0014): recalls and
fetches share this lock and a write takes it exclusively, one chunk of documents at a time.
Requests are granted in arrival order (consecutive readers together), so neither side starves.
Not reentrant: code holding the lock must not acquire it again.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager

__all__ = ["FairRWLock"]


class FairRWLock:
    """First come, first served between readers and writers."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._queue: deque[object] = deque()
        self._readers = 0
        self._writing = False

    def waiting(self) -> int:
        """Number of requests not yet granted (diagnostics and tests)."""
        with self._cond:
            return len(self._queue)

    def _acquire(self, *, write: bool) -> None:
        ticket = object()
        with self._cond:
            self._queue.append(ticket)

            def my_turn() -> bool:
                if self._queue[0] is not ticket or self._writing:
                    return False
                return not write or self._readers == 0

            try:
                self._cond.wait_for(my_turn)
            except BaseException:  # interrupted: never leave a ticket that blocks everyone
                self._queue.remove(ticket)
                self._cond.notify_all()
                raise
            self._queue.popleft()
            if write:
                self._writing = True
            else:
                self._readers += 1
            self._cond.notify_all()  # the next reader in line may join

    @contextmanager
    def read(self) -> Generator[None]:
        self._acquire(write=False)
        try:
            yield
        finally:
            with self._cond:
                self._readers -= 1
                self._cond.notify_all()

    @contextmanager
    def write(self) -> Generator[None]:
        self._acquire(write=True)
        try:
            yield
        finally:
            with self._cond:
                self._writing = False
                self._cond.notify_all()
