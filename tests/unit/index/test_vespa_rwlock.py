"""Fair readers-writer lock of the Vespa backend (a Vespa replace is not atomic for search)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import pytest

from robosearch.index._vespa.rwlock import FairRWLock

pytestmark = pytest.mark.unit

WAIT = 5.0


def start(target: Callable[[], None]) -> threading.Thread:
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def wait_queued(lock: FairRWLock, n: int) -> None:
    deadline = time.monotonic() + WAIT
    while lock.waiting() < n:
        assert time.monotonic() < deadline, "the thread never queued"
        time.sleep(0.001)


def test_readers_share() -> None:
    lock = FairRWLock()
    both = threading.Barrier(2, timeout=WAIT)

    def reader() -> None:
        with lock.read():
            both.wait()  # only passes if both hold the lock at once

    threads = [start(reader), start(reader)]
    for t in threads:
        t.join(WAIT)
        assert not t.is_alive()
    assert not both.broken


def test_writer_excludes_readers_and_writers() -> None:
    lock = FairRWLock()
    log: list[str] = []

    def other_reader() -> None:
        with lock.read():
            log.append("read")

    def other_writer() -> None:
        with lock.write():
            log.append("write")

    with lock.write():
        threads = [start(other_reader), start(other_writer)]
        wait_queued(lock, 2)
        assert log == []
    for t in threads:
        t.join(WAIT)
    assert sorted(log) == ["read", "write"]


def test_a_waiting_writer_goes_before_later_readers() -> None:
    lock = FairRWLock()
    log: list[str] = []

    def writer() -> None:
        with lock.write():
            log.append("writer")

    def late_reader() -> None:
        with lock.read():
            log.append("late reader")

    with lock.read():
        w = start(writer)
        wait_queued(lock, 1)
        r = start(late_reader)
        wait_queued(lock, 2)
        time.sleep(0.02)
        assert log == [], "a later reader must not overtake the waiting writer"
    w.join(WAIT)
    r.join(WAIT)
    assert log == ["writer", "late reader"]


def test_readers_are_not_starved_by_a_busy_writer() -> None:
    lock = FairRWLock()
    stop = threading.Event()
    reads = [0]

    def writer() -> None:
        while not stop.is_set():
            with lock.write():
                time.sleep(0.001)

    def reader() -> None:
        while reads[0] < 20 and not stop.is_set():
            with lock.read():
                reads[0] += 1

    w = start(writer)
    r = start(reader)
    r.join(WAIT)
    stop.set()
    w.join(WAIT)
    assert reads[0] == 20


def test_an_exception_releases_the_lock() -> None:
    lock = FairRWLock()
    for hold in (lock.read, lock.write):
        with pytest.raises(RuntimeError), hold():
            raise RuntimeError("boom")
    with lock.write():
        pass


def test_an_interrupted_wait_leaves_the_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    lock = FairRWLock()

    def interrupted(*_: object, **__: object) -> bool:
        raise KeyboardInterrupt

    with lock.read():
        monkeypatch.setattr(lock._cond, "wait_for", interrupted)  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(KeyboardInterrupt), lock.write():
            pass
        monkeypatch.undo()
    assert lock.waiting() == 0
    with lock.write():
        pass
