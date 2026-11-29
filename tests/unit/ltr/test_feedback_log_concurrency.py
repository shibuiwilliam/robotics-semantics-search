"""Concurrency and crash safety of ``FeedbackLogSink``: concurrent writers, the bounded queue,
flush, a dying writer thread and a real SIGKILL."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr._logging import layout
from robosearch.ltr.feedback_log import (
    join_feedback,
    read_assignments,
    read_events,
    read_impressions,
)
from robosearch.schemas import MAX_EVENTS_PER_QUERY, FeedbackWriteError

from .test_feedback_log_support import (
    event_id,
    make_assignment,
    make_event,
    make_impression,
    pq,
    quiet_sink,
    stored_events,
    temps,
    visible,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
WAIT = 30.0


class Kill(BaseException):
    """Stands in for anything that unwinds a thread without being an ``Exception``."""


class Gate:
    """Block the publication of impression partitions until released."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        real = layout._replace  # pyright: ignore[reportPrivateUsage]

        def replace(src: Path, dst: Path) -> None:
            if dst.parent.parent.name == "impressions":
                self.entered.set()
                assert self.release.wait(WAIT)
            real(src, dst)

        monkeypatch.setattr(layout, "_replace", replace)


# ----------------------------------------------------------------------------- concurrency
def test_concurrent_batches_accept_each_event_id_exactly_once(tmp_path: Path) -> None:
    n_ids, n_threads = 120, 8
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())

        def submit(worker: int) -> list[tuple[str, str]]:
            rng = np.random.default_rng(worker)
            order = rng.permutation(n_ids).tolist()
            seen: list[tuple[str, str]] = []
            for start in range(0, n_ids, 7):
                batch = [make_event(i) for i in order[start : start + 7]]
                seen += [(o.event_id, o.status.value) for o in sink.record_events(batch)]
            return seen

        with ThreadPoolExecutor(n_threads) as pool:
            results = [pair for part in pool.map(submit, range(n_threads)) for pair in part]
        stats = sink.stats()
    accepted = Counter(i for i, s in results if s == "accepted")
    assert accepted == Counter(event_id(i) for i in range(n_ids))
    assert Counter(s for _, s in results) == {
        "accepted": n_ids,
        "duplicate": n_ids * (n_threads - 1),
    }
    assert stats["known_event_ids"] == n_ids
    assert Counter(e.event_id for e in stored_events(tmp_path)) == accepted


def test_concurrent_writers_cannot_exceed_the_query_limit(tmp_path: Path) -> None:
    per_thread, n_threads = 300, 5
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression())

        def submit(worker: int) -> list[str]:
            base = worker * per_thread
            seen: list[str] = []
            for start in range(0, per_thread, 100):
                batch = [make_event(base + start + i) for i in range(100)]
                seen += [o.status.value for o in sink.record_events(batch)]
            return seen

        with ThreadPoolExecutor(n_threads) as pool:
            results = [s for part in pool.map(submit, range(n_threads)) for s in part]
    assert Counter(results) == {
        "accepted": MAX_EVENTS_PER_QUERY,
        "query_limit": per_thread * n_threads - MAX_EVENTS_PER_QUERY,
    }
    assert len(stored_events(tmp_path)) == MAX_EVENTS_PER_QUERY


def test_concurrent_impressions_and_events(tmp_path: Path) -> None:
    n = 200
    with quiet_sink(tmp_path, flush_interval_sec=0.002, max_rows_per_partition=16) as sink:

        def session(i: int) -> str:
            query_id = f"Q-{i}"
            assert sink.record_impression(make_impression(query_id), make_assignment(query_id))
            return sink.record_events([make_event(i, query_id)])[0].status.value

        with ThreadPoolExecutor(8) as pool:
            assert set(pool.map(session, range(n))) == {"accepted"}
        assert sink.flush(WAIT)
        stats = sink.stats()
        assert stats["impressions_written"] == stats["assignments_written"] == n
        assert stats["impressions_pending"] == 0 and stats["impression_write_errors"] == 0
    wanted = {f"Q-{i}" for i in range(n)}
    assert {r.query_id for r in read_impressions(tmp_path)} == wanted
    assert {r.query_id for r in read_assignments(tmp_path)} == wanted
    assert len(read_events(tmp_path)) == n


def test_close_during_event_submission_loses_no_acknowledged_event(tmp_path: Path) -> None:
    sink = quiet_sink(tmp_path)
    sink.record_impression(make_impression())
    acknowledged: list[str] = []
    refused: list[str] = []
    started = threading.Event()

    def submit() -> None:
        for i in range(MAX_EVENTS_PER_QUERY):
            try:
                out = sink.record_events([make_event(i)])
            except FeedbackWriteError:
                refused.append(event_id(i))
                return
            acknowledged.append(out[0].event_id)
            if i == 5:
                started.set()

    worker = threading.Thread(target=submit)
    worker.start()
    assert started.wait(WAIT)
    sink.close()
    worker.join(WAIT)
    assert not worker.is_alive() and len(refused) <= 1
    assert [e.event_id for e in stored_events(tmp_path)] == acknowledged


# ----------------------------------------------------------------------------- queue and flush
def test_accepted_impression_is_visible_before_it_is_durable(tmp_path: Path) -> None:
    with quiet_sink(tmp_path) as sink:
        assert sink.record_impression(make_impression())
        assert visible(tmp_path) == []
        assert sink.record_events([make_event(1)])[0].status.value == "accepted"
        assert visible(tmp_path, "impressions") == []  # the event did not wait for it
        assert sink.flush(WAIT)
        assert len(visible(tmp_path, "impressions")) == 1


def test_age_and_row_count_trigger_writes_without_flush(tmp_path: Path) -> None:
    def wait_for(root: Path) -> None:
        deadline = time.monotonic() + WAIT
        while not visible(root, "impressions") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert visible(root, "impressions")

    with quiet_sink(tmp_path / "aged", flush_interval_sec=0.02) as aged:
        aged.record_impression(make_impression())
        wait_for(tmp_path / "aged")
    with quiet_sink(tmp_path / "full", max_rows_per_partition=3) as full:
        for i in range(3):
            full.record_impression(make_impression(f"Q-{i}"))
        wait_for(tmp_path / "full")


def test_full_queue_drops_the_new_impression_and_never_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = Gate(monkeypatch)
    sink = quiet_sink(tmp_path, queue_max_items=2, flush_interval_sec=0.001)
    try:
        assert sink.record_impression(make_impression("Q-0"))
        assert gate.entered.wait(WAIT)  # the writer is stuck publishing Q-0
        assert sink.record_impression(make_impression("Q-1"))
        start = time.perf_counter()
        assert sink.record_impression(make_impression("Q-2")) is False
        assert time.perf_counter() - start < 1.0
        stats = sink.stats()
        assert stats["impressions_dropped_queue_full"] == stats["impressions_dropped"] == 1
        assert stats["impressions_accepted"] == 2 and stats["impressions_pending"] == 2
        assert sink.flush(0.05) is False  # timeout
        out = sink.record_events([make_event(1, "Q-1"), make_event(2, "Q-2")])
        assert [o.status.value for o in out] == ["accepted", "unknown_query"]
    finally:
        gate.release.set()
        assert sink.flush(WAIT)
        sink.close()
    assert [r.query_id for r in read_impressions(tmp_path)] == ["Q-0", "Q-1"]


def test_failed_impression_write_is_counted_and_flush_reports_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout._replace  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        if dst.parent.parent.name == "impressions":
            raise OSError("disk full")
        real(src, dst)

    with quiet_sink(tmp_path) as sink:
        monkeypatch.setattr(layout, "_replace", replace)
        assert sink.record_impression(make_impression())
        assert sink.flush(WAIT) is False
        assert sink.stats()["impression_write_errors"] == 1
        monkeypatch.undo()
        assert sink.record_impression(make_impression("Q-2"))
        assert sink.flush(WAIT) is False  # something accepted before the call is not durable
        assert sink.stats()["impressions_written"] == 1
    assert [r.query_id for r in read_impressions(tmp_path)] == ["Q-2"]
    assert temps(tmp_path) == []


def test_impression_is_not_written_without_its_assignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout._replace  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        if dst.parent.parent.name == "assignments":
            raise OSError("disk full")
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", replace)
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression("with"), make_assignment("with"))
        sink.record_impression(make_impression("without"))
        assert sink.flush(WAIT) is False
        stats = sink.stats()
        assert stats["impression_write_errors"] == 1 and stats["assignments_written"] == 0
    assert [r.query_id for r in read_impressions(tmp_path)] == ["without"]


def test_assignments_are_published_before_impressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    real = layout._replace  # pyright: ignore[reportPrivateUsage]

    def replace(src: Path, dst: Path) -> None:
        order.append(dst.parent.parent.name)
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", replace)
    with quiet_sink(tmp_path) as sink:
        sink.record_impression(make_impression(), make_assignment())
    assert order == ["assignments", "impressions"]


def test_dying_writer_thread_is_recovered_by_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = layout._replace  # pyright: ignore[reportPrivateUsage]
    fired: list[str] = []

    def die_once(src: Path, dst: Path) -> None:
        if not fired:
            fired.append(dst.name)
            raise Kill
        real(src, dst)

    monkeypatch.setattr(layout, "_replace", die_once)
    sink = quiet_sink(tmp_path)
    try:
        assert sink.record_impression(make_impression())
        assert sink.flush(WAIT) is False  # returns as soon as the writer is gone
        assert fired and visible(tmp_path) == [] and temps(tmp_path) == []
        deadline = time.monotonic() + WAIT
        while sink._writer.thread.is_alive() and time.monotonic() < deadline:  # pyright: ignore[reportPrivateUsage]
            time.sleep(0.01)
        assert sink.record_impression(make_impression("Q-2")) is False
        assert sink.stats()["impressions_dropped_writer_dead"] == 1
        assert sink.record_events([make_event(1)])[0].status.value == "accepted"
    finally:
        start = time.perf_counter()
        sink.close()
        assert time.perf_counter() - start < 10
    assert [r.query_id for r in read_impressions(tmp_path)] == ["Q-1"]
    assert sink.flush(1.0) is True


# ----------------------------------------------------------------------------- SIGKILL
_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from robosearch.ltr.feedback_log import FeedbackLogSink
    from tests.unit.ltr.test_feedback_log_support import (
        make_assignment, make_event, make_impression,
    )

    sink = FeedbackLogSink(
        Path(sys.argv[1]), flush_interval_sec=0.005, queue_max_items=100000
    )
    i = 0
    while True:
        query_id = f"Q-{i}"
        sink.record_impression(make_impression(query_id), make_assignment(query_id))
        outcome = sink.record_events([make_event(i, query_id)])[0]
        if outcome.status.value == "accepted":
            print(i, flush=True)
        i += 1
    """
)


@pytest.mark.parametrize("extra_delay_sec", [0.0, 0.053, 0.21])
def test_sigkill_leaves_no_torn_partition_and_keeps_acknowledged_events(
    tmp_path: Path, extra_delay_sec: float
) -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), str(REPO / "src")])
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        cwd=REPO,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert proc.stdout is not None
        lines = [proc.stdout.readline() for _ in range(25)]
        time.sleep(extra_delay_sec)
        proc.send_signal(signal.SIGKILL)
        lines += proc.stdout.readlines()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == -signal.SIGKILL
    acknowledged = [int(x) for x in lines if x.endswith("\n")]
    assert len(acknowledged) >= 25
    parts = visible(tmp_path)
    for part in parts:  # every visible partition is a complete, readable Parquet file
        assert pq.read_metadata(part).num_rows == pq.ParquetFile(part).read().num_rows > 0
    stored = {e.event_id for e in read_events(tmp_path)}
    assert {event_id(i) for i in acknowledged} <= stored  # durable on return
    shown = {r.query_id for r in read_impressions(tmp_path)}
    assert shown <= {r.query_id for r in read_assignments(tmp_path)}
    join = join_feedback(tmp_path, tmp_path / "no-search-log")
    assert join.stats.events == len(stored)
    assert join.stats.events_no_impression == len(
        [e for e in read_events(tmp_path) if e.query_id not in shown]
    )
    left = temps(tmp_path)
    with quiet_sink(tmp_path) as again:
        assert again.stats()["swept_temps"] == len(left)
        assert again.stats()["load_errors"] == 0
        replay = [make_event(i, f"Q-{i}") for i in acknowledged]
        assert {o.status.value for o in again.record_events(replay)} == {"duplicate"}
    assert temps(tmp_path) == []
    assert {e.event_id for e in read_events(tmp_path)} == stored
