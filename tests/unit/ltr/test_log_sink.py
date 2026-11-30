"""``ltr/log_sink.py``: reading partitions, the bounded shipper and the backfill (ADR-0016)."""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._logging.layout import FeatureLogError
from robosearch.ltr._logging.reader import FeatureSpecMismatch
from robosearch.ltr.base import PartitionListener, PartitionShipper, ShipperStats
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.ltr.log_sink import BackfillReport, LogShipper, backfill, read_partition_entries
from robosearch.schemas import LogEntry, LogKind

from .test_feature_logger_support import T0, make_world
from .test_feedback_log_support import make_event, make_impression, visible
from .test_log_sink_support import (
    FakeSink,
    FlakySink,
    HangingSink,
    RaisingSink,
    local_snapshot,
    logger_config,
    sink_snapshot,
    write_all,
)

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info

REPO = Path(__file__).resolve().parents[3]


def write_logs(tmp_path: Path) -> tuple[Path, Path]:
    search, feedback = tmp_path / "search", tmp_path / "feedback"
    with (
        FeatureLogger(search, logger_config()) as logger,
        FeedbackLogSink(feedback, flush_interval_sec=3600.0) as sink,
    ):
        write_all(
            search,
            feedback,
            logger=logger,
            sink=sink,
            make_other=lambda: FeedbackLogSink(feedback, flush_interval_sec=3600.0),
        )
    return search, feedback


def one_partition(tmp_path: Path, n: int = 3) -> Path:
    with FeatureLogger(tmp_path, logger_config()) as logger:
        logger.log_candidates(make_world(n).logs)
    (path,) = visible(tmp_path, "features")
    return path


def name_of(path: Path) -> str:
    return "/".join(path.parts[-3:])


def consistent(stats: ShipperStats) -> bool:
    return stats.accepted == stats.shipped + stats.failed + stats.pending


def break_spec(path: Path) -> None:
    """Rewrite a features partition as one of another ``FEATURE_SPEC``."""
    table = pq.read_table(path)
    meta = dict(table.schema.metadata)
    meta[b"robosearch.feature_names"] = b'["another_feature"]'
    pq.write_table(table.replace_schema_metadata(meta), path)


# ------------------------------------------------------------------------------ reading
def test_read_partition_entries_matches_the_local_readers(tmp_path: Path) -> None:
    search, feedback = write_logs(tmp_path)
    sink = FakeSink()
    seen: set[LogKind] = set()
    for kind in LogKind:
        root = search if kind in (LogKind.queries, LogKind.features) else feedback
        for path in visible(root, kind.value):
            entries = read_partition_entries(kind, path)
            assert entries
            assert [e.position.row for e in entries] == list(range(len(entries)))
            assert {(e.position.dt, e.position.file) for e in entries} == {
                (path.parent.name[3:], path.name)
            }
            assert all(e.kind is kind for e in entries)
            sink.write(kind, entries)
            seen.add(kind)
    assert seen == set(LogKind)
    assert sink_snapshot(sink) == local_snapshot(search, feedback)


def test_the_duplicate_cases_are_really_in_the_local_log(tmp_path: Path) -> None:
    """Guards the round-trip tests against a vacuous data set."""
    search, feedback = write_logs(tmp_path)
    raw: dict[LogKind, list[LogEntry]] = {}
    for kind in LogKind:
        root = search if kind in (LogKind.queries, LogKind.features) else feedback
        raw[kind] = [e for p in visible(root, kind.value) for e in read_partition_entries(kind, p)]
    for kind in LogKind:
        assert len({e.natural_key for e in raw[kind]}) < len(raw[kind]), kind
    local = local_snapshot(search, feedback)
    cleared = [v for k, v in local[LogKind.features].items() if k == ("Q-1", "SEG-0")]
    assert '"rank_displayed":null' in cleared[0]
    assert '"model_version":"model-v3"' in local[LogKind.queries][("Q-1",)]
    event = local[LogKind.events][(f"{4:032x}",)]
    assert '"query_id":"Q-1"' in event
    assert '"-0.0' not in event
    assert any('"anomaly_score":-0.0' in v for v in local[LogKind.features].values())


def test_read_partition_entries_refuses_another_feature_spec(tmp_path: Path) -> None:
    path = one_partition(tmp_path)
    break_spec(path)
    with pytest.raises(FeatureSpecMismatch):
        read_partition_entries(LogKind.features, path)


@pytest.mark.parametrize("kind", list(LogKind))
def test_read_partition_entries_refuses_garbage(tmp_path: Path, kind: LogKind) -> None:
    path = tmp_path / kind.value / "dt=2026-11-30" / f"part-000001-{'0' * 32}.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"not parquet")
    with pytest.raises(FeatureLogError):
        read_partition_entries(kind, path)
    path.unlink()
    with pytest.raises(FeatureLogError):
        read_partition_entries(kind, path)


def test_read_partition_entries_refuses_a_path_that_is_no_partition(tmp_path: Path) -> None:
    path = one_partition(tmp_path)
    moved = tmp_path / path.name
    moved.write_bytes(path.read_bytes())
    with pytest.raises(FeatureLogError, match="not a log partition"):
        read_partition_entries(LogKind.features, moved)
    temp = path.with_name(f".{path.name}.1.00000000.logtmp")
    temp.write_bytes(path.read_bytes())
    with pytest.raises(FeatureLogError, match="not a log partition"):
        read_partition_entries(LogKind.features, temp)


def test_an_invalid_record_is_refused_without_echoing_it(tmp_path: Path) -> None:
    with FeedbackLogSink(tmp_path, flush_interval_sec=3600.0) as sink:
        sink.record_impression(make_impression("Q-secret-content"))
    (path,) = visible(tmp_path, "impressions")
    with pytest.raises(FeatureLogError) as caught:
        read_partition_entries(LogKind.assignments, path)  # an impression is no assignment
    assert "Q-secret-content" not in str(caught.value)
    assert str(tmp_path) not in str(caught.value)


# ------------------------------------------------------------------------------ shipper
def test_shipper_satisfies_the_protocol_and_delivers(tmp_path: Path) -> None:
    sink = FakeSink()
    shipper = LogShipper(sink)
    assert isinstance(shipper, PartitionShipper)
    listener: PartitionListener = shipper.submit
    path = one_partition(tmp_path)
    assert listener(LogKind.features, path) is True
    assert shipper.flush(10.0)
    assert shipper.stats() == ShipperStats(1, 1, 0, 0, 0, 3)
    assert sink.count(LogKind.features) == 3
    shipper.close()
    assert not sink.closed  # the caller owns the sink
    assert shipper.submit(LogKind.features, path) is False
    assert shipper.stats() == ShipperStats(1, 1, 0, 1, 0, 3)
    shipper.close()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_pending": 0},
        {"retries": -1},
        {"backoff_sec": -0.1},
        {"backoff_sec": float("nan")},
        {"backoff_sec": float("inf")},
    ],
)
def test_shipper_validates_its_arguments(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        LogShipper(FakeSink(), **kwargs)


def test_submit_does_no_io_and_a_missing_partition_fails(tmp_path: Path) -> None:
    with LogShipper(FakeSink(), retries=0) as shipper:
        missing = tmp_path / "features" / "dt=2026-11-30" / f"part-000001-{'0' * 32}.parquet"
        assert shipper.submit(LogKind.features, missing) is True
        assert shipper.flush(10.0)
        assert shipper.stats().failed == 1
        good = one_partition(tmp_path / "ok")
        assert shipper.submit(LogKind.features, good)  # the worker survived
        assert shipper.flush(10.0)
        assert shipper.stats().shipped == 1


def test_submit_never_raises() -> None:
    with LogShipper(FakeSink()) as shipper:
        assert shipper.submit("no such kind", Path("x")) is False  # type: ignore[arg-type]
        assert shipper.submit(LogKind.queries, None) is False  # type: ignore[arg-type]
        assert shipper.stats().dropped == 2


def test_shipper_retries_with_backoff(tmp_path: Path) -> None:
    sink = FlakySink(2)
    path = one_partition(tmp_path)
    with LogShipper(sink, retries=2, backoff_sec=0.05) as shipper:
        started = time.monotonic()
        shipper.submit(LogKind.features, path)
        assert shipper.flush(10.0)
        assert time.monotonic() - started >= 0.05 + 0.1
        assert sink.attempts == 3
        assert shipper.stats() == ShipperStats(1, 1, 0, 0, 0, 3)


def test_shipper_gives_up_after_its_retries(tmp_path: Path) -> None:
    sink = RaisingSink()
    path = one_partition(tmp_path)
    with LogShipper(sink, retries=3, backoff_sec=0.0) as shipper:
        shipper.submit(LogKind.features, path)
        assert shipper.flush(10.0)
        assert sink.attempts == 4
        assert shipper.stats() == ShipperStats(1, 0, 1, 0, 0, 0)


@pytest.mark.parametrize("error", [RuntimeError("password=hunter2"), KeyboardInterrupt()])
def test_a_misbehaving_sink_is_counted_and_not_retried(
    tmp_path: Path, error: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    sink = RaisingSink(error)
    path = one_partition(tmp_path)
    with caplog.at_level(logging.WARNING), LogShipper(sink, retries=3, backoff_sec=0.0) as shipper:
        shipper.submit(LogKind.features, path)
        shipper.submit(LogKind.features, path)
        assert shipper.flush(10.0)
        assert sink.attempts == 2
        assert shipper.stats().failed == 2
    assert "hunter2" not in caplog.text and str(tmp_path) not in caplog.text
    assert name_of(path) in caplog.text


def test_full_queue_drops_new_partitions_and_bounds_memory(tmp_path: Path) -> None:
    sink = HangingSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink, max_pending=2, retries=0)
    try:
        assert shipper.submit(LogKind.features, path)
        assert sink.entered.wait(10.0)  # in flight: not part of the queue
        accepted = [shipper.submit(LogKind.features, path) for _ in range(50)]
        assert accepted == [True, True] + [False] * 48
        stats = shipper.stats()
        assert stats == ShipperStats(3, 0, 0, 48, 3, 0)
        assert shipper.flush(0.1) is False
    finally:
        sink.release()
        shipper.close()
    assert consistent(shipper.stats())


def test_close_is_bounded_by_its_timeout_with_a_hung_sink(tmp_path: Path) -> None:
    sink = HangingSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink, retries=5, backoff_sec=30.0)
    try:
        for _ in range(4):
            shipper.submit(LogKind.features, path)
        assert sink.entered.wait(10.0)
        started = time.monotonic()
        shipper.close(0.3)
        shipper.close(0.3)
        assert time.monotonic() - started < 3.0
        stats = shipper.stats()
        assert consistent(stats) and stats.shipped == 0
        assert (stats.failed, stats.pending) == (3, 1)  # abandoned; the hung one is in flight
        assert shipper.submit(LogKind.features, path) is False
    finally:
        sink.release()
    deadline = time.monotonic() + 10.0
    while shipper.stats().pending and time.monotonic() < deadline:
        time.sleep(0.01)
    assert shipper.stats().failed == 4  # released after close: no retry


def test_close_interrupts_a_backoff_sleep(tmp_path: Path) -> None:
    sink = RaisingSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink, retries=5, backoff_sec=30.0)
    shipper.submit(LogKind.features, path)
    started = time.monotonic()
    shipper.close(0.2)
    assert time.monotonic() - started < 3.0
    assert shipper.flush(5.0)
    assert shipper.stats().failed == 1 and sink.attempts == 1


def test_closing_again_is_silent(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    shipper = LogShipper(RaisingSink(), retries=0)
    shipper.submit(LogKind.features, one_partition(tmp_path))
    assert shipper.flush(10.0)
    with caplog.at_level(logging.WARNING):
        shipper.close()
        assert "undelivered partitions" in caplog.text
        caplog.clear()
        shipper.close()
    assert caplog.text == ""


def test_close_drains_what_is_queued(tmp_path: Path) -> None:
    sink = FakeSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink)
    for _ in range(20):
        assert shipper.submit(LogKind.features, path)
    shipper.close(30.0)
    assert shipper.stats() == ShipperStats(20, 20, 0, 0, 0, 60)


@pytest.mark.parametrize("timeout", [-1.0, 0.0, float("nan"), float("inf")])
def test_close_and_flush_accept_any_timeout(timeout: float) -> None:
    shipper = LogShipper(FakeSink())
    assert shipper.flush(timeout) is True
    shipper.close(timeout)


def test_submit_returns_quickly_while_the_sink_hangs(tmp_path: Path) -> None:
    sink = HangingSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink, max_pending=4)
    try:
        shipper.submit(LogKind.features, path)
        assert sink.entered.wait(10.0)
        started = time.monotonic()
        for _ in range(1000):
            shipper.submit(LogKind.features, path)
        shipper.stats()
        assert time.monotonic() - started < 1.0
    finally:
        sink.release()
        shipper.close(1.0)


def test_concurrent_submitters_keep_the_counters_consistent(tmp_path: Path) -> None:
    sink = FakeSink()
    path = one_partition(tmp_path)
    shipper = LogShipper(sink, max_pending=8)

    def hammer() -> None:
        for _ in range(100):
            shipper.submit(LogKind.features, path)

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert shipper.flush(60.0)
    shipper.close()
    stats = shipper.stats()
    assert stats.accepted + stats.dropped == 800
    assert consistent(stats) and stats.shipped == stats.accepted and stats.pending == 0


@pytest.mark.parametrize("close_explicitly", [False, True])
def test_a_hung_sink_cannot_keep_the_process_alive(tmp_path: Path, close_explicitly: bool) -> None:
    path = one_partition(tmp_path)
    code = textwrap.dedent(
        """
        import sys, threading
        from pathlib import Path
        from robosearch.ltr.log_sink import LogShipper
        from robosearch.schemas import LogKind

        entered = threading.Event()

        class Hang:
            def write(self, kind, entries):
                entered.set()
                threading.Event().wait()

        shipper = LogShipper(Hang())
        shipper.submit(LogKind.features, Path(sys.argv[1]))
        assert entered.wait(30)
        if sys.argv[2] == "1":
            shipper.close(0.2)
        print("done")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(path), "1" if close_explicitly else "0"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "done"


def test_the_exit_of_a_process_that_never_closes_is_clean(tmp_path: Path) -> None:
    """Loggers flush at interpreter exit with a live mirror: the local log is complete."""
    code = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from robosearch.ltr.feature_logger import FeatureLogger
        from robosearch.ltr.feedback_log import FeedbackLogSink
        from robosearch.ltr.log_sink import LogShipper
        from tests.unit.ltr.test_feature_logger_support import make_world
        from tests.unit.ltr.test_feedback_log_support import make_impression
        from tests.unit.ltr.test_log_sink_support import FakeSink, logger_config

        root = Path(sys.argv[1])
        shipper = LogShipper(FakeSink())
        logger = FeatureLogger(root / "search", logger_config(), on_partition=shipper.submit)
        sink = FeedbackLogSink(
            root / "feedback", flush_interval_sec=3600.0, on_partition=shipper.submit
        )
        world = make_world(5)
        logger.log_query(world.record, world.vectors)
        logger.log_candidates(world.logs)
        sink.record_impression(make_impression())
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr, proc.stderr
    assert len(visible(tmp_path / "search", "queries")) == 1
    assert len(visible(tmp_path / "search", "features")) == 1
    assert len(visible(tmp_path / "feedback", "impressions")) == 1


# ------------------------------------------------------------------------------ backfill
def test_backfill_sends_everything_and_resending_is_harmless(tmp_path: Path) -> None:
    search, feedback = write_logs(tmp_path)
    sink = FakeSink()
    n_files = len(visible(search)) + len(visible(feedback))
    first = backfill(sink, search_root=search, feedback_root=feedback)
    assert first.partitions == n_files and first.failed == () and first.skipped == ()
    assert first.rows == len(sink.rows) > sum(sink.count(k) for k in LogKind)
    assert sink_snapshot(sink) == local_snapshot(search, feedback)
    second = backfill(sink, search_root=search, feedback_root=feedback)
    assert second == first and len(sink.rows) == first.rows


def test_backfill_batches_small_partitions(tmp_path: Path) -> None:
    search, feedback = write_logs(tmp_path)
    sink = FakeSink()
    backfill(sink, search_root=search, feedback_root=feedback)
    assert [k for k, _ in sink.writes] == list(LogKind)  # one write per table
    per_partition = FakeSink()
    report = backfill(per_partition, search_root=search, feedback_root=feedback, batch_rows=1)
    assert len(per_partition.writes) == report.partitions
    assert per_partition.rows == sink.rows


def test_backfill_selects_kinds_and_dates(tmp_path: Path) -> None:
    search = tmp_path / "search"
    with FeatureLogger(search, logger_config()) as logger:
        for i, offset in enumerate((0, 1, 2)):
            world = make_world(
                2, query_id=f"Q-{i}", timestamp=T0 + timedelta(days=offset), id_prefix=f"S{i}"
            )
            logger.log_query(world.record, world.vectors)
            logger.log_candidates(world.logs)
            assert logger.flush(30.0)
    empty = tmp_path / "no-feedback-yet"
    sink = FakeSink()
    day = date(2026, 11, 28)
    report = backfill(
        sink,
        search_root=search,
        feedback_root=empty,
        kinds=[LogKind.features],
        date_from=day,
        date_to=day,
    )
    assert report == BackfillReport(partitions=1, rows=2)
    assert sink.count(LogKind.queries) == 0
    assert {e.position.dt for e in sink.read(LogKind.features)} == {"2026-11-28"}
    everything = backfill(sink, search_root=str(search), feedback_root=str(empty))
    assert everything == BackfillReport(partitions=6, rows=9)
    assert not empty.exists()  # read-only


def test_backfill_reports_failed_and_skipped_partitions(tmp_path: Path) -> None:
    search, feedback = write_logs(tmp_path)
    features = visible(search, "features")
    break_spec(features[0])
    queries = visible(search, "queries")
    queries[0].write_bytes(b"garbage")
    sink = FakeSink()
    report = backfill(sink, search_root=search, feedback_root=feedback)
    assert report.skipped == (name_of(features[0]),)
    assert report.failed == (name_of(queries[0]),)
    assert report.partitions == len(visible(search)) + len(visible(feedback)) - 2


class _FailsFor(FakeSink):
    def __init__(self, kind: LogKind, error: Exception) -> None:
        super().__init__()
        self.bad, self.error = kind, error

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        if kind is self.bad:
            raise self.error
        return super().write(kind, entries)


@pytest.mark.parametrize("error_type", ["sink", "other"])
def test_backfill_names_every_partition_of_a_failed_write(
    tmp_path: Path, error_type: str, caplog: pytest.LogCaptureFixture
) -> None:
    from robosearch.schemas.errors import LogSinkError

    error = LogSinkError("down") if error_type == "sink" else RuntimeError("token=hunter2")
    search, feedback = write_logs(tmp_path)
    sink = _FailsFor(LogKind.events, error)
    with caplog.at_level(logging.WARNING):
        report = backfill(sink, search_root=search, feedback_root=feedback)
    assert report.failed == tuple(name_of(p) for p in visible(feedback, "events"))
    assert all(name.startswith("events/dt=") for name in report.failed)
    assert report.partitions == len(visible(search)) + len(visible(feedback)) - len(report.failed)
    assert sink.count(LogKind.queries) == 3
    assert "hunter2" not in caplog.text


def test_backfill_validates_the_batch_size(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="batch_rows"):
        backfill(FakeSink(), search_root=tmp_path, feedback_root=tmp_path, batch_rows=0)


def test_events_written_during_a_backfill_are_picked_up_by_the_next(tmp_path: Path) -> None:
    feedback = tmp_path / "feedback"
    sink = FakeSink()
    with FeedbackLogSink(feedback, flush_interval_sec=3600.0) as log:
        log.record_impression(make_impression())
        log.record_events([make_event(1)])
        first = backfill(sink, search_root=tmp_path / "search", feedback_root=feedback)
        log.record_events([make_event(2)])
        assert log.flush(30.0)
        second = backfill(sink, search_root=tmp_path / "search", feedback_root=feedback)
    assert second.partitions == first.partitions + 2  # event 2 and the flushed impression
    assert sink.count(LogKind.events) == 2
