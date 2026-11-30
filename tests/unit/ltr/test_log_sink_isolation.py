"""Failure isolation (ADR-0016 acceptance 2): no mirror failure reaches the serving logs.

For every broken mirror, the public logging calls return what they return without a mirror, in
bounded time, the local logs are complete, the counters show the failure, and a later backfill
into a working sink delivers everything.
"""

from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr.base import LogSink, ShipperStats
from robosearch.ltr.feature_logger import FeatureLogger, LoggerStats
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.ltr.log_sink import LogShipper, backfill
from robosearch.schemas.errors import LogSinkError

from .test_log_sink_support import (
    FakeSink,
    HangingSink,
    RaisingSink,
    Returns,
    Snapshot,
    closed_port,
    local_snapshot,
    logger_config,
    silent_server,
    sink_snapshot,
    write_all,
)

SCENARIO_LIMIT_SEC = 15.0
"""Far above the run without a mirror (well under a second), far below any sink timeout."""
HUNG_TIMEOUT_SEC = 60
"""Socket timeout of the hung ClickHouse sink: a call that waited for it would break the limit."""


@dataclass
class Run:
    returns: Returns
    local: Snapshot
    logger: LoggerStats
    feedback: dict[str, int]
    partitions: int
    seconds: float


def run_scenario(root: Path, shipper: LogShipper | None) -> Run:
    search, feedback = root / "search", root / "feedback"
    listener = None if shipper is None else shipper.submit
    started = time.monotonic()
    logger = FeatureLogger(search, logger_config(), on_partition=listener)
    sink = FeedbackLogSink(feedback, flush_interval_sec=3600.0, on_partition=listener)
    returns = write_all(
        search,
        feedback,
        logger=logger,
        sink=sink,
        make_other=lambda: FeedbackLogSink(
            feedback, flush_interval_sec=3600.0, on_partition=listener
        ),
    )
    logger.close()
    sink.close()
    seconds = time.monotonic() - started
    stats = dict(sink.stats())
    assert stats.pop("listener_errors", 0) == 0
    assert logger.listener_errors == 0
    return Run(
        returns,
        local_snapshot(search, feedback),
        logger.stats,
        stats,
        len(list(root.rglob("part-*.parquet"))),
        seconds,
    )


@pytest.fixture
def baseline(tmp_path: Path) -> Run:
    return run_scenario(tmp_path / "baseline", None)


def check_isolated(
    root: Path, baseline: Run, shipper: LogShipper, *, close_timeout: float = 0.5
) -> ShipperStats:
    run = run_scenario(root, shipper)
    assert run.seconds < SCENARIO_LIMIT_SEC
    assert run.returns == baseline.returns
    assert run.local == baseline.local
    assert run.logger == baseline.logger
    assert run.feedback == baseline.feedback
    assert run.partitions == baseline.partitions
    started = time.monotonic()
    shipper.close(close_timeout)
    assert time.monotonic() - started < close_timeout + 3.0
    stats = shipper.stats()
    assert stats.accepted + stats.dropped == run.partitions  # every partition was offered
    assert stats.accepted == stats.shipped + stats.failed + stats.pending
    assert stats.shipped == 0 and stats.rows_shipped == 0
    recovered = FakeSink()
    report = backfill(recovered, search_root=root / "search", feedback_root=root / "feedback")
    assert report.failed == () and report.skipped == () and report.partitions == run.partitions
    assert sink_snapshot(recovered) == baseline.local
    return stats


def test_baseline_is_not_vacuous(baseline: Run) -> None:
    assert all(baseline.local.values())
    assert baseline.partitions > 10
    assert baseline.logger.errors == 0 and baseline.logger.dropped == 0
    assert baseline.seconds < SCENARIO_LIMIT_SEC / 3


def test_sink_that_raises(tmp_path: Path, baseline: Run) -> None:
    sink = RaisingSink()
    stats = check_isolated(
        tmp_path / "run", baseline, LogShipper(sink, retries=1, backoff_sec=0.0), close_timeout=20
    )
    assert stats.failed == baseline.partitions and stats.pending == 0
    assert sink.attempts == 2 * baseline.partitions


def test_sink_that_raises_something_else(tmp_path: Path, baseline: Run) -> None:
    sink = RaisingSink(SystemExit(1))
    stats = check_isolated(tmp_path / "run", baseline, LogShipper(sink), close_timeout=20)
    assert stats.failed == baseline.partitions


def test_sink_that_hangs(tmp_path: Path, baseline: Run) -> None:
    sink = HangingSink()
    try:
        stats = check_isolated(tmp_path / "run", baseline, LogShipper(sink))
        assert sink.entered.is_set()
        assert stats.pending == 1 and stats.failed == baseline.partitions - 1
    finally:
        sink.release()


def test_full_queue(tmp_path: Path, baseline: Run) -> None:
    sink = HangingSink()
    try:
        stats = check_isolated(tmp_path / "run", baseline, LogShipper(sink, max_pending=1))
        assert stats.dropped >= baseline.partitions - 2 > 0
    finally:
        sink.release()


@contextmanager
def clickhouse_at(port: int, **kwargs: Any) -> Generator[LogSink]:
    pytest.importorskip("clickhouse_connect")
    from robosearch.ltr.clickhouse_sink import ClickHouseLogSink

    options: dict[str, object] = {
        "host": "127.0.0.1",
        "port": port,
        "secure": False,
        "database": "robosearch",
        "username": "robosearch",
        "password": "not-a-real-password",
    }
    sink = ClickHouseLogSink(options, **kwargs)
    try:
        yield sink
    finally:
        sink.close()


def test_clickhouse_sink_on_a_closed_port(
    tmp_path: Path, baseline: Run, caplog: pytest.LogCaptureFixture
) -> None:
    with clickhouse_at(closed_port()) as sink:
        shipper = LogShipper(sink, retries=0)
        stats = check_isolated(tmp_path / "run", baseline, shipper, close_timeout=30)
        assert stats.failed == baseline.partitions and stats.pending == 0
        with pytest.raises(LogSinkError):
            sink.ensure_schema()
    assert "not-a-real-password" not in caplog.text


def test_clickhouse_sink_against_a_server_that_never_answers(tmp_path: Path, baseline: Run) -> None:
    with (
        silent_server() as stub,
        clickhouse_at(stub.port, send_receive_timeout_sec=HUNG_TIMEOUT_SEC) as sink,
    ):
        stats = check_isolated(tmp_path / "run", baseline, LogShipper(sink, retries=0))
        assert stub.connections  # the sink really was waiting on it
        assert stats.pending == 1
