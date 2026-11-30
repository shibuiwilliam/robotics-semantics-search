"""The ``on_partition`` hook of the two local log writers (ADR-0016)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from robosearch.ltr._logging import layout
from robosearch.ltr.feature_logger import FeatureLogger, read_feature_logs, read_query_log
from robosearch.ltr.feedback_log import FeedbackLogSink, read_events, read_impressions
from robosearch.schemas import FeedbackWriteError, LogKind

from .test_feature_logger_support import make_world
from .test_feedback_log_support import make_assignment, make_event, make_impression, visible
from .test_log_sink_support import logger_config

Calls = list[tuple[LogKind, Path, bool]]


class Boom(BaseException):
    """Not an ``Exception``: the writers must swallow this too."""


def recorder(calls: Calls) -> Callable[[LogKind, Path], object]:
    def listen(kind: LogKind, path: Path) -> object:
        calls.append((kind, path, path.is_file()))
        return "ignored"

    return listen


def finishes(action: Callable[[], object], timeout: float = 5.0) -> bool:
    """``action`` returns when run on another thread (False: it is blocked on a lock)."""
    thread = threading.Thread(target=action, daemon=True)
    thread.start()
    thread.join(timeout)
    return not thread.is_alive()


# ------------------------------------------------------------------------------ search log
def test_feature_logger_reports_every_published_partition(tmp_path: Path) -> None:
    calls: Calls = []
    w = make_world(5)
    with FeatureLogger(tmp_path, logger_config(), on_partition=recorder(calls)) as logger:
        logger.log_query(w.record, w.vectors)
        logger.log_candidates(w.logs)
        assert logger.flush(30.0)
        # delivered before flush() returned, after the file became visible
        assert sorted(k.value for k, _, _ in calls) == ["features", "queries"]
        assert all(existed for _, _, existed in calls)
        logger.log_candidates(w.logs[:1])
    assert len(calls) == 3  # the flush of close()
    assert sorted(p for _, p, _ in calls) == sorted(visible(tmp_path))
    assert all(p.parent.parent.name == k.value for k, p, _ in calls)
    assert logger.listener_errors == 0


def test_feature_logger_one_call_per_partition_of_a_split_flush(tmp_path: Path) -> None:
    calls: Calls = []
    w = make_world(5)
    config = logger_config(max_rows_per_partition=2)
    with FeatureLogger(tmp_path, config, on_partition=recorder(calls)) as logger:
        logger.log_candidates(w.logs)
    assert len(calls) == 3 == len(visible(tmp_path))
    assert logger.stats.partitions == 3


@pytest.mark.parametrize("error", [RuntimeError("secret=hunter2"), Boom(), SystemExit(3)])
def test_feature_logger_swallows_and_counts_listener_errors(
    tmp_path: Path, error: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    def listen(kind: LogKind, path: Path) -> object:
        raise error

    w = make_world(4)
    with (
        caplog.at_level(logging.WARNING),
        FeatureLogger(tmp_path, logger_config(), on_partition=listen) as logger,
    ):
        assert logger.log_query(w.record, w.vectors) is True
        assert logger.log_candidates(w.logs) is True
        assert logger.flush(30.0) is True
        assert logger.log_candidates(w.logs[:1]) is True
    stats = logger.stats
    assert (stats.enqueued, stats.written, stats.dropped, stats.errors) == (6, 6, 0, 0)
    assert logger.listener_errors == 3
    assert len(read_query_log(tmp_path)) == 1 and len(read_feature_logs(tmp_path)) == 4
    assert "hunter2" not in caplog.text and str(tmp_path) not in caplog.text


def test_feature_logger_calls_the_listener_outside_its_locks(tmp_path: Path) -> None:
    w = make_world(3)
    blocked: list[str] = []
    holder: list[FeatureLogger] = []

    def listen(kind: LogKind, path: Path) -> object:
        if not finishes(lambda: holder[0].stats):
            blocked.append("stats")
        return None

    logger = FeatureLogger(tmp_path, logger_config(), on_partition=listen)
    holder.append(logger)
    logger.log_query(w.record, w.vectors)
    logger.log_candidates(w.logs)
    logger.close()
    assert blocked == [] and logger.listener_errors == 0


def test_feature_logger_inline_recovery_notifies_after_the_close_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer thread dies; close() writes the buffered rows itself and reports them only
    after it released its close lock."""
    real = layout._replace  # pyright: ignore[reportPrivateUsage]
    state = {"killed": False}

    def die_once(src: Path, dst: Path) -> None:
        if dst.suffix == ".parquet" and not state["killed"]:
            state["killed"] = True
            raise Boom
        real(src, dst)

    calls: Calls = []
    blocked: list[str] = []
    holder: list[FeatureLogger] = []

    def listen(kind: LogKind, path: Path) -> object:
        calls.append((kind, path, path.is_file()))
        if not finishes(holder[0].close):  # needs the close lock
            blocked.append(kind.value)
        return None

    monkeypatch.setattr(layout, "_replace", die_once)
    w = make_world(3)
    logger = FeatureLogger(tmp_path, logger_config(), on_partition=listen)
    holder.append(logger)
    logger.log_query(w.record, w.vectors)
    logger.log_candidates(w.logs)
    logger.flush(5.0)  # the writer dies at the first partition it writes
    assert state["killed"] and calls == []
    logger.close()
    assert blocked == []
    assert sorted(k.value for k, _, _ in calls) == ["features", "queries"]
    assert all(existed for _, _, existed in calls)


def test_feature_logger_does_not_report_a_failed_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(src: Path, dst: Path) -> None:
        raise OSError("rename failed")

    monkeypatch.setattr(layout, "_replace", boom)
    calls: Calls = []
    w = make_world(3)
    with FeatureLogger(tmp_path, logger_config(), on_partition=recorder(calls)) as logger:
        logger.log_candidates(w.logs)
    assert calls == [] and logger.stats.errors == 3


def test_from_settings_passes_the_listener() -> None:
    calls: Calls = []
    w = make_world(2)
    with FeatureLogger.from_settings(logger_config(), on_partition=recorder(calls)) as logger:
        logger.log_candidates(w.logs)
    assert [k for k, _, _ in calls] == [LogKind.features]


# ------------------------------------------------------------------------------ feedback log
def test_feedback_sink_reports_events_impressions_and_assignments(tmp_path: Path) -> None:
    calls: Calls = []
    with FeedbackLogSink(tmp_path, flush_interval_sec=3600.0, on_partition=recorder(calls)) as sink:
        sink.record_impression(make_impression(), make_assignment())
        assert sink.flush(30.0)
        assert [k for k, _, _ in calls] == [LogKind.assignments, LogKind.impressions]
        sink.record_events([make_event(1)])
        assert calls[-1][0] is LogKind.events  # before record_events returned
        sink.record_events([make_event(1)])  # a duplicate writes nothing
        sink.record_impression(make_impression("Q-2"))
    assert [k for k, _, _ in calls][2:] == [LogKind.events, LogKind.impressions]
    assert all(existed for _, _, existed in calls)
    assert sorted(p for _, p, _ in calls) == visible(tmp_path)
    assert sink.stats()["listener_errors"] == 0


def test_feedback_stats_are_unchanged_without_a_listener(tmp_path: Path) -> None:
    with FeedbackLogSink(tmp_path) as sink:
        assert "listener_errors" not in sink.stats()


@pytest.mark.parametrize("error", [RuntimeError("secret=hunter2"), Boom(), SystemExit(3)])
def test_feedback_sink_swallows_and_counts_listener_errors(
    tmp_path: Path, error: BaseException, caplog: pytest.LogCaptureFixture
) -> None:
    def listen(kind: LogKind, path: Path) -> object:
        raise error

    with (
        caplog.at_level(logging.WARNING),
        FeedbackLogSink(tmp_path, flush_interval_sec=3600.0, on_partition=listen) as sink,
    ):
        assert sink.record_impression(make_impression(), make_assignment()) is True
        assert sink.flush(30.0) is True
        outcomes = sink.record_events([make_event(1)])
        assert [o.status.value for o in outcomes] == ["accepted"]
        assert sink.record_impression(make_impression("Q-2")) is True
    stats = sink.stats()
    assert stats["listener_errors"] == 4
    assert stats["impression_write_errors"] == 0 and stats["event_write_failures"] == 0
    assert len(read_events(tmp_path)) == 1 and len(read_impressions(tmp_path)) == 2
    assert "hunter2" not in caplog.text and str(tmp_path) not in caplog.text


def test_feedback_sink_calls_the_listener_outside_its_locks(tmp_path: Path) -> None:
    blocked: list[str] = []
    holder: list[FeedbackLogSink] = []
    counter = iter(range(100, 200))

    def listen(kind: LogKind, path: Path) -> object:
        sink = holder[0]
        if not finishes(sink.stats):
            blocked.append(f"{kind.value}: stats")
        if kind is not LogKind.events:
            return None
        # an empty batch takes the event lock and writes nothing (so it cannot recurse)
        if not finishes(lambda: sink.record_events([])):
            blocked.append(f"{kind.value}: events lock")
        return None

    sink = FeedbackLogSink(tmp_path, flush_interval_sec=3600.0, on_partition=listen)
    holder.append(sink)
    sink.record_impression(make_impression(), make_assignment())
    assert sink.flush(30.0)
    sink.record_events([make_event(next(counter))])
    sink.close()
    assert blocked == [] and sink.stats()["listener_errors"] == 0


def test_feedback_close_notifies_after_its_close_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The writer thread dies; close() writes the queued impression itself and reports it only
    after it released the close lock."""
    real = layout._replace  # pyright: ignore[reportPrivateUsage]
    state = {"killed": False}

    def die_once(src: Path, dst: Path) -> None:
        if not state["killed"]:
            state["killed"] = True
            raise Boom
        real(src, dst)

    blocked: list[str] = []
    calls: Calls = []
    holder: list[FeedbackLogSink] = []

    def listen(kind: LogKind, path: Path) -> object:
        calls.append((kind, path, path.is_file()))
        if not finishes(holder[0].close):
            blocked.append(kind.value)
        return None

    monkeypatch.setattr(layout, "_replace", die_once)
    sink = FeedbackLogSink(tmp_path, flush_interval_sec=3600.0, on_partition=listen)
    holder.append(sink)
    sink.record_impression(make_impression())
    assert sink.flush(0.5) is False
    sink.close()
    assert state["killed"] and blocked == []
    assert [k for k, _, _ in calls] == [LogKind.impressions]


def test_feedback_failed_event_write_is_not_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: Calls = []
    with FeedbackLogSink(tmp_path, flush_interval_sec=3600.0, on_partition=recorder(calls)) as sink:
        sink.record_impression(make_impression())

        def boom(src: Path, dst: Path) -> None:
            raise OSError("rename failed")

        monkeypatch.setattr(layout, "_replace", boom)
        with pytest.raises(FeedbackWriteError):
            sink.record_events([make_event(1)])
        assert calls == []
        monkeypatch.undo()
