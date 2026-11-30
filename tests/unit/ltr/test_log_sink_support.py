"""Shared builders and fake sinks for the log-mirror tests (no tests live here)."""

from __future__ import annotations

import socket
import threading
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from robosearch.ltr.feature_logger import (
    FeatureLogger,
    FeatureLoggerConfig,
    read_feature_logs,
    read_query_log,
)
from robosearch.ltr.feedback_log import (
    FeedbackLogSink,
    read_assignments,
    read_events,
    read_impressions,
)
from robosearch.schemas import (
    LOG_DUPLICATE_RULES,
    DuplicateRule,
    FeatureLog,
    FeedbackAction,
    LogEntry,
    LogKind,
    LogRecord,
    QueryLogRecord,
)
from robosearch.schemas.errors import LogSinkError

from .test_feature_logger_support import T0 as SEARCH_T0
from .test_feature_logger_support import World, make_world
from .test_feedback_log_support import T0 as FEEDBACK_T0
from .test_feedback_log_support import make_assignment, make_event, make_impression

Snapshot = dict[LogKind, dict[tuple[str, ...], str]]
"""Per table: natural key -> exact JSON of the surviving record."""

SPECIAL_FLOATS: tuple[float, ...] = (
    5e-324,
    1.7976931348623157e308,
    0.1 + 0.2,
    1.0000000000000002,
    1.5e-300,
    -0.0,
)
WEIRD_QUERY_ID = "Q-'quote\\back\"slash-ü-ベ"


def logger_config(**kw: object) -> FeatureLoggerConfig:
    base: dict[str, object] = {"flush_interval_sec": 3600.0, "block_timeout_sec": 0.02}
    base.update(kw)
    return FeatureLoggerConfig.model_validate(base)


# ------------------------------------------------------------------------------ fake sinks
class FakeSink:
    """In-memory ``LogSink`` that resolves duplicates like the contract says."""

    def __init__(self) -> None:
        self.rows: dict[tuple[LogKind, tuple[str, ...], tuple[int, str, str, int]], LogEntry] = {}
        self.writes: list[tuple[LogKind, int]] = []
        self.lock = threading.Lock()
        self.closed = False

    def ensure_schema(self) -> None: ...

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        if any(e.kind is not kind for e in entries):
            raise ValueError("entries of another kind")
        with self.lock:
            self.writes.append((kind, len(entries)))
            for e in entries:
                self.rows[(kind, e.natural_key, e.order_key)] = e
        return len(entries)

    def read(self, kind: LogKind, *, query_ids: Collection[str] | None = None) -> list[LogEntry]:
        best: dict[tuple[str, ...], LogEntry] = {}
        with self.lock:
            entries = [e for (k, _, _), e in self.rows.items() if k is kind]
        last = LOG_DUPLICATE_RULES[kind] is DuplicateRule.last
        for e in sorted(entries, key=lambda e: e.order_key, reverse=not last):
            best[e.natural_key] = e
        out = [best[k] for k in sorted(best)]
        if query_ids is not None:
            out = [e for e in out if e.record.query_id in query_ids]
        return out

    def count(self, kind: LogKind) -> int:
        return len(self.read(kind))

    def close(self) -> None:
        self.closed = True


class RaisingSink(FakeSink):
    """Every write fails, with ``error``."""

    def __init__(self, error: BaseException | None = None) -> None:
        super().__init__()
        self.error = error if error is not None else LogSinkError("the mirror is down")
        self.attempts = 0

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        self.attempts += 1
        raise self.error


class FlakySink(FakeSink):
    """The first ``failures`` writes fail."""

    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures
        self.attempts = 0

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        self.attempts += 1
        if self.attempts <= self.failures:
            raise LogSinkError("transient")
        return super().write(kind, entries)


class HangingSink(FakeSink):
    """Writes block until :meth:`release` (set it at the end of the test)."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.released = threading.Event()

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        self.entered.set()
        if not self.released.wait(60.0):
            raise LogSinkError("hang was never released")
        raise LogSinkError("released")

    def release(self) -> None:
        self.released.set()


# ------------------------------------------------------------------------------ stub sockets
@dataclass
class Stub:
    port: int
    connections: list[socket.socket]


@contextmanager
def silent_server() -> Generator[Stub]:
    """A loopback server that accepts connections and never answers."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    server.settimeout(0.05)
    stub = Stub(server.getsockname()[1], [])
    stop = threading.Event()

    def accept() -> None:
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except OSError:
                continue
            stub.connections.append(connection)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        yield stub
    finally:
        stop.set()
        thread.join(2.0)
        for connection in stub.connections:
            connection.close()
        server.close()


def closed_port() -> int:
    """A loopback port nothing listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    return port


# ------------------------------------------------------------------------------ a full log
def _revalidated(log: FeatureLog, **update: Any) -> FeatureLog:
    return FeatureLog.model_validate({**log.model_dump(), **update})


def _record_with(record: QueryLogRecord, **update: Any) -> QueryLogRecord:
    return QueryLogRecord.model_validate({**record.model_dump(), **update})


def search_worlds() -> list[World]:
    return [
        make_world(6, query_id="Q-1", seed=1),
        make_world(4, query_id="Q-2", seed=2, id_prefix="OTHER"),
        make_world(3, query_id=WEIRD_QUERY_ID, seed=3, model_version=None),
    ]


@dataclass
class Returns:
    """What every public logging call returned."""

    values: list[object]


def write_search_log(logger: FeatureLogger, *, special_floats: bool = True) -> Returns:
    """Queries and candidate rows with every duplicate case of the contract.

    Q-1: the query is logged again later (and once more with the SAME timestamp); its candidates
    first have no ``rank_displayed``, a later row adds it, and a still later row of one candidate
    overrides it with ``None``.
    """
    out: list[object] = []
    first, second, weird = search_worlds()
    undisplayed = [_revalidated(log, rank_displayed=None) for log in first.logs]
    out.append(logger.log_query(first.record, first.vectors))
    out.append(logger.log_candidates(undisplayed))
    out.append(logger.flush(30.0))
    later = SEARCH_T0 + timedelta(seconds=5)
    relogged = _record_with(first.record, timestamp=later, model_version="model-v2")
    out.append(logger.log_query(relogged, first.vectors))
    tie = _record_with(relogged, model_version="model-v3")  # same timestamp: file order decides
    out.append(logger.log_candidates([]))
    out.append(logger.flush(30.0))
    out.append(logger.log_query(tie, first.vectors))
    displayed = [
        _revalidated(log, rank_displayed=i + 1, timestamp=later) for i, log in enumerate(first.logs)
    ]
    out.append(logger.log_candidates(displayed))
    out.append(logger.flush(30.0))
    latest = later + timedelta(seconds=1)
    cleared = _revalidated(displayed[0], rank_displayed=None, timestamp=latest)
    out.append(logger.log_candidates([cleared]))
    out.append(logger.flush(30.0))
    out.append(logger.log_query(second.record, second.vectors))
    logs = list(second.logs)
    if special_floats:
        features = dict(logs[0].features)
        for name, value in zip(
            ("bm25_caption", "bm25_entities", "bm25_sax_force", "anomaly_score"),
            (SPECIAL_FLOATS[0], SPECIAL_FLOATS[1], SPECIAL_FLOATS[2], SPECIAL_FLOATS[5]),
            strict=True,
        ):
            features[name] = value
        logs[0] = _revalidated(logs[0], features=features)
    out.append(logger.log_candidates(logs))
    out.append(logger.log_query(weird.record, weird.vectors))
    out.append(logger.log_candidates(weird.logs))
    out.append(logger.flush(30.0))
    return Returns(out)


def write_feedback_log(sink: FeedbackLogSink) -> Returns:
    """Impressions and assignments with a re-logged query, events with a resubmission."""
    out: list[object] = []
    out.append(sink.record_impression(make_impression("Q-1"), make_assignment("Q-1")))
    out.append(sink.record_impression(make_impression("Q-2", ("SEG-0",))))
    out.append(sink.flush(30.0))
    later = FEEDBACK_T0 + timedelta(seconds=3)
    out.append(
        sink.record_impression(
            make_impression("Q-1", ("SEG-1", "SEG-0"), timestamp=later),
            make_assignment("Q-1", timestamp=later, share_bp=4000),
        )
    )
    out.append(sink.flush(30.0))
    out.append(sink.record_events([make_event(1), make_event(2, segment_id="SEG-1")]))
    out.append(sink.record_events([make_event(1)]))  # duplicate: nothing is written
    out.append(
        sink.record_events(
            [make_event(3, "Q-2", action=FeedbackAction.play, watched_sec=2.5, received_at=later)]
        )
    )
    return Returns(out)


def write_all(
    search_root: Path,
    feedback_root: Path,
    *,
    logger: FeatureLogger,
    sink: FeedbackLogSink,
    make_other: Any = None,
) -> Returns:
    """Both logs.

    A second row of one ``event_id`` needs a second sink instance (``make_other``) that does not
    know the id yet: the FIRST row by ``received_at`` wins, and the loser names another query.
    """
    out: list[object] = []
    out.extend(write_search_log(logger).values)
    out.extend(write_feedback_log(sink).values)
    if make_other is not None:
        other: FeedbackLogSink = make_other()  # built before event 4 exists anywhere
        out.append(sink.record_events([make_event(4, "Q-1")]))
        later = FEEDBACK_T0 + timedelta(seconds=9)
        out.append(other.record_events([make_event(4, "Q-2", received_at=later)]))
        other.close()
    return Returns(out)


# ------------------------------------------------------------------------------ comparison
def _keyed(kind: LogKind, records: Sequence[LogRecord]) -> dict[tuple[str, ...], str]:
    from robosearch.schemas import LOG_NATURAL_KEYS

    out = {
        tuple(str(getattr(r, name)) for name in LOG_NATURAL_KEYS[kind]): r.model_dump_json()
        for r in records
    }
    assert len(out) == len(records), "a local reader returned a natural key twice"
    return out


def local_snapshot(search_root: Path, feedback_root: Path) -> Snapshot:
    """What the local readers return. ``model_dump_json`` distinguishes ``-0.0`` from ``0.0``
    and prints every float with its shortest exact representation."""
    return {
        LogKind.queries: _keyed(LogKind.queries, read_query_log(search_root)),
        LogKind.features: _keyed(LogKind.features, read_feature_logs(search_root)),
        LogKind.impressions: _keyed(LogKind.impressions, read_impressions(feedback_root)),
        LogKind.assignments: _keyed(LogKind.assignments, read_assignments(feedback_root)),
        LogKind.events: _keyed(LogKind.events, read_events(feedback_root)),
    }


def sink_snapshot(sink: Any) -> Snapshot:
    return {
        kind: {e.natural_key: e.record.model_dump_json() for e in sink.read(kind)}
        for kind in LogKind
    }
