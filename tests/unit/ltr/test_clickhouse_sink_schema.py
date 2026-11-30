"""``ClickHouseLogSink`` writes only into tables it has checked (ADR-0016: an existing table of an
incompatible shape is an error). A fake driver stands for the server; the same cases run against a
real one in ``tests/integration/test_clickhouse_logs.py``."""

from __future__ import annotations

import importlib
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr import clickhouse_sink
from robosearch.ltr.clickhouse_sink import ClickHouseLogSink
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.log_sink import LogShipper
from robosearch.schemas import LogEntry, LogKind, LogPosition
from robosearch.schemas.errors import LogSinkError

from .test_feature_logger_support import make_world
from .test_feedback_log_support import make_event, visible
from .test_log_sink_support import logger_config

EVENTS = "rs_feedback_events"
POSITION = LogPosition(dt="2026-11-29", file=f"part-000001-{'0' * 32}.parquet", row=0)
Shape = tuple[dict[str, str], str, str]  # columns, engine, sorting key


def _split_columns(declared: str) -> dict[str, str]:
    parts: list[str] = []
    depth, start = 0, 0
    for i, char in enumerate(declared):
        depth += {"(": 1, ")": -1}.get(char, 0)
        if char == "," and depth == 0:
            parts.append(declared[start:i])
            start = i + 1
    parts.append(declared[start:])
    return dict((name, kind) for name, kind in (p.strip().split(" ", 1) for p in parts))


class UnknownTable(Exception):
    code = 60


class FakeServer:
    def __init__(self) -> None:
        self.up = True
        self.tables: dict[str, Shape] = {}
        self.log: list[str] = []
        self.insert_error: Exception | None = None
        self.query_error: Exception | None = None
        self.gate: threading.Event | None = None
        """When set, ``CREATE TABLE`` waits for it."""
        self.entered = threading.Event()
        self.checks_running = 0
        self.checks_overlap = 0
        self.lock = threading.Lock()

    def inserts(self) -> list[str]:
        return [line for line in self.log if line.startswith("insert ")]

    def creates(self, table: str = EVENTS) -> int:
        return self.log.count(f"create {table}")


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self.result_rows = rows


class FakeClient:
    def __init__(self, server: FakeServer) -> None:
        self.server = server

    def _reachable(self) -> None:
        if not self.server.up:
            raise OSError("connection refused")

    def command(self, sql: str) -> None:
        self._reachable()
        server = self.server
        head, _, rest = sql.partition(" (")
        table = head.removeprefix("CREATE TABLE IF NOT EXISTS ")
        declared, _, order = rest.partition(") ENGINE = ReplacingMergeTree ORDER BY (")
        with server.lock:
            server.checks_running += 1
            server.checks_overlap = max(server.checks_overlap, server.checks_running)
        server.entered.set()
        try:
            if server.gate is not None and not server.gate.wait(30.0):
                raise OSError("gate never opened")
            time.sleep(0.001)
            server.log.append(f"create {table}")
            server.tables.setdefault(
                table, (_split_columns(declared), "ReplacingMergeTree", order.rstrip(")"))
            )
        finally:
            with server.lock:
                server.checks_running -= 1

    def query(self, sql: str, parameters: Mapping[str, Any] | None = None) -> _Result:
        self._reachable()
        if self.server.query_error is not None:
            raise self.server.query_error
        if "system.columns" in sql:
            assert parameters is not None
            return _Result(list(self.server.tables[parameters["t"]][0].items()))
        if "system.tables" in sql:
            assert parameters is not None
            _, engine, key = self.server.tables[parameters["t"]]
            return _Result([(engine, key)])
        return _Result([(0,)])

    def insert(self, table: str, rows: list[Any], **_: Any) -> None:
        self._reachable()
        if self.server.insert_error is not None:
            raise self.server.insert_error
        if table not in self.server.tables:
            raise UnknownTable(table)
        self.server.log.append(f"insert {table}")

    def close(self) -> None: ...


class _Pool:
    def urlopen(self, *args: object, **kwargs: object) -> None: ...

    def clear(self) -> None: ...


class FakeDriver:
    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.all_managers: dict[_Pool, int] = {}

    def get_client(self, **_: Any) -> FakeClient:
        if not self.server.up:
            raise OSError("connection refused")
        return FakeClient(self.server)

    def get_pool_manager(self) -> _Pool:
        return _Pool()


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer()
    driver = FakeDriver(fake)
    real = importlib.import_module

    def import_module(name: str, package: str | None = None) -> Any:
        return driver if name.startswith("clickhouse_connect") else real(name, package)

    monkeypatch.setattr(clickhouse_sink.importlib, "import_module", import_module)
    return fake


def new_sink() -> ClickHouseLogSink:
    return ClickHouseLogSink(
        {"host": "127.0.0.1", "port": 1, "secure": False, "username": "u", "password": ""}
    )


def entry(n: int = 1) -> LogEntry:
    return LogEntry(LogKind.events, POSITION, make_event(n))


def write(sink: ClickHouseLogSink) -> int:
    return sink.write(LogKind.events, [entry()])


def wrong_key(server: FakeServer, table: str = EVENTS) -> None:
    """The right columns under a sorting key that would collapse distinct rows."""
    probe = new_sink()
    probe.ensure_schema()
    columns, engine, _ = server.tables[table]
    server.tables = {table: (columns, engine, "event_id")}
    server.log.clear()
    probe.close()


def test_the_first_write_checks_the_tables_and_later_ones_do_not(server: FakeServer) -> None:
    sink = new_sink()
    assert write(sink) == 1
    assert server.log[-1] == f"insert {EVENTS}" and server.creates() == 1
    assert len(server.tables) == 5
    write(sink)
    write(sink)
    assert server.creates() == 1 and len(server.inserts()) == 3


def test_a_server_that_is_down_at_first_gets_its_tables_once_it_is_up(server: FakeServer) -> None:
    server.up = False
    sink = new_sink()
    with pytest.raises(LogSinkError):
        sink.ensure_schema()  # the server's background call at startup
    with pytest.raises(LogSinkError):
        write(sink)
    assert server.log == []
    server.up = True
    assert write(sink) == 1
    assert server.creates() == 1 and server.log[-1] == f"insert {EVENTS}"


def test_nothing_is_written_while_a_table_is_incompatible(server: FakeServer) -> None:
    wrong_key(server)
    before = server.tables[EVENTS]
    sink = new_sink()
    for _ in range(3):
        with pytest.raises(LogSinkError, match="incompatible"):
            write(sink)
    with pytest.raises(LogSinkError, match="incompatible"):
        sink.ensure_schema()
    assert server.inserts() == [] and server.tables[EVENTS] == before
    assert server.creates() >= 3  # checked again every time
    del server.tables[EVENTS]  # the operator removes it: no restart is needed
    assert write(sink) == 1


def test_a_failed_insert_makes_the_next_write_check_again(server: FakeServer) -> None:
    sink = new_sink()
    write(sink)
    server.tables.clear()  # dropped while running
    with pytest.raises(LogSinkError, match="server code 60"):
        write(sink)
    assert write(sink) == 1
    assert server.creates() == 2


def test_a_table_replaced_by_an_incompatible_one_is_noticed_after_a_failure(
    server: FakeServer,
) -> None:
    sink = new_sink()
    write(sink)
    columns, engine, _ = server.tables[EVENTS]
    server.tables[EVENTS] = (columns, engine, "event_id")
    server.insert_error = OSError("connection reset")  # for example the server restarting
    with pytest.raises(LogSinkError):
        write(sink)
    server.insert_error = None
    with pytest.raises(LogSinkError, match="incompatible"):
        write(sink)
    assert len(server.inserts()) == 1


@pytest.mark.parametrize("operation", ["ensure_schema", "read", "count"])
def test_any_failed_operation_makes_the_next_write_check_again(
    server: FakeServer, operation: str
) -> None:
    sink = new_sink()
    write(sink)
    server.query_error = OSError("boom")
    calls = {
        "ensure_schema": sink.ensure_schema,
        "read": lambda: sink.read(LogKind.events),
        "count": lambda: sink.count(LogKind.events),
    }
    with pytest.raises(LogSinkError):
        calls[operation]()
    server.query_error = None
    server.log.clear()
    write(sink)
    assert server.creates() == 1


def test_a_check_overtaken_by_a_failure_does_not_count(server: FakeServer) -> None:
    sink = new_sink()
    sink.count(LogKind.events)  # connect
    server.gate = threading.Event()
    checking = threading.Thread(target=sink.ensure_schema, daemon=True)
    checking.start()
    assert server.entered.wait(10.0)
    server.query_error = OSError("boom")
    with pytest.raises(LogSinkError):
        sink.read(LogKind.events)  # fails while the check is under way
    server.query_error = None
    server.gate.set()
    checking.join(10.0)
    assert not checking.is_alive()
    server.log.clear()
    write(sink)
    assert server.creates() == 1


def test_the_startup_check_beside_live_writes_is_harmless(server: FakeServer) -> None:
    sink = new_sink()
    errors: list[BaseException] = []

    def run(action: Any) -> None:
        try:
            for _ in range(5):
                action()
        except BaseException as exc:
            errors.append(exc)

    actions = [sink.ensure_schema, lambda: write(sink), sink.ensure_schema, lambda: write(sink)]
    threads = [threading.Thread(target=run, args=(a,)) for a in actions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30.0)
    assert errors == [] and server.checks_overlap == 1
    assert len(server.inserts()) == 10
    assert server.log.index(f"insert {EVENTS}") > server.log.index(f"create {EVENTS}")


def test_close_does_not_wait_for_a_check_and_nothing_is_written_after_it(
    server: FakeServer,
) -> None:
    server.gate = threading.Event()
    sink = new_sink()
    errors: list[BaseException] = []

    def call() -> None:
        try:
            write(sink)
        except LogSinkError as exc:
            errors.append(exc)

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    assert server.entered.wait(10.0)
    started = time.monotonic()
    sink.close()
    assert time.monotonic() - started < 1.0
    server.gate.set()
    thread.join(10.0)
    assert not thread.is_alive() and len(errors) == 1 and server.inserts() == []
    with pytest.raises(LogSinkError, match="closed"):
        write(sink)


def test_submit_never_waits_for_the_check_and_delivery_resumes(
    server: FakeServer, tmp_path: Path
) -> None:
    with FeatureLogger(tmp_path, logger_config()) as logger:
        logger.log_candidates(make_world(3).logs)
    (partition,) = visible(tmp_path, "features")
    server.gate = threading.Event()
    sink = new_sink()
    with LogShipper(sink, retries=0) as shipper:
        assert shipper.submit(LogKind.features, partition)
        assert server.entered.wait(10.0)
        started = time.monotonic()
        for _ in range(100):
            shipper.submit(LogKind.features, partition)
        assert time.monotonic() - started < 1.0
        server.up = False
        server.gate.set()
        assert shipper.flush(30.0)
        assert shipper.stats().shipped == 0 and server.inserts() == []
        server.up = True
        shipper.submit(LogKind.features, partition)
        assert shipper.flush(30.0)
        assert shipper.stats().shipped == 1
    assert server.inserts() == ["insert rs_search_features"]
    sink.close()
