"""The ClickHouse log mirror against a real server (ADR-0016 acceptance 1).

Needs the ``clickhouse`` extra and the compose development server on loopback
(``-m clickhouse``; excluded by default). These tests FAIL, they do not skip, when the server or
the driver is missing. Every test uses its own random table prefix and drops only those tables.

``RS_TEST_CLICKHOUSE_URL`` points the tests at another loopback port.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import os
import re
import socket
import struct
import threading
import uuid
from collections.abc import Callable, Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

import pytest

from robosearch.ltr.clickhouse_sink import ClickHouseLogSink
from robosearch.ltr.feature_logger import FeatureLogger, read_feature_logs
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.ltr.log_sink import LogShipper, backfill, read_partition_entries
from robosearch.schemas import (
    FeatureLog,
    FeedbackEvent,
    ImpressionRecord,
    LogEntry,
    LogKind,
    LogPosition,
)
from robosearch.schemas.errors import LogSinkError
from robosearch.settings import Settings
from tests.unit.ltr.test_feedback_log_support import make_event, make_impression, visible
from tests.unit.ltr.test_log_sink_support import (
    SPECIAL_FLOATS,
    WEIRD_QUERY_ID,
    Snapshot,
    local_snapshot,
    logger_config,
    sink_snapshot,
    write_all,
)

pytestmark = [pytest.mark.integration, pytest.mark.clickhouse]

USER: Final[str] = "robosearch"
PASSWORD: Final[str] = "robosearch-local"  # the throw-away value of docker-compose.yml
SEARCH_KINDS: Final[tuple[LogKind, ...]] = (LogKind.queries, LogKind.features)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_USER", USER)
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_PASSWORD", PASSWORD)
    url = os.environ.get("RS_TEST_CLICKHOUSE_URL")
    if url:
        monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_URL", url)
    return Settings()


def admin_client(settings: Settings) -> Any:
    """A plain driver client for assertions and clean-up (never used by the code under test)."""
    driver: Any = importlib.import_module("clickhouse_connect")
    return driver.get_client(**settings.clickhouse_client_options(), connect_timeout=2)


@pytest.fixture
def prefix(settings: Settings) -> Generator[str]:
    name = f"t_{uuid.uuid4().hex[:12]}_"
    yield name
    try:
        admin = admin_client(settings)
    except Exception as exc:  # the test itself has already failed on the unreachable server
        logging.getLogger(__name__).warning("no clean-up: %s", type(exc).__name__)
        return
    try:
        tables = admin.query(
            "SELECT name FROM system.tables "
            "WHERE database = currentDatabase() AND startsWith(name, {p:String})",
            parameters={"p": name},
        ).result_rows
        for (table,) in tables:
            assert str(table).startswith(name)
            admin.command(f"DROP TABLE IF EXISTS {table} SYNC")
    finally:
        admin.close()


@pytest.fixture
def sink(settings: Settings, prefix: str) -> Generator[ClickHouseLogSink]:
    mirror = ClickHouseLogSink.from_settings(settings, table_prefix=prefix)
    yield mirror
    mirror.close()


def write_logs(root: Path, shipper: LogShipper | None = None) -> tuple[Path, Path]:
    """Both logs with every duplicate case, written by the real writers."""
    search, feedback = root / "search", root / "feedback"
    listener = None if shipper is None else shipper.submit
    with (
        FeatureLogger(search, logger_config(), on_partition=listener) as logger,
        FeedbackLogSink(feedback, flush_interval_sec=3600.0, on_partition=listener) as log,
    ):
        write_all(
            search,
            feedback,
            logger=logger,
            sink=log,
            make_other=lambda: FeedbackLogSink(
                feedback, flush_interval_sec=3600.0, on_partition=listener
            ),
        )
    return search, feedback


def all_entries(search: Path, feedback: Path) -> dict[LogKind, list[LogEntry]]:
    return {
        kind: [
            entry
            for path in visible(search if kind in SEARCH_KINDS else feedback, kind.value)
            for entry in read_partition_entries(kind, path)
        ]
        for kind in LogKind
    }


def bits(log: FeatureLog) -> dict[str, bytes]:
    return {name: struct.pack("<d", value) for name, value in log.features.items()}


def assert_mirrors(sink: ClickHouseLogSink, search: Path, feedback: Path) -> Snapshot:
    local = local_snapshot(search, feedback)
    assert all(local.values())
    assert sink_snapshot(sink) == local
    for kind in LogKind:
        entries = sink.read(kind)
        assert sink.count(kind) == len(local[kind]), kind
        assert [e.natural_key for e in entries] == sorted(local[kind])
    # floats bit for bit
    expected = {(r.query_id, r.candidate_id): r for r in read_feature_logs(search)}
    for entry in sink.read(LogKind.features):
        record = entry.record
        assert isinstance(record, FeatureLog)
        original = expected[(record.query_id, record.candidate_id)]
        assert record == original
        assert bits(record) == bits(original)
    # the surviving row is the very local row (timestamp, dt, file, row)
    raw = all_entries(search, feedback)
    for kind in LogKind:
        pick = min if kind is LogKind.events else max
        survivors = {
            key: pick((e for e in raw[kind] if e.natural_key == key), key=lambda e: e.order_key)
            for key in local[kind]
        }
        assert {e.natural_key: e.order_key for e in sink.read(kind)} == {
            key: e.order_key for key, e in survivors.items()
        }
    return local


def test_round_trip_live_then_backfill_twice(
    tmp_path: Path, sink: ClickHouseLogSink, settings: Settings, prefix: str
) -> None:
    sink.ensure_schema()
    sink.ensure_schema()  # idempotent
    with LogShipper(sink) as shipper:
        search, feedback = write_logs(tmp_path, shipper)
        assert shipper.flush(60.0)
        stats = shipper.stats()
    n_partitions = len(visible(search)) + len(visible(feedback))
    assert (stats.accepted, stats.shipped) == (n_partitions, n_partitions)
    assert (stats.failed, stats.dropped, stats.pending) == (0, 0, 0)
    local = assert_mirrors(sink, search, feedback)

    for _ in range(2):
        report = backfill(sink, search_root=search, feedback_root=feedback)
        assert report.failed == () and report.skipped == ()
        assert (report.partitions, report.rows) == (n_partitions, stats.rows_shipped)
        assert assert_mirrors(sink, search, feedback) == local

    # every distinct local row is kept once: only re-sent rows collapse
    admin = admin_client(settings)
    try:
        raw = all_entries(search, feedback)
        for kind in LogKind:
            table = sink.table_name(kind)
            assert table.startswith(prefix)
            final = admin.query(f"SELECT count() FROM {table} FINAL").result_rows[0][0]
            assert final == len(raw[kind]) > len(local[kind]), kind
    finally:
        admin.close()

    # the cases the contract is about are really present
    features = {e.natural_key: e.record for e in sink.read(LogKind.features)}
    cleared, kept = features[("Q-1", "SEG-0")], features[("Q-1", "SEG-1")]
    assert isinstance(cleared, FeatureLog) and isinstance(kept, FeatureLog)
    assert cleared.rank_displayed is None and kept.rank_displayed == 2
    special = features[("Q-2", "OTHER-0")]
    assert isinstance(special, FeatureLog)
    assert struct.pack("<d", special.features["anomaly_score"]) == struct.pack("<d", -0.0)
    assert special.features["bm25_caption"] == SPECIAL_FLOATS[0]
    assert special.features["bm25_entities"] == SPECIAL_FLOATS[1]
    event = sink.read(LogKind.events)[-1].record
    assert isinstance(event, FeedbackEvent)
    assert (int(event.event_id, 16), event.query_id) == (4, "Q-1")


def test_backfill_alone_fills_empty_tables(tmp_path: Path, sink: ClickHouseLogSink) -> None:
    search, feedback = write_logs(tmp_path)
    sink.ensure_schema()
    assert all(sink.count(kind) == 0 and sink.read(kind) == [] for kind in LogKind)
    report = backfill(sink, search_root=search, feedback_root=feedback, batch_rows=3)
    assert report.failed == () and report.skipped == ()
    assert_mirrors(sink, search, feedback)


def test_a_small_insert_batch_sends_every_row(
    tmp_path: Path, settings: Settings, prefix: str
) -> None:
    search, feedback = write_logs(tmp_path)
    mirror = ClickHouseLogSink(
        settings.clickhouse_client_options(), table_prefix=prefix, insert_batch_rows=2
    )
    try:
        mirror.ensure_schema()
        backfill(mirror, search_root=search, feedback_root=feedback)
        assert_mirrors(mirror, search, feedback)
    finally:
        mirror.close()


def test_read_by_query_ids(tmp_path: Path, sink: ClickHouseLogSink) -> None:
    search, feedback = write_logs(tmp_path)
    sink.ensure_schema()
    backfill(sink, search_root=search, feedback_root=feedback)
    everything = {kind: sink.read(kind) for kind in LogKind}
    many = [f"missing-{i}" for i in range(2500)]
    for wanted in (["Q-1"], ["Q-2"], [WEIRD_QUERY_ID], ["Q-1", "Q-2"], ["no-such"], []):
        for kind in LogKind:
            expected = [e for e in everything[kind] if e.record.query_id in wanted]
            assert sink.read(kind, query_ids=wanted) == expected, (kind, wanted)
            assert sink.read(kind, query_ids=[*many, *wanted]) == expected, (kind, wanted)
    assert sink.read(LogKind.queries, query_ids=[WEIRD_QUERY_ID])
    # event 4 survives as a Q-1 event; the later row naming Q-2 must not resurface
    ids = [int(e.natural_key[0], 16) for e in sink.read(LogKind.events, query_ids=["Q-2"])]
    assert ids == [3]


def test_exact_values_outside_the_writers(sink: ClickHouseLogSink) -> None:
    """Non-UTC offsets, microseconds, NULL model version and non-ASCII text survive."""
    sink.ensure_schema()
    jst = timezone(timedelta(hours=9))
    stamp = datetime(2026, 11, 30, 3, 4, 5, 123457, tzinfo=jst)
    record = ImpressionRecord.model_validate(
        {
            **make_impression("Q-1", model_version=None, timestamp=stamp).model_dump(),
            "corpus_name": "ベンチ 'quoted' \\ \t\n",
        }
    )
    position = LogPosition(dt="2026-11-29", file=f"part-1234567-{'f' * 32}.parquet", row=2**32 - 1)
    entry = LogEntry(LogKind.impressions, position, record)
    assert sink.write(LogKind.impressions, [entry, entry]) == 2
    (found,) = sink.read(LogKind.impressions)
    assert found == entry
    assert found.record.model_dump_json() == record.model_dump_json()
    assert found.timestamp_us == entry.timestamp_us


@pytest.mark.parametrize("bad_dt", ["1969-12-31", "2150-01-01", "2026-13-01"])
def test_a_row_that_cannot_be_stored_exactly_is_refused(
    sink: ClickHouseLogSink, bad_dt: str
) -> None:
    sink.ensure_schema()
    position = LogPosition(dt=bad_dt, file=f"part-000001-{'0' * 32}.parquet", row=0)
    good = LogPosition(dt="2026-11-29", file=position.file, row=0)
    entries = [
        LogEntry(LogKind.events, good, make_event(1)),
        LogEntry(LogKind.events, position, make_event(2)),
    ]
    with pytest.raises(LogSinkError, match="cannot be stored"):
        sink.write(LogKind.events, entries)
    assert sink.count(LogKind.events) == 0


def test_rows_of_another_feature_spec_are_refused_not_hidden(
    tmp_path: Path, sink: ClickHouseLogSink, settings: Settings
) -> None:
    search, feedback = write_logs(tmp_path)
    sink.ensure_schema()
    backfill(sink, search_root=search, feedback_root=feedback)
    before = sink.count(LogKind.features)
    table = sink.table_name(LogKind.features)
    admin = admin_client(settings)
    try:
        admin.command(
            f"INSERT INTO {table} SELECT * REPLACE ('old-spec' AS query_id, "
            f"'{'0' * 64}' AS feature_spec_hash) FROM {table} LIMIT 1"
        )
    finally:
        admin.close()
    assert sink.count(LogKind.features) == before + 1
    with pytest.raises(LogSinkError, match="FEATURE_SPEC"):
        sink.read(LogKind.features)
    assert sink.read(LogKind.features, query_ids=["Q-1"])


def test_an_invalid_stored_row_is_an_error_without_its_content(
    sink: ClickHouseLogSink, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    sink.ensure_schema()
    table = sink.table_name(LogKind.events)
    admin = admin_client(settings)
    try:
        admin.command(
            f"INSERT INTO {table} VALUES "
            f"('e', 'q', 's', 'SECRET-QUERY-TEXT', 0, '2026-11-29', 'f', 0)"
        )
    finally:
        admin.close()
    with pytest.raises(LogSinkError, match="not a valid") as caught:
        sink.read(LogKind.events)
    assert "SECRET-QUERY-TEXT" not in str(caught.value) + caplog.text
    assert caught.value.__context__ is None


@pytest.mark.parametrize(
    "ddl",
    [
        "(query_id String, ts DateTime64(6, 'UTC')) ENGINE = MergeTree ORDER BY query_id",
        # the right columns, the wrong sorting key: re-sent and distinct rows would collapse
        "(query_id String, ranking_profile String, model_version Nullable(String), "
        "record_json String, ts DateTime64(6, 'UTC'), src_dt Date, src_file String, "
        "src_row UInt32) ENGINE = ReplacingMergeTree ORDER BY (query_id)",
    ],
)
def test_ensure_schema_refuses_an_incompatible_table_and_leaves_it(
    sink: ClickHouseLogSink, settings: Settings, ddl: str
) -> None:
    table = sink.table_name(LogKind.impressions)
    admin = admin_client(settings)
    try:
        admin.command(f"CREATE TABLE {table} {ddl}")
        before = admin.query(f"SHOW CREATE TABLE {table}").result_rows
        with pytest.raises(LogSinkError, match="incompatible"):
            sink.ensure_schema()
        assert admin.query(f"SHOW CREATE TABLE {table}").result_rows == before
    finally:
        admin.close()


def test_operations_without_tables_fail_cleanly(sink: ClickHouseLogSink) -> None:
    with pytest.raises(LogSinkError, match=sink.table_name(LogKind.queries)) as caught:
        sink.count(LogKind.queries)
    assert "server code 60" in str(caught.value)
    assert PASSWORD not in str(caught.value)


def test_a_wrong_password_is_not_echoed(
    settings: Settings, prefix: str, caplog: pytest.LogCaptureFixture
) -> None:
    secret = "wrong-pw-7d1f-do-not-leak"
    options = {**settings.clickhouse_client_options(), "password": secret}
    mirror = ClickHouseLogSink(options, table_prefix=prefix)
    with caplog.at_level(logging.DEBUG, logger="robosearch"), pytest.raises(LogSinkError) as caught:
        mirror.ensure_schema()
    mirror.close()
    assert "server code 516" in str(caught.value)
    assert secret not in str(caught.value) + caplog.text
    assert PASSWORD not in str(caught.value) + caplog.text


def test_concurrent_calls_on_one_sink(tmp_path: Path, sink: ClickHouseLogSink) -> None:
    search, feedback = write_logs(tmp_path)
    sink.ensure_schema()
    raw = all_entries(search, feedback)
    errors: list[BaseException] = []

    def work() -> None:
        try:
            for kind in LogKind:
                sink.write(kind, raw[kind])
                sink.read(kind)
                sink.count(kind)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90.0)
    assert errors == []
    assert_mirrors(sink, search, feedback)


class Forwarder:
    """A loopback port that refuses connections until :meth:`start`, then forwards to the
    server: "the server was down and came up" without touching the container."""

    def __init__(self, target: tuple[str, int]) -> None:
        self._target = target
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
            self.port: int = probe.getsockname()[1]
        self._open: list[socket.socket] = []
        self._stop = threading.Event()

    def start(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", self.port))
        server.listen(32)
        server.settimeout(0.05)
        self._open.append(server)
        threading.Thread(target=self._accept, args=(server,), daemon=True).start()

    def _accept(self, server: socket.socket) -> None:
        while not self._stop.is_set():
            try:
                client, _ = server.accept()
                client.settimeout(None)
                upstream = socket.create_connection(self._target, timeout=5.0)
                upstream.settimeout(None)
            except OSError:
                continue
            self._open += [client, upstream]
            for source, sink in ((client, upstream), (upstream, client)):
                threading.Thread(target=self._pipe, args=(source, sink), daemon=True).start()

    @staticmethod
    def _pipe(source: socket.socket, sink: socket.socket) -> None:
        with contextlib.suppress(OSError):
            while data := source.recv(65536):
                sink.sendall(data)
        with contextlib.suppress(OSError):
            sink.shutdown(socket.SHUT_WR)

    def close(self) -> None:
        self._stop.set()
        for connection in self._open:
            with contextlib.suppress(OSError):
                connection.close()


def table_rows(admin: Any, prefix: str) -> dict[str, int]:
    """Rows of every table with ``prefix`` that exists."""
    names = admin.query(
        "SELECT name FROM system.tables "
        "WHERE database = currentDatabase() AND startsWith(name, {p:String})",
        parameters={"p": prefix},
    ).result_rows
    return {
        str(name): int(admin.query(f"SELECT count() FROM {name}").result_rows[0][0])
        for (name,) in names
    }


def test_live_delivery_creates_missing_tables_itself(
    tmp_path: Path, sink: ClickHouseLogSink
) -> None:
    """Nobody called ``ensure_schema``: the first write does."""
    with LogShipper(sink) as shipper:
        search, feedback = write_logs(tmp_path, shipper)
        assert shipper.flush(60.0)
        stats = shipper.stats()
    assert stats.failed == 0 and stats.shipped == stats.accepted > 0
    assert_mirrors(sink, search, feedback)


def test_a_server_that_is_down_at_first_is_mirrored_once_it_is_up(
    tmp_path: Path, settings: Settings, prefix: str
) -> None:
    options = settings.clickhouse_client_options()
    forwarder = Forwarder((str(options["host"]), int(str(options["port"]))))
    mirror = ClickHouseLogSink({**options, "port": forwarder.port}, table_prefix=prefix)
    try:
        with pytest.raises(LogSinkError):
            mirror.ensure_schema()  # the server's background call at startup
        with LogShipper(mirror, retries=0) as shipper:
            first = write_logs(tmp_path / "down", shipper)
            assert shipper.flush(60.0)
            down = shipper.stats()
            assert down.shipped == 0 and down.failed == down.accepted > 0
            forwarder.start()  # no restart, no explicit ensure_schema
            second = write_logs(tmp_path / "up", shipper)
            assert shipper.flush(60.0)
            up = shipper.stats()
        assert (up.failed, up.shipped) == (down.failed, up.accepted - down.accepted)
        assert up.shipped > 0 and up.rows_shipped > 0
        # the second run reuses the ids of the first, so it alone defines what must be there
        for entries in all_entries(*second).values():
            kind = entries[0].kind
            stored = {e.natural_key for e in mirror.read(kind)}
            assert stored == {e.natural_key for e in entries}, kind
        for search, feedback in (first, second):  # a backfill recovers what was missed
            report = backfill(mirror, search_root=search, feedback_root=feedback)
            assert report.failed == () and report.skipped == ()
        admin = admin_client(settings)
        try:
            for kind in LogKind:
                total = len(all_entries(*first)[kind]) + len(all_entries(*second)[kind])
                table = mirror.table_name(kind)
                assert admin.query(f"SELECT count() FROM {table} FINAL").result_rows[0][0] == total
        finally:
            admin.close()
    finally:
        mirror.close()
        forwarder.close()


@pytest.mark.parametrize("bad_kind", [LogKind.queries, LogKind.features, LogKind.events])
def test_nothing_is_written_to_an_incompatible_table(
    tmp_path: Path,
    sink: ClickHouseLogSink,
    settings: Settings,
    prefix: str,
    bad_kind: LogKind,
) -> None:
    """The right columns under a sorting key that would collapse distinct local rows."""
    bad = sink.table_name(bad_kind)
    admin = admin_client(settings)
    try:
        sink.ensure_schema()
        ddl = str(admin.command(f"SHOW CREATE TABLE {bad} FORMAT TSVRaw"))
        for kind in LogKind:
            admin.command(f"DROP TABLE {sink.table_name(kind)} SYNC")
        wrong = re.sub(r"ORDER BY \([^)]*\)", "ORDER BY (query_id)", ddl)
        assert wrong != ddl
        admin.command(wrong)
        before = admin.command(f"SHOW CREATE TABLE {bad} FORMAT TSVRaw")

        mirror = ClickHouseLogSink.from_settings(settings, table_prefix=prefix)  # a new process
        errors: list[LogSinkError] = []

        def background() -> None:
            try:
                mirror.ensure_schema()
            except LogSinkError as exc:
                errors.append(exc)

        thread = threading.Thread(target=background)
        thread.start()
        with LogShipper(mirror, retries=1, backoff_sec=0.0) as shipper:
            search, feedback = write_logs(tmp_path, shipper)
            assert shipper.flush(60.0)
            stats = shipper.stats()
        thread.join(30.0)
        assert len(errors) == 1 and "incompatible" in str(errors[0])
        assert stats.shipped == 0 and stats.failed == stats.accepted > 0
        report = backfill(mirror, search_root=search, feedback_root=feedback)
        assert report.partitions == 0 and len(report.failed) == stats.accepted
        for kind, entries in all_entries(search, feedback).items():
            with pytest.raises(LogSinkError, match="incompatible"):
                mirror.write(kind, entries)
        rows = table_rows(admin, prefix)
        assert bad in rows and set(rows.values()) == {0}, rows
        assert admin.command(f"SHOW CREATE TABLE {bad} FORMAT TSVRaw") == before

        admin.command(f"DROP TABLE {bad} SYNC")  # the operator's repair: no restart needed
        report = backfill(mirror, search_root=search, feedback_root=feedback)
        assert report.failed == () and report.skipped == ()
        assert_mirrors(mirror, search, feedback)
        mirror.close()
    finally:
        admin.close()


def test_a_table_dropped_while_running_is_created_again(
    tmp_path: Path, sink: ClickHouseLogSink, settings: Settings
) -> None:
    search, _ = write_logs(tmp_path)
    (partition, *_) = visible(search, "features")
    with LogShipper(sink, retries=1, backoff_sec=0.0) as shipper:
        shipper.submit(LogKind.features, partition)
        assert shipper.flush(60.0)
        admin = admin_client(settings)
        try:
            admin.command(f"DROP TABLE {sink.table_name(LogKind.features)} SYNC")
        finally:
            admin.close()
        shipper.submit(LogKind.features, partition)
        assert shipper.flush(60.0)
        assert shipper.stats().shipped == 2 and shipper.stats().failed == 0
    assert sink.count(LogKind.features) > 0


def test_the_startup_check_beside_live_writes_on_fresh_tables(
    tmp_path: Path, sink: ClickHouseLogSink, settings: Settings, prefix: str
) -> None:
    search, feedback = write_logs(tmp_path)
    raw = all_entries(search, feedback)
    other = ClickHouseLogSink.from_settings(settings, table_prefix=prefix)  # another process
    errors: list[BaseException] = []

    def run(action: Callable[[], object]) -> None:
        try:
            action()
        except BaseException as exc:
            errors.append(exc)

    def deliver(mirror: ClickHouseLogSink) -> None:
        for kind in LogKind:
            mirror.write(kind, raw[kind])

    actions: list[Callable[[], object]] = [
        sink.ensure_schema,
        lambda: deliver(sink),
        other.ensure_schema,
        lambda: deliver(other),
    ]
    threads = [threading.Thread(target=run, args=(action,)) for action in actions * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(90.0)
    other.close()
    assert errors == []
    assert_mirrors(sink, search, feedback)
