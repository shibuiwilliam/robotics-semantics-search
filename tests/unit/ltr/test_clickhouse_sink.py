"""``ltr/clickhouse_sink.py`` without a server (ADR-0016); the server tests are in
``tests/integration/test_clickhouse_logs.py``."""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr import clickhouse_sink
from robosearch.ltr.base import LogSink
from robosearch.ltr.clickhouse_sink import ClickHouseLogSink
from robosearch.schemas import LogEntry, LogKind, LogPosition
from robosearch.schemas.errors import LogSinkError
from robosearch.settings import ServiceConfigError, Settings

from .test_feedback_log_support import make_event, make_impression
from .test_log_sink_support import closed_port, silent_server

pytest.importorskip("clickhouse_connect")

REPO = Path(__file__).resolve().parents[3]
PASSWORD = "pw-3f9c1e-do-not-leak"
POSITION = LogPosition(dt="2026-11-29", file=f"part-000001-{'0' * 32}.parquet", row=0)


def options(port: int = 8123, /, **update: object) -> dict[str, object]:
    out: dict[str, object] = {
        "host": "127.0.0.1",
        "port": port,
        "secure": False,
        "database": "robosearch",
        "username": "robosearch",
        "password": PASSWORD,
    }
    out.update(update)
    return out


def an_entry() -> LogEntry:
    return LogEntry(LogKind.events, POSITION, make_event(1))


def operations(sink: LogSink) -> list[Callable[[], object]]:
    return [
        sink.ensure_schema,
        lambda: sink.write(LogKind.events, [an_entry()]),
        lambda: sink.read(LogKind.events),
        lambda: sink.read(LogKind.queries, query_ids=["Q-1"]),
        lambda: sink.count(LogKind.features),
    ]


def assert_clean(error: BaseException, caplog: pytest.LogCaptureFixture) -> None:
    assert isinstance(error, LogSinkError)
    assert error.__cause__ is None and error.__context__ is None
    assert PASSWORD not in str(error) and PASSWORD not in repr(error)
    assert PASSWORD not in caplog.text


def test_the_sink_satisfies_the_protocol_and_hides_its_password() -> None:
    sink = ClickHouseLogSink(options())
    assert isinstance(sink, LogSink)
    assert PASSWORD not in repr(sink) and PASSWORD not in str(sink)
    sink.close()


def test_construction_does_not_connect() -> None:
    with silent_server() as stub:
        sink = ClickHouseLogSink(options(stub.port))
        time.sleep(0.2)
        sink.close()
        sink.close()
        assert stub.connections == []


def test_a_write_of_nothing_does_not_connect() -> None:
    sink = ClickHouseLogSink(options(closed_port()))
    assert sink.write(LogKind.events, []) == 0
    assert sink.read(LogKind.queries, query_ids=[]) == []
    sink.close()


def test_closed_port_fails_fast_with_a_clean_error(caplog: pytest.LogCaptureFixture) -> None:
    sink = ClickHouseLogSink(options(closed_port()))
    with caplog.at_level(logging.DEBUG, logger="robosearch"):
        for operation in operations(sink):
            started = time.monotonic()
            with pytest.raises(LogSinkError) as caught:
                operation()
            assert time.monotonic() - started < 10.0
            assert_clean(caught.value, caplog)
    sink.close()


def test_server_that_never_answers_fails_within_the_timeout(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with silent_server() as stub:
        sink = ClickHouseLogSink(options(stub.port), send_receive_timeout_sec=1)
        for operation in (sink.ensure_schema, lambda: sink.write(LogKind.events, [an_entry()])):
            started = time.monotonic()
            with pytest.raises(LogSinkError) as caught:
                operation()
            assert 0.5 < time.monotonic() - started < 10.0
            assert_clean(caught.value, caplog)
        assert stub.connections
        sink.close()


def test_close_does_not_wait_for_a_hung_call() -> None:
    with silent_server() as stub:
        sink = ClickHouseLogSink(options(stub.port), send_receive_timeout_sec=4)
        errors: list[BaseException] = []

        def call() -> None:
            try:
                sink.ensure_schema()
            except LogSinkError as exc:
                errors.append(exc)

        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        deadline = time.monotonic() + 5.0
        while not stub.connections and time.monotonic() < deadline:
            time.sleep(0.01)
        started = time.monotonic()
        sink.close()
        assert time.monotonic() - started < 1.0
        thread.join(15.0)
        assert not thread.is_alive() and len(errors) == 1
        with pytest.raises(LogSinkError, match="closed"):
            sink.count(LogKind.queries)


@contextmanager
def http_stub(
    status: int, body: bytes, headers: dict[str, str]
) -> Generator[tuple[int, list[str]]]:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(self.path)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        do_GET = do_POST

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], requests
    finally:
        server.shutdown()
        server.server_close()


def test_a_server_error_text_is_not_repeated(caplog: pytest.LogCaptureFixture) -> None:
    body = b"Code: 516. DB::Exception: robosearch: record_json='QUERY-TEXT-OF-A-USER'"
    with http_stub(500, body, {"X-ClickHouse-Exception-Code": "516"}) as (port, requests):
        sink = ClickHouseLogSink(options(port))
        with caplog.at_level(logging.WARNING), pytest.raises(LogSinkError) as caught:
            sink.ensure_schema()
        sink.close()
    assert requests
    assert_clean(caught.value, caplog)
    assert "QUERY-TEXT-OF-A-USER" not in str(caught.value) + caplog.text
    assert "516" in str(caught.value) and "ensure_schema" in str(caught.value)


def test_a_redirect_is_not_followed() -> None:
    with http_stub(200, b"", {}) as (target, followed):
        moved = {"Location": f"http://127.0.0.1:{target}/"}
        with http_stub(307, b"", moved) as (port, requests):
            sink = ClickHouseLogSink(options(port))
            with pytest.raises(LogSinkError):
                sink.ensure_schema()
            sink.close()
    assert requests
    assert followed == []


def test_a_proxy_from_the_environment_never_sees_loopback_traffic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with silent_server() as proxy:
        for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.delenv(name, raising=False)
        sink = ClickHouseLogSink(options(closed_port()), send_receive_timeout_sec=1)
        with pytest.raises(LogSinkError):
            sink.ensure_schema()
        sink.close()
        time.sleep(0.2)
        assert proxy.connections == []


def test_failed_connections_do_not_accumulate_pools() -> None:
    """The driver keeps every pool manager in a module registry: one per sink, none after close."""
    registry: Any = importlib.import_module("clickhouse_connect.driver.httputil")
    before = len(registry.all_managers)
    sink = ClickHouseLogSink(options(closed_port()))
    for _ in range(20):
        with pytest.raises(LogSinkError):
            sink.count(LogKind.queries)
    assert len(registry.all_managers) <= before + 1
    sink.close()
    assert len(registry.all_managers) == before


@pytest.mark.parametrize("host", ["clickhouse.example.com", "10.0.0.5", "0.0.0.0", ""])
def test_a_remote_host_needs_an_explicit_permission(host: str) -> None:
    with pytest.raises(LogSinkError, match="loopback") as caught:
        ClickHouseLogSink(options(host=host))
    assert PASSWORD not in str(caught.value)
    if host:
        ClickHouseLogSink(options(host=host), allow_remote=True).close()


@pytest.mark.parametrize("host", ["127.0.0.1", "127.1.2.3", "::1", "localhost"])
def test_loopback_hosts_are_accepted(host: str) -> None:
    ClickHouseLogSink(options(host=host)).close()


@pytest.mark.parametrize("extra", ["http_proxy", "https_proxy", "dsn", "interface", "pool_mgr"])
def test_unknown_options_are_refused(extra: str) -> None:
    with pytest.raises(LogSinkError, match="option") as caught:
        ClickHouseLogSink(options(**{extra: "http://elsewhere.example.com"}))
    assert PASSWORD not in str(caught.value) and "elsewhere" not in str(caught.value)


def test_a_missing_host_is_refused() -> None:
    incomplete = options()
    del incomplete["host"]
    with pytest.raises(LogSinkError, match="host"):
        ClickHouseLogSink(incomplete)


@pytest.mark.parametrize("prefix", ["bad-prefix", "x; DROP TABLE y", "1abc", "a" * 65, "p."])
def test_the_table_prefix_must_be_an_identifier(prefix: str) -> None:
    with pytest.raises(ValueError, match="table_prefix"):
        ClickHouseLogSink(options(), table_prefix=prefix)


@pytest.mark.parametrize(
    "kwargs",
    [{"connect_timeout_sec": 0}, {"send_receive_timeout_sec": 0}, {"insert_batch_rows": 0}],
)
def test_sizes_and_timeouts_are_validated(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        ClickHouseLogSink(options(), **kwargs)


def test_entries_of_another_kind_are_refused_before_anything_is_sent() -> None:
    impression = LogEntry(LogKind.impressions, POSITION, make_impression())
    with silent_server() as stub:
        sink = ClickHouseLogSink(options(stub.port))
        with pytest.raises(ValueError, match="kind"):
            sink.write(LogKind.events, [an_entry(), impression])
        sink.close()
        assert stub.connections == []


def test_a_missing_extra_fails_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def missing(name: str, package: str | None = None) -> Any:
        if name.startswith("clickhouse_connect"):
            raise ModuleNotFoundError(name)
        return real(name, package)

    monkeypatch.setattr(clickhouse_sink.importlib, "import_module", missing)
    with pytest.raises(LogSinkError, match="clickhouse extra"):
        ClickHouseLogSink(options())


def test_importing_the_logging_modules_does_not_load_the_driver() -> None:
    code = (
        "import sys\n"
        "import robosearch.ltr.clickhouse_sink, robosearch.ltr.log_sink\n"
        "import robosearch.ltr.feature_logger, robosearch.ltr.feedback_log\n"
        "assert not [m for m in sys.modules if m.startswith('clickhouse_connect')]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ServiceConfigError):
        ClickHouseLogSink.from_settings(Settings())
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_USER", "robosearch")
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_PASSWORD", PASSWORD)
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_URL", f"http://127.0.0.1:{closed_port()}")
    sink = ClickHouseLogSink.from_settings(Settings(), table_prefix="t_")
    with pytest.raises(LogSinkError, match="t_search_queries"):
        sink.count(LogKind.queries)
    sink.close()
    monkeypatch.setenv("ROBOSEARCH_ALLOW_REMOTE_SERVICES", "1")
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_URL", "http://clickhouse.example.com:8123")
    ClickHouseLogSink.from_settings(Settings()).close()  # nothing connects here


def test_the_table_names_of_the_adr() -> None:
    sink = ClickHouseLogSink(options())
    assert [sink.table_name(kind) for kind in LogKind] == [
        "rs_search_queries",
        "rs_search_features",
        "rs_search_impressions",
        "rs_search_assignments",
        "rs_feedback_events",
    ]
