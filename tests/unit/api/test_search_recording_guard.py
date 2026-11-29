"""A search a foreign web page could have sent is served but leaves NO record (ADR-0013 D-12,
review RV-4 A): no impression, no query record, no query vectors, no feature rows.

The default wiring over a tiny real index with a promoted model, the real feedback log and the real
feature logger; what was written is read back from disk after the shutdown flushed everything.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from robosearch.api.guards import may_record_search
from robosearch.api.recording import recording, recording_allowed
from robosearch.ltr.feature_logger import (
    FeatureLogger,
    load_logger_config,
    read_feature_logs,
    read_query_log,
)
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.feedback_support import LOCAL_URL, MemorySink, serving
from tests.unit.api.phase3_support import SENSOR, make_settings, promote

pytestmark = pytest.mark.unit

FILTERS = {
    "filters": [{"field": "params.task_success", "eq": True}],
    "profile": SENSOR.value,
    "top_k": 10,
}
SID0 = make_doc(0, episode=0).segment_id

Call = Callable[[TestClient, dict[str, str]], Any]
ENTRY_POINTS: dict[str, Call] = {
    "search": lambda c, h: c.post("/v1/search", json=FILTERS, headers=h),
    "example": lambda c, h: c.post(
        "/v1/search/example", json={"segment_id": SID0, "profile": SENSOR.value}, headers=h
    ),
    "similar": lambda c, h: c.get(
        f"/v1/similar/{SID0}", params={"profile": SENSOR.value}, headers=h
    ),
}

FOREIGN: dict[str, dict[str, str]] = {
    "rebound_host": {"host": "attacker.example:8000"},
    "test_host": {"host": "testserver"},
    "lan_host": {"host": "192.168.1.5:8000"},
    "lookalike_host": {"host": "localhost.attacker.example"},
    "foreign_origin": {"origin": "http://attacker.example"},
    "null_origin": {"origin": "null"},
    "other_port_origin": {"origin": "http://127.0.0.1:3000"},
    "other_scheme_origin": {"origin": "https://127.0.0.1:8000"},
    "cross_site": {"sec-fetch-site": "cross-site"},
    "same_site": {"sec-fetch-site": "same-site"},
    "unknown_site": {"sec-fetch-site": "something"},
    "own_origin_cross_site": {"origin": LOCAL_URL, "sec-fetch-site": "cross-site"},
}

OWN: dict[str, dict[str, str]] = {
    "non_browser": {},
    "own_page": {"origin": LOCAL_URL, "sec-fetch-site": "same-origin"},
    "own_get": {"sec-fetch-site": "same-origin"},
    "typed_address": {"sec-fetch-site": "none"},
    "localhost": {"host": "localhost:8000", "origin": "http://localhost:8000"},
    "ipv6": {"host": "[::1]:8000"},
}


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    made = make_settings(tmp_path)
    promote(made, SENSOR)
    return made


def search_root(settings: Settings) -> Path:
    return settings.data_dir / load_logger_config().log_root


def log_files(settings: Settings) -> list[str]:
    """Every file under the feature log AND the feedback log."""
    roots = (search_root(settings), settings.feedback_logs_dir)
    return sorted(
        p.relative_to(settings.data_dir).as_posix()
        for root in roots
        for p in root.rglob("*")
        if p.is_file() and not p.name.endswith(".lock")
    )


def serving_block(client: TestClient) -> dict[str, Any]:
    block: dict[str, Any] = client.get("/v1/health").json()["serving"]
    return block


@pytest.mark.parametrize("headers", FOREIGN.values(), ids=FOREIGN.keys())
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_foreign_request_is_served_and_nothing_is_written(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    entry: str,
    headers: dict[str, str],
) -> None:
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        before = log_files(settings)
        r = ENTRY_POINTS[entry](client, headers)
        assert r.status_code == 200, r.text
        assert r.json()["hits"] and r.json()["model_version"] is not None  # served as ever
        block = serving_block(client)
        assert block["feedback"]["unrecorded_searches"] == 1
        assert block["feedback"]["impression_errors"] == 0
        assert block["logger"]["enqueued"] == 0
    assert log_files(settings) == before
    assert not list(search_root(settings).rglob("*.parquet"))
    assert not list(settings.feedback_logs_dir.rglob("*.parquet"))


@pytest.mark.parametrize("headers", OWN.values(), ids=OWN.keys())
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_an_own_request_is_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    entry: str,
    headers: dict[str, str],
) -> None:
    sink = MemorySink()
    with serving(tmp_path, monkeypatch, sink=sink, settings=settings) as client:
        body = ENTRY_POINTS[entry](client, headers).json()
        assert serving_block(client)["feedback"]["unrecorded_searches"] == 0
    assert [record.query_id for record, _ in sink.impression_calls] == [body["query_id"]]
    root = search_root(settings)
    assert [q.query_id for q in read_query_log(root)] == [body["query_id"]]
    assert {row.query_id for row in read_feature_logs(root)} == {body["query_id"]}


def test_a_foreign_request_between_own_ones_changes_nothing_about_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        first = ENTRY_POINTS["search"](client, {}).json()
        hidden = ENTRY_POINTS["search"](client, FOREIGN["cross_site"]).json()
        last = ENTRY_POINTS["search"](client, {}).json()
        assert [h["segment_id"] for h in hidden["hits"]] == [h["segment_id"] for h in first["hits"]]
        # feedback on the unrecorded query cannot join anything
        event = {
            "event_id": "1" * 32,
            "query_id": hidden["query_id"],
            "segment_id": hidden["hits"][0]["segment_id"],
            "action": "bookmark",
        }
        r = client.post("/v1/feedback", json={"events": [event]})
        assert [o["status"] for o in r.json()["outcomes"]] == ["unknown_query"]
        stats = serving_block(client)["reranker"]["stats"]
        assert stats["queries"] == 3
        assert stats["log_dropped"] == 1 and stats["finalize_unknown"] == 1
    root = search_root(settings)
    recorded = {first["query_id"], last["query_id"]}
    assert {q.query_id for q in read_query_log(root)} == recorded
    rows = read_feature_logs(root)
    assert {row.query_id for row in rows} == recorded
    assert any(row.rank_displayed is not None for row in rows)


def test_a_non_loopback_connection_keeps_its_own_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    """The header rule is for loopback binds: elsewhere the feature log is written as before and
    impressions follow ``allow_non_loopback``."""
    sink = MemorySink()
    remote = "http://192.168.1.5:8000"
    with serving(tmp_path, monkeypatch, sink=sink, settings=settings, base_url=remote) as client:
        body = ENTRY_POINTS["search"](client, {"sec-fetch-site": "cross-site"}).json()
        assert serving_block(client)["feedback"]["unrecorded_searches"] == 0
    assert sink.impression_calls == []  # feedback is off for remote connections
    assert [q.query_id for q in read_query_log(search_root(settings))] == [body["query_id"]]


def test_the_gate_covers_the_query_record_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    """During an unrecorded request the reranker may flush the rows of OTHER queries: the feature
    rows are not gated."""
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        ENTRY_POINTS["search"](client, {})
    root = search_root(settings)
    [record] = read_query_log(root)
    rows = read_feature_logs(root)
    app_logger: list[FeatureLogger] = []
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        wired = client.app.state.robosearch.services.serving.logger  # type: ignore[attr-defined]
        assert isinstance(wired, FeatureLogger)
        app_logger.append(wired)
        with recording(False):
            assert wired.log_query(record) is False
            assert wired.log_candidates(rows) is True
        assert wired.flush() and wired.stats.enqueued == len(rows)
    assert len(read_feature_logs(root, dedupe=False)) == 2 * len(rows)


def test_the_recording_context_is_restored() -> None:
    assert recording_allowed()
    with recording(False):
        assert not recording_allowed()
        with recording(True):
            assert recording_allowed()
        assert not recording_allowed()
    assert recording_allowed()
    with pytest.raises(RuntimeError), recording(False):
        raise RuntimeError("search failed")
    assert recording_allowed()


def request_of(
    headers: list[tuple[str, str]], *, server: tuple[str, int] = ("127.0.0.1", 8000)
) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "path": "/v1/similar/x",
            "server": server,
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers],
        }
    )


HOST = ("host", "127.0.0.1:8000")


@pytest.mark.parametrize(
    ("headers", "allowed"),
    [
        ([HOST], True),
        ([], False),  # no Host at all
        ([HOST, HOST], False),
        ([("host", "127.0.0.1:99999")], False),
        ([HOST, ("origin", LOCAL_URL), ("origin", LOCAL_URL)], False),
        ([HOST, ("sec-fetch-site", "same-origin"), ("sec-fetch-site", "cross-site")], False),
        ([HOST, ("sec-fetch-site", "Same-Origin")], True),
        ([("host", "127.0.0.1"), ("origin", "http://127.0.0.1:80")], True),
    ],
)
def test_header_shapes(headers: list[tuple[str, str]], allowed: bool) -> None:
    assert may_record_search(request_of(headers)) is allowed


def test_the_rule_applies_to_loopback_connections_only() -> None:
    foreign = [("host", "attacker.example"), ("sec-fetch-site", "cross-site")]
    assert not may_record_search(request_of(foreign))
    assert not may_record_search(request_of(foreign, server=("::1", 8000)))
    assert may_record_search(request_of(foreign, server=("192.168.1.5", 8000)))
