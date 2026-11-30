"""The pyvespa transport: only a complete success is a success (ADR-0014). No server needed."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.index._vespa.client import PyvespaTransport, checked_document, checked_root
from robosearch.schemas import IndexUnavailableError

pytestmark = pytest.mark.unit

OK_ROOT: dict[str, Any] = {"fields": {"totalCount": 0}, "coverage": {"full": True}}


def test_a_complete_query_answer_is_returned() -> None:
    assert checked_root(200, {"root": OK_ROOT}) is OK_ROOT


@pytest.mark.parametrize(
    ("status", "payload", "match"),
    [
        (504, {"root": {"errors": [{"message": "Timed out"}]}}, "Timed out"),
        (200, {"root": {**OK_ROOT, "errors": [{"message": "soft doom"}]}}, "soft doom"),
        (200, {"root": {**OK_ROOT, "coverage": {"full": False, "degraded": {}}}}, "every"),
        (200, {"root": {"fields": {"totalCount": 0}}}, "every"),
        (200, {"message": "no root"}, "without a result"),
        (200, "text", "HTTP 200"),
        (404, {"root": OK_ROOT}, "HTTP 404"),
    ],
)
def test_an_incomplete_query_answer_raises(status: int, payload: object, match: str) -> None:
    with pytest.raises(IndexUnavailableError, match=match):
        checked_root(status, payload)


def test_only_a_plain_not_found_means_no_document() -> None:
    assert checked_document(200, {"id": "x", "fields": {"doc": "d"}}) == {"doc": "d"}
    assert checked_document(404, {"id": "x", "pathId": "/p"}) is None
    for status, payload in (
        (404, {"id": "x", "message": "Unknown bucket space mapping for document type"}),
        (404, {"message": "no handler"}),
        (404, "html"),
        (500, {"id": "x"}),
        (200, {"fields": 3}),
    ):
        with pytest.raises(IndexUnavailableError):
            checked_document(status, payload)


class HttpFailure(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status)


class Wrapped(Exception):
    """Like ``VespaError``: the response sits on the cause."""


class Session:
    def __init__(self) -> None:
        self.error: Exception | None = None
        self.status = 200
        self.closed = 0

    def __enter__(self) -> Session:
        return self

    def __exit__(self, *_: object) -> None:
        self.closed += 1

    def _answer(self, **_: object) -> Any:
        if self.error is not None:
            raise self.error
        payload = {"root": OK_ROOT, "id": "x"}
        return SimpleNamespace(status_code=self.status, get_json=lambda: payload)

    query = feed_data_point = get_data = delete_data = _answer


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> Session:
    fake = Session()

    def syncio(**_: object) -> Session:
        return fake

    def vespa_app(url: str) -> object:
        return SimpleNamespace(syncio=syncio)

    module = SimpleNamespace(Vespa=vespa_app)
    monkeypatch.setitem(sys.modules, "vespa.application", module)
    return fake


@pytest.fixture
def transport(session: Session) -> PyvespaTransport:
    return PyvespaTransport("http://127.0.0.1:1")


@pytest.mark.parametrize("status", [400, 413, 414])
def test_a_put_the_server_rejects_is_reported_per_document(
    session: Session, transport: PyvespaTransport, status: int
) -> None:
    cause = HttpFailure(status, "HTTP error")
    wrapped = Wrapped("Could not parse field")
    wrapped.__cause__ = cause
    session.error = wrapped
    reason = transport.put("ns", "schema", "id", {})
    assert reason is not None and "Could not parse field" in reason


@pytest.mark.parametrize("status", [401, 404, 429, 500, 503, 507])
def test_any_other_put_failure_raises(
    session: Session, transport: PyvespaTransport, status: int
) -> None:
    session.error = HttpFailure(status, "feed is blocked at http://127.0.0.1:8080/document/v1/x")
    with pytest.raises(IndexUnavailableError, match=f"HTTP {status}") as info:
        transport.put("ns", "schema", "id", {})
    assert "127.0.0.1" not in str(info.value)


def test_statuses_returned_instead_of_raised_are_failures(
    session: Session, transport: PyvespaTransport
) -> None:
    session.status = 404  # pyvespa does not raise for a 404
    with pytest.raises(IndexUnavailableError):
        transport.put("ns", "schema", "id", {})
    with pytest.raises(IndexUnavailableError):
        transport.delete("ns", "schema", "id")
    with pytest.raises(IndexUnavailableError):
        transport.query({"yql": "x"})
    assert transport.get("ns", "schema", "id") is None


def test_a_connection_failure_is_unavailable_without_the_endpoint(
    session: Session, transport: PyvespaTransport
) -> None:
    session.error = ConnectionError("error sending request for url (http://127.0.0.1:8080/search/)")
    for call in (
        lambda: transport.query({"yql": "x"}),
        lambda: transport.get("ns", "schema", "id"),
        lambda: transport.delete("ns", "schema", "id"),
        lambda: transport.put("ns", "schema", "id", {}),
    ):
        with pytest.raises(IndexUnavailableError, match="no answer") as info:
            call()
        assert "127.0.0.1" not in str(info.value)


def test_close_is_idempotent(session: Session, transport: PyvespaTransport) -> None:
    transport.close()
    transport.close()
    assert session.closed == 1


def test_a_missing_client_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "vespa.application", None)
    with pytest.raises(IndexUnavailableError, match="--extra vespa"):
        PyvespaTransport("http://127.0.0.1:1")
