"""Request guards of the write route (ADR-0013 D-12): Host, Origin, Content-Type, remote binds."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from robosearch.api.config import ApiConfig, FeedbackServingConfig
from robosearch.api.errors import ApiError
from robosearch.api.guards import check_write_request, is_remote_connection
from tests.unit.api.feedback_support import MemorySink, serving, submission

pytestmark = pytest.mark.unit

JSON = ("content-type", "application/json")


def request_of(*headers: tuple[str, str], scheme: str = "http") -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": scheme,
            "path": "/v1/feedback",
            "query_string": b"",
            "server": ("127.0.0.1", 8000),
            "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers],
        }
    )


def refused(*headers: tuple[str, str], scheme: str = "http") -> tuple[int, str]:
    with pytest.raises(ApiError) as caught:
        check_write_request(request_of(*headers, scheme=scheme))
    return caught.value.status_code, caught.value.code


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "127.0.0.1:8000",
        "127.8.9.1:1",
        "localhost",
        "LocalHost:8000",
        "[::1]",
        "[::1]:8000",
        "[0:0:0:0:0:0:0:1]:8000",
        "[::ffff:127.0.0.1]:8000",
    ],
)
def test_loopback_hosts_pass(host: str) -> None:
    check_write_request(request_of(("host", host), JSON))


@pytest.mark.parametrize(
    "host",
    [
        "evil.example",
        "evil.example:8000",
        "testserver",
        "192.168.1.5:8000",
        "10.0.0.1",
        "[2001:db8::1]:8000",
        "127.0.0.1.evil.example",
        "localhost.evil.example",
        "foo.localhost",
        "localhost.",
        "127.1",
        "::1",
        "[127.0.0.1]",
        "[::1",
        "127.0.0.1:99999",
        "127.0.0.1:",
        "127.0.0.1:80:80",
        "user@127.0.0.1",
        "127.0.0.1/x",
        "127.0.0.1 evil.example",
        "",
    ],
)
def test_foreign_or_malformed_hosts_are_403(host: str) -> None:
    assert refused(("host", host), JSON) == (403, "forbidden_host")


def test_a_missing_or_repeated_host_is_403() -> None:
    assert refused(JSON) == (403, "forbidden_host")
    twice = (("host", "127.0.0.1"), ("host", "127.0.0.1"), JSON)
    assert refused(*twice) == (403, "forbidden_host")


@pytest.mark.parametrize(
    ("host", "origin"),
    [
        ("127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("localhost:8000", "http://LOCALHOST:8000"),
        ("127.0.0.1", "http://127.0.0.1:80"),
        ("127.0.0.1:80", "http://127.0.0.1"),
        ("[::1]:8000", "http://[::1]:8000"),
    ],
)
def test_the_servers_own_origin_passes(host: str, origin: str) -> None:
    check_write_request(request_of(("host", host), ("origin", origin), JSON))


def test_the_own_origin_follows_the_scheme() -> None:
    own = (("host", "localhost"), ("origin", "https://localhost:443"), JSON)
    check_write_request(request_of(*own, scheme="https"))
    assert refused(*own) == (403, "forbidden_origin")


@pytest.mark.parametrize(
    "origin",
    [
        "null",
        "",
        "http://evil.example",
        "http://evil.example:8000",
        "https://127.0.0.1:8000",
        "http://127.0.0.1:8001",
        "http://127.0.0.1",
        "http://localhost:8000",  # another origin than the Host, though loopback too
        "http://127.0.0.1:8000/",
        "http://127.0.0.1:8000/path",
        "http://127.0.0.1:8000.evil.example",
        "file://127.0.0.1:8000",
        "127.0.0.1:8000",
    ],
)
def test_a_foreign_origin_is_403(origin: str) -> None:
    got = refused(("host", "127.0.0.1:8000"), ("origin", origin), JSON)
    assert got == (403, "forbidden_origin")


def test_a_repeated_origin_is_403() -> None:
    own = ("origin", "http://127.0.0.1:8000")
    assert refused(("host", "127.0.0.1:8000"), own, own, JSON) == (403, "forbidden_origin")


@pytest.mark.parametrize(
    "value", ["application/json", "Application/JSON", "application/json; charset=utf-8"]
)
def test_the_json_content_type_passes(value: str) -> None:
    check_write_request(request_of(("host", "localhost"), ("content-type", value)))


@pytest.mark.parametrize(
    "value",
    [
        "",
        "text/plain",
        "application/x-www-form-urlencoded",
        "multipart/form-data; boundary=x",
        "application/merge-patch+json",
        "application/jsonx",
        "text/plain; application/json",
    ],
)
def test_other_content_types_are_415(value: str) -> None:
    got = refused(("host", "localhost"), ("content-type", value))
    assert got == (415, "unsupported_media_type")


def test_a_missing_or_repeated_content_type_is_415() -> None:
    assert refused(("host", "localhost")) == (415, "unsupported_media_type")
    assert refused(("host", "localhost"), JSON, JSON) == (415, "unsupported_media_type")


@pytest.mark.parametrize(
    ("server", "remote"),
    [
        (("127.0.0.1", 8000), False),
        (("::1", 8000), False),
        (("::ffff:127.0.0.1", 8000), False),
        (("192.168.1.5", 8000), True),
        (("::ffff:192.168.1.5", 8000), True),
        (("2001:db8::1", 8000), True),
        (("fe80::1%en0", 8000), True),
        (("testserver", 80), False),  # not an IP address: not a network peer
        (("/tmp/robosearch.sock", None), False),
        (None, False),
    ],
)
def test_the_remote_connection_rule(server: tuple[Any, ...] | None, remote: bool) -> None:
    assert is_remote_connection({"type": "http", "server": server}) is remote


# -------------------------------------------------------------------------- through the route
@pytest.fixture
def stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, MemorySink]]:
    sink = MemorySink()
    with serving(tmp_path, monkeypatch, sink=sink) as client:
        yield client, sink


BODY = {"events": [submission(1)]}


@pytest.mark.parametrize(
    ("headers", "status", "code"),
    [
        ({"host": "evil.example"}, 403, "forbidden_host"),
        ({"origin": "http://evil.example"}, 403, "forbidden_origin"),
        ({"origin": "null"}, 403, "forbidden_origin"),
        ({"content-type": "text/plain"}, 415, "unsupported_media_type"),
    ],
)
def test_a_refused_request_never_reaches_the_sink(
    stack: tuple[TestClient, MemorySink], headers: dict[str, str], status: int, code: str
) -> None:
    client, sink = stack
    r = client.post("/v1/feedback", json=BODY, headers=headers)
    assert (r.status_code, r.json()["code"]) == (status, code)
    assert "evil" not in r.text  # header values are not echoed
    assert sink.batches == []


@pytest.mark.parametrize("payload", [b"not json", b'{"events": []}', b""])
def test_the_guards_run_before_the_body_is_parsed(
    stack: tuple[TestClient, MemorySink], payload: bytes
) -> None:
    client, _ = stack
    foreign = {"content-type": "application/json", "host": "evil.example"}
    assert client.post("/v1/feedback", content=payload, headers=foreign).status_code == 403
    plain = {"content-type": "text/plain"}
    assert client.post("/v1/feedback", content=payload, headers=plain).status_code == 415
    assert client.post("/v1/feedback", content=payload).status_code == 415  # no content type


def test_the_own_origin_is_accepted_through_the_route(
    stack: tuple[TestClient, MemorySink],
) -> None:
    client, sink = stack
    r = client.post("/v1/feedback", json=BODY, headers={"origin": "http://127.0.0.1:8000"})
    assert r.status_code == 200, r.text
    assert len(sink.batches) == 1


def test_a_cors_allowed_origin_still_may_not_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = MemorySink()
    config = ApiConfig(cors_allow_origins=("http://ui.example",))
    with serving(tmp_path, monkeypatch, sink=sink, config=config) as client:
        r = client.post("/v1/feedback", json=BODY, headers={"origin": "http://ui.example"})
        assert r.status_code == 403 and r.json()["code"] == "forbidden_origin"
    assert sink.batches == []


def test_search_routes_are_not_guarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with serving(tmp_path, monkeypatch, sink=None, base_url="http://testserver") as client:
        r = client.post("/v1/search", json={"filters": [], "query": "box"})
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("allowed", [False, True])
def test_feedback_is_off_for_connections_on_a_non_loopback_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, allowed: bool
) -> None:
    sink = MemorySink()
    config = ApiConfig(feedback=FeedbackServingConfig(allow_non_loopback=allowed))
    remote = "http://192.168.1.5:8000"
    with serving(tmp_path, monkeypatch, sink=sink, config=config, base_url=remote) as client:
        found = client.post(
            "/v1/search",
            json={"filters": [{"field": "params.task_success", "eq": True}]},
        )
        assert found.status_code == 200 and found.json()["hits"]  # the search itself works
        assert len(sink.impression_calls) == (1 if allowed else 0)
        block = client.get("/v1/health").json()["serving"]["feedback"]
        assert block["enabled"] is allowed
        if not allowed:
            assert "non-loopback" in block["note"]
        # the Host guard holds in both cases
        direct = client.post("/v1/feedback", json=BODY)
        assert direct.status_code == 403 and direct.json()["code"] == "forbidden_host"
        local_name = client.post("/v1/feedback", json=BODY, headers={"host": "localhost:8000"})
        assert local_name.status_code == (200 if allowed else 503)
    assert len(sink.batches) == (1 if allowed else 0)
