"""The ``/ui`` mount over HTTP: files, security headers, typed 404s, no shadowing of ``/v1``."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.api.errors import PROBLEM_MEDIA_TYPE
from robosearch.api.routes_ui import (
    UI_ASSETS,
    UI_SECURITY_HEADERS,
    build_ui_router,
    read_asset,
)
from robosearch.settings import Settings
from tests.unit.api.phase3_support import make_settings

pytestmark = pytest.mark.unit

TYPES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """An app with NO index: the page itself must still be served (degraded search)."""
    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[])
    with TestClient(app) as test_client:
        yield test_client


def assert_secured(headers: object) -> None:
    for name, value in UI_SECURITY_HEADERS.items():
        assert headers.get(name) == value, name  # type: ignore[attr-defined]


def directives() -> dict[str, list[str]]:
    policy = UI_SECURITY_HEADERS["Content-Security-Policy"]
    split = [part.split() for part in policy.split(";") if part.strip()]
    names = [words[0] for words in split]
    assert len(names) == len(set(names)), "a repeated directive is ignored by browsers"
    return {words[0]: words[1:] for words in split}


def test_the_content_security_policy_is_strict() -> None:
    policy = directives()
    assert policy["default-src"] == ["'none'"]
    assert policy["script-src"] == ["'self'"]
    assert policy["style-src"] == ["'self'"]
    assert policy["connect-src"] == ["'self'"]
    assert policy["media-src"] == ["'self'"]
    assert policy["img-src"] == ["'self'", "data:"]
    for name in ("base-uri", "form-action", "frame-ancestors", "trusted-types"):
        assert policy[name] == ["'none'"], name
    assert policy["require-trusted-types-for"] == ["'script'"]
    for sources in policy.values():
        for source in sources:
            assert "unsafe" not in source and "*" not in source and "http" not in source, source


def test_the_other_headers() -> None:
    assert UI_SECURITY_HEADERS["X-Content-Type-Options"] == "nosniff"
    assert UI_SECURITY_HEADERS["X-Frame-Options"] == "DENY"
    # "no-referrer" would let a browser send ``Origin: null`` on the page's own POSTs
    assert UI_SECURITY_HEADERS["Referrer-Policy"] == "same-origin"
    assert UI_SECURITY_HEADERS["Cross-Origin-Opener-Policy"] == "same-origin"
    assert UI_SECURITY_HEADERS["Cross-Origin-Resource-Policy"] == "same-origin"
    assert UI_SECURITY_HEADERS["Cache-Control"] == "no-store"


def test_the_root_redirects_to_the_slash_form(client: TestClient) -> None:
    response = client.get("/ui", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "ui/"  # relative: keeps a proxy prefix
    assert_secured(response.headers)
    followed = client.get("/ui")
    assert followed.status_code == 200 and followed.url.path == "/ui/"


def test_the_index_is_served_at_the_slash_form(client: TestClient) -> None:
    response = client.get("/ui/")
    assert response.status_code == 200
    assert response.headers["content-type"] == TYPES["index.html"]
    assert response.content == read_asset("index.html")
    assert "<title>RoboSearch</title>" in response.text
    assert_secured(response.headers)


@pytest.mark.parametrize("name", sorted(TYPES))
def test_every_asset_is_served_with_its_type_and_the_headers(client: TestClient, name: str) -> None:
    assert dict(UI_ASSETS) == TYPES
    response = client.get(f"/ui/{name}")
    assert response.status_code == 200
    assert response.headers["content-type"] == TYPES[name]
    data = read_asset(name)
    assert data is not None and response.content == data
    assert_secured(response.headers)
    head = client.head(f"/ui/{name}")
    assert head.status_code == 200 and head.content == b""
    assert head.headers["content-length"] == str(len(data))
    assert head.headers["content-type"] == TYPES[name]
    assert_secured(head.headers)


@pytest.mark.parametrize(
    "path",
    [
        "/ui/missing.js",
        "/ui/APP.JS",
        "/ui/app.js.map",
        "/ui/favicon.ico",
        "/ui/__init__.py",
        "/ui/routes_ui.py",
        "/ui/ui_static",
        "/ui/ui_static/app.js",
        "/ui/%2e%2e",
        "/ui/%2e%2e%2froutes_ui.py",
        "/ui/..%2f..%2fsettings.py",
        "/ui/%2fetc%2fpasswd",
        "/ui/app.js%00",
        "/ui//app.js",
        "/ui/nested/deeper/app.js",
    ],
)
def test_anything_else_under_ui_is_the_typed_404(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404, path
    assert response.headers["content-type"] == PROBLEM_MEDIA_TYPE
    assert response.json()["code"] == "not_found"
    assert "routes_ui" not in response.text and "passwd" not in response.text
    assert_secured(response.headers)


@pytest.mark.parametrize("name", ["..", ".", "", "../routes_ui.py", "/etc/hosts", "app.js/"])
def test_only_allow_listed_names_are_ever_read(name: str) -> None:
    assert read_asset(name) is None


def test_a_missing_packaged_file_is_a_404_not_a_500(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("robosearch.api.routes_ui.UI_ASSET_DIR", "not_packaged")
    response = client.get("/ui/")
    assert response.status_code == 404 and response.json()["code"] == "not_found"
    assert client.get("/v1/health").status_code == 503  # the API is unaffected


@pytest.mark.parametrize("path", ["/ui", "/ui/", "/ui/app.js"])
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_the_ui_is_read_only(client: TestClient, path: str, method: str) -> None:
    response = client.request(method, path, follow_redirects=False)
    assert response.status_code == 405
    assert response.json()["code"] == "method_not_allowed"
    assert_secured(response.headers)


def test_an_oversized_request_to_the_ui_also_carries_the_headers(tmp_path: Path) -> None:
    app = create_app(
        Settings(data_dir=tmp_path / "data"), media_roots=[], config=ApiConfig(max_body_bytes=8)
    )
    with TestClient(app) as client:
        response = client.request("GET", "/ui/", content=b"x" * 64)
    assert response.status_code == 413
    assert_secured(response.headers)


def test_a_root_path_prefix_keeps_the_headers_and_the_relative_redirect(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[])
    with TestClient(app, root_path="/robo") as client:
        redirect = client.get("/robo/ui", follow_redirects=False)
        page = client.get("/robo/ui/")
    assert redirect.status_code == 307 and redirect.headers["location"] == "ui/"
    assert page.status_code == 200
    assert_secured(page.headers)


def test_the_ui_adds_routes_under_ui_only(tmp_path: Path) -> None:
    paths = [route.path for route in build_ui_router().routes if isinstance(route, APIRoute)]
    assert sorted(paths) == ["/ui", "/ui/", "/ui/{name}"]
    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[])
    schema = app.openapi()["paths"]
    assert schema and all(path.startswith("/v1/") for path in schema)


@pytest.mark.parametrize(
    "path", ["/", "/uix", "/ui-static/app.js", "/app.js", "/v1/ui", "/v1/ui/app.js", "/static"]
)
def test_other_paths_stay_the_typed_404_without_ui_headers(client: TestClient, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
    assert "content-security-policy" not in response.headers


@pytest.mark.parametrize(
    "path",
    [
        "/v1/docs",
        "/v1/docs/",
        "/v1/docs/oauth2-redirect",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
    ],
)
def test_no_docs_page_runs_third_party_scripts_on_the_api_origin(
    client: TestClient, path: str
) -> None:
    """Swagger UI / ReDoc load unpinned CDN scripts (review RV-4 A): both pages are off."""
    response = client.get(path)
    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
    assert "<script" not in response.text


def test_the_openapi_schema_stays_available(client: TestClient) -> None:
    response = client.get("/v1/openapi.json")
    assert response.status_code == 200
    assert "/v1/search" in response.json()["paths"]


def test_the_v1_routes_answer_as_before(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path), media_roots=[])
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        health = client.get("/v1/health")
        search = client.post("/v1/search", json={"query": "alpha", "top_k": 3})
        unknown = client.get("/v1/segments/nope")
        feedback = client.post("/v1/feedback", json={"events": []})
        page = client.get("/ui/")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert search.status_code == 200 and search.json()["hits"]
    assert unknown.status_code == 404 and unknown.json()["code"] == "segment_not_found"
    assert feedback.status_code == 422 and page.status_code == 200
    for response in (health, search, unknown, feedback):
        assert "content-security-policy" not in response.headers
        assert "x-frame-options" not in response.headers
