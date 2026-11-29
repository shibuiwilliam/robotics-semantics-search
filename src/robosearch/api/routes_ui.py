"""The static web UI under ``/ui`` (L6; PLAN task P4-05).

``GET|HEAD /ui``          307 to ``ui/``
``GET|HEAD /ui/``         the page (``ui_static/index.html``)
``GET|HEAD /ui/{name}``   one of the files of :data:`UI_ASSETS`; any other name is the API's typed
                          404 ``not_found``

The files are package data of ``robosearch.api`` (no build step, nothing fetched from another
origin). Only the names of the closed allow-list are ever opened, so no request input reaches the
file system. The page is a pure client of ``/v1/*``: it adds no route there, records feedback only
through ``POST /v1/feedback`` and changes no guard (``api/guards.py``).

:class:`UiSecurityHeadersMiddleware` puts :data:`UI_SECURITY_HEADERS` (strict Content-Security-
Policy with Trusted Types and no inline script or style, no framing, no sniffing, no referrer to
other origins) on EVERY response under ``/ui``, error responses included, and on nothing else.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from importlib import resources
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

__all__ = [
    "UI_ASSETS",
    "UI_ASSET_DIR",
    "UI_INDEX",
    "UI_PATH",
    "UI_SECURITY_HEADERS",
    "UiSecurityHeadersMiddleware",
    "build_ui_router",
    "read_asset",
]

_log = logging.getLogger(__name__)

UI_PATH: Final[str] = "/ui"
UI_ASSET_DIR: Final[str] = "ui_static"
"""The directory of the UI files inside the ``robosearch.api`` package."""

UI_INDEX: Final[str] = "index.html"

UI_ASSETS: Final[Mapping[str, str]] = MappingProxyType(
    {
        UI_INDEX: "text/html; charset=utf-8",
        "app.js": "text/javascript; charset=utf-8",
        "style.css": "text/css; charset=utf-8",
    }
)
"""The ONLY files served, by name, with their content type."""

_CSP: Final[str] = "; ".join(
    (
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",  # data: for the empty favicon of the page
        "media-src 'self'",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
        "require-trusted-types-for 'script'",
        "trusted-types 'none'",
    )
)

UI_SECURITY_HEADERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "Content-Security-Policy": _CSP,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        # not "no-referrer": some browsers then send ``Origin: null`` on same-origin POSTs, which
        # the write guard of /v1/feedback refuses. Nothing is ever sent to another origin.
        "Referrer-Policy": "same-origin",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        "Cache-Control": "no-store",
    }
)


def read_asset(name: str) -> bytes | None:
    """The bytes of the allow-listed UI file ``name``; ``None`` for any other name, or when the
    file is missing from the installed package (logged: a packaging error)."""
    if name not in UI_ASSETS:
        return None
    try:
        return resources.files("robosearch.api").joinpath(UI_ASSET_DIR).joinpath(name).read_bytes()
    except OSError:
        _log.error("the UI file %s is missing from the installed package", name)
        return None


def _is_ui_path(scope: Scope) -> bool:
    path = str(scope.get("path", ""))
    root = str(scope.get("root_path", ""))
    if root and path.startswith(f"{root}/"):
        path = path[len(root) :]
    return path == UI_PATH or path.startswith(f"{UI_PATH}/")


class UiSecurityHeadersMiddleware:
    """Pure ASGI: add :data:`UI_SECURITY_HEADERS` to the responses of ``/ui`` paths only."""

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not _is_ui_path(scope):
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                message.setdefault("headers", [])
                headers = MutableHeaders(scope=message)
                for name, value in UI_SECURITY_HEADERS.items():
                    headers[name] = value
            await send(message)

        await self._app(scope, receive, send_with_headers)


def _serve(name: str, request: Request) -> Response:
    data = read_asset(name)
    if data is None:
        raise HTTPException(404)  # the app's handler answers the typed ``not_found`` problem
    media_type = UI_ASSETS[name]
    if request.method == "HEAD":
        return Response(headers={"Content-Length": str(len(data))}, media_type=media_type)
    return Response(content=data, media_type=media_type)


def build_ui_router() -> APIRouter:
    router = APIRouter(include_in_schema=False)
    methods = ["GET", "HEAD"]

    # relative, so a reverse-proxy path prefix is kept; the trailing slash makes the page's
    # relative asset URLs resolve under /ui/
    @router.api_route(UI_PATH, methods=methods)
    def ui_root() -> Response:
        return RedirectResponse("ui/", status_code=307)

    @router.api_route(f"{UI_PATH}/", methods=methods)
    def ui_index(request: Request) -> Response:
        return _serve(UI_INDEX, request)

    @router.api_route(f"{UI_PATH}/{{name}}", methods=methods)
    def ui_asset(name: str, request: Request) -> Response:
        return _serve(name, request)

    return router
