"""Typed JSON problems: every error the API returns has a stable machine-readable ``code``.

Body (``application/problem+json``)::

    {"code": "segment_not_found", "title": "...", "status": 404, "detail": "...", "errors": [...]}

``errors`` is present for request-validation failures only (``loc`` / ``msg`` / ``type``; the
offending input values are never echoed). Messages are scrubbed: absolute paths (with spaces too)
and URIs are replaced by ``<path>`` (``api/scrubbing.py``) so an error can never leak the layout of
the host (invariant 14).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Final

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from robosearch.api.scrubbing import scrub_paths

__all__ = [
    "PROBLEM_MEDIA_TYPE",
    "ApiError",
    "install_error_handlers",
    "problem_response",
    "scrub",
]

PROBLEM_MEDIA_TYPE: Final[str] = "application/problem+json"
_MAX_DETAIL: Final[int] = 400

_log = logging.getLogger(__name__)


def scrub(text: str, *, limit: int = _MAX_DETAIL) -> str:
    """``text`` without absolute paths / URIs, cut at ``limit`` characters."""
    out = scrub_paths(text)
    return out if len(out) <= limit else out[: limit - 3] + "..."


_TITLES: Final[Mapping[int, str]] = {
    400: "Bad request",
    403: "Forbidden",
    404: "Not found",
    405: "Method not allowed",
    409: "Conflict",
    413: "Payload too large",
    415: "Unsupported media type",
    416: "Range not satisfiable",
    422: "Unprocessable request",
    500: "Internal error",
    503: "Service unavailable",
    507: "Insufficient storage",
}


class ApiError(Exception):
    """An expected failure with an HTTP status and a stable ``code``."""

    def __init__(
        self,
        status_code: int,
        code: str,
        detail: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail
        self.headers: dict[str, str] = dict(headers or {})


def problem_response(
    status_code: int,
    code: str,
    detail: str,
    *,
    errors: list[dict[str, object]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    body: dict[str, object] = {
        "code": code,
        "title": _TITLES.get(status_code, "Error"),
        "status": status_code,
        "detail": scrub(detail),
    }
    if errors is not None:
        body["errors"] = errors
    return JSONResponse(
        body,
        status_code=status_code,
        headers=dict(headers or {}),
        media_type=PROBLEM_MEDIA_TYPE,
    )


def _api_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return problem_response(exc.status_code, exc.code, exc.detail, headers=exc.headers)


def _validation_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors: list[dict[str, object]] = [
        {
            "loc": [str(p) if isinstance(p, str) else int(p) for p in e["loc"]],
            "msg": scrub(str(e["msg"]), limit=200),
            "type": str(e["type"]),
        }
        for e in exc.errors()
    ]
    return problem_response(
        422, "invalid_request", "the request is not valid; see `errors`", errors=errors
    )


_HTTP_CODES: Final[Mapping[int, str]] = {
    404: "not_found",
    405: "method_not_allowed",
    413: "body_too_large",
}


def _http_error(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = _HTTP_CODES.get(exc.status_code, "http_error")
    detail = _TITLES.get(exc.status_code, "HTTP error")
    return problem_response(exc.status_code, code, detail, headers=exc.headers)


def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    _log.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return problem_response(500, "internal_error", "the server failed to handle the request")


def install_error_handlers(app: FastAPI) -> None:
    """Register the problem+json handlers (also for 404 / 405 / validation / unexpected errors)."""
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unexpected)
