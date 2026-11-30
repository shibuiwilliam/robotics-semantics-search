"""The data plane: query and document API through pyvespa (ADR-0014).

pyvespa (and its HTTP client) is imported when a transport is opened, never at import time, so
the default install does not need the ``vespa`` extra. pyvespa reports a 404 as a normal answer
and raises for other error statuses; every answer is therefore checked here, and anything that is
not a complete success becomes :class:`IndexUnavailableError` (one shared synchronous session,
safe to use from several threads).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any, Final, Protocol, cast

from robosearch.schemas import IndexUnavailableError

from .deploy import scrub

__all__ = ["PyvespaTransport", "VespaTransport", "checked_document", "checked_root"]

_DOCUMENT_REJECTED: Final[frozenset[int]] = frozenset({400, 413, 414})
"""Statuses of a put that concern the document sent, not the service."""
_MESSAGE_CHARS: Final[int] = 600


class VespaTransport(Protocol):
    """What the backend needs from the server. Every method is thread-safe."""

    def query(self, body: Mapping[str, object]) -> dict[str, Any]:
        """The ``root`` of a complete, error-free answer."""
        ...

    def put(
        self, namespace: str, schema: str, doc_id: str, fields: Mapping[str, object]
    ) -> str | None:
        """Write one document; ``None``, or why the server rejected this document."""
        ...

    def get(
        self, namespace: str, schema: str, doc_id: str, field_set: str | None = None
    ) -> dict[str, Any] | None:
        """The fields of a stored document, ``None`` when there is no such document."""
        ...

    def delete(self, namespace: str, schema: str, doc_id: str) -> None: ...

    def close(self) -> None: ...


def _short(value: object) -> str:
    return scrub(str(value))[:_MESSAGE_CHARS]


def checked_root(status: int, payload: object) -> dict[str, Any]:
    """The ``root`` of a query answer, or :class:`IndexUnavailableError` unless the answer is
    successful, error-free and covers every document."""
    answer: object = payload  # formatted only for an error: an answer can be large
    if status != 200 or not isinstance(payload, dict):
        raise IndexUnavailableError(f"query failed (HTTP {status}): {_short(answer)}")
    root: object = cast("dict[str, Any]", payload).get("root")
    if not isinstance(root, dict):
        raise IndexUnavailableError(f"query answer without a result: {_short(answer)}")
    result = cast("dict[str, Any]", root)
    if result.get("errors"):
        raise IndexUnavailableError(f"query failed: {_short(result['errors'])}")
    coverage: object = result.get("coverage")
    searched: object = coverage
    if not isinstance(coverage, dict) or cast("dict[str, Any]", coverage).get("full") is not True:
        raise IndexUnavailableError(
            f"the server did not search every document (coverage: {_short(searched)})"
        )
    return result


def checked_document(status: int, payload: object) -> dict[str, Any] | None:
    """The fields of a document GET; ``None`` only for a plain "no such document" answer.

    The server also answers 404 for an unknown document type, with a ``message``: that is an
    error, never an absent document.
    """
    answer: object = payload
    if isinstance(payload, dict):
        body = cast("dict[str, Any]", payload)
        if status == 200:
            fields: object = body.get("fields", {})
            if isinstance(fields, dict):
                return cast("dict[str, Any]", fields)
        elif status == 404 and "message" not in body and "id" in body:
            return None
    raise IndexUnavailableError(f"document read failed (HTTP {status}): {_short(answer)}")


def _status_of(error: BaseException) -> int | None:
    """The HTTP status behind a pyvespa error (carried by the error or by its cause)."""
    for candidate in (error, error.__cause__):
        response: object = getattr(candidate, "response", None)
        status: object = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _failure(what: str, error: Exception) -> IndexUnavailableError:
    status = _status_of(error)
    code = "no answer" if status is None else f"HTTP {status}"
    return IndexUnavailableError(f"{what} failed ({code}): {type(error).__name__}: {_short(error)}")


class PyvespaTransport:
    """:class:`VespaTransport` over ``vespa.application.Vespa``."""

    def __init__(self, url: str, *, connections: int = 8, retries: int = 3) -> None:
        try:
            module = importlib.import_module("vespa.application")
        except ImportError as exc:
            raise IndexUnavailableError(
                f"the Vespa client is not installed ({exc}); install the extra beside the "
                "local ones: uv sync --extra ml-local --extra vespa"
            ) from None
        try:
            app: Any = module.Vespa(url=url)
            session: Any = app.syncio(connections=connections, num_retries_429=retries)
            session.__enter__()
        except Exception as exc:
            raise _failure("opening the Vespa session", exc) from None
        self._session: Any = session
        self._closed = False

    def _call(self, what: str, request: Callable[[], Any]) -> tuple[int, object]:
        try:
            response: Any = request()
            return int(response.status_code), response.get_json()
        except Exception as exc:  # every failure of the client or the server
            raise _failure(what, exc) from None

    def query(self, body: Mapping[str, object]) -> dict[str, Any]:
        status, payload = self._call("query", lambda: self._session.query(body=dict(body)))
        return checked_root(status, payload)

    def put(
        self, namespace: str, schema: str, doc_id: str, fields: Mapping[str, object]
    ) -> str | None:
        try:
            response: Any = self._session.feed_data_point(
                schema=schema, data_id=doc_id, fields=dict(fields), namespace=namespace
            )
        except Exception as exc:
            if _status_of(exc) in _DOCUMENT_REJECTED:
                return _short(exc)
            raise _failure("document write", exc) from None
        if response.status_code != 200:  # a 404 is returned, not raised
            raise IndexUnavailableError(f"document write failed (HTTP {response.status_code})")
        return None

    def get(
        self, namespace: str, schema: str, doc_id: str, field_set: str | None = None
    ) -> dict[str, Any] | None:
        extra: dict[str, str] = {} if field_set is None else {"fieldSet": field_set}
        status, payload = self._call(
            "document read",
            lambda: self._session.get_data(
                schema=schema, data_id=doc_id, namespace=namespace, **extra
            ),
        )
        return checked_document(status, payload)

    def delete(self, namespace: str, schema: str, doc_id: str) -> None:
        status, payload = self._call(
            "document delete",
            lambda: self._session.delete_data(schema=schema, data_id=doc_id, namespace=namespace),
        )
        if status != 200:
            raise IndexUnavailableError(
                f"document delete failed (HTTP {status}): {_short(payload)}"
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._session.__exit__(None, None, None)
