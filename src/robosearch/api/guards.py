"""Request guards of the write routes (ADR-0013 D-12).

The API has no authentication, so a route that changes something on disk (``/v1/feedback``,
``/v1/export``) refuses requests a web page in the user's browser could send:

* ``Host`` must name a loopback address or ``localhost`` (DNS rebinding: a foreign name that
  resolves to 127.0.0.1 still sends its own name) -> 403 ``forbidden_host``;
* an ``Origin`` header, when present, must be the server's own origin (cross-site posts; ``null``
  is foreign, and so is a CORS-allowed origin) -> 403 ``forbidden_origin``;
* ``Content-Type`` must be ``application/json`` (a "simple" cross-site request cannot send it
  without a preflight) -> 415 ``unsupported_media_type``.

:class:`WriteRoute` applies them BEFORE the body is read or parsed, so a refused request never
reaches validation or the sink. Rejected header values are never echoed.

These checks protect against a WEB PAGE in a browser on this machine. They are NOT access control:
they read request headers only, so any non-browser client that can reach the port and sends a
loopback ``Host`` passes them (ADR-0013 D-12 addendum, backlog B-38).

:class:`WriteRoute` also answers 422 (not FastAPI's generic 400) for a body the JSON parser cannot
digest at all (not UTF-8, absurdly deep or large numbers), so every invalid body of a write route
has one status.

:func:`is_remote_connection` serves the "feedback is off on a non-loopback bind" rule of D-12: it
looks at the server address the connection was accepted on.

The search routes are never refused: they serve every request. :func:`may_record_search` says
whether a search may also leave a record (impression, query / feature log). On a loopback connection
it may not when the ``Host`` is not loopback (DNS rebinding), when an ``Origin`` other than the
server's own is sent, or when ``Sec-Fetch-Site`` is neither ``same-origin`` nor ``none`` (a blind
cross-site ``GET`` carries no ``Origin``; ``same-site`` includes another port of this machine). A
browser that sends neither header on such a ``GET`` is not detected.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Coroutine
from typing import Any, Final, cast

from fastapi import Request
from fastapi.routing import APIRoute
from starlette.exceptions import HTTPException
from starlette.responses import Response
from starlette.types import Scope

from robosearch.api.errors import ApiError

__all__ = [
    "WriteRoute",
    "check_upload_request",
    "check_write_request",
    "is_remote_connection",
    "may_record_search",
]

_AUTHORITY: Final[re.Pattern[str]] = re.compile(
    r"(?:\[(?P<v6>[0-9A-Fa-f:.]+)\]|(?P<name>[A-Za-z0-9.-]+))(?::(?P<port>[0-9]{1,5}))?"
)
_ORIGIN: Final[re.Pattern[str]] = re.compile(r"(?P<scheme>[Hh][Tt][Tt][Pp][Ss]?)://(?P<rest>.+)")
_DEFAULT_PORTS: Final[dict[str, int]] = {"http": 80, "https": 443}
_MAX_PORT: Final[int] = 65_535
_JSON: Final[str] = "application/json"
_MULTIPART: Final[str] = "multipart/form-data"
_OWN_FETCH_SITES: Final[frozenset[str]] = frozenset({"same-origin", "none"})
"""``Sec-Fetch-Site`` values of the server's own page and of a user-typed address."""


def _address(text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """``text`` as an IP address (an IPv4-mapped IPv6 address as its IPv4 one), else ``None``."""
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _authority(value: str) -> tuple[str, int | None] | None:
    """``(host, port)`` of a ``host[:port]`` / ``[v6][:port]`` value, the host normalized
    (lower case, canonical IP form); ``None`` when it is malformed."""
    match = _AUTHORITY.fullmatch(value)
    if match is None:
        return None
    port_text = match.group("port")
    port = None if port_text is None else int(port_text)
    if port is not None and port > _MAX_PORT:
        return None
    v6 = match.group("v6")
    if v6 is None:
        return match.group("name").lower(), port
    try:
        return str(ipaddress.IPv6Address(v6)), port
    except ValueError:
        return None


def _is_loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    address = _address(host)
    return address is not None and address.is_loopback


def _forbidden_host() -> ApiError:
    return ApiError(
        403,
        "forbidden_host",
        "this route only answers requests addressed to a loopback host (localhost, 127.0.0.1, "
        "[::1])",
    )


def _forbidden_origin() -> ApiError:
    return ApiError(403, "forbidden_origin", "cross-origin requests are not accepted on this route")


def _loopback_authority(request: Request) -> tuple[str, int | None] | None:
    """``(host, port)`` of the single ``Host`` header if it names a loopback host, else ``None``."""
    hosts = request.headers.getlist("host")
    own = _authority(hosts[0]) if len(hosts) == 1 else None
    return None if own is None or not _is_loopback_host(own[0]) else own


def _origin_is_own(request: Request, own: tuple[str, int | None]) -> bool:
    """True without an ``Origin`` header, or when the single one is the server's own origin."""
    origins = request.headers.getlist("origin")
    if not origins:
        return True
    scheme = str(request.scope.get("scheme", "http")).lower()
    match = _ORIGIN.fullmatch(origins[0]) if len(origins) == 1 else None
    sent = None if match is None else _authority(match.group("rest"))
    if match is None or sent is None or match.group("scheme").lower() != scheme:
        return False
    default = _DEFAULT_PORTS.get(scheme)
    return (sent[0], sent[1] or default) == (own[0], own[1] or default)


def may_record_search(request: Request) -> bool:
    """Whether the search ``request`` may write an impression and a query / feature log.

    A connection accepted on a non-loopback address keeps its own rule
    (``AppState.feedback_sink``) and is True here. See the module docstring for the loopback rule.
    """
    if is_remote_connection(request.scope):
        return True
    own = _loopback_authority(request)
    if own is None or not _origin_is_own(request, own):
        return False
    sites = request.headers.getlist("sec-fetch-site")
    return all(site.strip().lower() in _OWN_FETCH_SITES for site in sites)


def check_write_request(request: Request) -> None:
    """Raise the typed 403 / 415 of D-12 unless ``request`` may use a write route."""
    own = _loopback_authority(request)
    if own is None:
        raise _forbidden_host()
    if not _origin_is_own(request, own):
        raise _forbidden_origin()
    types = request.headers.getlist("content-type")
    if len(types) != 1 or types[0].split(";", 1)[0].strip().lower() != _JSON:
        raise ApiError(415, "unsupported_media_type", f"the Content-Type must be {_JSON}")


def check_upload_request(request: Request) -> None:
    """Raise the typed 403 / 415 unless ``request`` may use the media-upload route.

    The same ``Host`` and ``Origin`` rule as :func:`check_write_request`; the content type must be
    ``multipart/form-data`` instead of JSON. A cross-site HTML form CAN send that type without a
    preflight, so the ``Host`` / ``Origin`` check is what keeps a foreign page from making the
    server parse (and possibly pay for) an upload. Header values are never echoed.
    """
    own = _loopback_authority(request)
    if own is None:
        raise _forbidden_host()
    if not _origin_is_own(request, own):
        raise _forbidden_origin()
    types = request.headers.getlist("content-type")
    if len(types) != 1 or types[0].split(";", 1)[0].strip().lower() != _MULTIPART:
        raise ApiError(415, "unsupported_media_type", f"the Content-Type must be {_MULTIPART}")


class WriteRoute(APIRoute):
    """An ``APIRoute`` that runs :func:`check_write_request` before anything reads the body and
    reports an unparseable body as 422 ``invalid_request``."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def guarded(request: Request) -> Response:
            check_write_request(request)
            try:
                return await handler(request)
            except HTTPException as exc:
                if exc.status_code != 400:  # FastAPI: "there was an error parsing the body"
                    raise
                raise ApiError(422, "invalid_request", "the request body cannot be parsed") from exc

        return guarded


def is_remote_connection(scope: Scope) -> bool:
    """True when the connection was accepted on a non-loopback IP address.

    A server bound to a loopback address only ever reports loopback here. A value that is not an
    IP address (a Unix socket path, an in-process test client) is not a network peer and counts as
    local; the ``Host`` guard of the write routes is independent of this.
    """
    server = cast("tuple[object, ...] | list[object] | None", scope.get("server"))
    if not server:
        return False
    address = _address(str(server[0]))
    return address is not None and not address.is_loopback
