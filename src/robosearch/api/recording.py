"""Whether the search being served on this thread may leave a record (ADR-0013 D-12).

The search routes serve every request, but a request that a foreign web page could have sent
(``api.guards.may_record_search``) must write nothing: no impression and no query / feature log.
The impression is the route's own call; the feature log is written inside the reranker, which the
route does not call, so the decision travels as a context variable. The routes set it around the
orchestrator call, and the feature logger of the default wiring (``api.serving``) reads it when the
reranker hands it a query record, on the same thread.

Nothing but the standard library is imported.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final

__all__ = ["recording", "recording_allowed"]

_ALLOWED: Final[ContextVar[bool]] = ContextVar("robosearch_search_may_record", default=True)


@contextmanager
def recording(allowed: bool) -> Generator[None]:
    """Serve the enclosed search with recording on (``allowed``) or off."""
    token = _ALLOWED.set(allowed)
    try:
        yield
    finally:
        _ALLOWED.reset(token)


def recording_allowed() -> bool:
    """False inside ``recording(False)``; True otherwise (also on threads that never set it)."""
    return _ALLOWED.get()
