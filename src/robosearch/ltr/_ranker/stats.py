"""Thread-safe counters of the LTR reranker (a snapshot is a frozen ``RankerStats``)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, fields

__all__ = ["Counters", "RankerStats"]


@dataclass(frozen=True, slots=True)
class RankerStats:
    """Counts since construction (queries, not rows, unless stated).

    ``model_queries`` + ``rrf_queries`` = ``queries``. ``rrf_queries`` includes the model-error
    fallbacks (``model_fallbacks``) and the feature-failure fallbacks (``feature_errors``, served
    but NOT logged). Every logged query ends exactly one way: ``finalized``,
    ``flushed_on_expiry``, ``flushed_on_cap``, ``flushed_on_close`` or ``superseded`` (reranked
    again under the same query id). ``log_dropped`` counts logger calls that returned False (queue
    full / closed), ``log_errors`` exceptions caught on the logging path, ``finalize_unknown``
    finalize calls with no pending entry (second call, late call after expiry, no such query).
    ``models_refused`` counts MODELS, once each at construction: those whose recorded lexical
    scorer does not allow them on the serving backend (their queries are ordinary ``rrf_queries``).
    """

    queries: int = 0
    model_queries: int = 0
    rrf_queries: int = 0
    model_fallbacks: int = 0
    feature_errors: int = 0
    finalized: int = 0
    finalize_unknown: int = 0
    flushed_on_expiry: int = 0
    flushed_on_cap: int = 0
    flushed_on_close: int = 0
    superseded: int = 0
    log_dropped: int = 0
    log_errors: int = 0
    late_after_close: int = 0
    models_refused: int = 0


_NAMES = frozenset(f.name for f in fields(RankerStats))


class Counters:
    """Mutable counters guarded by one lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, int] = {name: 0 for name in _NAMES}

    def bump(self, name: str, n: int = 1) -> None:
        if name not in _NAMES:
            raise KeyError(name)
        with self._lock:
            self._values[name] += n

    def snapshot(self) -> RankerStats:
        with self._lock:
            return RankerStats(**self._values)
