"""Bounded, thread-safe map of served-but-not-yet-finalized queries (``Reranker.finalize`` may
never come, so its size is capped and its entries expire).

Entries are keyed by ``query_id`` and kept in creation order (the clock is monotonic), so expiry
and size-cap eviction both pop from the oldest end. Every removal returns the entry to the caller,
which flushes it OUTSIDE the lock; an entry is returned exactly once, so a finalize / eviction /
expiry / close race can never write the same impression twice.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import CandidateInputs, RankingProfile

__all__ = ["PendingMap", "PendingQuery"]


@dataclass(frozen=True, slots=True, eq=False)
class PendingQuery:
    """Everything needed to write the ``FeatureLog`` rows of one served query.

    ``candidate_ids`` / ``features`` / ``inputs`` are in SERVED order, so index ``i`` has
    ``rank_pre_postprocess = i + 1``. ``features`` is float64 ``(n, len(FEATURE_SPEC))`` in
    ``feature_names`` order (compact: no per-candidate dicts are held).
    """

    query_id: str
    profile: RankingProfile
    model_version: str | None
    timestamp: datetime
    created: float  # monotonic seconds
    candidate_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: NDArray[np.float64]  # shape: (n, n_features)
    inputs: tuple[CandidateInputs, ...]


class PendingMap:
    """Size-capped, TTL-bounded map; all methods are thread-safe and never flush anything."""

    def __init__(self, max_queries: int, ttl_sec: float) -> None:
        if max_queries < 1 or ttl_sec <= 0:
            raise ValueError("max_queries must be >= 1 and ttl_sec > 0")
        self._max = max_queries
        self._ttl = ttl_sec
        self._lock = threading.Lock()
        self._items: OrderedDict[str, PendingQuery] = OrderedDict()
        self._closed = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def add(
        self, entry: PendingQuery, now: float
    ) -> tuple[bool, PendingQuery | None, list[PendingQuery], list[PendingQuery]]:
        """Insert ``entry``; returns ``(accepted, superseded, expired, evicted)``.

        ``superseded`` is an older entry with the same ``query_id``; ``expired`` entries are older
        than the TTL; ``evicted`` ones were pushed out by the size cap (oldest first). Nothing is
        inserted (``accepted`` False) once the map is closed.
        """
        with self._lock:
            if self._closed:
                return False, None, [], []
            expired = self._pop_expired_locked(now)
            superseded = self._items.pop(entry.query_id, None)
            self._items[entry.query_id] = entry
            evicted: list[PendingQuery] = []
            while len(self._items) > self._max:
                evicted.append(self._items.popitem(last=False)[1])
            return True, superseded, expired, evicted

    def pop(self, query_id: str) -> PendingQuery | None:
        with self._lock:
            return self._items.pop(query_id, None)

    def pop_expired(self, now: float) -> list[PendingQuery]:
        with self._lock:
            return self._pop_expired_locked(now)

    def close(self) -> list[PendingQuery]:
        """Mark closed and hand back everything still pending (oldest first)."""
        with self._lock:
            self._closed = True
            out = list(self._items.values())
            self._items.clear()
            return out

    def _pop_expired_locked(self, now: float) -> list[PendingQuery]:
        out: list[PendingQuery] = []
        while self._items:
            first = next(iter(self._items.values()))
            if now - first.created < self._ttl:
                break
            out.append(self._items.popitem(last=False)[1])
        return out
