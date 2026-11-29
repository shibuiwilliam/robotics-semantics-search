"""Bounded LRU of whole-episode ``canonical_50hz`` arrays (data only, never open handles)."""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = ["EpisodeSeries", "SeriesCache"]


@dataclass(frozen=True, slots=True, eq=False)
class EpisodeSeries:
    """Stored 50 Hz time labels and canonical rows of one episode (both read-only)."""

    labels: NDArray[np.float64]  # shape: (n,) seconds, strictly increasing
    canonical: NDArray[np.float32]  # shape: (n, 16)
    span: tuple[float, float]  # label span [lo, hi) of the WHOLE episode (labels may be a window)

    def __post_init__(self) -> None:
        self.labels.flags.writeable = False
        self.canonical.flags.writeable = False

    @property
    def nbytes(self) -> int:
        return int(self.labels.nbytes + self.canonical.nbytes)


class SeriesCache:
    """Thread-safe LRU bounded by bytes; ``max_bytes == 0`` stores nothing."""

    def __init__(self, max_bytes: int) -> None:
        self._max = max(0, int(max_bytes))
        self._items: OrderedDict[str, EpisodeSeries] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self._max > 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._bytes

    def get(self, uri: str) -> EpisodeSeries | None:
        with self._lock:
            item = self._items.get(uri)
            if item is not None:
                self._items.move_to_end(uri)
            return item

    def put(self, uri: str, item: EpisodeSeries) -> None:
        if item.nbytes > self._max:
            return
        with self._lock:
            old = self._items.pop(uri, None)
            if old is not None:
                self._bytes -= old.nbytes
            self._items[uri] = item
            self._bytes += item.nbytes
            while self._bytes > self._max and self._items:
                _, evicted = self._items.popitem(last=False)
                self._bytes -= evicted.nbytes

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._bytes = 0
