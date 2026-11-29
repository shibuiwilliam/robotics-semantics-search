"""Append-only growable NumPy arrays whose prefix views are immutable snapshots.

The local backend publishes immutable snapshots (ADR-0002 decision 6). A snapshot holds, for every
column, a read-only view ``data[:n]`` of the array that was current at publish time. The single
writer only ever writes at positions ``>= n`` of the current array and, when it must grow, copies
into a NEW array (the old one stays alive through the views that reference it). Rows below a
published watermark are therefore never mutated, so readers need no lock.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray


class GrowArray[S: np.generic]:
    """A 1-D (or ``(n, *tail)``) append-only array with amortised O(1) appends."""

    def __init__(self, dtype: type[S], tail: tuple[int, ...] = (), capacity: int = 1024) -> None:
        self._dtype = np.dtype(dtype)
        self._tail = tail
        self._data: NDArray[S] = self._empty(max(capacity, 1))
        self.size = 0

    def _empty(self, capacity: int) -> NDArray[S]:
        return cast("NDArray[S]", np.zeros((capacity, *self._tail), dtype=self._dtype))

    @property
    def data(self) -> NDArray[S]:
        """The CURRENT backing array (capacity rows); the writer may mutate positions >= a
        published watermark, never below."""
        return self._data

    def extend(self, values: NDArray[S]) -> None:
        m = int(values.shape[0])
        if m == 0:
            return
        need = self.size + m
        if need > self._data.shape[0]:
            grown = self._empty(max(need, 2 * int(self._data.shape[0])))
            grown[: self.size] = self._data[: self.size]
            self._data = grown
        self._data[self.size : need] = values
        self.size = need

    def reserve_prefix(self, n: int, headroom: float = 1.25) -> NDArray[S]:
        """Size an EMPTY array to ``n`` rows (plus ``headroom`` spare capacity) and return the
        writable ``(n, ...)`` prefix to fill in place: no second copy of a bulk load."""
        assert self.size == 0
        self._data = self._empty(max(int(n * headroom), n, 1))
        self.size = n
        return self._data[:n]

    def view(self, n: int | None = None) -> NDArray[S]:
        """Read-only view of the first ``n`` rows (all rows by default)."""
        rows = self.size if n is None else n
        v = self._data[:rows]
        v.flags.writeable = False
        return v


def readonly[S: np.generic](array: NDArray[S]) -> NDArray[S]:
    """Mark ``array`` read-only (in place) and return it."""
    array.flags.writeable = False
    return array
