"""Event-token matrix and the minimum-total-gap phrase DP (ADR-0002 decision 3, addendum A1/A2).

``tantivy`` slop is a TOTAL budget in which a transposition costs 2, so it is not order-preserving
(measured in ADR-0002). Event order is therefore matched here: every segment's
``event_sequence_tokens`` is a row of ``uint8`` codes (``0`` = padding) in a matrix whose width is
the longest token sequence seen so far; a vectorised DP finds, per candidate row, the minimum total
number of intervening tokens over all valid matches.

Semantics (per ``EventQuery``): positions are distinct; sorted by position, every ADJACENT pair
obeys ``gap <= max_gap`` where ``gap`` is the number of tokens strictly between them;
``ordered=True`` additionally requires the positions to increase in query order;
``ordered=False`` accepts any permutation. Score = ``1 / (1 + minimum total gap)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import PhysicsEventType

U8Array = NDArray[np.uint8]
I32Array = NDArray[np.int32]
BoolArray = NDArray[np.bool_]

EVENT_CODE: Final[dict[str, int]] = {t.value: i + 1 for i, t in enumerate(PhysicsEventType)}
"""Token -> code (1-based; 0 is padding). The code table follows the ``PhysicsEventType`` enum
order, which is part of the index schema version."""
EVENT_NAMES: Final[tuple[str, ...]] = tuple(t.value for t in PhysicsEventType)

_INF: Final[int] = 30_000


def encode_events(tokens: str) -> list[int]:
    """Codes of a single-space separated ``event_sequence_tokens`` string."""
    return [EVENT_CODE[t] for t in tokens.split()]


def decode_events(codes: Sequence[int]) -> str:
    return " ".join(EVENT_NAMES[c - 1] for c in codes)


class EventMatrix:
    """Writer-owned growable ``(rows, width)`` matrix of event codes."""

    def __init__(self, width: int = 1, capacity: int = 1024) -> None:
        self._width = max(width, 1)
        self._data: U8Array = np.zeros((max(capacity, 1), self._width), dtype=np.uint8)
        self.size = 0

    @property
    def width(self) -> int:
        return self._width

    def append(self, rows: Sequence[Sequence[int]]) -> None:
        m = len(rows)
        if m == 0:
            return
        need_w = max((len(r) for r in rows), default=0)
        need = self.size + m
        cap = int(self._data.shape[0])
        if need_w > self._width or need > cap:
            new_w = max(self._width, need_w)
            new_cap = max(cap, need) if need <= cap else max(need, 2 * cap)
            grown = np.zeros((new_cap, new_w), dtype=np.uint8)
            grown[: self.size, : self._width] = self._data[: self.size]
            self._data, self._width = grown, new_w
        block = np.zeros((m, self._width), dtype=np.uint8)
        for i, r in enumerate(rows):
            if r:
                block[i, : len(r)] = r
        self._data[self.size : need] = block
        self.size = need

    def load(self, matrix: U8Array) -> None:
        """Bulk-load persisted rows (only into an empty matrix)."""
        assert self.size == 0
        n, w = int(matrix.shape[0]), int(matrix.shape[1])
        self._width = max(w, 1)
        self._data = np.zeros((max(n, 1024), self._width), dtype=np.uint8)
        self._data[:n, :w] = matrix
        self.size = n

    def view(self, n: int) -> U8Array:
        v = self._data[:n]
        v.flags.writeable = False
        return v


# ----------------------------------------------------------------------------------------- DP
def _shift_min(prev: I32Array, max_gap: int) -> I32Array:
    """``new[:, p'] = min over p < p', p' - p - 1 <= max_gap of prev[:, p] + (p' - p - 1)``."""
    width = int(prev.shape[1])
    new = np.full(prev.shape, _INF, dtype=np.int32)
    for g in range(0, min(max_gap, width - 2) + 1):
        np.minimum(new[:, g + 1 :], prev[:, : width - g - 1] + g, out=new[:, g + 1 :])
    np.minimum(new, _INF, out=new)
    return new


def ordered_min_gap(rows: U8Array, query: Sequence[int], max_gap: int) -> I32Array:
    """Minimum total gap of an in-order match of ``query`` per row (``>= _INF`` = no match)."""
    best = np.where(rows == query[0], 0, _INF).astype(np.int32)
    for code in query[1:]:
        best = np.where(rows == code, _shift_min(best, max_gap), _INF).astype(np.int32)
    return best.min(axis=1).astype(np.int32)


def unordered_min_gap(rows: U8Array, query: Sequence[int], max_gap: int) -> I32Array:
    """Minimum total gap over every permutation of ``query`` (subset DP, ``2^m`` states)."""
    m = len(query)
    full = (1 << m) - 1
    dp: list[I32Array | None] = [None] * (full + 1)
    for j, code in enumerate(query):
        dp[1 << j] = np.where(rows == code, 0, _INF).astype(np.int32)
    for mask in range(1, full):
        cur = dp[mask]
        if cur is None:
            continue
        shifted = _shift_min(cur, max_gap)
        for j, code in enumerate(query):
            if mask & (1 << j):
                continue
            nxt = np.where(rows == code, shifted, _INF).astype(np.int32)
            target = mask | (1 << j)
            existing = dp[target]
            dp[target] = nxt if existing is None else np.minimum(existing, nxt)
    final = dp[full]
    assert final is not None
    return final.min(axis=1).astype(np.int32)


def event_scores(
    rows: U8Array,
    query: Sequence[int],
    max_gap: int,
    *,
    ordered: bool,
    max_unordered_tokens: int,
) -> tuple[BoolArray, NDArray[np.float64]]:
    """For every row: whether it matches and ``1 / (1 + minimum total gap)`` (0.0 if not).

    ``rows`` is ``(c, width)``. Rows lacking any query token (with multiplicity) are discarded
    cheaply before the DP.
    """
    c = int(rows.shape[0])
    if c == 0:
        return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.float64)
    if not ordered and len(query) > max_unordered_tokens:
        raise ValueError(
            f"an unordered event query supports at most {max_unordered_tokens} tokens, "
            f"got {len(query)}"
        )
    possible = np.ones(c, dtype=np.bool_)
    for code in set(query):
        need = sum(1 for q in query if q == code)
        possible &= (rows == code).sum(axis=1) >= need
    matched = np.zeros(c, dtype=np.bool_)
    scores = np.zeros(c, dtype=np.float64)
    idx = np.flatnonzero(possible)
    if idx.shape[0] == 0:
        return matched, scores
    sub = rows[idx]
    if len(query) == 1:
        gaps = np.zeros(int(sub.shape[0]), dtype=np.int32)
    elif ordered:
        gaps = ordered_min_gap(sub, query, max_gap)
    else:
        gaps = unordered_min_gap(sub, query, max_gap)
    ok = gaps < _INF
    matched[idx[ok]] = True
    scores[idx[ok]] = 1.0 / (1.0 + gaps[ok].astype(np.float64))
    return matched, scores
