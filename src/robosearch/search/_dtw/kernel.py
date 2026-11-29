"""Numba Subsequence DTW kernel with a per-start Sakoe-Chiba band (typed wrapper below).

Exact semantics (the tests re-implement them naively; keep this text and them in sync)

* Inputs are ALREADY scaled features: ``query (M, C)`` and ``series (N, C)`` float64.
* Cell cost: ``cost(i, j) = sum_c w_c * min(|q[i, c] - x[j, c]|, clip)`` (``w`` sums to 1 in the
  production configuration, but any non-negative weights work).
* Free start / free end: the path may begin at any series column ``s`` (it starts at cell
  ``(0, s)``) and may end at any column of the last query row (``min(D[M-1, :])``).
* Steps: ``(i-1, j-1)``, ``(i-1, j)`` and ``(i, j-1)``; every visited cell adds its cost.
* Band: with ``r = floor(band_ratio * M)`` a path that started at column ``s`` may only visit
  cells with ``|(j - s) - i| <= r``, i.e. the warping path may deviate by at most ``r`` samples
  (``band_ratio`` of the QUERY length) from ITS OWN start diagonal ``j = s + i``. The band is
  therefore a property of the (start, path) pair, not of the global ``(i, j)`` grid, and the
  search runs one banded DP per start (``O(N M (2r + 1))`` cells, with exact lower-bound
  pruning: a start is abandoned once its row minimum exceeds the best total found so far).
  A stretch of the series relative to the query beyond ``band_ratio`` cannot be aligned.
* Distance = best total path cost / ``M`` (the mean cost per query sample; extra horizontal or
  vertical steps cost extra, so heavy warping is mildly penalised).
* Ties: the smallest start, then the smallest end column; inside the backtrack a diagonal step
  is preferred over a vertical one over a horizontal one.
* ``channel_costs[c]``: ``sum over the optimal path cells of min(|dq|, clip)_c / M`` (no
  weights), so ``distance == sum_c w_c * channel_costs[c]`` up to rounding.

No match (``None``): empty query or series, non-finite values, a series shorter than ``M - r``,
a query without any variation (``max - min < min_query_range`` in every channel). A flat
series is legitimate (the scaling is absolute): it yields a finite, usually large distance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, cast

import numba
import numpy as np
from numpy.typing import NDArray

__all__ = ["DtwMatch", "band_radius", "subsequence_dtw"]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

_njit = cast("Callable[..., Callable[..., Any]]", numba.njit)  # pyright: ignore[reportUnknownMemberType]

_BAND_EPS: Final[float] = 1e-9
_MIN_QUERY_RANGE: Final[float] = 1e-9


def band_radius(m: int, band_ratio: float) -> int:
    """``floor(band_ratio * m)`` with a guard against ``0.15 * 100 = 15.000000000000002``."""
    if m < 0 or not math.isfinite(band_ratio) or band_ratio < 0.0:
        raise ValueError(f"need m >= 0 and band_ratio >= 0, got m={m}, band_ratio={band_ratio}")
    return math.floor(band_ratio * m + _BAND_EPS)


@dataclass(frozen=True, slots=True, eq=False)
class DtwMatch:
    """Best subsequence match: sample indices ``[start, end]`` (inclusive) of the series."""

    distance: float
    start: int
    end: int
    channel_costs: F64  # shape: (C,)


# --------------------------------------------------------------------------------- kernels
@_njit(cache=True, nogil=True)
def _cost_matrix(q: F64, x: F64, w: F64, clip: float) -> F64:
    m, n, c = q.shape[0], x.shape[0], q.shape[1]
    out = np.empty((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for k in range(c):
                d = abs(q[i, k] - x[j, k])
                if d > clip:
                    d = clip
                acc += w[k] * d
            out[i, j] = acc
    return out


@_njit(cache=True, nogil=True)
def _fill_band(cost: F64, s: int, r: int, d: F64, limit: float) -> bool:
    """Banded DP of the paths starting at ``(0, s)``; ``d[i, b]`` is the cell ``j = s + i + b - r``.

    Returns False when the row minimum exceeded ``limit`` (the start cannot beat the best).
    """
    m, n = cost.shape
    width = 2 * r + 1
    inf = np.inf
    for b in range(width):
        d[0, b] = inf
    acc = 0.0
    for b in range(r, width):
        j = s + b - r
        if j >= n:
            break
        acc += cost[0, j]
        d[0, b] = acc
    for i in range(1, m):
        row_min = inf
        for b in range(width):
            j = s + i + b - r
            if j < 0 or j >= n:
                d[i, b] = inf
                continue
            best = d[i - 1, b]  # diagonal (i-1, j-1)
            if b + 1 < width and d[i - 1, b + 1] < best:  # vertical (i-1, j)
                best = d[i - 1, b + 1]
            if b > 0 and d[i, b - 1] < best:  # horizontal (i, j-1)
                best = d[i, b - 1]
            v = cost[i, j] + best
            d[i, b] = v
            if v < row_min:
                row_min = v
        if row_min > limit:
            return False
    return True


@_njit(cache=True, nogil=True)
def _search(cost: F64, r: int) -> tuple[float, int, int, F64]:
    """Best ``(total cost, start, end column, band matrix of that start)`` over all starts."""
    m, n = cost.shape
    width = 2 * r + 1
    scratch = np.empty((m, width), dtype=np.float64)
    best_d = np.empty((m, width), dtype=np.float64)
    best = np.inf
    best_s = -1
    best_e = -1
    last_start = n - m + r
    if last_start > n - 1:
        last_start = n - 1
    for s in range(last_start + 1):
        if not _fill_band(cost, s, r, scratch, best):
            continue
        for b in range(width):
            j = s + m - 1 + b - r
            if j < 0 or j >= n:
                continue
            v = scratch[m - 1, b]
            if v < best:
                best = v
                best_s = s
                best_e = j
                best_d[:, :] = scratch
    return best, best_s, best_e, best_d


@_njit(cache=True, nogil=True)
def _backtrack(d: F64, q: F64, x: F64, clip: float, s: int, e: int, r: int) -> F64:
    """Per-channel clipped cost summed over the optimal path (diagonal > vertical > horizontal)."""
    m, c = q.shape[0], q.shape[1]
    width = 2 * r + 1
    out = np.zeros(c, dtype=np.float64)
    i = m - 1
    j = e
    b = e - (s + m - 1) + r
    while True:
        for k in range(c):
            dk = abs(q[i, k] - x[j, k])
            if dk > clip:
                dk = clip
            out[k] += dk
        if i == 0:
            if j == s:
                break
            j -= 1  # horizontal inside row 0
            b -= 1
            continue
        diag = d[i - 1, b]
        vert = d[i - 1, b + 1] if b + 1 < width else np.inf
        horiz = d[i, b - 1] if b > 0 else np.inf
        if diag <= vert and diag <= horiz:
            i -= 1
            j -= 1
        elif vert <= horiz:
            i -= 1
            b += 1
        else:
            j -= 1
            b -= 1
    return out


# ---------------------------------------------------------------------------------- wrapper
def subsequence_dtw(
    query: F64,
    series: F64,
    *,
    band_ratio: float,
    weights: F64,
    cost_clip: float,
    min_query_range: float = _MIN_QUERY_RANGE,
) -> DtwMatch | None:
    """Best subsequence match of ``query`` inside ``series`` (module docstring: exact semantics).

    Raises ``ValueError`` for programming errors (shape mismatch, bad weights, band or clip);
    degenerate DATA yields ``None``.
    """
    if not math.isfinite(cost_clip) or cost_clip <= 0.0:
        raise ValueError(f"cost_clip must be finite and > 0, got {cost_clip}")
    if query.ndim != 2 or series.ndim != 2:
        raise ValueError(f"query and series must be 2-D, got {query.shape} and {series.shape}")
    if query.shape[1] != series.shape[1]:
        raise ValueError(f"channel mismatch: query {query.shape[1]} vs series {series.shape[1]}")
    w = np.ascontiguousarray(weights, dtype=np.float64)
    if w.shape != (query.shape[1],) or not bool(np.isfinite(w).all()) or bool((w < 0.0).any()):
        raise ValueError(f"weights must be {query.shape[1]} finite non-negative values")
    m, n = query.shape[0], series.shape[0]
    r = band_radius(m, band_ratio)
    if m == 0 or n == 0 or query.shape[1] == 0 or n < m - r:
        return None
    q = np.ascontiguousarray(query, dtype=np.float64)
    x = np.ascontiguousarray(series, dtype=np.float64)
    if not (bool(np.isfinite(q).all()) and bool(np.isfinite(x).all())):
        return None
    if float((q.max(axis=0) - q.min(axis=0)).max()) < min_query_range:
        return None
    cost = cast("F64", _cost_matrix(q, x, w, float(cost_clip)))
    best, start, end, band = cast("tuple[float, int, int, F64]", _search(cost, r))
    if start < 0 or not math.isfinite(best):
        return None
    channel_costs = cast("F64", _backtrack(band, q, x, float(cost_clip), start, end, r)) / m
    return DtwMatch(distance=best / m, start=int(start), end=int(end), channel_costs=channel_costs)
