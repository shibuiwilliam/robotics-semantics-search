"""Pure statistics of the E1 experiment (ADR-0023 addendum A-21, frozen before the run).

* unit = the pair; primary test = exact two-sided McNemar on the discordant counts ``b`` (arm T
  succeeds, arm N fails) and ``c`` (the reverse), ``alpha = 0.05``;
* interval = **percentile bootstrap over pairs**, 2,000 resamples, generator
  ``np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(7, 101)))`` for the primary
  ``Delta``; every other bootstrapped quantity appends one index to the spawn key, so no two
  quantities share a stream (invariant 9);
* Wilson intervals come from ``schemas.er.wilson_lower`` (the upper bound is ``1 - lower`` of the
  complement).

No function raises on an empty sample: an undefined quantity is ``None`` (never ``nan``), so a
report built from a partial run is still well-formed. Deterministic; no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.er import WILSON_Z_95, wilson_lower

__all__ = [
    "Interval",
    "PairedTable",
    "bootstrap_cost_per_success",
    "bootstrap_mean_difference",
    "mcnemar_exact",
    "paired_table",
    "rng_for",
    "wilson_interval",
]

Interval = tuple[float, float]
"""``(low, high)`` of an interval; both finite."""


@dataclass(frozen=True, slots=True)
class PairedTable:
    """Paired binary outcomes of two arms ``x`` and ``y`` over the same units.

    ``b`` = ``x`` succeeds and ``y`` fails, ``c`` = ``x`` fails and ``y`` succeeds (the discordant
    cells), ``both`` and ``neither`` the concordant ones.
    """

    both: int
    b: int
    c: int
    neither: int

    @property
    def n(self) -> int:
        return self.both + self.b + self.c + self.neither

    @property
    def discordant(self) -> int:
        return self.b + self.c

    def p_value(self) -> float:
        return mcnemar_exact(self.b, self.c)


def paired_table(x: Sequence[bool], y: Sequence[bool]) -> PairedTable:
    """The 2 x 2 table of two equally long outcome sequences (``ValueError`` if lengths differ)."""
    if len(x) != len(y):
        raise ValueError(f"paired sequences differ in length: {len(x)} and {len(y)}")
    both = sum(1 for a, b in zip(x, y, strict=True) if a and b)
    only_x = sum(1 for a, b in zip(x, y, strict=True) if a and not b)
    only_y = sum(1 for a, b in zip(x, y, strict=True) if b and not a)
    return PairedTable(both=both, b=only_x, c=only_y, neither=len(x) - both - only_x - only_y)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: the binomial test of ``min(b, c)`` out of ``b + c`` at 1/2.

    ``p = min(1, 2 * P(X <= min(b, c)))`` with ``X ~ Binomial(b + c, 1/2)``, computed in exact
    integer arithmetic. No discordant pair gives ``p = 1.0``. ``ValueError`` for a negative count.
    """
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(Fraction(1), Fraction(2 * tail, 2**n)))


def wilson_interval(successes: int, n: int, z: float = WILSON_Z_95) -> Interval:
    """Wilson score interval; ``n == 0`` gives ``(0.0, 1.0)`` (no evidence)."""
    lower = wilson_lower(successes, n, z)
    upper = 1.0 - wilson_lower(n - successes, n, z) if n > 0 else 1.0
    return (lower, min(1.0, max(lower, upper)))


def rng_for(seed: int, spawn_key: Sequence[int]) -> np.random.Generator:
    """``np.random.default_rng(np.random.SeedSequence(seed, spawn_key=spawn_key))``."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(spawn_key)))


def _percentiles(values: NDArray[np.float64], alpha: float) -> Interval | None:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(low), float(high))


def bootstrap_mean_difference(
    x: Sequence[float],
    y: Sequence[float],
    *,
    resamples: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> Interval | None:
    """Percentile interval of ``mean(x) - mean(y)`` resampling the PAIRS ``(x_i, y_i)``.

    ``None`` for no pairs. The generator is consumed in a fixed way (one ``(resamples, n)`` index
    draw), so the same seed gives the same interval.
    """
    if len(x) != len(y):
        raise ValueError(f"paired sequences differ in length: {len(x)} and {len(y)}")
    n = len(x)
    if n == 0 or resamples <= 0:
        return None
    xs = np.asarray(x, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    picks = rng.integers(0, n, size=(resamples, n))
    deltas: NDArray[np.float64] = (xs[picks] - ys[picks]).mean(axis=1)
    return _percentiles(deltas, alpha)


def bootstrap_cost_per_success(
    usd: Sequence[float],
    success: Sequence[bool],
    *,
    resamples: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> Interval | None:
    """Percentile interval of ``sum(usd) / sum(success)`` resampling episodes.

    A resample without a success has no ratio and is left out; ``None`` when no resample has one
    (or no episodes).
    """
    if len(usd) != len(success):
        raise ValueError(f"sequences differ in length: {len(usd)} and {len(success)}")
    n = len(usd)
    if n == 0 or resamples <= 0:
        return None
    cost = np.asarray(usd, dtype=np.float64)
    wins = np.asarray(success, dtype=np.float64)
    picks = rng.integers(0, n, size=(resamples, n))
    total_cost = cost[picks].sum(axis=1)
    total_wins = wins[picks].sum(axis=1)
    ratio = np.full(resamples, np.nan, dtype=np.float64)
    np.divide(total_cost, total_wins, out=ratio, where=total_wins > 0)
    return _percentiles(ratio, alpha)
