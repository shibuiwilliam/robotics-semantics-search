"""Vectorized building blocks of the physics-event detector (private to ``pipeline``).

All functions work on whole arrays; the only per-sample loop is the numba hysteresis kernel
(``@numba.njit(cache=True)``, CLAUDE.md 9.1). Time bookkeeping is done in seconds on the stored
``time`` axis (invariant 2): a run is the half-open sample range ``[start, stop)`` and its time
interval is ``[t_ext[start], t_ext[stop])`` with ``t_ext = [time, time[-1] + dt]`` (the censored
end of a run that lasts to the last sample is one median step after it).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final, cast

import numba
import numpy as np
from numpy.typing import NDArray

__all__ = [
    "DURATION_TOL_FRACTION",
    "RunSet",
    "TimeAxis",
    "hysteresis_mask",
    "merge_and_filter",
    "runs_of",
]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

DURATION_TOL_FRACTION: Final[float] = 0.25
"""Float tolerance of duration / gap comparisons, as a fraction of the median step.

Stored times are multiples of the timestep up to rounding (e.g. ``50 * 0.002 = 0.1 - 1e-17``);
without a tolerance a run of exactly ``min_duration_sec`` would randomly be dropped.
"""

_njit = cast("Callable[..., Callable[..., Any]]", numba.njit)  # pyright: ignore[reportUnknownMemberType]


@_njit(cache=True, nogil=True)
def _hysteresis_kernel(x: F64, enter: float, leave: float) -> NDArray[np.bool_]:
    """State after each sample: ``on`` from ``x >= enter`` until ``x < leave`` (initially off)."""
    n = x.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    on = False
    for i in range(n):
        v = x[i]
        if on:
            if v < leave:
                on = False
        elif v >= enter:
            on = True
        out[i] = on
    return out


def hysteresis_mask(x: F64, enter: float, leave: float) -> NDArray[np.bool_]:
    """Schmitt-trigger mask of a finite 1-D signal; requires ``leave <= enter``."""
    if leave > enter:
        raise ValueError(f"hysteresis needs leave <= enter, got leave={leave} > enter={enter}")
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D signal, got shape {x.shape}")
    return cast("NDArray[np.bool_]", _hysteresis_kernel(np.ascontiguousarray(x), enter, leave))


@dataclass(frozen=True)
class TimeAxis:
    """The episode time axis: ``time`` relative to the first sample plus the censored end."""

    time: F64  # shape: (T,), seconds since the first sample, strictly increasing
    t_ext: F64  # shape: (T + 1,), ``time`` plus one median step
    dt: F64  # shape: (T,), hold interval of every sample (``diff(t_ext)``)
    step_sec: float  # median step
    tol_sec: float  # duration / gap comparison tolerance

    @classmethod
    def from_time(cls, time: F64) -> TimeAxis:
        """Build from a stored ``time`` array with at least two samples."""
        if time.ndim != 1 or time.shape[0] < 2:
            raise ValueError("a time axis needs a 1-D array with at least 2 samples")
        rel = np.asarray(time - time[0], dtype=np.float64)
        step = float(np.median(np.diff(rel)))
        t_ext = np.concatenate((rel, rel[-1:] + step))
        return cls(
            time=rel,
            t_ext=t_ext,
            dt=np.diff(t_ext),
            step_sec=step,
            tol_sec=DURATION_TOL_FRACTION * step,
        )

    @property
    def n(self) -> int:
        return int(self.time.shape[0])


@dataclass(frozen=True)
class RunSet:
    """Half-open sample runs ``[starts[i], stops[i])`` (``stops == T`` means still open)."""

    starts: I64
    stops: I64

    @property
    def size(self) -> int:
        return int(self.starts.shape[0])


def runs_of(mask: NDArray[np.bool_]) -> RunSet:
    """Maximal runs of ``True`` in a 1-D mask (vectorized)."""
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    return RunSet(
        np.flatnonzero(edges == 1).astype(np.int64), np.flatnonzero(edges == -1).astype(np.int64)
    )


def merge_and_filter(
    runs: RunSet, axis: TimeAxis, *, merge_gap_sec: float, min_duration_sec: float
) -> RunSet:
    """Merge runs closer than ``merge_gap_sec`` (inclusive); drop merged runs that are too short."""
    starts, stops = runs.starts, runs.stops
    if starts.size == 0:
        return runs
    if starts.size > 1:
        gap = axis.t_ext[starts[1:]] - axis.t_ext[stops[:-1]]
        split = gap > merge_gap_sec + axis.tol_sec
        starts = starts[np.concatenate(([True], split))]
        stops = stops[np.concatenate((split, [True]))]
    duration = axis.t_ext[stops] - axis.t_ext[starts]
    keep = duration + axis.tol_sec >= min_duration_sec
    return RunSet(starts[keep], stops[keep])
