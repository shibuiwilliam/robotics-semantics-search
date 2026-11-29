"""Query/series preparation (channel selection, scaling), window planning and the xcorr peak."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS
from robosearch.search._dtw.config import DtwConfig

__all__ = [
    "PreparedQuery",
    "candidate_window",
    "fit_window",
    "prepare_query",
    "series_features",
    "xcorr_peak",
]

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

_NORM = "ee_lin_vel_norm"
_COLUMN = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
_EPS = 1e-12


def _channel_matrix(raw: NDArray[np.floating], names: tuple[str, ...]) -> F64:
    """Selected (and derived) channels of ``raw (N, C_CANON)`` as float64 ``(N, len(names))``."""
    cols: list[F64] = []
    for name in names:
        if name == _NORM:
            vel = np.asarray(raw[:, 0:3], dtype=np.float64)
            cols.append(np.sqrt(np.einsum("ij,ij->i", vel, vel)))
        else:
            cols.append(np.asarray(raw[:, _COLUMN[name]], dtype=np.float64))
    return np.stack(cols, axis=1) if cols else np.zeros((raw.shape[0], 0))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedQuery:
    """The query side of one DTW batch (built once per query)."""

    features: F64  # shape: (M, C) scaled
    weights: F64  # shape: (C,) sums to 1
    channels: tuple[str, ...]  # the active channels, column order of ``features``
    unmeasured: tuple[str, ...]  # configured channels dropped as inactive (query ~0 everywhere)
    force: F64 | None  # shape: (M,) raw xcorr channel of the query (None when not supplied)
    duration_sec: float

    @property
    def n_samples(self) -> int:
        return int(self.features.shape[0])


def prepare_query(wave: NDArray[np.floating] | None, cfg: DtwConfig) -> PreparedQuery | None:
    """Select, scale and weight the query waveform; ``None`` when it cannot be matched.

    A channel is dropped when the query is ~0 everywhere in it (the caller did not supply it, see
    ``query.inactive_level_scaled``) and listed in ``unmeasured``; the remaining weights are
    renormalised to sum to 1. The xcorr force trace is ``None`` when its channel is one of the
    unmeasured ones (a near-zero trace would otherwise correlate noise). A query
    that is too short or too long, non-finite, or flat in every active channel has no match.
    """
    if wave is None or wave.ndim != 2 or wave.shape[1] != C_CANON:
        return None
    m = int(wave.shape[0])
    if m < cfg.query.min_len_samples or m > cfg.max_query_samples:
        return None
    if not bool(np.isfinite(wave).all()):
        return None
    names = cfg.channel_names
    scales = np.array([cfg.channels[n].scale for n in names], dtype=np.float64)
    scaled = _channel_matrix(wave, names) / scales
    level = np.abs(scaled).max(axis=0)
    active = level >= cfg.query.inactive_level_scaled
    if not bool(active.any()):
        return None
    feats = np.ascontiguousarray(scaled[:, active])
    spans = feats.max(axis=0) - feats.min(axis=0)
    if float(spans.max()) < max(cfg.query.min_range_scaled, _EPS):
        return None
    chosen = tuple(n for n, a in zip(names, active, strict=True) if a)
    dropped = tuple(n for n, a in zip(names, active, strict=True) if not a)
    weights = np.array([cfg.channels[n].weight for n in chosen], dtype=np.float64)
    weights /= weights.sum()
    xcol = _COLUMN[cfg.xcorr.channel]
    force = np.asarray(wave[:, xcol], dtype=np.float64)
    measured = float(np.abs(force).max()) > 0.0 and cfg.xcorr.channel not in dropped
    return PreparedQuery(
        features=feats,
        weights=weights,
        channels=chosen,
        unmeasured=dropped,
        force=force if measured else None,
        duration_sec=m / cfg.sample_rate_hz,
    )


def series_features(raw: NDArray[np.floating], cfg: DtwConfig, channels: tuple[str, ...]) -> F64:
    """Scaled features ``(N, len(channels))`` of a ``canonical_50hz`` slice (same scales)."""
    scales = np.array([cfg.channels[n].scale for n in channels], dtype=np.float64)
    return np.ascontiguousarray(_channel_matrix(raw, channels) / scales)


def candidate_window(
    start_sec: float, end_sec: float, query_duration_sec: float, cfg: DtwConfig
) -> tuple[float, float]:
    """Seconds-from-episode-start window ``[t0, t1)`` searched for one candidate segment.

    The segment interval plus ``pad_sec`` on both sides, extended symmetrically to at least
    ``min_query_ratio * query duration`` and capped at ``max_window_sec`` (centred on the
    padded segment; a segment shorter than the cap is therefore never cut). This is the DESIRED
    window: it knows nothing about the episode, :func:`fit_window` moves it into the episode.
    """
    win = cfg.window
    t0 = start_sec - win.pad_sec
    t1 = end_sec + win.pad_sec
    need = win.min_query_ratio * query_duration_sec
    if t1 - t0 < need:
        grow = 0.5 * (need - (t1 - t0))
        t0, t1 = t0 - grow, t1 + grow
    if t1 - t0 > win.max_window_sec:
        mid = 0.5 * (t0 + t1)
        t0, t1 = mid - 0.5 * win.max_window_sec, mid + 0.5 * win.max_window_sec
    return t0, t1


def fit_window(t0: float, t1: float, lo: float, hi: float) -> tuple[float, float] | None:
    """Move the desired window ``[t0, t1)`` into the episode span ``[lo, hi)``.

    A window that sticks out is SHIFTED (not clipped): its length becomes
    ``min(t1 - t0, hi - lo)``, so a query longer than the segment still gets room to match when
    the segment sits at the start or the end of the episode. ``None`` when the desired window
    does not overlap the episode at all (a candidate beyond the episode has nothing to search).
    """
    if not (math.isfinite(t0) and math.isfinite(t1) and hi > lo) or t1 <= t0:
        return None
    if t1 <= lo or t0 >= hi:
        return None
    length = min(t1 - t0, hi - lo)
    if t0 < lo:
        t0, t1 = lo, lo + length
    elif t1 > hi:
        t0, t1 = hi - length, hi
    return t0, t1


def xcorr_peak(query: F64, window: F64, max_lag: int) -> float | None:
    """Peak normalized cross-correlation of two force traces over lags ``|k| <= max_lag``.

    ``window`` (the raw matched samples) is linearly resampled to ``len(query)`` points, both
    are z-normalised with their population std, and ``c[k] = sum_i q_z[i] * x_z[i + k] / M`` is
    evaluated with zero padding for ``|k| <= max_lag`` (samples). By Cauchy-Schwarz ``|c| <= 1``;
    the peak is ``max_k c[k]`` (``c[0]`` is the plain Pearson correlation). ``None`` when either
    trace has zero variance, is shorter than 2 samples or is not finite (correlation undefined).
    """
    m = int(query.shape[0])
    k = int(window.shape[0])
    if m < 2 or k < 2:
        return None
    if not (bool(np.isfinite(query).all()) and bool(np.isfinite(window).all())):
        return None
    xr = np.interp(np.linspace(0.0, k - 1.0, m), np.arange(k, dtype=np.float64), window)
    qs, xs = float(query.std()), float(xr.std())
    if qs < _EPS or xs < _EPS or not (math.isfinite(qs) and math.isfinite(xs)):
        return None
    qz = (query - query.mean()) / qs
    xz = (xr - xr.mean()) / xs
    lag = max(0, min(int(max_lag), m - 1))
    full = np.correlate(xz, qz, mode="full") / m  # index m - 1 is lag 0
    peak = float(full[m - 1 - lag : m + lag].max())
    return float(min(1.0, max(-1.0, peak)))
