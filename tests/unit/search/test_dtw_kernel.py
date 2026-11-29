"""Subsequence DTW kernel: equality with an independent naive reference, planted matches, guards.

The reference below is written from the DOCUMENTED semantics only (``_dtw/__init__.py``):

* per-start banded DP: for every start column ``s`` the path begins at ``(0, s)`` and may only
  visit cells with ``|(j - s) - i| <= r``, ``r = floor(band_ratio * M)``;
* steps ``(i-1, j-1)``, ``(i-1, j)``, ``(i, j-1)``; cell cost ``sum_c w_c * min(|q-x|, clip)``;
* the path ends anywhere on the last query row; distance = best path cost / M; ties resolve to
  the smallest start, then the smallest end.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.search._dtw.kernel import DtwMatch, band_radius, subsequence_dtw

pytestmark = pytest.mark.unit

F64 = NDArray[np.float64]


def naive_dtw(
    q: F64, x: F64, band_ratio: float, w: F64, clip: float
) -> tuple[float, int, int] | None:
    m, n = q.shape[0], x.shape[0]
    r = math.floor(band_ratio * m + 1e-9)
    cost = [
        [
            sum(
                float(w[c]) * min(abs(float(q[i, c]) - float(x[j, c])), clip)
                for c in range(q.shape[1])
            )
            for j in range(n)
        ]
        for i in range(m)
    ]
    inf = math.inf
    best = (inf, -1, -1)
    for s in range(n):
        d = [[inf] * n for _ in range(m)]
        for i in range(m):
            for j in range(n):
                if abs((j - s) - i) > r:
                    continue
                if i == 0:
                    if j == s:
                        d[0][j] = cost[0][j]
                    elif j > s:
                        d[0][j] = d[0][j - 1] + cost[0][j]
                    continue
                prev = d[i - 1][j]
                if j > 0:
                    prev = min(prev, d[i - 1][j - 1], d[i][j - 1])
                d[i][j] = cost[i][j] + prev
        for j in range(n):
            if d[m - 1][j] < best[0]:
                best = (d[m - 1][j], s, j)
    if best[0] == inf:
        return None
    return best[0] / m, best[1], best[2]


def test_matches_naive_reference_on_100_random_cases() -> None:
    rng = np.random.default_rng(1234)
    n_none = 0
    for case in range(100):
        m = int(rng.integers(5, 21))
        n = int(rng.integers(max(3, m - 3), 46))
        c = int(rng.integers(1, 4))
        ratio = float(rng.choice([0.0, 0.1, 0.15, 0.3, 0.6, 1.0]))
        clip = float(rng.choice([0.5, 4.0, 1e9]))
        q = np.cumsum(rng.normal(size=(m, c)), axis=0)
        x = np.cumsum(rng.normal(size=(n, c)), axis=0)
        w = rng.uniform(0.1, 1.0, size=c)
        w = w / w.sum()
        ref = naive_dtw(q, x, ratio, w, clip)
        got = subsequence_dtw(q, x, band_ratio=ratio, weights=w, cost_clip=clip)
        if ref is None:
            n_none += 1
            assert got is None, f"case {case}"
            continue
        assert got is not None, f"case {case}"
        assert abs(got.distance - ref[0]) <= 1e-9, f"case {case}"
        assert (got.start, got.end) == (ref[1], ref[2]), f"case {case}"
    assert n_none < 30  # the random cases mostly exercise real matches


def test_channel_costs_recombine_to_the_distance() -> None:
    rng = np.random.default_rng(5)
    for _ in range(20):
        m, n, c = 30, 70, 3
        q = np.cumsum(rng.normal(size=(m, c)), axis=0)
        x = np.cumsum(rng.normal(size=(n, c)), axis=0)
        w = np.array([0.5, 0.3, 0.2])
        got = subsequence_dtw(q, x, band_ratio=0.2, weights=w, cost_clip=3.0)
        assert got is not None
        assert got.channel_costs.shape == (c,)
        assert bool((got.channel_costs >= 0.0).all())
        assert abs(float(w @ got.channel_costs) - got.distance) <= 1e-9


def test_exact_embedded_copy_has_zero_distance_and_exact_interval() -> None:
    rng = np.random.default_rng(6)
    q = np.cumsum(rng.normal(size=(40, 2)), axis=0)
    x = np.cumsum(rng.normal(size=(200, 2)), axis=0)
    x[77:117] = q
    got = subsequence_dtw(q, x, band_ratio=0.15, weights=np.array([0.5, 0.5]), cost_clip=1e9)
    assert got is not None
    assert got.distance == pytest.approx(0.0, abs=1e-12)
    assert (got.start, got.end) == (77, 116)
    assert bool((got.channel_costs == 0.0).all())


def test_amplitude_matters_a_big_spike_is_farther_than_a_small_one() -> None:
    t = np.arange(60)
    base = np.zeros((60, 1))
    spike = base.copy()
    spike[28:32, 0] = 40.0 / 20.0  # 40 N at a 20 N scale
    small = base.copy()
    small[28:32, 0] = 2.0 / 20.0
    w = np.array([1.0])
    d_same = subsequence_dtw(spike[20:40], spike, band_ratio=0.15, weights=w, cost_clip=4.0)
    d_small = subsequence_dtw(spike[20:40], small, band_ratio=0.15, weights=w, cost_clip=4.0)
    assert d_same is not None and d_small is not None and t.size == 60
    assert d_same.distance == pytest.approx(0.0, abs=1e-12)
    assert d_small.distance > 0.05


def test_band_is_relative_to_the_path_start_and_m() -> None:
    assert band_radius(100, 0.15) == 15
    assert band_radius(20, 0.15) == 3
    assert band_radius(10, 0.0) == 0
    assert band_radius(7, 1.0) == 7
    # 0.15 * 100 is 15.000000000000002 in floating point: the radius stays 15
    assert band_radius(100, 0.15) == math.floor(0.15 * 100)


def test_band_limits_warping() -> None:
    """A 1.5x stretched copy is in reach of a wide band only."""
    rng = np.random.default_rng(8)
    q = np.cumsum(rng.normal(size=(40, 1)), axis=0)
    src = np.interp(np.linspace(0.0, 39.0, 60), np.arange(40), q[:, 0])[:, None]
    x = np.concatenate([np.cumsum(rng.normal(size=(30, 1)), axis=0) * 3.0, src])
    w = np.array([1.0])
    wide = subsequence_dtw(q, x, band_ratio=0.6, weights=w, cost_clip=1e9)
    narrow = subsequence_dtw(q, x, band_ratio=0.05, weights=w, cost_clip=1e9)
    assert wide is not None and narrow is not None
    # extra horizontal steps of a stretched match are charged (cost / M), so wide stays > 0
    assert wide.distance < 0.5 * narrow.distance
    assert wide.end - wide.start + 1 >= 55  # the wide band spans (almost) the 60-sample copy


def _iou(a: tuple[int, int], b: tuple[int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union


def _structured_series(rng: np.random.Generator, n: int) -> F64:
    """Smooth random background with a few spikes, 3 channels, scale ~ 1."""
    t = np.arange(n)
    out = np.zeros((n, 3))
    for c in range(3):
        for _ in range(6):
            out[:, c] += rng.uniform(0.3, 1.0) * np.sin(
                2 * np.pi * t / rng.uniform(15.0, 90.0) + rng.uniform(0, 6.28)
            )
        for _ in range(5):
            centre = rng.integers(0, n)
            out[:, c] += rng.uniform(1.0, 3.0) * np.exp(-0.5 * ((t - centre) / 3.0) ** 2)
    return out


def planted_trials(band_ratio: float, n_trials: int = 24) -> list[float]:
    rng = np.random.default_rng(99)
    ious: list[float] = []
    w = np.full(3, 1.0 / 3.0)
    for trial in range(n_trials):
        m = 80
        query = _structured_series(rng, m)
        stretch = float(np.exp(rng.uniform(np.log(0.8), np.log(1.25))))
        if trial < 4:
            stretch = (0.8, 1.25, 1.0, 0.9)[trial]
        length = round(m * stretch)
        warped = np.stack(
            [
                np.interp(np.linspace(0.0, m - 1.0, length), np.arange(m), query[:, c])
                for c in range(3)
            ],
            axis=1,
        )
        warped += rng.normal(0.0, 0.05, size=warped.shape)
        n = 400
        series = _structured_series(rng, n)
        start = int(rng.integers(40, n - length - 40))
        series[start : start + length] = warped
        got = subsequence_dtw(query, series, band_ratio=band_ratio, weights=w, cost_clip=4.0)
        assert got is not None
        ious.append(_iou((got.start, got.end + 1), (start, start + length)))
    return ious


def test_planted_warped_subsequence_is_found_with_a_band_that_covers_the_warp() -> None:
    ious = planted_trials(0.3)
    print(f"band 0.30: min IoU {min(ious):.3f} median {float(np.median(ious)):.3f}")
    assert len(ious) >= 20
    assert min(ious) >= 0.7


def test_planted_warped_subsequence_with_the_default_band() -> None:
    ious = planted_trials(0.15)
    print(f"band 0.15: min IoU {min(ious):.3f} median {float(np.median(ious)):.3f}")
    assert min(ious) >= 0.7  # even where the stretch exceeds the band the interval overlaps


# ------------------------------------------------------------------------------------ guards
W1 = np.array([1.0])


def dtw(q: F64, x: F64) -> DtwMatch | None:
    return subsequence_dtw(q, x, band_ratio=0.15, weights=W1, cost_clip=4.0)


def _ok_inputs() -> tuple[F64, F64]:
    rng = np.random.default_rng(3)
    return np.cumsum(rng.normal(size=(12, 1)), axis=0), np.cumsum(rng.normal(size=(40, 1)), axis=0)


def test_empty_query_or_series_is_no_match() -> None:
    q, x = _ok_inputs()
    assert dtw(q[:0], x) is None
    assert dtw(q, x[:0]) is None


def test_series_shorter_than_query_minus_band_is_no_match() -> None:
    q, x = _ok_inputs()
    assert dtw(q, x[:8]) is None  # 12 - r(1) = 11 > 8
    assert dtw(q, x[:11]) is not None


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_input_is_no_match(bad: float) -> None:
    q, x = _ok_inputs()
    q2 = q.copy()
    q2[3, 0] = bad
    x2 = x.copy()
    x2[10, 0] = bad
    assert dtw(q2, x) is None
    assert dtw(q, x2) is None


def test_flat_query_is_no_match_but_flat_series_is_finite() -> None:
    q, x = _ok_inputs()
    assert dtw(np.full((12, 1), 3.0), x) is None
    flat = dtw(q, np.zeros((40, 1)))
    assert flat is not None and math.isfinite(flat.distance) and flat.distance > 0.0
    assert dtw(q, np.full((40, 1), 1e30)) is not None  # clip keeps it finite


def test_flat_channel_alongside_a_varying_one_is_fine() -> None:
    q, x = _ok_inputs()
    q2 = np.concatenate([q, np.zeros_like(q)], axis=1)
    x2 = np.concatenate([x, np.zeros_like(x)], axis=1)
    got = subsequence_dtw(q2, x2, band_ratio=0.15, weights=np.array([0.5, 0.5]), cost_clip=4.0)
    assert isinstance(got, DtwMatch)
    assert math.isfinite(got.distance)


def test_shape_and_parameter_errors_are_loud() -> None:
    q, x = _ok_inputs()
    with pytest.raises(ValueError):
        subsequence_dtw(
            q, np.concatenate([x, x], axis=1), band_ratio=0.1, weights=W1, cost_clip=4.0
        )
    with pytest.raises(ValueError):
        subsequence_dtw(q, x, band_ratio=-0.1, weights=W1, cost_clip=4.0)
    with pytest.raises(ValueError):
        subsequence_dtw(q, x, band_ratio=0.1, weights=np.array([0.5, 0.5]), cost_clip=4.0)
    with pytest.raises(ValueError):
        subsequence_dtw(q, x, band_ratio=0.1, weights=W1, cost_clip=0.0)


def test_never_nan_over_random_extremes() -> None:
    rng = np.random.default_rng(11)
    for _ in range(40):
        m, n = int(rng.integers(2, 15)), int(rng.integers(1, 30))
        q = rng.normal(size=(m, 2)) * 10.0 ** rng.integers(-8, 9)
        x = rng.normal(size=(n, 2)) * 10.0 ** rng.integers(-8, 9)
        got = subsequence_dtw(q, x, band_ratio=0.2, weights=np.array([0.5, 0.5]), cost_clip=4.0)
        if got is not None:
            assert math.isfinite(got.distance) and bool(np.isfinite(got.channel_costs).all())
            assert 0 <= got.start <= got.end < n


def test_deterministic_and_input_not_modified() -> None:
    rng = np.random.default_rng(12)
    q = np.cumsum(rng.normal(size=(30, 2)), axis=0)
    x = np.cumsum(rng.normal(size=(90, 2)), axis=0)
    q0, x0 = q.copy(), x.copy()
    a = subsequence_dtw(q, x, band_ratio=0.15, weights=np.array([0.5, 0.5]), cost_clip=4.0)
    b = subsequence_dtw(q, x, band_ratio=0.15, weights=np.array([0.5, 0.5]), cost_clip=4.0)
    assert a is not None and b is not None
    assert (a.distance, a.start, a.end) == (b.distance, b.start, b.end)
    assert np.array_equal(q, q0) and np.array_equal(x, x0)
