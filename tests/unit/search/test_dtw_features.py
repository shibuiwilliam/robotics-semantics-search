"""Query preparation, window planning and the xcorr peak."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS
from robosearch.search._dtw.config import load_dtw_config
from robosearch.search._dtw.features import (
    candidate_window,
    fit_window,
    prepare_query,
    series_features,
    xcorr_peak,
)

pytestmark = pytest.mark.unit

CFG = load_dtw_config()
F = CANONICAL_CHANNELS.index("total_normal_force_n")
SLIP = CANONICAL_CHANNELS.index("max_slip_vel_mps")


def wave(m: int = 100, *, force: float = 40.0, slip: float = 0.0) -> NDArray[np.float32]:
    t = np.arange(m)
    w = np.zeros((m, C_CANON), dtype=np.float32)
    w[:, F] = force * np.exp(-0.5 * ((t - m / 2) / 5.0) ** 2)
    w[:, SLIP] = slip * np.exp(-0.5 * ((t - m / 3) / 4.0) ** 2)
    return w


def test_unsupplied_channels_are_dropped_and_weights_renormalised() -> None:
    q = prepare_query(wave(), CFG)
    assert q is not None
    assert q.channels == ("total_normal_force_n",)
    assert q.weights.tolist() == [1.0]
    assert q.n_samples == 100 and q.duration_sec == pytest.approx(2.0)
    assert float(q.features.max()) == pytest.approx(
        40.0 / CFG.channels["total_normal_force_n"].scale
    )
    q2 = prepare_query(wave(slip=0.2), CFG)
    assert q2 is not None and q2.channels == ("total_normal_force_n", "max_slip_vel_mps")
    assert float(q2.weights.sum()) == pytest.approx(1.0)


def test_derived_ee_speed_is_the_norm_of_the_three_velocity_axes() -> None:
    w = np.zeros((60, C_CANON), dtype=np.float32)
    w[:, 0] = 0.3 * np.linspace(0.0, 1.0, 60)
    w[:, 1] = 0.4 * np.linspace(0.0, 1.0, 60)
    q = prepare_query(w, CFG)
    assert q is not None and q.channels == ("ee_lin_vel_norm",)
    assert float(q.features.max()) == pytest.approx(
        0.5 / CFG.channels["ee_lin_vel_norm"].scale, rel=1e-5
    )
    feats = series_features(w, CFG, ("ee_lin_vel_norm",))
    assert np.allclose(feats, q.features)


def test_the_amplitude_policy_separates_40n_from_2n() -> None:
    a = prepare_query(wave(force=40.0), CFG)
    b = prepare_query(wave(force=2.0), CFG)
    assert a is not None and b is not None
    assert float(a.features.max()) > 10.0 * float(b.features.max())


@pytest.mark.parametrize("m", [0, 5, 9, 201, 400])
def test_query_length_limits(m: int) -> None:
    w = wave(max(m, 1))[:m]
    assert prepare_query(w, CFG) is None


def test_degenerate_queries_are_rejected() -> None:
    assert prepare_query(None, CFG) is None
    assert (
        prepare_query(np.zeros((100, C_CANON), dtype=np.float32), CFG) is None
    )  # nothing supplied
    flat = np.zeros((100, C_CANON), dtype=np.float32)
    flat[:, F] = 12.0
    assert prepare_query(flat, CFG) is None  # a level without variation has no shape
    nan = wave()
    nan[10, F] = np.nan
    assert prepare_query(nan, CFG) is None
    assert prepare_query(np.zeros((100, 3), dtype=np.float32), CFG) is None


def test_candidate_window_pads_extends_and_caps() -> None:
    # 2 s segment, 2 s query: padded 3.0 s >= 2.3 s needed
    assert candidate_window(4.0, 6.0, 2.0, CFG) == (3.5, 6.5)
    # a short phase segment is extended symmetrically to 1.15 x the query
    t0, t1 = candidate_window(5.0, 5.2, 2.0, CFG)
    assert t1 - t0 == pytest.approx(2.3) and (t0 + t1) / 2 == pytest.approx(5.1)
    # a long segment is capped (centred) at max_window_sec
    t0, t1 = candidate_window(0.0, 20.0, 1.0, CFG)
    assert t1 - t0 == pytest.approx(CFG.window.max_window_sec)
    assert (t0 + t1) / 2 == pytest.approx(10.0)


def test_fit_window_shifts_into_the_episode_instead_of_clipping() -> None:
    assert fit_window(2.0, 6.0, 0.0, 10.0) == (2.0, 6.0)  # inside: untouched
    # sticks out at the start: shifted right, the length (4.6 s) is kept
    t0, t1 = fit_window(-1.05, 3.55, 0.0, 10.0) or (0.0, 0.0)
    assert (t0, t1) == (0.0, pytest.approx(4.6))
    # sticks out at the end: shifted left
    t0, t1 = fit_window(8.0, 12.6, 0.0, 10.0) or (0.0, 0.0)
    assert (t0, t1) == (pytest.approx(5.4), 10.0)
    # a window longer than the episode becomes the whole episode
    assert fit_window(-1.0, 12.0, 0.0, 10.0) == (0.0, 10.0)
    # a non-zero label origin
    assert fit_window(0.0, 4.0, 0.25, 5.0) == (0.25, pytest.approx(4.25))
    # no overlap / degenerate input: nothing to search
    assert fit_window(50.0, 52.0, 0.0, 10.0) is None
    assert fit_window(-3.0, -1.0, 0.0, 10.0) is None
    assert fit_window(1.0, 2.0, 5.0, 5.0) is None
    assert fit_window(float("nan"), 2.0, 0.0, 10.0) is None


def test_prepare_query_lists_unmeasured_channels_and_drops_their_xcorr() -> None:
    q = wave(slip=0.5)
    q[:, F] = 1e-5
    prepared = prepare_query(q, CFG)
    assert prepared is not None
    assert "total_normal_force_n" in prepared.unmeasured
    assert "total_normal_force_n" not in prepared.channels
    assert prepared.force is None  # near-zero noise must not be correlated
    full = prepare_query(wave(), CFG)
    assert full is not None and full.force is not None
    assert set(full.unmeasured) | set(full.channels) == set(CFG.channel_names)


def test_xcorr_peak_of_identical_and_shifted_traces() -> None:
    rng = np.random.default_rng(0)
    q = np.cumsum(rng.normal(size=100))
    assert xcorr_peak(q, q.copy(), 10) == pytest.approx(1.0)
    assert xcorr_peak(q, 7.0 * q + 3.0, 10) == pytest.approx(1.0)  # scale and offset invariant
    shifted = np.roll(q, 4)
    peak = xcorr_peak(q, shifted, 10)
    zero_lag = xcorr_peak(q, shifted, 0)
    assert peak is not None and zero_lag is not None
    assert peak > zero_lag + 0.05 and peak > 0.85  # lag search recovers the shift (zero-padded /M)
    assert xcorr_peak(q, -q, 0) == pytest.approx(-1.0)


def test_xcorr_peak_resamples_the_matched_window() -> None:
    q = np.sin(np.linspace(0.0, 6.0, 100))
    stretched = np.sin(np.linspace(0.0, 6.0, 140))
    peak = xcorr_peak(q, stretched, 5)
    assert peak is not None and peak > 0.999


@pytest.mark.parametrize("bad", ["flat_query", "flat_window", "nan", "short"])
def test_xcorr_peak_undefined_cases_are_none(bad: str) -> None:
    q = np.cumsum(np.random.default_rng(1).normal(size=50))
    x = q.copy()
    if bad == "flat_query":
        q = np.full(50, 3.0)
    elif bad == "flat_window":
        x = np.full(50, 3.0)
    elif bad == "nan":
        x[4] = np.nan
    else:
        x = x[:1]
    assert xcorr_peak(q, x, 5) is None
