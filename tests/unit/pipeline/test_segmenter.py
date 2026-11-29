"""Segmenter: sliding windows, event phases, window_slice, config (P2-01)."""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from robosearch.pipeline.segmenter import (
    DEFAULT_WINDOWING_CONFIG,
    EventPhaseConfig,
    SegmentSpec,
    SlidingConfig,
    WindowingConfig,
    load_windowing_config,
    phase_intervals_us,
    segment_episode,
    sliding_windows_us,
    window_slice,
)
from robosearch.schemas.events import PhysicsEventType as E
from robosearch.schemas.events import TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel as P
from robosearch.schemas.segment import SegmentType

REPO_ROOT = Path(__file__).resolve().parents[3]
F64 = NDArray[np.float64]
DT = 0.002
US = 1_000_000


def _time(duration_sec: float, dt: float = DT) -> F64:
    n = round(duration_sec / dt) + 1
    return (np.arange(n) * dt).astype(np.float64)


def _ev(t: float, token: E) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=t, token=token, magnitude=1.0)


def _of(specs: list[SegmentSpec], seg_type: SegmentType) -> list[SegmentSpec]:
    return [s for s in specs if s.segment_type is seg_type]


def _phases(
    events: list[TimedPhysicsEvent], duration: float = 10.0
) -> list[tuple[str, float, float]]:
    ivs = phase_intervals_us(events, round(duration * US), DEFAULT_WINDOWING_CONFIG.event_phase)
    return [(lbl.value, s / US, e / US) for lbl, s, e in ivs]


# ------------------------------------------------------------------------------ config
def test_config_yaml_matches_default() -> None:
    cfg = load_windowing_config(REPO_ROOT / "configs/pipeline/windowing.yaml")
    assert cfg == DEFAULT_WINDOWING_CONFIG
    assert cfg.sliding_2s.window_sec == 2.0
    assert cfg.sliding_2s.stride_sec == 0.5
    assert cfg.sliding_6s.window_sec == 6.0
    assert cfg.sliding_6s.stride_sec == 2.0
    assert not cfg.sliding_6s.enabled


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="stride"):
        SlidingConfig(window_sec=1.0, stride_sec=1.5)
    with pytest.raises(ValueError):
        SlidingConfig(window_sec=1.0, stride_sec=0.0)
    with pytest.raises(ValueError, match="microsecond"):
        SlidingConfig(window_sec=1.0000004, stride_sec=0.5)
    with pytest.raises(ValueError):
        WindowingConfig.model_validate({"bogus": 1})


# ----------------------------------------------------------------------------- slicing
def test_window_slice_half_open_and_closed_end() -> None:
    t = _time(4.0)
    sl = window_slice(t, 1.0, 2.0)
    assert (sl.start, sl.stop) == (500, 1000)
    assert t[sl][0] == pytest.approx(1.0)
    assert t[sl][-1] < 2.0
    closed = window_slice(t, 3.0, 4.0, closed_end=True)
    assert closed.stop == t.shape[0]
    assert t[closed][-1] == pytest.approx(4.0)
    assert window_slice(t, 3.0, 4.0).stop == t.shape[0] - 1


def test_window_slice_float_noise_and_empty_and_errors() -> None:
    t = np.array([0.0, 0.5 - 1e-16, 1.0, 1.5])
    assert window_slice(t, 0.5, 1.5) == slice(1, 3)
    assert window_slice(t, 0.2, 0.2) == slice(1, 1)
    assert window_slice(t, 7.0, 8.0) == slice(4, 4)
    with pytest.raises(ValueError):
        window_slice(t, 1.0, 0.5)
    with pytest.raises(ValueError):
        window_slice(t, float("nan"), 1.0)


def test_window_slice_irregular_time_axis() -> None:
    t = np.array([0.0, 0.1, 0.7, 0.71, 2.5])
    assert window_slice(t, 0.5, 2.0) == slice(2, 4)


# ------------------------------------------------------------------------------ sliding
def test_sliding_exact_bounds_ten_seconds() -> None:
    w = sliding_windows_us(10 * US, 2 * US, US // 2)
    assert len(w) == 17
    assert w[0] == (0, 2 * US)
    assert w[-1] == (8 * US, 10 * US)
    assert all(e - s == 2 * US for s, e in w)
    assert [s for s, _ in w] == [i * (US // 2) for i in range(17)]


def test_sliding_tail_is_end_anchored_full_window() -> None:
    w = sliding_windows_us(10_300_000, 2 * US, US // 2)
    assert w[-2] == (8 * US, 10 * US)  # last regular window
    assert w[-1] == (10_300_000 - 2 * US, 10_300_000)
    assert len(w) == 18
    assert len(set(w)) == len(w)


def test_sliding_short_episode_single_clamped_segment() -> None:
    assert sliding_windows_us(1_300_000, 2 * US, US // 2) == [(0, 1_300_000)]
    assert sliding_windows_us(2 * US, 2 * US, US // 2) == [(0, 2 * US)]
    assert sliding_windows_us(1, 2 * US, US // 2) == [(0, 1)]


def test_sliding_rejects_bad_args() -> None:
    with pytest.raises(ValueError):
        sliding_windows_us(0, 2 * US, US // 2)
    with pytest.raises(ValueError):
        sliding_windows_us(US, 2 * US, 3 * US)


@settings(max_examples=300, deadline=None)
@given(
    duration=st.integers(min_value=1, max_value=60 * US),
    window=st.integers(min_value=1_000, max_value=8 * US),
    stride_frac=st.floats(min_value=0.05, max_value=1.0),
)
def test_sliding_coverage_property(duration: int, window: int, stride_frac: float) -> None:
    stride = max(1, int(window * stride_frac))
    assume((duration // stride) < 5_000)  # keep the enumeration small
    w = sliding_windows_us(duration, window, stride)
    assert w[0][0] == 0
    assert w[-1][1] == duration
    assert all(0 <= s < e <= duration for s, e in w)
    assert all(e - s <= window for s, e in w)
    assert w == sorted(w)
    for (_, prev_end), (nxt_start, _) in itertools.pairwise(w):
        assert nxt_start <= prev_end  # no gap
    assert len(set(w)) == len(w)
    if duration > window:
        assert all(e - s == window for s, e in w)  # uniform durations when a full window fits


@settings(max_examples=60, deadline=None)
@given(
    duration_ms=st.integers(min_value=500, max_value=30_000),
    dt_ms=st.sampled_from([2, 4, 20]),
)
def test_every_sample_in_at_least_one_sliding_window(duration_ms: int, dt_ms: int) -> None:
    duration_ms -= duration_ms % dt_ms
    t = _time(duration_ms / 1000, dt_ms / 1000)
    specs = _of(segment_episode(t), SegmentType.sliding_2s)
    covered = np.zeros(t.shape[0], dtype=bool)
    for s in specs:
        covered[s.index_slice] = True
    assert covered.all()
    assert specs[0].index_start == 0
    assert specs[-1].index_stop == t.shape[0]


def test_segment_episode_sliding_specs_and_index_ranges() -> None:
    t = _time(10.0)
    specs = segment_episode(t)
    s2 = _of(specs, SegmentType.sliding_2s)
    assert len(s2) == 17
    assert [s.ordinal for s in s2] == list(range(17))
    assert all(s.phase_label is None for s in s2)
    assert s2[0].start_sec == 0.0
    assert s2[1].start_sec == 0.5  # exact, not 0.5000000000000001
    assert s2[3].end_sec == 3.5
    assert (s2[1].index_start, s2[1].index_stop) == (250, 1250)
    assert not s2[-2].closed_end
    assert s2[-1].closed_end
    assert s2[-1].index_stop == t.shape[0]
    assert t[s2[-1].index_slice][-1] == t[-1]
    assert _of(specs, SegmentType.sliding_6s) == []
    for s in s2:
        # sample ranges follow the time axis, not index arithmetic
        assert t[s.index_start] >= s.start_sec - 1e-9
        if not s.closed_end:
            assert t[s.index_stop - 1] < s.end_sec


def test_sliding_6s_optional() -> None:
    cfg = WindowingConfig(sliding_6s=SlidingConfig(enabled=True, window_sec=6.0, stride_sec=2.0))
    specs = segment_episode(_time(10.0), config=cfg)
    s6 = _of(specs, SegmentType.sliding_6s)
    assert [(s.start_sec, s.end_sec) for s in s6] == [(0.0, 6.0), (2.0, 8.0), (4.0, 10.0)]
    assert len(_of(specs, SegmentType.sliding_2s)) == 17


def test_short_episode_one_clamped_segment_per_type() -> None:
    t = _time(1.2)
    cfg = WindowingConfig(sliding_6s=SlidingConfig(enabled=True, window_sec=6.0, stride_sec=2.0))
    specs = segment_episode(t, config=cfg)
    for seg_type in (SegmentType.sliding_2s, SegmentType.sliding_6s):
        (only,) = _of(specs, seg_type)
        assert (only.start_sec, only.end_sec) == (0.0, 1.2)
        assert only.closed_end
        assert only.index_slice == slice(0, t.shape[0])


def test_explicit_duration_and_validation() -> None:
    t = _time(5.0)
    specs = segment_episode(t, duration_sec=5.0)
    assert specs == segment_episode(t)
    with pytest.raises(ValueError, match="exceeds"):
        segment_episode(t, duration_sec=4.0)
    with pytest.raises(ValueError, match="strictly"):
        segment_episode(np.array([0.0, 1.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        segment_episode(np.array([0.0]))  # zero duration
    with pytest.raises(ValueError):
        segment_episode(np.zeros(0))
    with pytest.raises(ValueError, match="NaN"):
        segment_episode(np.array([0.0, np.nan, 1.0]))


def test_deterministic() -> None:
    t = _time(8.0)
    ev = [_ev(1.0, E.CONTACT_START), _ev(2.0, E.GRASP_ACQUIRED)]
    assert segment_episode(t, ev) == segment_episode(t, ev)


# --------------------------------------------------------------------- event phases
def test_no_events_single_approach() -> None:
    assert _phases([]) == [("APPROACH", 0.0, 10.0)]


def test_non_transition_events_do_not_change_phase() -> None:
    evs = [_ev(1.0, E.FORCE_SPIKE_Z), _ev(2.0, E.TANGENTIAL_SLIP), _ev(3.0, E.TORQUE_SATURATION)]
    assert _phases(evs) == [("APPROACH", 0.0, 10.0)]


def test_successful_pick_and_place_phases() -> None:
    evs = [
        _ev(2.0, E.CONTACT_START),
        _ev(3.0, E.GRASP_ACQUIRED),
        _ev(7.0, E.CONTACT_END),
    ]
    assert _phases(evs) == [
        ("APPROACH", 0.0, 2.0),
        ("CONTACT", 2.0, 3.0),
        ("GRASP_LIFT", 3.0, 4.0),  # lift_duration_sec = 1.0
        ("MANIPULATE", 4.0, 7.0),
        ("RELEASE", 7.0, 10.0),
    ]


def test_grasp_loss_then_drop_then_regrasp() -> None:
    evs = [
        _ev(1.0, E.CONTACT_START),
        _ev(1.5, E.GRASP_ACQUIRED),
        _ev(2.0, E.GRASP_LOSS),
        _ev(2.5, E.OBJECT_DROP),
        _ev(5.0, E.GRASP_ACQUIRED),
    ]
    assert _phases(evs) == [
        ("APPROACH", 0.0, 1.0),
        ("CONTACT", 1.0, 1.5),
        ("GRASP_LIFT", 1.5, 2.0),  # interrupted before the 1 s lift timer
        ("RELEASE", 2.0, 2.5),
        ("RECOVERY", 2.5, 5.0),
        ("GRASP_LIFT", 5.0, 6.0),
        ("MANIPULATE", 6.0, 10.0),
    ]


def test_collision_goes_to_recovery_and_stays() -> None:
    evs = [_ev(3.0, E.COLLISION_UNEXPECTED), _ev(4.0, E.OBJECT_DROP)]
    assert _phases(evs) == [("APPROACH", 0.0, 3.0), ("RECOVERY", 3.0, 10.0)]


def test_contact_end_without_grasp_returns_to_approach() -> None:
    evs = [_ev(1.0, E.CONTACT_START), _ev(1.5, E.CONTACT_END), _ev(4.0, E.CONTACT_START)]
    assert _phases(evs) == [
        ("APPROACH", 0.0, 1.0),
        ("CONTACT", 1.0, 1.5),
        ("APPROACH", 1.5, 4.0),
        ("CONTACT", 4.0, 10.0),
    ]


def test_recovery_contact_start_and_release_regrasp() -> None:
    evs = [
        _ev(1.0, E.GRASP_ACQUIRED),
        _ev(1.2, E.GRASP_LOSS),
        _ev(2.0, E.GRASP_ACQUIRED),
        _ev(4.0, E.OBJECT_DROP),
        _ev(5.0, E.CONTACT_START),
    ]
    assert [p[0] for p in _phases(evs)] == [
        "APPROACH",
        "GRASP_LIFT",
        "RELEASE",
        "GRASP_LIFT",
        "MANIPULATE",
        "RECOVERY",
        "CONTACT",
    ]


def test_same_time_events_apply_in_vocabulary_order_and_zero_length_dropped() -> None:
    # CONTACT_START precedes GRASP_ACQUIRED in the vocabulary: CONTACT has zero length -> dropped.
    evs = [_ev(2.0, E.GRASP_ACQUIRED), _ev(2.0, E.CONTACT_START)]
    assert _phases(evs) == [
        ("APPROACH", 0.0, 2.0),
        ("GRASP_LIFT", 2.0, 3.0),
        ("MANIPULATE", 3.0, 10.0),
    ]


def test_lift_timer_at_end_and_event_clamping() -> None:
    assert _phases([_ev(9.5, E.GRASP_ACQUIRED)]) == [
        ("APPROACH", 0.0, 9.5),
        ("GRASP_LIFT", 9.5, 10.0),
    ]
    # Events after the end are clamped to T (zero-length interval dropped).
    assert _phases([_ev(12.0, E.CONTACT_START)]) == [("APPROACH", 0.0, 10.0)]
    # An event at t == 0 replaces the empty APPROACH interval.
    assert _phases([_ev(0.0, E.CONTACT_START)]) == [("CONTACT", 0.0, 10.0)]


def test_input_order_irrelevant() -> None:
    evs = [_ev(2.0, E.CONTACT_START), _ev(3.0, E.GRASP_ACQUIRED), _ev(7.0, E.CONTACT_END)]
    assert _phases(evs[::-1]) == _phases(evs)


def test_short_phases_absorbed_and_equal_neighbours_merged() -> None:
    cfg = EventPhaseConfig(min_phase_sec=0.1)
    evs = [_ev(2.0, E.CONTACT_START), _ev(2.05, E.CONTACT_END), _ev(2.1, E.CONTACT_START)]
    ivs = phase_intervals_us(evs, 10 * US, cfg)
    # CONTACT (50 ms) and the APPROACH (50 ms) between are absorbed -> one long APPROACH/CONTACT.
    assert ivs[0] == (P.APPROACH, 0, 2_100_000)
    assert ivs[1] == (P.CONTACT, 2_100_000, 10 * US)
    # A first interval shorter than the minimum is absorbed by its successor.
    first = phase_intervals_us([_ev(0.05, E.CONTACT_START)], 10 * US, cfg)
    assert first == [(P.CONTACT, 0, 10 * US)]
    # Whole episode shorter than the minimum: one interval remains.
    tiny = phase_intervals_us([_ev(0.01, E.CONTACT_START)], 50_000, cfg)
    assert len(tiny) == 1
    assert (tiny[0][1], tiny[0][2]) == (0, 50_000)


_TOKENS = list(E)


@st.composite
def _event_lists(draw: st.DrawFn) -> tuple[float, list[TimedPhysicsEvent]]:
    duration = draw(st.floats(min_value=0.05, max_value=30.0))
    n = draw(st.integers(min_value=0, max_value=25))
    events = [
        _ev(draw(st.floats(min_value=0.0, max_value=35.0)), draw(st.sampled_from(_TOKENS)))
        for _ in range(n)
    ]
    return round(duration, 6), events


@settings(max_examples=300, deadline=None)
@given(data=_event_lists(), min_phase=st.sampled_from([0.0, 0.02, 0.5]))
def test_phases_partition_span_exactly(
    data: tuple[float, list[TimedPhysicsEvent]], min_phase: float
) -> None:
    duration, events = data
    duration_us = round(duration * US)
    cfg = EventPhaseConfig(min_phase_sec=min_phase)
    ivs = phase_intervals_us(events, duration_us, cfg)
    assert ivs[0][1] == 0
    assert ivs[-1][2] == duration_us
    for (_, s, e), (_, ns, _) in itertools.pairwise(ivs):
        assert e == ns  # no gap, no overlap
        assert s < e
    assert all(e > s for _, s, e in ivs)  # non-empty
    assert all(a[0] != b[0] for a, b in itertools.pairwise(ivs))
    assert all(isinstance(lbl, P) for lbl, _, _ in ivs)
    if len(ivs) > 1:  # every interval honours the minimum (a lone interval may be shorter)
        assert all(e - s >= round(min_phase * US) for _, s, e in ivs)
    # same (t, token) keys sort identically whatever the input order
    assert ivs == phase_intervals_us(events[::-1], duration_us, cfg)


@settings(max_examples=100, deadline=None)
@given(data=_event_lists())
def test_event_phase_segments_index_ranges_partition_samples(
    data: tuple[float, list[TimedPhysicsEvent]],
) -> None:
    duration, events = data
    t = np.arange(0.0, duration + 1e-12, 0.002)
    t = t[t <= duration + 1e-12]
    if t.shape[0] < 2:
        return
    specs = _of(segment_episode(t, events, duration_sec=float(t[-1])), SegmentType.event_phase)
    assert [s.ordinal for s in specs] == list(range(len(specs)))
    assert all(s.phase_label is not None for s in specs)
    assert specs[0].index_start == 0
    assert specs[-1].index_stop == t.shape[0]
    for a, b in itertools.pairwise(specs):
        assert a.index_stop == b.index_start
        assert a.end_us == b.start_us
    assert sum(1 for s in specs if s.closed_end) == 1


def test_mapping_table_covers_documented_transitions() -> None:
    # Spot-check the documented table through the public function.
    for state_events, expected in [
        ([E.CONTACT_START], P.CONTACT),
        ([E.GRASP_ACQUIRED], P.GRASP_LIFT),
        ([E.CONTACT_START, E.GRASP_ACQUIRED, E.GRASP_LOSS], P.RELEASE),
        ([E.CONTACT_START, E.OBJECT_DROP], P.RECOVERY),
        ([E.CONTACT_START, E.COLLISION_UNEXPECTED], P.RECOVERY),
    ]:
        evs = [_ev(1.0 + 0.1 * i, tok) for i, tok in enumerate(state_events)]
        ivs = phase_intervals_us(evs, 10 * US, EventPhaseConfig(min_phase_sec=0.0))
        assert expected in {lbl for lbl, _, _ in ivs}, state_events
