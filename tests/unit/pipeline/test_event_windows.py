"""Event-window membership on the microsecond grid (RV-2 B-M1, d20/d21).

Event times are raw floats (``2.0519999999999956``); segment bounds are microsecond-rounded
(``2.052``). The window that an event opens must contain it, and no other window of a partition
may.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.pipeline._events.timing import EVENT_TIME_ATOL_SEC
from robosearch.pipeline.physics_events import events_in_window
from robosearch.pipeline.segmenter import SegmentSpec, segment_episode
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel, SegmentType

pytestmark = pytest.mark.unit

Tok = PhysicsEventType
TIME = np.arange(2501, dtype=np.float64) * 0.002  # 5 s at 500 Hz, time[-1] == 5.0
TRIGGER = {PhaseLabel.CONTACT: Tok.CONTACT_START, PhaseLabel.GRASP_LIFT: Tok.GRASP_ACQUIRED}


def _ev(t: float, token: Tok = Tok.TANGENTIAL_SLIP) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=t, token=token, magnitude=1.0)


def _window(events: list[TimedPhysicsEvent], spec: SegmentSpec, last: float) -> list[Tok]:
    if spec.closed_end:
        found = events_in_window(events, spec.start_sec, max(spec.end_sec, last), closed_end=True)
    else:
        found = events_in_window(events, spec.start_sec, spec.end_sec)
    return [e.token for e in found]


def test_tolerance_is_one_microsecond_and_documented() -> None:
    assert EVENT_TIME_ATOL_SEC == 1.0e-6
    assert EVENT_TIME_ATOL_SEC > 0.5e-6  # more than the worst microsecond-rounding error
    assert EVENT_TIME_ATOL_SEC < 0.002 / 100  # far below a physics step


def test_event_a_few_ulps_below_its_phase_start_belongs_to_that_phase() -> None:
    raw = 2.0519999999999956  # the real-lake value; the phase starts at round(raw*1e6)/1e6
    assert raw < 2.052
    events = [_ev(raw, Tok.CONTACT_START)]
    specs = [s for s in segment_episode(TIME, events) if s.segment_type is SegmentType.event_phase]
    contact = next(s for s in specs if s.phase_label is PhaseLabel.CONTACT)
    approach = next(s for s in specs if s.phase_label is PhaseLabel.APPROACH)
    assert contact.start_sec == 2.052 and approach.end_sec == 2.052
    assert _window(events, contact, 5.0) == [Tok.CONTACT_START]
    assert _window(events, approach, 5.0) == []  # exactly one window owns it
    # the old strict compare would have lost it
    assert not (contact.start_sec <= raw < contact.end_sec)


@pytest.mark.parametrize(
    "raw, rounds_to",
    [
        (3.1229996, 3.123),  # 4e-7 below the grid point it rounds up to
        (3.1230004, 3.123),  # 4e-7 above (always fine)
        (3.123 - 4.0e-16, 3.123),  # float noise only
        (3.123 + 4.0e-16, 3.123),
    ],
)
def test_rounding_error_and_float_noise_stay_inside_the_phase(raw: float, rounds_to: float) -> None:
    events = [_ev(raw, Tok.GRASP_ACQUIRED)]
    specs = [s for s in segment_episode(TIME, events) if s.segment_type is SegmentType.event_phase]
    lift = next(s for s in specs if s.phase_label is PhaseLabel.GRASP_LIFT)
    assert lift.start_sec == rounds_to
    assert _window(events, lift, 5.0) == [Tok.GRASP_ACQUIRED]
    others = [s for s in specs if s is not lift]
    assert all(_window(events, s, 5.0) == [] for s in others)


def test_tolerance_does_not_widen_windows() -> None:
    """The bounds are SHIFTED, not widened: 2 us below a bound is still the previous window."""
    start = 2.0
    inside_prev = [_ev(start - 2.0e-6)]
    assert events_in_window(inside_prev, start, 3.0) == []
    assert len(events_in_window(inside_prev, 1.0, start)) == 1
    just_in = [_ev(start - 0.9e-6)]
    assert len(events_in_window(just_in, start, 3.0)) == 1
    assert events_in_window(just_in, 1.0, start) == []
    # upper bound: an event on the (shifted) end is out, strictly after the start it is in
    assert events_in_window([_ev(3.0)], start, 3.0) == []
    assert events_in_window([_ev(0.0)], 0.0, 0.0) == []


def test_closed_final_window_keeps_an_event_on_the_last_sample() -> None:
    assert [e.t_sec for e in events_in_window([_ev(5.0)], 3.0, 5.0, closed_end=True)] == [5.0]
    # the last sample may lie up to 0.5 us above the grid-rounded end
    assert len(events_in_window([_ev(3.0000004)], 1.0, 3.0, closed_end=True)) == 1
    assert events_in_window([_ev(3.000002)], 1.0, 3.0, closed_end=True) == []  # beyond atol
    assert events_in_window([_ev(0.9)], 1.0, 3.0, closed_end=True) == []  # before the start
    # half-open: the same event is excluded
    assert events_in_window([_ev(5.0)], 3.0, 5.0) == []


def test_events_in_window_validates_its_arguments() -> None:
    for bad in (-1.0e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="atol_sec"):
            events_in_window([], 0.0, 1.0, atol_sec=bad)
    assert events_in_window([_ev(1.0)], 0.0, 2.0, atol_sec=0.0) == [_ev(1.0)]
    assert events_in_window([_ev(2.0)], 0.0, 2.0, atol_sec=0.0) == []


def test_phase_windows_contain_their_trigger_and_partition_the_events() -> None:
    """Property over random event sets with raw (off-grid) times: invariant of B-M1."""
    rng = np.random.default_rng(20261128)
    tokens = [
        Tok.CONTACT_START,
        Tok.CONTACT_END,
        Tok.GRASP_ACQUIRED,
        Tok.GRASP_LOSS,
        Tok.OBJECT_DROP,
        Tok.TANGENTIAL_SLIP,
    ]
    checked = 0
    for _ in range(400):
        n = int(rng.integers(1, 9))
        events: list[TimedPhysicsEvent] = []
        for _ in range(n):
            base = float(rng.integers(0, 2501)) * 0.002  # a sample time ...
            noise = float(rng.choice([0.0, 1e-13, -1e-13, 4e-7, -4e-7]))  # ... or raw float noise
            t = float(np.clip(base + noise, 0.0, 5.0))
            if rng.random() < 0.3:
                t = float(rng.uniform(0.0, 5.0))
            events.append(_ev(t, tokens[int(rng.integers(0, len(tokens)))]))
        specs = [
            s for s in segment_episode(TIME, events) if s.segment_type is SegmentType.event_phase
        ]
        for spec in specs:
            trigger = TRIGGER.get(spec.phase_label) if spec.phase_label is not None else None
            if trigger is not None:
                assert trigger in _window(events, spec, 5.0), (spec, events)
                checked += 1
        for e in events:  # every event is in exactly one event-phase window
            owners = [s for s in specs if e.token in _window([e], s, 5.0)]
            assert len(owners) == 1, (e, specs)
    assert checked > 100  # the property was actually exercised
