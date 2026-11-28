from __future__ import annotations

import pytest
from pydantic import ValidationError

from robosearch.schemas import PhysicsEventType, TimedPhysicsEvent, render_event_sequence

pytestmark = pytest.mark.unit

EXPECTED_TOKENS = {
    "CONTACT_START",
    "CONTACT_END",
    "FORCE_SPIKE_X",
    "FORCE_SPIKE_Y",
    "FORCE_SPIKE_Z",
    "TANGENTIAL_SLIP",
    "GRASP_ACQUIRED",
    "GRASP_LOSS",
    "OBJECT_DROP",
    "COLLISION_UNEXPECTED",
    "TORQUE_SATURATION",
    "JOINT_LIMIT_HIT",
}


def test_vocabulary_is_exactly_the_twelve_tokens() -> None:
    assert {e.value for e in PhysicsEventType} == EXPECTED_TOKENS
    assert len(PhysicsEventType) == 12
    assert all(e.value == e.name for e in PhysicsEventType)


def test_event_roundtrip() -> None:
    ev = TimedPhysicsEvent(t_sec=1.25, token=PhysicsEventType.FORCE_SPIKE_Z, magnitude=34.5)
    assert TimedPhysicsEvent.model_validate_json(ev.model_dump_json()) == ev


def test_event_rejects_nan_and_negative_time() -> None:
    with pytest.raises(ValidationError):
        TimedPhysicsEvent(t_sec=0.0, token=PhysicsEventType.OBJECT_DROP, magnitude=float("nan"))
    with pytest.raises(ValidationError):
        TimedPhysicsEvent(t_sec=-0.1, token=PhysicsEventType.OBJECT_DROP, magnitude=1.0)
    with pytest.raises(ValidationError):
        TimedPhysicsEvent.model_validate({"t_sec": 0.0, "token": "NOT_A_TOKEN", "magnitude": 1.0})


def test_render_is_deterministic_regardless_of_input_order() -> None:
    t = PhysicsEventType
    events = [
        TimedPhysicsEvent(t_sec=1.0, token=t.TANGENTIAL_SLIP, magnitude=0.1),
        TimedPhysicsEvent(t_sec=1.0, token=t.CONTACT_START, magnitude=1.0),
        TimedPhysicsEvent(t_sec=1.0, token=t.OBJECT_DROP, magnitude=1.0),
    ]
    expected = "CONTACT_START TANGENTIAL_SLIP OBJECT_DROP"  # declaration order, not alphabetical
    assert render_event_sequence(events) == expected
    assert render_event_sequence(reversed(events)) == expected


def test_contact_start_precedes_contact_end_at_equal_time() -> None:
    t = PhysicsEventType
    end = TimedPhysicsEvent(t_sec=0.5, token=t.CONTACT_END, magnitude=0.0)
    start = TimedPhysicsEvent(t_sec=0.5, token=t.CONTACT_START, magnitude=0.0)
    assert render_event_sequence([end, start]) == "CONTACT_START CONTACT_END"
    assert render_event_sequence([start, end]) == "CONTACT_START CONTACT_END"


def test_identical_keys_keep_input_order() -> None:
    a = TimedPhysicsEvent(t_sec=1.0, token=PhysicsEventType.OBJECT_DROP, magnitude=1.0)
    b = TimedPhysicsEvent(t_sec=1.0, token=PhysicsEventType.OBJECT_DROP, magnitude=2.0)
    assert [e.magnitude for e in sorted([a, b], key=lambda e: (e.t_sec, 0))] == [1.0, 2.0]
    assert render_event_sequence([a, b]) == "OBJECT_DROP OBJECT_DROP"


def test_render_sorts_by_time_and_breaks_ties_by_declaration_order() -> None:
    t = PhysicsEventType
    events = [
        TimedPhysicsEvent(t_sec=2.0, token=t.TANGENTIAL_SLIP, magnitude=0.05),
        TimedPhysicsEvent(t_sec=0.5, token=t.CONTACT_START, magnitude=1.0),
        TimedPhysicsEvent(t_sec=1.0, token=t.FORCE_SPIKE_Z, magnitude=30.0),
        TimedPhysicsEvent(
            t_sec=1.0, token=t.GRASP_ACQUIRED, magnitude=1.0
        ),  # tie: after FORCE_SPIKE_Z alphabetically
    ]
    assert (
        render_event_sequence(events)
        == "CONTACT_START FORCE_SPIKE_Z GRASP_ACQUIRED TANGENTIAL_SLIP"
    )
    assert render_event_sequence([]) == ""
    assert render_event_sequence(iter(events[:1])) == "TANGENTIAL_SLIP"
