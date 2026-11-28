"""Physics event vocabulary (CLAUDE.md section 4.4) and ordered event-sequence rendering."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class PhysicsEventType(StrEnum):
    """The closed vocabulary of physics events. Values are the indexed tokens."""

    CONTACT_START = "CONTACT_START"
    CONTACT_END = "CONTACT_END"
    FORCE_SPIKE_X = "FORCE_SPIKE_X"
    FORCE_SPIKE_Y = "FORCE_SPIKE_Y"
    FORCE_SPIKE_Z = "FORCE_SPIKE_Z"
    TANGENTIAL_SLIP = "TANGENTIAL_SLIP"
    GRASP_ACQUIRED = "GRASP_ACQUIRED"
    GRASP_LOSS = "GRASP_LOSS"
    OBJECT_DROP = "OBJECT_DROP"
    COLLISION_UNEXPECTED = "COLLISION_UNEXPECTED"
    TORQUE_SATURATION = "TORQUE_SATURATION"
    JOINT_LIMIT_HIT = "JOINT_LIMIT_HIT"


_ORDER: dict[PhysicsEventType, int] = {t: i for i, t in enumerate(PhysicsEventType)}


class TimedPhysicsEvent(BaseModel):
    """One detected event: time since episode start, token, and a token-specific magnitude.

    ``magnitude`` is intentionally unit-less in the name because its unit depends on the token
    (N for FORCE_SPIKE_*, m/s for TANGENTIAL_SLIP, torque ratio for TORQUE_SATURATION, ...);
    ``pipeline/physics_events.py`` documents the per-token unit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    t_sec: FiniteFloat = Field(ge=0.0)
    token: PhysicsEventType
    magnitude: FiniteFloat


def render_event_sequence(events: Iterable[TimedPhysicsEvent]) -> str:
    """Render the ordered, space-separated ``event_sequence_tokens`` string.

    Events are sorted by ``(t_sec, declaration order of PhysicsEventType)``, so the result is
    deterministic whatever the input order (e.g. CONTACT_START precedes CONTACT_END at equal
    ``t_sec``); fully identical keys keep input order (stable sort). Empty input yields "".
    """
    ordered = sorted(events, key=lambda e: (e.t_sec, _ORDER[e.token]))
    return " ".join(e.token.value for e in ordered)
