"""Dual segmentation (CLAUDE.md 4.1): sliding windows and event-phase intervals.

L3 (``pipeline``): imports ``schemas`` and numpy/yaml only. Output is a list of lightweight
:class:`SegmentSpec` (type, bounds, phase label, sample range); the indexer assembles the
``SegmentDocument`` rows. Pure and deterministic: no RNG, no I/O except
:func:`load_windowing_config`.

Time axis and grid
------------------
Windows are expressed in **seconds on the stored ``time`` axis** (invariant 2) and located with
``searchsorted`` (:func:`window_slice`), never by integer index arithmetic. Bounds are computed
on an **integer microsecond grid** (``start_us = i * stride_us``), so ``start_sec = i * 0.5`` is
exact and two windows that touch share the *identical* boundary value. ``duration_sec`` (default
``time[-1]``, which is what Pass 1 stores as the episode duration) is the right edge ``T`` of the
span ``[0, T]``.

Intervals are half-open ``[start, end)``; the **last interval of every type (the one whose end is
``T``) is right-closed**, so the final sample at ``t == T`` belongs to it and every sample of the
episode lies in at least one segment. ``SegmentSpec.index_start:index_stop`` is the sample range
(``time`` is searched with the same ``1e-9`` s tolerance as ``storage.zarr_store``).

Sliding windows (``sliding_2s``: 2.0/0.5, optional ``sliding_6s``: 6.0/2.0;
``configs/pipeline/windowing.yaml``)
  * Window ``i`` is ``[i*stride, i*stride + window)`` for every ``i`` whose window fits
    in ``[0, T]``.
  * **Final partial window rule (end-anchored tail).** If the last regular window ends before ``T``,
    one extra full-length window ``[T - window, T]`` is appended (it differs from every regular
    one because the last regular end is ``< T``). Rationale: (a) full coverage with no uncovered
    tail, which dropping a short partial window would break; (b) every window keeps the same
    duration, which the SAX word length, the embedders (fixed 100x16 window at 50 Hz) and DTW
    assume (a clamped ``[s, T)`` sliver of a few ms would be junk and unstable); (c) it costs at
    most one extra segment per episode, and the mandatory per-episode Temporal IoU NMS removes the
    resulting overlap at query time. ``T - window`` is on the microsecond grid, so it is exact.
  * **Short episodes (``T <= window``)**: exactly one segment ``[0, T]`` (clamped; shorter than the
    window when ``T < window``). ``T == 0`` is rejected (a segment needs ``end > start``).
  * Coverage guarantee (property-tested): the first start is 0, each start is <= the previous end,
    the last end is ``T`` (stride must be <= window, validated in the config).

Event phases (``event_phase``)
  A deterministic state machine over the time-ordered events (``t_sec`` then ``PhysicsEventType``
  declaration order, so same-time events apply in a fixed order; event times are rounded to the
  microsecond grid and clamped to ``[0, T]``). The state starts as ``APPROACH`` at ``t = 0``. Events
  absent from the table for the current state (and the tokens ``FORCE_SPIKE_*``,
  ``TANGENTIAL_SLIP``, ``TORQUE_SATURATION``, ``JOINT_LIMIT_HIT``, which never change phase) are
  ignored.

  ==============================  ==============================================================
  state                           event -> next state
  ==============================  ==============================================================
  APPROACH                        CONTACT_START -> CONTACT; GRASP_ACQUIRED -> GRASP_LIFT
  CONTACT                         CONTACT_END -> APPROACH (touched, withdrew; re-approach);
                                  GRASP_ACQUIRED -> GRASP_LIFT
  GRASP_LIFT, MANIPULATE          GRASP_LOSS | CONTACT_END -> RELEASE
  RELEASE                         GRASP_ACQUIRED -> GRASP_LIFT (re-grasp)
  RECOVERY                        GRASP_ACQUIRED -> GRASP_LIFT; CONTACT_START -> CONTACT
  any state except RECOVERY       OBJECT_DROP | COLLISION_UNEXPECTED -> RECOVERY
  ==============================  ==============================================================

  Timer: ``GRASP_LIFT`` turns into ``MANIPULATE`` ``lift_duration_sec`` (1.0 s) after it started,
  unless another transition came first (the vocabulary has no "lift finished" event, so the lift
  length is configured). ``RELEASE`` starts at the releasing event (no pre-roll) and lasts until the
  next transition or the end of the episode (the retreat is part of the release phase).

  **No-event fallback:** an episode without any phase-changing event is a single ``APPROACH``
  interval ``[0, T]`` (the robot never made contact; non-transition tokens do not imply
  manipulation).

  Which events a phase (or sliding window) *contains* is decided by
  ``physics_events.events_in_window`` with the shared ``EVENT_TIME_ATOL_SEC`` (1 us) shift, because
  a raw event time can sit a few ulps (or up to 0.5 us of grid rounding) below the bound that was
  rounded from it; a phase therefore always contains the event that opened it.

  Intervals partition ``[0, T]`` exactly: ordered, no gaps, no overlaps, each of positive duration.
  Zero-length intervals (several transitions at one time) are dropped; an interval shorter than
  ``min_phase_sec`` (0.02 s) is absorbed by the previous interval (the first one by the next), and
  adjacent equal labels are merged. Because the intervals partition the span, the sample ranges of
  consecutive phases are contiguous and cover ``[0, n_samples)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.segment import PhaseLabel, SegmentType

__all__ = [
    "DEFAULT_WINDOWING_CONFIG",
    "EventPhaseConfig",
    "SegmentSpec",
    "SlidingConfig",
    "WindowingConfig",
    "load_windowing_config",
    "phase_intervals_us",
    "segment_episode",
    "sliding_windows_us",
    "window_slice",
]

F64 = NDArray[np.float64]
_US: Final[int] = 1_000_000
_EVENT_ORDER: Final[dict[PhysicsEventType, int]] = {t: i for i, t in enumerate(PhysicsEventType)}
DEFAULT_TIME_ATOL_SEC: Final[float] = 1e-9


# ----------------------------------------------------------------------------------- config
def _to_us(name: str, seconds: float) -> int:
    us = round(seconds * _US)
    if abs(seconds * _US - us) > 1e-3:
        raise ValueError(f"{name}={seconds} s is not a whole number of microseconds")
    return us


class SlidingConfig(BaseModel):
    """One sliding-window family."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    window_sec: FiniteFloat = Field(gt=0.0)
    stride_sec: FiniteFloat = Field(gt=0.0)

    @model_validator(mode="after")
    def _check(self) -> SlidingConfig:
        window_us = _to_us("window_sec", self.window_sec)
        stride_us = _to_us("stride_sec", self.stride_sec)
        if window_us < 1 or stride_us < 1:
            raise ValueError("window_sec and stride_sec must be >= 1 microsecond")
        if stride_us > window_us:
            raise ValueError("stride_sec must not exceed window_sec (windows would leave gaps)")
        return self

    @property
    def window_us(self) -> int:
        return _to_us("window_sec", self.window_sec)

    @property
    def stride_us(self) -> int:
        return _to_us("stride_sec", self.stride_sec)


class EventPhaseConfig(BaseModel):
    """Parameters of the event-phase state machine."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lift_duration_sec: FiniteFloat = Field(default=1.0, gt=0.0)
    min_phase_sec: FiniteFloat = Field(default=0.02, ge=0.0)


class WindowingConfig(BaseModel):
    """``configs/pipeline/windowing.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    time_atol_sec: FiniteFloat = Field(default=DEFAULT_TIME_ATOL_SEC, ge=0.0)
    sliding_2s: SlidingConfig = SlidingConfig(enabled=True, window_sec=2.0, stride_sec=0.5)
    sliding_6s: SlidingConfig = SlidingConfig(enabled=False, window_sec=6.0, stride_sec=2.0)
    event_phase: EventPhaseConfig = EventPhaseConfig()


DEFAULT_WINDOWING_CONFIG: Final[WindowingConfig] = WindowingConfig()
"""Mirror of ``configs/pipeline/windowing.yaml`` (a unit test pins them together)."""


def load_windowing_config(path: str | Path) -> WindowingConfig:
    """Parse and validate a windowing YAML file (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return WindowingConfig.model_validate(cast("Mapping[str, object]", raw))


# --------------------------------------------------------------------------------- outputs
@dataclass(frozen=True, slots=True)
class SegmentSpec:
    """A segment before document assembly.

    ``start_us``/``end_us`` are exact integer microseconds on the ``time`` axis; ``ordinal`` is the
    0-based position within its ``segment_type`` (time order). ``index_start:index_stop`` is the
    stored-sample range (``time[index_start:index_stop]``). ``closed_end`` marks the segment whose
    end is the episode duration (right-closed: it contains the last sample).
    """

    segment_type: SegmentType
    ordinal: int
    start_us: int
    end_us: int
    phase_label: PhaseLabel | None
    index_start: int
    index_stop: int
    closed_end: bool

    @property
    def start_sec(self) -> float:
        return self.start_us / _US

    @property
    def end_sec(self) -> float:
        return self.end_us / _US

    @property
    def index_slice(self) -> slice:
        return slice(self.index_start, self.index_stop)


# ---------------------------------------------------------------------------------- slicing
def window_slice(
    time: F64,
    start_sec: float,
    end_sec: float,
    *,
    closed_end: bool = False,
    atol_sec: float = DEFAULT_TIME_ATOL_SEC,
) -> slice:
    """Sample slice of the steps with ``start <= time < end`` (``searchsorted`` on ``time``).

    ``closed_end=True`` extends the slice to the last sample (the final segment of an episode).
    The bounds are shifted by ``-atol_sec`` so a sample stored 1e-16 s below a bound is not lost to
    float noise (same convention as ``TelemetryReader.index_range``). Empty windows give an empty
    slice; non-finite bounds or ``end < start`` raise :class:`ValueError`.
    """
    if not (np.isfinite(start_sec) and np.isfinite(end_sec)):
        raise ValueError(f"window bounds must be finite, got [{start_sec}, {end_sec})")
    if end_sec < start_sec:
        raise ValueError(f"end_sec ({end_sec}) must be >= start_sec ({start_sec})")
    lo = int(np.searchsorted(time, start_sec - atol_sec, side="left"))
    hi = (
        int(time.shape[0])
        if closed_end
        else int(np.searchsorted(time, end_sec - atol_sec, side="left"))
    )
    return slice(lo, max(lo, hi))


def sliding_windows_us(duration_us: int, window_us: int, stride_us: int) -> list[tuple[int, int]]:
    """Window bounds ``(start_us, end_us)`` covering ``[0, duration_us]`` (see module docstring)."""
    if duration_us <= 0:
        raise ValueError("duration must be positive")
    if window_us < 1 or stride_us < 1 or stride_us > window_us:
        raise ValueError("need 1 <= stride_us <= window_us")
    if duration_us <= window_us:
        return [(0, duration_us)]
    n_full = (duration_us - window_us) // stride_us + 1
    out = [(i * stride_us, i * stride_us + window_us) for i in range(n_full)]
    if out[-1][1] < duration_us:
        out.append((duration_us - window_us, duration_us))
    return out


# ------------------------------------------------------------------------- event phases
_P = PhaseLabel
_E = PhysicsEventType


def _build_transitions() -> dict[tuple[PhaseLabel, PhysicsEventType], PhaseLabel]:
    table: dict[tuple[PhaseLabel, PhysicsEventType], PhaseLabel] = {
        (_P.APPROACH, _E.CONTACT_START): _P.CONTACT,
        (_P.APPROACH, _E.GRASP_ACQUIRED): _P.GRASP_LIFT,
        (_P.CONTACT, _E.CONTACT_END): _P.APPROACH,
        (_P.CONTACT, _E.GRASP_ACQUIRED): _P.GRASP_LIFT,
        (_P.RELEASE, _E.GRASP_ACQUIRED): _P.GRASP_LIFT,
        (_P.RECOVERY, _E.GRASP_ACQUIRED): _P.GRASP_LIFT,
        (_P.RECOVERY, _E.CONTACT_START): _P.CONTACT,
    }
    for grasped in (_P.GRASP_LIFT, _P.MANIPULATE):
        table[(grasped, _E.GRASP_LOSS)] = _P.RELEASE
        table[(grasped, _E.CONTACT_END)] = _P.RELEASE
    for state in PhaseLabel:
        if state is not _P.RECOVERY:
            table[(state, _E.OBJECT_DROP)] = _P.RECOVERY
            table[(state, _E.COLLISION_UNEXPECTED)] = _P.RECOVERY
    return table


_TRANSITIONS: Final[dict[tuple[PhaseLabel, PhysicsEventType], PhaseLabel]] = _build_transitions()


def phase_intervals_us(
    events: Sequence[TimedPhysicsEvent], duration_us: int, config: EventPhaseConfig
) -> list[tuple[PhaseLabel, int, int]]:
    """Partition of ``[0, duration_us]`` into ``(label, start_us, end_us)`` (module docstring)."""
    if duration_us <= 0:
        raise ValueError("duration must be positive")
    lift_us = _to_us("lift_duration_sec", config.lift_duration_sec)
    min_us = _to_us("min_phase_sec", config.min_phase_sec)

    timed = sorted(
        (
            (min(max(round(e.t_sec * _US), 0), duration_us), _EVENT_ORDER[e.token], e.token)
            for e in events
        ),
        key=lambda item: (item[0], item[1]),
    )
    # (label, start, end) with possibly zero-length intervals; `state` is the open interval.
    closed: list[tuple[PhaseLabel, int, int]] = []
    state: PhaseLabel = _P.APPROACH
    state_start = 0
    for t_us, _, token in timed:
        if state is _P.GRASP_LIFT and t_us > state_start + lift_us:
            closed.append((state, state_start, state_start + lift_us))
            state, state_start = _P.MANIPULATE, state_start + lift_us
        nxt = _TRANSITIONS.get((state, token))
        if nxt is not None and nxt is not state:
            closed.append((state, state_start, t_us))
            state, state_start = nxt, t_us
    if state is _P.GRASP_LIFT and duration_us > state_start + lift_us:
        closed.append((state, state_start, state_start + lift_us))
        state, state_start = _P.MANIPULATE, state_start + lift_us
    closed.append((state, state_start, duration_us))
    return _normalize([iv for iv in closed if iv[2] > iv[1]], min_us)


def _merge_equal(ivs: list[tuple[PhaseLabel, int, int]]) -> list[tuple[PhaseLabel, int, int]]:
    out: list[tuple[PhaseLabel, int, int]] = []
    for label, start, end in ivs:
        if out and out[-1][0] == label:
            out[-1] = (label, out[-1][1], end)
        else:
            out.append((label, start, end))
    return out


def _normalize(
    ivs: list[tuple[PhaseLabel, int, int]], min_us: int
) -> list[tuple[PhaseLabel, int, int]]:
    """Merge equal neighbours; absorb the first sub-minimum interval repeatedly (see docstring)."""
    ivs = _merge_equal(ivs)
    while len(ivs) > 1:
        short = next((k for k, iv in enumerate(ivs) if iv[2] - iv[1] < min_us), None)
        if short is None:
            break
        _, start, end = ivs[short]
        if short == 0:  # the first interval is absorbed by its successor
            ivs[0:2] = [(ivs[1][0], start, ivs[1][2])]
        else:  # any other one by its predecessor
            ivs[short - 1 : short + 1] = [(ivs[short - 1][0], ivs[short - 1][1], end)]
        ivs = _merge_equal(ivs)
    return ivs


# ------------------------------------------------------------------------------- driver
def _validate_time(time: F64, duration_sec: float) -> None:
    if time.ndim != 1 or time.shape[0] < 1:
        raise ValueError("time must be a non-empty 1-D array")
    if not bool(np.all(np.isfinite(time))):
        raise ValueError("time contains NaN or inf")
    if time.shape[0] > 1 and not bool(np.all(np.diff(time) > 0)):
        raise ValueError("time must be strictly increasing")
    if not np.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError(f"duration_sec must be positive and finite, got {duration_sec}")
    if float(time[-1]) > duration_sec + 1e-6:
        raise ValueError(f"time[-1]={float(time[-1])} exceeds duration_sec={duration_sec}")


def _spec(
    time: F64,
    segment_type: SegmentType,
    ordinal: int,
    start_us: int,
    end_us: int,
    label: PhaseLabel | None,
    duration_us: int,
    atol_sec: float,
) -> SegmentSpec:
    closed = end_us == duration_us
    sl = window_slice(time, start_us / _US, end_us / _US, closed_end=closed, atol_sec=atol_sec)
    return SegmentSpec(
        segment_type=segment_type,
        ordinal=ordinal,
        start_us=start_us,
        end_us=end_us,
        phase_label=label,
        index_start=int(sl.start),
        index_stop=int(sl.stop),
        closed_end=closed,
    )


def segment_episode(
    time: F64,
    events: Sequence[TimedPhysicsEvent] = (),
    config: WindowingConfig = DEFAULT_WINDOWING_CONFIG,
    *,
    duration_sec: float | None = None,
) -> list[SegmentSpec]:
    """Dual segmentation of one episode.

    ``time`` is the stored ``time`` array (float64 seconds, strictly increasing); ``duration_sec``
    defaults to ``time[-1]``. Returns the enabled sliding families (``sliding_2s`` then
    ``sliding_6s``, each in time order) followed by the ``event_phase`` partition.
    """
    t = np.asarray(time, dtype=np.float64)
    duration = float(t[-1]) if duration_sec is None and t.shape[0] > 0 else duration_sec
    if duration is None:
        raise ValueError("time must be a non-empty 1-D array")
    _validate_time(t, duration)
    duration_us = round(duration * _US)
    if duration_us <= 0:
        raise ValueError(f"duration_sec={duration} rounds to 0 microseconds")
    atol = config.time_atol_sec

    out: list[SegmentSpec] = []
    for seg_type, sliding in (
        (SegmentType.sliding_2s, config.sliding_2s),
        (SegmentType.sliding_6s, config.sliding_6s),
    ):
        if not sliding.enabled:
            continue
        for k, (s, e) in enumerate(
            sliding_windows_us(duration_us, sliding.window_us, sliding.stride_us)
        ):
            out.append(_spec(t, seg_type, k, s, e, None, duration_us, atol))
    for k, (label, s, e) in enumerate(phase_intervals_us(events, duration_us, config.event_phase)):
        out.append(_spec(t, SegmentType.event_phase, k, s, e, label, duration_us, atol))
    return out
