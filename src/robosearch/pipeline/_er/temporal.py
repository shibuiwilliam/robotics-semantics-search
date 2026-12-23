"""Time-resolved ground truth of ER-Sim-Bench: goal predicate, completion, failure, progress.

L3 (``pipeline``), ADR-0023 D-3. Pure functions over arrays and small dataclasses: no lake, no
MuJoCo. Every time is a STORED time (a value of the telemetry ``time`` array, invariant 2); no
function here computes ``index * dt``. All series are vectorized over the 500 Hz axis (CLAUDE.md
9.1: no Python loop over samples).

Goal predicate ``G(t)`` (ADR-0023 D-3, from stored data only). With ``height = z - z[0]`` of the
target object and the thresholds of the simulator's own YAML files:

* ``ever_lifted(t)``: the running maximum of ``height`` exceeded ``lifted_height_m``;
* ``at_rest(t)``: the object speed (from ``qvel``) is ``<= rest_speed_mps``;
* ``released(t)``: a gripper-object contact run (``ee_contact_flag``) of at least
  ``grasp_confirm_sec`` existed up to ``t`` and the flag has been 0 for the last
  ``contact_loss_sec``. A run of ``k`` samples lasts ``k`` sample periods (the last sample counts
  as one median step), so ten samples at 100 Hz are exactly ``0.1 s``.

========================= ==========================================================================
task goal                 ``G(t)``
========================= ==========================================================================
``place`` (pick_and_place, xy error to the place point ``<= place_tol_m``, ``|height| <=
cluttered_pick)          rest_height_tol_m``, at rest, ever lifted, released
``hold``                  ``ee_contact_flag``, ever lifted, ``height > hold_min_height_m``
``bin``                   ever lifted, released, at rest, centre inside the inner footprint shrunk
                          by ``footprint_margin_m``, centre below the wall top
``shelf``                 ever lifted, released, at rest, xy error ``<= place_tol_m``,
                          ``|height - rest_height_m| <= rest_height_tol_m``
``stack``                 ever lifted, released, at rest, xy error to the top base ``<=
                          centre_tol_m``, ``|z - (z_top_base + top_offset + rest_offset)| <=
                          rest_height_tol_m``, and every base displaced ``< base_displacement_max``
                          and tilted ``< base_tilt_max`` at every time up to ``t``
``push``                  xy error to the target ``<= place_tol_m``, tilt ``<= success_tilt``
                          (not tested for a sphere), at rest
========================= ==========================================================================

Guards (no silent NaN, CLAUDE.md 9.1): a NaN in the object state makes every comparison false,
so ``G`` is false there (running maxima use ``fmax``, so one bad sample does not poison the rest
of the episode); empty arrays give empty series; a zero-length ``time`` gives no completion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._er.config import (
    FailureTimeConfig,
    OutcomeConfig,
    ProgressConfig,
    TaskConfig,
)
from robosearch.pipeline._er.errors import GtUnavailableError
from robosearch.schemas.er import EROutcome, ERProgress
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.segment import PhaseLabel

__all__ = [
    "GoalInputs",
    "GoalKind",
    "GoalSpec",
    "GoalThresholds",
    "PhaseWindow",
    "ProgressResult",
    "PushProgress",
    "at_rest_series",
    "binary_outcome_correct",
    "completion_index",
    "detector_failure_time",
    "er_outcome_failure_modes",
    "ever_lifted_series",
    "failure_mode_er_outcomes",
    "failure_time_from_metrics",
    "goal_series",
    "outcome_mode_agrees",
    "phase_at",
    "progress_bucket",
    "push_fraction",
    "released_series",
    "snap_to_stored",
    "tilt_deg_from_quaternion",
]

BoolArr = NDArray[np.bool_]
F64 = NDArray[np.float64]
FloatArr = NDArray[np.floating[Any]]

GoalKind = Literal["place", "hold", "bin", "shelf", "stack", "push"]
_DEFAULT_ATOL_SEC: Final[float] = 1e-9


# ----------------------------------------------------------------------------- inputs / spec
@dataclass(frozen=True)
class GoalThresholds:
    """Goal thresholds read from the simulator's YAML files (never invented here)."""

    place_tol_m: float
    rest_height_tol_m: float
    rest_speed_mps: float
    hold_min_height_m: float
    lifted_height_m: float
    grasp_confirm_sec: float
    contact_loss_sec: float
    bin_footprint_margin_m: float = 0.0
    shelf_place_tol_m: float = 0.0
    shelf_rest_height_tol_m: float = 0.0
    stack_centre_tol_m: float = 0.0
    stack_rest_height_tol_m: float = 0.0
    stack_base_displacement_max_m: float = 0.0
    stack_base_tilt_max_deg: float = 0.0
    push_place_tol_m: float = 0.0
    push_success_tilt_max_deg: float = 0.0
    push_topple_tilt_deg: float = 0.0


@dataclass(frozen=True)
class GoalSpec:
    """One episode's goal: its kind, thresholds and the scene facts the kind needs.

    ``place_xy_m`` is the place point (place, shelf), the bin centre (bin) or the push target
    ``start + direction * distance`` (push); ``check_tilt`` is False for a pushed sphere.
    """

    kind: GoalKind
    thresholds: GoalThresholds
    place_xy_m: tuple[float, float] | None = None
    bin_inner_half_m: tuple[float, float] | None = None
    bin_wall_top_z_m: float | None = None
    shelf_rest_height_m: float | None = None
    stack_top_offset_m: float | None = None
    stack_rest_offset_m: float | None = None
    check_tilt: bool = True

    def __post_init__(self) -> None:
        need: dict[str, tuple[str, ...]] = {
            "place": ("place_xy_m",),
            "hold": (),
            "bin": ("place_xy_m", "bin_inner_half_m", "bin_wall_top_z_m"),
            "shelf": ("place_xy_m", "shelf_rest_height_m"),
            "stack": ("stack_top_offset_m", "stack_rest_offset_m"),
            "push": ("place_xy_m",),
        }
        for name in need[self.kind]:
            if getattr(self, name) is None:
                raise ValueError(f"goal kind {self.kind!r} needs {name}")


@dataclass(frozen=True, eq=False)
class GoalInputs:
    """The stored arrays a goal needs (``T`` samples of the 500 Hz axis, ``nb`` stack bases)."""

    time_sec: FloatArr  # shape: (T,), the stored time axis
    obj_pos_m: FloatArr  # shape: (T, 3), world frame
    obj_vel_mps: FloatArr  # shape: (T, 3), world frame, linear velocity of the free joint
    obj_tilt_deg: FloatArr  # shape: (T,), angle between the body z axis and world z
    ee_contact: BoolArr  # shape: (T,), ee_contact_flag == 1
    base_pos_m: FloatArr  # shape: (T, nb, 3), world frame
    base_tilt_deg: FloatArr  # shape: (T, nb)

    def __post_init__(self) -> None:
        n = int(np.asarray(self.time_sec).shape[0])
        checks = {
            "obj_pos_m": (np.asarray(self.obj_pos_m).shape, (n, 3)),
            "obj_vel_mps": (np.asarray(self.obj_vel_mps).shape, (n, 3)),
            "obj_tilt_deg": (np.asarray(self.obj_tilt_deg).shape, (n,)),
            "ee_contact": (np.asarray(self.ee_contact).shape, (n,)),
        }
        for name, (got, want) in checks.items():
            if got != want:
                raise ValueError(f"{name} has shape {got}, expected {want} (rows of time)")
        bp, bt = np.asarray(self.base_pos_m).shape, np.asarray(self.base_tilt_deg).shape
        if len(bp) != 3 or bp[0] != n or bp[2] != 3 or bt != bp[:2]:
            raise ValueError(f"base arrays must be (T, nb, 3) and (T, nb), got {bp} and {bt}")


# ------------------------------------------------------------------------------ predicates
def tilt_deg_from_quaternion(quat_wxyz: NDArray[np.floating[Any]]) -> F64:
    """Angle (deg) between the body z axis and world z for ``(..., 4)`` ``(w, x, y, z)``.

    ``zz = 1 - 2 (x^2 + y^2)`` of the rotation matrix; yaw independent; clamped for ``acos``.
    """
    q = np.asarray(quat_wxyz, dtype=np.float64)
    if q.shape[-1:] != (4,):
        raise ValueError(f"quaternion must have a last axis of 4, got shape {q.shape}")
    norm2 = np.sum(q * q, axis=-1)
    zz = (norm2 - 2.0 * (q[..., 1] ** 2 + q[..., 2] ** 2)) / np.where(norm2 > 0.0, norm2, 1.0)
    return np.asarray(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))), dtype=np.float64)


def _height(inputs: GoalInputs) -> F64:
    z = np.asarray(inputs.obj_pos_m, dtype=np.float64)[:, 2]
    return np.asarray(z - z[0], dtype=np.float64) if z.shape[0] else z


def ever_lifted_series(inputs: GoalInputs, lifted_height_m: float) -> BoolArr:
    """True from the first sample where the running maximum height exceeds the threshold."""
    height = _height(inputs)
    if height.shape[0] == 0:
        return np.zeros(0, dtype=np.bool_)
    return np.asarray(np.fmax.accumulate(height) > lifted_height_m, dtype=np.bool_)


def at_rest_series(inputs: GoalInputs, rest_speed_mps: float) -> BoolArr:
    """Object speed ``<= rest_speed_mps`` (NaN velocity is not at rest)."""
    speed = np.linalg.norm(np.asarray(inputs.obj_vel_mps, dtype=np.float64), axis=1)
    return np.asarray(speed <= rest_speed_mps, dtype=np.bool_)


def released_series(
    time_sec: FloatArr,
    ee_contact: BoolArr,
    *,
    grasp_confirm_sec: float,
    contact_loss_sec: float,
    atol_sec: float = _DEFAULT_ATOL_SEC,
) -> BoolArr:
    """``released(t)`` (module docs): a confirmed grasp existed, contact off long enough."""
    time = np.asarray(time_sec, dtype=np.float64)
    flag = np.asarray(ee_contact, dtype=np.bool_)
    n = int(time.shape[0])
    if flag.shape != (n,):
        raise ValueError(f"ee_contact has shape {flag.shape}, expected ({n},)")
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    step = float(np.median(np.diff(time))) if n > 1 else 0.0
    idx = np.arange(n)
    starts = flag & ~np.concatenate([[False], flag[:-1]])
    run_start = np.maximum.accumulate(np.where(starts, idx, -1))
    span = np.where(flag, time - time[np.maximum(run_start, 0)] + step, 0.0)
    grasped = np.maximum.accumulate(span) >= grasp_confirm_sec - atol_sec
    last_contact = np.maximum.accumulate(np.where(flag, time, -np.inf))
    quiet = (time - last_contact) >= contact_loss_sec - atol_sec  # +inf where never in contact
    return np.asarray(grasped & quiet & ~flag, dtype=np.bool_)


def goal_series(
    spec: GoalSpec, inputs: GoalInputs, *, atol_sec: float = _DEFAULT_ATOL_SEC
) -> BoolArr:
    """``G(t)`` at every stored sample (module docs)."""
    thr = spec.thresholds
    n = int(np.asarray(inputs.time_sec).shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.bool_)
    pos = np.asarray(inputs.obj_pos_m, dtype=np.float64)
    height = _height(inputs)
    lifted = ever_lifted_series(inputs, thr.lifted_height_m)
    if spec.kind == "hold":
        return np.asarray(
            inputs.ee_contact & lifted & (height > thr.hold_min_height_m), dtype=np.bool_
        )
    at_rest = at_rest_series(inputs, thr.rest_speed_mps)
    if spec.kind == "push":
        return _push_goal(spec, inputs, pos, at_rest)
    released = released_series(
        inputs.time_sec,
        inputs.ee_contact,
        grasp_confirm_sec=thr.grasp_confirm_sec,
        contact_loss_sec=thr.contact_loss_sec,
        atol_sec=atol_sec,
    )
    placed = lifted & released & at_rest
    if spec.kind == "place":
        err = _xy_error(pos, spec.place_xy_m)
        return np.asarray(
            placed & (err <= thr.place_tol_m) & (np.abs(height) <= thr.rest_height_tol_m),
            dtype=np.bool_,
        )
    if spec.kind == "bin":
        assert spec.place_xy_m is not None and spec.bin_inner_half_m is not None
        assert spec.bin_wall_top_z_m is not None
        hx = spec.bin_inner_half_m[0] - thr.bin_footprint_margin_m
        hy = spec.bin_inner_half_m[1] - thr.bin_footprint_margin_m
        return np.asarray(
            placed
            & (np.abs(pos[:, 0] - spec.place_xy_m[0]) <= hx)
            & (np.abs(pos[:, 1] - spec.place_xy_m[1]) <= hy)
            & (pos[:, 2] < spec.bin_wall_top_z_m),
            dtype=np.bool_,
        )
    if spec.kind == "shelf":
        assert spec.shelf_rest_height_m is not None
        return np.asarray(
            placed
            & (_xy_error(pos, spec.place_xy_m) <= thr.shelf_place_tol_m)
            & (np.abs(height - spec.shelf_rest_height_m) <= thr.shelf_rest_height_tol_m),
            dtype=np.bool_,
        )
    return _stack_goal(spec, inputs, pos, placed)


def _xy_error(pos: F64, target: tuple[float, float] | None) -> F64:
    assert target is not None
    return np.asarray(np.hypot(pos[:, 0] - target[0], pos[:, 1] - target[1]), dtype=np.float64)


def _push_goal(spec: GoalSpec, inputs: GoalInputs, pos: F64, at_rest: BoolArr) -> BoolArr:
    thr = spec.thresholds
    tilt_ok = (
        np.asarray(inputs.obj_tilt_deg, dtype=np.float64) <= thr.push_success_tilt_max_deg
        if spec.check_tilt
        else np.ones(pos.shape[0], dtype=np.bool_)
    )
    return np.asarray(
        (_xy_error(pos, spec.place_xy_m) <= thr.push_place_tol_m) & tilt_ok & at_rest,
        dtype=np.bool_,
    )


def _stack_goal(spec: GoalSpec, inputs: GoalInputs, pos: F64, placed: BoolArr) -> BoolArr:
    thr = spec.thresholds
    assert spec.stack_top_offset_m is not None and spec.stack_rest_offset_m is not None
    base = np.asarray(inputs.base_pos_m, dtype=np.float64)
    if base.shape[1] == 0:
        raise ValueError("a stack goal needs at least one base body")
    disp = np.linalg.norm(base - base[0:1], axis=2)  # (T, nb): displacement from the first sample
    tilt = np.asarray(inputs.base_tilt_deg, dtype=np.float64)
    stable = (np.fmax.accumulate(disp.max(axis=1)) < thr.stack_base_displacement_max_m) & (
        np.fmax.accumulate(tilt.max(axis=1)) < thr.stack_base_tilt_max_deg
    )
    top = base[:, -1, :]
    want_z = top[:, 2] + spec.stack_top_offset_m + spec.stack_rest_offset_m
    centre_err = np.hypot(pos[:, 0] - top[:, 0], pos[:, 1] - top[:, 1])
    return np.asarray(
        placed
        & stable
        & (centre_err <= thr.stack_centre_tol_m)
        & (np.abs(pos[:, 2] - want_z) <= thr.stack_rest_height_tol_m),
        dtype=np.bool_,
    )


# ---------------------------------------------------------------------------- completion time
def completion_index(
    goal: BoolArr, time_sec: FloatArr, *, hold_sec: float, atol_sec: float = _DEFAULT_ATOL_SEC
) -> int | None:
    """Index of the first stored time ``t*`` with ``G`` true at every stored time in
    ``[t*, min(t* + hold_sec, T_end)]`` (the window is cut at the episode end), else ``None``.
    """
    g = np.asarray(goal, dtype=np.bool_)
    time = np.asarray(time_sec, dtype=np.float64)
    if g.shape != time.shape:
        raise ValueError(f"goal and time must have the same length, got {g.shape} and {time.shape}")
    n = int(g.shape[0])
    if n == 0 or not bool(g.any()):
        return None
    end = (
        np.searchsorted(time, time + hold_sec + atol_sec, side="right") - 1
    )  # last index <= t + hold
    false_before = np.concatenate([[0], np.cumsum(~g)])  # false_before[i] = #False in g[:i]
    window_clear = (false_before[end + 1] - false_before[np.arange(n)]) == 0
    ok = np.flatnonzero(g & window_clear)
    return int(ok[0]) if ok.size else None


def snap_to_stored(time_sec: FloatArr, t_sec: float, *, max_gap_sec: float | None) -> float | None:
    """The stored time nearest to ``t_sec`` (ties: the lowest), ``None`` if too far or not finite.

    ``max_gap_sec=None`` allows half the largest stored step beyond the nearest sample; a monitor
    onset lies on the stored axis, so this only absorbs float representation noise.
    """
    t = float(t_sec)
    axis = np.asarray(time_sec, dtype=np.float64)
    if axis.shape[0] == 0 or not math.isfinite(t):
        return None
    limit = (
        (float(np.max(np.diff(axis))) / 2.0 + _DEFAULT_ATOL_SEC if axis.shape[0] > 1 else 0.0)
        if max_gap_sec is None
        else max_gap_sec
    )
    pos = int(np.searchsorted(axis, t, side="left"))
    lo, hi = max(pos - 1, 0), min(pos, axis.shape[0] - 1)
    best = lo if abs(float(axis[lo]) - t) <= abs(float(axis[hi]) - t) else hi
    return float(axis[best]) if abs(float(axis[best]) - t) <= limit else None


# ----------------------------------------------------------------------------- failure time
def failure_time_from_metrics(
    metrics: Mapping[str, float], failure_mode: str, cfg: FailureTimeConfig
) -> tuple[str, float] | None:
    """The monitor onset consistent with ``failure_mode``: ``(metric key, seconds)``.

    ``drop`` -> the earliest of drop, collapse and topple onsets; ``collision`` -> the collision
    onset; ``slip`` -> the slip onset; ``timeout``, ``none`` and anything else -> ``None``.
    Non-finite values are ignored.
    """
    keys = cfg.monitor_onsets.get(failure_mode, ())
    found = [
        (float(metrics[k]), k) for k in keys if k in metrics and math.isfinite(float(metrics[k]))
    ]
    if not found:
        return None
    value, key = min(found)
    return key, value


class _TimedToken(Protocol):
    """A detector event: ``TimedPhysicsEvent`` and ``ground_truth.StoredEvent`` both fit."""

    @property
    def t_sec(self) -> float: ...

    @property
    def token(self) -> PhysicsEventType: ...


def detector_failure_time(
    events: Sequence[_TimedToken], failure_mode: str, cfg: FailureTimeConfig
) -> tuple[PhysicsEventType, float] | None:
    """The earliest detector event consistent with ``failure_mode`` (``None`` if there is none).

    Event times are returned as given (annotation seconds, or stored seconds for stored events);
    the audit compares ER with this instead of the monitor onset because the detector is what
    is audited (ADR-0023 D-10).
    """
    tokens = set(cfg.detector_events.get(failure_mode, ()))
    hits = [(e.t_sec, e.token) for e in events if e.token in tokens]
    if not hits:
        return None
    t, token = min(hits, key=lambda h: (h[0], list(PhysicsEventType).index(h[1])))
    return token, float(t)


# ------------------------------------------------------------------------------------ progress
@dataclass(frozen=True)
class PhaseWindow:
    """An ``event_phase`` window ``[start_sec, end_sec)`` of ``annotation.json``."""

    start_sec: float
    end_sec: float
    phase: PhaseLabel


@dataclass(frozen=True)
class PushProgress:
    """Push state at a cut: fraction of the push distance covered, and whether it toppled."""

    fraction: float
    toppled: bool


@dataclass(frozen=True)
class ProgressResult:
    """Ground-truth progress bucket at a cut; ``ambiguous`` cuts have ``bucket None``."""

    bucket: ERProgress | None
    ambiguous: bool
    rule: str


def phase_at(windows: Sequence[PhaseWindow], t_sec: float, atol_sec: float) -> PhaseLabel | None:
    """Phase of the window holding ``t_sec`` (half-open, the last one closed), else ``None``."""
    if not windows or not math.isfinite(t_sec):
        return None
    last = len(windows) - 1
    for i, w in enumerate(windows):
        if i == last:
            if w.start_sec - atol_sec <= t_sec <= w.end_sec + atol_sec:
                return w.phase
        elif w.start_sec - atol_sec <= t_sec < w.end_sec - atol_sec:
            return w.phase
    return None


def push_fraction(
    start_xy_m: NDArray[np.floating[Any]],
    now_xy_m: NDArray[np.floating[Any]],
    direction_rad: float,
    distance_m: float,
) -> float:
    """``clip(d / D, 0, 1)`` with ``d`` the displacement projected on the push direction.

    A non-finite position gives 0 (nothing observable is progress); ``distance_m`` must be > 0.
    """
    if not distance_m > 0.0:
        raise ValueError(f"push distance must be > 0, got {distance_m}")
    delta = np.asarray(now_xy_m, dtype=np.float64) - np.asarray(start_xy_m, dtype=np.float64)
    if not bool(np.isfinite(delta).all()) or not math.isfinite(direction_rad):
        return 0.0
    along = float(delta[0] * math.cos(direction_rad) + delta[1] * math.sin(direction_rad))
    return float(min(1.0, max(0.0, along / distance_m)))


def progress_bucket(
    *,
    task: TaskConfig,
    cfg: ProgressConfig,
    t_cut_sec: float,
    completion_time_sec: float | None,
    windows: Sequence[PhaseWindow],
    loss_times_sec: Sequence[float],
    push: PushProgress | None,
    atol_sec: float = 1e-6,
) -> ProgressResult:
    """Ground-truth progress bucket of the last frame of a cut (ADR-0023 D-3 table).

    Rule 1: ``t_cut >= completion time`` -> the completed bucket. Otherwise ``phase`` tasks read
    the stored ``event_phase`` window containing the cut (``RELEASE`` splits on a ``GRASP_LOSS`` /
    ``OBJECT_DROP`` at or before the cut; ``RECOVERY`` is ambiguous) and ``push`` tasks use the
    pushed-distance fraction (a topple makes the cut ambiguous).

    Raises:
        GtUnavailableError: ``no_phase_window`` (no window holds the cut).
        ValueError: a ``push`` task without ``push`` state.
    """
    if completion_time_sec is not None and t_cut_sec >= completion_time_sec - atol_sec:
        return ProgressResult(cfg.completed_bucket, False, "completed")
    if task.progress == "push":
        if push is None:
            raise ValueError("a push_slide cut needs push state (fraction and toppled)")
        if push.toppled:
            return ProgressResult(None, True, "push_toppled")
        index = min(cfg.push_buckets - 1, math.floor(cfg.push_buckets * push.fraction + 1e-9))
        return ProgressResult(ERProgress.from_index(max(0, index)), False, "push_fraction")
    phase = phase_at(windows, t_cut_sec, atol_sec)
    if phase is None:
        raise GtUnavailableError("no_phase_window", f"no event_phase window holds t = {t_cut_sec}")
    if phase in cfg.ambiguous_phases:
        return ProgressResult(None, True, f"phase_{phase.value}")
    if phase is PhaseLabel.RELEASE:
        lost = any(t <= t_cut_sec + atol_sec for t in loss_times_sec)
        bucket = cfg.release_lost_bucket if lost else cfg.release_kept_bucket
        return ProgressResult(bucket, False, "release_lost" if lost else "release_kept")
    return ProgressResult(cfg.phase_buckets[phase], False, f"phase_{phase.value}")


# ------------------------------------------------------------------------------ outcome mapping
def er_outcome_failure_modes(er: EROutcome, cfg: OutcomeConfig) -> frozenset[str]:
    """``FailureMode`` values ER's ``er`` agrees with (``unclear``: none)."""
    return frozenset(cfg.er_to_failure_modes[er])


def failure_mode_er_outcomes(failure_mode: str, cfg: OutcomeConfig) -> frozenset[EROutcome]:
    """ER outcomes that agree with ``failure_mode`` (``divergence`` and unknown modes: none)."""
    return frozenset(o for o, modes in cfg.er_to_failure_modes.items() if failure_mode in modes)


def outcome_mode_agrees(er: EROutcome, failure_mode: str, cfg: OutcomeConfig) -> bool | None:
    """Whether ER's outcome agrees with the failure mode; ``None`` for ``unclear`` (no answer)."""
    if er is EROutcome.unclear:
        return None
    return failure_mode in cfg.er_to_failure_modes[er]


def binary_outcome_correct(er: EROutcome, task_success: bool) -> bool:
    """Binary accuracy item: success iff ER says ``success``; ``unclear`` counts as wrong."""
    if er is EROutcome.unclear:
        return False
    return (er is EROutcome.success) == task_success
