"""Post-hoc physics-event detector (CLAUDE.md 4.4 item 1): hysteresis over stored arrays.

L3 (``pipeline``): imports ``schemas``, numpy/scipy/numba/yaml and the private
``pipeline._events`` kernels only. It is the array-only counterpart of the simulator's online
outcome monitor (``sim.controllers.outcomes``): same vocabulary of failure physics, but derived
from the stored ``contact_summary (T, 8)`` and ``canonical (T, 16)`` arrays, so any episode in the
data lake can be annotated (and re-annotated) without MuJoCo.

Inputs (all float, ``T`` samples at the stored 500 Hz; times come from ``time``, never from
index arithmetic, invariant 2):

* ``contact_summary`` columns ``schemas.raw.CONTACT_SUMMARY_COLUMNS``; ``canonical`` columns
  ``schemas.raw.CANONICAL_CHANNELS``; optional ``qpos (T, nq)`` plus :class:`JointLimits`.

Event times are seconds since the first sample (``time - time[0]``) and are always actual sample
times, hence in ``[0, time[-1] - time[0]]``. Runs still open at the end of the data produce their
start event but no end event and are judged on the observed part only (so a run that is still
growing when the data stops can be promoted by more data); a recording that ends quiescent is
therefore unaffected by appending a constant tail.

Per-token definition and ``magnitude`` unit (thresholds: ``configs/pipeline/physics_events.yaml``):

==================== ========================================================= =================
token                rule (all with enter/exit hysteresis, merge gap, min dur)  magnitude unit
==================== ========================================================= =================
CONTACT_START        gripper-object contact (``ee_contact_flag``) run starts    N: peak total
                                                                                normal force in
                                                                                the first
                                                                                ``confirm_sec``
CONTACT_END          that run ends (not emitted for an open run)                s: run duration
FORCE_SPIKE_Z        excess of ``total_normal_force_n`` over its running-       N: absolute total
                     median baseline; time = peak sample                        normal force at
                                                                                the peak
FORCE_SPIKE_X / _Y   same on ``total_tangent_force_n``; axis = dominant         N: absolute total
                     horizontal EE-velocity axis over the spike (see below)     tangent force at
                                                                                the peak
TANGENTIAL_SLIP      ``max_slip_vel_mps`` run whose accumulated slide           m/s: peak slip
                     distance (integral of the slip speed) >= ``min_slide_m``   velocity in run
GRASP_ACQUIRED       contact run lasting ``confirm_sec`` with mean total        N: mean total
                     normal force >= ``min_mean_normal_force_n``; time =        normal force over
                     onset + ``confirm_sec``                                    the window
GRASP_LOSS           a grasp's contact ends and is not a deliberate release     m/s: peak slip
                     (EE raised > ``release_max_height_m`` above its release    velocity in the
                     support, EE still moving, or a slip run just before)       lookback window
OBJECT_DROP          a grasp ends with the EE >= ``drop_min_height_m`` above    m: EE height above
                     its release support (object released in the air; the      grasp onset
                     raised support counts only for a deliberate release)
COLLISION_UNEXPECTED run of the stored ``unexpected_collision_flag``            N: peak single-
                                                                                contact normal
                                                                                force in the run
TORQUE_SATURATION    ``max_torque_load_ratio`` run at the actuator bound        ratio (unitless):
                                                                                peak in the run
JOINT_LIMIT_HIT      a joint within ``enter_margin_rad`` of a limit             rad: depth beyond
                                                                                the enter margin
==================== ========================================================= =================

What the stored arrays can and cannot say about force *direction* (honest limitation). Neither
``contact_summary`` nor ``canonical`` stores a per-axis force: ``total_normal_force_n`` and
``total_tangent_force_n`` are sums of magnitudes over contacts in each contact's own frame.
``FORCE_SPIKE_Z`` is therefore "a spike of the total normal force" (the contact normals of the
table and of top-down grasps are world z), and ``FORCE_SPIKE_X`` / ``FORCE_SPIKE_Y`` are "a spike
of the total tangential force, attributed to the world horizontal axis along which the end
effector moves fastest over the spike" (mean ``|ee_lin_vel_x|`` vs ``|ee_lin_vel_y|``). This is a
motion-direction proxy, not a measured force component; a tangential spike while the horizontal
EE speed is below ``axis_min_speed_mps`` has no defensible horizontal axis and is not emitted
(``TANGENTIAL_SLIP`` covers sliding contacts).

Release support (ADR-0021 addendum D-068). The release height of a grasp is the EE height at
contact end relative to its height at grasp onset, ``h`` (trapezoid integral of ``ee_lin_vel_z``
over the time axis relative to the first sample). Legacy rule (no support given, every legacy
episode): the support is the surface the object was grasped from, so the clearance is ``h``. A
scene-place episode (``bin_place``, ``shelf_place``, ``stack``) may pass ``support_height_m`` =
height of its place support above that grasp surface; the object may then also rest on the
support, so for a DELIBERATE release the clearance is ``min(h, |h - support_height_m|)``: a
release within the thresholds of EITHER resting level is a put-down, a release far from both (in
the air during the lift or transit, or high above the support) is still ``GRASP_LOSS`` /
``OBJECT_DROP``. A release is deliberate when the detector's own put-down evidence holds: EE speed
over ``release_speed_window_sec`` <= ``release_max_ee_speed_mps`` and no slip run within
``loss_lookback_sec`` before the contact end. Any other grasp end (the object slipping out while
the EE moves, e.g. mid-lift exactly as it passes the support height) keeps the legacy clearance
``h`` (review P6-RV). Without a support the code path and results are the legacy ones. Clearance
comparisons carry a fixed float tolerance
``HEIGHT_ATOL_M`` (1 nm) so the verdict does not depend on rounding of the time axis (a constant
offset of ``time`` changes ``time - time[0]`` by a few ulps). The slip slide-distance comparison
carries ``SLIDE_ATOL_M`` (1 nm) for the same reason (G6-8). Duration, gap and window-edge
comparisons use the axis tolerance ``tol_sec`` (a quarter step) of
:mod:`robosearch.pipeline._events.kernels`.

Guards (explicit, tested): ``T == 0`` and ``T == 1`` return no events (no interval can be
judged); NaN/inf in ``time``, ``contact_summary``, ``canonical`` (or ``qpos`` when used) raises
:class:`ValueError` (a poisoned rollout must not get plausible events); a non-increasing ``time``
raises; constant signals produce no events; arrays are never mutated.

Determinism: same arrays + config give the same list, sorted like
:func:`robosearch.schemas.events.render_event_sequence` (``t_sec``, then vocabulary order).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Protocol, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from scipy import ndimage  # pyright: ignore[reportMissingTypeStubs]

from robosearch.pipeline._events.kernels import (
    RunSet,
    TimeAxis,
    hysteresis_mask,
    merge_and_filter,
    runs_of,
)
from robosearch.pipeline._events.timing import EVENT_TIME_ATOL_SEC
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "HEIGHT_ATOL_M",
    "SLIDE_ATOL_M",
    "JointLimits",
    "PhysicsEventConfig",
    "TelemetrySource",
    "default_physics_event_config",
    "detect_episode_events",
    "detect_physics_events",
    "events_in_window",
    "load_physics_event_config",
]

F64 = NDArray[np.float64]
FloatArray = NDArray[np.floating[Any]]

_CS: Final = {name: i for i, name in enumerate(CONTACT_SUMMARY_COLUMNS)}
_CH: Final = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
_TOKEN_ORDER: Final[dict[PhysicsEventType, int]] = {t: i for i, t in enumerate(PhysicsEventType)}

_median_filter = cast("Callable[..., F64]", ndimage.median_filter)  # pyright: ignore[reportUnknownMemberType]

_COL_TOTAL_NORMAL: Final[int] = _CS["total_normal_frc_n"]
_COL_TOTAL_TANGENT: Final[int] = _CS["total_tangent_frc_n"]
_COL_SLIP: Final[int] = _CS["max_slip_vel_mps"]
_COL_MAX_NORMAL: Final[int] = _CS["max_normal_frc_n"]
_COL_EE_CONTACT: Final[int] = _CS["ee_contact_flag"]
_COL_UNEXPECTED: Final[int] = _CS["unexpected_collision_flag"]
_CH_EE_VEL: Final[slice] = slice(_CH["ee_lin_vel_x"], _CH["ee_lin_vel_z"] + 1)
_CH_EE_VEL_Z: Final[int] = _CH["ee_lin_vel_z"]
_CH_TORQUE_MAX: Final[int] = _CH["max_torque_load_ratio"]

HEIGHT_ATOL_M: Final[float] = 1e-9
"""Float tolerance (m) of the release-clearance comparisons of GRASP_LOSS / OBJECT_DROP.

The clearance is integrated over ``time - time[0]``; a constant offset of the stored ``time``
perturbs that axis by a few ulps (~1e-14 s at 64 s), which moves a clearance lying exactly on a
threshold (e.g. 0.5 m/s held for 0.1 s = 0.05 m) by ~1e-12 m. A clearance within 1 nm of a
threshold counts as reaching it (``>= drop - atol``, ``> release + atol``), far below any physical
resolution of the 500 Hz data.
"""

SLIDE_ATOL_M: Final[float] = 1e-9
"""Float tolerance (m) of the TANGENTIAL_SLIP slide-distance comparison (``>= min_slide_m``).

The slide distance is ``sum(slip * dt)`` over the run, with ``dt`` the steps of ``time - time[0]``.
Those steps are the nominal timestep only up to a few ulps (``arange * 0.002`` already; more so on
a constant offset of ``time``, ~1e-14 s at 128 s), so a slide lying exactly on the threshold (e.g.
1.0 m/s for 3 samples = 0.006 m) lands randomly on either side of it by ~1e-14 m. A slide within
1 nm of ``min_slide_m`` counts as reaching it (G6-8), far below any physical resolution.
"""


# --------------------------------------------------------------------------------------- config
class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _RunRules(_Frozen):
    min_duration_sec: FiniteFloat = Field(ge=0.0)
    merge_gap_sec: FiniteFloat = Field(ge=0.0)


class ContactConfig(_RunRules):
    """CONTACT_START / CONTACT_END (``ee_contact_flag`` runs)."""

    enter_flag: FiniteFloat
    exit_flag: FiniteFloat

    @model_validator(mode="after")
    def _hysteresis(self) -> ContactConfig:
        _check_band("contact", self.enter_flag, self.exit_flag)
        return self


class GraspConfig(_Frozen):
    """GRASP_ACQUIRED / GRASP_LOSS / OBJECT_DROP."""

    confirm_sec: FiniteFloat = Field(gt=0.0)
    min_mean_normal_force_n: FiniteFloat = Field(ge=0.0)
    release_max_ee_speed_mps: FiniteFloat = Field(ge=0.0)
    release_speed_window_sec: FiniteFloat = Field(ge=0.0)
    loss_lookback_sec: FiniteFloat = Field(ge=0.0)
    release_max_height_m: FiniteFloat = Field(ge=0.0)
    drop_min_height_m: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _heights(self) -> GraspConfig:
        if self.drop_min_height_m < self.release_max_height_m:
            raise ValueError("grasp: drop_min_height_m must be >= release_max_height_m")
        return self


class ForceSpikeConfig(_RunRules):
    """FORCE_SPIKE_X / Y / Z (excess over a running-median baseline)."""

    baseline_window_sec: FiniteFloat = Field(gt=0.0)
    normal_enter_n: FiniteFloat = Field(gt=0.0)
    normal_exit_n: FiniteFloat = Field(gt=0.0)
    tangent_enter_n: FiniteFloat = Field(gt=0.0)
    tangent_exit_n: FiniteFloat = Field(gt=0.0)
    axis_min_speed_mps: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _hysteresis(self) -> ForceSpikeConfig:
        _check_band("force_spike.normal", self.normal_enter_n, self.normal_exit_n)
        _check_band("force_spike.tangent", self.tangent_enter_n, self.tangent_exit_n)
        return self


class SlipConfig(_RunRules):
    """TANGENTIAL_SLIP."""

    enter_mps: FiniteFloat = Field(gt=0.0)
    exit_mps: FiniteFloat = Field(gt=0.0)
    min_slide_m: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _hysteresis(self) -> SlipConfig:
        _check_band("tangential_slip", self.enter_mps, self.exit_mps)
        return self


class CollisionConfig(_RunRules):
    """COLLISION_UNEXPECTED (``unexpected_collision_flag`` runs)."""

    enter_flag: FiniteFloat
    exit_flag: FiniteFloat

    @model_validator(mode="after")
    def _hysteresis(self) -> CollisionConfig:
        _check_band("collision", self.enter_flag, self.exit_flag)
        return self


class TorqueConfig(_RunRules):
    """TORQUE_SATURATION."""

    enter_ratio: FiniteFloat = Field(gt=0.0)
    exit_ratio: FiniteFloat = Field(gt=0.0)

    @model_validator(mode="after")
    def _hysteresis(self) -> TorqueConfig:
        _check_band("torque_saturation", self.enter_ratio, self.exit_ratio)
        return self


class JointLimitConfig(_RunRules):
    """JOINT_LIMIT_HIT."""

    enter_margin_rad: FiniteFloat = Field(ge=0.0)
    exit_margin_rad: FiniteFloat = Field(ge=0.0)

    @model_validator(mode="after")
    def _hysteresis(self) -> JointLimitConfig:
        if self.exit_margin_rad < self.enter_margin_rad:
            raise ValueError("joint_limit: exit_margin_rad must be >= enter_margin_rad")
        return self


def _check_band(name: str, enter: float, exit_: float) -> None:
    if exit_ > enter:
        raise ValueError(f"{name}: exit threshold ({exit_}) must be <= enter threshold ({enter})")


class PhysicsEventConfig(_Frozen):
    """All thresholds of the detector (``configs/pipeline/physics_events.yaml``; no defaults)."""

    contact: ContactConfig
    grasp: GraspConfig
    force_spike: ForceSpikeConfig
    tangential_slip: SlipConfig
    collision: CollisionConfig
    torque_saturation: TorqueConfig
    joint_limit: JointLimitConfig


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above physics_events.py")


DEFAULT_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "physics_events.yaml"


def load_physics_event_config(path: str | Path = DEFAULT_CONFIG_PATH) -> PhysicsEventConfig:
    """Parse and validate a physics-event YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return PhysicsEventConfig.model_validate(cast("Mapping[str, object]", raw))


@lru_cache(maxsize=1)
def default_physics_event_config() -> PhysicsEventConfig:
    """The shipped ``configs/pipeline/physics_events.yaml`` (parsed once)."""
    return load_physics_event_config(DEFAULT_CONFIG_PATH)


# ------------------------------------------------------------------------------------ joint limits
@dataclass(frozen=True)
class JointLimits:
    """Position limits of the limited joints, as columns of ``qpos`` (``rad`` for hinge joints)."""

    qpos_index: NDArray[np.int64]  # shape: (J,), column of each limited joint in qpos
    lower_rad: F64  # shape: (J,)
    upper_rad: F64  # shape: (J,)

    def __post_init__(self) -> None:
        j = self.qpos_index.shape[0]
        if (
            self.qpos_index.ndim != 1
            or self.lower_rad.shape != (j,)
            or self.upper_rad.shape != (j,)
        ):
            raise ValueError("qpos_index, lower_rad and upper_rad must be 1-D of equal length")
        if not (np.isfinite(self.lower_rad).all() and np.isfinite(self.upper_rad).all()):
            raise ValueError("joint limits must be finite (omit unlimited joints)")
        if bool((self.lower_rad >= self.upper_rad).any()):
            raise ValueError("every joint needs lower_rad < upper_rad")
        if bool((self.qpos_index < 0).any()):
            raise ValueError("qpos_index must be non-negative")


# ------------------------------------------------------------------------------------- core input
@dataclass(frozen=True)
class _Signals:
    axis: TimeAxis
    cs: F64  # shape: (T, 8)
    can: F64  # shape: (T, 16)

    @property
    def n(self) -> int:
        return self.axis.n


def _as_float(arr: FloatArray) -> F64:
    return np.asarray(arr, dtype=np.float64)


def _validate(
    time: FloatArray, contact_summary: FloatArray, canonical: FloatArray
) -> tuple[F64, F64, F64]:
    t = _as_float(time)
    cs = _as_float(contact_summary)
    can = _as_float(canonical)
    if t.ndim != 1:
        raise ValueError(f"time must be 1-D, got shape {t.shape}")
    n = t.shape[0]
    if cs.shape != (n, len(CONTACT_SUMMARY_COLUMNS)):
        raise ValueError(
            f"contact_summary must have shape ({n}, {len(CONTACT_SUMMARY_COLUMNS)}), got {cs.shape}"
        )
    if can.shape != (n, C_CANON):
        raise ValueError(f"canonical must have shape ({n}, {C_CANON}), got {can.shape}")
    for name, arr in (("time", t), ("contact_summary", cs), ("canonical", can)):
        if not bool(np.isfinite(arr).all()):
            raise ValueError(f"{name} contains NaN/inf; refusing to annotate a poisoned episode")
    if n > 1 and not bool((np.diff(t) > 0.0).all()):
        raise ValueError("time must be strictly increasing")
    return t, cs, can


def _ev(t_sec: float, token: PhysicsEventType, magnitude: float) -> TimedPhysicsEvent:
    return TimedPhysicsEvent(t_sec=max(0.0, float(t_sec)), token=token, magnitude=float(magnitude))


def _sorted(events: Iterable[TimedPhysicsEvent]) -> list[TimedPhysicsEvent]:
    return sorted(events, key=lambda e: (e.t_sec, _TOKEN_ORDER[e.token]))


def _runs(
    signal: F64,
    enter: float,
    leave: float,
    axis: TimeAxis,
    *,
    min_duration_sec: float,
    merge_gap_sec: float,
) -> RunSet:
    return merge_and_filter(
        runs_of(hysteresis_mask(signal, enter, leave)),
        axis,
        merge_gap_sec=merge_gap_sec,
        min_duration_sec=min_duration_sec,
    )


def _pairs(runs: RunSet) -> list[tuple[int, int]]:
    return list(zip(runs.starts.tolist(), runs.stops.tolist(), strict=True))


# ----------------------------------------------------------------------------------- detectors
def _slip_runs(sig: _Signals, cfg: PhysicsEventConfig) -> RunSet:
    """Hysteresis slip runs whose accumulated slide distance reaches ``min_slide_m``."""
    c = cfg.tangential_slip
    slip = sig.cs[:, _COL_SLIP]
    runs = _runs(
        slip,
        c.enter_mps,
        c.exit_mps,
        sig.axis,
        min_duration_sec=c.min_duration_sec,
        merge_gap_sec=c.merge_gap_sec,
    )
    if runs.size == 0:
        return runs
    cum = np.concatenate(([0.0], np.cumsum(slip * sig.axis.dt)))  # slide distance, m
    slide_m = cum[runs.stops] - cum[runs.starts]
    keep = slide_m >= c.min_slide_m - SLIDE_ATOL_M
    return RunSet(runs.starts[keep], runs.stops[keep])


def _slip_events(sig: _Signals, runs: RunSet) -> list[TimedPhysicsEvent]:
    slip = sig.cs[:, _COL_SLIP]
    return [
        _ev(sig.axis.time[a], PhysicsEventType.TANGENTIAL_SLIP, float(slip[a:b].max()))
        for a, b in _pairs(runs)
    ]


def _grasp_events(
    sig: _Signals,
    cfg: PhysicsEventConfig,
    slip_runs: RunSet,
    support_height_m: float | None = None,
) -> list[TimedPhysicsEvent]:
    """CONTACT_*, GRASP_ACQUIRED, GRASP_LOSS and OBJECT_DROP from the gripper-contact runs
    (``support_height_m``: see "Release support" in the module docstring)."""
    ax, cs, can = sig.axis, sig.cs, sig.can
    cc, gc = cfg.contact, cfg.grasp
    runs = _runs(
        cs[:, _COL_EE_CONTACT],
        cc.enter_flag,
        cc.exit_flag,
        ax,
        min_duration_sec=cc.min_duration_sec,
        merge_gap_sec=cc.merge_gap_sec,
    )
    normal = cs[:, _COL_TOTAL_NORMAL]
    speed = np.linalg.norm(can[:, _CH_EE_VEL], axis=1)  # m/s, world
    # EE height change since the first sample (m, world z): trapezoid integral of ee_lin_vel_z.
    z_m = np.concatenate(
        (
            [0.0],
            np.cumsum(0.5 * (can[1:, _CH_EE_VEL_Z] + can[:-1, _CH_EE_VEL_Z]) * np.diff(ax.time)),
        )
    )
    n = sig.n
    out: list[TimedPhysicsEvent] = []
    for a, b in _pairs(runs):
        t0 = float(ax.time[a])
        w = int(np.searchsorted(ax.time, t0 + gc.confirm_sec - ax.tol_sec, side="left"))
        w = min(max(w, a + 1), b)  # confirmation window = samples [a, w)
        out.append(_ev(t0, PhysicsEventType.CONTACT_START, float(normal[a:w].max())))
        closed = b < n
        if closed:
            duration = float(ax.t_ext[b] - ax.t_ext[a])
            out.append(_ev(ax.time[b], PhysicsEventType.CONTACT_END, duration))
        confirmed = float(ax.t_ext[b] - ax.t_ext[a]) + ax.tol_sec >= gc.confirm_sec
        mean_n = float(normal[a:w].mean())
        if not (confirmed and mean_n >= gc.min_mean_normal_force_n):
            continue
        out.append(_ev(ax.time[min(w, n - 1)], PhysicsEventType.GRASP_ACQUIRED, mean_n))
        if not closed:
            continue
        t_end = float(ax.time[b])
        speed_lo = min(
            max(int(np.searchsorted(ax.time, t_end - gc.release_speed_window_sec - ax.tol_sec)), a),
            b - 1,
        )
        ee_speed = float(speed[speed_lo:b].max())
        look_lo = min(
            max(int(np.searchsorted(ax.time, t_end - gc.loss_lookback_sec - ax.tol_sec)), a), b - 1
        )
        slip_recent = bool(np.any((slip_runs.stops > look_lo) & (slip_runs.starts < b)))
        # A deliberate release: the EE (nearly) stopped and no slip just before the contact end.
        deliberate = not slip_recent and ee_speed <= gc.release_max_ee_speed_mps
        height_m = float(z_m[b - 1] - z_m[a])
        clearance_m = (
            min(height_m, abs(height_m - support_height_m))
            if support_height_m is not None and deliberate
            else height_m
        )
        dropped = clearance_m >= gc.drop_min_height_m - HEIGHT_ATOL_M
        raised = clearance_m > gc.release_max_height_m + HEIGHT_ATOL_M
        if raised or not deliberate:
            out.append(
                _ev(t_end, PhysicsEventType.GRASP_LOSS, float(cs[look_lo:b, _COL_SLIP].max()))
            )
        if dropped:
            out.append(_ev(t_end, PhysicsEventType.OBJECT_DROP, height_m))
    return out


def _force_spike_events(sig: _Signals, cfg: PhysicsEventConfig) -> list[TimedPhysicsEvent]:
    """FORCE_SPIKE_Z (normal) and FORCE_SPIKE_X / Y (tangential, axis by EE motion)."""
    c = cfg.force_spike
    ax = sig.axis
    size = max(3, round(c.baseline_window_sec / ax.step_sec) | 1)  # odd, in samples
    out: list[TimedPhysicsEvent] = []
    channels = (
        (_COL_TOTAL_NORMAL, c.normal_enter_n, c.normal_exit_n, False),
        (_COL_TOTAL_TANGENT, c.tangent_enter_n, c.tangent_exit_n, True),
    )
    for col, enter, leave, horizontal in channels:
        force = sig.cs[:, col]
        baseline = _median_filter(force, size=size, mode="nearest")
        excess = force - baseline
        runs = _runs(
            excess,
            enter,
            leave,
            ax,
            min_duration_sec=c.min_duration_sec,
            merge_gap_sec=c.merge_gap_sec,
        )
        for a, b in _pairs(runs):
            peak = a + int(np.argmax(excess[a:b]))
            t_peak = float(ax.time[peak])
            if not horizontal:
                out.append(_ev(t_peak, PhysicsEventType.FORCE_SPIKE_Z, float(force[peak])))
                continue
            vx, vy = (
                np.abs(sig.can[a:b, _CH["ee_lin_vel_x"]]).mean(),
                np.abs(sig.can[a:b, _CH["ee_lin_vel_y"]]).mean(),
            )
            if max(float(vx), float(vy)) < c.axis_min_speed_mps:
                continue
            token = PhysicsEventType.FORCE_SPIKE_X if vx >= vy else PhysicsEventType.FORCE_SPIKE_Y
            out.append(_ev(t_peak, token, float(force[peak])))
    return out


def _collision_events(sig: _Signals, cfg: PhysicsEventConfig) -> list[TimedPhysicsEvent]:
    c = cfg.collision
    runs = _runs(
        sig.cs[:, _COL_UNEXPECTED],
        c.enter_flag,
        c.exit_flag,
        sig.axis,
        min_duration_sec=c.min_duration_sec,
        merge_gap_sec=c.merge_gap_sec,
    )
    peak = sig.cs[:, _COL_MAX_NORMAL]
    return [
        _ev(sig.axis.time[a], PhysicsEventType.COLLISION_UNEXPECTED, float(peak[a:b].max()))
        for a, b in _pairs(runs)
    ]


def _torque_events(sig: _Signals, cfg: PhysicsEventConfig) -> list[TimedPhysicsEvent]:
    c = cfg.torque_saturation
    ratio = sig.can[:, _CH_TORQUE_MAX]
    runs = _runs(
        ratio,
        c.enter_ratio,
        c.exit_ratio,
        sig.axis,
        min_duration_sec=c.min_duration_sec,
        merge_gap_sec=c.merge_gap_sec,
    )
    return [
        _ev(sig.axis.time[a], PhysicsEventType.TORQUE_SATURATION, float(ratio[a:b].max()))
        for a, b in _pairs(runs)
    ]


def _joint_limit_events(
    sig: _Signals, cfg: PhysicsEventConfig, qpos: F64, limits: JointLimits
) -> list[TimedPhysicsEvent]:
    c = cfg.joint_limit
    if qpos.ndim != 2 or qpos.shape[0] != sig.n:
        raise ValueError(f"qpos must have shape ({sig.n}, nq), got {qpos.shape}")
    if limits.qpos_index.size and int(limits.qpos_index.max()) >= qpos.shape[1]:
        raise ValueError("joint_limits.qpos_index exceeds the qpos columns")
    if not bool(np.isfinite(qpos).all()):
        raise ValueError("qpos contains NaN/inf; refusing to annotate a poisoned episode")
    out: list[TimedPhysicsEvent] = []
    for col, lo, hi in zip(
        limits.qpos_index.tolist(),
        limits.lower_rad.tolist(),
        limits.upper_rad.tolist(),
        strict=True,
    ):
        q = qpos[:, col]
        closeness = -np.minimum(q - lo, hi - q)  # -(distance to the nearest limit), rad
        runs = _runs(
            closeness,
            -c.enter_margin_rad,
            -c.exit_margin_rad,
            sig.axis,
            min_duration_sec=c.min_duration_sec,
            merge_gap_sec=c.merge_gap_sec,
        )
        for a, b in _pairs(runs):
            depth = c.enter_margin_rad + float(closeness[a:b].max())
            out.append(_ev(sig.axis.time[a], PhysicsEventType.JOINT_LIMIT_HIT, depth))
    return out


# ------------------------------------------------------------------------------------- public API
def detect_physics_events(
    time: FloatArray,
    contact_summary: FloatArray,
    canonical: FloatArray,
    *,
    config: PhysicsEventConfig | None = None,
    qpos: FloatArray | None = None,
    joint_limits: JointLimits | None = None,
    support_height_m: float | None = None,
) -> list[TimedPhysicsEvent]:
    """Detect the physics events of one episode from its stored arrays.

    Args:
        time: ``(T,)`` strictly increasing stored times (s); returned event times are relative to
            ``time[0]``.
        contact_summary: ``(T, 8)`` ``schemas.raw.CONTACT_SUMMARY_COLUMNS`` at the same rows.
        canonical: ``(T, 16)`` ``schemas.raw.CANONICAL_CHANNELS`` at the same rows.
        config: thresholds; ``None`` loads ``configs/pipeline/physics_events.yaml``.
        qpos: ``(T, nq)`` joint positions; with ``joint_limits`` enables ``JOINT_LIMIT_HIT``.
        joint_limits: limits of the limited joints as ``qpos`` columns.
        support_height_m: height (m) of the place support above the surface the object is grasped
            from (scene-place scenario episodes only); ``None`` = the legacy release rule (see
            "Release support" in the module docstring).

    Returns:
        Events sorted by ``(t_sec, vocabulary order)``; empty for ``T < 2``.

    Raises:
        ValueError: shape mismatch, non-increasing ``time``, or NaN/inf in any input array;
            ``qpos`` and ``joint_limits`` given only one of the two; a non-finite
            ``support_height_m``.
    """
    cfg = default_physics_event_config() if config is None else config
    if (qpos is None) != (joint_limits is None):
        raise ValueError("qpos and joint_limits must be given together")
    if support_height_m is not None and not np.isfinite(support_height_m):
        raise ValueError(f"support_height_m must be finite, got {support_height_m}")
    t, cs, can = _validate(time, contact_summary, canonical)
    if t.shape[0] < 2:
        return []
    sig = _Signals(TimeAxis.from_time(t), cs, can)
    slip_runs = _slip_runs(sig, cfg)
    events = [
        *_grasp_events(sig, cfg, slip_runs, support_height_m),
        *_slip_events(sig, slip_runs),
        *_force_spike_events(sig, cfg),
        *_collision_events(sig, cfg),
        *_torque_events(sig, cfg),
    ]
    if qpos is not None and joint_limits is not None:
        events.extend(_joint_limit_events(sig, cfg, _as_float(qpos), joint_limits))
    return _sorted(events)


class TelemetrySource(Protocol):
    """What :func:`detect_episode_events` needs of a ``storage.zarr_store.TelemetryReader``."""

    @property
    def time(self) -> F64: ...

    def read_array(self, name: str) -> NDArray[Any]: ...


def detect_episode_events(
    source: TelemetrySource | Mapping[str, NDArray[Any]],
    config: PhysicsEventConfig | None = None,
    *,
    joint_limits: JointLimits | None = None,
    support_height_m: float | None = None,
) -> list[TimedPhysicsEvent]:
    """:func:`detect_physics_events` on a ``TelemetryReader`` or a mapping of arrays.

    A mapping needs the keys ``time``, ``contact_summary``, ``canonical`` (and ``qpos`` when
    ``joint_limits`` is given). A reader is asked only for the arrays it needs (``qpos`` only with
    ``joint_limits``).
    """
    if isinstance(source, Mapping):
        arrays = source

        def get(name: str) -> NDArray[Any]:
            if name not in arrays:
                raise KeyError(f"array {name!r} missing from the telemetry mapping")
            return arrays[name]

        time = get("time")
    else:
        reader = source

        def get(name: str) -> NDArray[Any]:
            return reader.read_array(name)

        time = reader.time
    return detect_physics_events(
        np.asarray(time, dtype=np.float64),
        get("contact_summary"),
        get("canonical"),
        config=config,
        qpos=get("qpos") if joint_limits is not None else None,
        joint_limits=joint_limits,
        support_height_m=support_height_m,
    )


def events_in_window(
    events: Iterable[TimedPhysicsEvent],
    start_sec: float,
    end_sec: float,
    *,
    closed_end: bool = False,
    atol_sec: float = EVENT_TIME_ATOL_SEC,
) -> list[TimedPhysicsEvent]:
    """Events with ``start_sec - atol <= t_sec < end_sec - atol`` (input order preserved).

    The window is half-open and both bounds are shifted by ``-atol_sec`` (see
    :mod:`robosearch.pipeline._events.timing`), so an event whose raw float time is a few ulps below
    the microsecond-grid bound it was rounded to still belongs to the window that starts there, and
    to no other. ``closed_end=True`` (the final window of an episode) accepts
    ``t_sec <= end_sec + atol_sec`` instead, so an event on the last sample is kept.

    Raises:
        ValueError: non-finite bounds, ``end_sec < start_sec`` or a bad ``atol_sec``.
    """
    if not (np.isfinite(start_sec) and np.isfinite(end_sec)):
        raise ValueError(f"window bounds must be finite, got [{start_sec}, {end_sec})")
    if end_sec < start_sec:
        raise ValueError(f"end_sec ({end_sec}) must be >= start_sec ({start_sec})")
    if not (np.isfinite(atol_sec) and atol_sec >= 0.0):
        raise ValueError(f"atol_sec must be finite and >= 0, got {atol_sec}")
    lo = start_sec - atol_sec
    if closed_end:
        hi = end_sec + atol_sec
        return [e for e in events if lo <= e.t_sec <= hi]
    hi = end_sec - atol_sec
    return [e for e in events if lo <= e.t_sec < hi]
