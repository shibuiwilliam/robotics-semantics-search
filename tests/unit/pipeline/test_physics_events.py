"""Physics-event detector: per-token detection, no chatter, guards, properties (P2-02)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.pipeline._events.kernels import (
    RunSet,
    TimeAxis,
    hysteresis_mask,
    merge_and_filter,
    runs_of,
)
from robosearch.pipeline.physics_events import (
    DEFAULT_CONFIG_PATH,
    JointLimits,
    PhysicsEventConfig,
    default_physics_event_config,
    detect_episode_events,
    detect_physics_events,
    events_in_window,
    load_physics_event_config,
)
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent, render_event_sequence
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS

DT = 0.002
CS = {name: i for i, name in enumerate(CONTACT_SUMMARY_COLUMNS)}
CH = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
TOKENS = list(PhysicsEventType)
Tok = PhysicsEventType


class Episode:
    """A hand-built episode of zero arrays at 500 Hz."""

    def __init__(self, seconds: float, *, t0: float = 0.0) -> None:
        n = round(seconds / DT)
        self.time: NDArray[np.float64] = t0 + np.arange(n, dtype=np.float64) * DT
        self.cs: NDArray[np.float64] = np.zeros((n, len(CONTACT_SUMMARY_COLUMNS)))
        self.can: NDArray[np.float64] = np.zeros((n, C_CANON))

    def span(self, t0: float, t1: float) -> slice:
        return slice(round(t0 / DT), round(t1 / DT))

    def set_cs(self, name: str, t0: float, t1: float, value: float) -> None:
        self.cs[self.span(t0, t1), CS[name]] = value

    def set_can(self, name: str, t0: float, t1: float, value: float) -> None:
        self.can[self.span(t0, t1), CH[name]] = value

    def grasp(self, t0: float, t1: float, force_n: float = 10.0) -> None:
        self.set_cs("ee_contact_flag", t0, t1, 1.0)
        self.set_cs("total_normal_frc_n", t0, t1, force_n)

    def run(self, **kwargs: Any) -> list[TimedPhysicsEvent]:
        return detect_physics_events(self.time, self.cs, self.can, **kwargs)


def tokens(events: list[TimedPhysicsEvent]) -> list[Tok]:
    return [e.token for e in events]


def only(events: list[TimedPhysicsEvent], token: Tok) -> list[TimedPhysicsEvent]:
    return [e for e in events if e.token is token]


# ------------------------------------------------------------------------------ clean signals
def test_clean_episode_has_no_events() -> None:
    assert Episode(5.0).run() == []


def test_constant_nonzero_signals_have_no_events() -> None:
    ep = Episode(4.0)
    ep.cs[:, CS["total_normal_frc_n"]] = 12.0
    ep.cs[:, CS["max_normal_frc_n"]] = 6.0
    ep.can[:, CH["total_normal_force_n"]] = 12.0
    ep.can[:, CH["max_torque_load_ratio"]] = 0.5
    assert ep.run() == []


# --------------------------------------------------------------------------- contact and grasp
def test_contact_and_grasp_lifecycle_of_a_clean_pick() -> None:
    ep = Episode(4.0)
    ep.grasp(1.0, 2.5, force_n=10.0)
    events = ep.run()
    assert tokens(events) == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END]
    start, acq, end = events
    assert start.t_sec == pytest.approx(1.0)
    assert start.magnitude == pytest.approx(10.0)
    assert acq.t_sec == pytest.approx(1.1)  # onset + grasp.confirm_sec
    assert acq.magnitude == pytest.approx(10.0)
    assert end.t_sec == pytest.approx(2.5)
    assert end.magnitude == pytest.approx(1.5)  # contact duration, s


def test_contact_still_open_at_the_end_has_no_end_event() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 3.0)
    assert tokens(ep.run()) == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED]


def test_brief_touch_is_contact_but_not_a_grasp() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 1.05)
    assert tokens(ep.run()) == [Tok.CONTACT_START, Tok.CONTACT_END]


def test_blip_shorter_than_min_duration_is_ignored() -> None:
    ep = Episode(2.0)
    ep.set_cs("ee_contact_flag", 1.0, 1.0 + DT, 1.0)  # a single sample
    assert ep.run() == []


def test_light_resting_contact_is_not_a_grasp() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0, force_n=0.5)  # below grasp.min_mean_normal_force_n
    assert tokens(ep.run()) == [Tok.CONTACT_START, Tok.CONTACT_END]


def test_drop_when_contact_ends_with_the_end_effector_raised() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.2, 1.4, 0.5)  # +0.1 m, then at rest, then contact ends
    events = ep.run()
    assert tokens(events) == [
        Tok.CONTACT_START,
        Tok.GRASP_ACQUIRED,
        Tok.CONTACT_END,
        Tok.GRASP_LOSS,
        Tok.OBJECT_DROP,
    ]
    drop = only(events, Tok.OBJECT_DROP)[0]
    assert drop.t_sec == pytest.approx(2.0)
    assert drop.magnitude == pytest.approx(0.1, abs=1e-9)  # EE height above grasp onset, m


def test_put_down_at_the_grasp_height_is_a_release_not_a_loss() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.2, 1.3, 0.5)  # up 0.05 m ...
    ep.set_can("ee_lin_vel_z", 1.5, 1.6, -0.5)  # ... and back down before letting go
    events = ep.run()
    assert Tok.GRASP_LOSS not in tokens(events)
    assert Tok.OBJECT_DROP not in tokens(events)


# -------------------------------------------- release support (ADR-0021 addendum D-068)
def _raised_put_down(rise_m: float) -> Episode:
    """Grasp 1.0-2.0 s; the EE rises ``rise_m`` (1.2-1.4 s) and is at rest when contact ends."""
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.2, 1.4, rise_m / 0.2)
    return ep


@pytest.mark.parametrize("rise_m", [0.0, 0.03, 0.1, 0.2])
def test_no_support_is_the_legacy_rule_exactly(rise_m: float) -> None:
    ep = _raised_put_down(rise_m)
    assert ep.run(support_height_m=None) == ep.run()


@pytest.mark.parametrize("support_m", [0.06, 0.12, 0.2])
def test_release_on_a_raised_support_is_a_put_down(support_m: float) -> None:
    """Shelf / stack success: released at rest on a support ``support_m`` above the grasp
    surface (within the release band of it): no GRASP_LOSS, no OBJECT_DROP."""
    for rise in (support_m - 0.01, support_m, support_m + 0.015):
        events = _raised_put_down(rise).run(support_height_m=support_m)
        assert tokens(events) == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END]
    legacy = _raised_put_down(support_m).run()  # without the support it reads as a drop
    assert Tok.OBJECT_DROP in tokens(legacy)


def test_drop_in_the_air_below_or_above_the_support_is_still_a_drop() -> None:
    support = 0.2
    for rise in (0.1, 0.3):  # lost during the lift (0.1 below the board) / 0.1 above it
        events = _raised_put_down(rise).run(support_height_m=support)
        assert tokens(events)[-2:] == [Tok.GRASP_LOSS, Tok.OBJECT_DROP]
        assert only(events, Tok.OBJECT_DROP)[0].magnitude == pytest.approx(rise, abs=1e-9)


def test_release_a_few_cm_off_the_support_is_a_loss_without_a_drop() -> None:
    events = _raised_put_down(0.15).run(support_height_m=0.12)  # 3 cm above the board
    assert tokens(events)[-2:] == [Tok.CONTACT_END, Tok.GRASP_LOSS]


@pytest.mark.parametrize("support_m", [0.12, 0.125, 0.13])
def test_lost_mid_lift_at_the_support_height_is_still_object_drop(support_m: float) -> None:
    """Review P6-RV finding 1: a heavy object slips out mid-lift while the EE passes the support
    height (EE still rising at 0.5 m/s when contact ends, h ~ 0.125 m). That is not a deliberate
    release (EE moving), so the support level must not hide the drop."""
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.75, 2.0, 0.5)  # rising through the support height
    legacy = ep.run()
    assert tokens(legacy)[-2:] == [Tok.GRASP_LOSS, Tok.OBJECT_DROP]
    events = ep.run(support_height_m=support_m)
    assert tokens(events) == tokens(legacy)
    assert events == legacy  # times and magnitudes too: the legacy clearance applies
    assert only(events, Tok.OBJECT_DROP)[0].magnitude == pytest.approx(0.125, abs=2e-3)


def test_slip_before_a_release_at_the_support_height_is_still_object_drop() -> None:
    """A slip run just before the contact end marks a loss, not a deliberate release: the EE is
    at rest at the support height but the object slid out, so the support level is ignored."""
    ep = _raised_put_down(0.12)
    ep.set_cs("max_slip_vel_mps", 1.8, 1.95, 0.3)  # 0.045 m slide within loss_lookback_sec
    legacy = ep.run()
    assert tokens(legacy)[-2:] == [Tok.GRASP_LOSS, Tok.OBJECT_DROP]
    assert ep.run(support_height_m=0.12) == legacy


def test_a_slip_long_before_the_release_does_not_block_the_put_down() -> None:
    """A slip outside ``loss_lookback_sec`` before the contact end does not make the release
    accidental: at rest on the support it is still a put-down."""
    ep = _raised_put_down(0.12)
    ep.set_cs("max_slip_vel_mps", 1.1, 1.3, 0.3)  # ends 0.7 s before the contact end
    got = tokens(ep.run(support_height_m=0.12))
    assert Tok.OBJECT_DROP not in got and Tok.GRASP_LOSS not in got


def test_put_down_back_on_the_grasp_surface_is_still_a_release_with_a_support() -> None:
    events = _raised_put_down(0.0).run(support_height_m=0.2)
    assert tokens(events) == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END]


def test_support_only_affects_the_release_tokens() -> None:
    ep = _raised_put_down(0.12)
    ep.set_cs("max_slip_vel_mps", 0.2, 0.5, 0.3)
    ep.set_cs("unexpected_collision_flag", 0.6, 0.7, 1.0)
    ep.set_can("max_torque_load_ratio", 2.2, 2.4, 1.0)
    release = {Tok.GRASP_LOSS, Tok.OBJECT_DROP}
    keep = [e for e in ep.run() if e.token not in release]
    assert [e for e in ep.run(support_height_m=0.12) if e.token not in release] == keep


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_support_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="support_height_m"):
        _raised_put_down(0.1).run(support_height_m=bad)


def test_episode_wrapper_passes_the_support_through() -> None:
    ep = _raised_put_down(0.12)
    arrays = {"time": ep.time, "contact_summary": ep.cs, "canonical": ep.can}
    assert detect_episode_events(arrays, support_height_m=0.12) == ep.run(support_height_m=0.12)
    assert detect_episode_events(arrays) == ep.run()


@pytest.mark.parametrize("offset", [0.0, 64.0, 1234.5, 9.87e5])
def test_release_height_exactly_on_the_drop_threshold_ignores_a_time_offset(offset: float) -> None:
    """Regression (hypothesis example case=(449, 330), offset=64.0): a clearance lying exactly
    on ``drop_min_height_m`` (0.5 m/s for 0.1 s = 0.05 m) must not flip with float noise of the
    shifted time axis; within HEIGHT_ATOL_M it counts as reaching the threshold."""
    for rise, drop in ((0.05, True), (0.02, False)):  # drop / release thresholds exactly
        ep = Episode(3.0)
        ep.grasp(1.0, 2.0)
        ep.set_can("ee_lin_vel_z", 1.2, 1.2 + rise / 0.5, 0.5)
        got = tokens(detect_physics_events(ep.time + offset, ep.cs, ep.can))
        assert (Tok.OBJECT_DROP in got) is drop
        assert (Tok.GRASP_LOSS in got) is drop  # 0.02 is not "raised above" 0.02
        assert got == tokens(ep.run())


def test_contact_ending_while_the_arm_moves_is_a_loss_without_a_drop() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_x", 1.9, 2.0, 0.3)  # still moving at the release
    events = ep.run()
    assert Tok.GRASP_LOSS in tokens(events)
    assert Tok.OBJECT_DROP not in tokens(events)


def test_slip_just_before_contact_end_is_a_loss() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_cs("max_slip_vel_mps", 1.8, 1.9, 0.3)
    events = ep.run()
    loss = only(events, Tok.GRASP_LOSS)
    assert len(loss) == 1
    assert loss[0].magnitude == pytest.approx(0.3)  # peak slip speed in the lookback window
    assert Tok.OBJECT_DROP not in tokens(events)


def test_early_slip_does_not_mark_a_much_later_release_as_loss() -> None:
    ep = Episode(6.0)
    ep.grasp(1.0, 5.0)
    ep.set_cs("max_slip_vel_mps", 1.2, 1.3, 0.3)  # 3.7 s before the release
    assert Tok.GRASP_LOSS not in tokens(ep.run())


# ------------------------------------------------------------------------------- force spikes
def test_force_spike_z_on_a_normal_force_pulse() -> None:
    ep = Episode(3.0)
    ep.set_cs("total_normal_frc_n", 0.0, 3.0, 5.0)
    ep.set_cs("total_normal_frc_n", 1.5, 1.52, 80.0)
    spikes = only(ep.run(), Tok.FORCE_SPIKE_Z)
    assert len(spikes) == 1
    assert 1.5 <= spikes[0].t_sec < 1.52
    assert spikes[0].magnitude == pytest.approx(80.0)


def test_sustained_force_step_is_not_a_spike() -> None:
    ep = Episode(4.0)
    ep.set_cs("total_normal_frc_n", 1.0, 4.0, 90.0)  # a plateau, however high
    assert Tok.FORCE_SPIKE_Z not in tokens(ep.run())


def test_force_spike_below_threshold_is_ignored() -> None:
    ep = Episode(3.0)
    ep.set_cs("total_normal_frc_n", 1.5, 1.52, 30.0)  # < normal_enter_n (40)
    assert Tok.FORCE_SPIKE_Z not in tokens(ep.run())


@pytest.mark.parametrize(
    ("vx", "vy", "expected"),
    [(0.2, 0.01, Tok.FORCE_SPIKE_X), (0.01, -0.2, Tok.FORCE_SPIKE_Y)],
)
def test_tangential_spike_axis_follows_the_horizontal_ee_motion(
    vx: float, vy: float, expected: Tok
) -> None:
    ep = Episode(3.0)
    ep.set_cs("total_tangent_frc_n", 1.5, 1.52, 60.0)
    ep.set_can("ee_lin_vel_x", 0.0, 3.0, vx)
    ep.set_can("ee_lin_vel_y", 0.0, 3.0, vy)
    events = ep.run()
    assert [t for t in tokens(events) if t in (Tok.FORCE_SPIKE_X, Tok.FORCE_SPIKE_Y)] == [expected]
    assert only(events, expected)[0].magnitude == pytest.approx(60.0)


def test_tangential_spike_without_horizontal_motion_has_no_axis() -> None:
    ep = Episode(3.0)
    ep.set_cs("total_tangent_frc_n", 1.5, 1.52, 60.0)
    ep.set_can("ee_lin_vel_z", 0.0, 3.0, 0.3)  # vertical motion only
    events = ep.run()
    assert Tok.FORCE_SPIKE_X not in tokens(events)
    assert Tok.FORCE_SPIKE_Y not in tokens(events)


# ----------------------------------------------------------------------------------------- slip
def test_tangential_slip_needs_enough_slide_distance() -> None:
    ep = Episode(3.0)
    ep.set_cs("max_slip_vel_mps", 1.0, 1.1, 0.3)  # 0.03 m of sliding
    slips = only(ep.run(), Tok.TANGENTIAL_SLIP)
    assert len(slips) == 1
    assert slips[0].t_sec == pytest.approx(1.0)
    assert slips[0].magnitude == pytest.approx(0.3)  # peak slip speed, m/s


def test_slip_blip_and_slow_creep_are_not_slip() -> None:
    blip = Episode(3.0)
    blip.set_cs("max_slip_vel_mps", 1.0, 1.0 + 2 * DT, 0.5)  # 2 ms: 2 mm
    assert Tok.TANGENTIAL_SLIP not in tokens(blip.run())
    creep = Episode(5.0)
    creep.set_cs("max_slip_vel_mps", 1.0, 4.0, 0.05)  # below enter_mps, 15 mm of drift
    assert Tok.TANGENTIAL_SLIP not in tokens(creep.run())


@pytest.mark.parametrize("offset", [0.0, 64.0, 128.0, 1234.5, 9.87e5])
def test_slide_distance_exactly_on_min_slide_ignores_a_time_offset(offset: float) -> None:
    """Regression (G6-8, hypothesis example case=(328, 9), offset=128.0): a slip run whose slide
    distance lies exactly on ``min_slide_m`` (1.0 m/s for 3 samples of 2 ms = 0.006 m) must not
    flip with float noise of the time axis (the steps of ``arange * 0.002`` and of a shifted axis
    are only 0.002 up to a few ulps); within SLIDE_ATOL_M it counts as reaching it."""
    for start in range(100, 114):  # the rounding noise differs per position on the axis
        for steps, slip in ((3, True), (2, False)):  # on the threshold / one sample short
            ep = Episode(1.0)
            ep.cs[start : start + steps, CS["max_slip_vel_mps"]] = 1.0
            got = detect_physics_events(ep.time + offset, ep.cs, ep.can)
            assert (Tok.TANGENTIAL_SLIP in tokens(got)) is slip, (start, steps)


def test_hypothesis_example_328_9_with_offset_128_keeps_the_slip() -> None:
    """The exact failing property example of G6-8 (slide 0.006 m on a 9-sample episode)."""
    time, cs, can = _random_episode(328, 9)
    base = detect_physics_events(time, cs, can)
    shifted = detect_physics_events(time + 128.0, cs, can)
    assert tokens(base) == [Tok.TANGENTIAL_SLIP, Tok.COLLISION_UNEXPECTED]
    assert tokens(shifted) == tokens(base)
    for a, b in zip(base, shifted, strict=True):
        assert b.t_sec == pytest.approx(a.t_sec, abs=1e-6)
        assert b.magnitude == pytest.approx(a.magnitude)


# ------------------------------------------------------------------ collision, torque, limits
def test_collision_unexpected_follows_the_stored_flag() -> None:
    ep = Episode(3.0)
    ep.set_cs("unexpected_collision_flag", 1.0, 1.3, 1.0)
    ep.set_cs("max_normal_frc_n", 1.1, 1.2, 55.0)
    ep.set_cs("max_normal_frc_n", 2.0, 2.1, 90.0)  # outside the flagged run: not counted
    events = only(ep.run(), Tok.COLLISION_UNEXPECTED)
    assert len(events) == 1
    assert events[0].t_sec == pytest.approx(1.0)
    assert events[0].magnitude == pytest.approx(55.0)  # peak single-contact normal force, N


def test_torque_saturation_at_the_actuator_bound() -> None:
    ep = Episode(3.0)
    ep.set_can("max_torque_load_ratio", 1.0, 1.2, 1.0)
    ev = only(ep.run(), Tok.TORQUE_SATURATION)
    assert len(ev) == 1
    assert ev[0].t_sec == pytest.approx(1.0)
    assert ev[0].magnitude == pytest.approx(1.0)


def test_high_torque_below_the_bound_or_for_a_blip_is_not_saturation() -> None:
    ep = Episode(3.0)
    ep.set_can("max_torque_load_ratio", 1.0, 2.0, 0.9)  # heavily loaded, not saturated
    ep.set_can("max_torque_load_ratio", 2.2, 2.2 + 2 * DT, 1.0)  # a 4 ms touch of the bound
    assert Tok.TORQUE_SATURATION not in tokens(ep.run())


def _limits() -> JointLimits:
    return JointLimits(np.array([1]), np.array([-1.0]), np.array([1.0]))


def test_joint_limit_hit_near_the_upper_limit() -> None:
    ep = Episode(3.0)
    qpos = np.zeros((ep.time.shape[0], 3))
    qpos[ep.span(1.0, 1.5), 1] = 0.995  # within enter_margin_rad (0.01) of +1.0
    ev = only(ep.run(qpos=qpos, joint_limits=_limits()), Tok.JOINT_LIMIT_HIT)
    assert len(ev) == 1
    assert ev[0].t_sec == pytest.approx(1.0)
    assert ev[0].magnitude == pytest.approx(0.005)  # depth beyond the enter margin, rad


def test_joint_limit_hit_lower_limit_and_clean_motion() -> None:
    ep = Episode(3.0)
    qpos = np.zeros((ep.time.shape[0], 3))
    qpos[:, 1] = np.linspace(-0.9, 0.9, ep.time.shape[0])  # never closer than 0.1 rad
    assert Tok.JOINT_LIMIT_HIT not in tokens(ep.run(qpos=qpos, joint_limits=_limits()))
    qpos[ep.span(2.0, 2.4), 1] = -1.0  # exactly at the lower limit
    assert len(only(ep.run(qpos=qpos, joint_limits=_limits()), Tok.JOINT_LIMIT_HIT)) == 1


def test_every_token_is_detectable_and_absent_when_clean() -> None:
    ep = Episode(8.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.2, 1.4, 0.5)  # GRASP_LOSS + OBJECT_DROP at 2.0
    ep.set_cs("total_normal_frc_n", 3.0, 3.02, 80.0)  # Z spike
    ep.set_cs("total_tangent_frc_n", 3.5, 3.52, 60.0)  # X spike
    ep.set_can("ee_lin_vel_x", 3.4, 3.6, 0.2)
    ep.set_cs("total_tangent_frc_n", 3.8, 3.82, 60.0)  # Y spike
    ep.set_can("ee_lin_vel_y", 3.7, 3.9, 0.2)
    ep.set_cs("max_slip_vel_mps", 4.0, 4.1, 0.3)
    ep.set_cs("unexpected_collision_flag", 5.0, 5.3, 1.0)
    ep.set_can("max_torque_load_ratio", 6.0, 6.2, 1.0)
    qpos = np.zeros((ep.time.shape[0], 2))
    qpos[ep.span(7.0, 7.3), 1] = 1.0
    events = ep.run(qpos=qpos, joint_limits=_limits())
    assert set(tokens(events)) == set(TOKENS)
    assert Episode(8.0).run() == []


# ------------------------------------------------------------------------------- no chatter
def test_noise_around_the_enter_threshold_gives_one_slip_event() -> None:
    rng = np.random.default_rng(7)
    ep = Episode(4.0)
    n = ep.span(1.0, 2.0)
    base = 0.12  # just above enter_mps (0.1), noise far crosses it but never falls below exit
    ep.cs[n, CS["max_slip_vel_mps"]] = base + rng.normal(0.0, 0.03, n.stop - n.start)
    ep.cs[:, CS["max_slip_vel_mps"]] = np.clip(ep.cs[:, CS["max_slip_vel_mps"]], 0.0, None)
    assert len(only(ep.run(), Tok.TANGENTIAL_SLIP)) == 1


def test_noise_around_the_torque_band_gives_one_event() -> None:
    rng = np.random.default_rng(11)
    ep = Episode(4.0)
    span = ep.span(1.0, 2.0)
    ep.can[span, CH["max_torque_load_ratio"]] = rng.uniform(0.92, 1.0, span.stop - span.start)
    assert len(only(ep.run(), Tok.TORQUE_SATURATION)) == 1


def test_a_naive_threshold_would_chatter_but_the_detector_does_not() -> None:
    rng = np.random.default_rng(3)
    ep = Episode(4.0)
    span = ep.span(1.0, 2.0)
    ratio = rng.uniform(0.92, 1.0, span.stop - span.start)
    ep.can[span, CH["max_torque_load_ratio"]] = ratio
    naive_runs = int((np.diff((ratio >= 0.99).astype(int)) == 1).sum())
    assert naive_runs > 5  # the premise: a single threshold flips many times
    assert len(only(ep.run(), Tok.TORQUE_SATURATION)) == 1


def test_contact_flag_flicker_is_one_contact() -> None:
    rng = np.random.default_rng(5)
    ep = Episode(4.0)
    span = ep.span(1.0, 3.0)
    # dropouts of ~1 in 5 samples: every gap is far below contact.merge_gap_sec
    ep.cs[span, CS["ee_contact_flag"]] = rng.random(span.stop - span.start) > 0.2
    ep.cs[span, CS["total_normal_frc_n"]] = 10.0
    ep.cs[span.start, CS["ee_contact_flag"]] = 1.0
    ep.cs[span.stop - 1, CS["ee_contact_flag"]] = 1.0
    got = tokens(ep.run())
    assert got.count(Tok.CONTACT_START) == 1
    assert got.count(Tok.CONTACT_END) == 1


def test_contacts_separated_by_a_long_gap_stay_separate() -> None:
    ep = Episode(5.0)
    ep.grasp(1.0, 1.5)
    ep.grasp(2.0, 2.5)
    assert tokens(ep.run()).count(Tok.CONTACT_START) == 2


def test_refractory_merge_of_two_spikes_close_in_time() -> None:
    ep = Episode(3.0)
    ep.set_cs("total_normal_frc_n", 1.5, 1.51, 80.0)
    ep.set_cs("total_normal_frc_n", 1.52, 1.53, 80.0)  # 10 ms gap < force_spike.merge_gap_sec
    assert len(only(ep.run(), Tok.FORCE_SPIKE_Z)) == 1
    ep2 = Episode(3.0)
    ep2.set_cs("total_normal_frc_n", 1.5, 1.51, 80.0)
    ep2.set_cs("total_normal_frc_n", 2.0, 2.01, 80.0)
    assert len(only(ep2.run(), Tok.FORCE_SPIKE_Z)) == 2


# ---------------------------------------------------------------------------------- kernels
def test_hysteresis_mask_semantics() -> None:
    x = np.array([0.0, 0.6, 0.4, 0.3, 0.6, 0.1, 0.9, 0.5])
    mask = hysteresis_mask(x, 0.5, 0.35)
    assert mask.tolist() == [False, True, True, False, True, False, True, True]
    with pytest.raises(ValueError, match="leave <= enter"):
        hysteresis_mask(x, 0.3, 0.5)
    with pytest.raises(ValueError, match="1-D"):
        hysteresis_mask(np.zeros((2, 2)), 1.0, 0.5)


def test_runs_and_merge_helpers() -> None:
    mask = np.array([1, 1, 0, 1, 0, 0, 0, 0, 1], dtype=bool)
    runs = runs_of(mask)
    assert runs.starts.tolist() == [0, 3, 8]
    assert runs.stops.tolist() == [2, 4, 9]
    axis = TimeAxis.from_time(np.arange(9, dtype=np.float64) * DT)
    merged = merge_and_filter(runs, axis, merge_gap_sec=2 * DT, min_duration_sec=0.0)
    assert merged.starts.tolist() == [0, 8]  # gap of 1 sample merges, gap of 4 does not
    assert merged.stops.tolist() == [4, 9]
    long_only = merge_and_filter(runs, axis, merge_gap_sec=0.0, min_duration_sec=2 * DT)
    assert long_only.starts.tolist() == [0]
    empty = merge_and_filter(
        RunSet(runs.starts[:0], runs.stops[:0]), axis, merge_gap_sec=1.0, min_duration_sec=1.0
    )
    assert empty.size == 0
    with pytest.raises(ValueError, match="at least 2"):
        TimeAxis.from_time(np.zeros(1))


# ----------------------------------------------------------------------------------- guards
def test_zero_and_single_sample_episodes_have_no_events() -> None:
    empty = detect_physics_events(np.zeros(0), np.zeros((0, 8)), np.zeros((0, 16)))
    assert empty == []
    one = detect_physics_events(np.zeros(1), np.ones((1, 8)), np.ones((1, 16)))
    assert one == []


@pytest.mark.parametrize("which", ["time", "contact_summary", "canonical"])
@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_non_finite_input_raises(which: str, bad: float) -> None:
    ep = Episode(1.0)
    arrays = {"time": ep.time, "contact_summary": ep.cs, "canonical": ep.can}
    arrays[which] = arrays[which].copy()
    arrays[which].flat[3] = bad
    with pytest.raises(ValueError, match=f"{which} contains NaN/inf"):
        detect_physics_events(arrays["time"], arrays["contact_summary"], arrays["canonical"])


def test_shape_and_time_errors() -> None:
    ep = Episode(1.0)
    with pytest.raises(ValueError, match="contact_summary must have shape"):
        detect_physics_events(ep.time, ep.cs[:, :7], ep.can)
    with pytest.raises(ValueError, match="canonical must have shape"):
        detect_physics_events(ep.time, ep.cs, ep.can[:-1])
    with pytest.raises(ValueError, match="time must be 1-D"):
        detect_physics_events(ep.time[:, None], ep.cs, ep.can)
    bad_time = ep.time.copy()
    bad_time[10] = bad_time[9]
    with pytest.raises(ValueError, match="strictly increasing"):
        detect_physics_events(bad_time, ep.cs, ep.can)


def test_qpos_and_limits_must_come_together() -> None:
    ep = Episode(1.0)
    with pytest.raises(ValueError, match="together"):
        ep.run(joint_limits=_limits())
    with pytest.raises(ValueError, match="together"):
        ep.run(qpos=np.zeros((ep.time.shape[0], 3)))


def test_bad_qpos_inputs_raise() -> None:
    ep = Episode(1.0)
    n = ep.time.shape[0]
    with pytest.raises(ValueError, match="qpos must have shape"):
        ep.run(qpos=np.zeros((n - 1, 3)), joint_limits=_limits())
    with pytest.raises(ValueError, match="exceeds the qpos columns"):
        ep.run(qpos=np.zeros((n, 1)), joint_limits=_limits())
    nan_q = np.zeros((n, 3))
    nan_q[5, 1] = math.nan
    with pytest.raises(ValueError, match="qpos contains NaN/inf"):
        ep.run(qpos=nan_q, joint_limits=_limits())


def test_joint_limits_validation() -> None:
    with pytest.raises(ValueError, match="equal length"):
        JointLimits(np.array([0, 1]), np.array([-1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="finite"):
        JointLimits(np.array([0]), np.array([-math.inf]), np.array([1.0]))
    with pytest.raises(ValueError, match="lower_rad < upper_rad"):
        JointLimits(np.array([0]), np.array([1.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="non-negative"):
        JointLimits(np.array([-1]), np.array([-1.0]), np.array([1.0]))


def test_inputs_are_not_mutated_and_float32_is_accepted() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    ep.set_cs("max_slip_vel_mps", 1.2, 1.3, 0.4)
    cs32 = np.asarray(ep.cs, dtype=np.float32)
    can32 = np.asarray(ep.can, dtype=np.float32)
    snapshot = (ep.time.copy(), cs32.copy(), can32.copy())
    events = detect_physics_events(ep.time, cs32, can32)
    assert Tok.TANGENTIAL_SLIP in tokens(events)
    for before, after in zip(snapshot, (ep.time, cs32, can32), strict=True):
        assert np.array_equal(before, after)


def test_times_are_relative_to_the_first_sample_and_taken_from_time() -> None:
    base = Episode(3.0)
    base.grasp(1.0, 2.0)
    shifted = Episode(3.0, t0=1000.5)
    shifted.cs[:] = base.cs
    shifted.can[:] = base.can
    ev_base, ev_shift = base.run(), shifted.run()
    assert [(e.token, e.magnitude) for e in ev_base] == [(e.token, e.magnitude) for e in ev_shift]
    for a, b in zip(ev_base, ev_shift, strict=True):
        assert b.t_sec == pytest.approx(a.t_sec, abs=1e-9)


def test_non_uniform_time_uses_the_stored_time_axis() -> None:
    ep = Episode(3.0)
    ep.grasp(1.0, 2.0)
    stretched = ep.time * 2.0  # 250 Hz: the same samples, twice as long in seconds
    events = detect_physics_events(stretched, ep.cs, ep.can)
    assert only(events, Tok.CONTACT_START)[0].t_sec == pytest.approx(2.0)
    assert only(events, Tok.CONTACT_END)[0].t_sec == pytest.approx(4.0)


def test_output_is_sorted_and_renders_a_token_string() -> None:
    ep = Episode(8.0)
    ep.grasp(1.0, 2.0)
    ep.set_can("ee_lin_vel_z", 1.2, 1.4, 0.5)
    ep.set_cs("max_slip_vel_mps", 4.0, 4.1, 0.3)
    events = ep.run()
    keys = [(e.t_sec, TOKENS.index(e.token)) for e in events]
    assert keys == sorted(keys)
    text = render_event_sequence(events)
    assert text.split() == [e.token.value for e in events]
    assert text.startswith("CONTACT_START GRASP_ACQUIRED")


# ------------------------------------------------------------------------- API helpers
def test_events_in_window_is_half_open() -> None:
    evs = [
        TimedPhysicsEvent(t_sec=t, token=Tok.TANGENTIAL_SLIP, magnitude=1.0)
        for t in (0.0, 1.0, 1.5, 2.0)
    ]
    assert [e.t_sec for e in events_in_window(evs, 1.0, 2.0)] == [1.0, 1.5]
    assert [e.t_sec for e in events_in_window(evs, 0.0, 0.0)] == []
    assert [e.t_sec for e in events_in_window(evs, 0.0, 0.5)] == [0.0]
    with pytest.raises(ValueError, match="end_sec"):
        events_in_window(evs, 2.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        events_in_window(evs, 0.0, math.nan)


class _FakeReader:
    """Duck-typed ``TelemetryReader`` that counts which arrays were requested."""

    def __init__(self, ep: Episode) -> None:
        self._arrays: dict[str, NDArray[np.float64]] = {
            "contact_summary": ep.cs,
            "canonical": ep.can,
            "qpos": np.zeros((ep.time.shape[0], 3)),
        }
        self.time = ep.time
        self.requested: list[str] = []

    def read_array(self, name: str) -> NDArray[Any]:
        self.requested.append(name)
        return self._arrays[name]


def test_detect_episode_events_from_reader_and_mapping() -> None:
    ep = Episode(4.0)
    ep.grasp(1.0, 2.0)
    expected = ep.run()
    reader = _FakeReader(ep)
    assert detect_episode_events(reader) == expected
    assert "qpos" not in reader.requested  # only read when limits are given
    mapping = {"time": ep.time, "contact_summary": ep.cs, "canonical": ep.can}
    assert detect_episode_events(mapping) == expected
    with pytest.raises(KeyError, match="canonical"):
        detect_episode_events({"time": ep.time, "contact_summary": ep.cs})
    mapping["qpos"] = np.zeros((ep.time.shape[0], 3))
    assert detect_episode_events(mapping, joint_limits=_limits()) == expected
    assert detect_episode_events(reader, joint_limits=_limits()) == expected
    assert "qpos" in reader.requested


# ------------------------------------------------------------------------------------ config
def test_shipped_config_loads_and_every_threshold_is_in_the_yaml() -> None:
    cfg = default_physics_event_config()
    assert cfg is default_physics_event_config()  # cached
    assert cfg == load_physics_event_config(DEFAULT_CONFIG_PATH)
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert set(raw) == set(PhysicsEventConfig.model_fields)
    assert cfg.tangential_slip.enter_mps >= cfg.tangential_slip.exit_mps


def test_config_rejects_inverted_hysteresis_and_unknown_keys(tmp_path: Path) -> None:
    raw = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    bad = {**raw, "tangential_slip": {**raw["tangential_slip"], "exit_mps": 1.0}}
    path = tmp_path / "bad.yaml"
    path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValidationError, match="must be <= enter"):
        load_physics_event_config(path)
    extra = {**raw, "surprise": 1}
    path.write_text(json.dumps(extra), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_physics_event_config(path)
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_physics_event_config(path)
    heights = {**raw, "grasp": {**raw["grasp"], "drop_min_height_m": 0.001}}
    path.write_text(json.dumps(heights), encoding="utf-8")
    with pytest.raises(ValidationError, match="drop_min_height_m"):
        load_physics_event_config(path)


def test_a_custom_config_changes_the_outcome() -> None:
    ep = Episode(3.0)
    ep.set_cs("max_slip_vel_mps", 1.0, 1.1, 0.3)
    assert only(ep.run(), Tok.TANGENTIAL_SLIP)
    base = default_physics_event_config()
    strict = base.model_copy(
        update={"tangential_slip": base.tangential_slip.model_copy(update={"min_slide_m": 1.0})}
    )
    assert not only(ep.run(config=strict), Tok.TANGENTIAL_SLIP)


# ------------------------------------------------------------------------------ properties
def _piecewise(
    rng: np.random.Generator, n: int, values: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Piecewise-constant random signal drawn from ``values`` with random run lengths."""
    lengths: list[int] = []
    while sum(lengths) < n:
        lengths.append(int(rng.integers(1, max(2, n // 6 + 2))))
    picks = rng.choice(values, size=len(lengths))
    return np.repeat(picks, lengths)[:n]


def _random_episode(
    seed: int, n: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    cs = np.zeros((n, len(CONTACT_SUMMARY_COLUMNS)))
    can = np.zeros((n, C_CANON))
    force = np.array([0.0, 2.0, 12.0, 90.0])
    cs[:, CS["total_normal_frc_n"]] = _piecewise(rng, n, force)
    cs[:, CS["total_tangent_frc_n"]] = _piecewise(rng, n, force)
    cs[:, CS["max_normal_frc_n"]] = _piecewise(rng, n, force)
    cs[:, CS["max_slip_vel_mps"]] = _piecewise(rng, n, np.array([0.0, 0.05, 0.3, 1.0]))
    cs[:, CS["ee_contact_flag"]] = _piecewise(rng, n, np.array([0.0, 1.0]))
    cs[:, CS["unexpected_collision_flag"]] = _piecewise(rng, n, np.array([0.0, 1.0]))
    can[:, CH["max_torque_load_ratio"]] = _piecewise(rng, n, np.array([0.2, 0.95, 1.0]))
    for name in ("ee_lin_vel_x", "ee_lin_vel_y", "ee_lin_vel_z"):
        can[:, CH[name]] = _piecewise(rng, n, np.array([-0.3, 0.0, 0.1, 0.5]))
    time = np.arange(n, dtype=np.float64) * DT
    return time, cs, can


episodes = st.tuples(st.integers(0, 2**31 - 1), st.integers(2, 700))


@settings(max_examples=60, deadline=None)
@given(episodes)
def test_property_events_are_within_the_episode_sorted_and_deterministic(
    case: tuple[int, int],
) -> None:
    seed, n = case
    time, cs, can = _random_episode(seed, n)
    first = detect_physics_events(time, cs, can)
    second = detect_physics_events(time.copy(), cs.copy(), can.copy())
    assert first == second
    keys = [(e.t_sec, TOKENS.index(e.token)) for e in first]
    assert keys == sorted(keys)
    end = float(time[-1] - time[0])
    assert all(0.0 <= e.t_sec <= end for e in first)
    sample_times = {round(float(t), 12) for t in time - time[0]}
    assert all(round(e.t_sec, 12) in sample_times for e in first)  # real sample times only
    assert all(math.isfinite(e.magnitude) for e in first)
    # CONTACT_END never precedes its start and ends are never more numerous than starts
    assert tokens(first).count(Tok.CONTACT_END) <= tokens(first).count(Tok.CONTACT_START)


@settings(max_examples=50, deadline=None)
@given(episodes, st.integers(1, 800))
def test_property_constant_tail_after_a_quiescent_end_changes_nothing(
    case: tuple[int, int], tail: int
) -> None:
    seed, n = case
    time, cs, can = _random_episode(seed, n)
    quiet = 400  # longer than the 0.5 s baseline window radius, so every run has closed
    cs = np.concatenate((cs, np.zeros((quiet, cs.shape[1]))))
    can = np.concatenate((can, np.zeros((quiet, can.shape[1]))))
    time = np.arange(cs.shape[0], dtype=np.float64) * DT
    base = detect_physics_events(time, cs, can)
    cs_ext = np.concatenate((cs, np.repeat(cs[-1:], tail, axis=0)))
    can_ext = np.concatenate((can, np.repeat(can[-1:], tail, axis=0)))
    time_ext = np.arange(cs_ext.shape[0], dtype=np.float64) * DT
    assert detect_physics_events(time_ext, cs_ext, can_ext) == base


@settings(max_examples=40, deadline=None)
@given(episodes, st.floats(0.0, 1e6, allow_nan=False, allow_infinity=False))
def test_property_time_offset_does_not_change_the_events(
    case: tuple[int, int], offset: float
) -> None:
    seed, n = case
    time, cs, can = _random_episode(seed, n)
    base = detect_physics_events(time, cs, can)
    shifted = detect_physics_events(time + offset, cs, can)
    assert tokens(base) == tokens(shifted)
    for a, b in zip(base, shifted, strict=True):
        assert b.t_sec == pytest.approx(a.t_sec, abs=1e-6)
        assert b.magnitude == pytest.approx(a.magnitude)


@settings(max_examples=40, deadline=None)
@given(episodes)
def test_property_quiet_episode_stays_empty_whatever_its_length(case: tuple[int, int]) -> None:
    _, n = case
    assert Episode(0.0).run() == []
    time = np.arange(n, dtype=np.float64) * DT
    assert detect_physics_events(time, np.zeros((n, 8)), np.zeros((n, 16))) == []
