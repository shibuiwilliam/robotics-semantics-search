"""P6-B1: the physics-event detector on planted Phase 6 scenario-like signals.

ADR-0021 D-1 keeps ``configs/pipeline/physics_events.yaml``, ``windowing.yaml`` and ``sax.yaml``
unchanged; the D-068 addendum relaxes "detector unchanged" for the release rule only (optional
release support, ``support_height_m``; legacy path identical without it). D-2's "Events expected"
column is informative and P6-B1 records what actually fires (probe report:
``data/reports/p6/b1/probe_report.md``). These tests pin the detector behaviour behind each D-2
expectation on small hand-built arrays (no lake, no MuJoCo):

* ``cluttered_pick`` / ``bin_place`` / ``shelf_place``: an arm or finger hitting a distractor, a
  bin wall or the shelf board raises the simulator's ``unexpected_collision_flag`` ->
  ``COLLISION_UNEXPECTED``;
* ``push_slide``: the closed gripper pushing the object gives ``CONTACT_START/END``,
  ``TANGENTIAL_SLIP`` (the object sliding on the table) and ``FORCE_SPIKE_X/Y`` by push axis, and
  ``GRASP_ACQUIRED`` fires too, because ``ee_contact_flag`` cannot tell a push from a pinch (a
  documented limitation, not fixed: no detector change);
* ``stack``: ``FORCE_SPIKE_Z`` at a hard placement; a collapse of the bases after the release
  has no gripper contact and adds no event (failure mode ``drop`` without ``OBJECT_DROP``);
  ``OBJECT_DROP`` when the gripper loses the object high. Without a support (the legacy rule) a
  release on top of a base box 0.06 m up also reads as a drop (the probe measured it on 11 of 12
  successful stacks before D-068); with the episode's support it is a put-down;
* ``bin_place`` / ``shelf_place``: release is ``CONTACT_END`` (plus ``GRASP_LOSS`` when the EE is
  off both resting levels); a release on a shelf board is a put-down with the support, a drop
  without it (probe before D-068: 12 of 12 successful shelf placements), and a loss in the air
  below or above the board stays ``OBJECT_DROP``;
* ``shelf_place`` on high shelves: ``TORQUE_SATURATION`` from ``max_torque_load_ratio``; the
  annotator passes no joint limits, so ``JOINT_LIMIT_HIT`` is never emitted there.

Plus the D-1 guard: the three pipeline configs are byte-identical to ``git show HEAD:<path>`` and
to the sha256 values pinned below.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline.physics_events import (
    default_physics_event_config,
    detect_episode_events,
    detect_physics_events,
)
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent
from robosearch.schemas.raw import C_CANON, CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS

Tok = PhysicsEventType
DT: Final = 0.002
CS: Final = {name: i for i, name in enumerate(CONTACT_SUMMARY_COLUMNS)}
CH: Final = {name: i for i, name in enumerate(CANONICAL_CHANNELS)}
REPO: Final = Path(__file__).resolve().parents[3]

PIPELINE_CONFIGS: Final[dict[str, str]] = {  # D-1: values unchanged (sha256 of the bytes at HEAD)
    "configs/pipeline/physics_events.yaml": (
        "b5d7708da13ffb3aa46c72f441f3dcff932266256702ddd90f02b36e7bba3062"
    ),
    "configs/pipeline/windowing.yaml": (
        "75d0d1f0c18ddd4eaaf9b0e60fd800ea791c36a450aabca4323857f38ffa2660"
    ),
    "configs/pipeline/sax.yaml": (
        "7d3b6ab84c215ebc5bff3b80b20e1ffaf110828569498af5980917f4a09d24d1"
    ),
}


class Planted:
    """A hand-built 500 Hz episode of zero ``contact_summary`` / ``canonical`` arrays."""

    def __init__(self, seconds: float) -> None:
        n = round(seconds / DT)
        self.time: NDArray[np.float64] = np.arange(n, dtype=np.float64) * DT
        self.cs: NDArray[np.float64] = np.zeros((n, len(CONTACT_SUMMARY_COLUMNS)))
        self.can: NDArray[np.float64] = np.zeros((n, C_CANON))

    def _span(self, t0: float, t1: float) -> slice:
        return slice(round(t0 / DT), round(t1 / DT))

    def cs_(self, name: str, t0: float, t1: float, value: float) -> Planted:
        self.cs[self._span(t0, t1), CS[name]] = value
        return self

    def can_(self, name: str, t0: float, t1: float, value: float) -> Planted:
        self.can[self._span(t0, t1), CH[name]] = value
        return self

    def gripper_contact(self, t0: float, t1: float, normal_n: float) -> Planted:
        """Gripper (hand or finger) touching the target: ``ee_contact_flag`` + normal force."""
        self.cs_("ee_contact_flag", t0, t1, 1.0)
        return self.cs_("total_normal_frc_n", t0, t1, normal_n)

    def ee_move(self, axis: str, t0: float, t1: float, speed_mps: float) -> Planted:
        return self.can_(f"ee_lin_vel_{axis}", t0, t1, speed_mps)

    def events(self) -> list[TimedPhysicsEvent]:
        return detect_physics_events(self.time, self.cs, self.can)


def toks(events: list[TimedPhysicsEvent]) -> list[Tok]:
    return [e.token for e in events]


def pick_then_place(
    seconds: float = 6.0, *, place_rise_m: float, release_still: bool = True
) -> Planted:
    """Grasp at 1.0 s, lift 0.10 m (1.2-1.4 s), transport, lower to ``place_rise_m`` above the
    grasp-onset height (3.0-3.2 s), release at 3.6 s; the EE is at rest at release when
    ``release_still``."""
    ep = Planted(seconds).gripper_contact(1.0, 3.6, 10.0)
    ep.ee_move("z", 1.2, 1.4, 0.5)  # +0.10 m
    ep.ee_move("x", 1.6, 2.8, 0.1)  # transport 0.12 m at constant height
    ep.ee_move("z", 3.0, 3.2, (place_rise_m - 0.10) / 0.2)  # descend to the place height
    if not release_still:
        ep.ee_move("x", 3.5, 3.7, 0.2)
    return ep


# ------------------------------------------------------------------------- D-1 config guard
@pytest.mark.parametrize("rel", sorted(PIPELINE_CONFIGS))
def test_pipeline_config_is_byte_identical_to_head(rel: str) -> None:
    git = shutil.which("git")
    if git is None or not (REPO / ".git").exists():
        pytest.skip("not a git checkout: the sha256 pin below still guards the bytes")
    head = subprocess.run(
        [git, "show", f"HEAD:{rel}"], cwd=REPO, capture_output=True, check=True, timeout=30
    ).stdout
    assert (REPO / rel).read_bytes() == head, f"{rel} differs from HEAD (ADR-0021 D-1)"


@pytest.mark.parametrize("rel", sorted(PIPELINE_CONFIGS))
def test_pipeline_config_sha256_is_pinned(rel: str) -> None:
    digest = hashlib.sha256((REPO / rel).read_bytes()).hexdigest()
    assert digest == PIPELINE_CONFIGS[rel], f"{rel} changed (ADR-0021 D-1: values unchanged)"


def test_shipped_detector_thresholds_are_the_legacy_ones() -> None:
    """The numbers the D-2 behaviour below relies on (a change would re-open P6-B1)."""
    cfg = default_physics_event_config()
    assert (cfg.contact.enter_flag, cfg.grasp.confirm_sec) == (0.5, 0.1)
    assert cfg.grasp.min_mean_normal_force_n == 1.0
    assert (cfg.grasp.release_max_height_m, cfg.grasp.drop_min_height_m) == (0.02, 0.05)
    assert (cfg.force_spike.normal_enter_n, cfg.force_spike.tangent_enter_n) == (40.0, 30.0)
    assert (cfg.tangential_slip.enter_mps, cfg.tangential_slip.min_slide_m) == (0.1, 0.006)
    assert cfg.torque_saturation.enter_ratio == 0.99


# ------------------------------------------------------- collisions (cluttered, bin, shelf)
def test_arm_hitting_a_distractor_is_collision_unexpected() -> None:
    """cluttered_pick collision failure: the arm brushes a distractor during the approach."""
    ep = Planted(4.0).cs_("unexpected_collision_flag", 0.6, 0.7, 1.0)
    ep.cs_("max_normal_frc_n", 0.6, 0.7, 7.5)
    ep.gripper_contact(1.0, 3.0, 10.0)
    events = ep.events()
    assert toks(events)[0] is Tok.COLLISION_UNEXPECTED
    assert events[0].t_sec == pytest.approx(0.6) and events[0].magnitude == pytest.approx(7.5)
    assert Tok.GRASP_ACQUIRED in toks(events)  # the pick itself is still narrated


def test_finger_on_a_bin_wall_during_the_place_is_collision_unexpected() -> None:
    ep = pick_then_place(place_rise_m=0.03)
    ep.cs_("unexpected_collision_flag", 3.1, 3.3, 1.0).cs_("max_normal_frc_n", 3.1, 3.3, 20.0)
    assert toks(ep.events()).count(Tok.COLLISION_UNEXPECTED) == 1


def test_target_on_a_scene_part_is_not_a_collision() -> None:
    """Target-vs-bin / shelf / base contacts are expected (no flag): no collision event."""
    ep = pick_then_place(place_rise_m=0.03)
    ep.cs_("n_contacts", 3.2, 6.0, 2.0).cs_("max_normal_frc_n", 3.2, 6.0, 3.0)
    assert Tok.COLLISION_UNEXPECTED not in toks(ep.events())


# ---------------------------------------------------------------------------- push_slide
@pytest.mark.parametrize(("axis", "spike"), [("x", Tok.FORCE_SPIKE_X), ("y", Tok.FORCE_SPIKE_Y)])
def test_push_gives_contact_slip_axis_spike_and_a_grasp_false_positive(
    axis: str, spike: Tok
) -> None:
    """push_slide: closed gripper behind the object, push 0.15 m along ``axis`` at 0.1 m/s
    (1.0-2.5 s), the object slides on the table (slip 0.12 m/s), a tangential impact transient at
    push onset, then the gripper retreats (contact ends while the EE is still moving)."""
    ep = Planted(4.0).gripper_contact(1.0, 2.6, 4.0)
    ep.ee_move(axis, 1.0, 2.5, 0.1).ee_move(axis, 2.5, 2.8, -0.1)  # push, then retreat
    ep.cs_("max_slip_vel_mps", 1.05, 2.5, 0.12)
    ep.cs_("total_tangent_frc_n", 1.0, 2.5, 3.0).cs_("total_tangent_frc_n", 1.02, 1.04, 40.0)
    events = ep.events()
    got = toks(events)
    assert got.count(Tok.CONTACT_START) == 1 and got.count(Tok.CONTACT_END) == 1
    assert got.count(Tok.TANGENTIAL_SLIP) == 1
    assert got.count(spike) == 1
    other = Tok.FORCE_SPIKE_Y if spike is Tok.FORCE_SPIKE_X else Tok.FORCE_SPIKE_X
    assert other not in got
    # documented limitation (ADR-0021 D-2): a sustained push looks like a pinch to the detector
    assert got.count(Tok.GRASP_ACQUIRED) == 1
    # ... and its end (EE moving, slip just before) reads as a grasp loss, never as a drop
    assert Tok.GRASP_LOSS in got and Tok.OBJECT_DROP not in got


def test_light_push_contact_is_not_a_grasp() -> None:
    """Below ``min_mean_normal_force_n`` the push contact is contact only (no GRASP_ACQUIRED)."""
    ep = Planted(4.0).gripper_contact(1.0, 2.6, 0.5)
    ep.ee_move("x", 1.0, 2.5, 0.1)
    ep.cs_("max_slip_vel_mps", 1.05, 2.5, 0.12)
    got = toks(ep.events())
    assert Tok.GRASP_ACQUIRED not in got and Tok.GRASP_LOSS not in got
    assert Tok.CONTACT_START in got and Tok.TANGENTIAL_SLIP in got


def test_slow_creep_below_the_slip_threshold_is_not_a_slip() -> None:
    """An under-slid push (object creeping at 0.05 m/s < enter 0.1 m/s) emits no slip."""
    ep = Planted(4.0).gripper_contact(1.0, 2.6, 4.0)
    ep.ee_move("x", 1.0, 2.5, 0.05).cs_("max_slip_vel_mps", 1.05, 2.5, 0.05)
    assert Tok.TANGENTIAL_SLIP not in toks(ep.events())


def test_tangential_spike_while_the_ee_is_still_has_no_axis_and_no_event() -> None:
    ep = Planted(3.0).gripper_contact(1.0, 2.0, 4.0)
    ep.cs_("total_tangent_frc_n", 1.5, 1.52, 40.0)
    got = toks(ep.events())
    assert Tok.FORCE_SPIKE_X not in got and Tok.FORCE_SPIKE_Y not in got


# --------------------------------------------------------------------------------- stack
def _stack_place(seconds: float = 6.0, *, base_height_m: float = 0.06) -> Planted:
    """Grasp on the table, lift, transport, lower onto ``base_height_m`` of base boxes (placement
    impact at 3.2 s), release at rest at 3.6 s."""
    ep = pick_then_place(seconds, place_rise_m=base_height_m)
    ep.cs_("total_normal_frc_n", 3.2, 3.21, 70.0)  # placement impact over the 10 N squeeze
    return ep


def test_stack_placement_impact_is_force_spike_z() -> None:
    events = _stack_place().events()
    assert toks(events).count(Tok.FORCE_SPIKE_Z) == 1
    (spike,) = [e for e in events if e.token is Tok.FORCE_SPIKE_Z]
    assert spike.t_sec == pytest.approx(3.2, abs=0.011)
    assert spike.magnitude == pytest.approx(70.0)


def test_gentle_stack_placement_has_no_force_spike() -> None:
    """The scripted placement is usually gentle: a 25 N step over the squeeze is no spike (the
    probe saw FORCE_SPIKE_Z on 1 of 12 successful stacks)."""
    ep = pick_then_place(place_rise_m=0.06)
    ep.cs_("total_normal_frc_n", 3.2, 3.6, 35.0)
    assert Tok.FORCE_SPIKE_Z not in toks(ep.events())


def test_successful_release_on_a_base_box_reads_as_object_drop() -> None:
    """Documented false positive (P6-B1, not fixed: D-1): released at rest 0.06 m above the
    grasp-onset height, the height-only drop rule emits GRASP_LOSS and OBJECT_DROP."""
    events = _stack_place(base_height_m=0.06).events()
    assert toks(events)[-3:] == [Tok.CONTACT_END, Tok.GRASP_LOSS, Tok.OBJECT_DROP]
    (drop,) = [e for e in events if e.token is Tok.OBJECT_DROP]
    assert drop.magnitude == pytest.approx(0.06, abs=1e-3)


def test_stack_collapse_after_release_adds_no_object_drop() -> None:
    """The bases topple after the gripper has let go: only object/base/table contacts change
    (no gripper contact, no unexpected-collision flag), so the collapse (failure mode ``drop``)
    adds no OBJECT_DROP, GRASP_LOSS or other gripper event to what the placement already
    produced; a short topple adds nothing at all."""
    clean = _stack_place()
    collapse = _stack_place()
    collapse.cs_("n_contacts", 4.0, 4.6, 3.0).cs_("total_normal_frc_n", 4.0, 4.3, 15.0)
    collapse.cs_("max_slip_vel_mps", 4.0, 4.02, 0.2)  # brief base sliding: < min_slide_m
    collapse.can_("com_lin_vel_z", 4.0, 4.3, -0.1)
    assert toks(collapse.events()) == toks(clean.events())


def test_sliding_stack_collapse_adds_only_tangential_slip() -> None:
    """A base sliding over the table for 0.2 s (``max_slip_vel_mps`` covers every contact, not
    only the gripper's) adds one TANGENTIAL_SLIP after the release and nothing else."""
    clean = toks(_stack_place().events())
    collapse = _stack_place()
    collapse.cs_("max_slip_vel_mps", 4.0, 4.2, 0.2)
    events = collapse.events()
    got = toks(events)
    assert got == [*clean, Tok.TANGENTIAL_SLIP]
    assert events[-1].t_sec == pytest.approx(4.0)


def test_gripper_losing_the_object_high_is_object_drop() -> None:
    """stack: OBJECT_DROP only if the gripper loses the object high (here 0.10 m up)."""
    ep = Planted(4.0).gripper_contact(1.0, 2.0, 10.0).ee_move("z", 1.2, 1.4, 0.5)
    got = toks(ep.events())
    assert Tok.OBJECT_DROP in got and Tok.GRASP_LOSS in got


# --------------------------------------------------------------------- bin and shelf release
def test_bin_release_near_the_grasp_height_is_contact_end_only() -> None:
    """bin_place success: release at rest within ``release_max_height_m`` of the grasp-onset
    height (bin floor ~ table height): CONTACT_END without GRASP_LOSS or OBJECT_DROP."""
    got = toks(pick_then_place(place_rise_m=0.015).events())
    assert got == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END]


def test_release_a_few_cm_up_reads_as_grasp_loss() -> None:
    """A release 0.03 m above the grasp-onset height (bin floor + clearance) is "raised":
    GRASP_LOSS at the release, still no OBJECT_DROP (below ``drop_min_height_m``)."""
    got = toks(pick_then_place(place_rise_m=0.03).events())
    assert got == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END, Tok.GRASP_LOSS]


def test_shelf_release_well_above_the_grasp_height_reads_as_object_drop() -> None:
    """shelf_place success on a 0.12 m shelf: the EE releases at rest 0.12 m above the grasp
    onset, which the height-only drop rule cannot tell from a drop in the air: GRASP_LOSS and
    OBJECT_DROP fire on a successful placement (recorded by P6-B1, not fixed: no detector
    change). The failure mode stays the simulator's (none)."""
    events = pick_then_place(place_rise_m=0.12).events()
    got = toks(events)
    assert got[-3:] == [Tok.CONTACT_END, Tok.GRASP_LOSS, Tok.OBJECT_DROP]
    (drop,) = [e for e in events if e.token is Tok.OBJECT_DROP]
    assert drop.magnitude == pytest.approx(0.12, abs=1e-3)


# ------------------------------------------------ release support (ADR-0021 addendum D-068)
def _supported(ep: Planted, support_m: float) -> list[Tok]:
    return toks(detect_physics_events(ep.time, ep.cs, ep.can, support_height_m=support_m))


@pytest.mark.parametrize("support_m", [0.06, 0.12])
def test_stack_success_with_its_support_is_a_put_down(support_m: float) -> None:
    ep = _stack_place(base_height_m=support_m)
    got = _supported(ep, support_m)
    assert Tok.OBJECT_DROP not in got and Tok.GRASP_LOSS not in got
    assert got.count(Tok.FORCE_SPIKE_Z) == 1 and Tok.CONTACT_END in got


@pytest.mark.parametrize("shelf_m", [0.08, 0.15, 0.22])
def test_shelf_success_with_its_support_is_a_put_down(shelf_m: float) -> None:
    got = _supported(pick_then_place(place_rise_m=shelf_m), shelf_m)
    assert got == [Tok.CONTACT_START, Tok.GRASP_ACQUIRED, Tok.CONTACT_END]


def test_bin_success_with_its_floor_support_is_unchanged() -> None:
    ep = pick_then_place(place_rise_m=0.015)
    assert _supported(ep, 0.006) == toks(ep.events())


def test_object_lost_on_the_way_to_a_high_shelf_is_still_a_drop() -> None:
    """Lost 0.10 m above the table while lifting towards a 0.20 m board: OBJECT_DROP."""
    ep = Planted(4.0).gripper_contact(1.0, 2.0, 10.0).ee_move("z", 1.2, 1.4, 0.5)
    got = _supported(ep, 0.2)
    assert got[-2:] == [Tok.GRASP_LOSS, Tok.OBJECT_DROP]


def test_object_lost_in_transit_above_the_board_is_still_a_drop() -> None:
    """Transit 0.08 m above a 0.12 m board (rise 0.20 m), released there: OBJECT_DROP."""
    got = _supported(pick_then_place(place_rise_m=0.20), 0.12)
    assert got[-2:] == [Tok.GRASP_LOSS, Tok.OBJECT_DROP]


def test_high_shelf_torque_saturation() -> None:
    ep = pick_then_place(place_rise_m=0.2)
    ep.can_("max_torque_load_ratio", 2.9, 3.0, 1.0)
    assert toks(ep.events()).count(Tok.TORQUE_SATURATION) == 1


def test_annotator_style_call_never_emits_joint_limit_hit() -> None:
    """``detect_episode_events(arrays, config)`` without joint limits (how the annotator calls
    it): a joint parked on its limit cannot produce JOINT_LIMIT_HIT."""
    ep = pick_then_place(place_rise_m=0.2)
    arrays = {"time": ep.time, "contact_summary": ep.cs, "canonical": ep.can}
    got = toks(detect_episode_events(arrays, default_physics_event_config()))
    assert Tok.JOINT_LIMIT_HIT not in got
    assert got == toks(ep.events())
