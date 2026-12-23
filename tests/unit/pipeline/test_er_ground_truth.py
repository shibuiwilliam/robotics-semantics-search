"""ER-Sim-Bench ground truth (ADR-0023 D-3): goals, times, progress, outcome mapping, the reader.

Synthetic episodes only (``_er_fixtures``): irregular stored time axes, tiny arrays, no lake.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.pipeline._er import (
    CompletionStatus,
    ConfigMismatchError,
    GoalInputs,
    GoalSpec,
    GroundTruthError,
    GroundTruthReader,
    GtConfig,
    GtUnavailableError,
    KeyframeFrames,
    LayoutPart,
    MujocoCameraService,
    PhaseWindow,
    PixelBox,
    PushProgress,
    StoredFrames,
    at_rest_series,
    binary_outcome_correct,
    build_goal_spec,
    completion_index,
    controller_configs_sha256,
    detector_failure_time,
    er_outcome_failure_modes,
    ever_lifted_series,
    facts_from_ground_truth,
    failure_mode_er_outcomes,
    failure_time_from_metrics,
    goal_series,
    load_gt_config,
    outcome_mode_agrees,
    phase_at,
    progress_bucket,
    push_fraction,
    read_goal_thresholds,
    released_series,
    snap_to_stored,
    target_region_entities,
    tilt_deg_from_quaternion,
    verify_config_hashes,
)
from robosearch.schemas.er import ERBox, EROutcome, ERProgress, ERTrajectoryStep
from robosearch.schemas.events import PhysicsEventType as Ev
from robosearch.schemas.segment import PhaseLabel
from robosearch.schemas.uri import uri_from_local_path
from robosearch.sim._collision import CLS_FINGER, CLS_OTHER_OBJECT, CLS_TARGET
from robosearch.sim.camera import TelemetryState
from robosearch.sim.er_keyframes import read_keyframes
from robosearch.storage.video_io import write_depth_mm, write_seg_ids
from tests.unit.pipeline import _er_fixtures as fx

pytestmark = pytest.mark.unit

BoolArr = NDArray[np.bool_]
F64 = NDArray[np.float64]
FloatArr = NDArray[np.floating[Any]]
TABLE_Z = fx.TABLE_TOP_Z_M


@pytest.fixture(scope="module")
def cfg() -> GtConfig:
    return load_gt_config()


# =========================================================================== config
def test_gt_yaml_matches_the_adr(cfg: GtConfig) -> None:
    g, t = cfg.geometry, cfg.temporal
    assert (g.min_visible_px, g.hit_dilation_px, g.box_iou_threshold) == (30, 2.0, 0.5)
    assert (g.reference_width_px, g.reference_height_px) == (320, 240)
    assert (t.hold_sec, t.max_time_gap_sec) == (0.5, 1.5)
    assert set(cfg.tasks) == {
        "pick_and_place",
        "cluttered_pick",
        "lift_and_hold_with_disturbance",
        "bin_place",
        "shelf_place",
        "stack",
        "push_slide",
    }
    assert cfg.tasks["push_slide"].progress == "push"
    assert cfg.progress.phase_buckets[PhaseLabel.APPROACH] is ERProgress.b0_20
    assert cfg.progress.ambiguous_phases == (PhaseLabel.RECOVERY,)
    assert cfg.progress.completed_bucket is ERProgress.b80_100
    with pytest.raises(KeyError, match="unknown_task"):
        cfg.task("unknown_task")


def _write_variant(tmp_path: Path, mutate: Callable[[dict[str, Any]], object]) -> Path:
    text = (Path(__file__).resolve().parents[3] / "configs/pipeline/er/gt.yaml").read_text("utf-8")
    doc = copy.deepcopy(cast("dict[str, Any]", yaml.safe_load(text)))  # pyright: ignore[reportUnknownMemberType]
    mutate(doc)
    out = tmp_path / "gt.yaml"
    out.write_text(yaml.safe_dump(doc), encoding="utf-8")  # pyright: ignore[reportUnknownMemberType]
    return out


def _typo(doc: dict[str, Any]) -> None:
    doc["geometry"]["min_visble_px"] = 1


def _drop_approach(doc: dict[str, Any]) -> None:
    del doc["progress"]["phase_buckets"]["APPROACH"]


def _drop_unclear(doc: dict[str, Any]) -> None:
    del doc["outcome"]["er_to_failure_modes"]["unclear"]


def test_unknown_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        load_gt_config(_write_variant(tmp_path, _typo))


def test_progress_table_must_cover_every_phase(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="does not cover"):
        load_gt_config(_write_variant(tmp_path, _drop_approach))


def test_outcome_table_must_cover_every_er_outcome(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="lacks"):
        load_gt_config(_write_variant(tmp_path, _drop_unclear))


# ======================================================================= goal series
Knots = list[tuple[float, float]]


def _axis(time: FloatArr, knots: Knots) -> F64:
    xs = [k[0] for k in knots]
    ys = [k[1] for k in knots]
    return np.asarray(np.interp(time, xs, ys), dtype=np.float64)


def _traj(time: FloatArr, x: Knots, y: Knots, z: Knots) -> F64:
    return np.stack([_axis(time, x), _axis(time, y), _axis(time, z)], axis=1)


def test_ever_lifted_is_strictly_above_the_threshold() -> None:
    time = np.arange(5) * 0.01
    pos = np.zeros((5, 3))
    pos[:, 2] = [0.0, 0.02, 0.03, 0.031, 0.01]
    inputs = fx.goal_inputs(time, pos)
    assert ever_lifted_series(inputs, 0.03).tolist() == [False, False, False, True, True]


def test_at_rest_is_at_most_the_speed_threshold() -> None:
    time = np.arange(3) * 0.01
    inputs = GoalInputs(
        time_sec=time,
        obj_pos_m=np.zeros((3, 3)),
        obj_vel_mps=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0500001, 0.0, 0.0]]),
        obj_tilt_deg=np.zeros(3),
        ee_contact=np.zeros(3, dtype=np.bool_),
        base_pos_m=np.zeros((3, 0, 3)),
        base_tilt_deg=np.zeros((3, 0)),
    )
    assert at_rest_series(inputs, 0.05).tolist() == [True, True, False]


def test_released_needs_a_grasp_then_a_gap() -> None:
    time = np.arange(200) * 0.01
    contact = np.zeros(200, dtype=np.bool_)
    contact[20:71] = True  # 0.20 .. 0.70 s
    rel = released_series(time, contact, grasp_confirm_sec=0.1, contact_loss_sec=0.1, atol_sec=1e-9)
    assert not rel[:71].any()  # never before the contact ends
    assert not rel[79]  # 0.09 s without contact
    assert rel[80] and rel[-1]  # 0.10 s without contact: released, and it stays so


def test_released_ignores_a_contact_blip_shorter_than_the_grasp_confirmation() -> None:
    time = np.arange(100) * 0.01
    contact = np.zeros(100, dtype=np.bool_)
    contact[20:29] = True  # nine samples = 0.09 s
    assert not released_series(
        time, contact, grasp_confirm_sec=0.1, contact_loss_sec=0.1, atol_sec=1e-9
    ).any()
    contact[29] = True  # ten samples = 0.10 s: a grasp
    assert released_series(
        time, contact, grasp_confirm_sec=0.1, contact_loss_sec=0.1, atol_sec=1e-9
    )[-1]


def test_released_without_any_contact_is_false() -> None:
    time = np.arange(50) * 0.01
    assert not released_series(
        time,
        np.zeros(50, dtype=np.bool_),
        grasp_confirm_sec=0.1,
        contact_loss_sec=0.1,
        atol_sec=1e-9,
    ).any()


def test_place_goal_holds_after_the_release() -> None:
    tr = fx.pick_place_trace()
    g = goal_series(fx.place_spec(), fx.goal_inputs(tr.time_sec, tr.pos, contact=tr.contact))
    first = int(np.flatnonzero(g)[0])
    assert 3.59 < tr.time_sec[first] < 3.63  # last contact 3.5 s + contact_loss_sec 0.1 s
    assert g[first:].all() and not g[:first].any()


def test_place_goal_fails_when_the_object_is_not_released_or_not_lifted() -> None:
    tr = fx.pick_place_trace()
    still_held = np.ones_like(tr.contact)
    assert not goal_series(
        fx.place_spec(), fx.goal_inputs(tr.time_sec, tr.pos, contact=still_held)
    ).any()
    flat = tr.pos.copy()
    flat[:, 2] = 0.4305  # never above the lift threshold
    assert not goal_series(
        fx.place_spec(), fx.goal_inputs(tr.time_sec, flat, contact=tr.contact)
    ).any()


def test_hold_goal_needs_contact_lift_and_height() -> None:
    time = np.arange(0, 6.0, 0.01)
    pos = _traj(
        time,
        [(0, 0.55), (9, 0.55)],
        [(0, -0.12), (9, -0.12)],
        [(0, 0.4305), (1, 0.4305), (2, 0.5505), (9, 0.5505)],
    )
    contact = (time >= 1.0) & (time < 4.0)
    spec = GoalSpec(kind="hold", thresholds=fx.thresholds())
    g = goal_series(spec, fx.goal_inputs(time, pos, contact=contact))
    assert not g[time < 1.4].any()  # height 0.05 is reached at about 1.42 s
    assert g[(time > 1.5) & (time < 3.9)].all()
    assert not g[time > 4.05].any()  # contact lost: no longer held


def _placed_trace(raise_after_3: float = 0.0) -> tuple[F64, F64, BoolArr]:
    tr = fx.pick_place_trace()
    pos = tr.pos.copy()
    pos[:, 2] += raise_after_3 * np.clip((tr.time_sec - 3.0) / 0.5, 0.0, 1.0)
    return tr.time_sec, pos, tr.contact


def test_bin_goal_footprint_and_wall() -> None:
    time, pos, contact = _placed_trace()
    spec = GoalSpec(
        kind="bin",
        thresholds=fx.thresholds(),
        place_xy_m=(0.40, 0.20),
        bin_inner_half_m=(0.08, 0.08),
        bin_wall_top_z_m=0.466,
    )
    assert goal_series(spec, fx.goal_inputs(time, pos, contact=contact))[-1]
    off = pos.copy()
    off[:, 0] += 0.08 * np.clip((time - 2.5) / 0.5, 0.0, 1.0)  # |dx| 0.08 > 0.08 - 0.01
    assert not goal_series(spec, fx.goal_inputs(time, off, contact=contact))[-1]
    inside = pos.copy()
    inside[:, 0] += 0.069 * np.clip((time - 2.5) / 0.5, 0.0, 1.0)  # |dx| 0.069 <= 0.07
    assert goal_series(spec, fx.goal_inputs(time, inside, contact=contact))[-1]
    time2, high, contact2 = _placed_trace(raise_after_3=0.06)  # centre z 0.4905 > wall top 0.466
    assert not goal_series(spec, fx.goal_inputs(time2, high, contact=contact2))[-1]


def test_shelf_goal_height_above_the_table() -> None:
    time, pos, contact = _placed_trace(raise_after_3=0.2)  # rests 0.2 m above its start
    spec = GoalSpec(
        kind="shelf", thresholds=fx.thresholds(), place_xy_m=(0.40, 0.20), shelf_rest_height_m=0.2
    )
    assert goal_series(spec, fx.goal_inputs(time, pos, contact=contact))[-1]
    wrong = GoalSpec(
        kind="shelf", thresholds=fx.thresholds(), place_xy_m=(0.40, 0.20), shelf_rest_height_m=0.22
    )
    assert not goal_series(wrong, fx.goal_inputs(time, pos, contact=contact))[-1]  # 0.02 > 0.01
    far = GoalSpec(
        kind="shelf", thresholds=fx.thresholds(), place_xy_m=(0.45, 0.20), shelf_rest_height_m=0.2
    )
    assert not goal_series(far, fx.goal_inputs(time, pos, contact=contact))[-1]  # 0.05 > 0.04


def _stack_inputs(
    time: F64, pos: F64, contact: BoolArr, *, base_dx: F64 | None = None, tilt: F64 | None = None
) -> GoalInputs:
    base = np.zeros((len(time), 1, 3))
    base[:, 0, :] = [0.40, 0.20, 0.4305]
    if base_dx is not None:
        base[:, 0, 0] += base_dx
    bt = np.zeros((len(time), 1)) if tilt is None else tilt[:, None]
    return fx.goal_inputs(time, pos, contact=contact, base_pos=base, base_tilt=bt)


def test_stack_goal_and_cumulative_stability() -> None:
    time, pos, contact = _placed_trace(raise_after_3=0.06)  # z = base 0.4305 + 0.03 + 0.03
    spec = GoalSpec(
        kind="stack",
        thresholds=fx.thresholds(),
        stack_top_offset_m=0.03,
        stack_rest_offset_m=0.03,
    )
    assert goal_series(spec, _stack_inputs(time, pos, contact))[-1]
    # a base displaced by 0.03 m between 2.5 s and 2.8 s and put back: the collapse stays on record
    bump = np.where((time > 2.5) & (time < 2.8), 0.03, 0.0)
    g = goal_series(spec, _stack_inputs(time, pos, contact, base_dx=bump))
    assert not g.any()
    tilt = np.where(time > 2.0, 31.0, 0.0)  # tilted beyond 30 deg
    assert not goal_series(spec, _stack_inputs(time, pos, contact, tilt=tilt)).any()
    small = np.where(time > 2.5, 0.019, 0.0)  # below the displacement limit
    assert goal_series(spec, _stack_inputs(time, pos, contact, base_dx=small))[-1]


def test_push_goal_target_tilt_and_sphere_exemption() -> None:
    time = np.arange(0, 4.0, 0.01)
    pos = _traj(
        time,
        [(0, 0.55), (1, 0.55), (2, 0.65), (9, 0.65)],
        [(0, -0.12), (9, -0.12)],
        [(0, 0.4305), (9, 0.4305)],
    )
    spec = GoalSpec(kind="push", thresholds=fx.thresholds(), place_xy_m=(0.65, -0.12))
    assert goal_series(spec, fx.goal_inputs(time, pos, tilt=np.full(len(time), 5.0)))[-1]
    assert not goal_series(spec, fx.goal_inputs(time, pos, tilt=np.full(len(time), 40.0)))[-1]
    sphere = GoalSpec(
        kind="push", thresholds=fx.thresholds(), place_xy_m=(0.65, -0.12), check_tilt=False
    )
    assert goal_series(sphere, fx.goal_inputs(time, pos, tilt=np.full(len(time), 40.0)))[-1]
    short = GoalSpec(kind="push", thresholds=fx.thresholds(), place_xy_m=(0.70, -0.12))
    assert not goal_series(short, fx.goal_inputs(time, pos))[-1]  # 0.05 m away > 0.035


def test_goal_spec_rejects_a_missing_geometry() -> None:
    with pytest.raises(ValueError, match="place_xy_m"):
        GoalSpec(kind="place", thresholds=fx.thresholds())
    with pytest.raises(ValueError, match="bin_inner_half_m"):
        GoalSpec(kind="bin", thresholds=fx.thresholds(), place_xy_m=(0.0, 0.0))


def test_goal_series_nan_state_is_false_not_an_error() -> None:
    tr = fx.pick_place_trace()
    pos = tr.pos.copy()
    pos[100:200] = np.nan
    g = goal_series(fx.place_spec(), fx.goal_inputs(tr.time_sec, pos, contact=tr.contact))
    assert not g[100:200].any()
    assert g[-1]


def test_tilt_from_quaternion() -> None:
    q = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [math.cos(0.25), math.sin(0.25), 0.0, 0.0],
            [math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0],
        ]
    )
    tilt = tilt_deg_from_quaternion(q)
    assert tilt == pytest.approx([0.0, math.degrees(0.5), 90.0], abs=1e-9)
    yaw = np.array([[math.cos(0.7), 0.0, 0.0, math.sin(0.7)]])  # pure yaw: no tilt
    assert tilt_deg_from_quaternion(yaw)[0] == pytest.approx(0.0, abs=1e-6)


# ===================================================================== completion time
def _bools(n: int, lo: int, hi: int) -> BoolArr:
    out = np.zeros(n, dtype=np.bool_)
    out[lo : hi + 1] = True
    return out


def test_completion_needs_hold_sec_of_goal() -> None:
    time = np.arange(100) * 0.01  # 0.00 .. 0.99
    held = _bools(100, 10, 99)
    assert completion_index(held, time, hold_sec=0.5) == 10
    exact = _bools(100, 10, 60)  # true at 0.10 .. 0.60 inclusive: exactly hold_sec from 0.10
    assert completion_index(exact, time, hold_sec=0.5) == 10  # [0.10, 0.60] is all true
    short = _bools(100, 10, 59)  # false again at 0.60: 0.49 s only
    assert completion_index(short, time, hold_sec=0.5) is None


def test_completion_window_is_cut_at_the_episode_end() -> None:
    time = np.arange(100) * 0.01
    late = _bools(100, 90, 99)  # true for the last 0.09 s: "or to the episode end"
    assert completion_index(late, time, hold_sec=0.5) == 90
    gap = late.copy()
    gap[95] = False  # a dip inside the window: the run 96..99 (to the end) is the next candidate
    assert completion_index(gap, time, hold_sec=0.5) == 96


def test_completion_skips_a_run_that_breaks_then_finds_the_next() -> None:
    time = np.arange(300) * 0.01
    goal = _bools(300, 20, 40) | _bools(300, 100, 299)  # a short run, then a long one
    assert completion_index(goal, time, hold_sec=0.5) == 100


def test_completion_never_true_or_empty() -> None:
    time = np.arange(50) * 0.01
    assert completion_index(np.zeros(50, dtype=np.bool_), time, hold_sec=0.5) is None
    assert completion_index(np.zeros(0, dtype=np.bool_), np.zeros(0), hold_sec=0.5) is None
    with pytest.raises(ValueError, match="length"):
        completion_index(np.ones(3, dtype=np.bool_), time, hold_sec=0.5)


def test_snap_to_stored() -> None:
    time = fx.irregular_time(500)
    target = float(time[250])
    assert snap_to_stored(time, target + 1e-4, max_gap_sec=None) == target
    assert snap_to_stored(time, 0.0, max_gap_sec=None) == 0.0
    assert snap_to_stored(time, float(time[-1]) + 10.0, max_gap_sec=None) is None
    assert snap_to_stored(time, math.nan, max_gap_sec=None) is None
    mid = 0.5 * (float(time[10]) + float(time[11]))
    assert snap_to_stored(time, mid, max_gap_sec=1e-9) is None  # farther than allowed


# ======================================================================== failure time
def test_failure_time_drop_is_the_earliest_of_drop_collapse_topple(cfg: GtConfig) -> None:
    metrics = {
        "drop_onset_sec": 3.0,
        "collapse_onset_sec": 2.5,
        "slip_onset_sec": 2.0,
        "topple_onset_sec": 2.7,
        "collision_onset_sec": 1.0,
    }
    assert failure_time_from_metrics(metrics, "drop", cfg.failure_time) == (
        "collapse_onset_sec",
        2.5,
    )
    assert failure_time_from_metrics({"topple_onset_sec": 2.8}, "drop", cfg.failure_time) == (
        "topple_onset_sec",
        2.8,
    )


def test_failure_time_collision_and_slip(cfg: GtConfig) -> None:
    metrics = {"collision_onset_sec": 1.5, "slip_onset_sec": 2.0, "drop_onset_sec": 3.0}
    assert failure_time_from_metrics(metrics, "collision", cfg.failure_time) == (
        "collision_onset_sec",
        1.5,
    )
    assert failure_time_from_metrics(metrics, "slip", cfg.failure_time) == ("slip_onset_sec", 2.0)


@pytest.mark.parametrize("mode", ["timeout", "none", "divergence", "unknown"])
def test_failure_time_none_for_timeout_and_success(cfg: GtConfig, mode: str) -> None:
    metrics = {"timeout_onset_sec": 5.0, "slip_onset_sec": 2.0, "drop_onset_sec": 3.0}
    assert failure_time_from_metrics(metrics, mode, cfg.failure_time) is None


def test_failure_time_missing_or_bad_onset(cfg: GtConfig) -> None:
    assert failure_time_from_metrics({}, "drop", cfg.failure_time) is None
    bad: dict[str, float] = {"drop_onset_sec": math.nan, "collapse_onset_sec": math.inf}
    assert failure_time_from_metrics(bad, "drop", cfg.failure_time) is None


def test_detector_failure_time(cfg: GtConfig) -> None:
    events = [
        fx.event(Ev.CONTACT_START, 1.0),
        fx.event(Ev.OBJECT_DROP, 4.0),
        fx.event(Ev.GRASP_LOSS, 3.9),
        fx.event(Ev.COLLISION_UNEXPECTED, 5.0),
    ]
    assert detector_failure_time(events, "drop", cfg.failure_time) == (Ev.GRASP_LOSS, 3.9)
    assert detector_failure_time(events, "collision", cfg.failure_time) == (
        Ev.COLLISION_UNEXPECTED,
        5.0,
    )
    assert detector_failure_time(events, "slip", cfg.failure_time) == (Ev.GRASP_LOSS, 3.9)
    assert detector_failure_time(events, "timeout", cfg.failure_time) is None
    assert detector_failure_time([], "drop", cfg.failure_time) is None


# ===================================================================== progress table
WINDOWS = (
    PhaseWindow(0.0, 1.0, PhaseLabel.APPROACH),
    PhaseWindow(1.0, 1.2, PhaseLabel.CONTACT),
    PhaseWindow(1.2, 2.5, PhaseLabel.GRASP_LIFT),
    PhaseWindow(2.5, 3.5, PhaseLabel.MANIPULATE),
    PhaseWindow(3.5, 4.0, PhaseLabel.RECOVERY),
    PhaseWindow(4.0, 6.0, PhaseLabel.RELEASE),
)
PHASE_TASKS = (
    "pick_and_place",
    "cluttered_pick",
    "lift_and_hold_with_disturbance",
    "bin_place",
    "shelf_place",
    "stack",
)


def _bucket(
    cfg: GtConfig,
    task: str,
    t_cut: float,
    *,
    completion: float | None = None,
    loss: tuple[float, ...] = (),
    push: PushProgress | None = None,
) -> tuple[ERProgress | None, bool]:
    res = progress_bucket(
        task=cfg.task(task),
        cfg=cfg.progress,
        t_cut_sec=t_cut,
        completion_time_sec=completion,
        windows=WINDOWS,
        loss_times_sec=loss,
        push=push,
    )
    return res.bucket, res.ambiguous


@pytest.mark.parametrize("task", PHASE_TASKS)
def test_progress_phase_table(cfg: GtConfig, task: str) -> None:
    assert _bucket(cfg, task, 0.5) == (ERProgress.b0_20, False)
    assert _bucket(cfg, task, 1.1) == (ERProgress.b20_40, False)
    assert _bucket(cfg, task, 2.0) == (ERProgress.b40_60, False)
    assert _bucket(cfg, task, 3.0) == (ERProgress.b60_80, False)
    assert _bucket(cfg, task, 3.7) == (None, True)  # RECOVERY: ambiguous, excluded and counted
    assert _bucket(cfg, task, 5.0) == (ERProgress.b60_80, False)  # RELEASE, nothing lost


@pytest.mark.parametrize("task", PHASE_TASKS)
def test_progress_rule_one_completion_wins(cfg: GtConfig, task: str) -> None:
    assert _bucket(cfg, task, 5.0, completion=4.5) == (ERProgress.b80_100, False)
    assert _bucket(cfg, task, 4.5, completion=4.5) == (ERProgress.b80_100, False)  # >= completion
    assert _bucket(cfg, task, 4.4, completion=4.5) == (ERProgress.b60_80, False)
    # even a RECOVERY window is complete once the goal was reached
    assert _bucket(cfg, task, 3.7, completion=3.6) == (ERProgress.b80_100, False)


def test_progress_release_after_a_loss_is_the_object_lost_bucket(cfg: GtConfig) -> None:
    assert _bucket(cfg, "stack", 5.0, loss=(4.2,)) == (ERProgress.b20_40, False)
    assert _bucket(cfg, "stack", 5.0, loss=(5.0,)) == (ERProgress.b20_40, False)  # "at or before"
    assert _bucket(cfg, "stack", 4.5, loss=(4.6,)) == (ERProgress.b60_80, False)  # loss comes later
    # a loss before the RELEASE window still counts: the object is gone
    assert _bucket(cfg, "bin_place", 4.5, loss=(3.6,)) == (ERProgress.b20_40, False)


def test_progress_boundary_belongs_to_the_next_window(cfg: GtConfig) -> None:
    assert _bucket(cfg, "pick_and_place", 1.0) == (ERProgress.b20_40, False)
    assert _bucket(cfg, "pick_and_place", 6.0) == (ERProgress.b60_80, False)  # last window closed


def test_progress_without_a_window_raises_unavailable(cfg: GtConfig) -> None:
    with pytest.raises(GtUnavailableError) as err:
        progress_bucket(
            task=cfg.task("stack"),
            cfg=cfg.progress,
            t_cut_sec=1.0,
            completion_time_sec=None,
            windows=(),
            loss_times_sec=(),
            push=None,
        )
    assert err.value.reason == "no_phase_window"
    with pytest.raises(GtUnavailableError):
        progress_bucket(
            task=cfg.task("stack"),
            cfg=cfg.progress,
            t_cut_sec=99.0,
            completion_time_sec=None,
            windows=WINDOWS,
            loss_times_sec=(),
            push=None,
        )


@pytest.mark.parametrize(
    ("fraction", "bucket"),
    [
        (0.0, ERProgress.b0_20),
        (0.19, ERProgress.b0_20),
        (0.2, ERProgress.b20_40),
        (0.55, ERProgress.b40_60),
        (0.79, ERProgress.b60_80),
        (0.99, ERProgress.b80_100),
        (1.0, ERProgress.b80_100),  # p = 1 sits in the last bucket
    ],
)
def test_progress_push_slide_fraction(cfg: GtConfig, fraction: float, bucket: ERProgress) -> None:
    got = _bucket(cfg, "push_slide", 2.0, push=PushProgress(fraction=fraction, toppled=False))
    assert got == (bucket, False)


def test_progress_push_slide_rules(cfg: GtConfig) -> None:
    topple = PushProgress(fraction=0.5, toppled=True)
    assert _bucket(cfg, "push_slide", 2.0, push=topple) == (None, True)  # after a topple
    assert _bucket(cfg, "push_slide", 5.0, completion=4.0, push=topple) == (
        ERProgress.b80_100,
        False,
    )  # Rule 1 first
    with pytest.raises(ValueError, match="push"):
        _bucket(cfg, "push_slide", 2.0, push=None)


def test_push_fraction_projects_on_the_push_direction() -> None:
    start = np.array([0.55, -0.12])
    # direction +y (pi/2), distance 0.2: moved 0.1 along it and 0.3 sideways
    assert push_fraction(start, start + np.array([0.3, 0.1]), math.pi / 2, 0.2) == pytest.approx(
        0.5
    )
    assert push_fraction(start, start + np.array([0.0, 0.5]), math.pi / 2, 0.2) == 1.0  # clipped
    assert push_fraction(start, start + np.array([0.0, -0.1]), math.pi / 2, 0.2) == 0.0  # backwards
    assert push_fraction(start, start, 0.0, 0.2) == 0.0
    assert push_fraction(start, np.array([math.nan, 0.0]), 0.0, 0.2) == 0.0
    with pytest.raises(ValueError, match="distance"):
        push_fraction(start, start, 0.0, 0.0)


def test_phase_at() -> None:
    assert phase_at(WINDOWS, 0.0, atol_sec=1e-6) is PhaseLabel.APPROACH
    assert phase_at(WINDOWS, 1.0 - 1e-9, atol_sec=1e-6) is PhaseLabel.CONTACT  # within tolerance
    assert phase_at(WINDOWS, 6.0, atol_sec=1e-6) is PhaseLabel.RELEASE
    assert phase_at(WINDOWS, 7.0, atol_sec=1e-6) is None
    assert phase_at((), 1.0, atol_sec=1e-6) is None


# ====================================================================== outcome mapping
ER_MODES: list[tuple[EROutcome, frozenset[str]]] = [
    (EROutcome.success, frozenset({"none"})),
    (EROutcome.object_dropped, frozenset({"drop"})),
    (EROutcome.object_toppled, frozenset({"drop"})),
    (EROutcome.collision, frozenset({"collision"})),
    (EROutcome.not_completed, frozenset({"timeout", "slip"})),
    (EROutcome.unclear, frozenset[str]()),
]
MODE_OUTCOMES: list[tuple[str, frozenset[EROutcome]]] = [
    ("none", frozenset({EROutcome.success})),
    ("drop", frozenset({EROutcome.object_dropped, EROutcome.object_toppled})),
    ("collision", frozenset({EROutcome.collision})),
    ("slip", frozenset({EROutcome.not_completed})),
    ("timeout", frozenset({EROutcome.not_completed})),
    ("divergence", frozenset[EROutcome]()),
]


@pytest.mark.parametrize(("er", "modes"), ER_MODES)
def test_er_outcome_to_failure_modes(cfg: GtConfig, er: EROutcome, modes: frozenset[str]) -> None:
    assert er_outcome_failure_modes(er, cfg.outcome) == frozenset(modes)


@pytest.mark.parametrize(("mode", "outcomes"), MODE_OUTCOMES)
def test_failure_mode_to_er_outcomes(
    cfg: GtConfig, mode: str, outcomes: frozenset[EROutcome]
) -> None:
    assert failure_mode_er_outcomes(mode, cfg.outcome) == frozenset(outcomes)


def test_outcome_mode_agreement(cfg: GtConfig) -> None:
    oc = cfg.outcome
    assert outcome_mode_agrees(EROutcome.not_completed, "slip", oc) is True
    assert outcome_mode_agrees(EROutcome.not_completed, "timeout", oc) is True
    assert outcome_mode_agrees(EROutcome.object_toppled, "drop", oc) is True
    assert outcome_mode_agrees(EROutcome.collision, "drop", oc) is False
    assert outcome_mode_agrees(EROutcome.success, "none", oc) is True
    assert outcome_mode_agrees(EROutcome.success, "timeout", oc) is False
    assert outcome_mode_agrees(EROutcome.unclear, "drop", oc) is None  # no answer: not scored


def test_binary_outcome_counts_unclear_as_wrong() -> None:
    assert binary_outcome_correct(EROutcome.success, True) is True
    assert binary_outcome_correct(EROutcome.success, False) is False
    assert binary_outcome_correct(EROutcome.collision, False) is True
    assert binary_outcome_correct(EROutcome.collision, True) is False
    assert binary_outcome_correct(EROutcome.unclear, True) is False
    assert binary_outcome_correct(EROutcome.unclear, False) is False


# ============================================================ facts / config hashes / region
def _doc() -> dict[str, Any]:
    return {
        "episode_id": fx.EPISODE_ID,
        "episode": {
            "episode_id": fx.EPISODE_ID,
            "task_type": "stack",
            "robot_model": "ur5e_2f85",
            "task_success": False,
            "failure_mode": "drop",
            "controller_params": {
                "place_xy_m": [0.45, -0.21],
                "place_height_m": 0.46,
                "target_object": "box",
                "controller_configs_sha256": "c" * 64,
                "scenario_config_sha256": "d" * 64,
            },
        },
        "applied_params": {"object_body": "object_box"},
        "outcome": {"metrics": {"collapse_onset_sec": 2.5, "grasp_established": 1.0}},
        "scenario": {
            "layout": {
                "target": {"shape": "box", "slot": "box"},
                "place_xy_m": [0.45, -0.21],
                "place_height_m": 0.46,
                "place_target": "stack",
                "parts": [
                    {
                        "name": "stack_base_1",
                        "kind": "stack_base",
                        "shape": "box",
                        "pos_m": [0.45, -0.21, 0.4305],
                        "size_m": [0.03, 0.03, 0.03],
                        "free": True,
                    },
                    {
                        "name": "stack_base_2",
                        "kind": "stack_base",
                        "shape": "box",
                        "pos_m": [0.45, -0.21, 0.491],
                        "size_m": [0.03, 0.03, 0.03],
                        "free": True,
                    },
                ],
            },
            "resolved": {"push_direction_rad": None, "push_distance_m": None},
        },
    }


def test_facts_from_ground_truth_reads_the_lake_document() -> None:
    f = facts_from_ground_truth(_doc())
    assert (f.task_type, f.robot_model, f.failure_mode, f.task_success) == (
        "stack",
        "ur5e_2f85",
        "drop",
        False,
    )
    assert f.object_body == "object_box" and f.target_slot == "box" and f.target_shape == "box"
    assert f.place_xy_m == (0.45, -0.21) and f.place_height_m == 0.46
    assert [p.name for p in f.layout_parts] == ["stack_base_1", "stack_base_2"]
    assert f.layout_parts[1].pos_m[2] == 0.491 and f.layout_parts[0].free
    assert f.metrics["collapse_onset_sec"] == 2.5
    assert f.controller_configs_sha256 == "c" * 64 and f.scenario_config_sha256 == "d" * 64
    assert f.push_direction_rad is None


def test_facts_from_a_legacy_document_without_scenario() -> None:
    doc = _doc()
    del doc["scenario"]
    doc["episode"]["task_type"] = "pick_and_place"
    f = facts_from_ground_truth(doc)
    assert f.layout_parts == () and f.target_slot == "box"
    assert f.place_xy_m == (0.45, -0.21)  # from the controller parameters


def test_facts_reject_a_document_without_an_episode() -> None:
    with pytest.raises(ValueError, match="episode"):
        facts_from_ground_truth({"outcome": {}})


def test_verify_config_hashes() -> None:
    f = facts_from_ground_truth(_doc())
    verify_config_hashes(f, controller_sha256="c" * 64, scenario_sha256="d" * 64)
    with pytest.raises(ConfigMismatchError, match="controller"):
        verify_config_hashes(f, controller_sha256="x" * 64, scenario_sha256="d" * 64)
    with pytest.raises(ConfigMismatchError, match="scenario"):
        verify_config_hashes(f, controller_sha256="c" * 64, scenario_sha256="x" * 64)
    assert ConfigMismatchError.reason == "gt_config_mismatch"
    doc = _doc()
    del doc["episode"]["controller_params"]["scenario_config_sha256"]
    with pytest.raises(ConfigMismatchError, match="no stored"):  # fail closed
        verify_config_hashes(
            facts_from_ground_truth(doc), controller_sha256="c" * 64, scenario_sha256="d" * 64
        )


def test_target_region_entities() -> None:
    parts = facts_from_ground_truth(_doc()).layout_parts
    assert target_region_entities("stack", parts) == ("stack_base_2",)  # the highest base
    bin_part = LayoutPart("bin", "bin", "box", (0.4, 0.2, 0.4), (0.08, 0.08, 0.06, 0.006, 0.006))
    shelf = LayoutPart("shelf_board", "shelf", "box", (0.3, 0.1, 0.6), (0.1, 0.08, 0.005))
    assert target_region_entities("bin_place", (bin_part,)) == ("bin",)
    assert target_region_entities("shelf_place", (shelf,)) == ("shelf_board",)
    for task in (
        "pick_and_place",
        "cluttered_pick",
        "lift_and_hold_with_disturbance",
        "push_slide",
    ):
        assert target_region_entities(task, parts) == ()
    assert target_region_entities("bin_place", ()) == ()  # layout without a bin


# ============================================================================ the reader
def test_completion_uses_the_stored_time_axis() -> None:
    tr = fx.pick_place_trace()
    reader = fx.make_reader(trace=tr)
    res = reader.completion()
    assert res.status is CompletionStatus.ok
    assert res.time_sec is not None and res.index is not None
    assert res.time_sec == float(tr.time_sec[res.index])  # a stored value, not index arithmetic
    assert bool(np.isin(res.time_sec, tr.time_sec))
    assert 3.59 < res.time_sec < 3.63
    assert abs(res.time_sec - res.index * 0.002) > 1e-5  # the axis is irregular on purpose


def test_completion_is_none_for_a_failed_episode_even_if_the_goal_holds() -> None:
    reader = fx.make_reader(task_success=False, failure_mode="drop", metrics={})
    res = reader.completion()
    assert res.status is CompletionStatus.not_applicable and res.time_sec is None
    timeout = fx.make_reader(task_success=False, failure_mode="timeout")
    assert timeout.completion().time_sec is None


def test_completion_gt_unavailable_when_a_success_does_not_hold_at_the_end() -> None:
    reader = fx.make_reader(trace=fx.pick_place_trace(drop_at_end=True))
    res = reader.completion()
    assert res.status is CompletionStatus.gt_unavailable and res.time_sec is None


def test_failure_times_monitor_snapped_and_detector_separate() -> None:
    tr = fx.pick_place_trace()
    metrics = {"drop_onset_sec": 3.01, "collapse_onset_sec": 2.5, "slip_onset_sec": 2.99}
    events = [fx.event(Ev.GRASP_LOSS, 2.6), fx.event(Ev.OBJECT_DROP, 2.7)]
    reader = fx.make_reader(
        trace=tr, task_success=False, failure_mode="drop", metrics=metrics, events=events
    )
    ft = reader.failure_times()
    assert ft.monitor_key == "collapse_onset_sec"
    assert ft.monitor_sec is not None and bool(np.isin(ft.monitor_sec, tr.time_sec))
    assert abs(ft.monitor_sec - 2.5) <= 0.002
    assert ft.detector_token is Ev.GRASP_LOSS and ft.detector_sec is not None
    assert bool(np.isin(ft.detector_sec, tr.time_sec)) and abs(ft.detector_sec - 2.6) <= 0.002
    assert not ft.detector_gap_candidate


def test_failure_times_detector_gap_candidate() -> None:
    reader = fx.make_reader(
        task_success=False, failure_mode="drop", metrics={"drop_onset_sec": 3.0}, events=[]
    )
    ft = reader.failure_times()
    assert ft.monitor_sec is not None and ft.detector_sec is None
    assert ft.detector_gap_candidate  # the monitor saw it, the detector did not (B-73)


def test_failure_times_none_for_timeout_and_success() -> None:
    timeout = fx.make_reader(
        task_success=False, failure_mode="timeout", metrics={"timeout_onset_sec": 5.0}
    )
    ft = timeout.failure_times()
    assert ft.monitor_sec is None and ft.detector_sec is None and not ft.detector_gap_candidate
    ok = fx.make_reader().failure_times()
    assert ok.monitor_sec is None and ok.failure_mode == "none"


def test_progress_at_a_stored_cut_time() -> None:
    tr = fx.pick_place_trace()
    reader = fx.make_reader(trace=tr)
    assert reader.progress_at(float(tr.time_sec[250])).bucket is ERProgress.b0_20  # ~0.5 s
    assert reader.progress_at(float(tr.time_sec[1500])).bucket is ERProgress.b60_80  # ~3.0 s
    assert reader.progress_at(float(tr.time_sec[2200])).bucket is ERProgress.b80_100  # >= 3.6 s
    with pytest.raises(ValueError, match="stored time"):
        reader.progress_at(0.123456)


def test_progress_after_a_loss_uses_the_detector_event_time() -> None:
    tr = fx.pick_place_trace()
    loss = [fx.event(Ev.GRASP_LOSS, 3.6)]
    reader = fx.make_reader(
        trace=tr, task_success=False, failure_mode="drop", metrics={}, events=loss
    )
    before = float(tr.time_sec[np.searchsorted(tr.time_sec, 3.55)])
    after = float(tr.time_sec[np.searchsorted(tr.time_sec, 3.9)])
    assert reader.progress_at(before).bucket is ERProgress.b60_80  # RELEASE, nothing lost yet
    assert reader.progress_at(after).bucket is ERProgress.b20_40  # RELEASE, object lost


def test_progress_ambiguous_phase_is_flagged() -> None:
    tr = fx.pick_place_trace()
    windows = list(fx.default_windows())
    windows[-1] = PhaseWindow(3.5, 6.0, PhaseLabel.RECOVERY)
    reader = fx.make_reader(trace=tr, task_success=False, failure_mode="timeout", windows=windows)
    res = reader.progress_at(float(tr.time_sec[2000]))
    assert res.ambiguous and res.bucket is None


def test_no_annotation_means_progress_unavailable() -> None:
    reader = fx.make_reader(windows=[])
    with pytest.raises(GtUnavailableError) as err:
        reader.progress_at(float(reader.time_sec[10]))
    assert err.value.reason == "no_phase_window"


# --------------------------------------------------------------------------- frames, entities
def _frames_reader(
    *,
    task_type: str = "pick_and_place",
    parts: tuple[LayoutPart, ...] | None = None,
    camera: fx.FakeCameraService | None = None,
    depth: NDArray[np.uint16] | None = None,
) -> Any:
    tr = fx.pick_place_trace()
    f0 = fx.seg_frame(
        robot=(0, 6, 0, 40),
        object_cylinder=(10, 16, 4, 10),  # 36 px, columns 4..9, rows 10..15
        distractor_1=(2, 7, 20, 25),  # 25 px: below min_visible_px = 30
        obstacle_1=(12, 20, 14, 20),  # 48 px
        bin=(8, 20, 24, 31),  # 84 px
    )
    f1 = fx.seg_frame(
        object_cylinder=(10, 16, 4, 10),
        distractor_1=(2, 8, 20, 26),  # 36 px: visible
        obstacle_1=(12, 20, 14, 20),
    )
    f2 = fx.seg_frame(robot=(0, 6, 0, 40))  # the target left the view
    frames = fx.make_frames(tr.time_sec, [0, 900, 1800], [f0, f1, f2], depth_mm=depth)
    return fx.make_reader(
        trace=tr,
        frames=frames,
        camera=camera,
        task_type=task_type,
        parts=fx.layout_parts() if parts is None else parts,
    )


def test_frame_lookup_uses_stored_timestamps() -> None:
    reader = _frames_reader()
    stamps = reader.frame_timestamps_sec
    assert reader.frame_count == 3
    assert reader.frame_index_at_time(float(stamps[1])) == 1
    with pytest.raises(ValueError, match="stored"):
        reader.frame_index_at_time(900 * 0.002)  # k * dt is not a stored time
    with pytest.raises(ValueError, match="stored"):
        reader.frame_index_at_time(float(stamps[1]) + 1e-7)
    assert reader.nearest_frame_index(float(stamps[1]) + 0.01) == 1
    assert reader.nearest_frame_index(-5.0) == 0 and reader.nearest_frame_index(99.0) == 2
    assert reader.frame_step(1) == 900


def test_frame_entities_masks_boxes_visibility() -> None:
    reader = _frames_reader()
    fg = reader.frame_ground_truth(0)
    assert (fg.width, fg.height, fg.min_visible_px) == (320, 240, 30)
    assert fg.hit_dilation_px == pytest.approx(2.0)
    target = fg.target
    assert target is not None and target.name == "object_cylinder" and target.n_px == 36
    assert target.visible and target.box == PixelBox(4.0, 10.0, 10.0, 16.0)
    assert target.family == "cylinder" and target.kind == "object"
    distractor = fg.entity("distractor_1")
    assert distractor is not None and distractor.n_px == 25 and not distractor.visible
    assert distractor.family == "sphere"  # from the layout shape
    obstacle = fg.entity("obstacle_1")
    assert obstacle is not None and obstacle.family == "obstacle" and obstacle.visible
    assert fg.entity("bin") is not None and fg.entity("nope") is None
    assert fg.t_sec == float(reader.frame_timestamps_sec[0])


def test_counts_only_visible_scene_objects() -> None:
    reader = _frames_reader()
    c0 = reader.frame_ground_truth(0).counts()
    assert (c0.target, c0.distractors, c0.obstacles, c0.stack_bases) == (1, 0, 1, 0)
    assert c0.total == 2  # the 25 px distractor, the robot, the bin and the table do not count
    c1 = reader.frame_ground_truth(1).counts()
    assert (c1.target, c1.distractors, c1.obstacles, c1.total) == (1, 1, 1, 3)
    c2 = reader.frame_ground_truth(2).counts()
    assert c2.total == 0 and c2.target == 0  # target out of view: nothing visible


def test_frame_ground_truth_is_cached() -> None:
    reader = _frames_reader()
    assert reader.frame_ground_truth(0) is reader.frame_ground_truth(0)


def test_point_hit_in_normalized_coordinates() -> None:
    fg = _frames_reader().frame_ground_truth(0)
    # (y, x) = (54, 22) -> pixel (u, v) = (7.04, 12.96): inside the target's pixels
    assert fg.point_hit("object_cylinder", 54, 22)
    assert not fg.point_hit("object_cylinder", 500, 500)
    # one pixel outside (u = 10.5): inside the 2 px dilation; u = 12.5: three pixels away
    assert fg.point_hit("object_cylinder", 54.0, 32.8125)
    assert not fg.point_hit("object_cylinder", 54.0, 39.0625)
    assert not fg.point_hit("no_such_entity", 54, 22)
    assert fg.point_distance("object_cylinder", 54.0, 39.0625) == pytest.approx(3.0)
    assert fg.point_distance("no_such_entity", 54, 22) is None


def test_point_hit_on_a_target_out_of_view_is_false() -> None:
    fg = _frames_reader().frame_ground_truth(2)
    assert not fg.point_hit("object_cylinder", 54, 22)  # no pixels: never a hit
    assert fg.target is not None and fg.target.n_px == 0 and not fg.target.visible


def test_truth_boxes_and_match() -> None:
    reader = _frames_reader()
    fg = reader.frame_ground_truth(0)
    names = {t.name for t in fg.truth_boxes()}
    assert names == {"object_cylinder", "obstacle_1", "bin", "robot"}  # visible and in box kinds
    boxes = [
        ERBox(y=42, x=13, y2=67, x2=31, label="cylinder"),  # the target
        ERBox(y=50, x=44, y2=83, x2=62, label="pillar"),  # the obstacle
        ERBox(y=33, x=75, y2=83, x2=97, label="tote"),  # the bin
        ERBox(y=700, x=700, y2=900, x2=900, label="cube"),  # nothing there
    ]
    res = fg.match_boxes(boxes)
    assert res.matched == 3 and res.n_returned == 4 and res.n_truth == 4
    assert res.precision == pytest.approx(0.75) and res.recall == pytest.approx(0.75)
    wrong_family = fg.match_boxes([ERBox(y=42, x=13, y2=67, x2=31, label="cube")])
    assert wrong_family.matched == 0  # right place, wrong family


def test_trajectory_validity_through_the_reader() -> None:
    reader = _frames_reader(task_type="bin_place")
    fg = reader.frame_ground_truth(0)

    def step(i: int, u: float, v: float) -> ERTrajectoryStep:
        return ERTrajectoryStep(
            step=i, y=round(v / 240 * 1000), x=round(u / 320 * 1000), action="move"
        )

    detour = [step(0, 8, 12), step(1, 16, 6), step(2, 24, 12)]
    ok = fg.validate_trajectory(detour)
    assert ok.start_on_object and ok.end_in_region is True and ok.clear_of_obstacles and ok.valid
    straight = fg.validate_trajectory([step(0, 8, 12), step(1, 24, 12)])  # through the obstacle
    assert straight.start_on_object and straight.end_in_region is True
    assert not straight.clear_of_obstacles and not straight.valid
    off = fg.validate_trajectory([step(0, 100, 100), step(1, 24, 12)])
    assert not off.start_on_object and not off.valid
    assert fg.validate_trajectory([]).valid is False


def test_trajectory_without_an_end_target_for_cluttered_pick() -> None:
    reader = _frames_reader(task_type="cluttered_pick")
    fg = reader.frame_ground_truth(0)
    steps = [
        ERTrajectoryStep(step=0, y=50, x=25, action="grasp"),
        ERTrajectoryStep(step=1, y=25, x=50, action="lift"),
    ]
    res = fg.validate_trajectory(steps)
    assert res.end_in_region is None and res.valid


def test_frame_queries_need_a_rendered_camera() -> None:
    reader = fx.make_reader()  # no frames: an episode without a rendered camera
    assert not reader.has_frames
    with pytest.raises(GtUnavailableError) as err:
        reader.frame_ground_truth(0)
    assert err.value.reason == "no_rendered_camera"
    with pytest.raises(GtUnavailableError):
        reader.frame_index_at_time(0.0)
    assert reader.completion().status is CompletionStatus.ok  # temporal truth needs no camera


def test_frame_index_out_of_range() -> None:
    reader = _frames_reader()
    with pytest.raises(ValueError, match="frame"):
        reader.frame_ground_truth(3)
    with pytest.raises(ValueError, match="frame"):
        reader.frame_ground_truth(-1)


# ---------------------------------------------------------------- contact point, depth lift
def test_contact_pixel_projects_the_mean_contact() -> None:
    cam = fx.FakeCameraService(contact_by_step={900: np.array([0.12, -0.05, 0.30])})
    reader = _frames_reader(camera=cam)
    px = reader.contact_pixel(1)
    assert px is not None and px.in_image
    assert px.u == pytest.approx(209.66, abs=0.05) and px.v == pytest.approx(140.69, abs=0.05)
    assert px.y == pytest.approx(px.v / 240 * 1000) and px.x == pytest.approx(px.u / 320 * 1000)
    assert reader.contact_pixel(0) is None  # no gripper-object contact at that step
    assert 900 in cam.calls


def test_contact_pixel_outside_the_image_is_reported_as_such() -> None:
    cam = fx.FakeCameraService(contact_by_step={0: np.array([5.0, 0.0, 0.0])})
    px = _frames_reader(camera=cam).contact_pixel(0)
    assert px is not None and not px.in_image


def test_contact_pixel_behind_the_camera_is_none() -> None:
    cam = fx.FakeCameraService(contact_by_step={0: np.array([0.0, 0.0, 2.0])})
    assert _frames_reader(camera=cam).contact_pixel(0) is None


def test_contact_pixel_needs_a_camera_service() -> None:
    with pytest.raises(GtUnavailableError) as err:
        _frames_reader(camera=None).contact_pixel(0)
    assert err.value.reason == "no_camera_model"


def test_lift_point_through_the_stored_depth() -> None:
    cam = fx.FakeCameraService()
    reader = _frames_reader(camera=cam)  # depth 1.000 m everywhere
    xyz = reader.lift_point(0, 500, 500)  # the image centre
    assert xyz is not None and np.allclose(xyz, [0.0, 0.0, 0.0], atol=1e-6)
    off = reader.lift_point(0, 500, 750)  # right of the centre
    assert off is not None and off[0] > 0.1 and off[2] == pytest.approx(0.0, abs=1e-6)


def test_lift_point_without_a_measurement_is_none() -> None:
    depth = np.zeros((3, fx.HEIGHT, fx.WIDTH), dtype=np.uint16)  # 0 mm: no measurement
    reader = _frames_reader(camera=fx.FakeCameraService(), depth=depth)
    assert reader.lift_point(0, 500, 500) is None


def test_detector_events_are_returned_in_stored_time() -> None:
    tr = fx.pick_place_trace()
    reader = fx.make_reader(trace=tr, events=[fx.event(Ev.CONTACT_START, 1.0)])
    (ev,) = reader.detector_events()
    assert ev.token is Ev.CONTACT_START and bool(np.isin(ev.t_sec, tr.time_sec))
    assert abs(ev.t_sec - 1.0) <= 0.002
    assert reader.first_event_time(Ev.CONTACT_START) == ev.t_sec
    assert reader.first_event_time(Ev.OBJECT_DROP) is None


def test_reader_is_a_context_manager_and_validates_its_parts() -> None:
    with fx.make_reader() as reader:
        assert reader.completion().status is CompletionStatus.ok
    reader.close()  # idempotent
    tr = fx.pick_place_trace()
    with pytest.raises(ValueError, match="rows"):
        from robosearch.pipeline._er import GroundTruthReader

        GroundTruthReader.from_parts(
            config=load_gt_config(),
            facts=fx.facts(),
            time_sec=tr.time_sec[:-1],  # one row short
            goal_spec=fx.place_spec(),
            goal_inputs=fx.goal_inputs(tr.time_sec, tr.pos, contact=tr.contact),
        )


def test_unknown_task_type_is_unavailable_for_progress() -> None:
    reader = fx.make_reader(task_type="nonsense_task")
    with pytest.raises(GtUnavailableError) as err:
        reader.progress_at(float(reader.time_sec[10]))
    assert err.value.reason == "unknown_task_type"


# ================================================================ goal construction (D-3)
def _scene_facts(task: str, **kw: Any) -> Any:
    doc = _doc()
    doc["episode"]["task_type"] = task
    scenario = doc["scenario"]
    scenario["layout"]["parts"] = kw.get("parts", scenario["layout"]["parts"])
    if "place_height_m" in kw:
        scenario["layout"]["place_height_m"] = kw["place_height_m"]
        if kw["place_height_m"] is None:
            doc["episode"]["controller_params"].pop("place_height_m")
    if "push" in kw:
        scenario["resolved"]["push_direction_rad"], scenario["resolved"]["push_distance_m"] = kw[
            "push"
        ]
    if "shape" in kw:
        scenario["layout"]["target"]["shape"] = kw["shape"]
    return facts_from_ground_truth(doc)


START = np.array([0.55, -0.12, 0.4305])


def test_build_goal_spec_stack_offsets(cfg: GtConfig) -> None:
    f = _scene_facts("stack")  # two bases, place height 0.46
    spec = build_goal_spec(
        f, cfg.task("stack"), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
    )
    assert spec.kind == "stack"
    assert spec.stack_top_offset_m == pytest.approx((0.46 - TABLE_Z) / 4.0)  # half a base's height
    assert spec.stack_rest_offset_m == pytest.approx(0.4305 - TABLE_Z)


def test_build_goal_spec_shelf_bin_place_hold(cfg: GtConfig) -> None:
    shelf = _scene_facts("shelf_place", place_height_m=0.6037)
    spec = build_goal_spec(
        shelf, cfg.task("shelf_place"), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
    )
    assert spec.kind == "shelf" and spec.shelf_rest_height_m == pytest.approx(0.6037 - TABLE_Z)
    assert spec.place_xy_m == (0.45, -0.21)
    bin_part = {
        "name": "bin",
        "kind": "bin",
        "shape": "box",
        "pos_m": [0.4, 0.2, 0.4],
        "size_m": [0.08, 0.07, 0.06, 0.006, 0.005],
        "free": False,
    }
    binned = _scene_facts("bin_place", parts=[bin_part])
    spec = build_goal_spec(
        binned, cfg.task("bin_place"), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
    )
    assert spec.bin_inner_half_m == (0.08, 0.07)
    assert spec.bin_wall_top_z_m == pytest.approx(0.4 + 0.005 + 0.06)  # z + floor + wall height
    hold = build_goal_spec(
        _scene_facts("lift_and_hold_with_disturbance"),
        cfg.task("lift_and_hold_with_disturbance"),
        fx.thresholds(),
        table_top_z_m=TABLE_Z,
        start_pos_m=START,
    )
    assert hold.kind == "hold"


def test_build_goal_spec_push_target_and_sphere(cfg: GtConfig) -> None:
    f = _scene_facts("push_slide", push=(math.pi / 2, 0.1), shape="box")
    spec = build_goal_spec(
        f, cfg.task("push_slide"), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
    )
    assert spec.place_xy_m == pytest.approx((0.55, -0.02)) and spec.check_tilt
    sphere = _scene_facts("push_slide", push=(0.0, 0.1), shape="sphere")
    spec = build_goal_spec(
        sphere, cfg.task("push_slide"), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
    )
    assert not spec.check_tilt  # a sphere's tilt is not observable


@pytest.mark.parametrize(
    ("task", "kw", "reason"),
    [
        ("push_slide", {}, "no_push_command"),
        ("bin_place", {"parts": []}, "no_bin_layout"),
        ("stack", {"parts": []}, "no_stack_layout"),
        ("shelf_place", {"place_height_m": None}, "no_place_height"),
    ],
)
def test_build_goal_spec_unavailable(
    cfg: GtConfig, task: str, kw: dict[str, Any], reason: str
) -> None:
    facts = _scene_facts(task, **kw)
    with pytest.raises(GtUnavailableError) as err:
        build_goal_spec(
            facts, cfg.task(task), fx.thresholds(), table_top_z_m=TABLE_Z, start_pos_m=START
        )
    assert err.value.reason == reason


def test_read_goal_thresholds_are_the_simulator_values() -> None:
    for robot in ("franka_panda", "ur5e_2f85"):
        thr = read_goal_thresholds(robot)
        assert (thr.place_tol_m, thr.rest_height_tol_m, thr.rest_speed_mps) == (0.05, 0.01, 0.05)
        assert (thr.hold_min_height_m, thr.lifted_height_m) == (0.05, 0.03)
        assert (thr.grasp_confirm_sec, thr.contact_loss_sec) == (0.1, 0.1)
        assert thr.bin_footprint_margin_m == 0.01
        assert (thr.shelf_place_tol_m, thr.shelf_rest_height_tol_m) == (0.04, 0.01)
        assert (thr.stack_centre_tol_m, thr.stack_base_displacement_max_m) == (0.02, 0.02)
        assert (thr.stack_base_tilt_max_deg, thr.push_place_tol_m) == (30.0, 0.035)
        assert (thr.push_success_tilt_max_deg, thr.push_topple_tilt_deg) == (30.0, 45.0)
    with pytest.raises(GtUnavailableError):
        read_goal_thresholds("no_such_robot")


def test_controller_configs_sha256_follows_the_files(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("x: 1\n", encoding="utf-8")
    first = controller_configs_sha256(tmp_path)
    assert controller_configs_sha256(tmp_path) == first
    (tmp_path / "b.yaml").write_text("y: 2\n", encoding="utf-8")
    assert controller_configs_sha256(tmp_path) != first
    assert len(first) == 64


# ================================================================ push progress via the reader
def _push_reader(
    *, tilt: F64 | None = None, shape: str = "box", completion_success: bool = False
) -> Any:
    time = fx.irregular_time(1500, seed=5)  # about 3 s
    pos = _traj(
        time,
        [(0, 0.55), (1, 0.55), (2, 0.65), (9, 0.65)],
        [(0, -0.12), (9, -0.12)],
        [(0, 0.4305), (9, 0.4305)],
    )
    inputs = fx.goal_inputs(time, pos, tilt=tilt)
    spec = GoalSpec(
        kind="push",
        thresholds=fx.thresholds(),
        place_xy_m=(0.65, -0.12),
        check_tilt=shape != "sphere",
    )
    facts = fx.facts(
        task_type="push_slide", task_success=completion_success, failure_mode="timeout"
    )
    facts = replace(facts, push_direction_rad=0.0, push_distance_m=0.1, target_shape=shape)
    return GroundTruthReader.from_parts(
        config=load_gt_config(),
        facts=facts,
        time_sec=time,
        goal_spec=spec,
        goal_inputs=inputs,
    )


def test_push_progress_follows_the_displacement_fraction() -> None:
    reader = _push_reader()
    t = reader.time_sec
    at = {x: float(t[int(np.searchsorted(t, x))]) for x in (0.5, 1.3, 1.6, 2.5)}
    assert reader.progress_at(at[0.5]).bucket is ERProgress.b0_20  # not moved yet
    assert reader.progress_at(at[1.3]).bucket is ERProgress.b20_40  # p about 0.3
    assert reader.progress_at(at[1.6]).bucket is ERProgress.b60_80  # p about 0.6 -> bucket 3
    assert reader.progress_at(at[2.5]).bucket is ERProgress.b80_100  # p = 1


def test_push_progress_ambiguous_after_a_topple_unless_sphere() -> None:
    tilt = np.zeros(1500)
    tilt[1000:] = 60.0  # beyond topple_tilt_deg 45 from about 2.0 s
    toppled = _push_reader(tilt=tilt)
    t = toppled.time_sec
    early = float(t[int(np.searchsorted(t, 1.0))])
    late = float(t[int(np.searchsorted(t, 2.5))])
    assert not toppled.progress_at(early).ambiguous
    assert toppled.progress_at(late).ambiguous
    sphere = _push_reader(tilt=tilt, shape="sphere")
    assert not sphere.progress_at(float(sphere.time_sec[int(np.searchsorted(t, 2.5))])).ambiguous


# ============================================================== frame sources on stored data
def test_stored_frames_map_timestamps_to_steps(tmp_path: Path) -> None:
    time = fx.irregular_time(400)
    steps = np.array([0, 100, 250])
    seg = np.full((3, 6, 8), -1, dtype=np.int32)
    seg[1, 2:4, 2:5] = 3
    uri = uri_from_local_path(tmp_path / "cam_seg.zarr")
    write_seg_ids(uri, seg)
    frames = StoredFrames(
        camera="third_person_cam",
        timestamps_sec=time[steps],
        time_sec=time,
        seg_uri=uri,
        depth_uri=None,
    )
    assert frames.step_index.tolist() == [0, 100, 250]
    assert (frames.width, frames.height) == (8, 6)
    assert np.array_equal(frames.seg_frame(1), seg[1])
    assert frames.depth_frame(1) is None
    with pytest.raises(GroundTruthError, match="not a stored time"):
        StoredFrames(
            camera="c",
            timestamps_sec=time[steps] + 1e-7,
            time_sec=time,
            seg_uri=uri,
            depth_uri=None,
        )


def test_stored_frames_refuse_a_frame_count_mismatch(tmp_path: Path) -> None:
    time = fx.irregular_time(400)
    uri = uri_from_local_path(tmp_path / "cam_seg.zarr")
    write_seg_ids(uri, np.zeros((3, 6, 8), dtype=np.int32))
    short = StoredFrames(
        camera="c", timestamps_sec=time[[0, 10]], time_sec=time, seg_uri=uri, depth_uri=None
    )
    with pytest.raises(GroundTruthError, match="frame count"):
        short.seg_frame(0)  # two timestamps, three stored frames
    long = StoredFrames(
        camera="c", timestamps_sec=time[[0, 10, 20, 30]], time_sec=time, seg_uri=uri, depth_uri=None
    )
    with pytest.raises(GroundTruthError, match="frame count"):
        long.seg_frame(0)


def test_keyframe_set_at_another_size_scales_the_thresholds(tmp_path: Path) -> None:
    time = fx.irregular_time(400)
    steps = [0, 200]
    height, width = 480, 640
    seg = np.full((2, height, width), -1, dtype=np.int32)
    seg[:, 100:110, 100:110] = 0  # the target: 100 px (below min_visible_px 120 at 640 x 480)
    seg[:, 200:215, 200:215] = 3  # a distractor: 225 px
    base = tmp_path / "er_frames" / "third_person_cam_640x480"
    base.mkdir(parents=True)
    write_seg_ids(uri_from_local_path(base / "seg.zarr"), seg)
    write_depth_mm(uri_from_local_path(base / "depth.zarr"), np.full(seg.shape, 1000, np.uint16))
    (base / "meta.json").write_text(
        json.dumps(
            {
                "format": "er-keyframes-v1",
                "episode_id": fx.EPISODE_ID,
                "camera": "third_person_cam",
                "width": width,
                "height": height,
                "n_frames": 2,
            }
        ),
        encoding="utf-8",
    )
    (base / "frame_timestamps_sec.json").write_text(
        json.dumps({"frame_timestamps_sec": [float(time[s]) for s in steps], "step_index": steps}),
        encoding="utf-8",
    )
    frames = KeyframeFrames(read_keyframes(uri_from_local_path(base)))
    reader = GroundTruthReader.from_parts(
        config=load_gt_config(),
        facts=fx.facts(parts=fx.layout_parts()),
        time_sec=time,
        goal_spec=fx.place_spec(),
        goal_inputs=fx.goal_inputs(time, np.tile([0.5, 0.0, 0.43], (400, 1))),
        frames=frames,
        entity_map=fx.entity_map(),
    )
    fg = reader.frame_ground_truth(0)
    assert (fg.width, fg.height) == (640, 480)
    assert fg.min_visible_px == 120 and fg.hit_dilation_px == pytest.approx(4.0)  # area, width
    assert fg.target is not None and fg.target.n_px == 100 and not fg.target.visible
    counts = reader.frame_ground_truth(1).counts()
    assert (counts.target, counts.distractors, counts.total) == (0, 1, 1)
    assert fg.point_hit("object_cylinder", 218, 163)  # (u, v) = (104.3, 104.6): on the target
    assert fg.point_hit("object_cylinder", 218, 176)  # u = 112.6: 3 px off, inside the 4 px disk
    assert not fg.point_hit("object_cylinder", 218, 182)  # u = 116.5: 7 px off
    assert reader.frame_step(1) == 200 and reader.frame_index_at_time(float(time[200])) == 1


_CONTACT_MJCF = """
<mujoco>
  <worldbody>
    <camera name="cam" pos="0 -1 0.5" xyaxes="1 0 0 0 0.45 0.9"/>
    <geom name="finger" type="box" size="0.05 0.05 0.05" pos="0 0 0.05"/>
    <body name="{target}" pos="{target_x} 0 0.05">
      <freejoint/><geom name="target_geom" type="sphere" size="0.06" mass="0.1"/>
    </body>
    <body name="distractor_0" pos="-0.1 0 0.05">
      <freejoint/><geom name="distractor_geom" type="sphere" size="0.06" mass="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _contact_service(target_x: float) -> MujocoCameraService:
    """A fixed finger box touching a free ``object_sphere`` (at ``target_x``) and a distractor."""
    from robosearch.sim import import_mujoco

    model: Any = import_mujoco().MjModel.from_xml_string(
        _CONTACT_MJCF.format(target="object_sphere", target_x=target_x)
    )
    time = np.array([0.0, 0.002])
    state = TelemetryState.from_arrays(
        time,
        qpos=np.tile(np.asarray(model.qpos0, dtype=np.float64), (2, 1)),
        qvel=np.zeros((2, int(model.nv))),
        ctrl=np.zeros((2, 0)),
        act=np.zeros((2, 0)),
    )
    classes = np.full(int(model.ngeom), CLS_OTHER_OBJECT, dtype=np.int64)
    classes[0], classes[1] = CLS_FINGER, CLS_TARGET  # finger, target; the distractor stays other
    return MujocoCameraService(model, state, SimpleNamespace(geom_class=classes), "cam")


def test_camera_service_contact_is_the_gripper_target_contact_of_the_classification() -> None:
    touching = _contact_service(0.1).contact_world_xyz(0)  # sphere overlaps the finger box
    assert touching is not None and touching.shape == (3,)
    assert abs(touching[0]) < 0.12 and abs(touching[1]) < 0.12
    assert _contact_service(0.5).contact_world_xyz(0) is None  # target far away; the distractor
    # still touches the finger but is not the target class, so it is no gripper-target contact
