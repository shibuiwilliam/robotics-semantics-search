"""ER-Sim-Bench ground truth over REAL rendered ``bench-diverse`` episodes (P7-A1 acceptance).

Read-only: nothing under ``data/`` is written, nothing is rendered (no GL context), no ML weights
are loaded, so no heavy lock is needed. Skipped when the lake or the rendered ``bench-diverse``
episodes are absent. Run ``pytest -s tests/integration/test_er_ground_truth_real.py`` to print the
hand-check rows (one per episode, 20 stratified across the seven scenarios and the outcomes).

What is checked on each of the 20 episodes (the same numbers are printed):

* completion time of a success: a stored time, within ``[RELEASE window start, +1 s]`` of the
  stored ``annotation.json`` (the detector's own end of the grasp) for the place-type tasks, and
  the goal predicate holds at the last sample;
* failure time of a failure: the simulator's monitor onset exists exactly for ``drop``,
  ``collision`` and ``slip``, none for ``timeout`` and success, and the detector event time is
  within ``max_time_gap_sec`` of it;
* the target has pixels (at least ``min_visible_px``) in every rendered frame within 0.5 s of the
  first ``CONTACT_START``;
* a gripper-target contact exists in every episode whatever the target shape (the classifier of
  ``sim.camera`` agrees with Pass 1), and at the first stored frame at or after the first
  ``CONTACT_START`` (the K1 frame of ADR-0023 A-1) in all but at most three of the 20;
* the projected contact point lies near the target's pixels;
* the progress buckets at the three cuts of ``kf2fps-v1`` are defined, and the last cut of a
  success is ``80-100``.
"""

from __future__ import annotations

import collections
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from robosearch.pipeline._er import (
    CompletionResult,
    CompletionStatus,
    EntityCounts,
    FailureTimes,
    GroundTruthReader,
    distance_to_mask,
    load_gt_config,
    pixel_to_normalized,
)
from robosearch.pipeline._er.requests import progress_cut_counts
from robosearch.schemas.er import ERProgress
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.lake_paths import LakePaths

DATA = Path(__file__).resolve().parents[2] / "data"
CATALOG = DATA / "lake" / "catalog" / "episodes.parquet"
RUN_ID = "bench-diverse"
N_EPISODES = 20
FAILURE_MODES = ("drop", "collision", "slip", "timeout")
PLACE_TASKS = frozenset({"pick_and_place", "cluttered_pick", "bin_place", "shelf_place", "stack"})

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not CATALOG.is_file(), reason="data/lake catalog is absent"),
]

Row = tuple[str, str, str, bool, str]  # episode_id, task_type, robot_model, task_success, mode


def _catalog_rows() -> list[Row]:
    import duckdb

    con = duckdb.connect()
    rows = con.execute(
        "select episode_id, task_type, robot_model, task_success, failure_mode "
        f"from '{CATALOG}' where run_id = '{RUN_ID}' and rendered order by episode_id"
    ).fetchall()
    return [(str(a), str(b), str(c), bool(d), str(e)) for a, b, c, d, e in rows]


def _lake() -> LakePaths:
    return LakePaths(root=uri_from_local_path((DATA / "lake").resolve()))


def _stratified(rows: list[Row]) -> list[Row]:
    """20 episodes: one success per scenario, then failures rotating through the four modes (a
    scenario lacking a mode takes the next one), then fill-ups; seeded, deterministic."""
    rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(9,)))
    by: dict[tuple[str, str], list[Row]] = collections.defaultdict(list)
    for row in rows:
        by[(row[1], "success" if row[3] else row[4])].append(row)
    tasks = sorted({k[0] for k in by})
    picked: list[Row] = []

    def draw(task: str, outcome: str) -> Row | None:
        pool = [r for r in by.get((task, outcome), []) if r not in picked]
        return pool[int(rng.integers(len(pool)))] if pool else None

    for task in tasks:
        row = draw(task, "success")
        if row is not None:
            picked.append(row)
    for i, task in enumerate(tasks):
        for k in range(len(FAILURE_MODES)):
            row = draw(task, FAILURE_MODES[(i + k) % len(FAILURE_MODES)])
            if row is not None:
                picked.append(row)
                break
    combos = [(t, m) for t in tasks for m in FAILURE_MODES]
    step = 0
    while len(picked) < N_EPISODES and step < 10 * len(combos):
        row = draw(*combos[(step * 5 + 3) % len(combos)])
        step += 1
        if row is not None:
            picked.append(row)
    return picked


@pytest.fixture(scope="module")
def rows() -> list[Row]:
    found = _catalog_rows()
    if len(found) < N_EPISODES:
        pytest.skip(f"fewer than {N_EPISODES} rendered {RUN_ID} episodes in the catalog")
    return found


def _kf2fps_cut_times(stamps: np.ndarray) -> list[float]:
    """Stored timestamps of the last frame of the cuts at 1/3, 2/3 and 3/3 (ADR-0023 D-1)."""
    start = float(stamps[0])
    n = math.floor((float(stamps[-1]) - start) * 2 + 1e-9) + 1  # labelled frames F00 .. F{n-1}
    chosen = [int(np.argmin(np.abs(stamps - (start + j / 2)))) for j in range(n)]
    # production cuts (single source): a frame COUNT ceil(c * n / 3); the cut frame is the last one
    return [float(stamps[chosen[count - 1]]) for count in progress_cut_counts(n)]


@dataclass(frozen=True)
class Observed:
    """Everything one episode contributes to the hand-check row."""

    row: Row
    shape: str
    completion: CompletionResult
    release_start: float | None
    goal_at_end: bool
    failure: FailureTimes
    near_contact_px: list[int]
    contact: tuple[int, float, float, float | None] | None
    k1_contact: bool
    ever_contact: bool
    k0_counts: EntityCounts
    lift_error_m: float | None
    progress: list[str]
    min_visible_px: int
    max_gap_sec: float


def _observe(row: Row) -> Observed:
    eid = row[0]
    cfg = load_gt_config()
    lake = _lake()
    with GroundTruthReader.open(lake, eid, config=cfg) as gt:
        ann = AnnotationStore(lake).read(eid)
        assert ann is not None
        releases = [
            s.start_sec
            for s in ann.segments
            if s.segment_type.value == "event_phase"
            and s.phase_label is not None
            and s.phase_label.value == "RELEASE"
        ]
        stamps = gt.frame_timestamps_sec
        assert bool(np.isin(stamps, gt.time_sec).all())  # frame times are stored times
        first_contact = gt.first_event_time(PhysicsEventType.CONTACT_START)
        near: list[int] = []
        contact: tuple[int, float, float, float | None] | None = None
        k1_contact = False
        ever_contact = any(gt.contact_pixel(j) is not None for j in range(gt.frame_count))
        if first_contact is not None:
            # first stored frame at or after the first CONTACT_START (ADR-0023 A-1): the classifier
            # of ``sim.camera`` finds the gripper-target contact for every target shape
            at_or_after = np.nonzero(stamps >= first_contact - cfg.temporal.time_atol_sec)[0]
            j_k1 = int(at_or_after[0]) if at_or_after.size else int(stamps.shape[0] - 1)
            k1_contact = gt.contact_pixel(j_k1) is not None
            for j, t in enumerate(stamps):
                if abs(float(t) - first_contact) <= 0.5:
                    target = gt.frame_ground_truth(j).target
                    near.append(-1 if target is None else target.n_px)
            j = gt.nearest_frame_index(first_contact + 0.1)
            px = gt.contact_pixel(j)
            if px is not None:
                target = gt.frame_ground_truth(j).target
                dist = None if target is None else distance_to_mask(target.mask, px.u, px.v)
                contact = (j, px.u, px.v, dist)
        progress: list[str] = []
        for t_cut in _kf2fps_cut_times(stamps):
            res = gt.progress_at(t_cut)
            progress.append(
                "ambiguous" if res.ambiguous or res.bucket is None else res.bucket.value
            )
        frame0 = gt.frame_ground_truth(0)
        lift_error: float | None = None
        if frame0.target is not None and frame0.target.n_px > 0:
            rows_, cols_ = np.nonzero(frame0.target.mask)
            y, x = pixel_to_normalized(
                float(cols_.mean()) + 0.5, float(rows_.mean()) + 0.5, frame0.height, frame0.width
            )
            xyz = gt.lift_point(0, y, x)
            if xyz is not None:
                lift_error = float(np.linalg.norm(xyz - gt.object_position_at(gt.frame_step(0))))
        return Observed(
            row=row,
            shape=gt.facts.target_shape,
            completion=gt.completion(),
            release_start=releases[0] if releases else None,
            goal_at_end=bool(gt.goal_series()[-1]),
            failure=gt.failure_times(),
            near_contact_px=near,
            contact=contact,
            k1_contact=k1_contact,
            ever_contact=ever_contact,
            k0_counts=frame0.counts(),
            lift_error_m=lift_error,
            progress=progress,
            min_visible_px=frame0.min_visible_px,
            max_gap_sec=cfg.temporal.max_time_gap_sec,
        )


def _fmt(o: Observed) -> str:
    eid, task, robot, success, mode = o.row
    comp, ft = o.completion, o.failure
    ct = None if comp.time_sec is None else round(comp.time_sec, 3)
    mon = None if ft.monitor_sec is None else (ft.monitor_key, round(ft.monitor_sec, 3))
    det = (
        None
        if ft.detector_sec is None or ft.detector_token is None
        else (ft.detector_token.value, round(ft.detector_sec, 3))
    )
    near = o.near_contact_px
    cont = (
        None
        if o.contact is None
        else f"f{o.contact[0]} ({o.contact[1]:.0f},{o.contact[2]:.0f}) d={o.contact[3]}"
    )
    return (
        f"{eid[-6:]} {task:<30} {robot[:4]} {'success' if success else mode:<9} {o.shape:<9} "
        f"completion={ct} (RELEASE start {o.release_start}) G_end={o.goal_at_end} monitor={mon} "
        f"detector={det} target_px_near_contact={(min(near), max(near)) if near else None} "
        f"contact={cont} K0={o.k0_counts} lift_err_m={o.lift_error_m and round(o.lift_error_m, 3)} "
        f"progress@cuts={o.progress}"
    )


def test_hand_check_twenty_stratified_episodes(rows: list[Row]) -> None:
    picked = _stratified(rows)
    assert len(picked) == N_EPISODES
    assert len({r[0] for r in picked}) == N_EPISODES
    assert {r[1] for r in picked} == {r[1] for r in rows}  # all seven scenarios
    assert {"success", *FAILURE_MODES} <= {"success" if r[3] else r[4] for r in picked}
    observed = [_observe(row) for row in picked]
    print("\n" + "\n".join(_fmt(o) for o in observed))  # visible with ``pytest -s``
    for o in observed:
        _check(o)
    # K1 (first stored frame at or after the first CONTACT_START) shows a gripper-target contact
    # in 571 of the 600 episodes (ADR-0023 A-1); the rest touch another object first
    assert sum(o.k1_contact for o in observed) >= N_EPISODES - 3


def _check(o: Observed) -> None:
    eid, task, _robot, success, mode = o.row
    comp, ft = o.completion, o.failure
    if success:
        assert comp.status is CompletionStatus.ok and comp.time_sec is not None, eid
        assert o.goal_at_end, eid  # the goal predicate agrees with the monitor's verdict
        if task in PLACE_TASKS:
            assert o.release_start is not None, eid
            # the goal holds contact_loss_sec after the release (a rolling sphere settles later)
            assert 0.0 <= comp.time_sec - o.release_start <= 1.0, (eid, comp.time_sec)
        assert ft.monitor_sec is None and ft.detector_sec is None, eid
        assert o.progress[-1] == ERProgress.b80_100.value, eid
    else:
        assert comp.status is CompletionStatus.not_applicable and comp.time_sec is None, eid
        if mode in ("drop", "collision", "slip"):
            assert ft.monitor_sec is not None, (eid, mode)
            if ft.detector_sec is not None:
                assert abs(ft.detector_sec - ft.monitor_sec) <= o.max_gap_sec, eid
        else:
            assert ft.monitor_sec is None, (eid, mode)
    assert o.near_contact_px and min(o.near_contact_px) >= o.min_visible_px, (
        eid,
        o.near_contact_px,
    )
    # the depth sees the object's near surface: the lifted centroid is within about a radius
    assert o.lift_error_m is not None and o.lift_error_m <= 0.07, (eid, o.lift_error_m)
    # the contact classifier must not miss a target of any shape (P7-S1f1: 8 of 20 before the fix)
    assert o.ever_contact, (eid, o.shape)
    if o.contact is not None:  # the point is on or just beside the (partly occluded) target
        assert o.contact[3] is not None and o.contact[3] <= 25.0, (eid, o.contact)


def test_every_rendered_success_has_a_completion_time(rows: list[Row]) -> None:
    """The goal predicate reproduces the monitor's verdict on all rendered successes."""
    lake = _lake()
    cfg = load_gt_config()
    successes = [r for r in rows if r[3]]
    assert len(successes) >= 100
    unavailable: list[str] = []
    for eid, *_ in successes:
        with GroundTruthReader.open(lake, eid, config=cfg) as gt:
            comp = gt.completion()
            if comp.status is not CompletionStatus.ok or comp.time_sec is None:
                unavailable.append(eid)
                continue
            assert bool(np.isin(comp.time_sec, gt.time_sec))
    assert not unavailable, unavailable
