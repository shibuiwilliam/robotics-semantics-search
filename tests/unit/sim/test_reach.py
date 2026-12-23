"""``sim.reach`` (ADR-0023 A-22 checks d and e): IK reachability and static path clearance.

Kinematics only (no renderer, no GL context, no physics step): reachable and unreachable plan
points, the heights the check uses (read from the scripted program, not guessed), and the path
test with synthetic and real obstacles.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from robosearch.sim._pass0.render import prepare_slot
from robosearch.sim._pass1.episode import compile_job_scene
from robosearch.sim.controllers.registry import controller_config_for
from robosearch.sim.controllers.workspace import load_workspace_library, robot_workspace
from robosearch.sim.reach import (
    Obstacle,
    ReachWaypoint,
    check_job_reachability,
    check_path_clearance,
    check_reachability,
    obstacles_from_facts,
    obstacles_from_layout,
)
from tests.unit.sim._er_plan_support import er_config, slot_jobs

pytestmark = pytest.mark.unit

TASKS = ("bin_place", "shelf_place", "stack", "cluttered_pick")


def _scene(task: str, index: int = 0) -> tuple[Any, Any, Any]:
    config = er_config(task, 2)
    job = slot_jobs(config)[index]
    scene = compile_job_scene(job, config)
    assert scene.scenario is not None
    return job, scene, scene.scenario.layout


def _true_waypoints(layout: Any) -> list[ReachWaypoint]:
    wps = [ReachWaypoint("pick", (layout.target.pos_m[0], layout.target.pos_m[1]))]
    if layout.place_xy_m is not None:
        wps.append(ReachWaypoint("place", (layout.place_xy_m[0], layout.place_xy_m[1])))
    return wps


# ----------------------------------------------------------------------------- reachability
@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("index", [0, 1])  # one slot per robot (they alternate)
def test_the_true_pick_and_place_points_are_reachable(task: str, index: int) -> None:
    job, scene, layout = _scene(task, index)
    report = check_reachability(
        str(job.params["robot_model"]),
        scene.scene_params,
        _true_waypoints(layout),
        task_type=task,
        layout=layout,
    )
    assert report.ok and report.first_failure is None
    assert len(report.results) == (1 if task == "cluttered_pick" else 2)
    tol = load_workspace_library().ik_tolerance_m
    assert all(r.reached and r.position_error_m <= tol for r in report.results)
    assert report.worst_error_m <= tol


@pytest.mark.parametrize("task", TASKS)
def test_the_heights_come_from_the_scripted_program(task: str) -> None:
    job, scene, layout = _scene(task)
    robot = str(job.params["robot_model"])
    cfg = controller_config_for(robot)
    assert cfg is not None
    report = check_reachability(
        robot, scene.scene_params, _true_waypoints(layout), task_type=task, layout=layout
    )
    obj_z = float(layout.target.pos_m[2])
    zg = obj_z + cfg.motion.grasp_z_offset_m
    assert report.pick_hover_z_m == pytest.approx(zg + cfg.motion.hover_height_m)
    assert report.results[0].z_m == report.pick_hover_z_m
    assert report.transit_z_m >= zg + cfg.motion.lift_height_m - 1e-9  # lift (>= for scene place)
    rest = obj_z - 0.4  # the table top
    assert report.carried_bottom_z_m == pytest.approx(
        report.transit_z_m - cfg.motion.grasp_z_offset_m - rest
    )
    if task != "cluttered_pick":
        assert report.results[1].z_m == report.transit_z_m


@pytest.mark.parametrize(
    "xy",
    [(1.4, 0.0), (0.9, 0.0), (0.02, 0.0), (0.3, 0.95), (0.5, 3.0)],
)
def test_a_point_outside_the_reach_is_not_reached(xy: tuple[float, float]) -> None:
    job, scene, layout = _scene("bin_place")
    report = check_reachability(
        str(job.params["robot_model"]),
        scene.scene_params,
        [ReachWaypoint("pick", xy)],
        task_type="bin_place",
        layout=layout,
    )
    assert not report.ok and report.first_failure == 0
    assert report.results[0].position_error_m > load_workspace_library().ik_tolerance_m


def test_inside_the_workspace_box_is_not_the_same_as_reachable() -> None:
    """The box is a coarse filter: the Panda cannot hold the tool down at its far corner."""
    job, scene, layout = _scene("bin_place", 1)
    assert job.params["robot_model"] == "franka_panda"
    box = robot_workspace("franka_panda")
    corner = (box.x_m[1], box.y_m[1])
    assert box.contains(*corner)
    report = check_reachability(
        "franka_panda",
        scene.scene_params,
        [ReachWaypoint("pick", corner)],
        task_type="bin_place",
        layout=layout,
    )
    assert not report.ok


def test_the_first_failure_is_the_first_unreached_waypoint() -> None:
    job, scene, layout = _scene("shelf_place")
    robot = str(job.params["robot_model"])
    pick, place = _true_waypoints(layout)
    wps = [pick, ReachWaypoint("via", (1.4, 0.0)), place]
    report = check_reachability(
        robot, scene.scene_params, wps, task_type="shelf_place", layout=layout
    )
    assert [r.kind for r in report.results] == ["pick", "via", "place"]
    assert report.first_failure == 1 and not report.ok
    assert report.results[0].reached
    assert report.results[1].z_m == report.transit_z_m


def test_a_non_finite_point_is_never_reached() -> None:
    job, scene, layout = _scene("stack")
    report = check_reachability(
        str(job.params["robot_model"]),
        scene.scene_params,
        [ReachWaypoint("pick", (math.nan, 0.4)), ReachWaypoint("via", (0.4, math.inf))],
        task_type="stack",
        layout=layout,
    )
    assert [r.reached for r in report.results] == [False, False]
    assert all(math.isinf(r.position_error_m) for r in report.results)


def test_the_tolerance_and_dt_are_parameters() -> None:
    job, scene, layout = _scene("bin_place")
    robot = str(job.params["robot_model"])
    wps = _true_waypoints(layout)
    kwargs: dict[str, Any] = {"task_type": "bin_place", "layout": layout}
    assert not check_reachability(robot, scene.scene_params, wps, tolerance_m=1e-9, **kwargs).ok
    assert check_reachability(robot, scene.scene_params, wps, tolerance_m=0.05, **kwargs).ok
    for bad in (0.0, -0.01, math.nan):
        with pytest.raises(ValueError, match="dt_sec"):
            check_reachability(robot, scene.scene_params, wps, dt_sec=bad, **kwargs)


def test_the_check_is_deterministic() -> None:
    job, scene, layout = _scene("cluttered_pick")
    robot = str(job.params["robot_model"])
    wps = [ReachWaypoint("pick", (0.62, 0.05)), ReachWaypoint("via", (0.55, 0.1))]
    a = check_reachability(
        robot, scene.scene_params, wps, task_type="cluttered_pick", layout=layout
    )
    b = check_reachability(
        robot, scene.scene_params, wps, task_type="cluttered_pick", layout=layout
    )
    assert a == b


def test_an_unknown_task_is_a_key_error() -> None:
    job, scene, layout = _scene("bin_place")
    with pytest.raises(KeyError):
        check_reachability(
            str(job.params["robot_model"]),
            scene.scene_params,
            [ReachWaypoint("pick", (0.5, 0.0))],
            task_type="no_such_task",
            layout=layout,
        )


# ------------------------------------------------------------------------- path clearance
POST = Obstacle("obstacle_1", (0.5, 0.0), 0.04, 0.55)
LOW = Obstacle("distractor_1", (0.5, 0.0), 0.04, 0.45)


def test_a_segment_through_a_tall_obstacle_is_blocked() -> None:
    report = check_path_clearance(
        [(0.3, 0.0), (0.7, 0.0)], [POST], carried_bottom_z_m=0.52, margin_m=0.02
    )
    assert not report.ok and report.blocked == ((0, "obstacle_1"),)
    assert report.min_clearance_m < 0.0  # the segment passes through the footprint


def _line(y: float) -> list[tuple[float, float]]:
    return [(0.3, y), (0.7, y)]


def test_a_segment_beside_the_obstacle_clears_it_by_the_margin() -> None:
    kw: dict[str, Any] = {"carried_bottom_z_m": 0.52, "margin_m": 0.02}
    near = check_path_clearance(_line(0.05), [POST], **kw)
    assert near.blocked == ((0, "obstacle_1"),)  # 0.05 - 0.04 = 1 cm < 2 cm margin
    far = check_path_clearance(_line(0.07), [POST], **kw)
    assert far.ok and far.min_clearance_m == pytest.approx(0.03)
    assert check_path_clearance(_line(0.061), [POST], **kw).ok  # just outside the margin
    assert not check_path_clearance(_line(0.059), [POST], **kw).ok  # just inside it


def test_a_low_obstacle_is_passed_over() -> None:
    report = check_path_clearance([(0.3, 0.0), (0.7, 0.0)], [LOW], carried_bottom_z_m=0.52)
    assert report.ok and report.min_clearance_m == math.inf  # not relevant at this height
    lower = check_path_clearance([(0.3, 0.0), (0.7, 0.0)], [LOW], carried_bottom_z_m=0.44)
    assert not lower.ok


def test_the_margin_defaults_to_workspace_yaml() -> None:
    margin = load_workspace_library().path_margin_m
    assert margin == pytest.approx(0.02)
    gap = 0.015  # inside the default margin
    report = check_path_clearance(
        [(0.3, 0.04 + gap), (0.7, 0.04 + gap)], [POST], carried_bottom_z_m=0.52
    )
    assert not report.ok


def test_segments_are_indexed_and_the_ends_count() -> None:
    pts = [(0.3, 0.3), (0.3, 0.0), (0.7, 0.0), (0.7, 0.3)]
    report = check_path_clearance(pts, [POST], carried_bottom_z_m=0.5, margin_m=0.0)
    assert report.blocked == ((1, "obstacle_1"),)
    # the obstacle sits beyond the end of the segment: the closest point is the end point
    beyond = check_path_clearance(
        [(0.3, 0.0), (0.4, 0.0)], [POST], carried_bottom_z_m=0.5, margin_m=0.0
    )
    assert beyond.ok and beyond.min_clearance_m == pytest.approx(0.06)


def test_a_polyline_without_a_segment_has_none_to_block() -> None:
    assert check_path_clearance([], [POST], carried_bottom_z_m=0.5).ok
    assert check_path_clearance([(0.5, 0.0)], [POST], carried_bottom_z_m=0.5).ok
    assert check_path_clearance([(0.3, 0.0), (0.3, 0.0)], [], carried_bottom_z_m=0.5).ok


def test_obstacles_come_from_the_layout_and_from_the_pass_0_facts_alike() -> None:
    config = er_config("cluttered_pick", 6)
    seen = 0
    for job in slot_jobs(config):
        scene = compile_job_scene(job, config)
        assert scene.scenario is not None
        layout = scene.scenario.layout
        from_layout = obstacles_from_layout(layout)
        facts = prepare_slot(
            job, config, camera="third_person_cam", width=320, height=240, slot_key="a" * 64
        ).facts
        from_facts = obstacles_from_facts(facts)
        assert [o.name for o in from_layout] == [o.name for o in from_facts]
        for a, b in zip(from_layout, from_facts, strict=True):
            assert a.centre_xy_m == pytest.approx(b.centre_xy_m, abs=1e-6)
            assert a.radius_m == pytest.approx(b.radius_m) and a.top_z_m == pytest.approx(
                b.top_z_m, abs=1e-6
            )
        kinds = {p.kind for p in layout.parts if p.kind in ("obstacle", "distractor")}
        assert {o.name.split("_")[0] for o in from_layout} == kinds
        seen += len(from_layout)
    assert seen > 0


def test_a_slot_is_checked_from_its_config_and_job() -> None:
    """What the plan stage calls: ``(Pass1Config, EpisodeJob)`` instead of scene and layout."""
    config = er_config("shelf_place", 2)
    for job in slot_jobs(config):
        scene = compile_job_scene(job, config)
        assert scene.scenario is not None
        wps = _true_waypoints(scene.scenario.layout)
        by_slot = check_job_reachability(config, job, wps)
        direct = check_reachability(
            str(job.params["robot_model"]),
            scene.scene_params,
            wps,
            task_type="shelf_place",
            layout=scene.scenario.layout,
            seed=job.seed,
        )
        assert by_slot == direct and by_slot.ok
        far = [ReachWaypoint("pick", (1.4, 0.0))]
        assert not check_job_reachability(config, job, far).ok
