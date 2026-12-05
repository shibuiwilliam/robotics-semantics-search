"""Pass 1 wiring of the Phase 6 scenarios (``sim/_pass1/episode.py``; ADR-0021 D-2 to D-6, P6-A3).

* the scenario context is loaded once per process and corpus and resolves masses with the object
  library's volumes (the single volume source);
* layouts follow the place-direction side rule and never raise ``LayoutError`` over the tuned
  scenario-spec ranges (fixed parts: an exhaustive grid; clutter: a large sample);
* a scenario job compiles to its layout's scene with the in-memory descriptor, writes the D-4
  ``controller_params`` keys and the ``scenario`` block of ``ground_truth.json``, and reruns
  byte-identically; a legacy job takes the unchanged path (no scenario key anywhere).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.settings import Settings
from robosearch.sim._mjcf.scenario_parts import LayoutError, load_object_library, shape_volume_m3
from robosearch.sim._pass1.episode import (
    compile_job_scene,
    plan_episode_layout,
    scenario_context,
)
from robosearch.sim.controllers import Controller, make_controller
from robosearch.sim.pass1_physics import EpisodeJob, Pass1Config, episode_jobs, run_episode
from robosearch.sim.robot_descriptor import load_robot_descriptor
from robosearch.sim.sampler import ContinuousParam, IntegerParam, sample
from robosearch.sim.scenario import (
    RESERVED_KEYS,
    SCENARIO_DIR,
    SCENARIO_SHAPES,
    load_scenario_library,
    load_scenario_spec,
    resolve_scenario,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry

ROBOTS = ("franka_panda", "ur5e_2f85")
D4_COMMON = {"scenario_config_sha256", "controller_style", "n_distractors", "n_obstacles"}


def _config(task: str, n: int = 2, **over: Any) -> Pass1Config:
    raw: dict[str, Any] = {
        "robot_models": list(ROBOTS),
        "scenario_mix": [{"spec": f"configs/sim/scenarios/{task}.yaml", "n_episodes": n}],
        "n_episodes": n,
        "run_seed": 61,
        "workers": 0,
        "max_steps": 150,
    }
    raw.update(over)
    return Pass1Config.model_validate(raw)


def _paths(tmp_path: Path) -> LakePaths:
    settings = Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]
    return LakePaths.from_settings(settings)


def _truth(paths: LakePaths, episode_id: str) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(read_bytes(paths.ground_truth(episode_id)))
    return raw


# ------------------------------------------------------------------------------- context
def test_scenario_context_is_cached_and_uses_the_object_library_volumes() -> None:
    cfg = _config("bin_place")
    ctx = scenario_context(cfg)
    assert scenario_context(cfg) is ctx
    for shape in SCENARIO_SHAPES:
        assert ctx.library.shape_volumes_m3[shape] == shape_volume_m3(shape)  # type: ignore[arg-type]
    assert set(ctx.specs) == {"bin_place"}


def test_place_direction_is_mirrored_for_a_target_starting_at_negative_y() -> None:
    lib = load_scenario_library()
    objects = load_object_library()
    spec = load_scenario_spec(SCENARIO_DIR / "bin_place.yaml", lib)
    seen = set[bool]()
    for row in sample(spec.sampler, 64, 3):
        res = resolve_scenario(row.params, lib, scenario_config_sha256="x")
        scen = plan_episode_layout(res, row.episode_seed)
        assert res.place_direction_rad is not None and scen.layout.place_xy_m is not None
        desc = load_robot_descriptor(res.robot_model)
        start_y = desc.objects[objects.shapes[res.target_object].slot].home_pos_m[1]  # type: ignore[index]
        negative = start_y < 0.0
        seen.add(negative)
        want = -res.place_direction_rad if negative else res.place_direction_rad
        assert scen.place_direction_world_rad == pytest.approx(want)
        tx, ty = scen.layout.target.pos_m[0], scen.layout.target.pos_m[1]
        px, py = scen.layout.place_xy_m
        assert math.atan2(py - ty, px - tx) == pytest.approx(want)
        assert (py > ty) != negative  # the place point is on the far side from the other slot
    assert seen == {True, False}


# ------------------------------------------------------------------ no LayoutError (tuning)
def _range(param: object) -> tuple[float, float]:
    assert isinstance(param, ContinuousParam)
    return param.low, param.high


@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack"])
def test_fixed_parts_fit_over_the_whole_spec_range(task: str) -> None:
    """Exhaustive grid over (robot, shape, offset, direction[, count]) of the spec's ranges."""
    lib = load_scenario_library()
    spec = load_scenario_spec(SCENARIO_DIR / f"{task}.yaml", lib)
    off_lo, off_hi = _range(spec.domain("place_offset_m"))
    dir_lo, dir_hi = _range(spec.domain("place_direction_rad"))
    shape_param = spec.domain("target_object")
    shapes = getattr(shape_param, "choices", ())
    assert shapes
    counts: tuple[int, ...] = (0,)
    if task == "stack":
        n_param = spec.domain("n_stack_base")
        assert isinstance(n_param, IntegerParam)
        counts = tuple(range(n_param.low, n_param.high + 1))
    shelf = (0.08,) if task == "shelf_place" else (None,)  # the height moves no footprint
    base = {
        "task_type": task,
        "material_class": "wood",
        "u_friction": 0.5,
        "u_density": 0.5,
        "controller_style": "nominal",
        "u_approach_speed": 0.5,
        "u_lift_speed": 0.5,
        "u_ik_gain": 0.5,
        "u_kp_scale": 0.5,
        "u_kd_scale": 0.5,
    }
    checked = 0
    for robot in ROBOTS:
        for shape in shapes:
            for off in np.linspace(off_lo, off_hi, 5):
                for direction in np.linspace(dir_lo, dir_hi, 17):
                    for count in counts:
                        for height in shelf:
                            row: dict[str, Any] = {
                                **base,
                                "robot_model": robot,
                                "target_object": shape,
                                "place_offset_m": float(off),
                                "place_direction_rad": float(direction),
                            }
                            if task == "stack":
                                row["n_stack_base"] = count
                            if height is not None:
                                row["shelf_height_m"] = height
                            res = resolve_scenario(row, lib, scenario_config_sha256="x")
                            plan_episode_layout(res, episode_seed=checked)  # no LayoutError
                            checked += 1
    assert checked > 300


def test_clutter_layouts_fit_for_a_large_sample() -> None:
    lib = load_scenario_library()
    spec = load_scenario_spec(SCENARIO_DIR / "cluttered_pick.yaml", lib)
    failures: list[str] = []
    rows = sample(spec.sampler, 400, 6001)
    for row in rows:
        res = resolve_scenario(row.params, lib, scenario_config_sha256="x")
        try:
            plan_episode_layout(res, row.episode_seed)
        except LayoutError as exc:
            failures.append(str(exc))
    assert failures == []
    worst = dict(rows[0].params, n_distractors=5, n_obstacles=2)
    for seed in range(100):  # the most crowded layout, every robot / shape slot
        for robot in ROBOTS:
            for shape in SCENARIO_SHAPES:
                row = dict(worst, robot_model=robot, target_object=shape)
                plan_episode_layout(resolve_scenario(row, lib, scenario_config_sha256="x"), seed)


# ------------------------------------------------------------------------- compile / run
def test_scenario_job_compiles_its_layout_scene() -> None:
    cfg = _config("stack")
    job = episode_jobs(cfg)[0]
    scene = compile_job_scene(job, cfg)
    assert scene.scenario is not None
    layout = scene.scenario.layout
    assert set(scene.desc.objects) == {layout.target.shape}
    assert scene.controller_params.target_object == layout.target.shape
    for name in layout.entity_names:
        assert f'name="{name}"' in scene.built.xml_text
        assert int(scene.model.body(name).id) > 0
    assert not set(scene.scenario.resolved.params) & RESERVED_KEYS
    assert scene.scene_params.object_mass_kg == pytest.approx(
        scene.scenario.resolved.object_mass_kg
    )


@pytest.mark.parametrize(
    "task", ["bin_place", "shelf_place", "stack", "push_slide", "cluttered_pick"]
)
def test_scenario_episode_records_d4_keys_and_the_scenario_block(tmp_path: Path, task: str) -> None:
    cfg = _config(task)
    job = episode_jobs(cfg)[0]
    paths = _paths(tmp_path)
    result = run_episode(job, cfg, paths, run_id="scen")
    rec = result.record
    assert rec.task_type == task
    params = rec.controller_params
    assert set(params) >= D4_COMMON
    assert params["controller_id"] == f"scripted_ik_{task}_{rec.robot_model}_v1"
    place_target = {"bin_place": "bin", "shelf_place": "shelf", "stack": "stack"}.get(task, "table")
    assert params["place_target"] == place_target
    truth = _truth(paths, job.episode_id)
    block = truth["scenario"]
    assert block["layout"]["place_target"] == place_target
    assert block["resolved"]["task_type"] == task
    assert block["resolved"]["scenario_config_sha256"] == params["scenario_config_sha256"]
    assert truth["episode"]["controller_params"] == params
    if task in ("bin_place", "shelf_place", "stack"):
        assert params["place_height_m"] == pytest.approx(block["layout"]["place_height_m"])
    else:
        assert "place_height_m" not in params
    if task == "push_slide":
        assert {"push_direction_rad", "push_distance_m"} <= set(params)
    if task == "stack":
        assert params["n_stack_base"] == len(
            [p for p in block["layout"]["parts"] if p["kind"] == "stack_base"]
        )
    if task == "cluttered_pick":
        names = [p["name"] for p in block["layout"]["parts"]]
        assert len([n for n in names if n.startswith("distractor_")]) == params["n_distractors"]
        assert len([n for n in names if n.startswith("obstacle_")]) == params["n_obstacles"]


def test_scenario_episode_reruns_identically(tmp_path: Path) -> None:
    cfg = _config("push_slide", max_steps=400)
    job = episode_jobs(cfg)[1]
    first, second = _paths(tmp_path / "a"), _paths(tmp_path / "b")
    run_episode(job, cfg, first, run_id="scen")
    run_episode(job, cfg, second, run_id="scen")
    assert read_bytes(first.ground_truth(job.episode_id)) == read_bytes(
        second.ground_truth(job.episode_id)
    )
    with (
        open_telemetry(first.telemetry_zarr(job.episode_id)) as a,
        open_telemetry(second.telemetry_zarr(job.episode_id)) as b,
    ):
        for name in ("qpos", "ctrl", "canonical", "contact_summary"):
            assert np.array_equal(a.read_array(name), b.read_array(name))


def test_legacy_job_has_no_scenario_keys(tmp_path: Path) -> None:
    cfg = Pass1Config.model_validate(
        {"n_episodes": 1, "run_seed": 7, "workers": 0, "max_steps": 100}
    )
    job = episode_jobs(cfg)[0]
    scene = compile_job_scene(job, cfg)
    assert scene.scenario is None
    assert set(scene.desc.objects) == {"box", "cylinder"}  # the file descriptor
    paths = _paths(tmp_path)
    rec = run_episode(job, cfg, paths, run_id="legacy").record
    truth = _truth(paths, job.episode_id)
    assert "scenario" not in truth
    assert not (set(rec.controller_params) & (D4_COMMON | {"place_target", "place_height_m"}))


def test_a_custom_factory_gets_the_resolved_row(tmp_path: Path) -> None:
    seen: list[Mapping[str, object]] = []

    def factory(robot: str, task: str, params: Mapping[str, object]) -> Controller:
        seen.append(dict(params))
        return make_controller(robot, "pick_and_place", params)

    cfg = _config("pick_and_place", n=16)
    # a legacy-descriptor controller needs a template shape (box or cylinder)
    job: EpisodeJob = next(
        j for j in episode_jobs(cfg) if j.params["target_object"] in ("box", "cylinder")
    )
    run_episode(job, cfg, _paths(tmp_path), run_id="scen", controller_factory=factory)
    assert seen and not (set(seen[0]) & RESERVED_KEYS)
