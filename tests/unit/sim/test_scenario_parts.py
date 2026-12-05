"""Tests of the Phase 6 object / environment library and scenario scenes (ADR-0021 D-3, P6-A2).

Hermetic and headless (no GL): library values against the ADR tables, layout determinism and
placement rules, the scenario builder path on the COMPILED model, and the collision classifier's
``other_object_bodies`` argument. Contact and render sanity live in
``tests/sim_smoke/test_scenario_parts_smoke.py``.
"""

from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.sim import configure_mujoco_gl, import_mujoco
from robosearch.sim._collision import (
    CLS_ARM,
    CLS_FINGER,
    CLS_OTHER_OBJECT,
    CLS_TABLE,
    CLS_TARGET,
    classify_geoms,
    unexpected_contact_force,
)
from robosearch.sim._mjcf.scenario_parts import (
    LAYOUT_TAG,
    EnvironmentLibrary,
    LayoutError,
    ObjectLibrary,
    PartPlacement,
    ScenarioLayout,
    geom_half_height_m,
    geom_horizontal_radius_m,
    geom_volume_m3,
    layout_rng,
    load_environment_library,
    load_object_library,
    shape_mass_kg,
    shape_volume_m3,
)
from robosearch.sim.mjcf_builder import (
    BuiltScene,
    SceneParams,
    build_scene,
    load_model,
    plan_layout,
    scenario_descriptor,
)
from robosearch.sim.robot_descriptor import OBJECT_SHAPES, ObjectShape, load_robot_descriptor

ROBOTS = ("franka_panda", "ur5e_2f85")
TABLE_Z = 0.4
DIR = math.radians(150.0)  # place direction used by the probes (towards -x, +y)
ENV_PATTERNS = (
    r"bin",
    r"shelf_board",
    r"obstacle_[0-9]+",
    r"distractor_[0-9]+",
    r"stack_base_[0-9]+",
)

LAYOUTS: dict[str, dict[str, Any]] = {
    "table": {"place_target": "table"},
    "cluttered": {"place_target": "table", "n_distractors": 5, "n_obstacles": 2},
    "bin": {"place_target": "bin", "place_offset_m": 0.17, "place_direction_rad": DIR},
    "shelf": {
        "place_target": "shelf",
        "place_offset_m": 0.18,
        "place_direction_rad": DIR,
        "shelf_height_m": 0.15,
    },
    "stack1": {
        "place_target": "stack",
        "place_offset_m": 0.15,
        "place_direction_rad": DIR,
        "n_stack_base": 1,
    },
    "stack2": {
        "place_target": "stack",
        "place_offset_m": 0.15,
        "place_direction_rad": DIR,
        "n_stack_base": 2,
    },
    "none": {"place_target": "none"},
}


@pytest.fixture(scope="module")
def mj() -> Iterator[Any]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", configure_mujoco_gl(env=dict(os.environ)))
        yield import_mujoco()


def _layout(robot: str, shape: ObjectShape, case: str, seed: int = 11) -> ScenarioLayout:
    return plan_layout(robot, target_shape=shape, episode_seed=seed, **LAYOUTS[case])


@cache
def _built(robot: str, shape: ObjectShape, case: str, seed: int = 11) -> BuiltScene:
    params = SceneParams(object_shape=shape, object_mass_kg=0.3, surface_friction=0.6)
    return build_scene(robot, params, layout=_layout(robot, shape, case, seed))


def _home(mj: Any, built: BuiltScene) -> tuple[Any, Any]:
    model = load_model(built)
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, int(model.key("home").id))
    mj.mj_forward(model, data)
    return model, data


# ------------------------------------------------------------------------------ library
def test_object_library_matches_adr_0021_d3() -> None:
    lib = load_object_library()
    want = {
        "box": (0.03, 0.03, 0.03),
        "cylinder": (0.03, 0.04),
        "sphere": (0.03,),
        "capsule": (0.025, 0.03),
        "ellipsoid": (0.035, 0.028, 0.03),
    }
    assert set(lib.shapes) == set(OBJECT_SHAPES) == set(want)
    for name, size in want.items():
        assert lib.shapes[name].size_m == size  # type: ignore[index]
        assert lib.shapes[name].geom_type == name  # type: ignore[index]
    # legacy template bodies keep their own slot (and therefore their legacy start pose)
    assert lib.shapes["box"].slot == "box"
    assert lib.shapes["cylinder"].slot == "cylinder"
    assert lib.shapes["capsule"].upright_axis == "z"  # ADR: axis vertical
    assert lib.max_closing_width_m == 0.07


def test_widths_stay_within_the_finger_closing_limit() -> None:
    lib = load_object_library()
    for shape in lib.shapes.values():
        radius = geom_horizontal_radius_m(shape.geom_type, shape.size_m, shape.upright_axis)
        if shape.geom_type != "box":  # a box's circumradius is not a width
            assert 2.0 * radius <= 0.07 + 1e-12


def test_object_library_refuses_a_too_wide_shape(tmp_path: Path) -> None:
    lib = load_object_library()
    raw = lib.model_dump(mode="json")
    raw["shapes"]["sphere"]["size_m"] = [0.04]
    with pytest.raises(ValidationError, match="max_closing_width_m"):
        ObjectLibrary.model_validate(raw)
    raw = lib.model_dump(mode="json")
    del raw["shapes"]["capsule"]
    with pytest.raises(ValidationError, match="exactly the shapes"):
        ObjectLibrary.model_validate(raw)
    raw = lib.model_dump(mode="json")
    raw["shapes"]["sphere"]["upright_axis"] = "y"
    with pytest.raises(ValidationError, match="axisymmetric"):
        ObjectLibrary.model_validate(raw)


def test_environment_library_matches_adr_0021_d3() -> None:
    env = load_environment_library()
    assert env.bin.inner_half_m == (0.08, 0.08)  # inner 0.16 x 0.16
    assert env.bin.wall_height_m == 0.06
    assert env.bin.wall_thickness_m == 0.006
    assert env.shelf.half_size_m == (0.10, 0.08, 0.005)  # 0.20 x 0.16 x 0.01
    assert env.obstacle.shapes == ("box", "cylinder")
    assert env.obstacle.half_width_m == (0.03, 0.05)
    assert env.obstacle.height_m == (0.08, 0.15)
    assert env.distractor.shapes == ("box", "cylinder", "sphere")
    assert env.distractor.half_size_m == (0.02, 0.03)
    assert env.distractor.ring_m == (0.07, 0.15)
    assert env.stack_base.half_size_m == 0.03


def test_environment_library_rejects_inverted_ranges() -> None:
    raw = load_environment_library().model_dump(mode="json")
    raw["distractor"]["ring_m"] = [0.15, 0.07]
    with pytest.raises(ValidationError, match="ring_m"):
        EnvironmentLibrary.model_validate(raw)


@pytest.mark.parametrize(
    ("geom_type", "size", "volume"),
    [
        ("box", (0.03, 0.03, 0.03), 0.06**3),
        ("cylinder", (0.03, 0.04), math.pi * 0.03**2 * 0.08),
        ("sphere", (0.03,), 4 / 3 * math.pi * 0.03**3),
        ("capsule", (0.025, 0.03), math.pi * 0.025**2 * 0.06 + 4 / 3 * math.pi * 0.025**3),
        ("ellipsoid", (0.035, 0.028, 0.03), 4 / 3 * math.pi * 0.035 * 0.028 * 0.03),
    ],
)
def test_volumes(geom_type: str, size: tuple[float, ...], volume: float) -> None:
    assert geom_volume_m3(geom_type, size) == pytest.approx(volume, rel=1e-12)


def test_mass_is_density_times_volume() -> None:
    for shape in OBJECT_SHAPES:
        vol = shape_volume_m3(shape)  # type: ignore[arg-type]
        assert shape_mass_kg(shape, 1000.0) == pytest.approx(1000.0 * vol)  # type: ignore[arg-type]
    # the widest material range of D-3 stays inside SceneParams' mass bounds
    assert shape_mass_kg("ellipsoid", 7800.0) < 100.0
    with pytest.raises(ValueError, match="density"):
        shape_mass_kg("box", 0.0)


def test_geometry_helpers_respect_the_upright_axis() -> None:
    size = (0.035, 0.028, 0.03)
    assert geom_half_height_m("ellipsoid", size, "z") == 0.03
    assert geom_half_height_m("ellipsoid", size, "y") == 0.028
    assert geom_horizontal_radius_m("ellipsoid", size, "y") == 0.035
    assert geom_half_height_m("capsule", (0.025, 0.03)) == pytest.approx(0.055)
    with pytest.raises(ValueError, match="axisymmetric"):
        geom_half_height_m("cylinder", (0.03, 0.04), "x")
    with pytest.raises(ValueError, match="size values"):
        geom_volume_m3("box", (0.1, 0.1))


# ------------------------------------------------------------------------------- layout
def test_layout_rng_is_a_separate_seeded_stream() -> None:
    a = layout_rng(42).random(4)
    assert np.array_equal(a, layout_rng(42).random(4))
    assert not np.array_equal(a, np.random.default_rng(42).random(4))
    expect = np.random.default_rng(np.random.SeedSequence(42, spawn_key=(LAYOUT_TAG,)))
    assert np.array_equal(a, expect.random(4))


@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_target_starts_resting_at_its_template_slot(shape: ObjectShape) -> None:
    lay = _layout("franka_panda", shape, "table")
    desc = load_robot_descriptor("franka_panda")
    lib = load_object_library()
    sdef = lib.shapes[shape]
    home = desc.objects[sdef.slot].home_pos_m
    assert lay.target.pos_m[:2] == home[:2]
    half = geom_half_height_m(sdef.geom_type, sdef.size_m, sdef.upright_axis)
    assert lay.target.pos_m[2] == pytest.approx(TABLE_Z + half + lib.rest_clearance_m)
    if shape in ("box", "cylinder"):  # the legacy home poses are reproduced exactly
        assert lay.target.pos_m == pytest.approx(home)
    assert lay.entity_names[0] == f"object_{shape}"


def test_layout_is_deterministic_and_seed_dependent() -> None:
    a = _layout("franka_panda", "sphere", "cluttered", seed=5)
    assert a == _layout("franka_panda", "sphere", "cluttered", seed=5)
    assert a != _layout("franka_panda", "sphere", "cluttered", seed=6)
    # robot-independent for equal template poses (cross-robot twins share their scene)
    assert a == _layout("ur5e_2f85", "sphere", "cluttered", seed=5)


def test_fewer_distractors_is_a_prefix() -> None:
    kw: dict[str, Any] = {"target_shape": "box", "episode_seed": 9, "n_obstacles": 1}
    full = plan_layout("franka_panda", n_distractors=5, **kw)
    for n in range(6):
        part = plan_layout("franka_panda", n_distractors=n, **kw)
        assert part.parts == full.parts[: 1 + n]


def _gap(a: PartPlacement, ax: float, ay: float, ar: float) -> float:
    return math.hypot(a.pos_m[0] - ax, a.pos_m[1] - ay) - ar


def _radius(part: PartPlacement) -> float:
    return geom_horizontal_radius_m(part.shape, part.size_m)


def test_cluttered_placement_rules_hold_over_many_seeds() -> None:
    env = load_environment_library()
    (x0, x1), (y0, y1) = env.table_xy_bounds_m
    m = env.table_margin_m
    for seed in range(150):
        for shape in ("box", "ellipsoid"):
            lay = plan_layout(
                "franka_panda",
                target_shape=shape,  # type: ignore[arg-type]
                episode_seed=seed,
                n_distractors=5,
                n_obstacles=2,
            )
            assert [p.name for p in lay.parts] == [
                "obstacle_1",
                "obstacle_2",
                *(f"distractor_{i}" for i in range(1, 6)),
            ]
            t = lay.target
            tr = geom_horizontal_radius_m(t.shape, t.size_m, t.upright_axis)
            for i, p in enumerate(lay.parts):
                r = _radius(p)
                assert x0 + m <= p.pos_m[0] - r and p.pos_m[0] + r <= x1 - m
                assert y0 + m <= p.pos_m[1] - r and p.pos_m[1] + r <= y1 - m
                assert math.hypot(p.pos_m[0], p.pos_m[1]) - r >= env.robot.keepout_radius_m
                assert _gap(p, t.pos_m[0], t.pos_m[1], tr) - r >= env.clearance_m - 1e-12
                ring = env.obstacle.ring_m if p.kind == "obstacle" else env.distractor.ring_m
                d = math.hypot(p.pos_m[0] - t.pos_m[0], p.pos_m[1] - t.pos_m[1])
                assert ring[0] - 1e-12 <= d <= ring[1] + 1e-12
                for q in lay.parts[:i]:
                    assert (
                        _gap(p, q.pos_m[0], q.pos_m[1], _radius(q)) - r >= env.clearance_m - 1e-12
                    )
                if p.kind == "obstacle":
                    assert p.shape in ("box", "cylinder") and not p.free
                    height = 2.0 * p.size_m[-1]
                    assert 0.08 <= height <= 0.15
                    assert p.pos_m[2] == pytest.approx(TABLE_Z + height / 2.0)
                else:
                    assert p.free and p.density_kg_m3 == env.distractor.density_kg_m3
                    assert 0.02 <= p.size_m[0] <= 0.03


def test_obstacles_stay_clear_of_the_base_corridor_and_transport_region() -> None:
    env = load_environment_library()
    reg = env.table_place_region
    for seed in range(100):
        lay = plan_layout("ur5e_2f85", target_shape="cylinder", episode_seed=seed, n_obstacles=2)
        tx, ty = lay.target.pos_m[0], lay.target.pos_m[1]
        base = math.atan2((1.0 if ty >= 0 else -1.0) * reg.direction_y, reg.direction_x)
        for p in lay.parts:
            r = _radius(p) + env.obstacle.path_clearance_m
            # sample the base->target corridor and the sector of possible place points
            for s in np.linspace(0.0, 1.0, 21):
                assert math.hypot(p.pos_m[0] - s * tx, p.pos_m[1] - s * ty) >= r - 1e-9
            for ang in np.linspace(base - reg.spread_rad, base + reg.spread_rad, 13):
                for rho in np.linspace(0.0, reg.offset_max_m, 21):
                    px, py = tx + rho * math.cos(ang), ty + rho * math.sin(ang)
                    assert math.hypot(p.pos_m[0] - px, p.pos_m[1] - py) >= r - 1e-9


def test_place_parts_and_heights() -> None:
    env = load_environment_library()
    lay = _layout("franka_panda", "capsule", "bin")
    (bin_part,) = lay.parts
    tx, ty = lay.target.pos_m[0], lay.target.pos_m[1]
    assert lay.place_xy_m == pytest.approx((tx + 0.17 * math.cos(DIR), ty + 0.17 * math.sin(DIR)))
    assert bin_part.name == "bin" and not bin_part.free
    assert bin_part.pos_m == pytest.approx((*lay.place_xy_m, TABLE_Z))  # type: ignore[misc]
    assert lay.place_height_m == pytest.approx(TABLE_Z + env.bin.floor_thickness_m)

    shelf = _layout("franka_panda", "box", "shelf")
    (board,) = shelf.parts
    assert board.name == "shelf_board"
    assert board.pos_m[2] + board.size_m[2] == pytest.approx(TABLE_Z + 0.15)
    assert shelf.place_height_m == pytest.approx(TABLE_Z + 0.15)

    stack = _layout("franka_panda", "cylinder", "stack2")
    assert [p.name for p in stack.parts] == ["stack_base_1", "stack_base_2"]
    assert all(p.free and p.size_m == (0.03, 0.03, 0.03) for p in stack.parts)
    z1, z2 = (p.pos_m[2] for p in stack.parts)
    assert z2 - z1 == pytest.approx(0.06 + env.rest_clearance_m)
    assert stack.place_height_m == pytest.approx(TABLE_Z + 0.12)
    assert _layout("franka_panda", "box", "none").parts == ()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"place_target": "bin"}, "needs place_offset_m"),
        ({"place_target": "none", "place_offset_m": 0.1, "place_direction_rad": 0.0}, "none"),
        (
            {"place_target": "shelf", "place_offset_m": 0.2, "place_direction_rad": DIR},
            "shelf_height",
        ),
        ({"place_target": "table", "shelf_height_m": 0.1}, "shelf_height"),
        (
            {"place_target": "stack", "place_offset_m": 0.2, "place_direction_rad": DIR},
            "n_stack_base",
        ),
        ({"place_target": "table", "n_stack_base": 1}, "n_stack_base"),
        ({"n_distractors": 6}, "n_distractors"),
        ({"n_obstacles": 3}, "n_obstacles"),
        ({"place_offset_m": 0.2}, "together"),
        ({"place_target": "floor"}, "place_target"),
    ],
)
def test_plan_layout_argument_errors(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        plan_layout("franka_panda", target_shape="box", episode_seed=1, **kwargs)


def test_infeasible_layouts_raise_layout_error() -> None:
    with pytest.raises(LayoutError, match="bin"):  # the bin would cover the target
        plan_layout(
            "franka_panda",
            target_shape="box",
            episode_seed=1,
            place_target="bin",
            place_offset_m=0.08,
            place_direction_rad=DIR,
        )
    with pytest.raises(LayoutError, match="robot keep-out"):  # towards the base
        plan_layout(
            "franka_panda",
            target_shape="box",
            episode_seed=1,
            place_target="stack",
            n_stack_base=1,
            place_offset_m=0.40,
            place_direction_rad=math.pi + math.atan2(-0.12, 0.55),
        )
    with pytest.raises(ValueError, match=r"unknown robot_model|no robot descriptor"):
        plan_layout("no_such_robot", target_shape="box", episode_seed=1)


def test_scenario_layout_validators() -> None:
    lay = _layout("franka_panda", "sphere", "cluttered")
    raw = lay.model_dump(mode="json")
    dup = {**raw, "parts": [raw["parts"][0], raw["parts"][0]]}
    with pytest.raises(ValidationError, match="duplicate"):
        ScenarioLayout.model_validate(dup)
    gap = {**raw, "parts": [raw["parts"][1]]}  # obstacle_2 without obstacle_1
    with pytest.raises(ValidationError, match="numbered"):
        ScenarioLayout.model_validate(gap)
    with pytest.raises(ValidationError, match="iff place_target"):
        ScenarioLayout.model_validate({**raw, "place_target": "bin", "place_xy_m": [0.4, 0.1]})
    bad_free = {**raw["parts"][2], "free": False}
    with pytest.raises(ValidationError, match="free"):
        PartPlacement.model_validate(bad_free)
    bad_name = {**raw["parts"][0], "name": "obstacle"}
    with pytest.raises(ValidationError, match="obstacle_<n>"):
        PartPlacement.model_validate(bad_name)
    assert ScenarioLayout.model_validate(raw) == lay  # JSON round trip (ground_truth record)
    with pytest.raises(ValidationError):
        lay.model_copy(update={}).__setattr__("place_target", "bin")  # frozen


# ------------------------------------------------------------------------------ builder
@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("shape", OBJECT_SHAPES)
def test_every_shape_builds_with_the_unchanged_asset_manifest(
    mj: Any, robot: str, shape: ObjectShape
) -> None:
    legacy = build_scene(robot)
    built = _built(robot, shape, "table")
    assert built.asset_manifest_sha256 == legacy.asset_manifest_sha256
    assert built.menagerie_commit == legacy.menagerie_commit
    assert re.findall(r'file="([^"]*)"', built.xml_text) == re.findall(
        r'file="([^"]*)"', legacy.xml_text
    )
    # same sensor layout and cameras as the legacy scene (the object sensors follow the target)
    assert built.sensor_layout == legacy.sensor_layout
    assert built.cameras == legacy.cameras
    model, data = _home(mj, built)
    assert model.nq == load_model(legacy).nq
    geom = model.geom(f"object_{shape}_geom")
    assert int(geom.type[0]) == int(getattr(mj.mjtGeom, f"mjGEOM_{shape.upper()}"))
    assert float(model.body(f"object_{shape}").mass[0]) == pytest.approx(0.3)
    assert float(geom.friction[0]) == pytest.approx(0.6)
    assert float(model.geom("table_top").friction[0]) == pytest.approx(0.6)
    assert int(geom.priority[0]) == built.applied.object_geom_priority
    assert built.applied.object_body == f"object_{shape}"
    assert built.applied.object_geom == f"object_{shape}_geom"
    assert np.allclose(
        data.body(f"object_{shape}").xpos, _layout(robot, shape, "table").target.pos_m
    )
    assert np.allclose(data.body(f"object_{shape}").xquat, (1.0, 0.0, 0.0, 0.0))
    assert np.isfinite(data.qpos).all()


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("case", sorted(LAYOUTS))
def test_parts_compile_with_a_consistent_home_keyframe(mj: Any, robot: str, case: str) -> None:
    lay = _layout(robot, "sphere", case)
    built = _built(robot, "sphere", case)
    model, data = _home(mj, built)
    free = lay.free_parts
    assert model.nq == load_model(build_scene(robot)).nq + 7 * len(free)
    assert model.njnt == load_model(build_scene(robot)).njnt + len(free)
    for part in lay.parts:
        body = model.body(part.name)
        assert np.allclose(data.body(part.name).xpos, part.pos_m, atol=1e-12)
        jnt_num = int(body.jntnum[0])
        assert jnt_num == (1 if part.free else 0)
        if part.free:
            assert model.joint(f"{part.name}_joint").type[0] == mj.mjtJoint.mjJNT_FREE
            assert int(model.geom(f"{part.name}_geom").bodyid[0]) == int(body.id)
            vol = geom_volume_m3(part.shape, part.size_m)
            assert float(body.mass[0]) == pytest.approx(part.density_kg_m3 * vol, rel=1e-6)  # type: ignore[operator]
        else:
            assert int(body.weldid[0]) == 0  # welded to the world: static
    if case == "bin":
        names = {model.geom(i).name for i in range(model.ngeom)}
        assert {"bin_floor", "bin_wall_1", "bin_wall_2", "bin_wall_3", "bin_wall_4"} <= names
    if case == "shelf":
        top = data.geom("shelf_board_geom").xpos[2] + model.geom("shelf_board_geom").size[2]
        assert float(top) == pytest.approx(lay.place_height_m)


def test_bin_inner_footprint_and_wall_top(mj: Any) -> None:
    lay = _layout("franka_panda", "box", "bin")
    model, data = _home(mj, _built("franka_panda", "box", "bin"))
    assert lay.place_xy_m is not None
    px, py = lay.place_xy_m
    wall_x: float = float(data.geom("bin_wall_1").xpos[0] - model.geom("bin_wall_1").size[0])
    wall_y: float = float(data.geom("bin_wall_3").xpos[1] - model.geom("bin_wall_3").size[1])
    assert wall_x - px == pytest.approx(0.08) and wall_y - py == pytest.approx(0.08)
    top = data.geom("bin_wall_1").xpos[2] + model.geom("bin_wall_1").size[2]
    floor_top = data.geom("bin_floor").xpos[2] + model.geom("bin_floor").size[2]
    assert float(floor_top) == pytest.approx(lay.place_height_m)
    assert float(top - floor_top) == pytest.approx(0.06)


def test_ellipsoid_rests_on_its_smallest_semi_axis(mj: Any) -> None:
    model, data = _home(mj, _built("franka_panda", "ellipsoid", "table"))
    rot = np.asarray(data.geom("object_ellipsoid_geom").xmat).reshape(3, 3)
    size = np.asarray(model.geom("object_ellipsoid_geom").size)
    vertical = float(np.abs(rot[2, :]) @ size)  # half extent along world z
    assert vertical == pytest.approx(0.028)
    assert np.allclose(data.body("object_ellipsoid").xquat, (1.0, 0.0, 0.0, 0.0))


def test_scene_has_exactly_one_object_body_and_the_entity_names() -> None:
    lay = _layout("franka_panda", "capsule", "cluttered")
    built = _built("franka_panda", "capsule", "cluttered")
    root = ET.fromstring(built.xml_text)
    bodies = [b.get("name", "") for b in root.iter("body")]
    assert [b for b in bodies if b.startswith("object_")] == ["object_capsule"]
    env = [b for b in bodies if any(re.fullmatch(p, b) for p in ENV_PATTERNS)]
    assert tuple(env) == lay.part_bodies
    named = [e.get("name", "") for e in root.iter() if e.tag != "body" and e.get("name")]
    assert not any(re.fullmatch(p, n) for p in ENV_PATTERNS for n in named)
    assert lay.entity_names == ("object_capsule", *lay.part_bodies)


def test_scenario_build_is_deterministic_and_distinct() -> None:
    a = _built("ur5e_2f85", "sphere", "cluttered")
    params = SceneParams(object_shape="sphere", object_mass_kg=0.3, surface_friction=0.6)
    b = build_scene("ur5e_2f85", params, layout=_layout("ur5e_2f85", "sphere", "cluttered"))
    assert a.xml_text == b.xml_text and a.mjcf_sha256 == b.mjcf_sha256
    assert a.mjcf_sha256 != _built("ur5e_2f85", "sphere", "cluttered", seed=12).mjcf_sha256
    assert a.mjcf_sha256 != _built("ur5e_2f85", "sphere", "table").mjcf_sha256


def test_builder_refuses_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="needs a scenario layout"):
        build_scene("franka_panda", SceneParams(object_shape="sphere"))
    lay = _layout("franka_panda", "sphere", "table")
    with pytest.raises(ValueError, match="layout target"):
        build_scene("franka_panda", SceneParams(object_shape="box"), layout=lay)


def test_scenario_descriptor_names_only_the_target() -> None:
    desc = load_robot_descriptor("franka_panda")
    lay = _layout("franka_panda", "ellipsoid", "table")
    sdesc = scenario_descriptor(desc, lay)
    assert set(sdesc.objects) == {"ellipsoid"}
    spec = sdesc.objects["ellipsoid"]
    assert (spec.body, spec.joint, spec.geom) == (
        "object_ellipsoid",
        "object_ellipsoid_joint",
        "object_ellipsoid_geom",
    )
    assert spec.home_pos_m == lay.target.pos_m
    assert set(desc.objects) == {"box", "cylinder"}  # the loaded descriptor is untouched


# ---------------------------------------------------------------------- collision classes
@pytest.mark.parametrize("robot", ROBOTS)
def test_classifier_default_is_unchanged(mj: Any, robot: str) -> None:
    desc = load_robot_descriptor(robot)
    model = load_model(build_scene(robot, SceneParams(object_shape="box")))
    for target in (None, "box"):
        a = classify_geoms(model, desc, target)
        b = classify_geoms(model, desc, target, other_object_bodies=())
        assert np.array_equal(a.geom_class, b.geom_class)
        assert np.array_equal(a.adjacent, b.adjacent)
        assert np.array_equal(a.unexpected, b.unexpected)


@pytest.mark.parametrize("robot", ROBOTS)
@pytest.mark.parametrize("case", ["cluttered", "bin", "shelf", "stack2"])
def test_parts_are_other_objects(mj: Any, robot: str, case: str) -> None:
    lay = _layout(robot, "sphere", case)
    model = load_model(_built(robot, "sphere", case))
    desc = scenario_descriptor(load_robot_descriptor(robot), lay)
    cls = classify_geoms(model, desc, "sphere", other_object_bodies=lay.part_bodies)
    part_ids = {int(model.body(n).id) for n in lay.part_bodies}
    gc, gb = cls.geom_class, cls.geom_body
    assert set(gc[np.isin(gb, list(part_ids))].tolist()) == {CLS_OTHER_OBJECT}
    assert int(gc[int(model.geom("object_sphere_geom").id)]) == CLS_TARGET
    assert int(gc[int(model.geom("table_top").id)]) == CLS_TABLE
    # without the argument the parts are unclassified (legacy behaviour, never unexpected)
    plain = classify_geoms(model, desc, "sphere")
    assert CLS_OTHER_OBJECT not in set(plain.geom_class[np.isin(gb, list(part_ids))].tolist())
    # policy: finger / arm on a part counts, the target on a part does not
    finger = int(np.flatnonzero(gc == CLS_FINGER)[0])
    arm = int(np.flatnonzero(gc == CLS_ARM)[0])
    part = int(np.flatnonzero(gc == CLS_OTHER_OBJECT)[0])
    target = int(model.geom("object_sphere_geom").id)

    def force(g1: int, g2: int) -> float:
        return float(
            unexpected_contact_force(
                int(gc[g1]), int(gc[g2]), int(gb[g1]), int(gb[g2]), 10.0, 0.0,
                cls.unexpected, cls.adjacent, 0.7,
            )
        )  # fmt: skip

    assert force(finger, part) == 10.0
    assert force(arm, part) == 10.0
    assert force(target, part) == 0.0


def test_classifier_rejects_bad_other_object_bodies(mj: Any) -> None:
    lay = _layout("franka_panda", "box", "cluttered")
    model = load_model(_built("franka_panda", "box", "cluttered"))
    desc = scenario_descriptor(load_robot_descriptor("franka_panda"), lay)
    for bad in ("no_such_body", "object_box", "table", "link3", "world"):
        with pytest.raises(ValueError, match="other_object_bodies"):
            classify_geoms(model, desc, "box", other_object_bodies=[bad])
