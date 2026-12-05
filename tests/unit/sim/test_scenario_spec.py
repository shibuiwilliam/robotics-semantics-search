"""Scenario specs, library and resolution (ADR-0021 D-3, D-4, D-5; P6-A1)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from robosearch.sim._mjcf.params import RUNTIME_PARAM_KEYS, SceneParams
from robosearch.sim._mjcf.scenario_parts import load_object_library, shape_volume_m3
from robosearch.sim.controllers.base import ControllerParams
from robosearch.sim.robot_descriptor import ObjectShape
from robosearch.sim.sampler import ContinuousParam, ParamValue, load_sampler_spec, sample
from robosearch.sim.scenario import (
    DERIVED_KEYS,
    LIBRARY_DIR,
    NOMINAL_SHAPE_VOLUMES_M3,
    RESERVED_KEYS,
    SCENARIO_DIR,
    SCENARIO_SHAPES,
    SCENARIO_TASK_TYPES,
    STYLE_KNOBS,
    ScenarioLibrary,
    load_scenario_library,
    load_scenario_spec,
    resolve_scenario,
    scenario_config_sha256,
    scenario_library_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DR = REPO_ROOT / "configs" / "sim" / "dr" / "default.yaml"
SHA = "0" * 64

D5_RESERVED = {
    "material_class",
    "u_friction",
    "u_density",
    "controller_style",
    "u_approach_speed",
    "u_lift_speed",
    "u_ik_gain",
    "u_kp_scale",
    "u_kd_scale",
    "n_distractors",
    "n_obstacles",
    "place_offset_m",
    "place_direction_rad",
    "shelf_height_m",
    "n_stack_base",
    "push_direction_rad",
    "push_distance_m",
}
D4_ALWAYS = {
    "scenario_config_sha256",
    "controller_style",
    "n_distractors",
    "n_obstacles",
    "place_target",
}
D4_TASK = {
    "pick_and_place": set[str](),
    "lift_and_hold_with_disturbance": set[str](),
    "cluttered_pick": set[str](),
    "bin_place": set[str](),
    "shelf_place": {"shelf_height_m"},
    "stack": {"n_stack_base"},
    "push_slide": {"push_direction_rad", "push_distance_m"},
}


@pytest.fixture(scope="module")
def library() -> ScenarioLibrary:
    return load_scenario_library()


def _row(task: str = "pick_and_place", /, **overrides: ParamValue) -> dict[str, ParamValue]:
    """A first Sobol row of the task's spec with overrides."""
    spec = load_sampler_spec(SCENARIO_DIR / f"{task}.yaml")
    row = dict(sample(spec, 1, 7)[0].params)
    row.update(overrides)
    return row


def _dump(data: object) -> str:
    dumped: str = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)  # pyright: ignore[reportUnknownMemberType]
    return dumped


def _write_spec(tmp_path: Path, task: str = "pick_and_place", /, **edits: Any) -> Path:
    """Copy of the task's real spec with ``edits`` applied (``None`` removes a key)."""
    data: dict[str, Any] = yaml.safe_load((SCENARIO_DIR / f"{task}.yaml").read_text("utf-8"))
    for key, value in edits.items():
        if value is None:
            data["params"].pop(key, None)
        else:
            data["params"][key] = value
    path = tmp_path / f"{task}.yaml"
    path.write_text(_dump(data), encoding="utf-8")
    return path


# ------------------------------------------------------------------------------- constants
def test_reserved_and_derived_keys_are_exactly_d5() -> None:
    assert RESERVED_KEYS == D5_RESERVED
    assert {
        "surface_friction",
        "object_mass_kg",
        "approach_speed_mps",
        "lift_speed_mps",
        "ik_gain_per_sec",
        "controller_kp_scale",
        "controller_kd_scale",
    } == DERIVED_KEYS
    assert not RESERVED_KEYS & set(ControllerParams.model_fields)
    assert not RESERVED_KEYS & set(SceneParams.model_fields)


def test_nominal_volumes_follow_d3_sizes() -> None:
    v = NOMINAL_SHAPE_VOLUMES_M3
    assert v["box"] == pytest.approx(0.06**3)
    assert v["cylinder"] == pytest.approx(math.pi * 0.03**2 * 0.08)
    assert v["sphere"] == pytest.approx(4 / 3 * math.pi * 0.03**3)
    assert v["capsule"] == pytest.approx(math.pi * 0.025**2 * 0.06 + 4 / 3 * math.pi * 0.025**3)
    assert v["ellipsoid"] == pytest.approx(4 / 3 * math.pi * 0.035 * 0.028 * 0.03)


@pytest.mark.parametrize("shape", SCENARIO_SHAPES)
def test_nominal_volumes_equal_the_object_library_volumes(shape: ObjectShape) -> None:
    """Plan-time sweep volumes (``NOMINAL_SHAPE_VOLUMES_M3``) == run-time ``shape_volume_m3``.

    The two are separate sources today; a retune of ``objects.yaml`` that does not also update
    the constant (or the reverse) must fail here instead of skewing the mass resolution.
    """
    assert set(NOMINAL_SHAPE_VOLUMES_M3) == set(SCENARIO_SHAPES)
    assert set(load_object_library().shapes) == set(SCENARIO_SHAPES)
    assert shape_volume_m3(shape) == pytest.approx(NOMINAL_SHAPE_VOLUMES_M3[shape], rel=1e-12)


# --------------------------------------------------------------------------------- library
def test_library_matches_d3_and_d5(library: ScenarioLibrary) -> None:
    m = library.materials
    assert m["wood"].friction == (0.5, 0.8) and m["wood"].density_kg_m3 == (400.0, 800.0)
    assert m["plastic"].friction == (0.3, 0.5) and m["plastic"].density_kg_m3 == (900.0, 1400.0)
    assert m["metal"].friction == (0.2, 0.4) and m["metal"].density_kg_m3 == (2700.0, 7800.0)
    assert m["rubber"].friction == (1.0, 1.5) and m["rubber"].density_kg_m3 == (1000.0, 1300.0)
    assert (m["wood"].caption_en, m["wood"].caption_ja) == ("wooden", "木製")
    assert library.friction_span() == (0.2, 1.5)


def test_nominal_style_equals_default_dr_ranges(library: ScenarioLibrary) -> None:
    dr = load_sampler_spec(DEFAULT_DR)
    nominal = library.styles["nominal"]
    for knob in STYLE_KNOBS:
        param = dr.params[knob]
        assert isinstance(param, ContinuousParam)
        rng = nominal.knob(knob)
        assert (rng.low, rng.high, rng.scale) == (param.low, param.high, param.scale), knob


def test_library_refuses_incomplete_files(tmp_path: Path) -> None:
    for name in ("materials.yaml", "styles.yaml"):
        (tmp_path / name).write_text((LIBRARY_DIR / name).read_text(encoding="utf-8"), "utf-8")
    data = yaml.safe_load((tmp_path / "materials.yaml").read_text(encoding="utf-8"))
    del data["materials"]["rubber"]
    (tmp_path / "materials.yaml").write_text(_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="materials must define exactly"):
        load_scenario_library(tmp_path)


# ---------------------------------------------------------------------------------- specs
@pytest.mark.parametrize("task_type", SCENARIO_TASK_TYPES)
def test_every_scenario_spec_loads(task_type: str, library: ScenarioLibrary) -> None:
    spec = load_scenario_spec(SCENARIO_DIR / f"{task_type}.yaml", library)
    assert spec.task_type == task_type
    assert spec.path == f"configs/sim/scenarios/{task_type}.yaml"
    assert not set(spec.sampler.params) & DERIVED_KEYS


def test_relative_spec_path_is_anchored_at_repo_root(library: ScenarioLibrary) -> None:
    spec = load_scenario_spec(Path("configs/sim/scenarios/stack.yaml"), library)
    assert spec.task_type == "stack"


@pytest.mark.parametrize(
    ("task_type", "edits", "reason"),
    [
        (
            "pick_and_place",
            {"surface_friction": {"kind": "continuous", "low": 0.2, "high": 1.0}},
            "derived keys must not be declared",
        ),
        (
            "pick_and_place",
            {"controller_kp_scale": {"kind": "constant", "value": 1.0}},
            "derived keys must not be declared",
        ),
        ("pick_and_place", {"u_friction": None}, "missing required keys"),
        ("pick_and_place", {"target_object": None}, "missing required keys"),
        ("cluttered_pick", {"n_obstacles": None}, "missing required keys"),
        (
            "pick_and_place",
            {"u_density": {"kind": "continuous", "low": 0.0, "high": 0.5}},
            "u_density must be",
        ),
        (
            "pick_and_place",
            {"n_distractors": {"kind": "integer", "low": 2, "high": 5}},
            "reserved keys not used by pick_and_place",
        ),
        (
            "pick_and_place",
            {"task_type": {"kind": "constant", "value": "juggle"}},
            "unknown scenario task_type",
        ),
        (
            "pick_and_place",
            {"material_class": {"kind": "categorical", "choices": ["glass"]}},
            "material_class choices not in the library",
        ),
        (
            "pick_and_place",
            {"controller_style": {"kind": "constant", "value": "reckless"}},
            "controller_style choices not in the library",
        ),
        (
            "stack",
            {"target_object": {"kind": "categorical", "choices": ["box", "sphere"]}},
            "not allowed for stack",
        ),
        (
            "pick_and_place",
            {"target_object": {"kind": "constant", "value": "torus"}},
            "not allowed for pick_and_place",
        ),
        (
            "cluttered_pick",
            {"n_distractors": {"kind": "integer", "low": 2, "high": 6}},
            "outside 0..5",
        ),
        ("stack", {"n_stack_base": {"kind": "integer", "low": 0, "high": 2}}, "outside 1..2"),
        (
            "push_slide",
            {"push_distance_m": {"kind": "continuous", "low": -0.1, "high": 0.2}},
            "must be > 0",
        ),
        (
            "pick_and_place",
            {"wobble_gain": {"kind": "continuous", "low": 0.0, "high": 1.0}},
            "unknown parameter",
        ),
        (
            "pick_and_place",
            {"object_shape": {"kind": "constant", "value": "box"}},
            "object_shape is derived",
        ),
    ],
)
def test_invalid_specs_are_refused_with_a_reason(
    tmp_path: Path, library: ScenarioLibrary, task_type: str, edits: dict[str, Any], reason: str
) -> None:
    path = _write_spec(tmp_path, task_type, **edits)
    with pytest.raises(ValueError, match=reason):
        load_scenario_spec(path, library)


# ------------------------------------------------------------------------------ resolution
def test_material_resolution_is_linear_in_the_class_range(library: ScenarioLibrary) -> None:
    row = _row(target_object="box", material_class="metal", u_friction=0.25, u_density=0.5)
    r = resolve_scenario(row, library, scenario_config_sha256=SHA)
    assert r.surface_friction == pytest.approx(0.2 + 0.25 * 0.2)
    assert r.density_kg_m3 == pytest.approx(2700.0 + 0.5 * 5100.0)
    assert r.object_mass_kg == pytest.approx(r.density_kg_m3 * 0.06**3)
    assert r.material_label == "metal"
    assert r.params["surface_friction"] == r.surface_friction
    assert r.params["object_mass_kg"] == r.object_mass_kg


def test_style_knobs_use_linear_and_log_scales(library: ScenarioLibrary) -> None:
    row = _row(
        controller_style="aggressive",
        u_approach_speed=0.5,
        u_lift_speed=0.0,
        u_ik_gain=1.0,
        u_kp_scale=0.5,
        u_kd_scale=0.5,
    )
    p = resolve_scenario(row, library, scenario_config_sha256=SHA).params
    assert p["approach_speed_mps"] == pytest.approx(0.5)
    assert p["lift_speed_mps"] == pytest.approx(0.30)
    assert p["ik_gain_per_sec"] == pytest.approx(12.0)
    assert p["controller_kp_scale"] == pytest.approx(math.sqrt(1.2 * 1.6))
    assert p["controller_kd_scale"] == pytest.approx(math.sqrt(0.6 * 0.9))


def test_overrides_move_the_material_label(library: ScenarioLibrary) -> None:
    base = _row(target_object="box", material_class="wood", u_friction=0.5, u_density=0.5)
    assert resolve_scenario(base, library, scenario_config_sha256=SHA).material_label == "wood"
    low_mu = resolve_scenario(
        {**base, "surface_friction": 0.2}, library, scenario_config_sha256=SHA
    )
    assert low_mu.surface_friction == 0.2 and low_mu.material_label is None
    assert "material_class" not in low_mu.controller_params()
    heavy = resolve_scenario({**base, "object_mass_kg": 1.0}, library, scenario_config_sha256=SHA)
    assert heavy.object_mass_kg == 1.0
    assert heavy.density_kg_m3 == pytest.approx(1.0 / 0.06**3)
    assert heavy.material_label is None
    in_range = resolve_scenario(
        {**base, "object_mass_kg": 600.0 * 0.06**3}, library, scenario_config_sha256=SHA
    )
    assert in_range.material_label == "wood"


@pytest.mark.parametrize("task_type", SCENARIO_TASK_TYPES)
def test_controller_params_keys_are_exactly_d4(task_type: str, library: ScenarioLibrary) -> None:
    spec = load_scenario_spec(SCENARIO_DIR / f"{task_type}.yaml", library)
    for s in sample(spec.sampler, 16, 3):
        r = resolve_scenario(s.params, library, scenario_config_sha256=SHA)
        keys = set(r.controller_params())
        expected = D4_ALWAYS | D4_TASK[task_type]
        assert keys - {"material_class"} == expected
        assert ("material_class" in keys) == (r.material_label is not None)
        # sampled without overrides: the label always holds
        assert r.material_label == r.material_class
        if task_type != "cluttered_pick":
            assert (r.n_distractors, r.n_obstacles) == (0, 0)
        assert r.params.keys().isdisjoint(RESERVED_KEYS)


def test_place_targets(library: ScenarioLibrary) -> None:
    expected = {
        "pick_and_place": "table",
        "lift_and_hold_with_disturbance": "none",
        "cluttered_pick": "table",
        "bin_place": "bin",
        "shelf_place": "shelf",
        "stack": "stack",
        "push_slide": "table",
    }
    for task_type, target in expected.items():
        r = resolve_scenario(_row(task_type), library, scenario_config_sha256=SHA)
        assert r.controller_params()["place_target"] == target


@pytest.mark.parametrize("task_type", SCENARIO_TASK_TYPES)
def test_resolved_rows_split_into_controller_and_scene_params(
    task_type: str, library: ScenarioLibrary
) -> None:
    """Same split as ``sim/_pass1/episode.py``: no reserved key survives into the models."""
    for shape in ("box", "cylinder"):
        r = resolve_scenario(
            _row(task_type, target_object=shape), library, scenario_config_sha256=SHA
        )
        ctrl = ControllerParams.from_sampled(r.params)
        ignore = RUNTIME_PARAM_KEYS | set(ControllerParams.model_fields)
        scene = SceneParams.from_sampled({**r.params, "object_shape": shape}, ignore=ignore)
        assert ctrl.approach_speed_mps == r.params["approach_speed_mps"]
        assert scene.surface_friction == r.surface_friction
        assert scene.object_mass_kg == r.object_mass_kg


def test_resolution_is_deterministic(library: ScenarioLibrary) -> None:
    row = _row("cluttered_pick")
    a = resolve_scenario(row, library, scenario_config_sha256=SHA)
    b = resolve_scenario(dict(row), library, scenario_config_sha256=SHA)
    assert a == b


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"task_type": "juggle"}, "unknown scenario task_type"),
        ({"material_class": "glass"}, "unknown material_class"),
        ({"controller_style": "reckless"}, "unknown controller_style"),
        ({"target_object": "torus"}, "not allowed"),
        ({"u_friction": 1.5}, r"u_friction must lie in \[0, 1\]"),
        ({"u_density": "high"}, "u_density must be a finite number"),
        ({"variation_axis": "robot_model"}, "family keys without variation_family_id"),
    ],
)
def test_resolution_refuses_bad_rows(
    library: ScenarioLibrary, overrides: dict[str, ParamValue], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        resolve_scenario(_row(**overrides), library, scenario_config_sha256=SHA)


def test_resolution_refuses_a_missing_count(library: ScenarioLibrary) -> None:
    row = _row("cluttered_pick")
    del row["n_distractors"]
    with pytest.raises(ValueError, match="lacks 'n_distractors'"):
        resolve_scenario(row, library, scenario_config_sha256=SHA)


def test_stack_refuses_new_shapes(library: ScenarioLibrary) -> None:
    with pytest.raises(ValueError, match="not allowed for stack"):
        resolve_scenario(_row("stack", target_object="sphere"), library, scenario_config_sha256=SHA)


# ---------------------------------------------------------------------------------- hashes
def test_scenario_config_sha256_covers_library_and_spec(tmp_path: Path) -> None:
    lib = tmp_path / "library"
    lib.mkdir()
    for name in ("materials.yaml", "styles.yaml"):
        (lib / name).write_text((LIBRARY_DIR / name).read_text(encoding="utf-8"), "utf-8")
    spec = _write_spec(tmp_path, "stack")
    first = scenario_config_sha256(spec, lib)
    assert first == scenario_config_sha256(spec, lib)
    lib_sha = scenario_library_sha256(lib)
    (lib / "tasks.yaml").write_text("tasks: {}\n", encoding="utf-8")  # a new library file
    assert scenario_library_sha256(lib) != lib_sha
    second = scenario_config_sha256(spec, lib)
    assert second != first
    spec.write_text(spec.read_text(encoding="utf-8") + "# edit\n", encoding="utf-8")
    assert scenario_config_sha256(spec, lib) != second
    assert len(first) == 64


def test_custom_shape_volumes(library: ScenarioLibrary) -> None:
    custom = load_scenario_library(shape_volumes_m3={**NOMINAL_SHAPE_VOLUMES_M3, "box": 1e-4})
    row = _row(target_object="box")
    assert resolve_scenario(row, custom, scenario_config_sha256=SHA).object_mass_kg == (
        pytest.approx(
            resolve_scenario(row, library, scenario_config_sha256=SHA).density_kg_m3 * 1e-4
        )
    )


def test_mjx_backend_refuses_a_scenario_corpus() -> None:
    """ADR-0021 D-2: scenario corpora run on the reference backend only (G6-8 gate fix)."""
    from robosearch.sim._pass1.config import Pass1Config
    from robosearch.sim.corpus import load_corpus_config

    raw = load_corpus_config("bench-diverse-tiny").pass1.model_dump()
    raw["physics_backend"] = "mjx"
    with pytest.raises(ValueError, match="requires physics_backend mujoco"):
        Pass1Config.model_validate(raw)
