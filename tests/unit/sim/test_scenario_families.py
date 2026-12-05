"""Scenario corpus planning and variation families (ADR-0021 D-6, D-7; P6-A1)."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim.episode_ids import episode_id_for
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.sim.sampler import ParamValue, load_sampler_spec, sample
from robosearch.sim.scenario import (
    FAMILY_KEYS,
    FAMILY_TAG,
    SCENARIO_DIR,
    SCENARIO_SHAPES,
    SCENARIO_TAG,
    SCENARIO_TASK_TYPES,
    PlannedEpisode,
    entry_seed,
    family_id,
    load_scenario_context,
    plan_scenario_episodes,
)

ROBOTS = ("franka_panda", "ur5e_2f85")


def _spec(task_type: str) -> str:
    return f"configs/sim/scenarios/{task_type}.yaml"


def _tiny(**overrides: Any) -> dict[str, Any]:
    """The bench-diverse-tiny recipe of ADR-0021 D-7 (30 episodes)."""
    data: dict[str, Any] = {
        "robot_models": list(ROBOTS),
        "scenario_mix": [{"spec": _spec(t), "n_episodes": 2} for t in SCENARIO_TASK_TYPES],
        "families": [
            {"kind": "twin", "scenario": "pick_and_place", "n_bases": 1},
            {
                "kind": "sweep",
                "scenario": "push_slide",
                "axis": "surface_friction",
                "values": [0.3, 0.7, 1.2],
                "n_bases": 1,
            },
            {
                "kind": "sweep",
                "scenario": "lift_and_hold_with_disturbance",
                "axis": "object_mass_kg",
                "values": [0.08, 0.3, 1.0],
                "n_bases": 1,
            },
            {
                "kind": "sweep",
                "scenario": "pick_and_place",
                "axis": "target_object",
                "values": list(SCENARIO_SHAPES),
                "n_bases": 1,
            },
            {
                "kind": "sweep",
                "scenario": "stack",
                "axis": "controller_style",
                "values": ["cautious", "nominal", "aggressive"],
                "n_bases": 1,
            },
        ],
        "n_episodes": 30,
        "run_seed": 6101,
    }
    data.update(overrides)
    return data


def _cfg(**overrides: Any) -> Pass1Config:
    return Pass1Config.model_validate(_tiny(**overrides))


@pytest.fixture(scope="module")
def tiny_plan() -> list[PlannedEpisode]:
    return plan_scenario_episodes(_cfg())


# --------------------------------------------------------------------------- config syntax
def test_legacy_fields_default_to_none() -> None:
    cfg = Pass1Config()
    assert cfg.scenario_mix is None and cfg.families is None
    assert not cfg.is_scenario_corpus


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"task_types": ["pick_and_place"]}, "task_types must be unset"),
        ({"dr_spec": "configs/sim/dr/mjx_franka_box.yaml"}, "dr_spec must be the default"),
        ({"n_episodes": 31}, "n_episodes=31 but scenario_mix \\+ families total 30"),
        (
            {"robot_models": ["franka_panda"], "n_episodes": 29},
            "a twin family needs at least two robot_models",
        ),
        (
            {
                "families": [
                    {
                        "kind": "sweep",
                        "scenario": "stack",
                        "axis": "robot_model",
                        "values": list(ROBOTS),
                        "n_bases": 1,
                    }
                ]
            },
            "axis",
        ),
        (
            {
                "families": [
                    {
                        "kind": "sweep",
                        "scenario": "stack",
                        "axis": "surface_friction",
                        "values": [0.3],
                        "n_bases": 1,
                    }
                ]
            },
            "at least 2",
        ),
        (
            {
                "families": [
                    {
                        "kind": "sweep",
                        "scenario": "stack",
                        "axis": "surface_friction",
                        "values": [0.3, 0.3],
                        "n_bases": 1,
                    }
                ]
            },
            "unique",
        ),
        (
            {
                "families": [
                    {
                        "kind": "sweep",
                        "scenario": "stack",
                        "axis": "n_distractors",
                        "values": [2.0, 3.0],
                        "n_bases": 1,
                    }
                ]
            },
            "must be integers",
        ),
        (
            {
                "families": [
                    {
                        "kind": "sweep",
                        "scenario": "stack",
                        "axis": "target_object",
                        "values": [1, 2],
                        "n_bases": 1,
                    }
                ]
            },
            "must be strings",
        ),
        ({"families": [{"kind": "twin", "scenario": "juggle", "n_bases": 1}]}, "scenario"),
        (
            {"families": [{"kind": "twin", "scenario": "stack", "n_bases": 1, "axis": "x"}]},
            "Extra inputs",
        ),
    ],
)
def test_invalid_scenario_configs_are_refused(overrides: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        _cfg(**overrides)


def test_families_require_scenario_mix() -> None:
    with pytest.raises(ValidationError, match="families require scenario_mix"):
        Pass1Config.model_validate(
            {"families": [{"kind": "twin", "scenario": "stack", "n_bases": 1}], "n_episodes": 2}
        )


def test_integer_sweep_values_on_real_axes_become_floats() -> None:
    cfg = _cfg(
        families=[
            {
                "kind": "sweep",
                "scenario": "push_slide",
                "axis": "surface_friction",
                "values": [1, 1.2],
                "n_bases": 1,
            }
        ],
        n_episodes=16,
    )
    assert cfg.families is not None
    values = cfg.families[0].model_dump()["values"]
    assert values == (1.0, 1.2) and isinstance(values[0], float)


@pytest.mark.parametrize(
    ("family", "reason"),
    [
        (
            {
                "kind": "sweep",
                "scenario": "push_slide",
                "axis": "surface_friction",
                "values": [0.1, 0.7],
            },
            "outside the library span",
        ),
        (
            {
                "kind": "sweep",
                "scenario": "push_slide",
                "axis": "object_mass_kg",
                "values": [0.08, 5.0],
            },
            "outside the library span",
        ),
        (
            {
                "kind": "sweep",
                "scenario": "stack",
                "axis": "target_object",
                "values": ["box", "sphere"],
            },
            "not in configs/sim/scenarios/stack.yaml choices",
        ),
        (
            {"kind": "sweep", "scenario": "stack", "axis": "n_distractors", "values": [2, 3]},
            "not declared",
        ),
        (
            {
                "kind": "sweep",
                "scenario": "cluttered_pick",
                "axis": "n_distractors",
                "values": [1, 2],
            },
            "outside 2..5",
        ),
        (
            {
                "kind": "sweep",
                "scenario": "pick_and_place",
                "axis": "disturbance_force_n",
                "values": [0.0, 20.0],
            },
            "outside",
        ),
        (
            {
                "kind": "sweep",
                "scenario": "stack",
                "axis": "controller_style",
                "values": ["nominal", "reckless"],
            },
            "not in",
        ),
    ],
)
def test_sweep_values_are_validated_against_the_spec(family: dict[str, Any], reason: str) -> None:
    cfg = _cfg(families=[{**family, "n_bases": 1}], n_episodes=14 + len(family["values"]))
    with pytest.raises(ValueError, match=reason):
        load_scenario_context(cfg)


def test_two_specs_for_one_task_type_are_refused(tmp_path: Path) -> None:
    other = tmp_path / "stack_copy.yaml"
    other.write_text((SCENARIO_DIR / "stack.yaml").read_text(encoding="utf-8"), "utf-8")
    cfg = _cfg(
        scenario_mix=[
            {"spec": _spec("stack"), "n_episodes": 1},
            {"spec": str(other), "n_episodes": 1},
        ],
        families=[],
        n_episodes=2,
    )
    with pytest.raises(ValueError, match="two scenario specs for task_type 'stack'"):
        load_scenario_context(cfg)


def test_twin_without_robot_models_counts_from_the_spec() -> None:
    cfg = _cfg(robot_models=None, n_episodes=31)  # structurally deferred
    with pytest.raises(ValueError, match="n_episodes=31 but scenario_mix \\+ families total 30"):
        load_scenario_context(cfg)
    assert len(plan_scenario_episodes(_cfg(robot_models=None))) == 30


# ---------------------------------------------------------------------------- the plan
def test_plan_is_deterministic_and_matches_episode_jobs(tiny_plan: list[PlannedEpisode]) -> None:
    again = plan_scenario_episodes(_cfg())
    assert again == tiny_plan
    jobs = episode_jobs(_cfg())
    assert [(j.index, j.episode_id, j.seed, j.params) for j in jobs] == [
        (p.index, p.episode_id, p.seed, p.params) for p in tiny_plan
    ]


def test_plan_differs_per_run_seed(tiny_plan: list[PlannedEpisode]) -> None:
    other = plan_scenario_episodes(_cfg(run_seed=6102))
    assert [p.params for p in other] != [p.params for p in tiny_plan]


def test_global_order_ids_and_counts(tiny_plan: list[PlannedEpisode]) -> None:
    assert len(tiny_plan) == 30
    assert [p.index for p in tiny_plan] == list(range(30))
    assert [p.episode_id for p in tiny_plan] == [
        episode_id_for(6101, i, _cfg().effective_episode_epoch_ms) for i in range(30)
    ]
    mix_tasks = [p.params["task_type"] for p in tiny_plan[:14]]
    assert mix_tasks == [t for t in SCENARIO_TASK_TYPES for _ in range(2)]
    assert not any(k in p.params for p in tiny_plan[:14] for k in FAMILY_KEYS)
    assert all(set(FAMILY_KEYS) <= set(p.params) for p in tiny_plan[14:])
    tasks = Counter(str(p.params["task_type"]) for p in tiny_plan)
    assert set(tasks) == set(SCENARIO_TASK_TYPES)


def test_mix_entry_samples_use_their_own_stream() -> None:
    plan = plan_scenario_episodes(_cfg())
    spec = load_sampler_spec(SCENARIO_DIR / "bin_place.yaml")
    params: dict[str, Any] = dict(spec.params)
    params["robot_model"] = {"kind": "categorical", "choices": list(ROBOTS)}
    expected = sample(
        type(spec).model_validate({"params": params, "description": spec.description}),
        2,
        entry_seed(6101, SCENARIO_TAG, 3),
    )
    got = plan[6:8]  # mix entry 3 = bin_place
    assert [(p.seed, p.params) for p in got] == [(s.episode_seed, s.params) for s in expected]


def test_adding_an_entry_never_changes_other_entries() -> None:
    base = plan_scenario_episodes(_cfg())
    mix: list[dict[str, Any]] = [
        *_tiny()["scenario_mix"],
        {"spec": _spec("stack"), "n_episodes": 3},
    ]
    fams: list[dict[str, Any]] = [
        *_tiny()["families"],
        {"kind": "twin", "scenario": "push_slide", "n_bases": 2},
    ]
    grown = plan_scenario_episodes(_cfg(scenario_mix=mix, families=fams, n_episodes=37))
    strip = [(p.seed, p.params) for p in base]
    assert [(p.seed, p.params) for p in grown[:14]] == strip[:14]
    assert [(p.seed, p.params) for p in grown[17:33]] == strip[14:]


def test_mix_entries_are_prefix_stable() -> None:
    mix = [{"spec": _spec("push_slide"), "n_episodes": 5}]
    small = plan_scenario_episodes(_cfg(scenario_mix=mix, families=[], n_episodes=5))
    mix8 = [{"spec": _spec("push_slide"), "n_episodes": 8}]
    big = plan_scenario_episodes(_cfg(scenario_mix=mix8, families=[], n_episodes=8))
    assert [p.params for p in big[:5]] == [p.params for p in small]


def _families(plan: list[PlannedEpisode]) -> dict[str, list[PlannedEpisode]]:
    out: dict[str, list[PlannedEpisode]] = {}
    for p in plan:
        fid = p.params.get("variation_family_id")
        if fid is not None:
            out.setdefault(str(fid), []).append(p)
    return out


def test_family_ids_axes_and_member_indices(tiny_plan: list[PlannedEpisode]) -> None:
    fams = _families(tiny_plan)
    assert sorted(fams) == [f"vf6101-{e:02d}-0000" for e in range(5)]
    assert family_id(6001, 3, 17) == "vf6001-03-0017"
    assert re.fullmatch(r"vf\d+-\d{2}-\d{4}", family_id(1, 0, 0))
    axes = {fid: {m.params["variation_axis"] for m in ms} for fid, ms in fams.items()}
    assert axes == {
        "vf6101-00-0000": {"robot_model"},
        "vf6101-01-0000": {"surface_friction"},
        "vf6101-02-0000": {"object_mass_kg"},
        "vf6101-03-0000": {"target_object"},
        "vf6101-04-0000": {"controller_style"},
    }
    for members in fams.values():
        assert [m.params["variation_member"] for m in members] == list(range(len(members)))
    twin = fams["vf6101-00-0000"]
    assert [m.params["robot_model"] for m in twin] == list(ROBOTS)
    shapes = fams["vf6101-03-0000"]
    assert [m.params["target_object"] for m in shapes] == list(SCENARIO_SHAPES)


def _strip(params: dict[str, ParamValue], axis: str) -> dict[str, ParamValue]:
    return {k: v for k, v in params.items() if k not in FAMILY_KEYS and k != axis}


def test_members_differ_only_on_the_axis(tiny_plan: list[PlannedEpisode]) -> None:
    for members in _families(tiny_plan).values():
        axis = str(members[0].params["variation_axis"])
        first = _strip(members[0].params, axis)
        assert all(_strip(m.params, axis) == first for m in members)
        assert len({m.seed for m in members}) == 1  # the base's episode seed
        values = [m.params[axis] for m in members]
        assert len(set(values)) == len(values)
        assert len({m.episode_id for m in members}) == len(members)


def test_member_rows_equal_the_base_sample() -> None:
    cfg = _cfg()
    plan = plan_scenario_episodes(cfg)
    ctx = load_scenario_context(cfg)
    spec = ctx.spec_for("push_slide")
    params: dict[str, Any] = dict(spec.sampler.params)
    params["robot_model"] = {"kind": "categorical", "choices": list(ROBOTS)}
    sampler = type(spec.sampler).model_validate({"params": params})
    base = sample(sampler, 1, entry_seed(6101, FAMILY_TAG, 1))[0]
    members = _families(plan)["vf6101-01-0000"]
    for m, value in zip(members, (0.3, 0.7, 1.2), strict=True):
        assert m.seed == base.episode_seed
        assert m.params == {
            **base.params,
            "surface_friction": value,
            "variation_family_id": "vf6101-01-0000",
            "variation_axis": "surface_friction",
            "variation_member": m.params["variation_member"],
        }
        assert "surface_friction" not in base.params  # added, not replaced


def test_resolved_members_follow_the_member_rule(tiny_plan: list[PlannedEpisode]) -> None:
    ctx = load_scenario_context(_cfg())
    fams = _families(tiny_plan)

    friction = [ctx.resolve(m.params) for m in fams["vf6101-01-0000"]]
    assert [r.surface_friction for r in friction] == [0.3, 0.7, 1.2]
    assert len({r.object_mass_kg for r in friction}) == 1
    assert len({r.controller_style for r in friction}) == 1

    mass = [ctx.resolve(m.params) for m in fams["vf6101-02-0000"]]
    assert [r.object_mass_kg for r in mass] == [0.08, 0.3, 1.0]
    assert len({r.surface_friction for r in mass}) == 1

    style = [ctx.resolve(m.params) for m in fams["vf6101-04-0000"]]
    assert [r.controller_style for r in style] == ["cautious", "nominal", "aggressive"]
    assert len({(r.surface_friction, r.object_mass_kg) for r in style}) == 1
    speeds = [float(r.params["approach_speed_mps"]) for r in style]
    assert speeds[0] < speeds[1] < speeds[2]  # same u, disjoint ascending ranges

    for r in (*friction, *mass, *style):
        cp = r.controller_params()
        assert cp["variation_family_id"] == r.variation_family_id
        assert cp["variation_axis"] == r.variation_axis
        assert cp["variation_member"] == r.variation_member
        assert cp["scenario_config_sha256"] == ctx.config_sha256[r.task_type]


def test_every_planned_row_resolves(tiny_plan: list[PlannedEpisode]) -> None:
    ctx = load_scenario_context(_cfg())
    for p in tiny_plan:
        r = ctx.resolve(p.params)
        assert r.task_type == p.params["task_type"]
        assert not set(r.params) & FAMILY_KEYS


# ------------------------------------------------------------------------------- identity
def test_scenario_identity_names_mix_families_and_library() -> None:
    cfg = _cfg()
    ident = cfg.identity()
    assert ident == _cfg().identity()
    mix = ident["scenario_mix"]
    assert isinstance(mix, list) and len(mix) == 7
    first = mix[0]
    assert isinstance(first, dict)
    assert first["spec"] == _spec("pick_and_place") and first["n_episodes"] == 2
    assert isinstance(first["spec_sha256"], str) and len(first["spec_sha256"]) == 64
    fams = ident["families"]
    assert isinstance(fams, list) and len(fams) == 5
    assert isinstance(ident["scenario_library_sha256"], str)
    assert _cfg(run_seed=6102).identity() != ident
    changed = _cfg(
        families=[
            *_tiny()["families"][:4],
            {
                "kind": "sweep",
                "scenario": "stack",
                "axis": "controller_style",
                "values": ["aggressive", "nominal", "cautious"],
                "n_bases": 1,
            },
        ]
    )
    assert changed.identity() != ident
    assert cfg.selected_robot_models() == ROBOTS


def test_bench_diverse_totals_of_d7() -> None:
    """The bench-diverse recipe of D-7 is structurally valid (6,000 episodes, 1,120 members)."""
    mix_counts = {
        "pick_and_place": 640,
        "lift_and_hold_with_disturbance": 640,
        "cluttered_pick": 800,
        "bin_place": 700,
        "shelf_place": 700,
        "stack": 700,
        "push_slide": 700,
    }
    friction = [0.2, 0.35, 0.5, 0.7, 0.9, 1.2, 1.5]
    mass = [0.05, 0.08, 0.2, 0.4, 0.7, 1.0, 1.5]
    styles = ["cautious", "nominal", "aggressive"]
    fams: list[dict[str, Any]] = [
        *(
            {"kind": "twin", "scenario": s, "n_bases": n}
            for s, n in (
                ("pick_and_place", 60),
                ("cluttered_pick", 40),
                ("push_slide", 40),
                ("stack", 30),
            )
        ),
        *(
            {
                "kind": "sweep",
                "scenario": s,
                "axis": "surface_friction",
                "values": friction,
                "n_bases": n,
            }
            for s, n in (("push_slide", 20), ("pick_and_place", 15))
        ),
        *(
            {"kind": "sweep", "scenario": s, "axis": "object_mass_kg", "values": mass, "n_bases": n}
            for s, n in (("lift_and_hold_with_disturbance", 20), ("shelf_place", 10))
        ),
        *(
            {
                "kind": "sweep",
                "scenario": s,
                "axis": "target_object",
                "values": list(SCENARIO_SHAPES),
                "n_bases": n,
            }
            for s, n in (("pick_and_place", 20), ("bin_place", 15))
        ),
        *(
            {
                "kind": "sweep",
                "scenario": s,
                "axis": "controller_style",
                "values": styles,
                "n_bases": n,
            }
            for s, n in (("stack", 25), ("cluttered_pick", 25))
        ),
    ]
    cfg = _cfg(
        scenario_mix=[{"spec": _spec(t), "n_episodes": n} for t, n in mix_counts.items()],
        families=fams,
        n_episodes=6000,
        run_seed=6001,
    )
    ctx = load_scenario_context(cfg)
    assert set(ctx.specs) == set(SCENARIO_TASK_TYPES)
