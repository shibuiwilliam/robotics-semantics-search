"""Use-case presets, result shaping and variation contracts (ADR-0021 D-9, D-10)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    FRICTION_BIN_EDGES,
    MASS_BIN_EDGES_KG,
    OBJECT_ENTITY_PREFIX,
    OutcomeRelation,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    UseCaseExample,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
    object_entity,
    value_bin,
)

pytestmark = pytest.mark.unit

A = VariationAxis


# ----------------------------------------------------------------------------- vocabulary
def test_axis_and_outcome_vocabulary_is_frozen() -> None:
    assert [a.value for a in VariationAxis] == [
        "robot_model",
        "task_type",
        "object",
        "task_success",
        "friction_bin",
        "mass_bin",
    ]
    assert VariationAxis.object_entity.value == "object"
    assert VariationAxis("object") is VariationAxis.object_entity
    assert [o.value for o in OutcomeRelation] == ["same", "opposite", "any"]


# ----------------------------------------------------------------------------- bins
def test_bin_edges_equal_the_router_qualifiers() -> None:
    assert FRICTION_BIN_EDGES == (0.5, 1.0)
    assert MASS_BIN_EDGES_KG == (0.1, 0.65)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, 0),
        (0.2, 0),
        (math.nextafter(0.5, -math.inf), 0),
        (0.5, 1),  # an edge belongs to the upper bin: [lower, upper)
        (0.7, 1),
        (math.nextafter(1.0, -math.inf), 1),
        (1.0, 2),
        (1.5, 2),
        (math.inf, 2),
        (-0.1, 0),
    ],
)
def test_friction_bins(value: float, expected: int) -> None:
    assert value_bin(value, FRICTION_BIN_EDGES) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.05, 0), (0.08, 0), (0.1, 1), (0.3, 1), (0.64, 1), (0.65, 2), (1.0, 2), (1.5, 2)],
)
def test_mass_bins(value: float, expected: int) -> None:
    assert value_bin(value, MASS_BIN_EDGES_KG) == expected


def test_value_bin_guards() -> None:
    with pytest.raises(ValueError, match="non-NaN"):
        value_bin(math.nan, FRICTION_BIN_EDGES)
    for bad in ((1.0, 0.5), (0.5, 0.5), (0.5, math.inf), (math.nan, 1.0)):
        with pytest.raises(ValueError, match="strictly increasing"):
            value_bin(0.3, bad)
    assert value_bin(3.0, ()) == 0  # no edges: a single bin
    assert value_bin(0.3, [0.2]) == 1  # any sequence


# ----------------------------------------------------------------------------- object entity
def test_object_entity() -> None:
    assert OBJECT_ENTITY_PREFIX == "object_"
    assert object_entity(("object_box", "table_top")) == "object_box"
    assert object_entity(["table_top", "bin", "object_sphere"]) == "object_sphere"
    assert object_entity(("object_capsule", "object_box")) == "object_capsule"  # first wins
    assert object_entity(("table_top", "bin")) is None
    assert object_entity(()) is None
    assert object_entity(("Object_box", "objectbox")) is None  # exact, case-sensitive prefix


# ----------------------------------------------------------------------------- variation request
def test_variation_request_default_is_empty() -> None:
    v = VariationRequest()
    assert (v.keep, v.vary, v.outcome) == ((), (), OutcomeRelation.any)
    assert v.effective_keep == () and v.effective_vary == ()


def test_variation_request_valid_and_roundtrip() -> None:
    v = VariationRequest.model_validate(
        {"keep": ["robot_model", "task_type", "object"], "vary": ["friction_bin"]}
    )
    assert v.keep == (A.robot_model, A.task_type, A.object_entity)
    assert v.vary == (A.friction_bin,)
    assert VariationRequest.model_validate_json(v.model_dump_json()) == v
    assert '"object"' in v.model_dump_json()


def test_variation_request_outcome_maps_to_task_success() -> None:
    same = VariationRequest(keep=(A.robot_model,), outcome=OutcomeRelation.same)
    assert same.effective_keep == (A.robot_model, A.task_success)
    assert same.effective_vary == ()
    opposite = VariationRequest(vary=(A.object_entity,), outcome=OutcomeRelation.opposite)
    assert opposite.effective_keep == ()
    assert opposite.effective_vary == (A.object_entity, A.task_success)
    # task_success may be named directly when outcome is any
    direct = VariationRequest(vary=(A.task_success,))
    assert direct.effective_vary == (A.task_success,)


@pytest.mark.parametrize(
    "payload",
    [
        {"keep": ["robot_model", "robot_model"]},
        {"vary": ["mass_bin", "mass_bin"]},
        {"keep": ["robot_model"], "vary": ["robot_model"]},
        {"keep": ["task_success"], "outcome": "same"},
        {"vary": ["task_success"], "outcome": "same"},
        {"keep": ["task_success"], "outcome": "opposite"},
        {"vary": ["task_success"], "outcome": "opposite"},
        {"keep": ["nope"]},
        {"keep": ["object_entity"]},  # the wire name is "object"
        {"outcome": "different"},
        {"keep": [], "extra": 1},
    ],
)
def test_variation_request_rejections(payload: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        VariationRequest.model_validate(payload)


# ----------------------------------------------------------------------------- result shaping
def test_result_shaping() -> None:
    default = ResultShaping()
    assert default.max_per_episode is None and default.exclude_same_episode is False
    s = ResultShaping(max_per_episode=2, exclude_same_episode=True)
    assert ResultShaping.model_validate_json(s.model_dump_json()) == s
    for bad in ({"max_per_episode": 0}, {"max_per_episode": 1001}, {"x": 1}):
        with pytest.raises(ValidationError):
            ResultShaping.model_validate(bad)


# ----------------------------------------------------------------------------- presets
_EXAMPLES: list[dict[str, str]] = [
    {"en": "failed shelf placements", "ja": "棚への配置に失敗したケース"},
    {"en": "collisions on a cluttered table", "ja": "散らかったテーブルでの衝突"},
]


def _preset(**patch: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "qa_failure_triage",
        "description": "QA: triage failures by cause, one segment per episode",
        "example_queries": _EXAMPLES,
    }
    return base | patch


def test_minimal_preset_sets_nothing() -> None:
    p = UseCasePreset.model_validate(_preset())
    assert p.ranking_profile is None
    assert p.default_filters == ()
    assert (p.top_k, p.mmr_lambda, p.max_per_episode, p.exclude_same_episode) == (
        None,
        None,
        None,
        None,
    )
    assert (p.keep, p.vary, p.outcome) == ((), (), None)
    assert p.example_queries == tuple(UseCaseExample.model_validate(e) for e in _EXAMPLES)


def test_full_preset_roundtrip() -> None:
    p = UseCasePreset.model_validate(
        _preset(
            name="device_recall",
            ranking_profile="sim_config_match",
            default_filters=[
                {"field": "params.task_success", "eq": False},
                {"field": "mjcf_entities", "eq": "object_box"},
                {"field": "mjcf_entities", "in": ["bin", "shelf_board"]},
            ],
            top_k=10,
            mmr_lambda=0.6,
            max_per_episode=1,
            exclude_same_episode=True,
            keep=["robot_model", "task_type"],
            vary=["object"],
            outcome="opposite",
        )
    )
    assert p.ranking_profile is RankingProfile.sim_config_match
    assert p.default_filters[0] == RangeFilter(field="params.task_success", eq=False)
    assert p.keep == (A.robot_model, A.task_type) and p.vary == (A.object_entity,)
    assert p.outcome is OutcomeRelation.opposite
    assert UseCasePreset.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize(
    "patch",
    [
        {"name": "QA"},
        {"name": "qa-failure"},
        {"name": ""},
        {"description": ""},
        {"ranking_profile": "nope"},
        {"default_filters": [{"field": "nope", "eq": 1}]},
        {"default_filters": [{"field": "mjcf_entities", "gte": 1.0}]},
        {
            "default_filters": [
                {"field": "params.task_success", "eq": False},
                {"field": "params.task_success", "eq": True},
            ]
        },
        {"top_k": 0},
        {"top_k": 201},
        {"mmr_lambda": -0.1},
        {"mmr_lambda": 1.1},
        {"mmr_lambda": float("nan")},
        {"max_per_episode": 0},
        {"keep": ["robot_model"], "vary": ["robot_model"]},
        {"keep": ["task_type", "task_type"]},
        {"keep": ["task_success"], "outcome": "same"},
        {"vary": ["task_success"], "outcome": "opposite"},
        {"outcome": "nope"},
        {"example_queries": []},
        {"example_queries": _EXAMPLES[:1]},
        {"example_queries": [{"en": "x"}, {"en": "y", "ja": "z"}]},
        {"example_queries": [{"en": "", "ja": "a"}, {"en": "b", "ja": "c"}]},
        {"unknown_key": 1},
    ],
)
def test_preset_rejections(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        UseCasePreset.model_validate(_preset(**patch))


def test_preset_example_queries_are_required() -> None:
    data = _preset()
    del data["example_queries"]
    with pytest.raises(ValidationError):
        UseCasePreset.model_validate(data)


def test_preset_outcome_none_counts_as_any() -> None:
    p = UseCasePreset.model_validate(_preset(keep=["task_success"]))
    assert p.outcome is None and p.keep == (A.task_success,)


def test_the_six_adr_presets_validate() -> None:
    """The preset table of ADR-0021 D-10 is expressible (the YAMLs are written by P6-C3)."""
    rows: list[dict[str, Any]] = [
        _preset(
            default_filters=[{"field": "params.task_success", "eq": False}],
            top_k=20,
            max_per_episode=1,
            exclude_same_episode=True,
        ),
        _preset(
            name="controller_debug",
            ranking_profile="sensor_anomaly_debug",
            top_k=20,
            max_per_episode=2,
            exclude_same_episode=True,
        ),
        _preset(
            name="dataset_curation",
            ranking_profile="training_data_mining",
            top_k=50,
            max_per_episode=1,
            exclude_same_episode=True,
        ),
        _preset(
            name="sim_to_real_match",
            ranking_profile="sim_config_match",
            top_k=20,
            max_per_episode=1,
            exclude_same_episode=True,
        ),
        _preset(
            name="scene_browse",
            ranking_profile="scene_discovery",
            top_k=20,
            max_per_episode=1,
            exclude_same_episode=False,
        ),
        _preset(
            name="device_recall",
            ranking_profile="sim_config_match",
            top_k=10,
            max_per_episode=1,
            exclude_same_episode=True,
            keep=["robot_model", "task_type"],
        ),
    ]
    names = [UseCasePreset.model_validate(r).name for r in rows]
    assert len(set(names)) == 6


# ----------------------------------------------------------------------------- shared P6 fixtures
def test_p6_corpus_is_valid_and_covers_the_vocabulary() -> None:
    from tests.p6_fixtures import (
        ENVIRONMENT_PARTS,
        OBJECT_ENTITIES,
        ROBOT_MODELS,
        TABLE_ENTITY,
        TASK_TYPES,
        p6_corpus,
        p6_episodes,
    )

    docs = p6_corpus()
    assert p6_corpus() is docs  # cached, deterministic
    ids = [d.segment_id for d in docs]
    assert len(ids) == len(set(ids))
    assert len({e.number for e in p6_episodes()}) == len(p6_episodes())
    entities = {e for d in docs for e in d.mjcf_entities}
    assert set(OBJECT_ENTITIES) | {TABLE_ENTITY} | set(ENVIRONMENT_PARTS) <= entities
    assert {d.params.task_type for d in docs} == set(TASK_TYPES)
    assert {d.params.robot_model for d in docs} == set(ROBOT_MODELS)
    for task in TASK_TYPES:
        outcomes = {d.params.task_success for d in docs if d.params.task_type == task}
        assert outcomes == {True, False}, task
    assert {value_bin(d.params.surface_friction, FRICTION_BIN_EDGES) for d in docs} == {0, 1, 2}
    assert {value_bin(d.params.object_mass_kg, MASS_BIN_EDGES_KG) for d in docs} == {0, 1, 2}
    for d in docs:
        obj = object_entity(d.mjcf_entities)
        assert obj in OBJECT_ENTITIES and d.mjcf_entities[0] == obj
        assert [e for e in d.mjcf_entities if e.startswith(OBJECT_ENTITY_PREFIX)] == [obj]
        assert len(d.vectors.text_emb) == 16 and len(d.vectors.motion_sensor_emb_canonical) == 8
        assert (d.vectors.video_emb_wrist is None) == (d.uris.video_wrist_uri is None)
    assert any(d.vectors.video_emb_wrist is not None for d in docs)
    assert any(d.vectors.video_emb_wrist is None for d in docs)


def test_p6_twins_differ_only_in_robot_model() -> None:
    from tests.p6_fixtures import episode_segments, p6_episodes

    twins = [e for e in p6_episodes() if "twin" in e.tags]
    assert len(twins) == 2
    a, b = (episode_segments(e)[0] for e in twins)
    pa, pb = a.params.model_dump(), b.params.model_dump()
    assert pa.pop("robot_model") != pb.pop("robot_model")
    assert pa == pb and a.mjcf_entities == b.mjcf_entities


def test_p6_list_filter_oracle_and_confusables() -> None:
    from tests.p6_fixtures import confusable_segments, list_filter_matches

    box = RangeFilter(field="mjcf_entities", eq="object_box")
    any_obstacle = RangeFilter.model_validate(
        {"field": "mjcf_entities", "in": ["obstacle_1", "obstacle_2"]}
    )
    assert list_filter_matches(("object_box", "table_top"), box)
    assert not list_filter_matches(("object_cylinder", "table_top"), box)
    assert list_filter_matches(("object_box", "obstacle_2"), any_obstacle)
    assert not list_filter_matches(("object_box",), any_obstacle)
    confusables = confusable_segments()
    assert len(confusables) == 2
    assert not any(list_filter_matches(d.mjcf_entities, box) for d in confusables)
    with pytest.raises(ValueError, match="not a list field"):
        list_filter_matches(("x",), RangeFilter(field="params.task_type", eq="stack"))


def test_p6_builders_guard_impossible_scenes() -> None:
    from tests.p6_fixtures import P6Episode, entities_for, make_p6_segment, p6_episode_id

    assert entities_for("bin_place", "sphere") == ("object_sphere", "table_top", "bin")
    assert entities_for("stack", "box", n_stack_base=2)[-2:] == ("stack_base_1", "stack_base_2")
    bad: list[tuple[str, str, dict[str, int]]] = [
        ("fly", "box", {}),
        ("pick_and_place", "torus", {}),
        ("stack", "sphere", {"n_stack_base": 1}),
        ("stack", "box", {}),
        ("pick_and_place", "box", {"n_obstacles": 1}),
        ("cluttered_pick", "box", {"n_distractors": 6}),
    ]
    for task, shape, counts in bad:
        with pytest.raises(ValueError):
            entities_for(task, shape, **counts)
    with pytest.raises(ValueError):
        p6_episode_id(-1)
    failed = make_p6_segment(
        P6Episode(number=7, task_type="stack", n_stack_base=1, task_success=False)
    )
    assert failed.params.failure_mode.value == "drop"
    overridden = make_p6_segment(P6Episode(number=7), 2, overrides={"params.task_type": "x"})
    assert overridden.params.task_type == "x" and overridden.start_sec == 1.0
