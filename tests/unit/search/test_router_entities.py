"""Object words -> ``mjcf_entities`` filters (ADR-0021 D-8, D-11; task P6-C2).

Shapes share one filter (several shape words give one ``in``), each environment part gets a
filter of its own (ANDed), a disjunction across those groups cannot be expressed and drops both,
negated mentions never filter, and the entity filters come after every other filter so a legacy
plan keeps its filter order.
"""

from __future__ import annotations

import pytest

from robosearch.schemas.search import ParsedSearchPlan, RangeFilter
from robosearch.search.query_router import QueryRouter

ENT = "mjcf_entities"


def _entities(plan: ParsedSearchPlan) -> list[RangeFilter]:
    return [f for f in plan.hard_filters if f.field == ENT]


def _eq(value: str) -> RangeFilter:
    return RangeFilter(field=ENT, eq=value)


def _in(*values: str) -> RangeFilter:
    return RangeFilter.model_validate({"field": ENT, "in": values})


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a box and a cylinder", [_in("object_box", "object_cylinder")]),
        ("a cube or a box", [_eq("object_box")]),  # both are object_box: one eq, no duplicate
        ("box, cylinder or capsule", [_in("object_box", "object_cylinder", "object_capsule")]),
        ("a sphere in a tote", [_eq("object_sphere"), _eq("bin")]),
        (
            "a capsule on a rack next to an obstacle",
            [
                _eq("object_capsule"),
                _eq("shelf_board"),
                _in("obstacle_1", "obstacle_2"),
            ],
        ),
        ("シリンダーと楕円球", [_in("object_cylinder", "object_ellipsoid")]),
    ],
)
def test_shape_and_environment_filters(
    router: QueryRouter, text: str, expected: list[RangeFilter]
) -> None:
    assert _entities(router.route(text)) == expected


@pytest.mark.parametrize("text", ["box or bin", "a shelf or a bin", "franka or a box"])
def test_a_disjunction_across_filter_groups_is_dropped(router: QueryRouter, text: str) -> None:
    plan, diag = router.route_with_diagnostics(text)
    assert not plan.hard_filters
    assert "or_dropped" in diag.codes()
    assert plan.lexical_query is not None  # the words stay lexical


@pytest.mark.parametrize(
    "text",
    ["not a sphere", "without obstacles", "球体ではない", "障害物なし", "no shelf placement"],
)
def test_negated_object_and_task_words_never_filter(router: QueryRouter, text: str) -> None:
    plan, diag = router.route_with_diagnostics(text)
    assert not plan.hard_filters
    assert "negated_mention" in diag.codes()


def test_entity_filters_come_after_every_other_filter(router: QueryRouter) -> None:
    plan = router.route("Franka dropped a heavy cylinder from the shelf with friction below 0.3")
    fields = [f.field for f in plan.hard_filters]
    first = fields.index(ENT)
    assert all(f == ENT for f in fields[first:])
    assert fields[:first] == [
        "params.surface_friction",
        "params.object_mass_kg",
        "params.robot_model",
        "params.failure_mode",
        "params.task_success",
    ]
    assert _entities(plan) == [_eq("object_cylinder"), _eq("shelf_board")]


def test_shape_words_stay_lexical_and_do_not_change_the_profile(router: QueryRouter) -> None:
    plan = router.route("red cylinder")
    assert plan.lexical_query is not None and set(plan.lexical_query.split()) == {"red", "cylinder"}
    assert plan.ranking_profile.value == "scene_discovery"
    assert [v.key.value for v in plan.vector_queries] == ["text_to_text_emb"]


@pytest.mark.parametrize(
    ("text", "task"),
    [
        ("pick from a cluttered table", "cluttered_pick"),
        ("place into a bin", "bin_place"),
        ("箱の中に入れる", "bin_place"),
        ("棚の上に置いた", "shelf_place"),
        ("stacked boxes", "stack"),
        ("押し滑らせ", "push_slide"),
    ],
)
def test_task_phrases_consume_the_part_word_inside_them(
    router: QueryRouter, text: str, task: str
) -> None:
    plan = router.route(text)
    assert RangeFilter(field="params.task_type", eq=task) in plan.hard_filters
    assert all(f.eq not in ("bin", "shelf_board") for f in _entities(plan))


@pytest.mark.parametrize("text", ["the stack collapsed", "積み上げが崩れた", "the box toppled"])
def test_topple_and_collapse_are_the_drop_failure(router: QueryRouter, text: str) -> None:
    plan = router.route(text)
    assert RangeFilter(field="params.failure_mode", eq="drop") in plan.hard_filters
    assert RangeFilter(field="params.task_success", eq=False) in plan.hard_filters


# ------------------------------------------------- push wording that is not the push task (P6-RV)
# "push" next to force / disturbance wording is the disturbance or the contact force, never the
# push_slide task: these queries must route exactly as before Phase 6 (plans captured from the
# pre-Phase-6 export of commit b635854, data/reports/p6/baseline/src-b635854). Fields: hard
# filters, event tokens, lexical_query, ranking profile, vector keys.
_PF = "sensor_stats.peak_contact_force_n"
_D = "params.disturbance_force_n"
_DROP = [
    RangeFilter(field="params.failure_mode", eq="drop"),
    RangeFilter(field="params.task_success", eq=False),
]
_SCENE = "scene_discovery"
_TEXT_VEC = ("text_to_text_emb",)
PRE_P6_PUSH_PLANS: dict[
    str, tuple[list[RangeFilter], tuple[str, ...] | None, str | None, str, tuple[str, ...]]
] = {
    "押す力が10N以上": ([RangeFilter(field=_PF, gte=10.0)], None, "押す 力", _SCENE, _TEXT_VEC),
    "押す力": ([], None, "押す 力", _SCENE, _TEXT_VEC),
    "押した力が20N以上": ([RangeFilter(field=_PF, gte=20.0)], None, "押す 力", _SCENE, _TEXT_VEC),
    "外乱で押して落とした": (
        _DROP,
        ("OBJECT_DROP",),
        "drop disturbance force 押す",
        _SCENE,
        _TEXT_VEC,
    ),
    "外乱で押した": ([], None, "disturbance force 押す", _SCENE, _TEXT_VEC),
    "外乱が押した": ([], None, "disturbance force 押す", _SCENE, _TEXT_VEC),
    "外力に押して": ([], None, "disturbance force 押す", _SCENE, _TEXT_VEC),
    "押す外乱": ([], None, "押す disturbance force", _SCENE, _TEXT_VEC),
    "push force above 10 N": (
        [RangeFilter(field=_D, gte=10.0)],
        None,
        None,
        "sim_config_match",
        (),
    ),
    "pushing force above 10 N": (
        [RangeFilter(field=_PF, gte=10.0)],
        None,
        "pushing",
        _SCENE,
        _TEXT_VEC,
    ),
    "push forces over 20 N": ([RangeFilter(field=_PF, gte=20.0)], None, "push", _SCENE, _TEXT_VEC),
    "pushing disturbance": ([], None, "pushing disturbance force", _SCENE, _TEXT_VEC),
    "push disturbance above 5 N": (
        [RangeFilter(field=_D, gte=5.0)],
        None,
        "push",
        _SCENE,
        _TEXT_VEC,
    ),
    "robot pushed by a disturbance": (
        [],
        None,
        "robot pushed disturbance force",
        _SCENE,
        _TEXT_VEC,
    ),
    "pushed by a disturbance": ([], None, "pushed disturbance force", _SCENE, _TEXT_VEC),
    "pushed by an external force": ([], None, "pushed disturbance force", _SCENE, _TEXT_VEC),
    "the arm was pushed by an external force": (
        [],
        None,
        "arm pushed disturbance force",
        _SCENE,
        _TEXT_VEC,
    ),
    "pushed by a perturbation": ([], None, "pushed disturbance force", _SCENE, _TEXT_VEC),
    "disturbance pushed the arm": ([], None, "disturbance force pushed arm", _SCENE, _TEXT_VEC),
    "external push": ([], None, "external push", _SCENE, _TEXT_VEC),
}


def _close_filters(got: list[RangeFilter], want: list[RangeFilter]) -> bool:
    if len(got) != len(want):
        return False
    for g, w in zip(got, want, strict=True):
        if (g.field, g.eq, g.in_) != (w.field, w.eq, w.in_):
            return False
        for a, b in ((g.gte, w.gte), (g.lte, w.lte)):
            if (a is None) != (b is None) or (
                a is not None and b is not None and abs(a - b) > 1e-9
            ):
                return False
    return True


@pytest.mark.parametrize("text", list(PRE_P6_PUSH_PLANS))
def test_push_force_and_disturbance_wording_routes_as_before_phase_6(
    router: QueryRouter, text: str
) -> None:
    hard, tokens, lexical, profile, vectors = PRE_P6_PUSH_PLANS[text]
    plan = router.route(text)
    assert _close_filters(list(plan.hard_filters), hard), plan.hard_filters
    got_tokens = (
        None if plan.event_query is None else tuple(t.value for t in plan.event_query.tokens)
    )
    assert got_tokens == tokens
    assert plan.lexical_query == lexical
    assert plan.ranking_profile.value == profile
    assert tuple(v.key.value for v in plan.vector_queries) == vectors


def test_a_pushing_disturbance_keeps_only_the_phase_6_shape_filter(router: QueryRouter) -> None:
    plan = router.route("a pushing disturbance knocked the box over")
    assert list(plan.hard_filters) == [_eq("object_box")]
    assert plan.lexical_query == "pushing disturbance force knocked box"


@pytest.mark.parametrize(
    "text",
    [
        "押して滑らせる",
        "Frankaで押して滑らせる",
        "押した物体が転倒した",
        "低摩擦のテーブルでFrankaが球体を押す",
        "push the box across the table",
        "push_slide",
        "push and slide",
        "Franka pushing a sphere on a low-friction table",
        "the robot pushed the box",
    ],
)
def test_real_push_task_wording_still_filters_push_slide(router: QueryRouter, text: str) -> None:
    plan = router.route(text)
    assert RangeFilter(field="params.task_type", eq="push_slide") in plan.hard_filters


# ------------------------------------------- compound words around shape / part / task surfaces
@pytest.mark.parametrize(
    "text",
    [
        "ball bearing",
        "ball bearings",
        "ボールベアリング",
        "ball screw",
        "ボールねじ",
        "ボールネジ",
        "ball joint",
        "ボールジョイント",
        "shelf life",
        "rack and pinion",
        "rack-and-pinion",
        "stack overflow",
    ],
)
def test_compound_words_never_filter(router: QueryRouter, text: str) -> None:
    plan = router.route(text)
    assert not plan.hard_filters, plan.hard_filters
    assert plan.lexical_query is not None


def test_a_compound_does_not_hide_a_real_shape_word_elsewhere(router: QueryRouter) -> None:
    plan = router.route("a ball near the ball bearing")
    assert _entities(plan) == [_eq("object_sphere")]
