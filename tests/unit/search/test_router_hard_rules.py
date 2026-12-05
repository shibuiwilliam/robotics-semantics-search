"""Rules added by P2-13r: units, spelled numbers, disjunctions, order words, negation, typos.

Each class of the router bake-off failures (decision D-023) has its own mechanism and its own
tests here; the end-to-end regression set is ``test_router_hard_set.py``. Precision cases (inputs
that must NOT change) are as important as the new capabilities: a wrong filter hides documents.
"""

from __future__ import annotations

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from robosearch.schemas.search import ParsedSearchPlan
from robosearch.search._router.config import (
    RouterConfig,
    RouterConfigError,
    load_router_config,
)
from robosearch.search._router.prep import TextPrep, damerau_levenshtein
from robosearch.search.query_router import QueryRouter, default_router

MASS = "params.object_mass_kg"
FRICTION = "params.surface_friction"
DIST = "params.disturbance_force_n"
FAIL = "params.failure_mode"
OK = "params.task_success"
CTRL = "params.ctrl_mode"
SLIP_V = "sensor_stats.peak_slip_velocity_mps"
STAB = "params.physics_stability_score"
ENTITIES = "mjcf_entities"


def _filters(plan: ParsedSearchPlan) -> dict[str, dict[str, object]]:
    return {f.field: f.model_dump(exclude_none=True, by_alias=True) for f in plan.hard_filters}


def _events(plan: ParsedSearchPlan) -> tuple[list[str], bool, int] | None:
    q = plan.event_query
    return None if q is None else ([t.value for t in q.tokens], q.ordered, q.max_gap)


def _bounds(plan: ParsedSearchPlan, field: str) -> tuple[float | None, float | None]:
    f = _filters(plan)[field]
    return (f.get("gte"), f.get("lte"))  # type: ignore[return-value]


def _is_safe_default(plan: ParsedSearchPlan) -> bool:
    return not plan.hard_filters and not plan.soft_boosts and plan.event_query is None


# ------------------------------------------------------------------------------ units / numbers
@pytest.mark.parametrize(
    ("text", "field", "gte", "lte"),
    [
        ("重さ半キロ以上", MASS, 0.5, None),
        ("slip velocity under 5 cm per second", SLIP_V, None, 0.05),
        ("滑り速度が毎秒5センチ未満", SLIP_V, None, 0.05),
        ("slip velocity at most 2 mm per second", SLIP_V, None, 0.002),
        ("slip velocity at most 0.5 meters per second", SLIP_V, None, 0.5),
        ("外乱力が10ニュートンを超えない", DIST, None, 10.0),
        ("disturbance not exceeding ten newtons", DIST, None, 10.0),
        ("安定性が9割以上", STAB, 0.9, None),
        ("stability of nine tenths or better", STAB, 0.9, None),
        ("mass no more than a kilogram", MASS, None, 1.0),
        ("payload between two and five kilograms", MASS, 2.0, 5.0),
        ("mass at least half a kilo", MASS, 0.5, None),
        ("mass of 300 grams or more", MASS, 0.3, None),
        ("摩擦係数は0.3を下回らない", FRICTION, 0.3, None),
        ("接触力が80Nを超えて", "sensor_stats.peak_contact_force_n", 80.0, None),
    ],
)
def test_unit_phrases(text: str, field: str, gte: float | None, lte: float | None) -> None:
    lo, hi = _bounds(default_router().route(text), field)
    for got, want in ((lo, gte), (hi, lte)):
        if want is None:
            assert got is None, (text, lo, hi)
        else:
            assert got == pytest.approx(want, rel=1e-6), (text, lo, hi)


@pytest.mark.parametrize(
    "text",
    [
        "one of the robots holds two cylinders",
        "second attempt of the first run",
        "find ten episodes",
        "episodes with eleven objects",
        "half of the episodes failed",
        "scenes where the arm moves smoothly in one second",
        "2秒以内に滑った",
        "within two seconds",
        "重さが半分になった",
        "3割くらいの確率で失敗する",
    ],
)
def test_spelled_numbers_without_a_unit_or_comparator_are_not_bounds(text: str) -> None:
    plan = default_router().route(text)
    # outcome filters and the ADR-0021 D-11 shape filter ("two cylinders") are not bounds
    allowed = (OK, FAIL, ENTITIES)
    assert not [f for f in plan.hard_filters if f.field not in allowed], plan.hard_filters
    assert not plan.soft_boosts


def test_scaled_values_are_free_of_float_noise() -> None:
    plan = default_router().route("安定性が9割以上 and mass 300 g or more")
    assert _bounds(plan, STAB) == (0.9, None)
    assert _bounds(plan, MASS) == (0.3, None)


# ----------------------------------------------------------------------------- disjunctions
@pytest.mark.parametrize(
    ("text", "values"),
    [
        ("質量が1kgか2kgのどちらか", (1.0, 2.0)),
        ("mass of 1 kg or 2 kg", (1.0, 2.0)),
        ("mass of 1 or 2 kg", (1.0, 2.0)),
        ("mass of 2 or 3 or 5 kg", (2.0, 3.0, 5.0)),
        ("friction 0.3 or 0.8", (0.3, 0.8)),
        ("質量が1kgまたは2kg", (1.0, 2.0)),
    ],
)
def test_numeric_disjunction_of_plain_values_is_an_in_filter(
    text: str, values: tuple[float, ...]
) -> None:
    plan = default_router().route(text)
    (flt,) = [f for f in plan.hard_filters if f.field in (MASS, FRICTION)]
    assert flt.in_ == values
    assert flt.gte is None and flt.lte is None


@pytest.mark.parametrize(
    "text",
    [
        "friction under 0.3 or over 0.8",
        "摩擦が0.3以下か0.8以上",
        "mass 1 kg or more or 2 kg or less",
        "mass at least 1 kg or 2 kg",
        "mass of 1 kg or 1 kg",  # one distinct value: an eq, never an in of one
    ],
)
def test_range_disjunctions_stay_inexpressible(text: str) -> None:
    plan = default_router().route(text)
    for f in plan.hard_filters:
        assert f.in_ is None or len(f.in_) > 1
    if "0.3" in text:
        assert FRICTION not in _filters(plan)


def test_a_disjunction_never_overrides_other_bounds() -> None:
    plan = default_router().route("mass of 1 kg or 5 kg and at least 2 kg")
    assert _filters(plan)[MASS] == {"field": MASS, "eq": 5.0}


@pytest.mark.parametrize(
    ("text", "modes"),
    [
        ("torque or velocity control", ("torque", "velocity")),
        ("position and impedance control", ("position", "impedance")),
        ("トルク制御か速度制御のどちらか", ("torque", "velocity")),
    ],
)
def test_control_mode_disjunction(text: str, modes: tuple[str, ...]) -> None:
    flt = _filters(default_router().route(text))[CTRL]
    assert sorted(flt["in"]) == sorted(modes)  # type: ignore[call-overload]


# ---------------------------------------------------------------------------------- negation
@pytest.mark.parametrize(
    "text",
    [
        "力覚スパイクはあるが滑りはない",
        "滑りが起きていないエピソード",
        "滑りは起きなかった",
        "滑りは出ていません",
        "滑りはありません",
        "a force spike but no slip",
    ],
)
def test_negated_events_add_no_failure_filter(text: str) -> None:
    plan = default_router().route(text)
    assert FAIL not in _filters(plan)
    assert OK not in _filters(plan)
    tokens = _events(plan)
    assert tokens is None or "TANGENTIAL_SLIP" not in tokens[0]


def test_negation_keeps_the_other_clause() -> None:
    plan = default_router().route("力覚スパイクはあるが滑りはない")
    assert _events(plan) == (["FORCE_SPIKE_Z"], True, 0)


@pytest.mark.parametrize("text", ["滑りが起きた", "滑りはあった", "滑りが出ていた"])
def test_the_particle_rule_does_not_negate_positive_sentences(text: str) -> None:
    plan = default_router().route(text)
    assert _filters(plan)[FAIL]["eq"] == "slip"


# ----------------------------------------------------------------------------- order words
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("力覚スパイクが先で、滑りはそのずっと後", (["FORCE_SPIKE_Z", "TANGENTIAL_SLIP"], True, 5)),
        ("落下の手前で滑りが起きていた", (["TANGENTIAL_SLIP", "OBJECT_DROP"], True, 2)),
        ("触れた途端に力が跳ね上がった", (["CONTACT_START", "FORCE_SPIKE_Z"], True, 2)),
        (
            "contact start, grasp acquired, and torque saturation in that order",
            (["CONTACT_START", "GRASP_ACQUIRED", "TORQUE_SATURATION"], True, 5),
        ),
        (
            "it touched the object for the first time and then immediately gripped it",
            (["CONTACT_START", "GRASP_ACQUIRED"], True, 2),
        ),
        (
            "grasp acquired, then slipped, and finally dropped",
            (["GRASP_ACQUIRED", "TANGENTIAL_SLIP", "OBJECT_DROP"], True, 5),
        ),
        (
            "衝突の前に力覚スパイクがあり、衝突のあとで把持を失った",
            (["FORCE_SPIKE_Z", "COLLISION_UNEXPECTED", "GRASP_LOSS"], True, 5),
        ),
    ],
)
def test_order_words(text: str, expected: tuple[list[str], bool, int]) -> None:
    assert _events(default_router().route(text)) == expected


def test_an_unordered_list_without_a_marker_stays_unordered() -> None:
    assert _events(
        default_router().route("contact start, grasp acquired and torque saturation")
    ) == (
        ["CONTACT_START", "GRASP_ACQUIRED", "TORQUE_SATURATION"],
        False,
        3,
    )


def test_mixed_directions_that_fix_one_order_become_ordered() -> None:
    # spike < slip (after), slip < drop (before), the repeated mentions are the same events
    plan = default_router().route("slip after force spike and slip before drop and force spike")
    assert _events(plan) == (["FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP"], True, 5)


def test_a_partial_order_stays_unordered() -> None:
    # spike < slip, but "and drop" says nothing about the drop: not one order, so unordered
    plan = default_router().route("force spike then slip and drop")
    assert _events(plan) == (["FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP"], False, 5)


def test_a_failure_word_already_in_the_event_chain_adds_no_failure_mode() -> None:
    plan = default_router().route(
        "衝突して失敗したUR5eの試行のうち、衝突の直前に力覚スパイクが出ているもの"
    )
    flt = _filters(plan)
    assert FAIL not in flt
    assert flt[OK]["eq"] is False
    assert _events(plan) == (["FORCE_SPIKE_Z", "COLLISION_UNEXPECTED"], True, 2)


def test_a_failure_word_outside_the_chain_still_filters() -> None:
    plan = default_router().route("timeout episodes: force spike then slip")
    assert _filters(plan)[FAIL]["eq"] == "timeout"


@pytest.mark.parametrize(
    ("text", "token"),
    [
        ("force spiked sideways along x", "FORCE_SPIKE_X"),
        ("force spike along the y axis", "FORCE_SPIKE_Y"),
        ("x方向に力が急上昇した", "FORCE_SPIKE_X"),
        ("force spike", "FORCE_SPIKE_Z"),
        ("force spiked in a box", "FORCE_SPIKE_Z"),
    ],
)
def test_axis_of_a_force_spike(text: str, token: str) -> None:
    events = _events(default_router().route(text))
    assert events is not None
    assert events[0] == [token]


def test_bare_grasp_is_an_event_only_inside_an_explicit_sequence() -> None:
    router = default_router()
    seq = router.route("まず把持、次に力覚スパイク、最後に滑り")
    assert _events(seq) == (["GRASP_ACQUIRED", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP"], True, 5)
    assert _events(router.route("grasp then slip")) == (
        ["GRASP_ACQUIRED", "TANGENTIAL_SLIP"],
        True,
        5,
    )
    for text in (
        "把持の様子がわかる映像",
        "箱を把持してから持ち上げる",
        "把持して、すぐに持ち上げた",
        "grasp and lift the box",
        "grasp",
    ):
        assert _events(router.route(text)) is None, text


# ------------------------------------------------------------------------------------ typos
@pytest.mark.parametrize(
    ("text", "repaired"),
    [
        ("mass abvoe 2 kg and frictoin under 0.4", "mass above 2 kg and friction under 0.4"),
        ("torqe saturaton in impedence control", "torque saturation in impedance control"),
        ("grasp aquired then grasp loss", "grasp acquired then grasp loss"),
        ("Frnaka pick and plcae", "franka pick and place"),
    ],
)
def test_typos_are_repaired(text: str, repaired: str) -> None:
    _, diag = default_router().route_with_diagnostics(text)
    assert diag.normalized_query == repaired
    assert "typo_repaired" in diag.codes()


@pytest.mark.parametrize(
    "text",
    [
        "the gripper is placed on a plane near the window",  # inflection / substitution
        "show me forced contact scenes with a wooden table",
        "torches and tortoise",
        "a clear video of a robot arm",
        "sliding doors and a plane surface",
        "the robot pushes forces through a hallway",
        "a gripper holding a heavily loaded payload",
        "what happened after the lifts",
        "red box on the table, blue cylinder beside it",
        "mass 2 kg and friction 0.3",
        "ur5e panda franka",
    ],
)
def test_ordinary_words_are_never_rewritten(text: str) -> None:
    _, diag = default_router().route_with_diagnostics(text)
    assert "typo_repaired" not in diag.codes(), diag.normalized_query


def test_short_words_and_numbers_are_never_repaired() -> None:
    _, diag = default_router().route_with_diagnostics("slpi 3.5e2 ur5f massx 2kg")
    assert "typo_repaired" not in diag.codes()


def test_typo_repair_can_be_switched_off() -> None:
    cfg = load_router_config()
    off = cfg.model_copy(update={"typos": cfg.typos.model_copy(update={"enabled": False})})
    _, diag = QueryRouter(off).route_with_diagnostics("frictoin under 0.4")
    assert "typo_repaired" not in diag.codes()


def test_a_tie_between_two_vocabulary_words_is_left_alone() -> None:
    cfg = load_router_config()
    prep = TextPrep(cfg, QueryRouter(cfg).glossary)
    prep._by_length = {9: ["abcdefgha", "abcdefghb"]}  # pyright: ignore[reportAttributeAccessIssue, reportPrivateUsage]
    assert prep._nearest("abcdefghc") is None  # pyright: ignore[reportPrivateUsage]
    assert prep._nearest("abcdefghaa") == "abcdefgha"  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    ("a", "b", "limit", "sub", "expected"),
    [
        ("torque", "torque", 2, 1, 0),
        ("torqe", "torque", 2, 1, 1),
        ("abvoe", "above", 2, 1, 1),  # adjacent swap
        ("plane", "place", 2, 1, 1),
        ("plane", "place", 2, 2, 2),  # substitution priced as two edits
        ("lossed", "loss", 1, 1, 2),  # above the limit: limit + 1
        ("", "ab", 5, 1, 2),
    ],
)
def test_damerau_levenshtein(a: str, b: str, limit: int, sub: int, expected: int) -> None:
    assert damerau_levenshtein(a, b, limit, sub) == min(expected, limit + 1)


@settings(max_examples=100, deadline=None)
@given(st.text(alphabet="abcdef", max_size=8), st.text(alphabet="abcdef", max_size=8))
def test_damerau_levenshtein_is_symmetric_and_bounded(a: str, b: str) -> None:
    d = damerau_levenshtein(a, b, 20)
    assert d == damerau_levenshtein(b, a, 20)
    assert d <= max(len(a), len(b))
    assert (d == 0) == (a == b)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.text(alphabet=st.characters(codec="utf-8"), max_size=200))
def test_text_prep_is_total_and_deterministic(text: str) -> None:
    router = QueryRouter()
    prep = TextPrep(router.config, router.glossary)
    first = prep.apply(text, [])
    assert first == prep.apply(text, [])


# ----------------------------------------------------------------------------- config checks
def test_new_config_fields_are_validated() -> None:
    raw = load_router_config().model_dump(mode="json", by_alias=True)
    raw["rewrites"] = [{"pattern": "(", "replace": "x"}]
    with pytest.raises(ValidationError):
        RouterConfig.model_validate(raw)
    raw = load_router_config().model_dump(mode="json", by_alias=True)
    raw["events"]["axis_refine"][0]["after"] = ["no named group"]
    with pytest.raises(ValidationError):
        RouterConfig.model_validate(raw)
    raw = load_router_config().model_dump(mode="json", by_alias=True)
    raw["typos"]["max_distance"] = 5
    with pytest.raises(ValidationError):
        RouterConfig.model_validate(raw)


def test_a_config_without_the_new_sections_still_loads() -> None:
    raw = load_router_config().model_dump(mode="json", by_alias=True)
    for key in ("rewrites", "number_words", "typos"):
        raw.pop(key)
    raw["ranges"].pop("or_joiners")
    raw["negation"].pop("post_particles")
    raw["negation"].pop("post_verbs")
    for key in ("order_markers", "axis_refine", "promotions"):
        raw["events"].pop(key)
    cfg = RouterConfig.model_validate(raw)
    assert not cfg.typos.enabled
    plan = QueryRouter(cfg).route("mass at least 2 kg")
    assert _bounds(plan, MASS) == (2.0, None)


def test_config_error_type_is_exported() -> None:
    assert issubclass(RouterConfigError, ValueError)


# --------------------------------------------------------------------- precision regressions
@pytest.mark.parametrize(
    "text",
    [
        "a clear video of a robot arm with three fingers",
        "scenes with a plane and a window",
        "two boxes on a table",
        "the second box and the third cup",
        "show me something interesting",
    ],
)
def test_structureless_queries_keep_the_safe_default_shape(text: str) -> None:
    plan = default_router().route(text)
    # spelled ordinals / counts add no structure; a shape word adds only its ADR-0021 D-11 filter
    shape = [f for f in plan.hard_filters if f.field == ENTITIES]
    assert all(f.eq == "object_box" for f in shape), shape
    assert _is_safe_default(plan.model_copy(update={"hard_filters": ()})), plan
    assert len(shape) == len(plan.hard_filters), plan


# ------------------------------------------------------------------- fuzz over the new rules
_FRAGMENTS = [
    "mass", "friction", "slip velocity", "stability", "disturbance", "ten", "half a", "nine tenths",
    "半", "割", "9", "0.3", "2", "100", "kg", "kilo", "g", "N", "cm per second", "毎秒5センチ",
    "or", "か", "または", "or better", "以上", "以下", "を超えない", "を下回らない", "を超えて",
    "force spike", "slip", "drop", "then", "finally", "in that order", "の順に", "が先で",
    "手前で", "途端に", "まず把持", "次に", "最後に", "x方向に", "along x", "ない",
    "は起きていない",
    "no", "not", "torque", "velocity", "control", "frictoin", "abvoe", "lossed", ",", "、", " ",
]  # fmt: skip


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.sampled_from(_FRAGMENTS), min_size=1, max_size=14))
def test_new_rules_keep_every_plan_valid_and_in_range(parts: list[str]) -> None:
    plan, diag = default_router().route_with_diagnostics(" ".join(parts))
    assert "internal_error" not in diag.codes()
    assert ParsedSearchPlan.model_validate(plan.model_dump(mode="json", by_alias=True)) == plan
    for f in plan.hard_filters:
        for bound in (f.gte, f.lte):
            assert bound is None or abs(bound) < 1e7
        if f.in_ is not None and f.field.startswith(("params.object", "params.surface")):
            assert len(f.in_) >= 2
            assert list(f.in_) == sorted(f.in_)  # type: ignore[type-var]
        if f.gte is not None and f.lte is not None:
            assert f.gte <= f.lte
