# ruff: noqa: RUF001  (kanji zero and U+2212 minus are the test input)
"""Numeric bounds, ranges, units, normalization (rules, no model)."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from robosearch.schemas.search import ParsedSearchPlan, RangeFilter
from robosearch.search._router.text import normalize_text, parse_kanji_number
from robosearch.search.query_router import QueryRouter

MASS = "params.object_mass_kg"
FRICTION = "params.surface_friction"


def _only(plan: ParsedSearchPlan) -> RangeFilter:
    assert len(plan.hard_filters) == 1, plan.hard_filters
    return plan.hard_filters[0]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("二", 2),
        ("十", 10),
        ("十五", 15),
        ("二十", 20),
        ("三百五十", 350),
        ("千五百", 1500),
        ("一万二千", 12000),
        ("二点五", 2.5),
        ("〇・三", 0.3),
        ("一二三", 123),
        ("万", 10000),
    ],
)
def test_kanji_numerals(text: str, value: float) -> None:
    assert parse_kanji_number(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "二点", "点三", "abc", "二" * 40])
def test_kanji_numerals_reject_garbage(text: str) -> None:
    assert parse_kanji_number(text) is None


def test_normalization_cases() -> None:
    assert normalize_text("ＳＮ比が２０ｄＢ 以上") == "sn比が20db 以上"
    assert normalize_text("1,500 g") == "1500 g"
    assert normalize_text("Pick-and-Place_task") == "pick and place task"
    assert normalize_text("0.2−0.5") == "0.2-0.5"  # U+2212 minus
    assert normalize_text("　a　 b ") == "a b"


@given(st.text(max_size=200))
def test_normalization_is_idempotent(text: str) -> None:
    once = normalize_text(text)
    assert normalize_text(once) == once


def test_unit_conversion_grams_to_kilograms(router: QueryRouter) -> None:
    assert _only(router.route("heavier than 500 g")).gte == pytest.approx(0.5)
    assert _only(router.route("質量が250グラム以下")).lte == pytest.approx(0.25)
    assert _only(router.route("mass under 2 lb")).lte == pytest.approx(2 * 0.45359237)


def test_strict_bounds_exclude_the_boundary_value(router: QueryRouter) -> None:
    below = _only(router.route("friction below 0.3"))
    assert below.lte is not None and below.lte < 0.3 and math.isclose(below.lte, 0.3)
    above = _only(router.route("friction above 0.3"))
    assert above.gte is not None and above.gte > 0.3 and math.isclose(above.gte, 0.3)
    inclusive = _only(router.route("friction at most 0.3"))
    assert inclusive.lte == 0.3


def test_ranges_in_both_languages_and_with_units(router: QueryRouter) -> None:
    for text in (
        "between 1 and 3 kg",
        "from 1 to 3 kg",
        "1-3 kg",
        "質量1〜3kg",
        "質量が1から3kgまで",
        "質量が1kgと3kgの間",
    ):
        f = _only(router.route(text))
        assert (f.field, f.gte, f.lte) == (MASS, 1.0, 3.0), text
    f = _only(router.route("mass between 500 g and 2 kg"))
    assert (f.gte, f.lte) == (0.5, 2.0)


def test_reversed_range_is_contradictory_and_dropped(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("mass between 5 and 1 kg")
    assert not plan.hard_filters
    assert "contradictory_range" in diag.codes()


def test_two_clauses_on_one_field_merge(router: QueryRouter) -> None:
    f = _only(router.route("friction at least 0.2 and at most 0.6"))
    assert (f.gte, f.lte) == (0.2, 0.6)
    f = _only(router.route("質量2kg以上5kg以下"))
    assert (f.gte, f.lte) == (2.0, 5.0)


def test_contradictory_clauses_are_dropped_with_a_note(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("friction above 0.8 and below 0.2")
    assert not plan.hard_filters
    assert "contradictory_range" in diag.codes()


def test_out_of_physical_range_is_dropped_with_a_note(router: QueryRouter) -> None:
    for text in ("friction above 50", "摩擦が-3以下", "stability above 150%", "mass over 5000 kg"):
        plan, diag = router.route_with_diagnostics(text)
        assert not plan.hard_filters and not plan.soft_boosts, text
        assert "out_of_physical_range" in diag.codes(), text


def test_unsatisfiable_strict_bounds_are_dropped(router: QueryRouter) -> None:
    _, diag = router.route_with_diagnostics("mass under 0 kg")
    assert "unsatisfiable_bound" in diag.codes()


def test_unit_mismatch_is_dropped(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("friction below 3 kg")
    assert not plan.hard_filters
    assert "unit_mismatch" in diag.codes()


def test_percent_only_for_ratio_quantities(router: QueryRouter) -> None:
    assert _only(router.route("stability at least 90%")).gte == pytest.approx(0.9)
    assert not router.route("friction at least 90%").hard_filters


def test_time_and_event_counts_are_not_measurements(router: QueryRouter) -> None:
    plan = router.route("force spike within 0.3 s")
    assert not plan.hard_filters
    # only the event rule's own force-spike boost (weight 0.5), never a 0.3 measurement
    assert [(b.filter.gte, b.weight) for b in plan.soft_boosts] == [(40.0, 0.5)]
    plan = router.route("force spike then slip within 2 events")
    assert not plan.hard_filters


def test_number_binds_to_the_nearest_unused_quantity(router: QueryRouter) -> None:
    plan = router.route("摩擦0.3以下で2kg以上")
    fields = {f.field: (f.gte, f.lte) for f in plan.hard_filters}
    assert fields == {FRICTION: (None, 0.3), MASS: (2.0, None)}
    plan = router.route("2 kg or more, friction below 0.3")
    assert {f.field for f in plan.hard_filters} == {MASS, FRICTION}


def test_value_statements_are_soft_boosts_and_exact_is_hard(router: QueryRouter) -> None:
    plan = router.route("friction 0.5")
    assert not plan.hard_filters
    (boost,) = plan.soft_boosts
    assert boost.filter.field == FRICTION
    assert boost.filter.gte == pytest.approx(0.45) and boost.filter.lte == pytest.approx(0.55)
    assert plan.ranking_profile.value == "sim_config_match"
    assert _only(router.route("friction exactly 0.5")).eq == 0.5


def _without_shape(plan: ParsedSearchPlan, entity: str) -> ParsedSearchPlan:
    """``plan`` minus the ADR-0021 D-11 shape filter on ``entity`` (asserted to be present)."""
    shape = RangeFilter(field="mjcf_entities", eq=entity)
    assert shape in plan.hard_filters, plan.hard_filters
    kept = tuple(f for f in plan.hard_filters if f != shape)
    return plan.model_copy(update={"hard_filters": kept})


def test_qualifiers_yield_to_explicit_numbers(router: QueryRouter) -> None:
    f = _only(_without_shape(router.route("heavy box with mass over 3 kg"), "object_box"))
    assert f.field == MASS and f.gte is not None and f.gte > 3.0
    f = _only(_without_shape(router.route("重い箱"), "object_box"))
    assert (f.field, f.gte) == (MASS, 0.65)  # calibrated band (test_router_calibration.py)


def test_negated_outcomes_flip_and_other_negations_are_dropped(router: QueryRouter) -> None:
    f = _only(router.route("episodes that were not successful"))
    assert (f.field, f.eq) == ("params.task_success", False)
    f = _only(router.route("without any failure"))
    assert (f.field, f.eq) == ("params.task_success", True)
    plan, diag = router.route_with_diagnostics("force spike but no slip")
    assert plan.event_query is not None and [t.value for t in plan.event_query.tokens] == [
        "FORCE_SPIKE_Z"
    ]
    assert "negated_mention" in diag.codes()


def test_contradictory_outcome_is_dropped(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("successful episodes that failed to grasp")
    assert not [f for f in plan.hard_filters if f.field == "params.task_success"]
    assert "contradictory_outcome" in diag.codes()
    plan, diag = router.route_with_diagnostics("成功したが落とした")
    assert not plan.hard_filters
    assert "contradictory_outcome" in diag.codes()


def test_multiple_enumerations_become_in_filters(router: QueryRouter) -> None:
    plan = router.route("slip or drop failures")
    by_field = {f.field: f for f in plan.hard_filters}
    assert by_field["params.failure_mode"].in_ == ("slip", "drop")
    assert plan.event_query is None  # two different events: no single event query
