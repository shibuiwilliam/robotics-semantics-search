"""Unit conversion is exact (the nominal decimal literal), plus boundary and typo-rule tests.

``9 * 0.001`` is ``0.009000000000000001`` in binary floating point; a hard filter ``gte`` of that
value excludes a document whose mass is exactly ``0.009``. The router converts through exact
decimal arithmetic, so every converted bound must be ``==`` (never ``approx``) the literal.
"""

from __future__ import annotations

import math
from decimal import Decimal

import pytest

from robosearch.schemas.search import RangeFilter
from robosearch.search._router.lexicon import Mask
from robosearch.search._router.numeric import (
    NumericParser,
    _scale,  # pyright: ignore[reportPrivateUsage]
)
from robosearch.search.query_router import QueryRouter, RouterDiagnostics

MASS = "params.object_mass_kg"
SLIP = "sensor_stats.peak_slip_velocity_mps"
STABILITY = "params.physics_stability_score"


def _literal(n: str | int, exponent: int) -> float:
    """The float of the decimal literal ``n * 10**exponent`` (what a user would type)."""
    return float(Decimal(n).scaleb(exponent))


def _bound(router: QueryRouter, text: str) -> RangeFilter:
    plan = router.route(text)
    assert len(plan.hard_filters) == 1, (text, plan.hard_filters)
    return plan.hard_filters[0]


@pytest.mark.parametrize("n", range(1, 1000))
def test_scale_is_the_nominal_decimal_product(n: int) -> None:
    assert _scale(n, 0.001) == _literal(n, -3)  # g -> kg, mm/s -> m/s, ms -> s
    assert _scale(n, 0.01) == _literal(n, -2)  # cm/s, percent
    assert _scale(n, 0.000001) == _literal(n, -6)  # mg -> kg
    assert _scale(n, 0.1) == _literal(n, -1)  # wari
    assert _scale(n, 1000.0) == float(n * 1000)  # kN -> N
    assert _scale(n, 0.45359237) == float(Decimal(n) * Decimal("0.45359237"))  # lb -> kg
    assert _scale(n + 0.5, 0.001) == float(Decimal(f"{n}.5") / 1000)  # a fractional value


def test_scale_the_review_example_and_guards() -> None:
    assert 9 * 0.001 != 0.009  # the float trap itself
    assert _scale(9, 0.001) == 0.009
    assert _scale(float("inf"), 1.0) is None
    assert _scale(float("nan"), 1.0) is None
    assert _scale(1e308, 10.0) is None  # overflows to infinity


@pytest.mark.parametrize("n", range(1, 300))
def test_mass_units_are_exact_literals(router: QueryRouter, n: int) -> None:
    assert _bound(router, f"mass at least {n} g").gte == _literal(n, -3)
    assert _bound(router, f"mass at most {n} g").lte == _literal(n, -3)
    assert _bound(router, f"mass at least {n} kg").gte == float(n)
    assert _bound(router, f"mass at least {n} mg").gte == _literal(n, -6)
    assert _bound(router, f"mass at most {n}.5 g").lte == float(Decimal(f"{n}.5") / 1000)
    assert _bound(router, f"質量{n}g以上").gte == _literal(n, -3)
    assert _bound(router, f"mass exactly {n} g").eq == _literal(n, -3)


@pytest.mark.parametrize("n", range(1, 300))
def test_velocity_units_are_exact_literals(router: QueryRouter, n: int) -> None:
    assert _bound(router, f"slip velocity at least {n} mm/s").gte == _literal(n, -3)
    assert _bound(router, f"slip velocity at most {n} cm/s").lte == _literal(n, -2)
    assert _bound(router, f"slip velocity at least {n / 10} m/s").gte == _literal(n, -1)


@pytest.mark.parametrize("n", range(1, 100))
def test_ratio_units_are_exact_literals(router: QueryRouter, n: int) -> None:
    assert _bound(router, f"stability score at least {n}%").gte == _literal(n, -2)
    assert _bound(router, f"stability score at most {n} percent").lte == _literal(n, -2)


@pytest.mark.parametrize("n", range(1, 11))
def test_wari_is_exact(router: QueryRouter, n: int) -> None:
    assert _bound(router, f"安定性スコア{n}割以上").gte == _literal(n, -1)


@pytest.mark.parametrize("n", range(1, 300))
def test_strict_bounds_exclude_the_nominal_value_and_nothing_else(
    router: QueryRouter, n: int
) -> None:
    nominal = _literal(n, -3)
    assert _bound(router, f"mass over {n} g").gte == math.nextafter(nominal, math.inf)
    assert _bound(router, f"mass under {n} g").lte == math.nextafter(nominal, -math.inf)


def test_time_units_are_ignored_not_converted(router: QueryRouter) -> None:
    for text in ("within 300 ms", "300 ms", "within 0.3 s", "over 300 ms"):
        assert not router.route(f"force spike {text}").hard_filters, text


# ------------------------------------------------------------------ boundary behaviour (RV-2)
def _notes(router: QueryRouter, text: str) -> tuple[str, ...]:
    diag: RouterDiagnostics = router.route_with_diagnostics(text)[1]
    return diag.codes()


def test_strict_bound_at_the_physical_limit_is_unsatisfiable(router: QueryRouter) -> None:
    """j03: ``> valid_max`` has no document; ``>= valid_max`` still has."""
    assert not router.route("friction above 10").hard_filters
    assert "unsatisfiable_bound" in _notes(router, "friction above 10")
    assert not router.route("friction below 0").hard_filters
    assert "unsatisfiable_bound" in _notes(router, "friction below 0")
    assert _bound(router, "friction at least 10").gte == 10.0
    assert _bound(router, "friction at most 0").lte == 0.0
    assert not router.route("friction above 10.5").hard_filters  # outside the physical range
    assert "out_of_physical_range" in _notes(router, "friction above 10.5")


def test_degenerate_range_is_a_point_not_a_contradiction(router: QueryRouter) -> None:
    """j05: ``v1 == v2`` is valid (gte == lte); ``v1 > v2`` is contradictory."""
    point = _bound(router, "mass between 2 and 2 kg")
    assert (point.gte, point.lte) == (2.0, 2.0)
    assert "contradictory_range" not in _notes(router, "mass between 2 and 2 kg")
    assert not router.route("mass between 3 and 2 kg").hard_filters
    assert "contradictory_range" in _notes(router, "mass between 3 and 2 kg")


def test_single_value_in_collapses_to_eq(router: QueryRouter) -> None:
    """j12: ``2 kg or 2 kg`` is ``eq 2``, not a one-element ``in``."""
    flt = _bound(router, "mass 2 kg or 2 kg")
    assert flt.eq == 2.0 and flt.in_ is None
    assert _bound(router, "mass 1 kg or 2 kg").in_ == (1.0, 2.0)
    # the merge step would hide a one-element `in` at the plan level, so check the raw clause
    text = "2 kg or 2 kg"
    (clause,) = NumericParser(router.config).parse(text, (), Mask(len(text))).constraints
    assert clause.eq == 2.0 and clause.values is None


# --------------------------------------------------------------------------------- typo rules
def test_typo_repair_requires_the_same_first_letter(router: QueryRouter) -> None:
    """j22: ``xtorque`` is one edit from ``torque`` but starts with another letter."""
    assert not router.route("xtorque control").hard_filters
    assert "typo_repaired" not in _notes(router, "xtorque control")
    assert _bound(router, "torque control").field == "params.ctrl_mode"
    assert (
        _bound(router, "torqe control").field == "params.ctrl_mode"
    )  # same first letter, one letter missing


def test_long_words_tolerate_two_edits_short_words_one(router: QueryRouter) -> None:
    """j24: ``instability`` (11 letters) is repaired from two edits away; 'torquue' is not."""
    _, diag = router.route_with_diagnostics("insttabilitty of the grasp")
    assert diag.normalized_query == "instability of the grasp"
    assert "typo_repaired" in diag.codes()
    _, short = router.route_with_diagnostics("ttorqque control")  # two edits, 6-letter word
    assert "typo_repaired" not in short.codes()
