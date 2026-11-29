"""Calibration guard: the router's qualitative bands must be satisfiable by the generated corpus.

Regression for the "0 hits" bug: ``heavy`` was a hard ``mass >= 1.5 kg`` filter while the default
domain-randomization spec samples ``object_mass_kg`` in ``[0.05, 1.5]``, so the corpus maximum is
just under 1.5 kg and "a heavy box" matched nothing. The bands are checked here ANALYTICALLY
against ``configs/sim/dr/default.yaml`` (no lake needed), so a future DR change cannot silently
re-create the bug.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from robosearch.search._router.config import QualifierSpec, RouterConfig, load_router_config
from robosearch.search.query_router import QueryRouter

REPO = Path(__file__).resolve().parents[3]
DR_PATH = REPO / "configs" / "sim" / "dr" / "default.yaml"

# each hard band must match a meaningful share of the generated corpus (not 0, not everything)
MIN_FRACTION = 0.10
MAX_FRACTION = 0.40
HEAVY_MIN_FRACTION = 0.15


def _dr_params() -> dict[str, dict[str, Any]]:
    raw = cast("dict[str, Any]", yaml.safe_load(DR_PATH.read_text()))
    return cast("dict[str, dict[str, Any]]", raw["params"])


def _cdf(spec: dict[str, Any], x: float) -> float:
    """P(X <= x) of a ``continuous`` DR parameter (uniform or log-uniform)."""
    low, high = float(spec["low"]), float(spec["high"])
    if x <= low:
        return 0.0
    if x >= high:
        return 1.0
    if spec.get("scale", "linear") == "log":
        return math.log(x / low) / math.log(high / low)
    return (x - low) / (high - low)


def _fraction(qspec: QualifierSpec, spec: dict[str, Any]) -> float:
    """Probability mass of ``[gte, lte]`` under the DR distribution."""
    lo = _cdf(spec, qspec.gte) if qspec.gte is not None else 0.0
    hi = _cdf(spec, qspec.lte) if qspec.lte is not None else 1.0
    return hi - lo


def _dr_spec_for(cfg: RouterConfig, qspec: QualifierSpec) -> dict[str, Any] | None:
    """The DR parameter driving the qualifier's field, or None (outcome / derived quantity)."""
    field = cfg.quantities[qspec.quantity].field
    name = field.removeprefix("params.") if field.startswith("params.") else None
    params = _dr_params()
    if name is None or name not in params or params[name].get("kind") != "continuous":
        return None
    return params[name]


@pytest.fixture(scope="module")
def cfg() -> RouterConfig:
    return load_router_config()


def test_dr_spec_has_the_parameters_the_bands_rely_on() -> None:
    params = _dr_params()
    assert params["object_mass_kg"]["scale"] == "log"
    assert {"object_mass_kg", "surface_friction"} <= set(params)


def test_hard_qualifier_thresholds_lie_inside_the_dr_range(cfg: RouterConfig) -> None:
    checked = 0
    for name, qspec in cfg.qualifiers.items():
        spec = _dr_spec_for(cfg, qspec)
        if spec is None:
            continue
        low, high = float(spec["low"]), float(spec["high"])
        for bound in (qspec.gte, qspec.lte):
            if bound is not None:
                assert low < bound < high, (
                    f"qualifier {name!r}: threshold {bound} outside the DR range ({low}, {high})"
                )
        checked += 1
    assert checked >= 4  # heavy, light, low_friction, high_friction


def test_every_hard_band_matches_a_meaningful_share_of_the_dr_distribution(
    cfg: RouterConfig,
) -> None:
    for name, qspec in cfg.qualifiers.items():
        spec = _dr_spec_for(cfg, qspec)
        if spec is None:
            continue
        frac = _fraction(qspec, spec)
        assert MIN_FRACTION <= frac <= MAX_FRACTION, (
            f"qualifier {name!r} matches {frac:.1%} of the DR distribution "
            f"(want {MIN_FRACTION:.0%}-{MAX_FRACTION:.0%})"
        )


def test_heavy_band_is_non_trivial_under_the_log_uniform_mass_spec(cfg: RouterConfig) -> None:
    heavy = cfg.qualifiers["heavy"]
    assert heavy.gte is not None and heavy.lte is None and heavy.mode == "hard"
    spec = _dr_params()["object_mass_kg"]
    assert float(spec["high"]) > heavy.gte  # the 1.5 kg bug: threshold == DR maximum
    assert _fraction(heavy, spec) >= HEAVY_MIN_FRACTION
    # the generator's heaviest object (the DR maximum) must satisfy the band
    assert float(spec["high"]) >= heavy.gte


def test_qualifiers_on_quantities_outside_the_dr_spec_are_soft(cfg: RouterConfig) -> None:
    """Outcome-derived quantities (stability) cannot be checked against DR, so never hard."""
    for name, qspec in cfg.qualifiers.items():
        if _dr_spec_for(cfg, qspec) is None:
            assert qspec.mode == "soft", f"qualifier {name!r} is hard but not DR-checkable"


def test_quantity_hints_agree_with_the_qualifier_bands(cfg: RouterConfig) -> None:
    """A hint word is only added for bounds at least as strict as the matching qualifier."""
    by_text = {h.text: h for q in cfg.quantities.values() for h in q.hints}
    assert by_text["heavy"].threshold == cfg.qualifiers["heavy"].gte
    assert by_text["light"].threshold == cfg.qualifiers["light"].lte
    assert by_text["low friction"].threshold == cfg.qualifiers["low_friction"].lte
    assert by_text["high friction"].threshold == cfg.qualifiers["high_friction"].gte


@pytest.mark.parametrize("query", ["Franka dropped a heavy box after a force spike", "重い箱"])
def test_heavy_filter_is_satisfiable_by_the_generator_maximum(
    router: QueryRouter, cfg: RouterConfig, query: str
) -> None:
    plan = router.route(query)
    (mass,) = [f for f in plan.hard_filters if f.field == "params.object_mass_kg"]
    top = float(_dr_params()["object_mass_kg"]["high"])
    assert mass.gte is not None and mass.gte < top


def test_band_source_is_reported_in_the_diagnostics(router: QueryRouter) -> None:
    plan, diag = router.route_with_diagnostics("Franka dropped a heavy box")
    assert any(f.field == "params.object_mass_kg" for f in plan.hard_filters)
    bands = [n for n in diag.notes if n.code == "qualifier_band"]
    assert [n.detail for n in bands] == ["band:heavy=params.object_mass_kg>=0.65 (hard)"]


def test_explicit_number_replaces_the_band_and_no_band_note(router: QueryRouter) -> None:
    _, diag = router.route_with_diagnostics("heavy box with mass over 3 kg")
    assert "qualifier_band" not in diag.codes()
