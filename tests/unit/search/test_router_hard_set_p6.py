"""Phase 6 router hard set (``configs/search/hard_queries_p6.yaml``; ADR-0021 D-11, task P6-C2).

60 queries (30 EN, 30 JA) over the Phase 6 vocabulary, written before the router code. Every query
must match its expectation exactly: the hard filters as a multiset (numbers with the bake-off
tolerance), the event tokens, ``ordered`` and ``max_gap``, and the expected English words among the
lexical terms. A changed expectation is an erratum in the file's ``errata`` block, never a silent
edit. The ``additions`` block (24 queries, task P6-RV: push-force / disturbance wording and compound
words) is appended after the review and scored the same way; the original 60 stay untouched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from robosearch.schemas.search import (
    ALL_FILTERABLE_FIELDS,
    FilterKind,
    ParsedSearchPlan,
    RangeFilter,
)
from robosearch.search.query_router import QueryRouter

P6_PATH = Path(__file__).resolve().parents[3] / "configs" / "search" / "hard_queries_p6.yaml"

ALIASES = {
    "F": "params.surface_friction",
    "M": "params.object_mass_kg",
    "G": "params.gravity_mps2",
    "D": "params.disturbance_force_n",
    "ST": "params.physics_stability_score",
    "PF": "sensor_stats.peak_contact_force_n",
    "SV": "sensor_stats.peak_slip_velocity_mps",
    "ROBOT": "params.robot_model",
    "TASK": "params.task_type",
    "CTRL": "params.ctrl_mode",
    "OK": "params.task_success",
    "FAIL": "params.failure_mode",
    "ENT": "mjcf_entities",
}
SHAPES = ("box", "cylinder", "sphere", "capsule", "ellipsoid")


@dataclass(frozen=True)
class Key:
    """A filter reduced to a comparable value (numbers rounded to the bake-off tolerance)."""

    field: str
    lo: float | None
    hi: float | None
    values: frozenset[str | bool | float]


def _key(field: str, gte: Any, lte: Any, eq: Any, in_: Any) -> Key:
    if ALL_FILTERABLE_FIELDS.get(field) is FilterKind.numeric and eq is None and in_ is None:
        return Key(
            field,
            None if gte is None else float(gte),
            None if lte is None else float(lte),
            frozenset(),
        )
    values: list[Any] = list(in_) if in_ is not None else [eq]
    return Key(field, None, None, frozenset(values))


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=1e-3, abs_tol=1e-6)


def _same(a: Key, b: Key) -> bool:
    return a.field == b.field and _close(a.lo, b.lo) and _close(a.hi, b.hi) and a.values == b.values


@dataclass(frozen=True)
class P6Query:
    id: str
    lang: str
    cat: str
    text: str
    hard: tuple[Key, ...]
    ev: tuple[tuple[str, ...], bool, int] | None
    lex: tuple[str, ...]


def _document() -> dict[str, Any]:
    return cast("dict[str, Any]", yaml.safe_load(P6_PATH.read_text(encoding="utf-8")))


def _expected_key(raw: dict[str, Any]) -> Key:
    name = str(raw["f"])
    field = ALIASES.get(name, name)
    return _key(field, raw.get("gte"), raw.get("lte"), raw.get("eq"), raw.get("in"))


def load_p6(blocks: tuple[str, ...] = ("queries", "additions")) -> list[P6Query]:
    """The scored queries: the D-11 set (``queries``) and the P6-RV review ``additions``."""
    doc = _document()
    raw: list[dict[str, Any]] = []
    for block in blocks:
        raw.extend(cast("list[dict[str, Any]]", doc.get(block) or []))
    out: list[P6Query] = []
    for q in raw:
        hard = tuple(_expected_key(d) for d in q["hard"])
        ev_raw = q["ev"]
        ev = (
            None
            if ev_raw is None
            else (tuple(ev_raw["t"]), bool(ev_raw["ordered"]), int(ev_raw["gap"]))
        )
        out.append(P6Query(q["id"], q["lang"], q["cat"], q["text"], hard, ev, tuple(q["lex"])))
    return out


def _filter_key(f: RangeFilter) -> Key:
    return _key(f.field, f.gte, f.lte, f.eq, f.in_)


def mismatches(q: P6Query, plan: ParsedSearchPlan) -> list[str]:
    """Human-readable differences between ``plan`` and the expectation (empty = exact match)."""
    problems: list[str] = []
    rest = [_filter_key(f) for f in plan.hard_filters]
    missed: list[Key] = []
    for exp in q.hard:
        hit = next((k for k in rest if _same(k, exp)), None)
        if hit is None:
            missed.append(exp)
        else:
            rest.remove(hit)
    if missed or rest:
        problems.append(f"hard filters: missing {missed}, unexpected {rest}")
    eq = plan.event_query
    got = None if eq is None else (tuple(t.value for t in eq.tokens), eq.ordered, eq.max_gap)
    if got != q.ev:
        problems.append(f"event_query: expected {q.ev}, got {got}")
    words = set((plan.lexical_query or "").split())
    lost = [w for w in q.lex if w not in words]
    if lost:
        problems.append(f"lexical: missing {lost} in {plan.lexical_query!r}")
    return problems


# ---------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def p6_router() -> QueryRouter:
    return QueryRouter()


# ------------------------------------------------------------------------------- file checks
def test_the_set_has_30_en_and_30_ja_unique_queries() -> None:
    queries = load_p6(("queries",))
    assert len(queries) == 60
    assert len({q.id for q in queries}) == 60
    assert len({q.text for q in queries}) == 60
    assert sum(q.lang == "en" for q in queries) == 30
    assert sum(q.lang == "ja" for q in queries) == 30


def test_review_additions_are_appended_with_new_unique_ids() -> None:
    original = load_p6(("queries",))
    added = load_p6(("additions",))
    assert len(added) == 24
    assert all(q.id.startswith(("p6-en-r", "p6-ja-r")) for q in added)
    everything = original + added
    assert len({q.id for q in everything}) == len(everything)
    assert len({q.text for q in everything}) == len(everything)
    assert sum(q.lang == "en" for q in added) == sum(q.lang == "ja" for q in added) == 12


def test_the_set_covers_every_d11_class() -> None:
    queries = load_p6(("queries",))
    cats = {q.cat for q in queries}
    assert {
        "shape",
        "environment",
        "task",
        "topple",
        "material",
        "style",
        "negation",
        "confusable",
        "numeric",
    } <= cats
    # G6-2: the 20 shape templates are part of the set, each with its object filter
    texts = {q.text: q for q in queries}
    for shape in SHAPES:
        for text in (f"pick up a {shape}", f"the {shape} slipped"):
            assert (
                Key("mjcf_entities", None, None, frozenset({f"object_{shape}"})) in texts[text].hard
            )
    for ja in ("箱", "円柱", "球体", "カプセル", "楕円体"):
        assert f"{ja}をつかむ" in texts
        assert f"{ja}が滑った" in texts


def test_errata_name_only_real_queries() -> None:
    errata = cast("dict[str, str]", _document().get("errata") or {})
    ids = {q.id for q in load_p6()}
    assert set(errata) <= ids
    assert all(str(reason).strip() for reason in errata.values())


# --------------------------------------------------------------------------------- per query
@pytest.mark.parametrize("query", [pytest.param(q, id=q.id) for q in load_p6()])
def test_p6_query_exact(query: P6Query, p6_router: QueryRouter) -> None:
    plan = p6_router.route(query.text)
    problems = mismatches(query, plan)
    assert not problems, f"{query.id} {query.text!r}: " + "; ".join(problems)


def test_all_sixty_pass_per_language(p6_router: QueryRouter) -> None:
    queries = load_p6(("queries",))
    passed = {
        lang: sum(not mismatches(q, p6_router.route(q.text)) for q in queries if q.lang == lang)
        for lang in ("en", "ja")
    }
    assert passed == {"en": 30, "ja": 30}


def test_all_review_additions_pass_per_language(p6_router: QueryRouter) -> None:
    queries = load_p6(("additions",))
    passed = {
        lang: sum(not mismatches(q, p6_router.route(q.text)) for q in queries if q.lang == lang)
        for lang in ("en", "ja")
    }
    assert passed == {"en": 12, "ja": 12}
