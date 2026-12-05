"""Gold query set loader and comparison (``configs/search/gold_queries.yaml``).

The gold file is data authored from the spec; this module only reads it and compares a routed
plan against the expectation. It never imports the router.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from robosearch.schemas.search import ParsedSearchPlan, RangeFilter

GOLD_PATH = Path(__file__).resolve().parents[3] / "configs" / "search" / "gold_queries.yaml"
Subset = Literal["numeric", "event", "enum", "lexical", "mixed", "invalid"]
REL_TOL = 1e-9


class ExpectedFilter(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    field: str
    gte: float | None = None
    lte: float | None = None
    eq: float | str | bool | None = None
    in_: list[str] | None = Field(default=None, alias="in")


class ExpectedEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tokens: list[str]
    ordered: bool
    max_gap: int


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hard_filters: list[ExpectedFilter] | None = None
    soft_boosts: list[ExpectedFilter] | None = None
    event_query: ExpectedEvent | None = None
    profile: str | None = None
    safe_default: bool | None = None
    lexical_contains: list[str] | None = None
    vector_keys: list[str] | None = None


class GoldQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    lang: Literal["ja", "en", "none"]
    subset: Subset
    text: str
    expect: Expect


class GoldFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    queries: list[GoldQuery]


def load_gold(path: Path = GOLD_PATH) -> list[GoldQuery]:
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    return GoldFile.model_validate(raw).queries


def _close(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-12)


def _filter_matches(actual: RangeFilter, expected: ExpectedFilter) -> bool:
    if actual.field != expected.field:
        return False
    if not (_close(actual.gte, expected.gte) and _close(actual.lte, expected.lte)):
        return False
    if type(expected.eq) is float:
        if not (isinstance(actual.eq, (int, float)) and _close(float(actual.eq), expected.eq)):
            return False
    elif actual.eq != expected.eq:
        return False
    actual_in = None if actual.in_ is None else sorted(str(v) for v in actual.in_)
    expected_in = None if expected.in_ is None else sorted(expected.in_)
    return actual_in == expected_in


def _filters_match(actual: list[RangeFilter], expected: list[ExpectedFilter]) -> bool:
    if len(actual) != len(expected):
        return False
    remaining = list(actual)
    for exp in expected:
        hit = next((a for a in remaining if _filter_matches(a, exp)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True


@dataclass(frozen=True)
class Verdict:
    query: GoldQuery
    ok: bool
    failures: tuple[str, ...]


def check(
    query: GoldQuery, plan: ParsedSearchPlan, *, safe_default: bool, aspects: set[str] | None = None
) -> Verdict:
    """Compare ``plan`` with the expectation; ``aspects`` restricts which keys are checked."""
    exp = query.expect
    failures: list[str] = []

    def wanted(name: str) -> bool:
        return aspects is None or name in aspects

    hard = list(plan.hard_filters)
    if (
        exp.hard_filters is not None
        and wanted("hard_filters")
        and not _filters_match(hard, exp.hard_filters)
    ):
        failures.append(f"hard_filters: got {[f.model_dump(exclude_none=True) for f in hard]}")
    soft = [b.filter for b in plan.soft_boosts]
    if (
        exp.soft_boosts is not None
        and wanted("soft_boosts")
        and not _filters_match(soft, exp.soft_boosts)
    ):
        failures.append(f"soft_boosts: got {[f.model_dump(exclude_none=True) for f in soft]}")
    if wanted("event_query") and "event_query" in exp.model_fields_set:
        got = plan.event_query
        if exp.event_query is None:
            if got is not None:
                failures.append(f"event_query: expected none, got {got}")
        elif got is None:
            failures.append("event_query: missing")
        elif (
            [t.value for t in got.tokens] != exp.event_query.tokens
            or got.ordered != exp.event_query.ordered
            or got.max_gap != exp.event_query.max_gap
        ):
            failures.append(f"event_query: got {got.model_dump(mode='json')}")
    if exp.profile is not None and wanted("profile") and plan.ranking_profile.value != exp.profile:
        failures.append(f"profile: got {plan.ranking_profile.value}")
    if exp.safe_default is not None and wanted("safe_default") and safe_default != exp.safe_default:
        failures.append(f"safe_default: got {safe_default}")
    if exp.lexical_contains is not None and wanted("lexical"):
        words = set((plan.lexical_query or "").split())
        missing = [w for w in exp.lexical_contains if w not in words]
        if missing:
            failures.append(f"lexical: missing {missing} in {plan.lexical_query!r}")
    if exp.vector_keys is not None and wanted("vector_keys"):
        keys = sorted(v.key.value for v in plan.vector_queries)
        if keys != sorted(exp.vector_keys):
            failures.append(f"vector_keys: got {keys}")
    return Verdict(query, not failures, tuple(failures))


# ------------------------------------------------- ADR-0021 D-11: the mechanical shape rule (F8)
# The frozen router expectations (gold set, hard set, fixture plans) predate the `mjcf_entities`
# filter. D-11 fixes ONE documented rule for them: a query that names a shape gets that shape's
# `mjcf_entities` filter added to its frozen expectation (one filter: `eq` for one entity, `in` for
# several); nothing else of the expectation changes, the frozen files are not edited.
#
# The rule is applied from this explicit table; `shape_entities` below re-derives it from the text
# with a surface scan written independently of the router (D-11 shape table), and
# `test_query_router_gold.py` checks that the two agree over every frozen query.
P6_SHAPE_RULE: dict[str, tuple[str, ...]] = {
    # gold_queries.yaml (10 of 145)
    "l-ja-01": ("object_cylinder",),
    "l-ja-02": ("object_cylinder",),
    "l-ja-04": ("object_box",),
    "l-en-01": ("object_cylinder",),
    "l-en-02": ("object_cylinder",),
    "l-en-04": ("object_box",),
    "x-ja-02": ("object_box",),
    "x-ja-03": ("object_cylinder",),
    "x-en-02": ("object_box",),
    "x-en-03": ("object_cylinder",),
    # hard_queries.yaml, frozen block (10 of 119)
    "ja-p02": ("object_box",),
    "ja-p07": ("object_box",),
    "ja-l04": ("object_cylinder",),
    "ja-v02": ("object_box",),
    "mx-08": ("object_box",),
    "en-p01": ("object_box",),
    "en-p02": ("object_cylinder",),
    "en-l04": ("object_cylinder",),
    "en-v01": ("object_box",),
    "en-v02": ("object_box",),
}

_SHAPE_EN: dict[str, str] = {
    "box": "object_box",
    "boxes": "object_box",
    "cuboid": "object_box",
    "crate": "object_box",
    "block": "object_box",
    "blocks": "object_box",
    "cube": "object_box",
    "cubes": "object_box",
    "cylinder": "object_cylinder",
    "cylinders": "object_cylinder",
    "cylindrical": "object_cylinder",
    "sphere": "object_sphere",
    "spheres": "object_sphere",
    "ball": "object_sphere",
    "balls": "object_sphere",
    "spherical": "object_sphere",
    "capsule": "object_capsule",
    "capsules": "object_capsule",
    "pill": "object_capsule",
    "ellipsoid": "object_ellipsoid",
    "ellipsoids": "object_ellipsoid",
    "oval": "object_ellipsoid",
}
_SHAPE_JA: dict[str, str] = {
    "箱": "object_box",
    "ボックス": "object_box",
    "直方体": "object_box",
    "ブロック": "object_box",
    "立方体": "object_box",
    "キューブ": "object_box",
    "円柱": "object_cylinder",
    "円筒": "object_cylinder",
    "シリンダ": "object_cylinder",
    "球体": "object_sphere",
    "球形": "object_sphere",
    "ボール": "object_sphere",
    "カプセル": "object_capsule",
    "楕円体": "object_ellipsoid",
    "楕円球": "object_ellipsoid",
    "卵形": "object_ellipsoid",
}
_EN_WORD = re.compile(r"[a-z]+(?:-shaped)?")


def shape_entities(text: str) -> tuple[str, ...]:
    """Shape entities named in ``text`` (D-11 surfaces), sorted; an independent re-derivation."""
    lowered = text.lower()
    found = {_SHAPE_EN[w] for w in _EN_WORD.findall(lowered) if w in _SHAPE_EN}
    if "egg-shaped" in lowered or "egg shaped" in lowered:
        found.add("object_ellipsoid")
    found |= {entity for surface, entity in _SHAPE_JA.items() if surface in text}
    return tuple(sorted(found))


def shape_rule_filter(entities: tuple[str, ...]) -> RangeFilter:
    """The `mjcf_entities` filter the rule adds for ``entities``."""
    if len(entities) == 1:
        return RangeFilter(field="mjcf_entities", eq=entities[0])
    return RangeFilter.model_validate({"field": "mjcf_entities", "in": entities})


def amend_for_p6(query: GoldQuery) -> GoldQuery:
    """``query`` with the D-11 shape rule applied to its expected hard filters (if listed)."""
    entities = P6_SHAPE_RULE.get(query.id)
    if entities is None or query.expect.hard_filters is None:
        return query
    added = (
        ExpectedFilter(field="mjcf_entities", eq=entities[0])
        if len(entities) == 1
        else ExpectedFilter.model_validate({"field": "mjcf_entities", "in": list(entities)})
    )
    expect = query.expect.model_copy(update={"hard_filters": [*query.expect.hard_filters, added]})
    return query.model_copy(update={"expect": expect})


def accuracy_by_subset(verdicts: list[Verdict]) -> dict[str, tuple[int, int]]:
    table: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for v in verdicts:
        table[v.query.subset][1] += 1
        table[v.query.subset][0] += int(v.ok)
    return {k: (ok, n) for k, (ok, n) in table.items()}
