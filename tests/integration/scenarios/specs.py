"""Typed loader for ``scenarios.yaml`` (the human-facing documentation of every scenario).

The YAML is validated with strict pydantic models so a typo is a load error, never a silently
skipped assertion. Plans in the YAML are the INTENDED plans (what the EN and JA queries must route
to, and what the oracle brute-forces); the runner issues recalls with the ROUTED plans.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    RangeFilter,
    SoftBoost,
)

Lang = Literal["en", "ja"]
LANGS: Final[tuple[Lang, ...]] = ("en", "ja")
Scalar = str | int | float | bool
SCENARIOS_PATH: Final[Path] = Path(__file__).with_name("scenarios.yaml")
LARGE_K: Final[int] = 10_000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class FilterSpec(_Strict):
    field: str
    gte: float | None = None
    lte: float | None = None
    eq: Scalar | None = None
    in_: tuple[Scalar, ...] | None = Field(default=None, alias="in")

    def to_filter(self) -> RangeFilter:
        return RangeFilter.model_validate(self.model_dump(by_alias=True, exclude_none=True))


class EventSpec(_Strict):
    tokens: tuple[str, ...]
    max_gap: int = 2
    ordered: bool = True

    def to_query(self) -> EventQuery:
        return EventQuery(
            tokens=tuple(PhysicsEventType(t) for t in self.tokens),
            max_gap=self.max_gap,
            ordered=self.ordered,
        )


class BoostSpec(_Strict):
    filter: FilterSpec
    weight: float = 1.0

    def to_boost(self) -> SoftBoost:
        return SoftBoost(filter=self.filter.to_filter(), weight=self.weight)


class PlanSpec(_Strict):
    """Intended plan of a scenario (shared by the EN and JA query)."""

    hard_filters: tuple[FilterSpec, ...] = ()
    soft_boosts: tuple[BoostSpec, ...] = ()
    lexical_query: str | None = None
    event_query: EventSpec | None = None
    profile: str
    vector_keys: tuple[str, ...] = ()
    lexical_contains: dict[Lang, tuple[str, ...]] = Field(default_factory=lambda: {})


class PlanPatch(_Strict):
    """Per-check modification of the scenario plan (fields in ``model_fields_set`` apply)."""

    hard_filters: tuple[FilterSpec, ...] | None = None  # replace
    add_filters: tuple[FilterSpec, ...] = ()
    soft_boosts: tuple[BoostSpec, ...] | None = None
    lexical_query: str | None = None
    event_query: EventSpec | None = None


class CheckSpec(_Strict):
    id: str
    leg: str  # channel, channel:vector_key, or nms:<channel>
    plan: Literal["routed", "patched"] = "routed"
    patch: PlanPatch | None = None
    mode: Literal["exact", "top", "filtered"] = "exact"
    languages: tuple[Lang, ...] = LANGS
    sax: dict[str, str] = Field(default_factory=lambda: {})
    concept: str | None = None
    k: int = 20  # final top-K of an nms check
    expected: tuple[str, ...] = ()
    expected_count: int | None = None  # mode 'filtered': documented size of the filter pool
    absent: tuple[str, ...] = ()
    outranked: tuple[str, ...] = ()
    single_fault: bool = False
    why: str


class RefsWhy(_Strict):
    refs: tuple[str, ...]
    why: str


class MismatchSpec(_Strict):
    name: str
    expect_diff: str


class ScenarioSpec(_Strict):
    id: str
    kind: Literal["retrieval", "manifest"] = "retrieval"
    title: str
    description: str
    queries: dict[Lang, str]
    plan: PlanSpec
    hits: tuple[RefsWhy, ...] = ()
    hard_negatives: tuple[RefsWhy, ...] = ()
    checks: tuple[CheckSpec, ...] = ()
    mismatches: tuple[MismatchSpec, ...] = ()


class ScenarioFile(_Strict):
    version: int
    scenarios: tuple[ScenarioSpec, ...]


@cache
def load_scenarios() -> dict[str, ScenarioSpec]:
    raw: object = yaml.safe_load(SCENARIOS_PATH.read_text(encoding="utf-8"))
    parsed = ScenarioFile.model_validate(raw)
    out: dict[str, ScenarioSpec] = {}
    for scenario in parsed.scenarios:
        if scenario.id in out:
            raise ValueError(f"duplicate scenario id {scenario.id}")
        out[scenario.id] = scenario
    return out


def get_scenario(scenario_id: str) -> ScenarioSpec:
    scenarios = load_scenarios()
    if scenario_id not in scenarios:
        raise KeyError(f"unknown scenario {scenario_id!r}; known: {sorted(scenarios)}")
    return scenarios[scenario_id]


def intended_plan(scenario: ScenarioSpec, patch: PlanPatch | None = None) -> ParsedSearchPlan:
    """The scenario plan, optionally patched, as a validated ``ParsedSearchPlan``."""
    spec = scenario.plan
    filters = list(spec.hard_filters)
    boosts = list(spec.soft_boosts)
    lexical = spec.lexical_query
    event = spec.event_query
    if patch is not None:
        fields = patch.model_fields_set
        if "hard_filters" in fields and patch.hard_filters is not None:
            filters = list(patch.hard_filters)
        filters.extend(patch.add_filters)
        if "soft_boosts" in fields and patch.soft_boosts is not None:
            boosts = list(patch.soft_boosts)
        if "lexical_query" in fields:
            lexical = patch.lexical_query
        if "event_query" in fields:
            event = patch.event_query
    return ParsedSearchPlan(
        hard_filters=tuple(f.to_filter() for f in filters),
        soft_boosts=tuple(b.to_boost() for b in boosts),
        lexical_query=lexical,
        event_query=None if event is None else event.to_query(),
    )
