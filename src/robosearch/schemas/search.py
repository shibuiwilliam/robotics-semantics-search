"""Search contracts: request, parsed plan (router output), hits and results (CLAUDE.md 3.2)."""

from __future__ import annotations

import difflib
import math
import re
import types
from collections.abc import Mapping
from enum import StrEnum
from typing import Annotated, Final, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from ._json import assert_finite_json
from .channels import LegId, QueryVectorKey
from .episode import NonEmptyStr, UlidStr
from .events import PhysicsEventType
from .ltr import RankingProfile
from .raw import C_CANON
from .segment import SegmentDocument

FilterScalar = str | int | float | bool

Waveform = list[list[FiniteFloat]]
"""Query waveform ``(T, C_CANON)`` row-major: canonical channels at 50 Hz (shape-checked)."""


def _check_waveform(wave: Waveform | None) -> Waveform | None:
    if wave is None:
        return None
    if not wave:
        raise ValueError("waveform must be non-empty (T >= 1)")
    if any(len(row) != C_CANON for row in wave):
        raise ValueError(f"every waveform row must have exactly {C_CANON} columns (C_CANON)")
    return wave


# ----------------------------------------------------------------------------- filterable fields
class FilterKind(StrEnum):
    numeric = "numeric"
    boolean = "boolean"
    enum = "enum"
    string = "string"
    string_list = "string_list"  # list-valued field: eq = contains, in = contains any (ADR-0021)


_FILTERABLE_TOP_LEVEL: Final[tuple[str, ...]] = (
    "segment_id",
    "episode_id",
    "segment_type",
    "start_sec",
    "end_sec",
    "phase_label",
    "caption_source",
)
"""Explicit allow-list of top-level ``SegmentDocument`` scalars (captions, token strings,
vectors and uris are deliberately not filterable; the list field ``mjcf_entities`` is filterable
through :data:`LIST_FILTERABLE_FIELDS`, not here)."""
_NESTED_FILTERABLE: Final[tuple[str, ...]] = ("params", "sensor_stats")


def _unwrap(annotation: object) -> object:
    """Strip ``X | None`` down to ``X`` (None-unions only)."""
    if get_origin(annotation) in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _kind_of(annotation: object) -> tuple[FilterKind, type[StrEnum] | None] | None:
    base = _unwrap(annotation)
    if base is bool:
        return FilterKind.boolean, None
    if isinstance(base, type):
        if issubclass(base, StrEnum):
            return FilterKind.enum, base
        if issubclass(base, (int, float)):
            return FilterKind.numeric, None
        if issubclass(base, str):
            return FilterKind.string, None
    return None


def _derive_filterable() -> tuple[dict[str, FilterKind], dict[str, type[StrEnum]]]:
    kinds: dict[str, FilterKind] = {}
    enums: dict[str, type[StrEnum]] = {}

    def add(path: str, annotation: object) -> None:
        found = _kind_of(annotation)
        if found is None:
            return
        kinds[path] = found[0]
        if found[1] is not None:
            enums[path] = found[1]

    fields = SegmentDocument.model_fields
    for name in _FILTERABLE_TOP_LEVEL:
        add(name, fields[name].annotation)
    for name in _NESTED_FILTERABLE:
        nested = _unwrap(fields[name].annotation)
        assert isinstance(nested, type) and issubclass(nested, BaseModel)
        for sub_name, sub_info in nested.model_fields.items():
            add(f"{name}.{sub_name}", sub_info.annotation)
    return kinds, enums


_KINDS, _ENUMS = _derive_filterable()

FILTERABLE_FIELDS: Final[Mapping[str, FilterKind]] = types.MappingProxyType(_KINDS)
"""Dotted ``SegmentDocument`` paths of the SCALAR filterable fields, with their value kind. Built
from an explicit allow-list of top-level names plus every ``params.*`` and ``sensor_stats.*``
field (kinds derived from the model annotations). Index backends and the segment catalog mirror
exactly these paths as columns (ADR-0021 F4), so this mapping must not grow for list fields."""

LIST_FILTERABLE_FIELDS: Final[Mapping[str, FilterKind]] = types.MappingProxyType(
    {"mjcf_entities": FilterKind.string_list}
)
"""List-valued filterable fields (ADR-0021 D-8): ``eq: v`` = the list contains ``v``;
``in: [a, b]`` = the list contains at least one of them; exact, case-sensitive; no ranges and no
soft boosts. Kept apart from :data:`FILTERABLE_FIELDS` so mirrored column layouts stay unchanged."""

ALL_FILTERABLE_FIELDS: Final[Mapping[str, FilterKind]] = types.MappingProxyType(
    {**_KINDS, **LIST_FILTERABLE_FIELDS}
)
"""Every field a :class:`RangeFilter` may target: :data:`FILTERABLE_FIELDS` (in order) followed
by :data:`LIST_FILTERABLE_FIELDS`. A backend raises ``ValueError`` for a field outside it."""

if not set(_KINDS).isdisjoint(LIST_FILTERABLE_FIELDS):
    raise RuntimeError("a list filter field must not also be a scalar filter field")
if not all(name in SegmentDocument.model_fields for name in LIST_FILTERABLE_FIELDS):
    raise RuntimeError("every list filter field must be a SegmentDocument field")

ENTITY_NAME_PATTERN: Final[str] = r"^[A-Za-z0-9_]{1,64}$"
"""Format of every value of a filter on a ``string_list`` field (an MJCF entity name)."""
_ENTITY_NAME_RE: Final[re.Pattern[str]] = re.compile(ENTITY_NAME_PATTERN)

FILTER_ENUM_VALUES: Final[Mapping[str, frozenset[str]]] = types.MappingProxyType(
    {path: frozenset(m.value for m in enum_cls) for path, enum_cls in _ENUMS.items()}
)
"""Allowed string values of every ``enum``-kind filterable field."""


_FIELD_SCHEMA_EXTRA: JsonDict = {"enum": [*sorted(ALL_FILTERABLE_FIELDS)]}
"""JSON-schema ``enum`` for ``RangeFilter.field`` (guides LLM structured output)."""


def _is_number(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# NB: the docstrings of RangeFilter, SoftBoost and EventQuery are part of the pinned
# ParsedSearchPlan JSON schema (tests/unit/schemas/test_sweep.py) and of the router's structured
# output prompt, so the backend-contract notes live in these comments (ADR-0010 addendum,
# ADR-0021 D-8): RangeFilter ``gte`` / ``lte`` are INCLUSIVE bounds (an exclusive bound is the
# router's job via ``math.nextafter``); a backend raises ``ValueError`` for a field outside
# ALL_FILTERABLE_FIELDS even if this validator was bypassed. Several filters on one list field
# are ANDed like any filters.
class RangeFilter(BaseModel):
    """Exact filter on one indexed field.

    ``field`` is a dotted path from :data:`ALL_FILTERABLE_FIELDS` (e.g.
    ``params.object_mass_kg``). Numeric fields accept ``gte``/``lte`` ranges, ``eq`` or ``in``
    (finite numbers); bool, enum and str fields accept only ``eq`` / ``in`` with values of the
    matching type (enum values must be members of the enum). The list field ``mjcf_entities``
    accepts only ``eq`` / ``in`` with entity names (``[A-Za-z0-9_]``, 1 to 64 characters):
    ``eq`` matches a document whose list contains the value, ``in`` one whose list contains at
    least one of the values; matching is exact and case-sensitive.
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_by_name=True,
        validate_by_alias=True,
        serialize_by_alias=True,
    )

    field: NonEmptyStr = Field(json_schema_extra=_FIELD_SCHEMA_EXTRA)
    gte: FiniteFloat | None = None
    lte: FiniteFloat | None = None
    eq: FilterScalar | None = None
    in_: tuple[FilterScalar, ...] | None = Field(default=None, alias="in")

    @model_validator(mode="after")
    def _check(self) -> RangeFilter:
        kind = ALL_FILTERABLE_FIELDS.get(self.field)
        if kind is None:
            close = difflib.get_close_matches(
                self.field, list(ALL_FILTERABLE_FIELDS), n=3, cutoff=0.5
            )
            hint = f"; close matches: {close}" if close else ""
            raise ValueError(f"unknown filter field {self.field!r}{hint}")
        has_range = self.gte is not None or self.lte is not None
        n_modes = sum([has_range, self.eq is not None, self.in_ is not None])
        if n_modes != 1:
            raise ValueError("exactly one of (gte/lte), eq, in must be set")
        if self.gte is not None and self.lte is not None and self.gte > self.lte:
            raise ValueError("gte must be <= lte")
        if self.in_ is not None and len(self.in_) == 0:
            raise ValueError("in must be non-empty")
        if has_range and kind is not FilterKind.numeric:
            raise ValueError(f"{self.field!r} is {kind.value}; only eq/in are allowed")
        values: tuple[FilterScalar, ...] = (() if self.eq is None else (self.eq,)) + (
            self.in_ or ()
        )
        for v in values:
            self._check_value(kind, v)
        return self

    def _check_value(self, kind: FilterKind, v: FilterScalar) -> None:
        if kind is FilterKind.numeric:
            if not _is_number(v):
                raise ValueError(f"{self.field!r} needs finite numeric values, got {v!r}")
        elif kind is FilterKind.boolean:
            if not isinstance(v, bool):
                raise ValueError(f"{self.field!r} needs bool values, got {v!r}")
        elif not isinstance(v, str):
            raise ValueError(f"{self.field!r} needs str values, got {v!r}")
        elif kind is FilterKind.enum:
            members = FILTER_ENUM_VALUES[self.field]
            if v not in members:
                raise ValueError(f"{self.field!r}: {v!r} is not one of {sorted(members)}")
        elif kind is FilterKind.string_list and _ENTITY_NAME_RE.fullmatch(v) is None:
            raise ValueError(
                f"{self.field!r} needs entity names matching {ENTITY_NAME_PATTERN}, got {v!r}"
            )


# Only the ``param_only`` recall channel applies soft boosts (score = sum of the weights of the
# matched boosts); every other channel ignores them (ADR-0010 D-010). Soft boosts are scalar: a
# boost on a LIST_FILTERABLE_FIELDS field raises ``ValueError`` (ADR-0021 D-8).
class SoftBoost(BaseModel):
    """A non-exclusive preference: docs matching ``filter`` get ``weight`` added in fusion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filter: RangeFilter
    weight: FiniteFloat = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _scalar_only(self) -> SoftBoost:
        if self.filter.field in LIST_FILTERABLE_FIELDS:
            raise ValueError(
                f"soft boosts accept scalar fields only; {self.filter.field!r} is a list field"
            )
        return self


# EventQuery semantics (ADR-0010 addendum A1, A2): ``max_gap`` is the maximum number of intervening
# tokens between each ADJACENT pair of matched tokens (a per-gap bound, not a Lucene-style total
# slop budget). With ``ordered=True`` the matched positions increase in query order; with
# ``ordered=False`` the tokens may match in any order and every adjacent pair, in the matched
# order, obeys the same per-gap bound. The ``event_phrase`` score is
# ``1 / (1 + minimum total gap)`` over the valid matches of a document (adjacent phrase = 1.0).
class EventQuery(BaseModel):
    """Phrase-with-slop query over ``event_sequence_tokens``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tokens: tuple[PhysicsEventType, ...] = Field(min_length=1)
    max_gap: int = Field(default=2, ge=0)  # max intervening event tokens per adjacent pair
    ordered: bool = True


class VectorQuery(BaseModel):
    """ANN query for one ``QueryVectorKey``: an explicit vector or text for the router to embed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: QueryVectorKey
    vector: list[FiniteFloat] | None = None
    embed_text: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> VectorQuery:
        if (self.vector is None) == (self.embed_text is None):
            raise ValueError("exactly one of vector or embed_text must be given")
        if self.embed_text is not None and not self.key.value.startswith("text_to_"):
            raise ValueError(f"embed_text is only valid for text_to_* keys, not {self.key.value}")
        if self.vector is not None and len(self.vector) == 0:
            raise ValueError("vector must be non-empty")
        return self


USECASE_NAME_PATTERN: Final[str] = r"^[a-z][a-z0-9_]{0,63}$"
"""Format of a use-case preset name (= the stem of ``configs/search/usecases/<name>.yaml``)."""

UseCaseName = Annotated[str, StringConstraints(pattern=USECASE_NAME_PATTERN)]


class SearchRequest(BaseModel):
    """A search request.

    ``usecase`` names a preset (``schemas.usecase.UseCasePreset``); ``max_per_episode`` and
    ``exclude_same_episode`` shape the displayed results (ADR-0021 D-9). Precedence: a field
    counts as given iff it is in ``model_fields_set``; a given value beats the preset's, which
    beats today's default. All three default to ``None`` (= not given), which with no preset
    reproduces today's behaviour (no cap, no exclusion).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None = None
    example_segment_id: NonEmptyStr | None = None
    example_waveform: Waveform | None = None
    filters: tuple[RangeFilter, ...] = ()
    ranking_profile: RankingProfile | None = None
    top_k: int = Field(default=20, ge=1, le=1000)
    debug: bool = False
    usecase: UseCaseName | None = None
    max_per_episode: int | None = Field(default=None, ge=1, le=1000)
    exclude_same_episode: bool | None = None

    @model_validator(mode="after")
    def _has_query(self) -> SearchRequest:
        _check_waveform(self.example_waveform)
        if self.example_segment_id is not None and self.example_waveform is not None:
            raise ValueError("example_segment_id and example_waveform are mutually exclusive")
        if (
            self.text is None
            and self.example_segment_id is None
            and self.example_waveform is None
            and not self.filters
        ):
            raise ValueError("provide at least one of text, example_*, or filters")
        return self


class ParsedSearchPlan(BaseModel):
    """Router output. Exactly these fields (CLAUDE.md 3.2 step 1).

    ``ts_query_waveform`` (rows at 50 Hz) is the single source of the query duration
    (``rows / 50`` s) used by the ``duration_ratio`` feature.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    hard_filters: tuple[RangeFilter, ...] = ()
    soft_boosts: tuple[SoftBoost, ...] = ()
    lexical_query: str | None = None
    event_query: EventQuery | None = None
    vector_queries: tuple[VectorQuery, ...] = ()
    ts_query_waveform: Waveform | None = None
    ranking_profile: RankingProfile = RankingProfile.scene_discovery

    @model_validator(mode="after")
    def _waveform_ok(self) -> ParsedSearchPlan:
        _check_waveform(self.ts_query_waveform)
        keys = [q.key for q in self.vector_queries]
        if len(set(keys)) != len(keys):
            raise ValueError("vector_queries keys must be unique within a plan")
        return self


class TimeInterval(BaseModel):
    """Interval in seconds from episode start."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    start_sec: FiniteFloat = Field(ge=0.0)
    end_sec: FiniteFloat

    @model_validator(mode="after")
    def _ordered(self) -> TimeInterval:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class SearchHit(BaseModel):
    """One ranked segment.

    ``channel_ranks`` is keyed by recall-leg id (``str(RecallChannel)`` or
    ``"<channel>:<QueryVectorKey>"``, see ``RecallRequest.leg_id``). ``matched_interval`` is the
    DTW match window in seconds from episode start. ``explain`` holds JSON values; floats must
    be finite.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: NonEmptyStr
    episode_id: UlidStr
    start_sec: FiniteFloat = Field(ge=0.0)
    end_sec: FiniteFloat
    score: FiniteFloat
    rank: int = Field(ge=1)
    channel_ranks: dict[LegId, Annotated[int, Field(ge=1)]] = Field(default_factory=lambda: {})
    matched_interval: TimeInterval | None = None
    explain: dict[str, JsonValue] = Field(default_factory=lambda: {})

    @field_validator("explain")
    @classmethod
    def _finite_explain(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert_finite_json(v, "explain")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> SearchHit:
        if self.end_sec <= self.start_sec:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class SearchResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: NonEmptyStr
    ranking_profile: RankingProfile
    hits: tuple[SearchHit, ...] = ()
    plan: ParsedSearchPlan | None = None  # populated when SearchRequest.debug is true
