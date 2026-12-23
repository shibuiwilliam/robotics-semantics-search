"""Code as Search Policies (CaSP) contracts: the registry, objectives, results, traces (ADR-0024).

L1 module: pydantic v2 and the standard library only, plus sibling schema modules. Nothing here
runs a policy, calls a model or reads a file. It fixes (lite first iteration, ADR-0024 D-13)

* the **Capability Registry** entry (:class:`CapabilityEntry`, D-4) and the file model that holds
  the entries (:class:`CapabilityRegistry`); an entry with ``read_only: false`` or an unknown key
  is a load error, and a primitive name outside :data:`PRIMITIVE_NAMES` is refused;
* the **closed vocabularies** the registry, the validator and the scorers share (``twins`` axes and
  outcomes, episode fields and filters, predicate, aggregate and ``where`` operator names, the
  termination, trace-event and repair-error classes);
* the **objective** a policy receives (:class:`SearchObjective`), its **immutable limits**
  (:class:`Budget`), what the generator **sees after a cell** (:class:`Observation`,
  :class:`ValidationErrorInfo`), and what a run **returns** (:class:`PolicyResult`,
  :class:`Evidence`, :class:`Check`, :class:`ResultItem`, :class:`Caveat`);
* the **trace event** vocabulary of D-5 (:class:`TraceEvent`), the **manifest pins** of D-5
  (:class:`ManifestPins`), and the evaluation **task record** of D-9 (:class:`TaskRecord`).

Times are stored seconds from episode start (invariant 2); model text is never a time source.
Captions and error texts are untrusted data: they appear only in :class:`DataBlock` rows (cut to
:data:`MAX_DATA_WORDS` words) and in error messages, never as instructions. Records hold no
absolute paths and no secrets; scrubbing is the runtime's job (invariant 14).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Annotated, Final, Literal, Self, get_args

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

from ._json import assert_finite_json
from .episode import NonEmptyStr, Sha256Hex
from .er import canonical_json_bytes
from .events import PhysicsEventType

# --------------------------------------------------------------------------------------- constants
CASP_CONTRACT_VERSION: Final[str] = "casp-contract-v1"
"""Version of this contract; the registry file and the run manifest carry it."""

CASP_SEARCH_MAX_TOP_K: Final[int] = 200
"""``ctx.search`` and ``ctx.similar`` return at most this many hits (the API cap; ADR-0024 F1)."""

MAX_DATA_WORDS: Final[int] = 40
"""A string cell of a :class:`DataBlock` (a caption) is cut to this many words (spec 4.9.8)."""

DEFAULT_OBSERVATION_TOKEN_CAP: Final[int] = 1200
"""Default size cap of an :class:`Observation` in estimated tokens (spec 4.9.8)."""

MAX_PARAMS: Final[int] = 32
MAX_PARAMS_BYTES: Final[int] = 4096
MAX_TEXT_CHARS: Final[int] = 2000

_MAX_BUDGET_INT: Final[int] = 10**9

IDENTIFIER_PATTERN: Final[str] = r"^[a-z][a-z0-9_]{0,63}$"
"""Primitive, parameter, aggregate and handle-free names: lower snake case, never ``_``-led."""

HANDLE_ID_PATTERN: Final[str] = r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$"
TRACE_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$"
TASK_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
ERROR_CODE_PATTERN: Final[str] = r"^[A-Z][A-Za-z0-9]{1,47}$"
CASP_PARTITION_ID_PATTERN: Final[str] = (
    r"^[a-z0-9][a-z0-9.-]*__[a-z0-9][a-z0-9.-]*__[0-9a-f]{8}__[0-9a-f]{8}$"
)
"""``<model-slug>__<prompt>__<sdk8>__<options8>`` (ADR-0024 D-7); computed even without a store."""

_IDENT_RE: Final[re.Pattern[str]] = re.compile(IDENTIFIER_PATTERN)
_AVAILABILITY_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^(\*|[A-Za-z0-9][A-Za-z0-9._-]{0,63})$")

Ident = Annotated[str, StringConstraints(pattern=IDENTIFIER_PATTERN)]
HandleId = Annotated[str, StringConstraints(pattern=HANDLE_ID_PATTERN)]
TraceId = Annotated[str, StringConstraints(pattern=TRACE_ID_PATTERN)]
TaskId = Annotated[str, StringConstraints(pattern=TASK_ID_PATTERN)]
ErrorCode = Annotated[str, StringConstraints(pattern=ERROR_CODE_PATTERN)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=MAX_TEXT_CHARS)]

CellValue = str | bool | int | float | None
"""A scalar cell of a table: JSON scalars only; floats are finite and ints fit 53 bits."""


# ----------------------------------------------------------------------------------- vocabularies
ObjectiveIntent = Literal[
    "lookup", "aggregate", "compare", "counterfactual", "curate", "multi_hop", "coverage", "other"
]
OBJECTIVE_INTENTS: Final[tuple[str, ...]] = get_args(ObjectiveIntent)

CostClass = Literal["free", "cheap", "moderate", "expensive"]
COST_CLASSES: Final[tuple[str, ...]] = get_args(CostClass)

PrimitiveLevel = Literal["L2", "L3"]
"""``L2`` operator; ``L3`` skill (skills are deferred, D-13: no registry entry is L3 yet)."""

PrimitiveNeed = Literal[
    "catalog", "orchestrator", "structure_reader", "text_embedder", "motion_vectors", "telemetry"
]
PRIMITIVE_NEEDS: Final[tuple[str, ...]] = get_args(PrimitiveNeed)
"""What a primitive needs from the host; a run without it marks the primitive ``unavailable``."""

AvailabilityState = Literal["available", "unavailable"]

ValueType = Literal[
    "int",
    "float",
    "number",
    "str",
    "bool",
    "none",
    "list",
    "tuple",
    "dict",
    "set",
    "episode",
    "segment",
    "episode_set",
    "segment_set",
    "table",
    "row",
    "aggregate",
    "check",
    "evidence",
    "result",
    "any",
]
VALUE_TYPES: Final[tuple[str, ...]] = get_args(ValueType)

HandleKind = Literal["episode_set", "segment_set", "table", "row"]
"""The handle types a workspace summarises for the generator (:class:`HandleSummary`)."""

PRIMITIVE_NAMES: Final[tuple[str, ...]] = (
    "episodes",
    "twins",
    "facts",
    "segments_of",
    "episode_of",
    "group_by",
    "table",
    "count",
    "count_where",
    "rate",
    "mean",
    "median",
    "where",
    "sort",
    "take",
    "dedupe",
    "union",
    "quota_select",
    "coverage",
    "search",
    "similar",
    "check",
    "show",
    "summary",
    "evidence",
    "result",
)
"""The primitives of the lite SDK (ADR-0024 D-13 KEEP item 3, with the architect's additions
``episode_of``, ``mean``, ``median``). Adding one (``stat``, ``motion_like``, ``attempt``, ...) is
an ADR addendum and a new partition."""

NON_EXHAUSTIVE_PRIMITIVES: Final[tuple[str, ...]] = ("search", "similar")
"""Primitives that go through the orchestrator: capped (200 per leg, 300 fused), never exhaustive.
Calling one puts the run-level caveat into the result (ADR-0024 D-4)."""

TWINS_VARY_AXES: Final[tuple[str, ...]] = (
    "robot_model",
    "surface_friction",
    "object_mass_kg",
    "target_object",
    "controller_style",
)
"""``ctx.twins(..., vary=)``: the family axes that exist in the lake (ADR-0024 D-4)."""

TWINS_OUTCOMES: Final[tuple[str, ...]] = ("same", "opposite", "any", "success", "failure")
"""``ctx.twins(..., outcome=)``: ``same``/``opposite`` relative to the anchor episode, ``any``,
or the absolute ``success``/``failure`` (the T6 example needs ``success``; ADR-0024 D-4 lists
``success``, ``failure``, ``opposite``, ``any``; the task board adds ``same``)."""

EPISODE_OUTCOMES: Final[tuple[str, ...]] = ("any", "success", "failure")
"""``ctx.episodes(outcome=)``."""

EPISODE_FIELDS: Final[tuple[str, ...]] = (
    "episode_id",
    "run_id",
    "robot_model",
    "task_type",
    "ctrl_mode",
    "controller_id",
    "object_mass_kg",
    "surface_friction",
    "gravity_mps2",
    "lighting_preset",
    "disturbance_force_n",
    "duration_sec",
    "task_success",
    "failure_mode",
    "total_energy_j",
    "physics_stability_score",
    "rendered",
    "shape",
    "material",
    "style",
    "variation_family_id",
    "variation_axis",
    "variation_member",
    "in_family",
)
"""The fields of an episode row that ``where``, ``group_by``, ``table``, ``facts`` and
``count_where`` may name: the catalog columns that are not URIs or hashes, plus the facets that
live in ``controller_params`` (``shape`` = ``target_object``, ``material`` = ``material_class``,
``style`` = ``controller_style``, the three ``variation_*`` keys, and the derived boolean
``in_family`` = ``variation_family_id`` is set; ADR-0024 D-13a). Numeric ranges are
expressed with ``where(set, surface_friction__gte=...)``, not with ``episodes``."""

EPISODE_FILTER_NAMES: Final[tuple[str, ...]] = (
    "task_type",
    "robot_model",
    "shape",
    "material",
    "style",
    "outcome",
    "failure_mode",
    "rendered",
    "family",
    "in_family",
)
"""Keyword arguments of ``ctx.episodes`` (equality or a list of values; ``outcome`` takes
:data:`EPISODE_OUTCOMES`; ``family`` = ``variation_family_id``; ``in_family`` is a bool: true keeps
the episodes that belong to a variation family, false those that do not; ADR-0024 D-13a)."""

TWINS_AXIS_TASK_TYPES: Final[Mapping[str, tuple[str, ...]]] = {
    "surface_friction": ("pick_and_place", "push_slide"),
    "object_mass_kg": ("lift_and_hold_with_disturbance", "shelf_place"),
    "controller_style": ("cluttered_pick", "stack"),
    "robot_model": ("cluttered_pick", "pick_and_place", "push_slide", "stack"),
    "target_object": ("bin_place", "pick_and_place"),
}
"""Census of ``bench-diverse`` (P8-B0, 2026-12-22): the ``task_type`` values that have variation
families on each ``twins`` axis. ``ctx.twins(..., vary=axis)`` on an episode of another task type
returns an empty result (it is not an error). The registry's per-index availability and the
semantics text of ``twins`` are authoritative for other corpora (ADR-0024 D-13a)."""

REQUIRED_SEMANTICS_TERMS: Final[Mapping[str, tuple[str, ...]]] = {
    "episodes": ("in_family",),
    "group_by": ("null",),
    "check": ("max_gap", "start_sec"),
    "twins": ("pick_and_place", "unavailable"),
}
"""Lower-case substrings the ``semantics`` text of a registry entry must contain (ADR-0024 D-13a):
the null-key group of ``group_by``; the optional ``max_gap`` and the episode-level ordered
subsequence of ``has_events``; the axis census and the empty-result rule of ``twins``; the
``in_family`` filter of ``episodes``."""

WhereOperator = Literal["eq", "ne", "in", "gte", "gt", "lte", "lt"]
WHERE_OPERATORS: Final[tuple[str, ...]] = get_args(WhereOperator)
"""Suffixes of ``ctx.where`` keywords, ``<field>__<operator>`` (``failures__lt=5``)."""

CheckPredicate = Literal["outcome_is", "failure_mode_is", "has_events"]
CHECK_PREDICATES: Final[tuple[str, ...]] = get_args(CheckPredicate)
"""The closed predicates of ``ctx.check`` (ADR-0024 D-8; ``stat_*`` and
``same_family_outcome_differs`` are deferred with ``stat``)."""

AggregateName = Literal["count", "count_where", "rate", "mean", "median"]
AGGREGATE_NAMES: Final[tuple[str, ...]] = get_args(AggregateName)
"""Aggregates ``ctx.table`` accepts (each is also a primitive that builds an aggregate spec)."""

TerminationReason = Literal[
    "objective_satisfied",
    "budget_exhausted",
    "diminishing_returns",
    "no_results",
    "error",
    "stopped",
]
TERMINATION_REASONS: Final[tuple[str, ...]] = get_args(TerminationReason)
POLICY_DECLARED_TERMINATIONS: Final[tuple[str, ...]] = (
    "objective_satisfied",
    "diminishing_returns",
    "no_results",
)
"""The policy may declare these; the runtime alone sets ``budget_exhausted``, ``error``,
``stopped`` (ADR-0024 D-5)."""

TraceEventKind = Literal[
    "objective",
    "route",
    "generate",
    "validate",
    "execute",
    "primitive",
    "observe",
    "repair",
    "stop",
]
TRACE_EVENT_KINDS: Final[tuple[str, ...]] = get_args(TraceEventKind)

RepairErrorClass = Literal[
    "SyntaxError",
    "ValidationError",
    "PrimitiveError",
    "BudgetExceeded",
    "EmptyResult",
    "RuntimeError",
]
REPAIR_ERROR_CLASSES: Final[tuple[str, ...]] = get_args(RepairErrorClass)
"""Error classes fed back to the generator (spec 4.9.9); ``BudgetExceeded`` is final, no repair;
``EmptyResult`` is a soft signal."""

CaveatCode = Literal[
    "non_exhaustive_search", "within_post_filter", "filter_after_nms", "output_truncated"
]
CAVEAT_CODES: Final[tuple[str, ...]] = get_args(CaveatCode)

ResultItemKind = Literal["episode", "segment"]
PolicyOrigin = Literal["generated", "repair", "oracle", "mock"]
TaskClass = Literal["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
TASK_CLASSES: Final[tuple[str, ...]] = get_args(TaskClass)
TaskDifficulty = Literal["easy", "medium", "hard"]

# FROZEN_CHOICES: (primitive, parameter) -> the closed vocabulary its registry ``choices`` must be.
FROZEN_CHOICES: Final[Mapping[tuple[str, str], tuple[str, ...]]] = {
    ("twins", "vary"): TWINS_VARY_AXES,
    ("twins", "outcome"): TWINS_OUTCOMES,
    ("episodes", "outcome"): EPISODE_OUTCOMES,
    ("check", "predicate"): CHECK_PREDICATES,
}


# ------------------------------------------------------------------------------------ helpers
def _check_params(value: dict[str, JsonValue], where: str) -> dict[str, JsonValue]:
    """Constrained dict: at most :data:`MAX_PARAMS` snake-case keys, finite JSON, bounded bytes."""
    if len(value) > MAX_PARAMS:
        raise ValueError(f"{where} has more than {MAX_PARAMS} keys")
    for key in value:
        if not _IDENT_RE.fullmatch(key) or len(key) > 32:
            raise ValueError(f"{where} key {key!r} is not a lower snake case name (<= 32 chars)")
    assert_finite_json(value, where)
    if len(canonical_json_bytes(value)) > MAX_PARAMS_BYTES:
        raise ValueError(f"{where} is larger than {MAX_PARAMS_BYTES} bytes")
    return value


def _check_cells(rows: tuple[tuple[CellValue, ...], ...], where: str) -> None:
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            assert_finite_json(cell, f"{where}[{r}][{c}]")


def _words(text: str) -> int:
    return len(text.split())


def _sha256_of(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


# ------------------------------------------------------------------------ the Capability Registry
class PrimitiveCaps(BaseModel):
    """Caps of a primitive (``None`` = no cap of that kind). ``max_top_k`` is for the searches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_rows: int | None = Field(default=None, ge=1, le=_MAX_BUDGET_INT)
    max_top_k: int | None = Field(default=None, ge=1, le=CASP_SEARCH_MAX_TOP_K)
    max_set_size: int | None = Field(default=None, ge=1, le=_MAX_BUDGET_INT)


class ParamSpec(BaseModel):
    """One typed parameter of a primitive; ``choices`` is a closed vocabulary (strings).

    ``choices`` applies to the value, or to each element when ``value_type`` is ``list``.
    A required parameter has no default; ``default`` is JSON (``None`` = no default).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
    value_type: ValueType
    required: bool = True
    default: JsonValue = None
    choices: tuple[NonEmptyStr, ...] | None = None
    minimum: FiniteFloat | None = None
    maximum: FiniteFloat | None = None

    @model_validator(mode="after")
    def _rules(self) -> Self:
        if self.required and self.default is not None:
            raise ValueError(f"{self.name}: a required parameter has no default")
        assert_finite_json(self.default, f"{self.name}.default")
        if self.choices is not None and (
            not self.choices or len(set(self.choices)) != len(self.choices)
        ):
            raise ValueError(f"{self.name}: choices must be non-empty and unique")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"{self.name}: minimum > maximum")
        return self


def _default_availability() -> dict[str, AvailabilityState]:
    return {"*": "available"}


class CapabilityEntry(BaseModel):
    """One primitive of the SDK (ADR-0024 D-4, spec 4.9.7): the single source for the prompt
    reference, the validator's argument checks and the budget manager's cost classes.

    * ``read_only`` must be ``true`` (a primitive never writes); omitting it or ``false`` is an
      error. ``deterministic`` and ``exhaustive`` are statements the tests check.
    * ``exhaustive`` is false for :data:`NON_EXHAUSTIVE_PRIMITIVES` (capped retrieval); the
      run-level caveat of D-4 is attached when any of them was called.
    * ``absent_returns_empty``: a lookup of something that does not exist (``facts`` of an unknown
      episode, ``twins`` of an episode without a family) returns an empty value instead of raising
      (ADR-0024 D-13 flag 4; there is no ``ctx.attempt`` in the lite SDK).
    * ``availability`` maps an index name (or ``*`` for every index) to ``available`` or
      ``unavailable`` (``bench-diverse`` marks the same-robot motion leg unavailable); ``needs``
      lists host capabilities, and a run without one marks the primitive unavailable.
    * ``latency_hint_ms`` is measured (probe and dev runs), never guessed; ``None`` until then.
    * ``semantics`` is the text shown to the model; caveats such as "non-exhaustive: at most 200
      hits" and "``filter`` after NMS loses recall" belong there.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Ident
    level: PrimitiveLevel = "L2"
    signature: tuple[ParamSpec, ...] = ()
    returns: ValueType
    read_only: Literal[True]
    deterministic: bool
    exhaustive: bool
    absent_returns_empty: bool = False
    caps: PrimitiveCaps = Field(default_factory=PrimitiveCaps)
    cost_class: CostClass
    latency_hint_ms: FiniteFloat | None = Field(default=None, gt=0.0)
    needs: tuple[PrimitiveNeed, ...] = ()
    availability: dict[str, AvailabilityState] = Field(default_factory=_default_availability)
    semantics: ShortText
    example: ShortText

    @field_validator("availability")
    @classmethod
    def _availability_keys(cls, v: dict[str, AvailabilityState]) -> dict[str, AvailabilityState]:
        if "*" not in v:
            raise ValueError("availability needs a '*' default entry")
        for key in v:
            if not _AVAILABILITY_KEY_RE.fullmatch(key):
                raise ValueError(f"availability key {key!r} is not an index name or '*'")
        return v

    @model_validator(mode="after")
    def _rules(self) -> Self:
        if self.name not in PRIMITIVE_NAMES:
            raise ValueError(
                f"unknown primitive {self.name!r}; the lite SDK has: {', '.join(PRIMITIVE_NAMES)}"
            )
        names = [p.name for p in self.signature]
        if len(set(names)) != len(names):
            raise ValueError(f"{self.name}: parameter names must be unique")
        if len(set(self.needs)) != len(self.needs):
            raise ValueError(f"{self.name}: needs must be unique")
        if self.name in NON_EXHAUSTIVE_PRIMITIVES:
            if self.exhaustive:
                raise ValueError(f"{self.name}: a retrieval primitive is never exhaustive")
            if self.caps.max_top_k is None:
                raise ValueError(f"{self.name}: caps.max_top_k is required")
        elif self.caps.max_top_k is not None:
            raise ValueError(f"{self.name}: caps.max_top_k belongs to the search primitives")
        lowered = self.semantics.lower()
        missing = [t for t in REQUIRED_SEMANTICS_TERMS.get(self.name, ()) if t not in lowered]
        if missing:
            raise ValueError(f"{self.name}: semantics must mention {missing} (ADR-0024 D-13a)")
        for param in self.signature:
            frozen = FROZEN_CHOICES.get((self.name, param.name))
            if frozen is None:
                continue
            if param.choices is None or not set(param.choices) <= set(frozen):
                raise ValueError(
                    f"{self.name}.{param.name}: choices must be a subset of {list(frozen)}"
                )
        return self


class CapabilityRegistry(BaseModel):
    """The registry file (``configs/casp/sdk.yaml``): a version and unique entries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    contract_version: Literal["casp-contract-v1"] = "casp-contract-v1"
    registry_version: NonEmptyStr
    entries: tuple[CapabilityEntry, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [e.name for e in self.entries]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"duplicate registry entries: {dup}")
        return self


# ------------------------------------------------------------------------------------- objective
class SearchObjective(BaseModel):
    """What a policy is asked: the question and a constrained parameter dict.

    ``intent`` is metadata (the task class mapped to a word); it routes nothing in the lite
    iteration. ``params`` holds at most :data:`MAX_PARAMS` snake-case keys of finite JSON.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: ShortText
    intent: ObjectiveIntent = "other"
    params: dict[str, JsonValue] = Field(default_factory=lambda: {})

    @field_validator("params")
    @classmethod
    def _params(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return _check_params(v, "params")


# --------------------------------------------------------------------------------------- budget
class CallLimits(BaseModel):
    """Primitive calls allowed per cost class."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    free: int = Field(ge=0, le=_MAX_BUDGET_INT)
    cheap: int = Field(ge=0, le=_MAX_BUDGET_INT)
    moderate: int = Field(ge=0, le=_MAX_BUDGET_INT)
    expensive: int = Field(ge=0, le=_MAX_BUDGET_INT)


class Budget(BaseModel):
    """The limits of one policy run (ADR-0024 D-5): immutable, never reachable by a policy.

    ``ctx.remaining()`` returns a copy of the same type holding what is left (zeros allowed).
    A task may only tighten the defaults of ``configs/casp/budgets.yaml`` (:meth:`within`).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    wall_sec: FiniteFloat = Field(ge=0.0, le=86400.0)
    steps: int = Field(ge=0, le=_MAX_BUDGET_INT)
    calls: CallLimits
    rows: int = Field(ge=0, le=_MAX_BUDGET_INT)
    output_rows: int = Field(ge=0, le=_MAX_BUDGET_INT)
    output_bytes: int = Field(ge=0, le=_MAX_BUDGET_INT)
    generation_attempts: int = Field(ge=0, le=64)
    generated_tokens: int = Field(ge=0, le=_MAX_BUDGET_INT)

    def within(self, parent: Budget) -> bool:
        """Whether every limit is at most the matching limit of ``parent`` (tightening only)."""
        return (
            self.wall_sec <= parent.wall_sec
            and self.steps <= parent.steps
            and self.calls.free <= parent.calls.free
            and self.calls.cheap <= parent.calls.cheap
            and self.calls.moderate <= parent.calls.moderate
            and self.calls.expensive <= parent.calls.expensive
            and self.rows <= parent.rows
            and self.output_rows <= parent.output_rows
            and self.output_bytes <= parent.output_bytes
            and self.generation_attempts <= parent.generation_attempts
            and self.generated_tokens <= parent.generated_tokens
        )


# ----------------------------------------------------------------------------- errors, observation
class ValidationErrorInfo(BaseModel):
    """A structured validator or runtime error for the repair loop (ADR-0024 D-2).

    ``code`` is a CamelCase identifier (``UnknownPrimitive``, ``ForbiddenNode``, ...); ``line`` is
    1-based in the policy source (``None`` for a source-level error such as the byte cap).
    ``message`` may quote data (an error text can carry caption text): consumers treat it as data.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: ErrorCode
    line: int | None = Field(default=None, ge=1)
    message: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    hint: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None = None


class ObservationError(BaseModel):
    """One error of a cell with its repair class (``BudgetExceeded`` is final)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    error_class: RepairErrorClass
    error: ValidationErrorInfo


class HandleSummary(BaseModel):
    """A workspace handle as the generator sees it: id, size and a distribution summary.

    ``exhaustive`` is false for a set that came from a capped search; ``nms_clean`` is set for
    segment sets only (ADR-0024 D-4).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    handle: HandleId
    kind: HandleKind
    count: int = Field(ge=0)
    exhaustive: bool
    nms_clean: bool | None = None
    summary: dict[str, JsonValue] = Field(default_factory=lambda: {})

    @field_validator("summary")
    @classmethod
    def _finite(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert_finite_json(v, "summary")
        return v

    @model_validator(mode="after")
    def _nms_for_segments(self) -> Self:
        if (self.kind == "segment_set") != (self.nms_clean is not None):
            raise ValueError("nms_clean is set exactly for segment_set handles")
        return self


class DataBlock(BaseModel):
    """Sample rows marked as data: untrusted text that carries no instructions.

    ``is_data`` is always ``true`` (the marker the prompt refers to). A string cell has at most
    :data:`MAX_DATA_WORDS` words; the runtime cuts captions before building the block.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_data: Literal[True] = True
    handle: HandleId
    columns: tuple[Ident, ...] = Field(min_length=1)
    rows: tuple[tuple[CellValue, ...], ...] = ()

    @model_validator(mode="after")
    def _shape(self) -> Self:
        _check_cells(self.rows, "rows")
        for row in self.rows:
            if len(row) != len(self.columns):
                raise ValueError("every row must have one cell per column")
            for cell in row:
                if isinstance(cell, str) and _words(cell) > MAX_DATA_WORDS:
                    raise ValueError(f"a string cell has more than {MAX_DATA_WORDS} words")
        return self


class Observation(BaseModel):
    """What the generator sees after a cell ran (spec 4.9.8): handles with summaries, sample rows
    marked as data, errors with line and hint, the remaining budget, and the size cap.

    ``estimated_tokens`` must not exceed ``size_cap_tokens`` (the cap is a registry setting so the
    workspace ablation is a switch).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_id: TraceId
    cell: int = Field(ge=0)
    handles: tuple[HandleSummary, ...] = ()
    samples: tuple[DataBlock, ...] = ()
    errors: tuple[ObservationError, ...] = ()
    remaining: Budget
    size_cap_tokens: int = Field(default=DEFAULT_OBSERVATION_TOKEN_CAP, ge=1, le=100_000)
    estimated_tokens: int = Field(default=0, ge=0)
    trace_digest: Sha256Hex | None = None

    @model_validator(mode="after")
    def _within_cap(self) -> Self:
        if self.estimated_tokens > self.size_cap_tokens:
            raise ValueError("estimated_tokens exceeds size_cap_tokens")
        handles = [h.handle for h in self.handles]
        if len(set(handles)) != len(handles):
            raise ValueError("handle ids must be unique within an observation")
        return self


# -------------------------------------------------------------------------- evidence and results
class Check(BaseModel):
    """One deterministic predicate evaluated from stored facts (ADR-0024 D-8).

    ``args`` of ``has_events``: ``tokens`` (non-empty list of ``PhysicsEventType`` values),
    optional ``ordered`` (bool, default true) and optional ``max_gap`` (int >= 0, the number of
    intervening tokens allowed between adjacent matches). **Without ``max_gap`` the match is an
    ordered subsequence at episode level over the concatenated ``event_phase`` tokens in
    ``start_sec`` order; the stored tokens carry no times, so no time window is checked**
    (ADR-0024 D-13a). With ``max_gap`` the match is the segment-level phrase-with-slop of
    ``EventQuery``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    predicate: CheckPredicate
    subject_id: NonEmptyStr
    args: dict[str, JsonValue] = Field(default_factory=lambda: {})
    passed: bool

    @field_validator("args")
    @classmethod
    def _args(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return _check_params(v, "args")

    @model_validator(mode="after")
    def _has_events_args(self) -> Self:
        if self.predicate != "has_events":
            return self
        unknown = sorted(set(self.args) - {"tokens", "ordered", "max_gap"})
        if unknown:
            raise ValueError(f"has_events: unknown args {unknown}")
        tokens = self.args.get("tokens")
        known = {t.value for t in PhysicsEventType}
        if (
            not isinstance(tokens, list)
            or not tokens
            or not all(isinstance(t, str) and t in known for t in tokens)
        ):
            raise ValueError("has_events: tokens must be a non-empty list of event tokens")
        if "ordered" in self.args and not isinstance(self.args["ordered"], bool):
            raise ValueError("has_events: ordered must be a bool")
        gap = self.args.get("max_gap")
        if "max_gap" in self.args and (
            isinstance(gap, bool) or not isinstance(gap, int) or gap < 0
        ):
            raise ValueError("has_events: max_gap must be an int >= 0 (it is optional)")
        return self


class EvidenceSubject(BaseModel):
    """What a claim is about: an episode, or a segment with its stored interval in seconds."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    episode_id: NonEmptyStr
    segment_id: NonEmptyStr | None = None
    start_sec: FiniteFloat | None = Field(default=None, ge=0.0)
    end_sec: FiniteFloat | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _interval(self) -> Self:
        given = [self.segment_id is not None, self.start_sec is not None, self.end_sec is not None]
        if any(given) and not all(given):
            raise ValueError("segment_id, start_sec and end_sec are given together or not at all")
        start, end = self.start_sec, self.end_sec
        if start is not None and end is not None and end <= start:
            raise ValueError("end_sec must be greater than start_sec")
        return self


class EvidencePins(BaseModel):
    """The corpus identity a result or an evidence record was computed against."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index_manifest_hash: Sha256Hex
    catalog_run_id: NonEmptyStr
    corpus_fingerprint: NonEmptyStr


class Evidence(BaseModel):
    """A claim with the stored facts it used and the predicates that were evaluated on them.

    ``evidence_id`` is the sha256 of the canonical JSON of ``claim``, ``subject``, ``facts``,
    ``checks`` and ``pins`` (not of ``trace_id``), re-checked on load; build one with
    :meth:`build`. A claim with a failed check is *contradicted*, never silently dropped.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence_id: Sha256Hex
    claim: ShortText
    subject: EvidenceSubject
    facts: dict[str, JsonValue] = Field(default_factory=lambda: {})
    checks: tuple[Check, ...] = ()
    pins: EvidencePins
    trace_id: TraceId

    @field_validator("facts")
    @classmethod
    def _facts(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        assert_finite_json(v, "facts")
        return v

    @staticmethod
    def compute_id(
        claim: str,
        subject: EvidenceSubject,
        facts: dict[str, JsonValue],
        checks: tuple[Check, ...],
        pins: EvidencePins,
    ) -> str:
        return _sha256_of(
            {
                "claim": claim,
                "subject": subject.model_dump(mode="json"),
                "facts": facts,
                "checks": [c.model_dump(mode="json") for c in checks],
                "pins": pins.model_dump(mode="json"),
            }
        )

    @classmethod
    def build(
        cls,
        *,
        claim: str,
        subject: EvidenceSubject,
        facts: dict[str, JsonValue],
        checks: tuple[Check, ...],
        pins: EvidencePins,
        trace_id: str,
    ) -> Evidence:
        return cls(
            evidence_id=cls.compute_id(claim, subject, facts, checks, pins),
            claim=claim,
            subject=subject,
            facts=facts,
            checks=checks,
            pins=pins,
            trace_id=trace_id,
        )

    @property
    def contradicted(self) -> bool:
        """True when at least one check failed."""
        return any(not c.passed for c in self.checks)

    @model_validator(mode="after")
    def _id_matches(self) -> Self:
        expected = self.compute_id(self.claim, self.subject, self.facts, self.checks, self.pins)
        if self.evidence_id != expected:
            raise ValueError("evidence_id does not match the canonical hash of the record")
        return self


class ResultItem(BaseModel):
    """One returned item: an episode or a segment (stored interval), with optional evidence.

    A segment item can come only from a search (ADR-0024 D-4); ``rank`` is the 1-based position
    after NMS. There is no score here: the result digest hashes ids, ranks and stored values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: ResultItemKind
    episode_id: NonEmptyStr
    segment_id: NonEmptyStr | None = None
    start_sec: FiniteFloat | None = Field(default=None, ge=0.0)
    end_sec: FiniteFloat | None = Field(default=None, ge=0.0)
    rank: int | None = Field(default=None, ge=1)
    evidence: Evidence | None = None

    @model_validator(mode="after")
    def _kind_fields(self) -> Self:
        segment_fields = [self.segment_id, self.start_sec, self.end_sec]
        if self.kind == "episode" and any(f is not None for f in segment_fields):
            raise ValueError("an episode item has no segment_id or interval")
        if self.kind == "segment":
            if any(f is None for f in segment_fields):
                raise ValueError("a segment item needs segment_id, start_sec and end_sec")
            assert self.start_sec is not None and self.end_sec is not None
            if self.end_sec <= self.start_sec:
                raise ValueError("end_sec must be greater than start_sec")
        return self


class ResultTable(BaseModel):
    """A result table: named columns and rows of JSON scalars (finite numbers).

    A ``group_by`` key that is null (for example ``material`` of the episodes without a
    ``material_class``) forms its own group and its key cell is JSON ``null`` (ADR-0024 D-13a);
    ``None`` is therefore a legal cell and a group label, never dropped.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: tuple[Ident, ...] = Field(min_length=1)
    rows: tuple[tuple[CellValue, ...], ...] = ()

    @model_validator(mode="after")
    def _shape(self) -> Self:
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("column names must be unique")
        _check_cells(self.rows, "rows")
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("every row must have one cell per column")
        return self


class Caveat(BaseModel):
    """A run-level limit the policy cannot remove (ADR-0024 D-4): machine-readable form.

    Every caveat ``text`` also appears in ``PolicyResult.unresolved`` (enforced).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: CaveatCode
    text: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    primitives: tuple[Ident, ...] = ()

    @field_validator("primitives")
    @classmethod
    def _known(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [p for p in v if p not in PRIMITIVE_NAMES]
        if unknown:
            raise ValueError(f"unknown primitives: {unknown}")
        return v


class AbandonedCall(BaseModel):
    """A primitive whose late result was discarded at the deadline (ADR-0024 D-5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    primitive: Ident
    args_sha256: Sha256Hex
    elapsed_ms: FiniteFloat = Field(ge=0.0)


class PolicyResult(BaseModel):
    """What a run returns (ADR-0024 D-8, D-5).

    ``termination_reason`` is set by the runtime for ``budget_exhausted``, ``error`` and
    ``stopped``; ``satisfied`` is true only with ``objective_satisfied``. ``unresolved`` lists what
    stayed open and always carries the text of every :class:`Caveat`; ``contradictions`` holds the
    evidence whose checks failed (never dropped); ``fell_back`` marks an answer of the existing
    path after a failed generation; ``policy_id`` is the sha256 of the policy source
    (``None`` for such a fallback). ``trace_id`` and ``abandoned_calls`` are run-specific and are
    not part of :meth:`result_digest`.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    items: tuple[ResultItem, ...] = ()
    table: ResultTable | None = None
    satisfied: bool
    unresolved: tuple[ShortText, ...] = ()
    contradictions: tuple[Evidence, ...] = ()
    termination_reason: TerminationReason
    policy_id: Sha256Hex | None = None
    trace_id: TraceId
    fell_back: bool = False
    caveats: tuple[Caveat, ...] = ()
    abandoned_calls: tuple[AbandonedCall, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.satisfied and self.termination_reason != "objective_satisfied":
            raise ValueError("satisfied=True requires termination_reason='objective_satisfied'")
        missing = [c.text for c in self.caveats if c.text not in self.unresolved]
        if missing:
            raise ValueError("every caveat text must appear in unresolved")
        if self.abandoned_calls and self.termination_reason not in ("budget_exhausted", "stopped"):
            raise ValueError("abandoned calls end the run with budget_exhausted or stopped")
        return self

    def result_digest(self) -> str:
        """sha256 of the canonical JSON of the reproducible part of the result (ADR-0024 D-6/D-7).

        Included: ordered items (ids, stored intervals, ranks, evidence ids), the table, the
        verdict fields, ``unresolved``, contradiction ids, ``policy_id``, ``fell_back`` and the
        caveat codes. Excluded: ``trace_id``, ``abandoned_calls`` and every score (none is stored).
        """
        view: dict[str, JsonValue] = {
            "items": [
                [
                    i.kind,
                    i.episode_id,
                    i.segment_id,
                    i.start_sec,
                    i.end_sec,
                    i.rank,
                    None if i.evidence is None else i.evidence.evidence_id,
                ]
                for i in self.items
            ],
            "table": None
            if self.table is None
            else {
                "columns": list(self.table.columns),
                "rows": [list(r) for r in self.table.rows],
            },
            "satisfied": self.satisfied,
            "unresolved": list(self.unresolved),
            "contradictions": [e.evidence_id for e in self.contradictions],
            "termination_reason": self.termination_reason,
            "policy_id": self.policy_id,
            "fell_back": self.fell_back,
            "caveats": [[c.code, list(c.primitives)] for c in self.caveats],
        }
        return _sha256_of(view)


# --------------------------------------------------------------------------------- trace and pins
class PrimitiveCallData(BaseModel):
    """The ``data`` of a ``primitive`` trace event: name, argument digest, rows, ms, cost class."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Ident
    args_sha256: Sha256Hex
    rows_in: int = Field(ge=0)
    rows_out: int = Field(ge=0)
    ms: FiniteFloat = Field(ge=0.0)
    cost_class: CostClass

    @field_validator("name")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in PRIMITIVE_NAMES:
            raise ValueError(f"unknown primitive {v!r}")
        return v


class TraceEvent(BaseModel):
    """One line of the append-only trace journal ``traces/<task_id>.jsonl`` (ADR-0024 D-5).

    ``seq`` counts from 0 within a trace; ``t_sec`` is monotonic seconds since the task run
    started (no wall-clock time in the record); ``cell`` is the cell index or ``None``. A
    ``primitive`` event's ``data`` is a :class:`PrimitiveCallData`; a ``stop`` event's ``data``
    names its ``termination_reason``. Other kinds carry free finite JSON (digests, counts), never
    paths or secrets.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(ge=0)
    event: TraceEventKind
    trace_id: TraceId
    t_sec: FiniteFloat = Field(ge=0.0)
    cell: int | None = Field(default=None, ge=0)
    data: dict[str, JsonValue] = Field(default_factory=lambda: {})

    @model_validator(mode="after")
    def _data_by_kind(self) -> Self:
        assert_finite_json(self.data, "data")
        if self.event == "primitive":
            PrimitiveCallData.model_validate(self.data)
        elif self.event == "stop":
            reason = self.data.get("termination_reason")
            if not isinstance(reason, str) or reason not in TERMINATION_REASONS:
                raise ValueError("a stop event names a termination_reason")
        return self


class ManifestPins(EvidencePins):
    """The pins of a run manifest (ADR-0024 D-5): a replay with a differing pin is refused.

    ``episode_snapshot_*`` pin the run-scoped in-memory episode rows (count and sha256 over the
    canonical rows ordered by ``episode_id``); ``registry_sha256`` and ``interpreter_version``
    pin the SDK; ``partition_id`` is :data:`CASP_PARTITION_ID_PATTERN`; ``model_revision`` is
    ``None`` for the mock tier; ``embedder_device`` is ``cpu`` for CaSP runs.
    """

    episode_snapshot_count: int = Field(ge=0)
    episode_snapshot_sha256: Sha256Hex
    registry_sha256: Sha256Hex
    interpreter_version: NonEmptyStr
    prompt_version: NonEmptyStr
    model_id: NonEmptyStr
    model_revision: NonEmptyStr | None = None
    options_sha256: Sha256Hex
    embedder_device: NonEmptyStr
    seed: int = Field(ge=0)
    partition_id: Annotated[str, StringConstraints(pattern=CASP_PARTITION_ID_PATTERN)]


class PolicyCell(BaseModel):
    """One generated program of a task (lite: the first cell and at most two repair cells).

    The source lives in the run directory as ``policies/<policy_id>.policy`` (never ``.py``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    cell: int = Field(ge=0)
    policy_id: Sha256Hex
    parent_policy_id: Sha256Hex | None = None
    origin: PolicyOrigin
    repair_round: int = Field(default=0, ge=0, le=2)
    source_bytes: int = Field(ge=0)

    @model_validator(mode="after")
    def _repair(self) -> Self:
        if (self.origin == "repair") != (self.repair_round > 0):
            raise ValueError("repair_round > 0 exactly for origin='repair'")
        if (self.origin == "repair") != (self.parent_policy_id is not None):
            raise ValueError("a repair cell names its parent_policy_id; no other cell does")
        return self


# --------------------------------------------------------------------------------------- tasks
class TaskRecord(BaseModel):
    """One evaluation task (a line of ``tasks.jsonl``; ADR-0024 D-9).

    Authored by the evaluator in English and Japanese before any generator code exists; every task
    is an instance of a ``template_id`` (statistics cluster by template). ``gold_ref`` is the
    sha256 of the independent gold file, ``scorer`` the scorer id, ``budget`` the (tightened)
    limits of the task.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: TaskId
    template_id: Annotated[str, StringConstraints(pattern=TASK_ID_PATTERN)]
    task_class: TaskClass
    text_en: ShortText
    text_ja: ShortText
    params: dict[str, JsonValue] = Field(default_factory=lambda: {})
    gold_ref: Sha256Hex
    scorer: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")]
    budget: Budget
    difficulty: TaskDifficulty | None = None

    @field_validator("params")
    @classmethod
    def _params(cls, v: dict[str, JsonValue]) -> dict[str, JsonValue]:
        return _check_params(v, "params")
