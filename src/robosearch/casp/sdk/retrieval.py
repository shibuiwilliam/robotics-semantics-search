"""Retrieval primitives ``search`` and ``similar`` (ADR-0024 D-4, D-13; P8-S2; spec 4.9.7).

Segment rankings reach a policy ONLY through the injected
:class:`~robosearch.casp.base.SearchPrimitiveHost` (the orchestrator, built by ``cli_casp`` with
the serving reranker and ``logger=None``): this module never reads an index, never calls a
backend ``recall`` and never ranks anything itself. What it adds is the closed-vocabulary front
door and the honesty bookkeeping:

* **Closed vocabularies.** ``filters`` names come from ``ALL_FILTERABLE_FIELDS`` (the 29 scalar
  fields plus ``mjcf_entities``; a bare name such as ``task_type`` resolves to ``params.task_type``
  when it is unambiguous), ``event`` tokens from ``PhysicsEventType``, ``profile`` from
  ``RankingProfile``, ``usecase`` from the preset registry, ``keep``/``vary``/``outcome`` from the
  variation vocabulary of ``search/variation.py``. The validated plan is a ``ParsedSearchPlan``
  (:func:`build_search_plan`); a bad name is an :class:`~.errors.SdkError` with close matches.
* **Caps.** ``top_k`` is at most ``CASP_SEARCH_MAX_TOP_K`` (200); a larger value is refused, never
  clamped. Both primitives are non-exhaustive (200 per leg, 300 fused): the call is noted in the
  run-level caveat accumulator (``env.provenance.note_call``) and the result carries
  ``Provenance(exhaustive=False, capped_at=200)``.
* **``within``.** An episode set, segment set, table, row, id or list of ids restricts the search.
  Up to :data:`WITHIN_HARD_FILTER_MAX_IDS` ids the host applies an exact ``episode_id`` (or
  ``segment_id``) ``in`` hard filter BEFORE top-k (``within_mode == "hard_filter"``); above it the
  host falls back to its ``candidate_filter`` post-filter of the fused top 300, which can return
  fewer hits than asked, even none, and the run gets the ``within_post_filter`` caveat. The mode
  choice is :func:`within_mode_for`, the single rule the host imports. The cap is conservative,
  not measured.
* **NMS (invariant 7).** The host's output is already through Temporal IoU NMS, result shaping and
  the top-K cut, so the returned set has ``nms_clean=True``. Set algebra (``union``, ``sort``)
  makes it unclean again and S1's operations then run :func:`make_nms_hook` before cutting,
  counting or presenting.

Side effects of a search (D-3): the orchestrator's reranker ``finalize`` writes feature-log rows
only when a logger is configured; ``cli_casp`` injects a reranker with ``logger=None`` and a test
of the wiring pins that the feature-log directory stays byte-identical. This module cannot
influence that, and it never imports a reranker or ``ltr``.

Imports: schemas, ``search.postprocess`` (NMS) and ``search.usecases`` (preset names) only; no
orchestrator, no index, no model.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

from pydantic import ValidationError

from robosearch.casp.base import HostSearchResult, SearchPrimitiveHost, WithinMode
from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    CASP_SEARCH_MAX_TOP_K,
    EPISODE_FIELDS,
    FILTER_ENUM_VALUES,
    CandidatePayload,
    EventQuery,
    FilterKind,
    ManifestMismatchError,
    OutcomeRelation,
    ParsedSearchPlan,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    SegmentType,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.postprocess import DEFAULT_NMS_IOU_THRESHOLD, nms_per_episode
from robosearch.search.usecases import default_usecases

from ._common import (
    as_int,
    as_items,
    as_str,
    as_str_list,
    episode_id_of,
    episode_ids_of,
    order_key,
    wrong_type,
)
from .env import PRIMITIVE_COST_CLASS, NmsHook, SdkEnv
from .errors import SdkError, close_matches, quote, scrub, unknown_name
from .values import MAX_ROWS, EpisodeSet, Provenance, Row, SegmentSet, Table

__all__ = [
    "DEFAULT_PROFILE",
    "MAX_EVENT_GAP",
    "MAX_EVENT_TOKENS",
    "MAX_FILTERS",
    "MAX_FILTER_VALUES",
    "MAX_TEXT_CHARS",
    "RETRIEVAL_COST_CLASS",
    "RETRIEVAL_PRIMITIVES",
    "WITHIN_HARD_FILTER_MAX_IDS",
    "build_retrieval_primitives",
    "build_search_plan",
    "make_nms_hook",
    "search",
    "similar",
    "within_mode_for",
]

Primitive = Callable[..., object]

RETRIEVAL_PRIMITIVES: Final[tuple[str, ...]] = ("search", "similar")

RETRIEVAL_COST_CLASS: Final[Mapping[str, str]] = {"search": "expensive", "similar": "expensive"}
"""Cost class charged per call. A search runs embedders, up to eight recall legs, fusion and a
rerank (hundreds of ms to seconds on ``bench-diverse``), so it is the most expensive class. The
P8-E1 registry must carry the same values; ``env.PRIMITIVE_COST_CLASS`` (S1) wins if it ever
lists them."""

WITHIN_HARD_FILTER_MAX_IDS: Final[int] = 256
"""Largest id count of ``within`` that is applied as an exact ``in`` hard filter before top-k.
Conservative and NOT measured (``in`` filters become one SQL ``IN`` list and one query-size
bound in the local backend); above it the host uses its ``candidate_filter`` post-filter."""

DEFAULT_PROFILE: Final[str] = RankingProfile.scene_discovery.value
MAX_TEXT_CHARS: Final[int] = 1000
MAX_FILTERS: Final[int] = 16
MAX_FILTER_VALUES: Final[int] = 256
MAX_EVENT_TOKENS: Final[int] = 8
MAX_EVENT_GAP: Final[int] = 50
_MAX_PER_EPISODE_CAP: Final[int] = 1000

_FILTER_OPS: Final[tuple[str, ...]] = ("gte", "lte", "eq", "in")
_BARE_FILTER_NAMES: Final[Mapping[str, str]] = {
    path.split(".", 1)[1]: path for path in ALL_FILTERABLE_FIELDS if "." in path
}
if len(_BARE_FILTER_NAMES) != sum(1 for p in ALL_FILTERABLE_FIELDS if "." in p) or set(
    _BARE_FILTER_NAMES
) & set(ALL_FILTERABLE_FIELDS):
    raise RuntimeError("bare filter names must be unique and distinct from the full paths")

_EPISODE_ONLY_NAMES: Final[frozenset[str]] = frozenset(
    {*EPISODE_FIELDS, "outcome", "family", "target_object", "material_class", "controller_style"}
)
_EPISODE_ONLY_HINT: Final[str] = (
    "this is an episode-level field, not indexed on segments: select the episodes with "
    "episodes(...) and pass them as within=; objects are filterable as mjcf_entities"
)
_VARIATION_AXES: Final[tuple[str, ...]] = tuple(a.value for a in VariationAxis)
_OUTCOMES: Final[tuple[str, ...]] = tuple(o.value for o in OutcomeRelation)
_PROFILES: Final[tuple[str, ...]] = tuple(p.value for p in RankingProfile)
_EVENT_TOKENS: Final[tuple[str, ...]] = tuple(t.value for t in PhysicsEventType)
_SEGMENT_TYPES: Final[tuple[str, ...]] = tuple(t.value for t in SegmentType)


# ----------------------------------------------------------------------------- the within rule
def within_mode_for(n_ids: int | None) -> WithinMode:
    """How ``within`` with ``n_ids`` ids is applied: ``none`` (not given), ``hard_filter`` (at most
    :data:`WITHIN_HARD_FILTER_MAX_IDS` ids) or ``post_filter`` (more). The host implementation
    imports this rule so that the cap lives in one place."""
    if n_ids is None:
        return "none"
    return "hard_filter" if n_ids <= WITHIN_HARD_FILTER_MAX_IDS else "post_filter"


# ------------------------------------------------------------------------------ NMS hook (S1)
def make_nms_hook(iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD) -> NmsHook:
    """The hook ``SdkEnv.open(..., nms=...)`` needs: per-episode Temporal IoU NMS of an unclean
    segment set (``search.postprocess.nms_per_episode`` on the segment intervals, candidates in
    set order, so a ``union`` keeps the first operand's hits first). The result is ``nms_clean``
    with the provenance of its input."""

    def hook(segments: SegmentSet) -> SegmentSet:
        kept = nms_per_episode(segments.candidates, iou_threshold=iou_threshold)
        return SegmentSet.build(kept, nms_clean=True, provenance=segments.provenance)

    return hook


# ------------------------------------------------------------------------------ small parsers
def _begin(env: SdkEnv, primitive: str) -> None:
    """Deadline check and the call charge (the cost class comes from S1's table when it has one)."""
    env.meter.check_deadline()
    cost = PRIMITIVE_COST_CLASS.get(primitive, RETRIEVAL_COST_CLASS[primitive])
    env.meter.charge_call(cost)


def _validation_text(error: ValidationError) -> str:
    first = error.errors(include_url=False)[0] if error.errors() else None
    if first is None:
        return "invalid value"
    message = str(first.get("msg", "invalid value"))
    return scrub(message.removeprefix("Value error, "), 300)


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = as_str("search", "text", value).strip()
    if not text:
        raise wrong_type("search", "text", "a non-empty string or None", value)
    if len(text) > MAX_TEXT_CHARS:
        raise SdkError(
            "OutOfRange",
            f"search: text has {len(text)} characters, the cap is {MAX_TEXT_CHARS}",
            "use a short phrase; put exact conditions into filters= and event=",
        )
    return text


def _top_k(primitive: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise wrong_type(primitive, "top_k", "an integer", value)
    if value < 1:
        raise SdkError("OutOfRange", f"{primitive}: top_k must be at least 1")
    if value > CASP_SEARCH_MAX_TOP_K:
        raise SdkError(
            "OutOfRange",
            f"{primitive}: top_k {value} is above the cap of {CASP_SEARCH_MAX_TOP_K}",
            f"a search returns at most {CASP_SEARCH_MAX_TOP_K} hits (it is never exhaustive); "
            "narrow it with filters= or within= instead of asking for more",
        )
    return value


def _max_per_episode(primitive: str, value: object) -> int | None:
    if value is None:
        return None
    return as_int(primitive, "max_per_episode", value, minimum=1, maximum=_MAX_PER_EPISODE_CAP)


def _profile(value: object) -> RankingProfile:
    name = as_str("search", "profile", value)
    if name not in _PROFILES:
        raise unknown_name("ranking profile", name, _PROFILES, code="UnknownValue")
    return RankingProfile(name)


def _usecase(value: object) -> str | None:
    if value is None:
        return None
    name = as_str("search", "usecase", value)
    try:
        known = default_usecases().names
    except ValueError as error:
        raise SdkError(
            "SearchFailed", f"search: the use-case presets cannot be read: {error}"
        ) from None
    if name not in known:
        raise unknown_name("usecase", name, known, code="UnknownValue")
    return name


# --------------------------------------------------------------------------------------- event
def _event_token(value: object) -> PhysicsEventType:
    name = as_str("search", "event", value).strip()
    for candidate in (name, name.upper()):
        if candidate in _EVENT_TOKENS:
            return PhysicsEventType(candidate)
    raise unknown_name("event token", name, _EVENT_TOKENS, code="UnknownValue")


def _parse_event(value: object) -> EventQuery | None:
    """``event`` is a token, a list of tokens, or ``{"tokens": [...], "max_gap": n, "ordered": b}``.

    Defaults are those of ``EventQuery`` (``max_gap`` 2 intervening tokens per adjacent pair,
    ``ordered`` true).
    """
    if value is None:
        return None
    max_gap: int | None = None
    ordered: bool | None = None
    raw: object = value
    if isinstance(value, dict):
        spec = cast("dict[object, object]", value)
        allowed = ("tokens", "max_gap", "ordered")
        for key in spec:
            if not isinstance(key, str) or key not in allowed:
                close = close_matches(str(key), allowed)
                hint = (f"did you mean {', '.join(close)}? " if close else "") + (
                    f"keys: {', '.join(allowed)}"
                )
                raise SdkError("UnknownArgument", f"search: event has no key {quote(key)}", hint)
        if "tokens" not in spec:
            raise SdkError("BadArgument", "search: event needs a 'tokens' list")
        raw = spec["tokens"]
        if "max_gap" in spec:
            max_gap = as_int(
                "search", "event max_gap", spec["max_gap"], minimum=0, maximum=MAX_EVENT_GAP
            )
        if "ordered" in spec:
            flag = spec["ordered"]
            if not isinstance(flag, bool):
                raise wrong_type("search", "event ordered", "true or false", flag)
            ordered = flag
    items: list[object] = [raw] if isinstance(raw, str) else _ordered_tokens(raw)
    if not items or len(items) > MAX_EVENT_TOKENS:
        raise SdkError("BadArgument", f"search: event needs 1 to {MAX_EVENT_TOKENS} tokens")
    tokens = tuple(_event_token(item) for item in items)
    kwargs: dict[str, object] = {"tokens": tokens}
    if max_gap is not None:
        kwargs["max_gap"] = max_gap
    if ordered is not None:
        kwargs["ordered"] = ordered
    try:
        return EventQuery.model_validate(kwargs)
    except ValidationError as error:
        raise SdkError("BadEvent", f"search: {_validation_text(error)}") from None


def _ordered_tokens(value: object) -> list[object]:
    if isinstance(value, list | tuple):
        return list(cast("Sequence[object]", value))
    raise wrong_type("search", "event", "a token, a list of tokens or a dict", value)


# ------------------------------------------------------------------------------------ filters
def _resolve_filter_name(name: str) -> str:
    if name in ALL_FILTERABLE_FIELDS:
        return name
    full = _BARE_FILTER_NAMES.get(name)
    if full is not None:
        return full
    if name in _EPISODE_ONLY_NAMES:
        raise SdkError(
            "UnknownField", f"search: {quote(name)} is not a segment filter", _EPISODE_ONLY_HINT
        )
    options = [*ALL_FILTERABLE_FIELDS, *_BARE_FILTER_NAMES]
    close = close_matches(name, options)
    hint = (f"did you mean {', '.join(close)}? " if close else "") + (
        "a bare name such as task_type means params.task_type; fields: "
        + ", ".join(ALL_FILTERABLE_FIELDS)
    )
    raise SdkError("UnknownField", f"search: no filter field {quote(name)}", hint)


def _filter_scalar(path: str, value: object) -> str | int | float | bool:
    if isinstance(value, str | bool | int | float):
        return value
    raise wrong_type("search", f"filter {path}", "a string, number or boolean", value)


def _filter_values(path: str, value: object) -> list[str | int | float | bool]:
    if isinstance(value, str):
        items: list[object] = [value]
    else:
        listed = as_items(value)
        if listed is None:
            raise wrong_type("search", f"filter {path}", "a list of values", value)
        items = listed
    if isinstance(value, set | frozenset):
        items.sort(key=lambda v: order_key(v if isinstance(v, str | bool | int | float) else None))
    if not items or len(items) > MAX_FILTER_VALUES:
        raise SdkError(
            "BadArgument", f"search: filter {path} needs 1 to {MAX_FILTER_VALUES} values"
        )
    return [_filter_scalar(path, v) for v in items]


def _filter_spec(path: str, value: object) -> dict[str, object]:
    """The ``RangeFilter`` keyword form of one ``filters`` entry (scalar = eq, list = in, dict =
    operators ``gte``, ``lte``, ``eq``, ``in``)."""
    spec: dict[str, object] = {"field": path}
    if isinstance(value, dict):
        ops = cast("dict[object, object]", value)
        if not ops:
            raise SdkError("BadArgument", f"search: filter {path} has no operator")
        for key, operand in ops.items():
            name = "in" if key == "in_" else key
            if not isinstance(name, str) or name not in _FILTER_OPS:
                raise unknown_name("filter operator", str(key), _FILTER_OPS, code="UnknownValue")
            spec[name] = (
                _filter_values(path, operand) if name == "in" else _filter_scalar(path, operand)
            )
        return spec
    if isinstance(value, str | bool | int | float):
        spec["eq"] = value
        return spec
    if value is None:
        raise SdkError("WrongType", f"search: filter {path} cannot be null")
    spec["in"] = _filter_values(path, value)
    return spec


def _check_enum_values(path: str, spec: Mapping[str, object]) -> None:
    members = FILTER_ENUM_VALUES.get(path)
    if members is None:
        return
    values: list[object] = []
    if "eq" in spec:
        values.append(spec["eq"])
    if "in" in spec:
        values.extend(cast("list[object]", spec["in"]))
    for v in values:
        if isinstance(v, str) and v not in members:
            raise unknown_name("value", v, sorted(members), code="UnknownValue")


def _parse_filters(value: object) -> tuple[RangeFilter, ...]:
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise wrong_type("search", "filters", "a dict of field -> value", value)
    entries = cast("dict[object, object]", value)
    if len(entries) > MAX_FILTERS:
        raise SdkError("BadArgument", f"search: at most {MAX_FILTERS} filters")
    out: list[RangeFilter] = []
    seen: set[str] = set()
    for key, operand in entries.items():
        if not isinstance(key, str):
            raise wrong_type("search", "filter field", "a string", key)
        path = _resolve_filter_name(key)
        if path in seen:
            raise SdkError("BadArgument", f"search: the field {path} is filtered twice")
        seen.add(path)
        spec = _filter_spec(path, operand)
        _check_enum_values(path, spec)
        try:
            out.append(RangeFilter.model_validate(spec))
        except ValidationError as error:
            kind = ALL_FILTERABLE_FIELDS[path]
            hint = (
                f"{path} is numeric: use a number, a list of numbers or {{'gte': a, 'lte': b}}"
                if kind is FilterKind.numeric
                else f"{path} is a {kind.value} field: use a value, a list of values, eq or in"
            )
            raise SdkError(
                "BadFilter", f"search: filter {path}: {_validation_text(error)}", hint
            ) from None
    return tuple(out)


# ------------------------------------------------------------------------------------- the plan
def build_search_plan(
    *,
    text: object = None,
    filters: object = None,
    event: object = None,
    profile: object = DEFAULT_PROFILE,
) -> ParsedSearchPlan:
    """The validated ``ParsedSearchPlan`` of ``search`` arguments (closed vocabularies only).

    The host receives the plan's ``hard_filters`` and ``event_query`` plus the text; soft boosts,
    vector queries and waveforms are never produced from a policy.
    """
    query = _optional_text(text)
    hard = _parse_filters(filters)
    event_query = _parse_event(event)
    ranking = _profile(profile)
    try:
        return ParsedSearchPlan(
            hard_filters=hard,
            lexical_query=query,
            event_query=event_query,
            ranking_profile=ranking,
        )
    except ValidationError as error:
        raise SdkError("BadPlan", f"search: {_validation_text(error)}") from None


# ------------------------------------------------------------------------------------- within
@dataclass(frozen=True, slots=True)
class _Within:
    kind: Literal["episode", "segment"]
    ids: tuple[str, ...]  # sorted, distinct (set iteration order must not matter)
    unknown: int  # episode ids that are not in the run's snapshot


def _within_ids(value: object) -> tuple[Literal["episode", "segment"], list[str]]:
    if isinstance(value, EpisodeSet | SegmentSet | Table):
        return "episode", episode_ids_of("search", "within", value)
    raw: list[object]
    if isinstance(value, Row | str):
        raw = [value]
    else:
        listed = as_items(value)
        if listed is None:
            raise wrong_type(
                "search",
                "within",
                "an episode set, a segment set, a table, a row, an id or a list of ids",
                value,
            )
        raw = listed
    if len(raw) > MAX_ROWS:
        raise SdkError("RowCap", f"search: within has {len(raw)} ids, the cap is {MAX_ROWS}")
    episode_ids: list[str] = []
    segment_ids: list[str] = []
    for item in raw:
        if isinstance(item, str) and item:
            (segment_ids if ":" in item else episode_ids).append(item)
            continue
        one = episode_id_of(item)
        if one is None or isinstance(item, str):
            raise wrong_type("search", "within", "episode ids, segment ids or rows", item)
        episode_ids.append(one)
    if episode_ids and segment_ids:
        raise SdkError(
            "BadArgument",
            "search: within mixes episode ids and segment ids",
            "pass either episode ids or segment ids, not both",
        )
    return ("segment", segment_ids) if segment_ids else ("episode", episode_ids)


def _resolve_within(env: SdkEnv, value: object) -> _Within | None:
    if value is None:
        return None
    kind, ids = _within_ids(value)
    distinct = tuple(sorted(set(ids)))
    unknown = sum(1 for i in distinct if env.snapshot.row(i) is None) if kind == "episode" else 0
    return _Within(kind, distinct, unknown)


# ------------------------------------------------------------------------------- host plumbing
def _need_host(env: SdkEnv, primitive: str) -> SearchPrimitiveHost:
    if env.host is None:
        raise SdkError(
            "Unavailable",
            f"{primitive} is not available in this run (no search host)",
            "use episodes(), twins() and the other catalog primitives",
        )
    return env.host


def _call_host(primitive: str, call: Callable[[], HostSearchResult]) -> HostSearchResult:
    """Run a host call; orchestrator failures become scrubbed :class:`SdkError` (no paths).

    Only value, lookup, runtime and OS errors are converted: the runtime's budget and stop
    exceptions are none of these and pass through.
    """
    try:
        return call()
    except SdkError:
        raise
    except ManifestMismatchError as error:
        raise SdkError(
            "ManifestMismatch",
            f"{primitive}: the index does not match this run: {scrub(str(error), 300)}",
            "the corpus and the index must come from the same build",
        ) from None
    except LookupError as error:
        raise SdkError(
            "UnknownSegment",
            f"{primitive}: {scrub(str(error), 300)}",
            "use a segment from a search result or from segments_of",
        ) from None
    except ValueError as error:
        raise SdkError("SearchRefused", f"{primitive}: {scrub(str(error), 300)}") from None
    except OSError as error:
        raise SdkError(
            "SearchFailed", f"{primitive}: the index could not be read ({type(error).__name__})"
        ) from None
    except RuntimeError as error:
        raise SdkError(
            "SearchFailed", f"{primitive}: the search failed: {scrub(str(error), 300)}"
        ) from None


def _check_result(
    primitive: str, result: HostSearchResult, top_k: int, expected_mode: WithinMode
) -> tuple[CandidatePayload, ...]:
    if len(result.candidates) > top_k:
        raise SdkError(
            "HostContract", f"{primitive}: the host returned {len(result.candidates)} > top_k hits"
        )
    if (result.within_mode == "none") != (expected_mode == "none"):
        raise SdkError(
            "HostContract",
            f"{primitive}: the host reported within mode {result.within_mode!r}, "
            f"expected {expected_mode!r}",
        )
    return result.candidates


def _result_set(
    env: SdkEnv,
    primitive: str,
    result: HostSearchResult,
    candidates: Sequence[CandidatePayload],
    *,
    top_k: int,
    notes: Sequence[str],
) -> SegmentSet:
    env.meter.charge_rows(len(candidates))
    shown = [
        f"n_fused={result.n_fused}",
        f"n_fused_before_filter={result.n_fused_before_filter}",
    ]
    all_notes = [*notes, ", ".join(shown)]
    if not candidates:
        all_notes.append("no hits: relax the filters or the text, or search a larger scope")
    elif len(candidates) < top_k:
        all_notes.append(f"{len(candidates)} hits for top_k={top_k} (no back-fill)")
    prov = Provenance((primitive,), exhaustive=False, capped_at=CASP_SEARCH_MAX_TOP_K).with_notes(
        *all_notes
    )
    return SegmentSet.build(candidates, nms_clean=True, provenance=prov)


# ------------------------------------------------------------------------------------- search
def search(
    env: SdkEnv,
    text: object = None,
    filters: object = None,
    event: object = None,
    profile: object = DEFAULT_PROFILE,
    usecase: object = None,
    top_k: object = 50,
    within: object = None,
    max_per_episode: object = None,
) -> SegmentSet:
    """Search segments through the orchestrator (NOT exhaustive: at most 200 hits, never complete).

    ``text`` is a short natural-language phrase; ``filters`` maps segment fields to a value
    (equal), a list (any of) or ``{"gte": a, "lte": b}``; ``event`` is a list of physics event
    tokens (or ``{"tokens": [...], "max_gap": 2, "ordered": True}``); ``profile`` and ``usecase``
    pick the ranking profile and a preset (with a ``usecase`` the default profile is left to the
    preset); ``within`` restricts the search to some episodes (an exact hard filter up to
    :data:`WITHIN_HARD_FILTER_MAX_IDS` ids, else a post-filter that can return fewer hits, even
    none); ``max_per_episode`` caps hits per episode. The returned set is already NMS-clean and in
    displayed order.
    """
    _begin(env, "search")
    plan = build_search_plan(text=text, filters=filters, event=event, profile=profile)
    preset = _usecase(usecase)
    k = _top_k("search", top_k)
    cap = _max_per_episode("search", max_per_episode)
    scope = _resolve_within(env, within)
    if (
        plan.lexical_query is None
        and not plan.hard_filters
        and plan.event_query is None
        and scope is None
    ):
        raise SdkError(
            "EmptyQuery",
            "search needs at least one of text, filters, event or within",
            "for a plain list of episodes use episodes()",
        )
    notes: list[str] = []
    host = _need_host(env, "search")
    if scope is not None and not scope.ids:
        env.provenance.note_call("search", exhaustive=False)
        env.meter.charge_rows(0)
        empty = Provenance(
            ("search",), exhaustive=False, capped_at=CASP_SEARCH_MAX_TOP_K
        ).with_notes("within is empty: nothing can match")
        return SegmentSet.build((), nms_clean=True, provenance=empty)
    if plan.lexical_query is not None and not host.embedders_available:
        notes.append("no embedders in this run: the text is matched lexically only")
    if scope is not None:
        mode = within_mode_for(len(scope.ids))
        notes.append(
            f"within: {len(scope.ids)} {scope.kind} ids as "
            + ("an exact hard filter" if mode == "hard_filter" else "a post-filter")
        )
        if scope.unknown:
            notes.append(f"within: {scope.unknown} ids are not episodes of this run")
    expected: WithinMode = "none" if scope is None else within_mode_for(len(scope.ids))
    chosen = (
        None
        if preset is not None and plan.ranking_profile.value == DEFAULT_PROFILE
        else plan.ranking_profile
    )
    env.provenance.note_call("search", exhaustive=False)
    result = _call_host(
        "search",
        lambda: host.search(
            text=plan.lexical_query,
            filters=plan.hard_filters,
            event=plan.event_query,
            profile=chosen,
            usecase=preset,
            top_k=k,
            max_per_episode=cap,
            within_episode_ids=scope.ids if scope is not None and scope.kind == "episode" else None,
            within_segment_ids=scope.ids if scope is not None and scope.kind == "segment" else None,
        ),
    )
    candidates = _check_result("search", result, k, expected)
    if result.within_mode == "post_filter":
        env.provenance.note_within_post_filter()
        notes.append(
            "within was a post-filter of the fused top 300: "
            f"{result.n_fused_before_filter} fused, {result.n_fused} kept"
        )
    return _result_set(env, "search", result, candidates, top_k=k, notes=notes)


# ------------------------------------------------------------------------------------ similar
def _segment_id(env: SdkEnv, value: object) -> str:
    if isinstance(value, Row):
        if not value.has("segment_id"):
            raise wrong_type("similar", "segment", "a segment row or a segment id", value)
        cell = value.get("segment_id")
        text = cell if isinstance(cell, str) else ""
    elif isinstance(value, str):
        text = value
    elif isinstance(value, SegmentSet):
        raise SdkError(
            "WrongType",
            "similar: segment must be one segment, not a set",
            "pass one row of the set, e.g. similar(take(hits, 1)[0])",
        )
    else:
        raise wrong_type("similar", "segment", "a segment row or a segment id", value)
    parts = text.split(":")
    ok = (
        len(parts) == 3
        and parts[1] in _SEGMENT_TYPES
        and parts[2].isdigit()
        and env.snapshot.row(parts[0]) is not None
    )
    if not ok:
        raise SdkError(
            "UnknownSegment",
            f"similar: {quote(text)} is not a segment of this run",
            "use a row of a search result or of segments_of(...), or its segment_id",
        )
    return text


def _axes(name: str, value: object) -> tuple[VariationAxis, ...]:
    if value is None:
        return ()
    out: list[VariationAxis] = []
    for axis in as_str_list("similar", name, value, limit=len(_VARIATION_AXES)):
        if axis not in _VARIATION_AXES:
            raise unknown_name("axis", axis, _VARIATION_AXES, code="UnknownValue")
        out.append(VariationAxis(axis))
    return tuple(out)


def _variation(keep: object, vary: object, outcome: object) -> VariationRequest:
    relation = "any" if outcome is None else as_str("similar", "outcome", outcome)
    if relation not in _OUTCOMES:
        raise unknown_name("outcome", relation, _OUTCOMES, code="UnknownValue")
    try:
        return VariationRequest(
            keep=_axes("keep", keep), vary=_axes("vary", vary), outcome=OutcomeRelation(relation)
        )
    except ValidationError as error:
        raise SdkError("BadVariation", f"similar: {_validation_text(error)}") from None


def similar(
    env: SdkEnv,
    segment: object,
    keep: object = None,
    vary: object = None,
    outcome: object = "any",
    top_k: object = 50,
    max_per_episode: object = None,
) -> SegmentSet:
    """Segments similar to one segment (NOT exhaustive: at most 200 hits), never the segment itself.

    ``segment`` is one row of a segment set or a segment id. ``keep`` and ``vary`` list axes from
    ``robot_model``, ``task_type``, ``object``, ``task_success``, ``friction_bin``, ``mass_bin``
    (kept axes must stay equal to the seed's, varied axes must differ); ``outcome`` is ``same``,
    ``opposite`` or ``any`` relative to the seed's ``task_success``. The returned set is already
    NMS-clean and in displayed order.
    """
    _begin(env, "similar")
    seed = _segment_id(env, segment)
    variation = _variation(keep, vary, outcome)
    k = _top_k("similar", top_k)
    cap = _max_per_episode("similar", max_per_episode)
    host = _need_host(env, "similar")
    env.provenance.note_call("similar", exhaustive=False)
    result = _call_host(
        "similar",
        lambda: host.similar(seed, top_k=k, variation=variation, usecase=None, max_per_episode=cap),
    )
    candidates = _check_result("similar", result, k, "none")
    return _result_set(env, "similar", result, candidates, top_k=k, notes=())


# ----------------------------------------------------------------------------------- the build
def _bind(name: str, function: Callable[..., object]) -> Primitive:
    """Bind the call first so a wrong argument list is an ``SdkError`` with hints, not a Python
    ``TypeError`` (the same behaviour as the guard of the S1 primitives)."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def call(*args: object, **kwargs: object) -> object:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError as error:
            known = list(signature.parameters)
            unknown = [k for k in kwargs if k not in known]
            if unknown:
                close = close_matches(unknown[0], known)
                hint = (f"did you mean {', '.join(close)}? " if close else "") + (
                    f"parameters: {', '.join(known)}"
                )
                raise SdkError(
                    "UnknownArgument", f"{name}: no parameter {quote(unknown[0])}", hint
                ) from None
            raise SdkError(
                "BadArguments", f"{name}: {scrub(str(error), 200)}", f"signature: {name}{signature}"
            ) from None
        return function(*bound.args, **bound.kwargs)

    return call


def build_retrieval_primitives(env: SdkEnv) -> dict[str, Primitive]:
    """``search`` and ``similar`` bound to ``env`` (merged by ``build_primitives``)."""
    return {
        "search": _bind("search", functools.partial(search, env)),
        "similar": _bind("similar", functools.partial(similar, env)),
    }
