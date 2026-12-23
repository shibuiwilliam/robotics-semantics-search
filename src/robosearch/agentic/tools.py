"""The four read-only RoboSearch tools of arm ``t`` (ADR-0023 addendum A-21 "Tools").

:class:`RoboSearchToolbox` implements ``agentic.base.AgentToolbox``; :class:`EmptyToolbox` is arm
``n``. Each result is plain text of at most ``result_max_tokens`` (estimated, rows are dropped from
the end until it fits) built from the **whitelisted** fields only (:data:`ROW_FIELDS`): no URIs, no
paths, no arrays, no other segment fields.

Leakage guard (A-21), as far as this module is concerned:

* **closed references**: ``similar_to_current.reference`` and ``get_episode_facts.episode_id`` must
  be ids that an earlier tool result of the SAME run returned (``AgentRunState.returned_ids``);
* **exclusion set** (defence in depth): rows of episodes in :class:`ExclusionSet` (the current
  instance) are dropped before serialisation. Its ids half is the live check; its digest half is
  EMPTY BY CONSTRUCTION, because the agent scenes are redrawn until they differ from every corpus
  scene digest (guard 1), so no corpus row can carry the digest of the current instance;
* **closed references only for rows the model saw**: a row dropped by the token cap does not add its
  ids to ``returned_ids``;
* **min group size**: ``outcome_stats`` returns "too few cases" below ``min_group_n``;
* the corpus is read-only: this module only reads the catalog and runs searches.

The tools read the corpus the run names (default ``bench-diverse``); they never see the physics
outcome of the agent's own attempts (that lives in the sealed files this module cannot open).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol, runtime_checkable

from pydantic import BaseModel, JsonValue, ValidationError

from robosearch.agentic.base import AgentRunState
from robosearch.providers.base import ERToolCall, ERToolDeclaration, ERToolResult
from robosearch.schemas import (
    CandidatePayload,
    OutcomeRelation,
    ParsedSearchPlan,
    RangeFilter,
    ResultShaping,
    SegmentDocument,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
    object_entity,
)
from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.er import (
    AgentOutcomeFilter,
    GetEpisodeFactsArgs,
    OutcomeStatsArgs,
    SearchPastCasesArgs,
    SimilarToCurrentArgs,
)
from robosearch.search.orchestrator import ExampleSegmentNotFoundError, SearchError
from robosearch.search.usecases import UseCaseRegistry, preset_shaping

__all__ = [
    "FACT_FIELDS",
    "FAILURE_PRESET",
    "KNOB_FIELDS",
    "RECALL_PRESET",
    "ROW_FIELDS",
    "STATS_FIELDS",
    "CaseSearcher",
    "CatalogReader",
    "EmptyToolbox",
    "ExclusionSet",
    "RoboSearchToolbox",
    "ToolLimits",
    "estimate_tokens",
]

FAILURE_PRESET: Final[str] = "qa_failure_triage"
RECALL_PRESET: Final[str] = "device_recall"
KNOB_FIELDS: Final[tuple[str, ...]] = (
    "grasp_strength",
    "approach_speed_mps",
    "lift_speed_mps",
    "ik_gain_per_sec",
)
ROW_FIELDS: Final[tuple[str, ...]] = (
    "case_id",
    "episode_id",
    "scenario",
    "robot",
    "shape",
    "material",
    "style",
    "outcome",
    "failure_mode",
    "events",
    *KNOB_FIELDS,
    "mass_kg",
    "friction",
    "caption",
)
"""The only fields of a search result row (guard 4); ``episode_id`` is the id that
``get_episode_facts`` accepts (closed reference), ``case_id`` is the segment id."""
FACT_FIELDS: Final[tuple[str, ...]] = (
    "episode_id",
    "scenario",
    "robot",
    "shape",
    "material",
    "style",
    "outcome",
    "failure_mode",
    "events",
    *KNOB_FIELDS,
    "mass_kg",
    "friction",
    "duration_sec",
)
"""The only fields of a ``get_episode_facts`` result."""
STATS_FIELDS: Final[tuple[str, ...]] = ("n", "success_rate", "failure_modes", "success_knob_means")
"""The only fields of an ``outcome_stats`` result."""
_NA: Final[str] = "n/a"
_FAILURE_KINDS: Final[frozenset[str]] = frozenset(
    {"failure", "slip", "drop", "collision", "timeout"}
)
_MAX_EVENT_TOKENS: Final[int] = 30


def estimate_tokens(text: str) -> int:
    """A conservative token estimate (3 characters per token) used for the 600 token cap."""
    return math.ceil(len(text) / 3)


@dataclass(frozen=True, slots=True)
class ToolLimits:
    """Numbers of ``configs/agentic/er_agent.yaml`` ``tools:`` the toolbox needs."""

    result_max_tokens: int = 600
    min_group_n: int = 5
    caption_max_words: int = 40
    max_top_k: int = 5
    corpus_run_id: str = "bench-diverse"


@dataclass(frozen=True, slots=True)
class ExclusionSet:
    """Episodes the tools must never return (A-21 guard 2): ids and scene digests of the
    current instance.

    The DIGEST half (``params_sha256s``) is empty by construction: the harness redraws an agent
    scene until its digest differs from every corpus scene digest (guard 1), so no corpus episode
    can carry the digest of the current instance. It is applied anyway (defence in depth); the id
    half is the live check.
    """

    episode_ids: frozenset[str] = frozenset()
    params_sha256s: frozenset[str] = frozenset()

    def hides(self, episode_id: str, digest: str | None) -> bool:
        return episode_id in self.episode_ids or (
            digest is not None and digest in self.params_sha256s
        )


class _CandidatesLike(Protocol):
    @property
    def candidates(self) -> Sequence[CandidatePayload]: ...


@runtime_checkable
class CaseSearcher(Protocol):
    """The part of ``search.orchestrator.SearchOrchestrator`` the tools use (RRF, no reranker)."""

    @property
    def usecases(self) -> UseCaseRegistry: ...

    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        top_k: int | None = None,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
    ) -> _CandidatesLike: ...

    def similar_to_segment(
        self,
        segment_id: str,
        *,
        top_k: int | None = None,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
        variation: VariationRequest | None = None,
    ) -> _CandidatesLike: ...


@runtime_checkable
class CatalogReader(Protocol):
    """The part of ``storage.catalog.Catalog`` the tools use (read-only)."""

    def get_episode(self, episode_id: str) -> EpisodeRecord | None: ...

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]: ...

    def segments_of(self, episode_id: str) -> list[SegmentDocument]: ...


class _ToolInputError(ValueError):
    """A model mistake the toolbox answers with an error result."""


class EmptyToolbox:
    """Arm ``n``: no tools."""

    @property
    def declarations(self) -> tuple[ERToolDeclaration, ...]:
        return ()

    def execute(self, call: ERToolCall, run_state: AgentRunState) -> ERToolResult:
        del run_state
        return ERToolResult(
            call_id=call.call_id,
            name=call.name,
            text=f"Error: unknown tool {call.name!r}.",
            is_error=True,
        )


def _fmt(value: float | None) -> str:
    return _NA if value is None or not math.isfinite(value) else f"{value:.3g}"


def _words(text: str, limit: int) -> str:
    parts = text.split()
    clipped = " ".join(parts[:limit]) + (" ..." if len(parts) > limit else "")
    return clipped.replace("|", "/").replace("=", ":")


def _num(params: dict[str, JsonValue], key: str) -> float | None:
    value = params.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _str(params: dict[str, JsonValue], key: str) -> str | None:
    value = params.get(key)
    return value if isinstance(value, str) and value else None


def _outcome(success: bool, failure_mode: str) -> tuple[str, str]:
    return ("success", "none") if success else ("failure", failure_mode)


@dataclass(slots=True)
class _Fields:
    """Field name -> text, rendered in a fixed order."""

    order: tuple[str, ...]
    values: dict[str, str] = field(default_factory=lambda: {})

    def render(self) -> str:
        return " | ".join(f"{k}={self.values.get(k, _NA)}" for k in self.order)


def _common_fields(
    episode_id: str,
    episode: EpisodeRecord | None,
    segment: SegmentDocument | None,
    values: dict[str, str],
) -> None:
    params = episode.controller_params if episode is not None else {}
    seg = segment.params if segment is not None else None
    robot = episode.robot_model if episode is not None else (seg.robot_model if seg else None)
    scenario = episode.task_type if episode is not None else (seg.task_type if seg else None)
    mass = episode.object_mass_kg if episode is not None else (seg.object_mass_kg if seg else None)
    friction = (
        episode.surface_friction if episode is not None else (seg.surface_friction if seg else None)
    )
    success: bool | None = (
        episode.task_success if episode is not None else (seg.task_success if seg else None)
    )
    mode = (
        episode.failure_mode.value
        if episode is not None
        else (seg.failure_mode.value if seg else None)
    )
    shape = _str(params, "target_object")
    if shape is None and segment is not None:
        entity = object_entity(segment.mjcf_entities)
        shape = None if entity is None else entity.removeprefix("object_")
    values["episode_id"] = episode_id
    values["scenario"] = scenario or _NA
    values["robot"] = robot or _NA
    values["shape"] = shape or _NA
    values["material"] = _str(params, "material_class") or _NA
    values["style"] = _str(params, "controller_style") or _NA
    if success is not None and mode is not None:
        values["outcome"], values["failure_mode"] = _outcome(success, mode)
    for knob in KNOB_FIELDS:
        values[knob] = _fmt(_num(params, knob))
    values["mass_kg"] = _fmt(mass)
    values["friction"] = _fmt(friction)


def _derive_outcome_filters(outcome: AgentOutcomeFilter | None) -> list[RangeFilter]:
    if outcome is None:
        return []
    if outcome == "success":
        return [RangeFilter(field="params.task_success", eq=True)]
    if outcome == "failure":
        return [RangeFilter(field="params.task_success", eq=False)]
    return [RangeFilter(field="params.failure_mode", eq=outcome)]


class RoboSearchToolbox:
    """Arm ``t``: ``search_past_cases``, ``similar_to_current``, ``outcome_stats`` and
    ``get_episode_facts`` over one corpus (see the module docstring).

    ``declarations`` are the four search declarations of ``AgentConfig.search_declarations()``.
    ``digest_of`` maps a catalog episode to its scene digest for the exclusion set (default: the
    ``params_sha256`` entry of ``controller_params`` if there is one).
    """

    def __init__(
        self,
        *,
        searcher: CaseSearcher,
        catalog: CatalogReader,
        declarations: Sequence[ERToolDeclaration],
        limits: ToolLimits = ToolLimits(),
        exclusion: ExclusionSet = ExclusionSet(),
        digest_of: Callable[[EpisodeRecord], str | None] | None = None,
    ) -> None:
        self._searcher = searcher
        self._catalog = catalog
        self._declarations = tuple(declarations)
        self._limits = limits
        self._exclusion = exclusion
        self._digest_of = digest_of or _default_digest
        self._handlers: dict[str, Callable[[ERToolCall, AgentRunState], str]] = {
            "search_past_cases": self._search_past_cases,
            "similar_to_current": self._similar_to_current,
            "outcome_stats": self._outcome_stats,
            "get_episode_facts": self._get_episode_facts,
        }
        names = {d.name for d in self._declarations}
        if names != set(self._handlers):
            raise ValueError(f"declarations must be exactly the four tools, got {sorted(names)}")

    @property
    def declarations(self) -> tuple[ERToolDeclaration, ...]:
        return self._declarations

    # ----------------------------------------------------------------------------- dispatch
    def execute(self, call: ERToolCall, run_state: AgentRunState) -> ERToolResult:
        run_state.tool_calls_used += 1
        handler = self._handlers.get(call.name)
        try:
            if handler is None:
                raise _ToolInputError(f"unknown tool {call.name!r}")
            text = handler(call, run_state)
        except _ToolInputError as exc:
            return self._result(call, f"Error: {exc}", error=True)
        except ValidationError as exc:
            detail = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'arguments'}: {e['msg']}"
                for e in exc.errors()
            )
            return self._result(call, f"Error: invalid arguments: {detail}"[:400], error=True)
        except (ExampleSegmentNotFoundError, LookupError):
            return self._result(call, "Error: no such case in the database.", error=True)
        except (ValueError, SearchError) as exc:
            return self._result(call, f"Error: {type(exc).__name__}: {str(exc)[:200]}", error=True)
        return self._result(call, text, error=False)

    def _result(self, call: ERToolCall, text: str, *, error: bool) -> ERToolResult:
        return ERToolResult(call_id=call.call_id, name=call.name, text=text, is_error=error)

    # ------------------------------------------------------------------------------ helpers
    def _args[M: BaseModel](self, model: type[M], call: ERToolCall) -> M:
        return model.model_validate(call.arguments)

    def _top_k(self, requested: int) -> int:
        return max(1, min(requested, self._limits.max_top_k))

    def _closed(self, value: str, run_state: AgentRunState, what: str) -> None:
        if value not in run_state.returned_ids:
            raise _ToolInputError(
                f"{what} must be an id returned by an earlier tool result in this conversation"
            )

    def _case_rows(
        self, candidates: Sequence[CandidatePayload], top_k: int
    ) -> list[tuple[str, tuple[str, str]]]:
        """``(row, (case_id, episode_id))`` of the first ``top_k`` episodes; ids are NOT recorded
        here (only the rows that survive the token cap become closed references)."""
        rows: list[tuple[str, tuple[str, str]]] = []
        seen: set[str] = set()
        for cand in candidates:
            segment = cand.segment
            if segment.episode_id in seen:
                continue  # one result per episode
            episode = self._catalog.get_episode(segment.episode_id)
            digest = None if episode is None else self._digest_of(episode)
            if self._exclusion.hides(segment.episode_id, digest):
                continue
            seen.add(segment.episode_id)
            fields = _Fields(order=ROW_FIELDS)
            _common_fields(segment.episode_id, episode, segment, fields.values)
            fields.values["case_id"] = segment.segment_id
            fields.values["events"] = segment.event_sequence_tokens or "none"
            fields.values["caption"] = _words(
                segment.auto_caption_en, self._limits.caption_max_words
            )
            rows.append((fields.render(), (segment.segment_id, segment.episode_id)))
            if len(rows) >= top_k:
                break
        return rows

    def _fit(self, header: str, rows: Sequence[str], *, numbered: bool = True) -> str:
        """``header`` plus ``rows`` (numbered), dropping rows from the end until it fits."""
        return self._fit_rows(header, rows, numbered=numbered)[0]

    def _fit_cases(
        self,
        header: str,
        rows: Sequence[tuple[str, tuple[str, str]]],
        run_state: AgentRunState,
    ) -> str:
        """Fit the case rows under the token cap and close ONLY the references that were shown."""
        text, kept = self._fit_rows(header, [row for row, _ in rows])
        for _, ids in rows[:kept]:
            run_state.returned_ids.update(ids)
        return text

    def _fit_rows(
        self, header: str, rows: Sequence[str], *, numbered: bool = True
    ) -> tuple[str, int]:
        """``(text, number of rows kept)``."""
        limit = self._limits.result_max_tokens
        kept = list(rows)
        while True:
            body = "\n".join(f"{i}) {row}" if numbered else row for i, row in enumerate(kept, 1))
            note = "" if len(kept) == len(rows) else f"\n(showing {len(kept)} of {len(rows)} rows)"
            text = f"{header}\n{body}{note}" if kept else header
            if estimate_tokens(text) <= limit or not kept:
                return text[: limit * 3], len(kept)
            kept.pop()

    # ----------------------------------------------------------------------- search_past_cases
    def _search_past_cases(self, call: ERToolCall, run_state: AgentRunState) -> str:
        args = self._args(SearchPastCasesArgs, call)
        filters: list[RangeFilter] = []
        if args.robot_model is not None:
            filters.append(RangeFilter(field="params.robot_model", eq=args.robot_model))
        if args.task_type is not None:
            filters.append(RangeFilter(field="params.task_type", eq=args.task_type))
        if args.object_shape is not None:
            filters.append(RangeFilter(field="mjcf_entities", eq=f"object_{args.object_shape}"))
        filters.extend(_derive_outcome_filters(args.outcome))
        if args.text is None and not filters:
            raise _ToolInputError("give free text or at least one facet")
        name = FAILURE_PRESET if args.outcome in _FAILURE_KINDS else RECALL_PRESET
        preset = self._searcher.usecases.get(name)
        plan = ParsedSearchPlan(hard_filters=tuple(filters), lexical_query=args.text)
        top_k = self._top_k(args.top_k)
        response = self._searcher.search(
            None,
            plan=plan,
            top_k=top_k + 5,  # head room for the exclusion set and one-per-episode
            shaping=preset_shaping(preset),
            usecase=preset,
        )
        rows = self._case_rows(response.candidates, top_k)
        if not rows:
            return "No matching cases."
        return self._fit_cases(f"{len(rows)} cases:", rows, run_state)

    # ---------------------------------------------------------------------- similar_to_current
    def _similar_to_current(self, call: ERToolCall, run_state: AgentRunState) -> str:
        args = self._args(SimilarToCurrentArgs, call)
        self._closed(args.reference, run_state, "reference")
        variation = VariationRequest(
            keep=tuple(VariationAxis(a) for a in args.keep),
            vary=tuple(VariationAxis(a) for a in args.vary),
            outcome=args.outcome if args.outcome is not None else OutcomeRelation.any,
        )
        preset = self._searcher.usecases.get(RECALL_PRESET)
        top_k = self._top_k(args.top_k)
        response = self._searcher.similar_to_segment(
            args.reference,
            top_k=top_k + 5,
            shaping=preset_shaping(preset),
            usecase=preset,
            variation=variation,
        )
        rows = self._case_rows(response.candidates, top_k)
        if not rows:
            return "No similar cases."
        return self._fit_cases(f"{len(rows)} similar cases:", rows, run_state)

    # ---------------------------------------------------------------------------- outcome_stats
    def _outcome_stats(self, call: ERToolCall, run_state: AgentRunState) -> str:
        del run_state
        args = self._args(OutcomeStatsArgs, call)
        filters: list[RangeFilter] = []
        if args.task_type is not None:
            filters.append(RangeFilter(field="params.task_type", eq=args.task_type))
        if args.robot_model is not None:
            filters.append(RangeFilter(field="params.robot_model", eq=args.robot_model))
        episodes = self._catalog.query_episodes(filters, run_id=self._limits.corpus_run_id)
        facets = {
            "target_object": args.object_shape,
            "material_class": args.material_class,
            "controller_style": args.controller_style,
        }
        matched = [e for e in episodes if _matches(e, facets)]
        n = len(matched)
        if n < self._limits.min_group_n:
            return "too few cases"
        wins = [e for e in matched if e.task_success]
        lines = [f"n={n}", f"success_rate={len(wins) / n:.2f}"]
        modes: dict[str, int] = {}
        for e in matched:
            if not e.task_success:
                modes[e.failure_mode.value] = modes.get(e.failure_mode.value, 0) + 1
        shares = ", ".join(f"{m}={c / n:.2f}" for m, c in sorted(modes.items())) or "none"
        lines.append(f"failure_modes: {shares}")
        if len(wins) >= self._limits.min_group_n:
            means = ", ".join(
                f"{knob}={_fmt(_mean([_num(e.controller_params, knob) for e in wins]))}"
                for knob in KNOB_FIELDS
            )
            lines.append(f"success_knob_means: {means}")
        else:
            lines.append("success_knob_means: too few successes")
        return self._fit("Cases matching the given facets:", lines, numbered=False)

    # ----------------------------------------------------------------------- get_episode_facts
    def _get_episode_facts(self, call: ERToolCall, run_state: AgentRunState) -> str:
        args = self._args(GetEpisodeFactsArgs, call)
        self._closed(args.episode_id, run_state, "episode_id")
        episode = self._catalog.get_episode(args.episode_id)
        if episode is None:
            raise _ToolInputError("no such episode in the database")
        digest = self._digest_of(episode)
        if self._exclusion.hides(episode.episode_id, digest):
            raise _ToolInputError("no such episode in the database")
        fields = _Fields(order=FACT_FIELDS)
        _common_fields(episode.episode_id, episode, None, fields.values)
        fields.values["duration_sec"] = _fmt(episode.duration_sec)
        fields.values["events"] = self._ordered_events(episode.episode_id)
        return self._fit("Episode facts:", [fields.render()], numbered=False)

    def _ordered_events(self, episode_id: str) -> str:
        segments = sorted(
            self._catalog.segments_of(episode_id), key=lambda s: (s.start_sec, s.segment_id)
        )
        phased = [s for s in segments if s.segment_type.value == "event_phase"]
        tokens: list[str] = []
        for segment in phased or segments:
            for token in segment.event_sequence_tokens.split():
                if not tokens or tokens[-1] != token:
                    tokens.append(token)
        return " ".join(tokens[:_MAX_EVENT_TOKENS]) or "none"


def _matches(episode: EpisodeRecord, facets: dict[str, str | None]) -> bool:
    """Whether the episode's ``controller_params`` carry every given facet value."""
    return all(
        want is None or _str(episode.controller_params, key) == want for key, want in facets.items()
    )


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None and math.isfinite(v)]
    return None if not present else math.fsum(present) / len(present)


def _default_digest(episode: EpisodeRecord) -> str | None:
    value = episode.controller_params.get("params_sha256")
    return value if isinstance(value, str) else None
