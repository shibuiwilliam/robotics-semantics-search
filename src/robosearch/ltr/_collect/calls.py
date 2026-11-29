"""Tier 1 ``LabeledQuery`` -> the orchestrator call that serves it (production recall settings).

The profile is ALWAYS forced to the query's own (``profile=``); recall (K=200, fuse 300), RRF, DTW
and
NMS are exactly those of ``configs/search/profiles.yaml``: nothing is widened. Every call goes
through
``SearchOrchestrator.search`` (the entry the API's ``/v1/search`` uses; its ``example_waveform``
field
maps onto ``search(waveform=...)``). ``search_by_example`` is deliberately NOT used: a Tier 1
waveform
query has no stored example segment or clip (the example is mutated away from its source), and that
entry would apply the example-specific ``rrf_weights`` and reject out-of-limit waveforms instead of
serving them.

Mapping (``route`` in the journal)::

    text      text only (scene_discovery / text, training_data_mining / demo)
              search(text, profile=P)                                  router builds the plan
    waveform  waveform only (sensor_anomaly_debug / waveform)
              search(waveform=W, profile=P)                            plan.ts_query_waveform = W,
              DTW runs
    structured  the query carries a structured event phrase and/or parameter targets / hard filters
              (sensor_anomaly_debug / event, event_waveform; sim_config_match / params)
              search(text, plan=PLAN, profile=P)

``PLAN`` of a structured query is built field by field: the lexical query and the vector queries of
the text come from the router (what production would run for that text), the waveform is attached to
``ts_query_waveform``, and the structured fields the query carries REPLACE the router's counterpart:

* ``event_query`` := the query's exposed event phrase (tokens, max_gap, ordered);
* ``hard_filters`` and ``soft_boosts`` := the query's hard filters and one soft boost per parameter
  target (weights and bands are the ``similar_to_segment`` settings of ``profiles.yaml``: same
  robot /
  task / ctrl mode, mass and friction within +- the relative tolerance). The router's own numeric
  filters of a parameter text are dropped (count in the notes), so the targets are what the query's
  label says, not what a regex made of a rendering of them;
* ``ranking_profile`` := the query's profile.

The waveform is the query's :class:`WaveformSpec` materialised from the seed segment's
``canonical_50hz`` cut (``materialize_waveform``) and fitted to the DTW query limits like a segment
example (``prepare_segment_waveform``: centre-cropped when longer than ``dtw.yaml``'s limit, dropped
when shorter than its minimum); both are noted.

Video legs (B-30): a text query of a profile listed in ``configs/ltr/video_legs.yaml``
(``scene_discovery``) is routed here, the ``text_to_video_*`` vectors are added to the router's
plan (:func:`robosearch.ltr._collect.video_legs.with_video_legs`) and the call is
``search(text, plan=PLAN, profile=P)``; without them the router emits video vectors only for visual
cues, so the video ANN legs never ran and ``cos_text_video_*`` were 0.0 in every collected row. The
same rule serves the Tier 2 evaluation (:func:`plan_text_query`) so collection and evaluation run
the same legs. ``video_legs=None`` turns the rule off; the default is the repository's
configuration. Serving must add the same legs before a model trained with them is served (see
``configs/ltr/video_legs.yaml``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._collect.video_legs import (
    VideoLegsConfig,
    default_video_legs,
    video_legs_applies,
    with_video_legs,
)
from robosearch.ltr._labels.queries import LabeledQuery, WaveformSpec, materialize_waveform
from robosearch.schemas import (
    PARAM_TARGET_FEATURES,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    SoftBoost,
)
from robosearch.schemas.search import Waveform
from robosearch.search._orchestrator.config import SimilarConfig
from robosearch.search.orchestrator import SearchResponse
from robosearch.search.query_by_example import ExampleLimits, prepare_segment_waveform
from robosearch.search.query_router import RouterDiagnostics

__all__ = [
    "CollectCall",
    "CollectCallError",
    "RouterLike",
    "SearchLike",
    "WaveformMaker",
    "plan_call",
    "plan_text_query",
    "run_call",
    "soft_boosts_from_targets",
]

F32 = NDArray[np.float32]


class _Unset:
    """Sentinel type: ``video_legs`` not given (use the repository's configuration)."""


UNSET: Final = _Unset()
VIDEO_NOTE: Final[str] = "text_to_video legs added"


class CollectCallError(ValueError):
    """A query cannot be turned into a search call (it carries nothing searchable)."""


class RouterLike(Protocol):
    """The part of ``QueryRouter`` the planner uses."""

    def route_with_diagnostics(
        self, text: str, *, waveform: Waveform | None = None
    ) -> tuple[ParsedSearchPlan, RouterDiagnostics]: ...


class SearchLike(Protocol):
    """The part of ``SearchOrchestrator`` the collector calls."""

    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        profile: RankingProfile | str | None = None,
        waveform: Waveform | None = None,
        query_id: str | None = None,
    ) -> SearchResponse: ...


@dataclass(frozen=True, slots=True, eq=False)
class CollectCall:
    """One orchestrator call: ``search(text, plan=plan, profile=profile, waveform=waveform,
    query_id=query_id)``. ``route`` names the mapping (module docstring), ``notes`` what was
    adapted."""

    query_id: str
    profile: RankingProfile
    route: str
    text: str | None
    plan: ParsedSearchPlan | None
    waveform: Waveform | None
    notes: tuple[str, ...] = ()


class WaveformMaker:
    """Materialised, limit-fitted query waveform of a :class:`WaveformSpec`.

    ``read_source(spec)`` returns the seed segment's ``canonical_50hz`` cut ``(T, 16)``.
    """

    def __init__(self, read_source: Callable[[WaveformSpec], F32], limits: ExampleLimits) -> None:
        self._read = read_source
        self._limits = limits

    def __call__(self, spec: WaveformSpec) -> tuple[F32 | None, str | None]:
        rows = materialize_waveform(spec, self._read(spec))
        wave, note = prepare_segment_waveform(rows, self._limits)
        return wave, None if note is None else note.replace("example waveform", "query waveform")


def _band(value: float, rel_tol: float, abs_floor: float) -> tuple[float, float]:
    half = max(abs(value) * rel_tol, abs_floor)
    return value - half, value + half


def soft_boosts_from_targets(
    targets: dict[str, float | str], cfg: SimilarConfig
) -> tuple[SoftBoost, ...]:
    """One soft boost per parameter target (``param_only`` leg), the ``similar_to_segment``
    recipe."""
    weights = {
        "robot_model": cfg.robot_weight,
        "task_type": cfg.task_weight,
        "ctrl_mode": cfg.ctrl_weight,
        "object_mass_kg": cfg.mass_weight,
        "surface_friction": cfg.friction_weight,
    }
    tols = {"object_mass_kg": cfg.mass_rel_tol, "surface_friction": cfg.friction_rel_tol}
    out: list[SoftBoost] = []
    for key in PARAM_TARGET_FEATURES:  # fixed order
        value = targets.get(key)
        if value is None:
            continue
        path = PARAM_TARGET_FEATURES[key]
        if key in tols:
            lo, hi = _band(float(value), tols[key], cfg.abs_floor)
            flt = RangeFilter(field=path, gte=lo, lte=hi)
        else:
            flt = RangeFilter(field=path, eq=str(value))
        out.append(SoftBoost(filter=flt, weight=weights[key]))
    return tuple(out)


def plan_call(
    query: LabeledQuery,
    *,
    router: RouterLike,
    similar: SimilarConfig,
    waveform_maker: WaveformMaker | None,
    video_legs: VideoLegsConfig | _Unset | None = UNSET,
) -> CollectCall:
    """The orchestrator call of ``query`` (see the module docstring for the mapping).

    ``video_legs``: the text-to-video legs rule (module docstring); default = the repository's
    ``configs/ltr/video_legs.yaml``, ``None`` = off.
    """
    legs = default_video_legs() if isinstance(video_legs, _Unset) else video_legs
    notes: list[str] = []
    wave: Waveform | None = None
    if query.waveform is not None:
        if waveform_maker is None:
            raise CollectCallError("the query has a waveform but no waveform maker was given")
        array, note = waveform_maker(query.waveform)
        if note is not None:
            notes.append(note)
        if array is None:
            notes.append("waveform dropped")
        else:
            wave = array.astype(np.float64).tolist()
    text = query.text
    structured = bool(query.event_query or query.param_targets or query.hard_filters)
    if not structured:
        if text is None and wave is None:
            raise CollectCallError("the query carries neither text nor a usable waveform")
        route = "waveform" if text is None else "text"
        if text is not None and video_legs_applies(legs, query.profile):
            base, _ = router.route_with_diagnostics(text, waveform=wave)
            vplan = with_video_legs(
                base.model_copy(update={"ranking_profile": query.profile}), text, legs
            )
            if vplan.vector_queries != base.vector_queries:
                notes.append(VIDEO_NOTE)
                return CollectCall(
                    query.query_id, query.profile, route, text, vplan, None, tuple(notes)
                )
        return CollectCall(query.query_id, query.profile, route, text, None, wave, tuple(notes))

    if text is not None:
        base, _ = router.route_with_diagnostics(text, waveform=wave)
    else:
        base = ParsedSearchPlan(ts_query_waveform=wave)
    event_query = base.event_query
    if query.event_query is not None:
        ev = query.event_query
        event_query = EventQuery(
            tokens=tuple(PhysicsEventType(t) for t in ev.tokens),
            max_gap=ev.max_gap,
            ordered=ev.ordered,
        )
    hard_filters = base.hard_filters
    soft_boosts = base.soft_boosts
    if query.param_targets or query.hard_filters:
        dropped = len(base.hard_filters) + len(base.soft_boosts)
        if dropped:
            notes.append(f"{dropped} router filter(s) replaced by the query's targets")
        hard_filters = tuple(query.hard_filters)
        soft_boosts = soft_boosts_from_targets(dict(query.param_targets), similar)
    plan = ParsedSearchPlan(
        hard_filters=hard_filters,
        soft_boosts=soft_boosts,
        lexical_query=base.lexical_query,
        event_query=event_query,
        vector_queries=base.vector_queries,
        ts_query_waveform=base.ts_query_waveform,
        ranking_profile=query.profile,
    )
    with_legs = with_video_legs(plan, text, legs)
    if with_legs is not plan:
        notes.append(VIDEO_NOTE)
        plan = with_legs
    return CollectCall(query.query_id, query.profile, "structured", text, plan, None, tuple(notes))


def plan_text_query(
    router: RouterLike,
    text: str,
    profile: RankingProfile,
    video_legs: VideoLegsConfig | _Unset | None = UNSET,
) -> ParsedSearchPlan | None:
    """The plan of a plain text query (Tier 2 evaluation) when the video legs rule applies.

    ``None`` when the rule does not apply (the orchestrator then routes ``text`` itself, exactly
    as before); otherwise the router's plan with the profile forced and the ``text_to_video_*``
    vectors added, to be passed as ``search(text, plan=PLAN, profile=P)``.
    """
    legs = default_video_legs() if isinstance(video_legs, _Unset) else video_legs
    if not video_legs_applies(legs, profile):
        return None
    base, _ = router.route_with_diagnostics(text)
    plan = with_video_legs(base.model_copy(update={"ranking_profile": profile}), text, legs)
    return plan if plan.vector_queries != base.vector_queries else None


def run_call(orchestrator: SearchLike, call: CollectCall) -> SearchResponse:
    """Run ``call`` on ``orchestrator`` (profile forced, production recall settings)."""
    return orchestrator.search(
        call.text,
        plan=call.plan,
        profile=call.profile,
        waveform=call.waveform,
        query_id=call.query_id,
    )
