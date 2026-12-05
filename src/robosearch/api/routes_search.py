"""Search routes (CLAUDE.md 3.2 read path; ADR-0001: L6 only wires, L4 does the work).

``POST /v1/search``                    query / plan / example / filters -> ``SearchResponseBody``
``POST /v1/search/example``            query by a stored segment, a waveform and/or a clip
``GET  /v1/similar/{segment_id}``      segments similar to a stored one -> ``SearchResponseBody``
                                       (variation: ``keep`` / ``vary`` / ``outcome``)
``GET  /v1/usecases``                  the use-case presets, in name order -> ``UseCasesBody``
``GET  /v1/segments/{segment_id}``     one document (vectors only with ``?vectors=true``)
``GET  /v1/health``                    index manifest summary + the serving block (reranker mode
                                       per profile, DTW cache, feature-log counters, feedback,
                                       promotion status per profile)

Every search response reports the ``ranking_profile`` served, the ``model_version`` of the LTR
model that scored this query (``SearchResponse.model_version``; ``null``: the RRF order, or no
candidate) and, for a profile with an A/B experiment, ``experiment {experiment_id, arm}``
(ADR-0013 D-11; the arm is a pure function of the experiment and the server-generated query id).
``X-RoboSearch-Variant`` is accepted, validated and echoed in the ``debug`` block, never acted on.

Use-case presets, result shaping and variation (ADR-0021 D-9, D-10): the three search routes take
``usecase``, ``max_per_episode`` and ``exclude_same_episode``; ``/v1/similar`` also takes ``keep``,
``vary`` (axis names, comma-separated and/or repeated: ``keep=robot_model,task_type`` equals
``keep=robot_model&keep=task_type``; an empty value, ``keep=``, is given and means "no axis",
which overrides the preset's) and ``outcome`` (``same`` | ``opposite`` | ``any``). A body field
counts as given iff its JSON key is present, a query parameter iff it is present; a given value
beats the preset's, which beats today's default. ``POST /v1/search`` without a ``plan`` runs
``SearchOrchestrator.search_request``; a ``plan`` body and ``/v1/search/example`` resolve the
same precedence here (:func:`_resolve_preset`); ``/v1/similar`` runs
``SearchOrchestrator.similar_request``. A request without any of these fields is served exactly
as before (``/v1/similar`` without ``top_k`` shows the profile's ``top_k``, 20 for every
profile). ``ApiConfig.max_top_k`` bounds the EFFECTIVE ``top_k`` (422 ``top_k_out_of_range``,
as for a sent value), resolved in the route before the search runs: ``/v1/search`` the sent /
defaulted body value or the preset's; ``/v1/search/example`` the sent value or the preset's (the
profile's default, used when neither is set, is not checked, as before); ``/v1/similar`` the
sent value, the preset's or the resolved profile's (so a plain call under a lowered cap is 422 as
before). Errors: an unknown preset is 422 ``unknown_usecase`` (the detail lists the known
names), an unknown axis 422 ``invalid_variation``, an invalid axis combination 422
``invalid_variation``, ``seed_has_no_object`` and ``variation_conflicts_filter`` are 422 with
those codes. The reranker, the feature log and the impression are unchanged: shaping only
decides what is displayed.

The three search routes record one impression of the displayed hits in the feedback sink after the
response body is built (ADR-0013 D-3), with the assignment when an experiment is active; there is no
route that writes an impression, and a failure to record one never fails the search. No route
promotes, demotes, shares or rolls back (D-12).

A request a foreign web page could have sent over a loopback connection (non-loopback ``Host``,
foreign ``Origin``, cross-site ``Sec-Fetch-Site``; ``api.guards.may_record_search``) is served like
any other but records NOTHING: no impression, no assignment, no query record, query vectors or
feature rows (``api.recording``).

Endpoints are plain ``def`` functions, so FastAPI runs them in its threadpool; the app owns ONE
``SearchOrchestrator`` which is safe to share between threads (``SearchOrchestrator`` docstring)
provided the injected backend, embedders and reranker are. Rendering never happens here
(invariant 10).
"""

from __future__ import annotations

import base64
import binascii
import logging
import re
from collections.abc import Callable, Set
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Final

import numpy as np
from fastapi import APIRouter, Depends, Header, Path, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.api.ab import VARIANT_HEADER, VARIANT_PATTERN, Assignment, assignment_of
from robosearch.api.config import MAX_TOP_K, ApiConfig
from robosearch.api.errors import ApiError, scrub
from robosearch.api.guards import is_remote_connection, may_record_search
from robosearch.api.models import (
    MAX_PER_EPISODE,
    ClipBody,
    DtwHealth,
    ExampleBody,
    ExperimentInfo,
    FallbackProfileHealth,
    FeedbackHealth,
    HealthBody,
    IndexHealth,
    LegInfo,
    LoggerHealth,
    PrewarmHealth,
    ProfileModeHealth,
    RerankerHealth,
    RouterInfo,
    SearchBody,
    SearchDebug,
    SearchDiagnostics,
    SearchResponseBody,
    ServingHealth,
    ShipHealth,
    SkippedModelHealth,
    SuppressionInfo,
    UseCasesBody,
    VectorFieldHealth,
)
from robosearch.api.recording import recording
from robosearch.api.serving import (
    FallbackProfile,
    ShipStatus,
    describe_reranker,
    dtw_cache_entries,
    mirror_health,
    promotion_health,
    reranker_stats,
)
from robosearch.api.state import AppState, Services
from robosearch.schemas import (
    SEGMENT_ID_PATTERN,
    USECASE_NAME_PATTERN,
    EntryPoint,
    ImpressionItem,
    ImpressionRecord,
    ManifestMismatchError,
    OutcomeRelation,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    SearchRequest,
    UseCasePreset,
    VariationAxis,
)
from robosearch.schemas.uri import uri_scheme
from robosearch.search.orchestrator import (
    AllLegsFailedError,
    ExampleQuery,
    ExampleSegmentNotFoundError,
    SearchError,
    SearchOrchestrator,
    SearchResponse,
    VariationError,
)
from robosearch.search.usecases import UnknownUseCaseError, UseCaseConfigError, preset_shaping

__all__ = ["build_search_router", "public_uri"]

_log = logging.getLogger(__name__)

_MAX_REASON_CHARS = 200
_MAX_STAT_ENTRIES: Final[int] = 64


_LAKE_RELATIVE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|/)(episodes/[0-7][0-9A-HJKMNP-TV-Z]{25}/[^/].*)$"
)


def public_uri(uri: str) -> str:
    """A stored pointer as the API shows it: no absolute local path leaves the process.

    A ``file://`` URI becomes lake-relative (``episodes/<episode_id>/...``; the media routes
    address the same files by episode id); a file outside that layout keeps only its last path
    component. Remote URIs (``s3://...``) name no machine path and pass through unchanged.
    """
    if uri_scheme(uri) != "file":
        return uri
    path = uri[len("file://") :].rstrip("/")
    match = _LAKE_RELATIVE.search(path)
    if match is not None:
        return match.group(1)
    return path.rsplit("/", 1)[-1] or "<local>"


def _public_document(dumped: dict[str, Any]) -> dict[str, Any]:
    uris: Any = dumped.get("uris")
    if isinstance(uris, dict):
        dumped["uris"] = {
            k: public_uri(v) if isinstance(v, str) else v
            for k, v in uris.items()  # pyright: ignore[reportUnknownVariableType]
        }
    return dumped


def _state(request: Request) -> AppState:
    state = request.app.state.robosearch
    assert isinstance(state, AppState)
    return state


StateDep = Annotated[AppState, Depends(_state)]


def _services(state: AppState) -> Services:
    if state.services is None:
        failure = state.failure
        code = failure.code if failure is not None else "index_unavailable"
        detail = failure.detail if failure is not None else "the index is not available"
        raise ApiError(503, code, detail)
    return state.services


def _echo_plan(plan: ParsedSearchPlan, *, debug: bool) -> ParsedSearchPlan:
    """The plan for the response: complete with ``debug``, else without waveform / raw vectors."""
    if debug:
        return plan
    light = tuple(q for q in plan.vector_queries if q.vector is None)
    return plan.model_copy(update={"ts_query_waveform": None, "vector_queries": light})


def _body(
    response: SearchResponse,
    *,
    debug: bool,
    debug_block: SearchDebug | None = None,
    assignment: Assignment | None = None,
) -> SearchResponseBody:
    router = response.router
    timings = response.timings
    return SearchResponseBody(
        query_id=response.query_id,
        ranking_profile=response.ranking_profile,
        model_version=response.model_version,
        experiment=None
        if assignment is None
        else ExperimentInfo(experiment_id=assignment.experiment.experiment_id, arm=assignment.arm),
        debug=debug_block,
        hits=response.hits(),
        plan=_echo_plan(response.plan, debug=debug),
        diagnostics=SearchDiagnostics(
            legs=tuple(
                LegInfo(
                    leg_id=leg.leg_id,
                    status=leg.status,
                    n_hits=leg.n_hits,
                    latency_ms=leg.latency_ms,
                    reason=None
                    if leg.reason is None
                    else scrub(leg.reason, limit=_MAX_REASON_CHARS),
                )
                for leg in response.legs
            ),
            n_fused=response.n_fused,
            n_suppressed=len(response.suppressed),
            suppressed=(
                tuple(
                    SuppressionInfo(
                        segment_id=s.segment_id,
                        reason=str(s.reason),
                        by_segment_id=s.by_segment_id,
                        iou=s.iou,
                    )
                    for s in response.suppressed
                )
                if debug
                else None
            ),
            notes=tuple(scrub(n, limit=_MAX_REASON_CHARS) for n in response.notes),
            router=(
                None
                if router is None
                else RouterInfo(
                    notes=router.codes(),
                    safe_default=router.safe_default,
                    used_fallback=router.used_fallback,
                )
            ),
        ),
        timings_ms={
            "plan": timings.plan_ms,
            "vectors": timings.vectors_ms,
            "recall": timings.recall_ms,
            "fusion": timings.fusion_ms,
            "hydrate": timings.hydrate_ms,
            "dtw": timings.dtw_ms,
            "rerank": timings.rerank_ms,
            "postprocess": timings.postprocess_ms,
            "total": timings.total_ms,
        },
    )


def _translate(exc: Exception) -> ApiError:
    """Map an orchestrator failure to a typed API error (order matters: subclasses first)."""
    if isinstance(exc, ExampleSegmentNotFoundError):
        return ApiError(404, "segment_not_found", "the example segment is not in the index")
    if isinstance(exc, ManifestMismatchError):
        return ApiError(503, "manifest_mismatch", scrub(str(exc)))
    if isinstance(exc, AllLegsFailedError):
        _log.warning("every recall leg failed: %s", exc)
        return ApiError(503, "recall_failed", "every recall leg failed; see the server log")
    if isinstance(exc, SearchError):
        _log.error("search failed", exc_info=exc)
        return ApiError(500, "search_failed", "the search failed; see the server log")
    if isinstance(exc, UnknownUseCaseError):  # the message lists the known names (exc.known)
        return ApiError(422, "unknown_usecase", scrub(str(exc)))
    if isinstance(exc, UseCaseConfigError):  # a server-side configuration error, not the client's
        _log.error("the use-case presets cannot be loaded: %s", scrub(str(exc)))
        return ApiError(
            500, "usecase_config_invalid", "the use-case presets are invalid; see the server log"
        )
    if isinstance(exc, VariationError):  # seed_has_no_object, variation_conflicts_filter, ...
        return ApiError(422, exc.code, scrub(str(exc)))
    if isinstance(exc, ValidationError) and exc.title == "VariationRequest":
        reasons = "; ".join(str(e["msg"]) for e in exc.errors())
        return ApiError(422, "invalid_variation", scrub(reasons))
    if isinstance(exc, ValueError):  # includes pydantic.ValidationError
        return ApiError(422, "invalid_search", scrub(str(exc)))
    raise exc


def _check_top_k(top_k: int, config: ApiConfig) -> None:
    if top_k > config.max_top_k:
        raise ApiError(422, "top_k_out_of_range", f"top_k must be in [1, {config.max_top_k}]")


def _preset_of(orchestrator: SearchOrchestrator, usecase: str | None) -> UseCasePreset | None:
    """The named preset (``None`` without ``usecase``: the registry is not touched); an unknown
    name is 422 ``unknown_usecase``, an unloadable registry 500 ``usecase_config_invalid``."""
    if usecase is None:
        return None
    try:
        return orchestrator.usecases.get(usecase)
    except (UnknownUseCaseError, UseCaseConfigError) as exc:
        raise _translate(exc) from exc


def _search_top_k(body: SearchBody, preset: UseCasePreset | None) -> int:
    """The effective ``top_k`` of ``POST /v1/search`` (both forms): the precedence of
    ``SearchOrchestrator.search_request`` and :func:`_resolve_preset` (a given value, else the
    preset's, else the body default)."""
    if preset is not None and "top_k" not in body.model_fields_set and preset.top_k is not None:
        return preset.top_k
    return body.top_k


def _similar_top_k(
    orchestrator: SearchOrchestrator,
    preset: UseCasePreset | None,
    *,
    top_k: int | None,
    profile: RankingProfile | None,
) -> int:
    """The effective ``top_k`` of ``GET /v1/similar`` (the precedence of
    ``SearchOrchestrator.similar_request``): the sent value, else the preset's, else the
    ``top_k`` of the resolved profile (sent > preset's > ``similar_to_segment.default_profile``)."""
    if top_k is not None:
        return top_k
    if preset is not None:
        if preset.top_k is not None:
            return preset.top_k
        if profile is None:
            profile = preset.ranking_profile
    profiles = orchestrator.profiles
    return profiles.get(profile if profile is not None else profiles.similar.default_profile).top_k


def _too_long(limit: int) -> ApiError:
    return ApiError(422, "query_too_long", f"query text is limited to {limit} characters")


def _check_filter(flt: RangeFilter, state: AppState) -> None:
    config = state.config
    values: list[object] = [] if flt.in_ is None else list(flt.in_)
    if flt.in_ is not None and len(flt.in_) > config.max_filter_values:
        raise ApiError(
            422,
            "filter_too_large",
            f"an `in` filter holds at most {config.max_filter_values} values",
        )
    if flt.eq is not None:
        values.append(flt.eq)
    if any(isinstance(v, str) and len(v) > state.max_query_chars for v in values):
        raise ApiError(
            422,
            "filter_too_large",
            f"a string filter value is limited to {state.max_query_chars} characters",
        )


def _check_plan(plan: ParsedSearchPlan, extra_filters: int, state: AppState) -> None:
    """Caps on a user-supplied plan: it skips the router, so nothing else bounds it."""
    config = state.config
    if plan.lexical_query is not None and len(plan.lexical_query) > state.max_query_chars:
        raise _too_long(state.max_query_chars)
    if len(plan.hard_filters) + extra_filters > config.max_filters:
        raise ApiError(422, "too_many_filters", f"at most {config.max_filters} filters")
    if len(plan.soft_boosts) > config.max_soft_boosts:
        raise ApiError(422, "too_many_boosts", f"at most {config.max_soft_boosts} soft boosts")
    for flt in (*plan.hard_filters, *(b.filter for b in plan.soft_boosts)):
        _check_filter(flt, state)
    event = plan.event_query
    if event is not None and (
        len(event.tokens) > config.max_event_tokens or event.max_gap > config.max_event_gap
    ):
        raise ApiError(
            422,
            "event_query_too_large",
            f"an event query holds at most {config.max_event_tokens} tokens "
            f"and allows a gap of at most {config.max_event_gap}",
        )
    for vq in plan.vector_queries:
        if vq.vector is not None and len(vq.vector) > config.max_vector_dims:
            raise ApiError(
                422, "vector_too_large", f"a query vector has at most {config.max_vector_dims} dims"
            )
        if vq.embed_text is not None and len(vq.embed_text) > state.max_query_chars:
            raise _too_long(state.max_query_chars)


def _check_body(body: SearchBody, state: AppState) -> None:
    config = state.config
    if "top_k" in body.model_fields_set:  # the default (or a preset's) value: _search_top_k
        _check_top_k(body.top_k, config)
    if body.query is not None and len(body.query) > state.max_query_chars:
        raise ApiError(
            422,
            "query_too_long",
            f"the query is limited to {state.max_query_chars} characters",
        )
    if len(body.filters) > config.max_filters:
        raise ApiError(422, "too_many_filters", f"at most {config.max_filters} filters")
    for flt in body.filters:
        _check_filter(flt, state)
    if body.plan is not None:
        _check_plan(body.plan, len(body.filters), state)
    waveforms = (body.example_waveform, None if body.plan is None else body.plan.ts_query_waveform)
    for wave in waveforms:
        if wave is not None and len(wave) > config.max_waveform_rows:
            raise ApiError(
                422,
                "waveform_too_long",
                f"a waveform is limited to {config.max_waveform_rows} rows (50 Hz)",
            )


@dataclass(frozen=True, slots=True)
class _Resolved:
    """The preset and the parameters a route passes to the orchestrator (ADR-0021 D-9)."""

    preset: UseCasePreset | None
    profile: RankingProfile | None
    top_k: int | None
    shaping: ResultShaping


def _resolve_preset(
    orchestrator: SearchOrchestrator,
    *,
    given: Set[str],
    usecase: str | None,
    profile: RankingProfile | None,
    top_k: int | None,
    max_per_episode: int | None,
    exclude_same_episode: bool | None,
) -> _Resolved:
    """ADR-0021 D-9 precedence for the bodies ``SearchOrchestrator.search_request`` cannot take
    (a ``plan`` on ``/v1/search``; ``/v1/search/example``), with its exact rule: a field named in
    ``given`` (the body's ``model_fields_set``; ``profile`` is the body's field name) wins, else
    the preset's value, else today's default (``profile`` ``None``: the plan's / the endpoint's;
    ``top_k`` as sent or defaulted by the body; no cap; no exclusion). An explicit ``null`` is
    given. Raises ``UnknownUseCaseError`` for an unknown preset.
    """
    preset = None if usecase is None else orchestrator.usecases.get(usecase)
    base = ResultShaping()
    if preset is not None:
        if "profile" not in given:
            profile = preset.ranking_profile
        if "top_k" not in given and preset.top_k is not None:
            top_k = preset.top_k
        base = preset_shaping(preset)
    cap = max_per_episode if "max_per_episode" in given else base.max_per_episode
    exclude = (
        bool(exclude_same_episode) if "exclude_same_episode" in given else base.exclude_same_episode
    )
    return _Resolved(
        preset=preset,
        profile=profile,
        top_k=top_k,
        shaping=ResultShaping(max_per_episode=cap, exclude_same_episode=exclude),
    )


_REQUEST_FIELD: Final[dict[str, str]] = {
    "profile": "ranking_profile",
    "top_k": "top_k",
    "usecase": "usecase",
    "max_per_episode": "max_per_episode",
    "exclude_same_episode": "exclude_same_episode",
}
"""``SearchBody`` fields whose presence matters (D-9) -> their ``SearchRequest`` names."""


def _search_request(body: SearchBody) -> SearchRequest:
    """``body`` (without a ``plan``) as the L1 ``SearchRequest``; the D-9 fields are passed only
    when given, so the request's ``model_fields_set`` is the body's."""
    payload: dict[str, object] = {
        "text": body.query,
        "example_segment_id": body.example_segment_id,
        "example_waveform": body.example_waveform,
        "filters": body.filters,
    }
    given = body.model_fields_set
    for name, target in _REQUEST_FIELD.items():
        if name in given:
            payload[target] = getattr(body, name)
    return SearchRequest.model_validate(payload)


def _search_call(body: SearchBody, orchestrator: SearchOrchestrator) -> SearchResponse:
    """Run ``POST /v1/search``: ``search_request`` without a plan, else the plan with the same
    precedence resolved by :func:`_resolve_preset`."""
    if body.plan is None:
        return orchestrator.search_request(_search_request(body))
    resolved = _resolve_preset(
        orchestrator,
        given=body.model_fields_set,
        usecase=body.usecase,
        profile=body.profile,
        top_k=body.top_k,
        max_per_episode=body.max_per_episode,
        exclude_same_episode=body.exclude_same_episode,
    )
    return orchestrator.search(
        body.query,
        plan=body.plan,
        top_k=resolved.top_k,
        example_segment_id=body.example_segment_id,
        profile=resolved.profile,
        waveform=body.example_waveform,
        filters=body.filters,
        shaping=resolved.shaping,
        usecase=resolved.preset,
    )


_AXIS_NAMES: Final[str] = ", ".join(a.value for a in VariationAxis)


def _axes(values: list[str] | None, name: str) -> tuple[VariationAxis, ...] | None:
    """The axes of the ``keep`` / ``vary`` query parameter: ``None`` when absent (not given);
    comma-separated and repeated values combine in order; empty items are skipped, so ``keep=``
    is given and empty. An unknown axis is 422 ``invalid_variation`` (the value is not echoed)."""
    if values is None:
        return None
    out: list[VariationAxis] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if not item:
                continue
            try:
                out.append(VariationAxis(item))
            except ValueError:
                raise ApiError(
                    422, "invalid_variation", f"`{name}` names an unknown axis; axes: {_AXIS_NAMES}"
                ) from None
    return tuple(out)


def _run(call: Callable[[], SearchResponse]) -> SearchResponse:
    try:
        return call()
    except (ValueError, SearchError) as exc:  # ValueError includes pydantic.ValidationError
        raise _translate(exc) from exc


def _variant(
    x_robosearch_variant: Annotated[str | None, Header(alias=VARIANT_HEADER)] = None,
) -> str | None:
    """The ``X-RoboSearch-Variant`` header: plain short token or a typed 422 (never echoed raw)."""
    if x_robosearch_variant is None:
        return None
    if VARIANT_PATTERN.fullmatch(x_robosearch_variant) is None:
        raise ApiError(
            422,
            "invalid_variant",
            f"{VARIANT_HEADER} must match {VARIANT_PATTERN.pattern} (at most 64 characters)",
        )
    return x_robosearch_variant


VariantDep = Annotated[str | None, Depends(_variant)]


def _record_impression(
    state: AppState,
    services: Services,
    request: Request,
    body: SearchResponseBody,
    entry_point: EntryPoint,
    assignment: Assignment | None,
) -> None:
    """Record the displayed hits of ``body`` (ADR-0013 D-3). NEVER raises.

    The records are built only from the response about to be sent (ranks, per-query model version),
    the opened index (corpus name) and the A/B assignment of the serving reranker: no client input
    supplies them. No hits, no impression and no assignment. Both carry one timestamp.
    """
    try:
        sink = state.feedback_sink(remote=is_remote_connection(request.scope))
        if sink is None or not body.hits:
            return
        now = datetime.now(UTC)
        record = ImpressionRecord(
            query_id=body.query_id,
            timestamp=now,
            entry_point=entry_point,
            ranking_profile=body.ranking_profile,
            model_version=body.model_version,
            corpus_name=services.backend.manifest().corpus_name,
            items=tuple(
                ImpressionItem(segment_id=h.segment_id, episode_id=h.episode_id, rank=h.rank)
                for h in body.hits
            ),
        )
        assigned = None if assignment is None else assignment.record(now)
        sink.record_impression(record, assigned)  # False: dropped and counted by the sink
    except Exception as exc:  # feedback bookkeeping must never fail a search
        state.count_impression_error()
        _log.warning(
            "an impression was not recorded: %s",
            scrub(f"{type(exc).__name__}: {exc}", limit=_MAX_REASON_CHARS),
        )


def _serve(
    state: AppState,
    services: Services,
    request: Request,
    call: Callable[[], SearchResponse],
    *,
    entry_point: EntryPoint,
    variant: str | None,
    debug: bool,
) -> SearchResponseBody:
    """Run one search of any route and answer its wire body (served profile, per-query model
    version, A/B arm), followed by its impression. ``variant`` is only echoed.

    Whether anything is recorded is decided once, from the request headers, BEFORE the search runs:
    it covers the reranker's query / feature log during the call and the impression after it.
    """
    record = may_record_search(request)
    with recording(record):
        response = _run(call)
    assignment = assignment_of(
        services.orchestrator.reranker, response.ranking_profile, response.query_id
    )
    body = _body(
        response,
        debug=debug,
        debug_block=SearchDebug(variant=variant) if debug else None,
        assignment=assignment,
    )
    if record:
        _record_impression(state, services, request, body, entry_point, assignment)
    else:
        state.count_unrecorded_search()
    return body


def _check_example_body(body: ExampleBody, state: AppState) -> None:
    """Caps that need no orchestrator, applied before the clip is decoded."""
    config = state.config
    if body.top_k is not None:
        _check_top_k(body.top_k, config)
    if len(body.filters) > config.max_filters:
        raise ApiError(422, "too_many_filters", f"at most {config.max_filters} filters")
    for flt in body.filters:
        _check_filter(flt, state)
    if body.waveform is not None and len(body.waveform) > config.max_waveform_rows:
        raise ApiError(
            422,
            "waveform_too_long",
            f"a waveform is limited to {config.max_waveform_rows} rows (50 Hz)",
        )
    clip = body.clip
    if clip is not None:
        n_bytes = _clip_bytes(clip)
        if n_bytes > config.example.max_clip_bytes:
            raise _clip_too_large(f"{config.example.max_clip_bytes} bytes")


def _clip_bytes(clip: ClipBody) -> int:
    n, h, w, c = clip.shape
    return n * h * w * c


def _clip_too_large(limit: str) -> ApiError:
    return ApiError(422, "clip_too_large", f"a clip is limited to {limit} (raw uint8) and frames")


def _decode_clip(clip: ClipBody, services: Services) -> NDArray[np.uint8]:
    """The ``(N, H, W, 3)`` uint8 clip; every size is checked BEFORE the base64 text is decoded."""
    limits = services.orchestrator.profiles.example
    n_frames = clip.shape[0]
    n_bytes = _clip_bytes(clip)
    if n_frames > limits.max_frames:
        raise ApiError(422, "clip_too_large", f"a clip has at most {limits.max_frames} frames")
    if n_bytes > int(limits.max_clip_mb * 1024 * 1024):
        raise ApiError(422, "clip_too_large", f"a clip is limited to {limits.max_clip_mb:g} MiB")
    if len(clip.data_b64) != 4 * ((n_bytes + 2) // 3):  # padded base64 of exactly n_bytes
        raise ApiError(
            422, "invalid_clip", "data_b64 does not have the length of a clip of the given shape"
        )
    try:
        raw = base64.b64decode(clip.data_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ApiError(422, "invalid_clip", "data_b64 is not valid base64") from exc
    if len(raw) != n_bytes:
        raise ApiError(422, "invalid_clip", "the decoded clip does not match its shape")
    return np.frombuffer(raw, dtype=np.uint8).reshape(clip.shape).copy()


def _index_health(services: Services) -> IndexHealth:
    manifest = services.backend.manifest()
    return IndexHealth(
        schema_version=manifest.schema_version,
        feature_spec_hash=manifest.feature_spec_hash,
        corpus_name=manifest.corpus_name,
        segment_count=services.backend.count(),
        vector_fields=tuple(
            VectorFieldHealth(
                field=v.field,
                provider=v.provider,
                model=v.model,
                revision=v.revision,
                dims=v.dims,
                dtype=str(v.dtype),
            )
            for v in manifest.vector_fields
        ),
    )


def _ship_health(ship: ShipStatus) -> ShipHealth:
    """The configured and loaded profile state (with reasons) or the fail-safe error, scrubbed."""

    def listed(entries: tuple[FallbackProfile, ...]) -> tuple[FallbackProfileHealth, ...]:
        return tuple(
            FallbackProfileHealth(
                profile=f.profile, reason=scrub(f.reason, limit=_MAX_REASON_CHARS)
            )
            for f in entries
        )

    return ShipHealth(
        status="ok" if ship.available else "unavailable",
        shipped=ship.shipped,
        rrf_fallback=listed(ship.fallback),
        serving_model=ship.serving_model,
        shipped_rrf=listed(ship.shipped_rrf),
        promoted_fallback=ship.promoted_fallback,
        demoted=ship.demoted,
        error=None if ship.error is None else scrub(ship.error, limit=_MAX_REASON_CHARS),
    )


def _feedback_health(state: AppState, services: Services, *, remote: bool) -> FeedbackHealth:
    """Whether feedback is recorded for this connection, and whether training can use it."""
    sink = state.feedback_sink(remote=remote)
    if sink is None:
        if not state.config.feedback.enabled:
            note = "feedback is disabled by configuration"
        elif remote and not state.config.feedback.allow_non_loopback:
            note = "feedback is off for connections on a non-loopback address"
        else:
            note = services.serving.feedback_note or "no feedback sink is wired"
        return FeedbackHealth(
            enabled=False,
            note=scrub(note, limit=_MAX_REASON_CHARS * 2),
            impression_errors=state.impression_errors,
            unrecorded_searches=state.unrecorded_searches,
        )
    logged = services.serving.logger is not None
    notes: list[str] = []
    if not logged:
        notes.append(
            "this server writes no feature log: the recorded feedback cannot be used for training"
        )
    stats: dict[str, int] | None = None
    try:
        stats = {str(k): int(v) for k, v in list(sink.stats().items())[:_MAX_STAT_ENTRIES]}
    except Exception as exc:  # health must answer even when the sink is broken
        notes.append("the feedback counters are unavailable")
        _log.warning("feedback stats failed: %s", scrub(f"{type(exc).__name__}: {exc}"))
    return FeedbackHealth(
        enabled=True,
        usable_for_training=logged,
        note="; ".join(notes) or None,
        stats=stats,
        impression_errors=state.impression_errors,
        unrecorded_searches=state.unrecorded_searches,
    )


def _serving_health(state: AppState, services: Services, *, remote: bool) -> ServingHealth:
    """Reranker mode per profile, DTW cache, feature-log counters, feedback and the log mirror
    (no paths, no secrets)."""
    reranker = services.orchestrator.reranker
    description = describe_reranker(reranker)
    info = services.serving
    prewarm: PrewarmHealth | None = None
    if info.dtw is not None:
        report = None if info.prewarm is None else info.prewarm.report()
        prewarm = (
            PrewarmHealth(status="off")
            if report is None
            else PrewarmHealth(
                status=report.status,
                episodes=report.episodes,
                cached=report.cached,
                seconds=round(report.seconds, 3),
                reason=report.reason,
            )
        )
    logger = info.logger
    stats = None if logger is None else logger.stats
    return ServingHealth(
        reranker=RerankerHealth(
            kind=description.kind,
            type=description.type_name,
            log_only=description.log_only,
            profiles=tuple(
                ProfileModeHealth(profile=m.profile, mode=m.mode, model_version=m.model_version)
                for m in description.profiles
            ),
            stats=reranker_stats(reranker),
            skipped_models=tuple(
                SkippedModelHealth(
                    profile=m.profile,
                    code=m.code,
                    reason=scrub(m.reason, limit=_MAX_REASON_CHARS),
                    arm=m.arm,
                )
                for m in info.skipped_models
            ),
            ship=None if info.ship is None else _ship_health(info.ship),
            note=None if info.ltr_note is None else scrub(info.ltr_note, limit=_MAX_REASON_CHARS),
        ),
        dtw=DtwHealth(
            enabled=info.dtw is not None,
            cache_entries=0 if info.dtw is None else dtw_cache_entries(info.dtw),
            prewarm=prewarm,
        ),
        logger=(
            LoggerHealth(enabled=False)
            if stats is None
            else LoggerHealth(
                enabled=True,
                enqueued=stats.enqueued,
                written=stats.written,
                dropped=stats.dropped,
                errors=stats.errors,
                partitions=stats.partitions,
            )
        ),
        feedback=_feedback_health(state, services, remote=remote),
        log_mirror=mirror_health(info.mirror),
        promotion=promotion_health(info),
    )


def build_search_router(config: ApiConfig) -> APIRouter:
    del config  # limits are read from the per-app state; kept for a uniform router signature
    router = APIRouter(prefix="/v1", tags=["search"])

    @router.post("/search", response_model=SearchResponseBody)
    def search(
        body: SearchBody, request: Request, state: StateDep, variant: VariantDep
    ) -> SearchResponseBody:
        _check_body(body, state)
        services = _services(state)
        orchestrator = services.orchestrator
        _check_top_k(_search_top_k(body, _preset_of(orchestrator, body.usecase)), state.config)
        return _serve(
            state,
            services,
            request,
            lambda: _search_call(body, orchestrator),
            entry_point=EntryPoint.search,
            variant=variant,
            debug=body.debug,
        )

    @router.post("/search/example", response_model=SearchResponseBody)
    def search_example(
        body: ExampleBody, request: Request, state: StateDep, variant: VariantDep
    ) -> SearchResponseBody:
        _check_example_body(body, state)
        services = _services(state)
        orchestrator = services.orchestrator
        try:
            resolved = _resolve_preset(
                orchestrator,
                given=body.model_fields_set,
                usecase=body.usecase,
                profile=body.profile,
                top_k=body.top_k,
                max_per_episode=body.max_per_episode,
                exclude_same_episode=body.exclude_same_episode,
            )
        except (UnknownUseCaseError, UseCaseConfigError) as exc:
            raise _translate(exc) from exc
        if resolved.top_k is not None:  # None: the profile's default, unchecked as before
            _check_top_k(resolved.top_k, state.config)
        clip = None if body.clip is None else _decode_clip(body.clip, services)

        def call() -> SearchResponse:
            return orchestrator.search_by_example(
                ExampleQuery(
                    segment_id=body.segment_id,
                    waveform=None
                    if body.waveform is None
                    else np.asarray(body.waveform, dtype=np.float32),
                    clip=clip,
                    camera=body.camera,
                    profile=resolved.profile,
                    top_k=resolved.top_k,
                    filters=tuple(body.filters),
                    include_example=body.include_example,
                ),
                shaping=resolved.shaping,
                usecase=resolved.preset,
            )

        return _serve(
            state,
            services,
            request,
            call,
            entry_point=EntryPoint.example,
            variant=variant,
            debug=body.debug,
        )

    @router.get("/similar/{segment_id}", response_model=SearchResponseBody)
    def similar(
        request: Request,
        state: StateDep,
        segment_id: Annotated[str, Path(pattern=SEGMENT_ID_PATTERN)],
        variant: VariantDep,
        top_k: Annotated[int | None, Query(ge=1, le=MAX_TOP_K)] = None,
        profile: RankingProfile | None = None,
        debug: bool = False,
        usecase: Annotated[str | None, Query(pattern=USECASE_NAME_PATTERN)] = None,
        keep: Annotated[list[str] | None, Query()] = None,
        vary: Annotated[list[str] | None, Query()] = None,
        outcome: OutcomeRelation | None = None,
        max_per_episode: Annotated[int | None, Query(ge=1, le=MAX_PER_EPISODE)] = None,
        exclude_same_episode: bool | None = None,
    ) -> SearchResponseBody:
        """Every parameter is optional and "not given" when absent (ADR-0021 D-9): ``top_k`` >
        the preset's > the profile's; ``keep`` / ``vary`` / ``outcome`` each > the preset's >
        none / ``any``; the seed segment itself is never returned."""
        if top_k is not None:
            _check_top_k(top_k, state.config)
        keep_axes = _axes(keep, "keep")
        vary_axes = _axes(vary, "vary")
        services = _services(state)
        orchestrator = services.orchestrator
        effective = _similar_top_k(
            orchestrator, _preset_of(orchestrator, usecase), top_k=top_k, profile=profile
        )
        _check_top_k(effective, state.config)  # a plain call under a lowered cap: 422 as before
        return _serve(
            state,
            services,
            request,
            lambda: orchestrator.similar_request(
                segment_id,
                usecase=usecase,
                keep=keep_axes,
                vary=vary_axes,
                outcome=outcome,
                top_k=top_k,
                profile=profile,
                max_per_episode=max_per_episode,
                exclude_same_episode=exclude_same_episode,
            ),
            entry_point=EntryPoint.similar,
            variant=variant,
            debug=debug,
        )

    @router.get("/usecases", response_model=UseCasesBody)
    def usecases(state: StateDep) -> UseCasesBody:
        """The use-case presets of this server in name order (ADR-0021 D-10)."""
        orchestrator = _services(state).orchestrator
        try:
            registry = orchestrator.usecases
        except UseCaseConfigError as exc:
            raise _translate(exc) from exc
        return UseCasesBody(usecases=registry.presets)

    @router.get("/segments/{segment_id}")
    def get_segment(
        state: StateDep,
        segment_id: Annotated[str, Path(pattern=SEGMENT_ID_PATTERN)],
        vectors: bool = False,
    ) -> JSONResponse:
        docs = _services(state).backend.fetch([segment_id])
        if not docs:
            raise ApiError(404, "segment_not_found", "no such segment")
        exclude = None if vectors else {"vectors"}
        return JSONResponse(_public_document(docs[0].model_dump(mode="json", exclude=exclude)))

    @router.get("/health", response_model=None, responses={200: {"model": HealthBody}})
    def health(request: Request, state: StateDep) -> Response:
        services = state.services
        if services is None:
            failure = state.failure
            body = HealthBody(
                status="degraded",
                error_code=None if failure is None else failure.code,
                error_detail=None if failure is None else failure.detail,
            )
            return JSONResponse(jsonable_encoder(body), status_code=503)
        ok = HealthBody(
            status="ok",
            index=_index_health(services),
            reranker=type(services.orchestrator.reranker).__name__,
            serving=_serving_health(state, services, remote=is_remote_connection(request.scope)),
            warnings=tuple(scrub(w, limit=_MAX_REASON_CHARS * 2) for w in services.warnings),
        )
        return JSONResponse(jsonable_encoder(ok))

    return router
