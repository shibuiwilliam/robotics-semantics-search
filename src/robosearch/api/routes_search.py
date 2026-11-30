"""Search routes (CLAUDE.md 3.2 read path; ADR-0001: L6 only wires, L4 does the work).

``POST /v1/search``                    query / plan / example / filters -> ``SearchResponseBody``
``POST /v1/search/example``            query by a stored segment, a waveform and/or a clip
``GET  /v1/similar/{segment_id}``      segments similar to a stored one -> ``SearchResponseBody``
``GET  /v1/segments/{segment_id}``     one document (vectors only with ``?vectors=true``)
``GET  /v1/health``                    index manifest summary + the serving block (reranker mode
                                       per profile, DTW cache, feature-log counters, feedback,
                                       promotion status per profile)

Every search response reports the ``ranking_profile`` served, the ``model_version`` of the LTR
model that scored this query (``SearchResponse.model_version``; ``null``: the RRF order, or no
candidate) and, for a profile with an A/B experiment, ``experiment {experiment_id, arm}``
(ADR-0013 D-11; the arm is a pure function of the experiment and the server-generated query id).
``X-RoboSearch-Variant`` is accepted, validated and echoed in the ``debug`` block, never acted on.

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
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Any, Final

import numpy as np
from fastapi import APIRouter, Depends, Header, Path, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from numpy.typing import NDArray

from robosearch.api.ab import VARIANT_HEADER, VARIANT_PATTERN, Assignment, assignment_of
from robosearch.api.config import MAX_TOP_K, ApiConfig
from robosearch.api.errors import ApiError, scrub
from robosearch.api.guards import is_remote_connection, may_record_search
from robosearch.api.models import (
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
    EntryPoint,
    ImpressionItem,
    ImpressionRecord,
    ManifestMismatchError,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
)
from robosearch.schemas.uri import uri_scheme
from robosearch.search.orchestrator import (
    AllLegsFailedError,
    ExampleQuery,
    ExampleSegmentNotFoundError,
    SearchError,
    SearchResponse,
)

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
    if isinstance(exc, ValueError):  # includes pydantic.ValidationError
        return ApiError(422, "invalid_search", scrub(str(exc)))
    raise exc


def _check_top_k(top_k: int, config: ApiConfig) -> None:
    if top_k > config.max_top_k:
        raise ApiError(422, "top_k_out_of_range", f"top_k must be in [1, {config.max_top_k}]")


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
        return _serve(
            state,
            services,
            request,
            lambda: orchestrator.search(
                body.query,
                plan=body.plan,
                top_k=body.top_k,
                example_segment_id=body.example_segment_id,
                profile=body.profile,
                waveform=body.example_waveform,
                filters=body.filters,
            ),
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
        clip = None if body.clip is None else _decode_clip(body.clip, services)
        return _serve(
            state,
            services,
            request,
            lambda: services.orchestrator.search_by_example(
                ExampleQuery(
                    segment_id=body.segment_id,
                    waveform=None
                    if body.waveform is None
                    else np.asarray(body.waveform, dtype=np.float32),
                    clip=clip,
                    camera=body.camera,
                    profile=body.profile,
                    top_k=body.top_k,
                    filters=tuple(body.filters),
                    include_example=body.include_example,
                )
            ),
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
        top_k: Annotated[int, Query(ge=1, le=MAX_TOP_K)] = 20,
        profile: RankingProfile | None = None,
        debug: bool = False,
    ) -> SearchResponseBody:
        _check_top_k(top_k, state.config)
        services = _services(state)
        orchestrator = services.orchestrator
        return _serve(
            state,
            services,
            request,
            lambda: orchestrator.similar_to_segment(segment_id, top_k=top_k, profile=profile),
            entry_point=EntryPoint.similar,
            variant=variant,
            debug=debug,
        )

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
