"""Search orchestrator (L4; CLAUDE.md 3.2 read path steps 1-5, 4.5, 4.6; ADR-0001, ADR-0010).

``SearchOrchestrator.search`` / ``search_by_example`` / ``similar_to_segment`` run one query:

1. **Plan**: the text goes through the router (or a given plan is used); the plan's
   ``ranking_profile`` selects the recall plan of ``configs/search/profiles.yaml``. A request with
   natural-language text whose FINAL profile is listed under ``video_legs`` there
   (``scene_discovery``) gets the ``text_to_video_wrist`` / ``_third`` vectors added unless the
   plan has them (B-30), for a routed AND for a caller-supplied plan. A key the plan already
   carries is never replaced or duplicated; requests without text (query-by-example,
   ``similar_to_segment``, waveform-only, a plan alone) are unchanged, and example-keyed vectors
   are never touched.
2. **Query vectors**: resolved ONCE per query, keyed by ``QueryVectorKey`` (texts embedded in one
   batch per embedder with ``role="query"``; an example segment contributes its STORED vectors; a
   query waveform is embedded by the time-series embedder). A missing embedder skips that leg
   (recorded in the diagnostics), it never raises. Backends never embed. A video clip is embedded
   frame by frame and mean-pooled like indexing (``query_by_example``).
3. **Legs**: one ``RecallRequest`` per leg, hard filters on every leg, run in parallel on a thread
   pool; a failing leg is recorded and the query continues unless EVERY attempted leg failed.
   With ``event_gate`` the membership of the gate is an UNCAPPED event query (not the ``k``-limited
   displayed leg; see ``legs.event_gate_members``).
4. **RRF** over the legs (constant from the profile; competition ranks inside a leg) to the top
   ``N``.
5. **Hydration**: ``backend.fetch`` -> ``CandidatePayload`` (per-leg ranks, raw scores and
   ``components``, RRF score); the optional ``dtw`` hook attaches ``ts_match`` (Phase 3).
6. **Rerank** through the injected ``Reranker`` (default ``IdentityReranker``), then
   **per-episode Temporal IoU NMS (always)** -> display filters -> MMR (only when
   ``mmr_lambda < 1``) or the rank walk, both under the per-episode cap -> top-K, then
   ``Reranker.finalize`` with the displayed ids. All reranked candidates must carry one
   ``model_version`` (else ``RerankerContractError``); it becomes the response's.
7. **Result shaping** (ADR-0021 D-9, :class:`~robosearch.schemas.ResultShaping`):
   ``max_per_episode`` caps the displayed hits per episode; ``exclude_same_episode`` hides the
   seed segment's episode (a query with a stored example segment; ignored with a note
   otherwise). Shaping only decides what is displayed: every hydrated candidate is still
   reranked (features logged by the reranker as before), ``rank_pre_postprocess`` is the
   reranker's rank, and a shaped-out candidate is absent from ``finalize`` (``rank_displayed =
   None``) exactly like an NMS-suppressed one. The default shaping reproduces the unshaped
   output exactly; a non-default one is stated in the response ``notes``.
8. **Use-case presets** (ADR-0021 D-9, D-10; ``search/usecases.py``): ``SearchRequest.usecase``
   names a preset. A request field counts as given iff it is in ``model_fields_set``; request
   value > preset value > today's default for the ranking profile, ``top_k`` and the shaping;
   ``mmr_lambda`` comes from the preset, else the profile. Hard filters merge in tiers by field
   (query and router > preset ``default_filters`` > profile ``default_filters``; a higher tier
   replaces a lower one on the same scalar field, ``mjcf_entities`` filters are ANDed). Preset
   filters are merged after the user plan is captured, like profile defaults: they are in the
   reranker context's plan (logged) but never become ``param_targets`` and never make a
   signal-less query ``filter_only``. The applied preset is named in the response ``notes``; its
   ``keep`` / ``vary`` / ``outcome`` act only on similar-segment search (``/v1/similar``) and are
   noted as ignored elsewhere. A request without ``usecase`` runs exactly today's code path.
9. **Variation search** (ADR-0021 D-9, ``search/variation.py``; similar-segment search only):
   ``keep`` axes become exact hard filters from the seed's values, one tier between the
   request's filters and the preset's ``default_filters`` (merged after the user plan is
   captured: logged in the reranker context's plan, never ``param_targets``); ``vary`` axes
   become ``vary_axis`` display filters after NMS and the seed-episode exclusion, except
   ``task_success`` (an exact filter on the opposite value). The resolution is per field: query
   parameter > preset > default (``usecases.resolve_variation``). As with shaping, every
   hydrated candidate is still reranked and logged, ``rank_pre_postprocess`` is unchanged by
   the display filters and the default variation reproduces today's output exactly.

The embedding spaces of the query-side embedders must equal those of the index manifest
(invariant 12): a mismatch raises ``ManifestMismatchError`` at construction and on every search.

L4 imports only lower layers; ``ltr`` and ``api`` are never imported (the reranker is injected).
Deterministic: legs are collected by position, fusion sums with ``math.fsum`` and every tie is
broken by ``segment_id``, so the result does not depend on thread timing.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass, field
from types import TracebackType
from typing import Final, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from robosearch.index.base import IndexBackend
from robosearch.providers.base import ImageTextEmbedder, TextEmbedder, TSEmbedder
from robosearch.schemas import (
    LIST_FILTERABLE_FIELDS,
    CandidatePayload,
    OutcomeRelation,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
    RecallChannel,
    ResultShaping,
    SaxField,
    ScoredId,
    SearchHit,
    SearchRequest,
    SearchResult,
    SegmentDocument,
    TimeInterval,
    TsMatch,
    UseCasePreset,
    VariationAxis,
    VariationRequest,
)
from robosearch.schemas.search import Waveform
from robosearch.search._dtw.config import load_dtw_config
from robosearch.search._orchestrator.config import (
    ProfilesConfig,
    ProfileSettings,
    load_profiles_config,
)
from robosearch.search._orchestrator.defaults import describe_filter, merge_default_filters
from robosearch.search._orchestrator.errors import (
    AllLegsFailedError,
    ExampleSegmentNotFoundError,
    RerankerContractError,
    SearchError,
)
from robosearch.search._orchestrator.fusion import FusedHit, rrf_fuse
from robosearch.search._orchestrator.legs import (
    LegDiagnostic,
    LegOutcome,
    build_legs,
    event_gate_members,
    run_legs,
)
from robosearch.search._orchestrator.params import derive_param_targets, example_soft_boosts
from robosearch.search._orchestrator.vectors import (
    ExampleMedia,
    QueryVectorResolver,
    check_embedders_match_manifest,
    fetch_example,
)
from robosearch.search._orchestrator.video_legs import add_video_legs, clean_embed_text
from robosearch.search.postprocess import (
    DisplayFilter,
    IntervalKey,
    Suppression,
    exclude_episode_filter,
    matched_interval_key,
    postprocess_detailed,
    segment_interval_key,
)
from robosearch.search.query_by_example import (
    ExampleLimits,
    ExampleQuery,
    WaveformReader,
    check_limits,
    order_score_ties,
    prepare_segment_waveform,
    read_segment_waveform,
)
from robosearch.search.query_router import QueryRouter, RouterDiagnostics, default_router
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate, Reranker
from robosearch.search.usecases import (
    UseCaseRegistry,
    default_usecases,
    preset_shaping,
    resolve_variation,
)
from robosearch.search.variation import (
    NO_VARIATION,
    SeedHasNoObjectError,
    VariationConflictsFilterError,
    VariationError,
    VariationPlan,
    check_conflicts,
    plan_variation,
)

__all__ = [
    "AllLegsFailedError",
    "DtwAttach",
    "ExampleQuery",
    "ExampleSegmentNotFoundError",
    "LegDiagnostic",
    "ProfilesConfig",
    "RerankerContractError",
    "SearchError",
    "SearchOrchestrator",
    "SearchResponse",
    "SearchTimings",
    "SeedHasNoObjectError",
    "VariationConflictsFilterError",
    "VariationError",
    "clean_embed_text",
    "request_shaping",
]

_log = logging.getLogger(__name__)

DtwAttach = Callable[[QueryContext, Sequence[CandidatePayload]], Mapping[str, TsMatch | None]]
"""Phase 3 hook (``search/dtw_reranker.py``): ``(ctx, candidates) -> {segment_id: TsMatch | None}``.

Called once per query, only when the plan carries a waveform, on the best ``dtw_top_n`` fused
candidates (a batch, so the implementation can read the 50 Hz slices concurrently). A candidate
absent from the mapping, or mapped to ``None``, keeps ``ts_match = None``.
"""

_MAX_TOP_K: Final[int] = 1000  # SearchRequest.top_k upper bound

_NO_SHAPING: Final[ResultShaping] = ResultShaping()  # today's behaviour: no cap, no exclusion


def request_shaping(request: SearchRequest, fallback: ResultShaping | None = None) -> ResultShaping:
    """The shaping of ``request`` over ``fallback`` (ADR-0021 D-9 precedence).

    A field counts as given iff it is in ``request.model_fields_set``; a given field wins over
    ``fallback`` (the preset's resolved shaping; ``None``: today's default, no cap and no
    exclusion). An explicit ``null`` is given too and means today's default for that field
    (``max_per_episode: null`` = no cap, ``exclude_same_episode: null`` = no exclusion), so a
    request can switch a preset's shaping off.
    """
    base = _NO_SHAPING if fallback is None else fallback
    given = request.model_fields_set
    cap = request.max_per_episode if "max_per_episode" in given else base.max_per_episode
    exclude = (
        bool(request.exclude_same_episode)
        if "exclude_same_episode" in given
        else base.exclude_same_episode
    )
    return ResultShaping(max_per_episode=cap, exclude_same_episode=exclude)


@dataclass(frozen=True, slots=True)
class SearchTimings:
    """Wall-clock milliseconds per stage (``total_ms`` includes everything, routing too)."""

    plan_ms: float = 0.0
    vectors_ms: float = 0.0
    recall_ms: float = 0.0
    fusion_ms: float = 0.0
    hydrate_ms: float = 0.0
    dtw_ms: float = 0.0
    rerank_ms: float = 0.0
    postprocess_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class SearchResponse:
    """The outcome of one query.

    ``candidates`` / ``scores`` are the displayed list (after NMS, result shaping, MMR and top-K,
    best first;
    ``scores`` are the reranker scores). ``n_fused`` counts the fused hits that entered hydration
    (after a ``candidate_filter``); ``n_fused_before_filter`` the fused top-N before it (equal when
    no filter was given). ``rank_pre_postprocess`` maps EVERY reranked candidate to
    its 1-based position in the output of ``Reranker.rerank`` (the logged rank; shaping does not
    change it); ``suppressed`` says why the others are not displayed (``nms_overlap``,
    ``same_episode``, ``episode_cap``, ``mmr_not_selected``, ``top_k``, or a display filter's
    reason). ``context`` is exactly what the reranker saw (query
    vectors, param targets) so L5/L6 can log it. ``model_version`` is the one version shared by ALL
    reranked candidates of this query, displayed or not (ADR-0013 D-11); ``None`` when they were
    not model-scored (the RRF order) or there were no candidates.
    """

    query_id: str
    plan: ParsedSearchPlan
    ranking_profile: RankingProfile
    context: QueryContext
    candidates: tuple[CandidatePayload, ...]
    scores: tuple[float, ...]
    legs: tuple[LegDiagnostic, ...]
    timings: SearchTimings
    rank_pre_postprocess: Mapping[str, int]
    suppressed: tuple[Suppression, ...] = ()
    router: RouterDiagnostics | None = None
    query_text: str | None = None
    n_fused: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)
    n_fused_before_filter: int = -1
    model_version: str | None = None

    def __post_init__(self) -> None:
        if self.n_fused_before_filter < 0:  # not given: no candidate filter ran
            object.__setattr__(self, "n_fused_before_filter", self.n_fused)

    @property
    def displayed_ids(self) -> tuple[str, ...]:
        return tuple(c.segment_id for c in self.candidates)

    def hits(self) -> tuple[SearchHit, ...]:
        """The displayed list as API ``SearchHit`` s (rank 1-based in display order)."""
        out: list[SearchHit] = []
        for rank, (cand, score) in enumerate(zip(self.candidates, self.scores, strict=True), 1):
            seg = cand.segment
            interval = None
            if cand.ts_match is not None:
                interval = TimeInterval(
                    start_sec=cand.ts_match.match_start_sec, end_sec=cand.ts_match.match_end_sec
                )
            explain: dict[str, JsonValue] = {
                "rrf_score": cand.rrf_score,
                "rank_pre_postprocess": self.rank_pre_postprocess[cand.segment_id],
                "channel_scores": {k: float(v) for k, v in cand.channel_scores.items()},
            }
            out.append(
                SearchHit(
                    segment_id=seg.segment_id,
                    episode_id=seg.episode_id,
                    start_sec=seg.start_sec,
                    end_sec=seg.end_sec,
                    score=score,
                    rank=rank,
                    channel_ranks=dict(cand.channel_ranks),
                    matched_interval=interval,
                    explain=explain,
                )
            )
        return tuple(out)

    def to_result(self, *, debug: bool = False) -> SearchResult:
        """The wire form (``SearchResult``); the plan is included only when ``debug``."""
        return SearchResult(
            query_id=self.query_id,
            ranking_profile=self.ranking_profile,
            hits=self.hits(),
            plan=self.plan if debug else None,
        )


def _ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000.0


class SearchOrchestrator:
    """Runs queries against an ``IndexBackend`` (see the module docstring).

    The backend, the embedders and the reranker are owned by the caller; :meth:`close` only
    releases the thread pool this object created itself. Safe to share between threads (no
    per-query state is kept on the instance), provided the injected parts are.
    """

    def __init__(
        self,
        backend: IndexBackend,
        *,
        router: QueryRouter | None = None,
        text_embedder: TextEmbedder | None = None,
        image_embedder: ImageTextEmbedder | None = None,
        ts_embedder: TSEmbedder | None = None,
        reranker: Reranker | None = None,
        profiles: ProfilesConfig | None = None,
        executor: Executor | None = None,
        dtw: DtwAttach | None = None,
        query_id_factory: Callable[[], str] | None = None,
        example_limits: ExampleLimits | None = None,
        waveform_reader: WaveformReader | None = None,
        usecases: UseCaseRegistry | None = None,
    ) -> None:
        self._backend = backend
        self._usecases = usecases  # None: the repository's presets, loaded on first use
        self._router = router
        self._text = text_embedder
        self._image = image_embedder
        self._ts = ts_embedder
        self._reranker: Reranker = reranker if reranker is not None else IdentityReranker()
        self._profiles = profiles if profiles is not None else load_profiles_config()
        self._own_executor: ThreadPoolExecutor | None = None
        if executor is None:
            self._own_executor = ThreadPoolExecutor(
                max_workers=self._profiles.executor.max_workers,
                thread_name_prefix="robosearch-recall",
            )
            executor = self._own_executor
        self._executor: Executor = executor
        self._dtw = dtw
        self._new_query_id = query_id_factory or (lambda: uuid.uuid4().hex)
        self._example_limits = example_limits
        self._waveform_reader: WaveformReader = (
            waveform_reader if waveform_reader is not None else read_segment_waveform
        )
        try:
            self._check_manifest()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ lifecycle
    @property
    def profiles(self) -> ProfilesConfig:
        return self._profiles

    @property
    def reranker(self) -> Reranker:
        return self._reranker

    @property
    def usecases(self) -> UseCaseRegistry:
        """The use-case presets (the injected registry, else ``configs/search/usecases``)."""
        if self._usecases is None:
            self._usecases = default_usecases()
        return self._usecases

    def close(self) -> None:
        """Shut down the thread pool created by this orchestrator (idempotent)."""
        if self._own_executor is not None:
            self._own_executor.shutdown(wait=True)
            self._own_executor = None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _check_manifest(self) -> dict[str, int]:
        manifest = self._backend.manifest()
        check_embedders_match_manifest(
            manifest,
            text_embedder=self._text,
            image_embedder=self._image,
            ts_embedder=self._ts,
        )
        return {v.field: v.dims for v in manifest.vector_fields}

    # ------------------------------------------------------------------ public API
    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        top_k: int | None = None,
        example_segment_id: str | None = None,
        profile: RankingProfile | str | None = None,
        waveform: Waveform | None = None,
        filters: Sequence[RangeFilter] = (),
        sax_tokens: Mapping[SaxField, str] | None = None,
        query_id: str | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
    ) -> SearchResponse:
        """Run one query.

        ``plan`` (when given) is not routed: it is used instead of the router's, and ``text`` is
        carried into the response and the reranker context; otherwise ``text`` is routed (with
        ``waveform`` attached). In both cases, a non-blank ``text`` whose final ranking profile is
        configured under ``video_legs`` adds the missing ``text_to_video_*`` vector queries to the
        plan (module docstring; the response plan shows them). ``filters`` are added to the
        plan's hard filters. ``profile`` overrides the plan's ranking profile. ``top_k`` defaults
        to the profile's. ``example_segment_id`` adds the example's stored vectors as query
        vectors and its parameters as targets; the example is never returned. ``sax_tokens``
        (Phase 3) enables the ``sax_ngram`` leg. ``candidate_filter`` (``segment_id -> keep``) drops
        fused hits right after RRF fusion, before hydration, DTW, rerank, NMS / MMR and top-K; the
        pool is not back-filled and RRF scores are not recomputed (see :meth:`_run`).
        ``shaping`` (``None``: no cap, no exclusion) caps the displayed hits per episode and, with
        ``example_segment_id``, can hide the example's episode (module docstring, step 7).
        ``usecase`` applies the in-pipeline parts of a preset (module docstring, step 8): its
        ``default_filters`` tier, its ``mmr_lambda`` and the response note. The profile,
        ``top_k`` and ``shaping`` are NOT read from it here: the caller resolves them by the
        request precedence and passes them (as :meth:`search_request` does).

        Raises ``ValueError`` for invalid input, ``ExampleSegmentNotFoundError`` for an unknown
        example, ``ManifestMismatchError`` when the embedders do not match the index and
        ``AllLegsFailedError`` when every attempted leg failed.
        """
        started = time.perf_counter()
        if top_k is not None and not 1 <= top_k <= _MAX_TOP_K:
            raise ValueError(f"top_k must be in [1, {_MAX_TOP_K}], got {top_k}")
        query = text if text is not None and text.strip() else None
        if plan is None and not (
            query is not None or waveform is not None or example_segment_id or filters
        ):
            raise ValueError("provide at least one of text, plan, waveform, example or filters")
        if plan is not None and waveform is not None and plan.ts_query_waveform is not None:
            raise ValueError("the plan already has a waveform; do not pass `waveform` as well")
        router_diag: RouterDiagnostics | None = None
        if plan is None:
            if query is not None:
                router = self._router if self._router is not None else default_router()
                plan, router_diag = router.route_with_diagnostics(query, waveform=waveform)
            elif waveform is not None:
                plan = ParsedSearchPlan(
                    ts_query_waveform=waveform, ranking_profile=RankingProfile.sensor_anomaly_debug
                )
            else:
                plan = ParsedSearchPlan()
        elif waveform is not None:
            plan = ParsedSearchPlan.model_validate(
                plan.model_dump(mode="python") | {"ts_query_waveform": waveform}
            )
        if filters:
            plan = plan.model_copy(update={"hard_filters": (*plan.hard_filters, *filters)})
        if profile is not None and RankingProfile(profile) is not plan.ranking_profile:
            plan = plan.model_copy(update={"ranking_profile": RankingProfile(profile)})
        pre_notes: list[str] = []
        if query is not None:
            # text-to-video legs of the FINAL profile (B-30) for routed AND caller-supplied plans:
            # the same legs the LTR collection and evaluation put into their plans, so training and
            # serving match (invariant 6). Idempotent: a key the plan already has is kept.
            plan, added_legs = add_video_legs(plan, query, self._profiles.video_legs)
            if added_legs:
                pre_notes.append("video_legs added: " + str(list(added_legs)))
        example = None
        if example_segment_id is not None:
            if plan.ts_query_waveform is not None:
                raise ValueError("example_segment_id and a query waveform are mutually exclusive")
            example = fetch_example(self._backend, example_segment_id)
            if example is None:
                raise ExampleSegmentNotFoundError(example_segment_id)
        return self._run(
            plan,
            example=example,
            top_k=top_k,
            sax_tokens=sax_tokens,
            query_id=query_id,
            query_text=query,
            router_diag=router_diag,
            started=started,
            pre_notes=pre_notes,
            candidate_filter=candidate_filter,
            shaping=shaping,
            usecase=usecase,
        )

    def search_request(
        self,
        request: SearchRequest,
        *,
        candidate_filter: Callable[[str], bool] | None = None,
    ) -> SearchResponse:
        """Run a validated API ``SearchRequest`` (text, example id / waveform, filters, profile,
        result shaping via :func:`request_shaping`, use-case preset).

        With ``request.usecase`` the preset is resolved (:class:`UnknownUseCaseError`, a
        ``ValueError``, for an unknown name) and every parameter follows ADR-0021 D-9: a field in
        ``request.model_fields_set`` wins (an explicit ``ranking_profile: null`` means the
        router's choice), else the preset's value, else today's default. Without ``usecase`` the
        call is exactly today's.
        """
        preset: UseCasePreset | None = None
        profile = request.ranking_profile
        top_k = request.top_k
        shaping_fallback: ResultShaping | None = None
        if request.usecase is not None:
            preset = self.usecases.get(request.usecase)
            given = request.model_fields_set
            if "ranking_profile" not in given:
                profile = preset.ranking_profile
            if "top_k" not in given and preset.top_k is not None:
                top_k = preset.top_k
            shaping_fallback = preset_shaping(preset)
        return self.search(
            request.text,
            top_k=top_k,
            example_segment_id=request.example_segment_id,
            profile=profile,
            waveform=request.example_waveform,
            filters=request.filters,
            candidate_filter=candidate_filter,
            shaping=request_shaping(request, fallback=shaping_fallback),
            usecase=preset,
        )

    def similar_to_segment(
        self,
        segment_id: str,
        *,
        top_k: int | None = None,
        profile: RankingProfile | str | None = None,
        filters: Sequence[RangeFilter] = (),
        query_id: str | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
        variation: VariationRequest | None = None,
    ) -> SearchResponse:
        """Segments similar to the stored segment ``segment_id`` (never the segment itself).

        A thin wrapper of :meth:`search_by_example` without the example's waveform (no DTW) and
        with ``include_example=False``; the profile defaults to
        ``similar_to_segment.default_profile`` (``scene_discovery``). The example's STORED vectors
        become the example-keyed query vectors (text, wrist / third person video, canonical and
        robot motion; null vectors, e.g. of an unrendered example, skip their legs), its
        parameters become the ``param_only`` soft boosts (weights from ``similar_to_segment`` in
        ``profiles.yaml``) and the ``param_targets``.
        Fusion, rerank, NMS / MMR and top-K are the same as for :meth:`search`. ``filters`` are
        hard filters;
        ``candidate_filter`` is as for :meth:`search`. ``shaping`` as for :meth:`search`: with
        ``exclude_same_episode`` no segment of the seed's episode is displayed. ``usecase`` as
        for :meth:`search` (in-pipeline parts only; the caller resolves the profile, ``top_k``
        and ``shaping``).

        ``variation`` (ADR-0021 D-9; module docstring step 9) is the resolved keep / vary /
        outcome; ``None`` means "not given": the preset's (``resolve_variation(usecase)``), else
        none. A default :class:`VariationRequest` runs exactly the plain similar search. Raises
        :class:`SeedHasNoObjectError` when ``object`` is kept or varied on a seed without an
        ``object_*`` entity and :class:`VariationConflictsFilterError` when a keep axis (or the
        ``task_success`` of ``vary`` / ``outcome``) filters a scalar field ``filters`` already
        filters on (both ``ValueError``; ``.code`` is the API error code).
        """
        cfg = self._profiles.similar
        resolved = resolve_variation(usecase) if variation is None else variation
        return self._by_example(
            ExampleQuery(
                segment_id=segment_id,
                profile=RankingProfile(profile) if profile is not None else cfg.default_profile,
                top_k=top_k,
                filters=tuple(filters),
                include_example=False,
                use_segment_waveform=False,
                query_id=query_id,
                rrf_weights={},  # the profile's own weights, as before
                candidate_filter=candidate_filter,
            ),
            shaping=shaping,
            usecase=usecase,
            variation=resolved,
        )

    def similar_request(
        self,
        segment_id: str,
        *,
        usecase: str | None = None,
        keep: Sequence[VariationAxis | str] | None = None,
        vary: Sequence[VariationAxis | str] | None = None,
        outcome: OutcomeRelation | str | None = None,
        top_k: int | None = None,
        profile: RankingProfile | str | None = None,
        max_per_episode: int | None = None,
        exclude_same_episode: bool | None = None,
        filters: Sequence[RangeFilter] = (),
        query_id: str | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
    ) -> SearchResponse:
        """``GET /v1/similar/{segment_id}`` with the ADR-0021 D-9 precedence resolved here.

        Every optional argument is "not given" when ``None`` (an absent query parameter); a given
        value wins over the preset named by ``usecase``, which wins over today's default:
        ``profile`` > ``ranking_profile`` > ``similar_to_segment.default_profile``; ``top_k`` >
        preset ``top_k`` > the profile's; ``max_per_episode`` / ``exclude_same_episode`` >
        the preset's > no cap / no exclusion; ``keep``, ``vary``, ``outcome`` each separately via
        :func:`~robosearch.search.usecases.resolve_variation` (an EMPTY ``keep`` / ``vary`` is
        given and means "none", overriding the preset). Axis names and outcomes may be passed as
        strings. Without ``usecase`` and with every variation and shaping argument ``None`` the
        call is exactly ``similar_to_segment(segment_id, top_k=..., profile=..., filters=...)``.

        Raises :class:`~robosearch.search.usecases.UnknownUseCaseError` (unknown preset),
        ``ValueError`` (unknown axis or outcome, a combination breaking the
        :class:`VariationRequest` rules), :class:`SeedHasNoObjectError`,
        :class:`VariationConflictsFilterError`, ``ExampleSegmentNotFoundError`` and the errors
        of :meth:`search`.
        """
        preset = self.usecases.get(usecase) if usecase is not None else None
        if profile is None and preset is not None:
            profile = preset.ranking_profile
        if top_k is None and preset is not None:
            top_k = preset.top_k
        base = preset_shaping(preset) if preset is not None else _NO_SHAPING
        if max_per_episode is None:
            max_per_episode = base.max_per_episode
        if exclude_same_episode is None:
            exclude_same_episode = base.exclude_same_episode
        shaping = ResultShaping(
            max_per_episode=max_per_episode, exclude_same_episode=exclude_same_episode
        )
        variation = resolve_variation(
            preset,
            keep=None if keep is None else tuple(VariationAxis(a) for a in keep),
            vary=None if vary is None else tuple(VariationAxis(a) for a in vary),
            outcome=None if outcome is None else OutcomeRelation(outcome),
        )
        return self.similar_to_segment(
            segment_id,
            top_k=top_k,
            profile=profile,
            filters=filters,
            query_id=query_id,
            candidate_filter=candidate_filter,
            shaping=shaping,
            usecase=preset,
            variation=variation,
        )

    def search_by_example(
        self,
        query: ExampleQuery,
        *,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
    ) -> SearchResponse:
        """Query by example: a stored segment, a raw 50 Hz waveform and/or a video clip.

        See ``robosearch.search.query_by_example``. The plan carries the waveform (a segment's own
        ``canonical_50hz`` slice unless ``query.waveform`` overrides it), so the DTW hook runs and
        attaches ``ts_match``; the example's stored vectors, the pooled clip embedding and the
        embedded waveform become keyed query vectors; the example's parameters become soft boosts
        and ``param_targets``. The profile defaults to ``query_by_example.default_profile``
        (``sensor_anomaly_debug``; ``visual_profile`` for a clip alone). With ``include_example``
        (default ``True``) the example's own segment is a candidate like any other and NMS still
        applies; same-episode ties are ordered by ``query_by_example.order_score_ties``.
        ``shaping`` as for :meth:`search`; ``exclude_same_episode`` needs ``query.segment_id``
        (a waveform or clip alone has no seed episode: the flag is ignored with a note).
        ``usecase`` as for :meth:`search` (in-pipeline parts only).

        Raises ``ValueError`` for out-of-limit input, ``ExampleSegmentNotFoundError`` for an
        unknown segment, ``ManifestMismatchError`` and ``AllLegsFailedError`` as :meth:`search`.
        """
        return self._by_example(query, shaping=shaping, usecase=usecase, variation=None)

    def _by_example(
        self,
        query: ExampleQuery,
        *,
        shaping: ResultShaping | None,
        usecase: UseCasePreset | None,
        variation: VariationRequest | None,
    ) -> SearchResponse:
        """:meth:`search_by_example` plus the variation of similar-segment search.

        ``variation=None``: not a similar-segment query (a preset's keep / vary / outcome are
        noted as ignored); otherwise the variation is applied around the stored example (the
        seed) and the preset's keep / vary / outcome count as applied (they were resolved into
        ``variation`` by the caller).
        """
        started = time.perf_counter()
        cfg = self._profiles.example
        limits = self._limits()
        check_limits(query, limits)
        example: SegmentDocument | None = None
        if query.segment_id is not None:
            example = fetch_example(self._backend, query.segment_id)
            if example is None:
                raise ExampleSegmentNotFoundError(query.segment_id)
        vplan = VariationPlan()
        if variation is not None and variation != NO_VARIATION:
            if example is None:
                raise ValueError("keep / vary / outcome need a seed segment")
            vplan = plan_variation(example, variation)
            check_conflicts(vplan, query.filters)
        notes: list[str] = list(vplan.notes)
        wave: NDArray[np.float32] | None = query.waveform
        if wave is None and example is not None and query.use_segment_waveform:
            wave = self._segment_waveform(example, limits, notes)
        has_ts = wave is not None or (example is not None and query.use_segment_waveform)
        profile = query.profile
        if profile is None:
            profile = cfg.default_profile if has_ts else cfg.visual_profile
        plan = ParsedSearchPlan(
            hard_filters=query.filters,
            soft_boosts=()
            if example is None
            else example_soft_boosts(example, self._profiles.similar),
            ts_query_waveform=None if wave is None else wave.astype(np.float64).tolist(),
            ranking_profile=profile,
        )
        include = cfg.include_example if query.include_example is None else query.include_example
        return self._run(
            plan,
            example=example,
            top_k=query.top_k,
            sax_tokens=None,
            query_id=query.query_id,
            query_text=None,
            router_diag=None,
            started=started,
            media=ExampleMedia(
                clip=query.clip,
                clip_keys=query.clip_keys,
                waveform_wins=query.waveform is not None,
            ),
            exclude_example=not include,
            order_ties=plan.ts_query_waveform is not None,
            pre_notes=notes,
            rrf_weights=cfg.rrf_weights if query.rrf_weights is None else query.rrf_weights,
            candidate_filter=query.candidate_filter,
            shaping=shaping,
            display_filters=vplan.display_filters,
            usecase=usecase,
            variation_filters=vplan.hard_filters,
            variation_applies=variation is not None,
        )

    def _limits(self) -> ExampleLimits:
        if self._example_limits is None:
            self._example_limits = ExampleLimits.from_configs(
                self._profiles.example, load_dtw_config()
            )
        return self._example_limits

    def _segment_waveform(
        self, example: SegmentDocument, limits: ExampleLimits, notes: list[str]
    ) -> NDArray[np.float32] | None:
        """The example's own 50 Hz slice fitted to the DTW limits (``None``: vectors only)."""
        try:
            rows = self._waveform_reader(example)
        except Exception as exc:  # the exact stage is an enhancement: a missing Zarr is a note
            notes.append(f"example waveform unavailable: {type(exc).__name__}")
            _log.warning("cannot read the example waveform of %s: %s", example.segment_id, exc)
            return None
        wave, note = prepare_segment_waveform(rows, limits)
        if note is not None:
            notes.append(note)
        return wave

    # ------------------------------------------------------------------ pipeline
    def _run(
        self,
        plan: ParsedSearchPlan,
        *,
        example: SegmentDocument | None,
        top_k: int | None,
        sax_tokens: Mapping[SaxField, str] | None,
        query_id: str | None,
        query_text: str | None,
        router_diag: RouterDiagnostics | None,
        started: float,
        media: ExampleMedia | None = None,
        exclude_example: bool = True,
        order_ties: bool = False,
        pre_notes: Sequence[str] = (),
        rrf_weights: Mapping[RecallChannel, float] | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
        shaping: ResultShaping | None = None,
        display_filters: Sequence[DisplayFilter] = (),
        usecase: UseCasePreset | None = None,
        variation_filters: Sequence[RangeFilter] = (),
        variation_applies: bool = False,
    ) -> SearchResponse:
        """The shared pipeline of every entry point (module docstring).

        ``shaping`` and ``display_filters`` act only after NMS (see
        :func:`~robosearch.search.postprocess.postprocess_detailed`): the seed-episode exclusion
        of ``shaping`` runs first, then ``display_filters`` in order (the hook the variation
        search uses; each filter carries its suppression reason). ``variation_filters`` (the
        keep tier of a similar-segment variation) sit between the plan's filters and the
        preset's; they must not repeat a scalar field of the plan (checked by the caller,
        re-checked here). ``usecase`` adds its ``default_filters`` tier between those and the
        profile's, replaces the profile's ``mmr_lambda`` when it sets one, and is named in the
        notes; with ``variation_applies`` its keep / vary / outcome are not noted as ignored.
        """
        settings = self._profiles.get(plan.ranking_profile)
        k_final = settings.top_k if top_k is None else top_k
        qid = query_id if query_id else self._new_query_id()
        notes: list[str] = list(pre_notes)
        mmr_lambda = settings.mmr_lambda
        # variation, preset and profile default hard filters (ADR-0021 D-9, D-030): merged here
        # so EVERY entry path gets them and the recall legs, the event gate, the reranker context
        # and the response plan all see them; the user plan (param_targets, filter_only) never
        # does
        user_plan = plan
        plan_filters = plan.hard_filters
        variation_fields: frozenset[str] = frozenset()
        if variation_filters:
            by_variation = merge_default_filters(plan_filters, variation_filters)
            if by_variation.overridden:
                raise VariationConflictsFilterError([f.field for f in by_variation.overridden])
            plan_filters = by_variation.filters
            variation_fields = frozenset(
                f.field for f in variation_filters if f.field not in LIST_FILTERABLE_FIELDS
            )
        if usecase is not None:
            plan_filters, mmr_lambda = _apply_usecase(
                usecase,
                plan_filters,
                mmr_lambda,
                notes,
                variation_fields=variation_fields,
                variation_applies=variation_applies,
            )
        merged = merge_default_filters(plan_filters, settings.default_filters)
        if merged.filters != plan.hard_filters:
            plan = plan.model_copy(update={"hard_filters": merged.filters})
        if merged.applied:
            notes.append(
                "default_filters applied: " + str([describe_filter(f) for f in merged.applied])
            )
        query_fields = {f.field for f in user_plan.hard_filters}
        by_query = [f.field for f in merged.overridden if f.field in query_fields]
        by_keep = [f.field for f in merged.overridden if f.field in variation_fields]
        by_usecase = [
            f.field
            for f in merged.overridden
            if f.field not in query_fields and f.field not in variation_fields
        ]
        if by_query:
            notes.append("default_filters overridden by the query: " + str(by_query))
        if by_keep:
            notes.append("default_filters overridden by the variation: " + str(by_keep))
        if by_usecase:
            notes.append("default_filters overridden by the usecase: " + str(by_usecase))
        t_plan = _ms(started)

        # -- query vectors (manifest re-checked: a re-index may have changed the spaces)
        t0 = time.perf_counter()
        dims = self._check_manifest()
        resolver = QueryVectorResolver(
            dims,
            text_embedder=self._text,
            image_embedder=self._image,
            ts_embedder=self._ts,
        )
        example_doc = example
        resolved = resolver.resolve(plan, example=example_doc, media=media)
        ctx = QueryContext(
            query_id=qid,
            plan=plan,
            query_vectors=resolved.vectors,
            param_targets=derive_param_targets(user_plan, example_doc),
            example_segment_id=None if example_doc is None else example_doc.segment_id,
            query_text=query_text,
        )
        t_vectors = _ms(t0)

        # -- recall legs
        t0 = time.perf_counter()
        specs, skipped = build_legs(
            plan,
            settings,
            resolved.vectors,
            resolved.unresolved,
            sax_tokens=sax_tokens,
            filter_only=bool(user_plan.hard_filters),
        )
        outcomes = run_legs(self._backend, self._executor, specs)
        diagnostics = sorted([*skipped, *(o.diagnostic for o in outcomes)], key=lambda d: d.leg_id)
        failed = [o for o in outcomes if o.error is not None]
        for o in failed:
            _log.warning("recall leg %s failed: %s", o.spec.leg_id, o.error)
        if outcomes and len(failed) == len(outcomes):
            raise AllLegsFailedError([f"{o.spec.leg_id}: {o.error}" for o in failed])
        allowed = _event_gate(self._backend, plan, outcomes, settings, notes)
        t_recall = _ms(t0)

        # -- fusion
        t0 = time.perf_counter()
        exclude = None if example_doc is None or not exclude_example else example_doc.segment_id
        fused = rrf_fuse(
            _leg_hits(outcomes, exclude, allowed),
            constant=settings.rrf_constant,
            top_n=settings.fuse_top_n,
            weights={
                str(c): w
                for c, w in {
                    **settings.weights_for_text(query_text),
                    **(rrf_weights or {}),
                }.items()
            },
        )
        n_before_filter = len(fused)
        if candidate_filter is not None:
            # Applied to the fused top-N only: no back-fill, RRF scores / ranks untouched, order
            # of the kept hits unchanged. A raising filter is a caller error and propagates.
            fused = [h for h in fused if candidate_filter(h.segment_id)]
            notes.append(
                f"candidate_filter dropped {n_before_filter - len(fused)} of "
                f"{n_before_filter} fused hits"
            )
        t_fusion = _ms(t0)

        # -- hydration (+ DTW hook)
        t0 = time.perf_counter()
        payloads = self._hydrate(fused)
        if len(payloads) < len(fused):
            notes.append(f"{len(fused) - len(payloads)} fused candidates vanished before fetch")
        t_hydrate = _ms(t0)
        t0 = time.perf_counter()
        payloads = self._attach_dtw(ctx, payloads, settings, notes)
        t_dtw = _ms(t0)

        # -- rerank, NMS (always) -> MMR (if lambda < 1) -> top-K, finalize
        t0 = time.perf_counter()
        ordered, scores, pre_rank, model_version = self._rerank(ctx, payloads)
        t_rerank = _ms(t0)
        t0 = time.perf_counter()
        if order_ties:  # exact score ties only; pre_rank (the logged rank) stays the reranker's
            ordered = order_score_ties(ordered, scores)
        nms_key: IntervalKey = (
            matched_interval_key if settings.nms_interval == "matched" else segment_interval_key
        )
        shown = _NO_SHAPING if shaping is None else shaping
        hide = _display_filters(shown, example_doc, display_filters, notes)
        final = postprocess_detailed(
            ordered,
            nms_iou_threshold=settings.nms_iou_threshold,
            mmr_lambda=mmr_lambda,
            k=k_final,
            scores=scores,
            nms_key=nms_key,
            display_filters=hide,
            max_per_episode=shown.max_per_episode,
        )
        t_post = _ms(t0)
        if payloads:
            try:
                self._reranker.finalize(ctx, final.displayed_ids)
            except Exception as exc:  # bookkeeping must not fail the query
                notes.append(f"reranker.finalize failed: {type(exc).__name__}")
                _log.warning("reranker.finalize failed: %s", exc)

        return SearchResponse(
            query_id=qid,
            plan=plan,
            ranking_profile=plan.ranking_profile,
            context=ctx,
            candidates=final.candidates,
            scores=tuple(scores[c.segment_id] for c in final.candidates),
            legs=tuple(diagnostics),
            timings=SearchTimings(
                plan_ms=t_plan,
                vectors_ms=t_vectors,
                recall_ms=t_recall,
                fusion_ms=t_fusion,
                hydrate_ms=t_hydrate,
                dtw_ms=t_dtw,
                rerank_ms=t_rerank,
                postprocess_ms=t_post,
                total_ms=_ms(started),
            ),
            rank_pre_postprocess=pre_rank,
            suppressed=final.suppressed,
            router=router_diag,
            query_text=query_text,
            n_fused=len(fused),
            notes=tuple(notes),
            n_fused_before_filter=n_before_filter,
            model_version=model_version,
        )

    def _hydrate(self, fused: Sequence[FusedHit]) -> list[CandidatePayload]:
        if not fused:
            return []
        docs = {d.segment_id: d for d in self._backend.fetch([h.segment_id for h in fused])}
        payloads: list[CandidatePayload] = []
        for hit in fused:
            doc = docs.get(hit.segment_id)
            if doc is None:  # dropped by a concurrent re-index between recall and fetch
                continue
            payloads.append(
                CandidatePayload(
                    segment=doc,
                    channel_scores=dict(hit.scores),
                    channel_ranks=dict(hit.ranks),
                    channel_components={leg: dict(c) for leg, c in hit.components.items()},
                    rrf_score=hit.rrf_score,
                )
            )
        return payloads

    def _attach_dtw(
        self,
        ctx: QueryContext,
        payloads: list[CandidatePayload],
        settings: ProfileSettings,
        notes: list[str],
    ) -> list[CandidatePayload]:
        if self._dtw is None or ctx.ts_query_waveform is None or not payloads:
            return payloads
        head = payloads[: settings.dtw_top_n]
        try:
            matches = self._dtw(ctx, head)
        except Exception as exc:  # exact reranking is an enhancement, not a precondition
            notes.append(f"dtw failed: {type(exc).__name__}")
            _log.warning("dtw hook failed: %s", exc)
            return payloads
        out: list[CandidatePayload] = []
        for cand in payloads:
            match = matches.get(cand.segment_id)
            out.append(cand if match is None else cand.model_copy(update={"ts_match": match}))
        return out

    def _rerank(
        self, ctx: QueryContext, payloads: list[CandidatePayload]
    ) -> tuple[list[CandidatePayload], dict[str, float], dict[str, int], str | None]:
        """``(ordered, scores, rank_pre_postprocess, model_version)`` of the checked output."""
        if not payloads:
            return [], {}, {}, None
        ranked: list[RerankedCandidate] = self._reranker.rerank(ctx, payloads)
        by_id = {c.segment_id: c for c in payloads}
        out_ids = [r.candidate_id for r in ranked]
        if len(out_ids) != len(set(out_ids)) or set(out_ids) != set(by_id):
            raise RerankerContractError(
                f"reranker returned {len(out_ids)} ids ({len(set(out_ids))} distinct) for "
                f"{len(by_id)} candidates; it must score every candidate exactly once"
            )
        versions = {r.model_version for r in ranked}
        if len(versions) > 1:  # None next to a version is mixed too
            shown = sorted(repr(v) for v in versions)
            raise RerankerContractError(
                f"reranker returned {len(versions)} model_version values in one call "
                f"({', '.join(shown)}); every candidate must carry the same one"
            )
        ordered = [by_id[i] for i in out_ids]
        scores = {r.candidate_id: r.score for r in ranked}
        pre_rank = {cid: pos for pos, cid in enumerate(out_ids, start=1)}
        return ordered, scores, pre_rank, versions.pop()


def _event_gate(
    backend: IndexBackend,
    plan: ParsedSearchPlan,
    outcomes: Sequence[LegOutcome],
    settings: ProfileSettings,
    notes: list[str],
) -> frozenset[str] | None:
    """Every document matching the event query, when the profile gates fusion on it (else None).

    The membership is NOT the (k-limited) hits of the displayed ``event_phrase`` leg but an
    uncapped membership query when that leg saturated (see :func:`event_gate_members`).
    """
    if not settings.event_gate or plan.event_query is None:
        return None
    leg = next((o for o in outcomes if o.spec.leg_id == str(RecallChannel.event_phrase)), None)
    if leg is None or leg.error is not None:
        notes.append("event_gate not applied: the event_phrase leg did not run")
        return None
    members, note = event_gate_members(backend, leg)
    if note is not None:
        notes.append(note)
        _log.warning("%s", note)
    return members


def _apply_usecase(
    usecase: UseCasePreset,
    plan_filters: tuple[RangeFilter, ...],
    mmr_lambda: float,
    notes: list[str],
    *,
    variation_fields: frozenset[str] = frozenset(),
    variation_applies: bool = False,
) -> tuple[tuple[RangeFilter, ...], float]:
    """The preset tier of the hard filters and the effective ``mmr_lambda``, with notes.

    The preset's ``default_filters`` join the plan's filters (which include the variation's keep
    tier, ``variation_fields`` naming its scalar fields) unless those already filter on the same
    scalar field (list-field filters are ANDed); the profile's tier is merged after. With
    ``variation_applies`` (similar-segment search) the preset's keep / vary / outcome were
    resolved into the variation and are not noted as ignored.
    """
    notes.append(f"usecase applied: {usecase.name}")
    if not variation_applies and (usecase.keep or usecase.vary or usecase.outcome is not None):
        notes.append(
            "usecase keep/vary/outcome ignored: they apply only to similar-segment search "
            f"(keep={[a.value for a in usecase.keep]}, vary={[a.value for a in usecase.vary]}, "
            f"outcome={None if usecase.outcome is None else usecase.outcome.value})"
        )
    if usecase.mmr_lambda is not None:
        mmr_lambda = usecase.mmr_lambda
        notes.append(f"usecase mmr_lambda: {mmr_lambda:g}")
    merged = merge_default_filters(plan_filters, usecase.default_filters)
    if merged.applied:
        notes.append(
            "usecase default_filters applied: " + str([describe_filter(f) for f in merged.applied])
        )
    by_query = [f.field for f in merged.overridden if f.field not in variation_fields]
    by_keep = [f.field for f in merged.overridden if f.field in variation_fields]
    if by_query:
        notes.append("usecase default_filters overridden by the query: " + str(by_query))
    if by_keep:
        notes.append("usecase default_filters overridden by the variation: " + str(by_keep))
    return merged.filters, mmr_lambda


def _display_filters(
    shaping: ResultShaping,
    example: SegmentDocument | None,
    extra: Sequence[DisplayFilter],
    notes: list[str],
) -> list[DisplayFilter]:
    """The display filters of one query: the seed-episode exclusion first, then ``extra``.

    A non-default ``shaping`` is stated in ``notes`` (ADR-0021 D-9: shaping values are not
    logged, they appear in the response notes); the default adds nothing.
    """
    if shaping != _NO_SHAPING:
        notes.append(
            f"result shaping: max_per_episode={shaping.max_per_episode}, "
            f"exclude_same_episode={str(shaping.exclude_same_episode).lower()}"
        )
    out: list[DisplayFilter] = []
    if shaping.exclude_same_episode:
        if example is None:
            notes.append("exclude_same_episode ignored: the query has no seed segment")
        else:
            out.append(exclude_episode_filter(example.episode_id))
    out.extend(extra)
    return out


def _leg_hits(
    outcomes: Sequence[LegOutcome], exclude: str | None, allowed: frozenset[str] | None
) -> dict[str, list[ScoredId]]:
    legs: dict[str, list[ScoredId]] = {}
    for o in outcomes:
        if o.error is not None:
            continue
        legs[o.spec.leg_id] = [
            h
            for h in o.hits
            if (not o.spec.drop_zero or h.score > 0.0)
            and h.segment_id != exclude
            and (allowed is None or h.segment_id in allowed)
        ]
    return legs
