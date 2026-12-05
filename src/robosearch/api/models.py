"""Wire models of the L6 API (requests, search response extras, health).

Search hits, the plan and the result reuse the frozen ``robosearch.schemas`` contracts; this
module only adds the request envelope (``SearchBody``) and the diagnostics around a result.
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StringConstraints,
    model_validator,
)

from robosearch.api.config import MAX_TOP_K
from robosearch.schemas import (
    MAX_FEEDBACK_BATCH,
    AssignmentArm,
    FeedbackOutcome,
    FeedbackSubmission,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
    SearchResult,
    SegmentIdStr,
    UseCaseName,
    UseCasePreset,
)
from robosearch.schemas.episode import UlidStr
from robosearch.schemas.raw import C_CANON
from robosearch.schemas.search import Waveform
from robosearch.storage.export import ExportFormat

__all__ = [
    "ArmHealth",
    "ClipBody",
    "DemotionHealth",
    "DtwHealth",
    "ExampleBody",
    "ExperimentHealth",
    "ExperimentInfo",
    "ExportBody",
    "ExportFileBody",
    "ExportResponseBody",
    "FallbackProfileHealth",
    "FeedbackBody",
    "FeedbackHealth",
    "FeedbackResponseBody",
    "HealthBody",
    "IndexHealth",
    "LastGateHealth",
    "LegInfo",
    "LogMirrorHealth",
    "LoggerHealth",
    "ModelSkipCode",
    "PrewarmHealth",
    "ProfileModeHealth",
    "ProfileServingHealth",
    "RerankerHealth",
    "RestoredModelHealth",
    "RouterInfo",
    "SearchBody",
    "SearchDebug",
    "SearchDiagnostics",
    "SearchResponseBody",
    "ServedVerdictHealth",
    "ServingHealth",
    "ShipHealth",
    "SkippedModelHealth",
    "SuppressionInfo",
    "UseCasesBody",
    "VectorFieldHealth",
]

QueryStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

MAX_PER_EPISODE: Final[int] = 1000
"""Upper bound of ``max_per_episode`` (== ``SearchRequest.max_per_episode``; a test pins it)."""

_PresetName = Annotated[UseCaseName, Field(description="A use-case preset (`GET /v1/usecases`).")]


def _check_waveform(wave: Waveform) -> None:
    """A query waveform is ``(T >= 1, C_CANON)`` rows of canonical channels at 50 Hz."""
    if not wave:
        raise ValueError("example_waveform must be non-empty (T >= 1)")
    if any(len(row) != C_CANON for row in wave):
        raise ValueError(f"every example_waveform row must have exactly {C_CANON} columns")


class SearchBody(BaseModel):
    """``POST /v1/search``: a natural-language query, a ready plan, an example or filters.

    At least one of ``query``, ``plan``, ``example_segment_id``, ``example_waveform`` or
    ``filters`` is required. ``plan`` (a ``ParsedSearchPlan``) skips the router; ``profile``
    overrides the plan's ranking profile; ``debug`` echoes the full plan and the suppression log.

    ADR-0021 D-9: ``usecase`` names a preset; ``max_per_episode`` caps the displayed hits per
    episode and ``exclude_same_episode`` hides the example segment's episode. A field counts as
    given iff its key is in the JSON (``model_fields_set``; an explicit ``null`` is given and
    means today's default); a given value beats the preset's, which beats today's default
    (``top_k`` 20, the router's profile, no cap, no exclusion). Without these keys the request
    behaves exactly as before.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: QueryStr | None = None
    plan: ParsedSearchPlan | None = None
    top_k: int = Field(default=20, ge=1, le=MAX_TOP_K)
    profile: RankingProfile | None = Field(
        default=None, validation_alias=AliasChoices("profile", "ranking_profile")
    )
    example_segment_id: SegmentIdStr | None = None
    example_waveform: Waveform | None = None
    filters: tuple[RangeFilter, ...] = ()
    debug: bool = False
    usecase: _PresetName | None = None
    max_per_episode: int | None = Field(default=None, ge=1, le=MAX_PER_EPISODE)
    exclude_same_episode: bool | None = None

    @model_validator(mode="after")
    def _has_query(self) -> SearchBody:
        if self.example_waveform is not None:
            _check_waveform(self.example_waveform)
        if self.example_segment_id is not None and self.example_waveform is not None:
            raise ValueError("example_segment_id and example_waveform are mutually exclusive")
        if (
            self.query is None
            and self.plan is None
            and self.example_segment_id is None
            and self.example_waveform is None
            and not self.filters
        ):
            raise ValueError("provide at least one of query, plan, example_* or filters")
        return self


_Dim = Annotated[int, Field(ge=1, le=2**31)]


class ClipBody(BaseModel):
    """A video clip as raw bytes: ``data_b64`` is the base64 (standard alphabet, padded) of the
    C-order ``uint8`` array of shape ``[N, H, W, 3]`` (RGB frames), so the decoded size is exactly
    ``N * H * W * 3`` and is checked against the caps before any decoding."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    shape: tuple[_Dim, _Dim, _Dim, Literal[3]]
    data_b64: str = Field(min_length=4)


class ExampleBody(BaseModel):
    """``POST /v1/search/example``: query by a stored segment, a raw waveform and/or a clip.

    At least one of ``segment_id``, ``waveform`` (``(T, 16)`` canonical channels at 50 Hz) or
    ``clip`` is required; they combine like ``search_by_example`` (a waveform overrides the
    segment's own slice, a clip overrides its stored video vector of ``camera``). ``profile``
    (also ``ranking_profile``) defaults to the orchestrator's example default; ``include_example``
    ``None`` is the configured default (the example's own segment is returned).

    ``usecase``, ``max_per_episode`` and ``exclude_same_episode`` as for :class:`SearchBody`
    (ADR-0021 D-9; the preset's ``ranking_profile`` replaces the example default when
    ``profile`` is not given; its keep / vary / outcome are ignored here with a response note).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: SegmentIdStr | None = None
    waveform: Waveform | None = None
    clip: ClipBody | None = None
    camera: Literal["wrist", "third", "both"] = "wrist"
    profile: RankingProfile | None = Field(
        default=None, validation_alias=AliasChoices("profile", "ranking_profile")
    )
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)
    include_example: bool | None = None
    filters: tuple[RangeFilter, ...] = ()
    debug: bool = False
    usecase: _PresetName | None = None
    max_per_episode: int | None = Field(default=None, ge=1, le=MAX_PER_EPISODE)
    exclude_same_episode: bool | None = None

    @model_validator(mode="after")
    def _has_example(self) -> ExampleBody:
        if self.waveform is not None:
            _check_waveform(self.waveform)
        if self.segment_id is None and self.waveform is None and self.clip is None:
            raise ValueError("provide at least one of segment_id, waveform or clip")
        return self


class LegInfo(BaseModel):
    """One recall leg: what ran, how many hits, how long (``reason`` for skipped / failed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    leg_id: str
    status: Literal["ok", "skipped", "failed"]
    n_hits: int
    latency_ms: FiniteFloat
    reason: str | None = None


class SuppressionInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: str
    reason: str
    by_segment_id: str | None = None
    iou: FiniteFloat | None = None


class RouterInfo(BaseModel):
    """What the router decided besides the plan (note codes only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    notes: tuple[str, ...] = ()
    safe_default: bool = False
    used_fallback: bool = False


class SearchDiagnostics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    legs: tuple[LegInfo, ...] = ()
    n_fused: int = 0
    n_suppressed: int = 0
    suppressed: tuple[SuppressionInfo, ...] | None = None  # debug only
    notes: tuple[str, ...] = ()
    router: RouterInfo | None = None


class SearchDebug(BaseModel):
    """The debug block (``debug=true``): the ``X-RoboSearch-Variant`` header as sent. The header is
    only echoed; it never changes the A/B assignment (ADR-0013 D-11)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: str | None = None


class ExperimentInfo(BaseModel):
    """The A/B arm that served this query (a pure function of the experiment and query ids)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    arm: AssignmentArm


class SearchResponseBody(SearchResult):
    """A ``SearchResult`` plus diagnostics and per-stage timings (milliseconds).

    ``plan`` is always echoed; without ``debug`` the query waveform and explicit query vectors are
    left out of the echo (they can be large). ``ranking_profile`` is the profile served and
    ``model_version`` the LTR model version that scored THIS query (``None``: the RRF order, or no
    candidate at all). ``experiment`` is the A/B arm of the query (``None``: the profile runs no
    experiment).
    """

    model_version: str | None = None
    experiment: ExperimentInfo | None = None
    diagnostics: SearchDiagnostics = Field(default_factory=SearchDiagnostics)
    timings_ms: dict[str, FiniteFloat] = Field(default_factory=lambda: {})
    debug: SearchDebug | None = None


class UseCasesBody(BaseModel):
    """``GET /v1/usecases``: every use-case preset of the server, in name order (ADR-0021 D-10),
    each exactly as validated from ``configs/search/usecases/<name>.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    usecases: tuple[UseCasePreset, ...]


class FeedbackBody(BaseModel):
    """``POST /v1/feedback``: 1 to ``MAX_FEEDBACK_BATCH`` user actions (ADR-0013 D-4).

    A client sends only the "client fields"; ``received_at`` is stamped by the server and any
    other key (ranks, model versions, arms) is rejected.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    events: tuple[FeedbackSubmission, ...] = Field(min_length=1, max_length=MAX_FEEDBACK_BATCH)


class FeedbackResponseBody(BaseModel):
    """One outcome per submitted event, in request order."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcomes: tuple[FeedbackOutcome, ...]


_MAX_EXPORT_IDS: Final[int] = 10_000
"""Schema ceiling of one id list; the configured cap (``max_items``) is lower and answers 413."""


class ExportBody(BaseModel):
    """``POST /v1/export``: whole episodes (``episode_ids``) OR segment time windows
    (``segment_ids``), exactly one of the two, each id once. ``include_video`` false leaves the
    videos out (a LeRobot dataset keeps only the cameras every selected item has anyway)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: ExportFormat
    episode_ids: tuple[UlidStr, ...] = Field(default=(), max_length=_MAX_EXPORT_IDS)
    segment_ids: tuple[SegmentIdStr, ...] = Field(default=(), max_length=_MAX_EXPORT_IDS)
    include_video: bool = True

    @model_validator(mode="after")
    def _one_selection(self) -> ExportBody:
        if bool(self.episode_ids) == bool(self.segment_ids):
            raise ValueError("give episode_ids or segment_ids (exactly one of them, non-empty)")
        ids = self.episode_ids or self.segment_ids
        if len(set(ids)) != len(ids):
            raise ValueError("an id is listed more than once")
        return self


class ExportFileBody(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str  # relative path inside the archive
    bytes: int
    sha256: str


class ExportResponseBody(BaseModel):
    """A published archive. ``download_url`` is a URL path of this API; no file-system path is ever
    part of the answer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    export_id: str
    format: ExportFormat
    download_url: str
    archive_bytes: int
    n_items: int
    n_episodes: int
    n_steps: int
    n_frames: int
    cameras: tuple[str, ...]
    notes: tuple[str, ...]
    files: tuple[ExportFileBody, ...]


class VectorFieldHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    provider: str
    model: str
    revision: str
    dims: int
    dtype: str


class IndexHealth(BaseModel):
    """Summary of the index manifest (never a path)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int
    feature_spec_hash: str
    corpus_name: str
    segment_count: int
    vector_fields: tuple[VectorFieldHealth, ...]


class ProfileModeHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str
    mode: Literal["model", "rrf", "custom"]
    model_version: str | None = None


ModelSkipCode = Literal[
    "ship_config",
    "pointer_invalid",
    "demoted",
    "rrf_fallback",
    "not_promoted",
    "rrf_only",
    "rejected",
    "ltr_unavailable",
]
"""Why an arm serves the RRF order. The first five are those of the pointer resolver (ADR-0013
D-7); ``rrf_only``: the profile is in ``schemas.RRF_ONLY_PROFILES`` and serves the default quality
filter plus RRF whatever the ship config and the pointer say (ADR-0019 D-2); ``rejected``: the
reranker refused the resolved model; ``ltr_unavailable``: the LTR wiring failed as a whole."""


class SkippedModelHealth(BaseModel):
    """An arm that serves no model (``reason`` is scrubbed). ``arm`` ``served`` is the arm of the
    profile (the treatment arm of an experiment)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str
    code: ModelSkipCode
    reason: str
    arm: Literal["served", "control"] = "served"


class FallbackProfileHealth(BaseModel):
    """A profile that serves the RRF order, with the reason."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str
    reason: str


class ShipHealth(BaseModel):
    """The ship config as serving read it (``shipped``, ``rrf_fallback``) and the loaded state:
    ``serving_model`` are the shipped profiles whose model IS served, ``shipped_rrf`` the shipped
    ones that serve the RRF order instead, with the reason. ``promoted_fallback`` are fallback
    profiles that serve a model under a promoted pointer and ``demoted`` the profiles whose loaded
    pointer demoted a served or control model (ADR-0013 D-7, D-13.9). ``unavailable``: the config
    was missing or invalid, so NO model is served (fail safe) and ``error`` says why (scrubbed)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "unavailable"]
    shipped: tuple[str, ...] = ()
    rrf_fallback: tuple[FallbackProfileHealth, ...] = ()
    serving_model: tuple[str, ...] = ()
    shipped_rrf: tuple[FallbackProfileHealth, ...] = ()
    promoted_fallback: tuple[str, ...] = ()
    demoted: tuple[str, ...] = ()
    error: str | None = None


class RerankerHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["ltr", "identity", "custom"]
    type: str
    log_only: bool = False
    profiles: tuple[ProfileModeHealth, ...] = ()
    stats: dict[str, int] | None = None
    skipped_models: tuple[SkippedModelHealth, ...] = ()
    ship: ShipHealth | None = None
    note: str | None = None


class PrewarmHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["off", "running", "done", "stopped", "failed"]
    episodes: int = 0
    cached: int = 0
    seconds: FiniteFloat = 0.0
    reason: str | None = None


class DtwHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    cache_entries: int = 0
    prewarm: PrewarmHealth | None = None


class LoggerHealth(BaseModel):
    """Feature-log counters (records since startup); ``enabled`` false: nothing is written."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    enqueued: int = 0
    written: int = 0
    dropped: int = 0
    errors: int = 0
    partitions: int = 0


class FeedbackHealth(BaseModel):
    """Whether this server records impressions and feedback, for the connection asking.

    ``usable_for_training`` is false when nothing is recorded or no feature log is written
    (training needs both, ADR-0013 D-3); ``note`` says why. ``stats`` are the sink's own counters
    (drops included) and ``impression_errors`` the impressions the API failed to hand to the sink
    (the search succeeded anyway). ``unrecorded_searches`` counts searches served but deliberately
    not recorded, neither impression nor query / feature log, because a foreign web page could have
    sent them (D-12); each also raises the reranker's ``log_dropped`` and ``finalize_unknown``
    counters.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    usable_for_training: bool = False
    note: str | None = None
    stats: dict[str, int] | None = None
    impression_errors: int = 0
    unrecorded_searches: int = 0


class ArmHealth(BaseModel):
    """One LOADED traffic arm of a profile (ADR-0013 D-14). ``version`` is the model directory the
    pointer names (also when it is not served), ``model_version`` the string responses carry
    (``None``: the arm serves RRF; then ``skip_code`` / ``reason`` say why). ``fresh_status``
    is the standing of a loaded model on fresh data (``None`` for RRF)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["served", "control"]
    version: str | None = None
    model_version: str | None = None
    skip_code: ModelSkipCode | None = None
    reason: str | None = None
    fresh_status: Literal["pass", "restored_failed", "unverified"] | None = None
    unverified_reason: (
        Literal["never_evaluated", "not_evaluable", "incomplete", "ledger_unreadable"] | None
    ) = None


class ExperimentHealth(BaseModel):
    """The loaded experiment: pointer versions and the share of the treatment arm."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    treatment_share_bp: int
    control_version: str | None = None
    treatment_version: str | None = None


class DemotionHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["served", "control", "replaced"]
    version: str
    verdict: str
    eval_set_id: str
    run_id: str


class RestoredModelHealth(BaseModel):
    """A model that failed on fresh data and was restored by ``rollback --restore-demoted``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_sha256: str
    verdict: str
    eval_set_id: str
    run_id: str


class ServedVerdictHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str
    version: str
    verdict: str


class LastGateHealth(BaseModel):
    """The newest counted look or rejected run of the profile."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    eval_set_id: str
    state: Literal["complete", "incomplete", "rejected"]
    served_verdicts: tuple[ServedVerdictHealth, ...] = ()
    candidate_decision: str | None = None
    reasons: tuple[str, ...] = ()


class ProfileServingHealth(BaseModel):
    """The D-14 report of one profile. ``served`` / ``control`` / ``experiment`` describe what was
    LOADED at startup; ``pointer``, ``demotion(s)``, ``override``, ``ledger``, ``last_gate`` and
    ``restart_required`` are read from disk at request time and change nothing that is served.
    ``demoted``: the pointer on disk demoted the served or control model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: str
    served: ArmHealth
    control: ArmHealth | None = None
    experiment: ExperimentHealth | None = None
    pointer: Literal["ok", "absent", "invalid"]
    restart_required: bool
    demoted: bool = False
    demotion: DemotionHealth | None = None
    demotions: tuple[DemotionHealth, ...] = ()
    override: tuple[RestoredModelHealth, ...] = ()
    ledger: Literal["ok", "unreadable"]
    last_gate: LastGateHealth | None = None
    warnings: tuple[str, ...] = ()


class LogMirrorHealth(BaseModel):
    """The optional log mirror (ADR-0016). ``configured``: ``log_sink`` asks for one; ``active``:
    partitions are being handed to it; ``note`` (no secret, no path) says why a configured mirror
    is off. ``stats`` are the shipper's counters since startup, in partitions (``rows_shipped``:
    rows): a ``dropped`` or ``failed`` partition is on disk and ``robosearch logs sync`` delivers
    it. ``stats`` is ``None`` without an active mirror (or when the counters cannot be read)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    configured: bool = False
    active: bool = False
    note: str | None = None
    stats: dict[str, int] | None = None


class ServingHealth(BaseModel):
    """``promotion`` is ``None`` when the app resolved no pointer (LTR disabled, or the caller
    injected the reranker)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reranker: RerankerHealth
    dtw: DtwHealth
    logger: LoggerHealth
    feedback: FeedbackHealth
    log_mirror: LogMirrorHealth = LogMirrorHealth()
    promotion: tuple[ProfileServingHealth, ...] | None = None


class HealthBody(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "degraded"]
    index: IndexHealth | None = None
    reranker: str | None = None
    serving: ServingHealth | None = None
    warnings: tuple[str, ...] = ()
    error_code: str | None = None
    error_detail: str | None = None
