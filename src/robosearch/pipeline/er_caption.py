"""ER caption overlay: index-time captions from Gemini Robotics ER into a NEW index name.

ADR-0023 D-12 workstream K (``P7-K1``; second go ``P7-GO2``, D-080), ADR-0004 (keyframe rule and the
rule-based post-check), CLAUDE.md 2.2 (the scoped exception to "never per-segment VLM captioning of
a whole corpus") and invariants 1, 11, 12, 15. L3 (``pipeline``), task ``er_annotate``. Everything
tunable lives in ``configs/pipeline/er/caption.yaml``.

Three parts, all offline except the one that asks the model:

1. **Selection and requests** (:func:`select_caption_segments`, :func:`plan_caption_request`):
   the RENDERED ``event_phase`` segments of a named corpus, read from the annotation files
   (read-only). One :class:`~robosearch.providers.base.ERRequest` per segment: six
   ``third_person_cam`` keyframes at PERSISTED timestamps (ADR-0004 event-first rule,
   :func:`~robosearch.pipeline._vlm.keyframes.select_keyframes`) labelled ``F00 t=..s``, the
   fact-injected prompt A2 (``build_prompt``), the system instruction, the caps and the thinking
   level of ``caption.yaml``; the answer schema is :class:`~robosearch.schemas.er.ERCaptionAnswer`
   itself, the class whose digest enters the partition (ADR-0023 P7-RV3a: what is SENT is what the
   partition hash says; the private answer model of ``GeminiRobotics.caption`` is not used).
2. **The runner** (:func:`run_caption_annotation`, :func:`dry_run_captions`): every answer is one
   item of an ER lake record in the partition ``<model>__er-cap-v1__<options hash>`` (ADR-0023
   D-5), written atomically per item (``merge_items``: an ``ok`` item is never asked or overwritten
   again), so a killed run resumes at the first segment without an item. The call is
   ``reasoner.reason_json_detailed(ERRequest, ERCaptionAnswer)`` exactly as the plan and audit
   stages do it, so the item keeps the REAL request hash (the guard's cache key), the raw
   ``response_text``, the usage and the served model version (invariant 15); the 400-character
   bound of the schema is checked again in code on the parsed answer. The dry run estimates calls,
   tokens and USD with the helpers the bench uses (``build_request_from_parts``,
   ``load_token_config``, ``PriceQuote``) and never calls the model. The post-check outcome is
   counted at run time, but NOT stored: it is a pure function of the stored caption and the
   annotation, so it is recomputed offline (below).
3. **The overlay** (:func:`load_caption_overlay`, :func:`apply_caption_overlay`,
   :func:`run_caption_overlay`): from the stored records alone (no API, no key) every caption is
   checked IN CODE by the ADR-0004 post-check R1 to R9 and Q1 to Q5
   (:func:`~robosearch.pipeline._vlm.checker.check_caption`, reused, not copied: a hard
   contradiction of the physics facts or a quality flag rejects it, no retry). Accepted captions
   are APPENDED to the template caption of a new index (``auto_caption_en = template + " " + ER``,
   ``caption_source = vlm``, exactly the legacy VLM rule of ADR-0004 decision 6); every other field
   of every document stays as the lake rebuild made it, except ``vectors.text_emb`` of an overlaid
   segment, which the local text embedder recomputes from the final caption (ADR-0004: the text
   embedder sees the final caption; ``reembed_text: false`` keeps the base vector). Template
   captions stay for all other segments. The overlay identity (partition, prompt version, model
   id, options hash, records and overlay digests, post-check counts and rate) is merged into
   ``index_build.json`` as one additive key (``er_caption_overlay``); the manifest, its schema
   version, the annotation files, the catalog and the base index are never written.

Rebuild: :func:`run_caption_overlay` = ``index_run`` into the new name (base documents rebuilt
from the lake, resumable) + :func:`apply_caption_overlay` (idempotent: a document that already
carries the caption is skipped, one whose base caption is a foreign VLM caption is left alone).
Running it twice, or on an empty index, gives the same sorted document digest, and it works with
the API disabled.

Trust (ADR-0023 addendum A-23, A-24): none of the conditional outputs is a D-9 consumer. The
overlay is gated by the deterministic post-check and by being an evaluation-only index, so there is
no ``caption`` trust capability and no trust parameter anywhere in this module. Using the overlay
index for serving, LTR training or any label is a new consumer and needs the trust policy first.

Registry: ``ERRecordItem`` validates an ``ok`` answer against ``schemas.er.ER_ANSWER_MODELS``;
:class:`~robosearch.schemas.er.ERCaptionAnswer` lives in ``schemas/er.py`` and
:func:`ensure_caption_schema_registered` checks that the registered class is the one whose digest
enters the partition options.

Resume after a hard kill: ``run_caption_overlay`` leaves a start marker in the new index directory
(:data:`START_MARKER_FILE`, removed when the build completes). ``resume=True`` accepts an index with
a marker of the same run id and partition but no overlay identity and rebuilds it from the lake.

Stale overlays (ADR-0023 P7-RV3a): an index that already carries an overlay identity is reused only
for the SAME overlay (partition, records digest, overlay digest, post-check config digest);
another overlay raises :class:`CaptionOverlayError` unless ``rebuild`` is set, and ``rebuild`` never
wipes an index that has no overlay identity (a base index).
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol, cast, runtime_checkable

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StrictInt,
    model_validator,
)

from robosearch.index.base import IndexBackend, IndexBackendFactory
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline._embed.config import EmbeddersConfig
from robosearch.pipeline._stage import check_name, resolve_source_run
from robosearch.pipeline._vlm.checker import CheckResult, check_caption, facts_from_segment
from robosearch.pipeline._vlm.config import CheckConfig, PromptConfig, VlmCaptionerConfig
from robosearch.pipeline._vlm.keyframes import KeyframePlan, select_keyframes
from robosearch.pipeline._vlm.prompt import build_prompt
from robosearch.pipeline.annotator import release_support_height_m
from robosearch.pipeline.embedders import SegmentInput, TextEmbedStage, load_embedders_config
from robosearch.pipeline.er_bench import (
    EXIT_NO_PRICE,
    EXIT_OK,
    PriceLookup,
    PriceQuote,
)
from robosearch.pipeline.indexer import IndexReport, index_run
from robosearch.pipeline.physics_events import default_physics_event_config, detect_episode_events
from robosearch.pipeline.vlm_captioner import (
    KeyframeMedia,
    KeyframeStream,
    ineligibility_reason,
)
from robosearch.providers.base import (
    EmbodiedReasoner,
    ERFrame,
    ERRequest,
    Provider,
    ProviderInfo,
    TextEmbedder,
)
from robosearch.providers.factory import build_provider
from robosearch.providers.gemini_robotics import (
    JUDGE_SYSTEM_INSTRUCTION,
    ERCallResult,
    RequestPart,
    TokenEstimator,
    build_request_from_parts,
    error_class_of,
    load_token_config,
    run_must_stop,
)
from robosearch.schemas import er as er_schema
from robosearch.schemas.er import (
    ER_CAPTION_MAX_CHARS,
    ERCaptionAnswer,
    ERErrorClass,
    ERFrameRef,
    ERPartition,
    ERRecord,
    ERRecordItem,
    ERUsage,
    ThinkingLevel,
    canonical_json_bytes,
    er_options,
    er_schemas_sha256,
)
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.segment import CaptionSource, SegmentDocument, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import ProvidersConfig, Settings, Tier, get_settings
from robosearch.storage.annotation_store import AnnotationError, AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import (
    ERStoreError,
    er_digest,
    iter_er_records,
    merge_items,
    read_er_record,
    write_er_record,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import open_telemetry

__all__ = [
    "CAPTION_SCHEMA_NAME",
    "DEFAULT_CAPTION_CONFIG_PATH",
    "OVERLAY_IDENTITY_KEY",
    "START_MARKER_FILE",
    "ApplyReport",
    "CaptionConfig",
    "CaptionDryRun",
    "CaptionError",
    "CaptionEventSource",
    "CaptionOverlay",
    "CaptionOverlayError",
    "CaptionPlanError",
    "CaptionRunReport",
    "CaptionSchemaError",
    "CaptionSelection",
    "CaptionTarget",
    "LakeCaptionEvents",
    "OverlayCaption",
    "OverlayRunReport",
    "OverlayStats",
    "PlannedCaption",
    "apply_caption_overlay",
    "caption_partition",
    "caption_provider_options",
    "corpus_episode_ids",
    "default_overlay_index_name",
    "dry_run_captions",
    "ensure_caption_schema_registered",
    "load_caption_config",
    "load_caption_overlay",
    "plan_caption_request",
    "read_overlay_identity",
    "run_caption_annotation",
    "run_caption_overlay",
    "select_caption_segments",
    "write_overlay_identity",
]

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

CAPTION_SCHEMA_NAME: Final[str] = "ERCaptionAnswer"
OVERLAY_IDENTITY_KEY: Final[str] = "er_caption_overlay"
"""The additive key of ``index_build.json`` that carries the overlay identity."""
START_MARKER_FILE: Final[str] = "er_caption_overlay.start.json"
"""Start marker of an overlay build inside the NEW index directory (``resume``); local only."""
_SIDECAR_FILE: Final[str] = "index_build.json"
_MANIFEST_FILE: Final[str] = "index_manifest.json"
_IDENTITY_VERSION: Final[int] = 1
_CONFIRM_CALLS: Final[int] = 1000  # CLAUDE.md 2.2 rail 4
_CONFIRM_USD: Final[float] = 1.0
_PLACEHOLDER_SHA: Final[str] = "0" * 64


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above er_caption.py")


DEFAULT_CAPTION_CONFIG_PATH: Final[Path] = (
    _repo_root() / "configs" / "pipeline" / "er" / "caption.yaml"
)


# ================================================================================== errors
class CaptionError(RuntimeError):
    """The caption stage cannot continue with the given inputs (messages carry ids, no paths)."""


class CaptionSchemaError(CaptionError):
    """``ERCaptionAnswer`` is not (identically) registered in ``schemas.er.ER_ANSWER_MODELS``."""


class CaptionOverlayError(CaptionError):
    """The overlay cannot be built or applied as asked."""


class CaptionPlanError(CaptionError):
    """One segment cannot become a request; ``reason`` is a stable code the caller counts."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


# ============================================================================ the answer model
def ensure_caption_schema_registered() -> None:
    """Refuse unless the registered ``ERCaptionAnswer`` is the class this stage uses.

    ``schemas.er.ER_ANSWER_MODELS`` validates every stored ``ok`` item and its digest enters the
    partition options (``schema_sha256``); a registry entry that differs from the imported class
    would store captions the reader rejects or start a different partition.
    """
    registered = er_schema.ER_ANSWER_MODELS.get(CAPTION_SCHEMA_NAME)
    if registered is not ERCaptionAnswer or er_schemas_sha256([registered]) != er_schemas_sha256(
        [ERCaptionAnswer]
    ):
        raise CaptionSchemaError(
            f"{CAPTION_SCHEMA_NAME} is not registered (identically) in "
            "schemas.er.ER_ANSWER_MODELS: captions cannot be stored or read"
        )


# =============================================================================== configuration
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SelectionConfig(_Frozen):
    segment_types: tuple[SegmentType, ...] = (SegmentType.event_phase,)

    @model_validator(mode="after")
    def _scope(self) -> SelectionConfig:
        if self.segment_types != (SegmentType.event_phase,):
            raise ValueError("the caption scope is event_phase segments only (CLAUDE.md 2.2)")
        return self


class DryRunConfig(_Frozen):
    expected_output_tokens: StrictInt = Field(ge=1)


class OverlayConfig(_Frozen):
    index_suffix: str = Field(min_length=1, pattern=r"^[A-Za-z0-9._-]+$")
    reembed_text: bool = True
    apply_batch_size: StrictInt = Field(default=64, ge=1)


class CaptionConfig(_Frozen):
    """Typed ``configs/pipeline/er/caption.yaml`` (unknown keys are rejected)."""

    version: StrictInt = Field(ge=1)
    description: str = ""
    prompt_version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    task: str = Field(min_length=1)
    camera: str = Field(min_length=1)
    fps: FiniteFloat = Field(gt=0.0)
    keyframes: StrictInt = Field(ge=4, le=8)
    event_frames: StrictInt = Field(ge=0, le=8)
    min_frames: StrictInt = Field(ge=1)
    keyframe_rule: str = Field(min_length=1)
    resolution: tuple[StrictInt, StrictInt]
    views: tuple[str, ...] = Field(min_length=1)
    thinking_level: ThinkingLevel
    max_output_tokens: StrictInt = Field(ge=1)
    timeout_sec: FiniteFloat = Field(gt=0.0)
    max_retries: StrictInt = Field(default=2, ge=0)
    selection: SelectionConfig = SelectionConfig()
    dry_run: DryRunConfig
    overlay: OverlayConfig
    prompt: PromptConfig
    check: CheckConfig = CheckConfig()

    @model_validator(mode="after")
    def _consistent(self) -> CaptionConfig:
        if self.event_frames > self.keyframes or self.min_frames > self.keyframes:
            raise ValueError("event_frames and min_frames must not exceed keyframes")
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError("resolution must be positive")
        return self

    def vlm_config(self) -> VlmCaptionerConfig:
        """The ``pipeline/_vlm`` configuration this stage reuses (eligibility, keyframes, check)."""
        return VlmCaptionerConfig(
            enabled=True,
            event_phase_only=True,
            camera=self.camera,
            fps=self.fps,
            keyframes=self.keyframes,
            event_frames=self.event_frames,
            min_frames=self.min_frames,
            timeout_sec=self.timeout_sec,
            max_new_tokens=self.max_output_tokens,
            prompt=self.prompt,
            check=self.check,
        )

    def digest(self) -> str:
        """sha256 of the canonical JSON of the parsed config (independent of YAML comments)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def load_caption_config(path: str | Path = DEFAULT_CAPTION_CONFIG_PATH) -> CaptionConfig:
    """Parse and validate ``caption.yaml`` (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return CaptionConfig.model_validate(cast("Mapping[str, object]", raw))


def caption_provider_options(config: CaptionConfig) -> dict[str, JsonValue]:
    """The options of the legacy ``GeminiRobotics.caption`` row (thinking level, caption cap).

    Since P7-RV3a the runner sends an :class:`~robosearch.providers.base.ERRequest` that carries
    ``thinking_level`` and ``max_output_tokens`` itself, so the provider row's own caption options
    no longer decide what is sent; the function stays for callers that still build a row with them.
    """
    return {
        "thinking_level": config.thinking_level,
        "caption_max_output_tokens": int(config.max_output_tokens),
    }


def caption_partition(
    provider: str, model: str, revision: str | None, config: CaptionConfig
) -> ERPartition:
    """The lake partition of the caption records under a provider identity (D-5).

    ``revision`` enters the slug only when it is a hex commit sha (a pinned local model; the mock's
    ``"mock"`` is not one).
    """
    options = er_options(
        thinking_level=config.thinking_level,
        caps={config.prompt_version: int(config.max_output_tokens)},
        keyframe_rule=config.keyframe_rule,
        resolution=(int(config.resolution[0]), int(config.resolution[1])),
        views=config.views,
        tools=(),
        schema_sha256=er_schemas_sha256([ERCaptionAnswer]),
    )
    pinned = revision if revision and _is_hex_revision(revision) else None
    return ERPartition.build(
        provider=provider,
        model=model,
        prompt_version=config.prompt_version,
        options=options,
        revision=pinned,
    )


def _is_hex_revision(value: str) -> bool:
    return 7 <= len(value) <= 64 and all(c in "0123456789abcdef" for c in value)


def default_overlay_index_name(corpus: str, config: CaptionConfig | None = None) -> str:
    """``<corpus><index_suffix>``: the default NEW index name (``bench-diverse`` -> ``-er``)."""
    cfg = load_caption_config() if config is None else config
    return check_name(f"{corpus}{cfg.overlay.index_suffix}", "index name")


# ================================================================================== selection
@dataclass(frozen=True, slots=True)
class CaptionTarget:
    """One rendered ``event_phase`` segment to caption."""

    episode_id: str
    segment_id: str
    start_sec: float
    end_sec: float

    def item_id(self, config: CaptionConfig) -> str:
        return f"{config.prompt_version}/{self.segment_id}"


@dataclass(frozen=True, slots=True)
class CaptionSelection:
    """The scoped segment set (sorted by episode id, then start time, then segment id)."""

    targets: tuple[CaptionTarget, ...]
    n_episodes: int
    skipped: Mapping[str, int] = field(default_factory=lambda: {})

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(t.episode_id for t in self.targets))

    def by_episode(self) -> dict[str, tuple[CaptionTarget, ...]]:
        out: dict[str, list[CaptionTarget]] = {}
        for t in self.targets:
            out.setdefault(t.episode_id, []).append(t)
        return {k: tuple(v) for k, v in out.items()}


def corpus_episode_ids(lake: LakePaths, run_id: str) -> tuple[str, ...]:
    """Rendered episodes of a corpus (= a Pass 1 run id), from the catalog, sorted by id."""
    rows = Catalog(lake).query_episodes(run_id=run_id, rendered=True)
    return tuple(sorted(r.episode_id for r in rows))


def select_caption_segments(
    lake: LakePaths,
    episode_ids: Iterable[str],
    config: CaptionConfig | None = None,
) -> CaptionSelection:
    """Rendered ``event_phase`` segments of ``episode_ids`` (annotation files are only READ).

    Eligibility is the existing rule of ``pipeline/vlm_captioner.is_eligible`` (rendered, and an
    ``event_phase`` segment). An episode without a readable annotation, not rendered or without a
    third-person video pointer is counted under ``skipped`` (no segment of it is selected).
    """
    cfg = load_caption_config() if config is None else config
    vlm = cfg.vlm_config()
    store = AnnotationStore(lake)
    targets: list[CaptionTarget] = []
    skipped: Counter[str] = Counter()
    ids = sorted(set(episode_ids))
    for eid in ids:
        try:
            record = store.read(eid)
        except AnnotationError:
            skipped["annotation_unreadable"] += 1
            continue
        if record is None:
            skipped["no_annotation"] += 1
            continue
        if not record.rendered:
            skipped["not_rendered"] += 1
            continue
        if record.pointers.video_third_person_camera is None:
            skipped["no_video_pointer"] += 1
            continue
        found = 0
        for doc in sorted(
            record.to_placeholder_documents(lake), key=lambda d: (d.start_sec, d.segment_id)
        ):
            if ineligibility_reason(doc, (), True, config=vlm) is None:
                targets.append(CaptionTarget(eid, doc.segment_id, doc.start_sec, doc.end_sec))
                found += 1
        if not found:
            skipped["no_event_phase_segment"] += 1
    return CaptionSelection(tuple(targets), len(ids), dict(sorted(skipped.items())))


# ====================================================================================== events
@runtime_checkable
class CaptionEventSource(Protocol):
    """Detector event times of an episode (the keyframe rule needs them)."""

    def event_times_sec(self, episode_id: str) -> Sequence[float]: ...


class LakeCaptionEvents:
    """:class:`CaptionEventSource` of the lake: the annotator's own detector call (same
    ``support_height_m`` rule), so the keyframes see the events the annotation was built from."""

    def __init__(self, lake: LakePaths) -> None:
        self._lake = lake
        self._catalog = Catalog(lake)

    def event_times_sec(self, episode_id: str) -> tuple[float, ...]:
        episode = self._catalog.get_episode(episode_id)
        support = None if episode is None else release_support_height_m(episode)
        with open_telemetry(str(self._lake.telemetry_zarr(episode_id))) as reader:
            arrays: dict[str, NDArray[np.generic]] = {
                "time": np.array(reader.time, dtype=np.float64),
                "contact_summary": reader.read_array("contact_summary"),
                "canonical": reader.read_array("canonical"),
            }
        config = default_physics_event_config()
        events = (
            detect_episode_events(arrays, config)
            if support is None
            else detect_episode_events(arrays, config, support_height_m=support)
        )
        return tuple(float(e.t_sec) for e in events)


# ===================================================================================== requests
@dataclass(frozen=True, slots=True, eq=False)
class PlannedCaption:
    """A built request plus what the record needs about the frames that were sent.

    ``request`` is the :class:`~robosearch.providers.base.ERRequest` the reasoner receives (its
    schema is :class:`~robosearch.schemas.er.ERCaptionAnswer`); ``frames`` are the record's frame
    refs, ``times_sec`` the persisted times of the frames in send order.
    """

    request: ERRequest
    frames: tuple[ERFrameRef, ...]
    times_sec: tuple[float, ...]
    prompt: str


def _frame_refs(plan: KeyframePlan) -> tuple[ERFrameRef, ...]:
    return tuple(
        ERFrameRef(label=f"F{j:02d}", frame_index=int(i), t_sec=float(t))
        for j, (i, t) in enumerate(zip(plan.indices, plan.times_sec, strict=True))
    )


def _plan_frames(
    stream: KeyframeStream, doc: SegmentDocument, event_times: Sequence[float], cfg: CaptionConfig
) -> KeyframePlan:
    plan = select_keyframes(
        stream.timestamps_sec,
        doc.start_sec,
        doc.end_sec,
        [float(t) for t in event_times],
        cfg.keyframes,
        max_event_frames=cfg.event_frames,
    )
    if len(plan.indices) < cfg.min_frames:
        raise CaptionPlanError("no_frames")
    return plan


def _prompt_of(doc: SegmentDocument, times: Sequence[float], cfg: CaptionConfig) -> str:
    return build_prompt(
        robot_model=doc.params.robot_model,
        mjcf_entities=doc.mjcf_entities,
        event_sequence_tokens=doc.event_sequence_tokens,
        peak_contact_force_n=doc.sensor_stats.peak_contact_force_n,
        task_success=doc.params.task_success,
        keyframe_times_sec=times,
        config=cfg.prompt,
    )


def plan_caption_request(
    doc: SegmentDocument,
    event_times: Sequence[float],
    stream: KeyframeStream,
    config: CaptionConfig,
) -> PlannedCaption:
    """The caption request of one segment: the ADR-0004 event-first keyframes of ``stream`` (at
    persisted timestamps, decoded here, labelled ``F00``, ``F01`` ...), prompt A2 with the
    segment's physics facts, the system instruction, and the thinking level and output cap of
    ``caption.yaml`` (the values the partition hash covers).

    Raises :class:`CaptionPlanError` (``no_frames``, ``frame_count``) when the window holds too few
    stored frames or the decode returns another count.
    """
    plan = _plan_frames(stream, doc, event_times, config)
    frames = stream.read_frames(plan.indices)
    if int(frames.shape[0]) != len(plan.indices):
        raise CaptionPlanError("frame_count")
    prompt = _prompt_of(doc, plan.times_sec, config)
    sent = tuple(
        ERFrame(image=frames[j], t_sec=float(t), camera=config.camera, label=f"F{j:02d}")
        for j, t in enumerate(plan.times_sec)
    )
    request = ERRequest(
        prompt=prompt,
        max_output_tokens=int(config.max_output_tokens),
        frames=sent,
        system_instruction=JUDGE_SYSTEM_INSTRUCTION,
        thinking_level=config.thinking_level,
    )
    return PlannedCaption(request, _frame_refs(plan), plan.times_sec, prompt)


# ========================================================================= annotation access
@dataclass(frozen=True, slots=True)
class _Episode:
    docs: Mapping[str, SegmentDocument]


def _read_docs(lake: LakePaths, store: AnnotationStore, episode_id: str) -> _Episode | None:
    try:
        record = store.read(episode_id)
    except AnnotationError:
        return None
    if record is None:
        return None
    return _Episode({d.segment_id: d for d in record.to_placeholder_documents(lake)})


def _existing(lake: LakePaths, episode_id: str, partition_id: str) -> dict[str, ERRecordItem]:
    record = read_er_record(lake, episode_id, partition_id)
    return {} if record is None else {i.item_id: i for i in record.items}


def _is_done(existing: Mapping[str, ERRecordItem], item_id: str, retry_failed: bool) -> bool:
    item = existing.get(item_id)
    if item is None:
        return False
    return not (retry_failed and item.status == "failed")


# ===================================================================================== dry run
@dataclass(frozen=True, slots=True)
class CaptionDryRun:
    """What a caption run WOULD ask and cost; nothing was sent, reserved or written."""

    partition_id: str
    provider: str
    model: str
    tier: str
    n_episodes: int
    n_segments: int
    n_recorded: int
    n_to_call: int
    skipped: Mapping[str, int]
    input_tokens: int
    output_tokens_expected: int
    output_tokens_ceiling: int
    price: PriceQuote | None
    price_needed: bool
    cost_expected_usd: float | None
    cost_ceiling_usd: float | None
    cost_expected_batch_usd: float | None

    @property
    def exit_code(self) -> int:
        """:data:`EXIT_NO_PRICE` for a paid model without a price entry, else :data:`EXIT_OK`."""
        return EXIT_NO_PRICE if self.price_needed and self.price is None else EXIT_OK

    @property
    def requires_user_confirmation(self) -> bool:
        """True above $1 or 1,000 calls (CLAUDE.md 2.2 rail 4); an unknown cost counts as above."""
        if self.n_to_call > _CONFIRM_CALLS:
            return True
        if self.price_needed:
            return self.cost_ceiling_usd is None or self.cost_ceiling_usd > _CONFIRM_USD
        return False

    def render(self) -> str:
        lines = [
            f"ER caption dry run, partition {self.partition_id}",
            f"  provider {self.provider}/{self.model} (tier {self.tier})",
            f"  {self.n_episodes} episode(s): {self.n_segments} segment(s), "
            f"{self.n_recorded} already in the lake, {self.n_to_call} to call",
        ]
        if self.skipped:
            lines.append(
                "  skipped: " + ", ".join(f"{k} {v}" for k, v in sorted(self.skipped.items()))
            )
        lines.append(
            f"  tokens (estimate, tokens.yaml): input {self.input_tokens}, output expected "
            f"{self.output_tokens_expected}, output ceiling {self.output_tokens_ceiling}"
        )
        if not self.price_needed:
            lines.append("  no price needed (mock or local tier): $0")
        elif self.price is None:
            lines.append(
                f"  NO PRICE ENTRY for {self.provider}/{self.model}: add it to "
                "configs/api_prices.yaml (the user fills it). No cost can be estimated and no call "
                f"is made. Exit code {EXIT_NO_PRICE}."
            )
        else:
            lines.append(
                f"  prices: input ${self.price.input_usd_per_mtok}/Mtok, output "
                f"${self.price.output_usd_per_mtok}/Mtok, batch factor {self.price.batch_factor}, "
                f"prices sha256 {self.price.digest8 or 'n/a'}"
            )
            if (
                self.cost_expected_usd is not None
                and self.cost_ceiling_usd is not None
                and self.cost_expected_batch_usd is not None
            ):
                lines.append(
                    f"  estimated cost: ${self.cost_expected_usd:.4f} expected, "
                    f"${self.cost_ceiling_usd:.4f} ceiling, ${self.cost_expected_batch_usd:.4f} as "
                    "a batch (expected)"
                )
        if self.requires_user_confirmation:
            lines.append("  above $1 or 1,000 calls: the user must approve before a paid run")
        return "\n".join(lines)


def dry_run_captions(
    lake: LakePaths,
    info: ProviderInfo,
    selection: CaptionSelection,
    media: KeyframeMedia,
    config: CaptionConfig | None = None,
    *,
    price_lookup: PriceLookup | None = None,
    estimator: TokenEstimator | None = None,
    retry_failed: bool = False,
    events: CaptionEventSource | None = None,
) -> CaptionDryRun:
    """Estimate calls, tokens and USD of :func:`run_caption_annotation`. Never calls a captioner
    and writes nothing.

    Segments already recorded in this partition are not counted as calls (``n_recorded``; with
    ``retry_failed`` a failed item counts again). Tokens: the provider's own request builder plus
    the estimator of ``tokens.yaml`` (the frame count is exact; the pixel size is read from ONE
    decoded frame per episode, the content is irrelevant to the estimate); output: the expected
    figure of ``caption.yaml`` and the cap. The price comes from ``price_lookup`` for an ``api``
    identity only; no entry gives ``exit_code == EXIT_NO_PRICE``.

    ``events`` is the detector event source of the real run (:class:`LakeCaptionEvents`): with it
    the keyframes are planned exactly as the run plans them, so the skip counts agree. Without it
    the plan uses no events (``()``): the number of frames per request, hence the call and token
    estimate, is the same (the rule only moves WHICH stored frames are taken), but a window whose
    distinct frames fall below ``min_frames`` only with events would be counted differently.
    """
    cfg = load_caption_config() if config is None else config
    est = load_token_config() if estimator is None else estimator
    partition = caption_partition(info.provider, info.model, info.revision, cfg)
    store = AnnotationStore(lake)
    n_segments = n_recorded = n_to_call = 0
    input_tokens = out_expected = out_ceiling = 0
    skipped: Counter[str] = Counter()
    for eid, targets in selection.by_episode().items():
        existing = _existing(lake, eid, partition.partition_id)
        n_segments += len(targets)
        todo = [t for t in targets if not _is_done(existing, t.item_id(cfg), retry_failed)]
        n_recorded += len(targets) - len(todo)
        if not todo:
            continue
        episode = _read_docs(lake, store, eid)
        stream = media.open_stream(eid, cfg.camera)
        if episode is None or stream is None:
            skipped["no_annotation" if episode is None else "no_rendered_frames"] += len(todo)
            continue
        event_times: Sequence[float] = () if events is None else events.event_times_sec(eid)
        height, width = _frame_shape(stream, cfg)
        for target in todo:
            doc = episode.docs.get(target.segment_id)
            if doc is None:
                skipped["segment_missing"] += 1
                continue
            try:
                plan = _plan_frames(stream, doc, event_times, cfg)
            except CaptionPlanError as exc:
                skipped[exc.reason] += 1
                continue
            image = np.zeros((height, width, 3), dtype=np.uint8)
            parts: list[RequestPart] = []
            for j, t in enumerate(plan.times_sec):
                parts.append(RequestPart.of_text(f"F{j:02d} t={t:.3f}s"))
                parts.append(RequestPart.of_image(image, sha256=_PLACEHOLDER_SHA))
            built = build_request_from_parts(
                model=info.model,
                system_instruction=JUDGE_SYSTEM_INSTRUCTION,
                prompt=_prompt_of(doc, plan.times_sec, cfg),
                media=parts,
                frame_labels=[f"F{j:02d}" for j in range(len(plan.times_sec))],
                schema=ERCaptionAnswer,
                thinking_level=cfg.thinking_level,
                max_output_tokens=int(cfg.max_output_tokens),
            )
            n_to_call += 1
            input_tokens += est.estimate_input_tokens(built)
            out_expected += min(cfg.dry_run.expected_output_tokens, int(cfg.max_output_tokens))
            out_ceiling += int(cfg.max_output_tokens)
    paid = info.tier is Tier.API
    price = price_lookup(info.provider, info.model) if paid and price_lookup else None
    cost = ceiling = batch = None
    if price is not None:
        in_usd = input_tokens * price.input_usd_per_mtok / 1e6
        cost = in_usd + out_expected * price.output_usd_per_mtok / 1e6
        ceiling = in_usd + out_ceiling * price.output_usd_per_mtok / 1e6
        batch = cost * price.batch_factor
    return CaptionDryRun(
        partition_id=partition.partition_id,
        provider=info.provider,
        model=info.model,
        tier=info.tier.value,
        n_episodes=selection.n_episodes,
        n_segments=n_segments,
        n_recorded=n_recorded,
        n_to_call=n_to_call,
        skipped=dict(sorted(skipped.items())),
        input_tokens=input_tokens,
        output_tokens_expected=out_expected,
        output_tokens_ceiling=out_ceiling,
        price=price,
        price_needed=paid,
        cost_expected_usd=cost,
        cost_ceiling_usd=ceiling,
        cost_expected_batch_usd=batch,
    )


def _frame_shape(stream: KeyframeStream, cfg: CaptionConfig) -> tuple[int, int]:
    """``(height, width)`` of the stored frames: one decoded frame, else the configured size."""
    try:
        frame = stream.read_frames([0])
        return int(frame.shape[1]), int(frame.shape[2])
    except Exception:
        return int(cfg.resolution[1]), int(cfg.resolution[0])


# ====================================================================================== runner
@dataclass(frozen=True, slots=True)
class CaptionRunReport:
    """What :func:`run_caption_annotation` did (counts and codes only; no timestamps, no paths).

    ``accepted`` / ``rejected`` / ``rejected_by_rule`` count the ADR-0004 post-check of the answers
    of THIS run (the overlay recomputes the verdict of every stored caption). ``spent_usd`` sums
    ``CaptionResult.usage.cost_usd`` (informational; the ledger is the record). ``stopped`` is
    ``None`` or ``"max_usd"``.
    """

    partition_id: str
    n_selected: int
    n_already_done: int
    n_called: int
    n_ok: int
    n_failed: int
    accepted: int
    rejected: int
    rejected_by_rule: Mapping[str, int]
    spent_usd: float
    skipped: tuple[tuple[str, str], ...]
    stopped: str | None = None


def run_caption_annotation(
    lake: LakePaths,
    reasoner: EmbodiedReasoner,
    selection: CaptionSelection,
    events: CaptionEventSource,
    media: KeyframeMedia,
    config: CaptionConfig | None = None,
    *,
    retry_failed: bool = False,
    max_usd: float | None = None,
) -> CaptionRunReport:
    """Ask the reasoner for every pending selected segment and store the answers.

    One ER lake record per (episode, partition), one item per segment, written atomically after
    every answer (``merge_items``: an ``ok`` item is never asked or replaced again, a failed one
    only with ``retry_failed``), so a killed run resumes at the first segment without an item and
    a re-run costs nothing. ``reasoner`` is any tier of the ``er_annotate`` task (another task
    raises ``ValueError``); each request is sent as ``reason_json_detailed(ERRequest,
    ERCaptionAnswer)`` (``reason_json`` for a reasoner without it, e.g. the mock), so the stored
    item carries the real request hash, the raw response text, the usage and the served model
    version. A failed answer (invalid output after the retries or over the 400-character bound, rate
    limit after the last attempt, incomplete, blocked, ...) becomes a failed item and the run goes
    on; a run-stopping error (authentication, budget, policy, an unclassified exception) propagates
    and leaves that segment without an item. ``max_usd`` stops the run before a request once the
    reported cost of this run reaches it. A segment without enough stored frames is skipped (reason
    in the report, nothing written). Annotation files, the catalog and every index are only read.
    There is no trust gate (ADR-0023 A-24): the output is checked by the post-check at overlay time.
    """
    cfg = load_caption_config() if config is None else config
    info = reasoner.info
    if info.task != cfg.task:
        raise ValueError(
            f"the caption run needs a reasoner of task {cfg.task!r}, got {info.task!r}"
        )
    ensure_caption_schema_registered()
    partition = caption_partition(info.provider, info.model, info.revision, cfg)
    pid = partition.partition_id
    store = AnnotationStore(lake)
    vlm = cfg.vlm_config()
    n_called = n_ok = n_failed = n_done = accepted = rejected = 0
    by_rule: Counter[str] = Counter()
    skipped: list[tuple[str, str]] = []
    spent = 0.0
    stopped: str | None = None
    for eid, targets in selection.by_episode().items():
        existing = _existing(lake, eid, pid)
        todo = [t for t in targets if not _is_done(existing, t.item_id(cfg), retry_failed)]
        n_done += len(targets) - len(todo)
        if not todo:
            continue
        episode = _read_docs(lake, store, eid)
        stream = media.open_stream(eid, cfg.camera)
        if episode is None or stream is None:
            reason = "no_annotation" if episode is None else "no_rendered_frames"
            skipped.extend((t.segment_id, reason) for t in todo)
            continue
        event_times = events.event_times_sec(eid)
        for target in todo:
            if max_usd is not None and spent >= max_usd:
                stopped = "max_usd"
                break
            doc = episode.docs.get(target.segment_id)
            if doc is None:
                skipped.append((target.segment_id, "segment_missing"))
                continue
            try:
                planned = plan_caption_request(doc, event_times, stream, cfg)
            except CaptionPlanError as exc:
                skipped.append((target.segment_id, f"request:{exc.reason}"))
                continue
            item, cost, text = _ask_item(reasoner, planned, target.item_id(cfg), cfg)
            spent += cost
            n_called += 1
            n_ok += item.status == "ok"
            n_failed += item.status == "failed"
            if text is not None:
                verdict = _verdict(text, doc, planned.times_sec, vlm)
                accepted += verdict.accepted
                rejected += not verdict.accepted
                by_rule.update(verdict.reasons)
            _store_item(lake, eid, partition, item)
        if stopped is not None:
            break
    return CaptionRunReport(
        partition_id=pid,
        n_selected=len(selection.targets),
        n_already_done=n_done,
        n_called=n_called,
        n_ok=n_ok,
        n_failed=n_failed,
        accepted=accepted,
        rejected=rejected,
        rejected_by_rule=dict(sorted(by_rule.items())),
        spent_usd=spent,
        skipped=tuple(skipped),
        stopped=stopped,
    )


def _verdict(
    text: str, doc: SegmentDocument, times: Sequence[float], vlm: VlmCaptionerConfig
) -> CheckResult:
    facts = facts_from_segment(doc, tuple(float(t) for t in times), config=vlm.check)
    return check_caption(text, facts, config=vlm.check)


@dataclass(frozen=True, slots=True)
class _Answered:
    """One validated answer with everything the lake item keeps."""

    value: ERCaptionAnswer
    request_sha256: str
    response_text: str
    usage: ERUsage | None
    cost_usd: float
    served_model_version: str | None


def _logical_request_sha256(request: ERRequest) -> str:
    """Request identity for a reasoner without a cache key (the mock): system text, prompt, the
    label text, camera and pixel hash of every frame, the settings and the answer schema name."""
    payload: dict[str, JsonValue] = {
        "schema": CAPTION_SCHEMA_NAME,
        "system": request.system_instruction,
        "prompt": request.prompt,
        "frames": [[f.text, f.camera, f.image_sha256] for f in request.frames],
        "max_output_tokens": request.max_output_tokens,
        "thinking_level": request.thinking_level,
        "tools": list(request.tools),
        "repeat": request.repeat,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _request_key(reasoner: EmbodiedReasoner, request: ERRequest) -> str:
    """The guard's cache key when the reasoner has one, else :func:`_logical_request_sha256`."""
    key_fn = getattr(reasoner, "cache_key", None)
    if callable(key_fn):
        return str(key_fn(request, ERCaptionAnswer))
    return _logical_request_sha256(request)


def _ask(reasoner: EmbodiedReasoner, request: ERRequest, cfg: CaptionConfig) -> _Answered:
    """One request through the reasoner with the registered answer schema."""
    detailed = getattr(reasoner, "reason_json_detailed", None)
    if callable(detailed):
        result = detailed(
            request,
            ERCaptionAnswer,
            max_retries=int(cfg.max_retries),
            timeout_sec=cfg.timeout_sec,
        )
        if not isinstance(result, ERCallResult):
            raise CaptionError("reason_json_detailed returned an unexpected result type")
        call = cast("ERCallResult[ERCaptionAnswer]", result)
        return _Answered(
            value=call.value,
            request_sha256=call.request_sha256,
            response_text=call.response_text,
            usage=ERUsage(
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                thought_tokens=call.thought_tokens,
            ),
            cost_usd=float(call.usage.cost_usd),
            served_model_version=call.served_model_version,
        )
    plain = reasoner.reason_json(
        request, ERCaptionAnswer, max_retries=int(cfg.max_retries), timeout_sec=cfg.timeout_sec
    )
    usage = (
        None
        if plain.usage is None
        else ERUsage(input_tokens=plain.usage.input_tokens, output_tokens=plain.usage.output_tokens)
    )
    cost = 0.0 if plain.usage is None else float(plain.usage.cost_usd)
    text = canonical_json_bytes(plain.value.model_dump(mode="json")).decode("utf-8")
    return _Answered(plain.value, _request_key(reasoner, request), text, usage, cost, None)


def _ask_item(
    reasoner: EmbodiedReasoner, planned: PlannedCaption, item_id: str, cfg: CaptionConfig
) -> tuple[ERRecordItem, float, str | None]:
    """One request -> ``(item, cost_usd, caption text or None)``.

    The text is whitespace-normalised for the post-check; the item keeps the parsed answer and the
    raw response text. An answer that is blank or over ``ER_CAPTION_MAX_CHARS`` is a failed
    ``invalid_output`` item (checked here again on the parsed answer, whatever the reasoner did).
    """
    try:
        answered = _ask(reasoner, planned.request, cfg)
    except Exception as exc:
        error_class = error_class_of(exc)
        if error_class is None or run_must_stop(exc):
            raise
        failed = ERRecordItem.failed(
            item_id=item_id,
            error_class=error_class,
            request_sha256=_request_key(reasoner, planned.request),
            frames=planned.frames,
        )
        return failed, 0.0, None
    caption = answered.value.caption
    item: ERRecordItem | None = None
    if caption.strip() and len(caption) <= ER_CAPTION_MAX_CHARS:
        try:
            item = ERRecordItem.ok(
                item_id=item_id,
                request_sha256=answered.request_sha256,
                response_text=answered.response_text,
                parsed=answered.value,
                frames=planned.frames,
                usage=answered.usage,
                served_model_version=answered.served_model_version,
            )
        except ValueError:
            item = None
    if item is None:
        refused = ERRecordItem.failed(
            item_id=item_id,
            error_class=ERErrorClass.invalid_output,
            request_sha256=answered.request_sha256,
            frames=planned.frames,
            usage=answered.usage,
            served_model_version=answered.served_model_version,
        )
        return refused, answered.cost_usd, None
    return item, answered.cost_usd, " ".join(caption.split())


def _store_item(
    lake: LakePaths, episode_id: str, partition: ERPartition, item: ERRecordItem
) -> None:
    """Merge ``item`` into the episode's record and publish it atomically. A text the store
    refuses to persist (a secret-shaped string) is stored as a failed ``invalid_output`` item."""
    old = read_er_record(lake, episode_id, partition.partition_id)
    for candidate in (item, _as_refused(item)):
        record = ERRecord(episode_id=episode_id, partition=partition, items=(candidate,))
        if old is not None:
            record = merge_items(old, record)
        try:
            write_er_record(
                lake, record, partition_id=partition.partition_id, episode_id=episode_id
            )
        except ERStoreError:
            continue
        return
    raise CaptionError(f"could not persist the item of episode {episode_id}")  # pragma: no cover


def _as_refused(item: ERRecordItem) -> ERRecordItem:
    return ERRecordItem.failed(
        item_id=item.item_id,
        error_class=ERErrorClass.invalid_output,
        request_sha256=item.request_sha256,
        frames=item.frames,
    )


# ==================================================================================== overlay
@dataclass(frozen=True, slots=True)
class OverlayCaption:
    """One accepted ER caption of a segment."""

    segment_id: str
    episode_id: str
    text: str
    keyframe_times_sec: tuple[float, ...]
    soft_flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OverlayStats:
    """Counts behind the overlay identity (the post-check rate and why captions were dropped)."""

    episodes_requested: int
    episodes_with_record: int
    items: int
    items_ok: int
    items_failed: int
    failed_by_class: Mapping[str, int]
    checked: int
    accepted: int
    rejected: int
    hard_rejected: int
    rejected_by_rule: Mapping[str, int]
    segment_missing: int

    @property
    def rejection_rate(self) -> float:
        """Rejected share of the checked captions (0.0 when nothing was checked)."""
        return self.rejected / self.checked if self.checked else 0.0


@dataclass(frozen=True, slots=True, eq=False)
class CaptionOverlay:
    """Accepted ER captions by segment id, built offline from stored records (no API)."""

    partition: ERPartition
    captions: Mapping[str, OverlayCaption]
    stats: OverlayStats
    records_sha256: str
    config_sha256: str

    @property
    def overlay_sha256(self) -> str:
        """Digest of the sorted ``(segment_id, caption)`` pairs: equal iff the overlay is equal."""
        pairs = [[c.segment_id, c.text] for c in sorted(self.captions.values(), key=_by_segment)]
        return hashlib.sha256(canonical_json_bytes(pairs)).hexdigest()

    def identity(
        self, *, status: str = "complete", reembedded_text: bool | None = None
    ) -> dict[str, JsonValue]:
        """The additive ``index_build.json`` entry: partition, prompt version, model id, options
        hash, digests, counts and the post-check rate. No timestamps, no paths, no secrets."""
        p, s = self.partition, self.stats
        out: dict[str, JsonValue] = {
            "version": _IDENTITY_VERSION,
            "status": status,
            "caption_source": CaptionSource.vlm.value,
            "partition_id": p.partition_id,
            "provider": p.provider,
            "model": p.model,
            "prompt_version": p.prompt_version,
            "options_sha256": p.options_sha256,
            "records_sha256": self.records_sha256,
            "overlay_sha256": self.overlay_sha256,
            "config_sha256": self.config_sha256,
            "captions": len(self.captions),
            "post_check": {
                "checked": s.checked,
                "accepted": s.accepted,
                "rejected": s.rejected,
                "hard_rejected": s.hard_rejected,
                "rejection_rate": round(s.rejection_rate, 6),
                "rejected_by_rule": dict(sorted(s.rejected_by_rule.items())),
            },
            "records": {
                "episodes_requested": s.episodes_requested,
                "episodes_with_record": s.episodes_with_record,
                "items": s.items,
                "ok": s.items_ok,
                "failed": s.items_failed,
                "failed_by_class": dict(sorted(s.failed_by_class.items())),
                "segment_missing": s.segment_missing,
            },
        }
        if reembedded_text is not None:
            out["text_reembedded"] = reembedded_text
        return out


def _by_segment(c: OverlayCaption) -> str:
    return c.segment_id


def load_caption_overlay(
    lake: LakePaths,
    partition_id: str,
    episode_ids: Iterable[str],
    config: CaptionConfig | None = None,
) -> CaptionOverlay:
    """Read the stored caption records of ONE partition and run the post-check IN CODE.

    Offline: it reads ER records and annotation files only (no provider, no key, no network), so
    the result is a pure function of the lake. A caption is accepted unless the ADR-0004 post-check
    (R1 to R9, Q1 to Q5, run against the segment's physics facts and the keyframe times stored with
    the item) rejects it; a rejected caption, a failed item and a segment that vanished from the
    annotation add nothing (the template caption stays). Raises :class:`CaptionOverlayError` for a
    partition of another prompt version or without any record, :class:`CaptionSchemaError` when the
    answer model is not registered. Any provider's partition is accepted (no trust row, A-24).
    """
    cfg = load_caption_config() if config is None else config
    ensure_caption_schema_registered()
    ids = sorted(set(episode_ids))
    records = list(iter_er_records(lake, partition_id, ids))
    if not records:
        raise CaptionOverlayError(f"partition {partition_id} has no record for the given episodes")
    partition = records[0].partition
    if partition.prompt_version != cfg.prompt_version:
        raise CaptionOverlayError(
            f"partition {partition_id} has prompt version {partition.prompt_version!r}, "
            f"not {cfg.prompt_version!r}"
        )
    digest = er_digest(records)  # raises for a mixture (invariant 15)
    vlm = cfg.vlm_config()
    store = AnnotationStore(lake)
    captions: dict[str, OverlayCaption] = {}
    by_rule: Counter[str] = Counter()
    failed: Counter[str] = Counter()
    items = ok = bad = checked = accepted = hard = missing = 0
    for record in records:
        episode = _read_docs(lake, store, record.episode_id)
        for item in record.items:
            items += 1
            if item.status != "ok":
                bad += 1
                if item.error_class is not None:
                    failed[item.error_class.value] += 1
                continue
            ok += 1
            segment_id = item.item_id.split("/", 1)[1]
            doc = None if episode is None else episode.docs.get(segment_id)
            if doc is None or not isinstance(item.answer, dict):
                missing += 1
                continue
            text = " ".join(str(item.answer.get("caption", "")).split())
            times = tuple(f.t_sec for f in item.frames)
            verdict = _verdict(text, doc, times, vlm) if text else None
            checked += 1
            if verdict is None or not verdict.accepted:
                if verdict is None:
                    by_rule["Q0_empty"] += 1
                else:
                    by_rule.update(verdict.reasons)
                    hard += verdict.hard
                continue
            accepted += 1
            captions[segment_id] = OverlayCaption(
                segment_id=segment_id,
                episode_id=record.episode_id,
                text=text,
                keyframe_times_sec=times,
                soft_flags=tuple(sorted({h.rule for h in verdict.soft})),
            )
    stats = OverlayStats(
        episodes_requested=len(ids),
        episodes_with_record=len(records),
        items=items,
        items_ok=ok,
        items_failed=bad,
        failed_by_class=dict(sorted(failed.items())),
        checked=checked,
        accepted=accepted,
        rejected=checked - accepted,
        hard_rejected=hard,
        rejected_by_rule=dict(sorted(by_rule.items())),
        segment_missing=missing,
    )
    return CaptionOverlay(partition, captions, stats, digest, cfg.digest())


# ------------------------------------------------------------------------------ apply to index
@dataclass(frozen=True, slots=True)
class ApplyReport:
    """What :func:`apply_caption_overlay` did to the new index."""

    requested: int
    overlaid: int
    already_applied: int
    not_in_index: int
    base_already_vlm: int
    reembedded: int
    degenerate_text: int


def _append_caption(doc: SegmentDocument, caption: OverlayCaption) -> str:
    return f"{doc.auto_caption_en} {caption.text}"


def apply_caption_overlay(
    backend: IndexBackend,
    overlay: CaptionOverlay,
    *,
    text_stage: TextEmbedStage | None = None,
    batch_size: int = 64,
) -> ApplyReport:
    """Append the accepted captions to the documents of ``backend`` (the NEW index).

    Per overlaid segment: ``auto_caption_en = <base caption> + " " + <ER caption>`` and
    ``caption_source = vlm``; with ``text_stage`` the document's ``vectors.text_emb`` is recomputed
    from the final caption by the local text embedder (ADR-0004), every other field and vector is
    kept exactly as fetched. Idempotent: a document whose caption already ends with the ER caption
    (source ``vlm``) is skipped, so applying twice changes nothing; a document whose base caption is
    already a VLM caption of another stage is left alone (counted ``base_already_vlm``). A segment
    that is not in the index is counted ``not_in_index``. Never touches the lake or another index.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    ids = sorted(overlay.captions)
    overlaid = already = absent = foreign = reembedded = degenerate = 0
    for a in range(0, len(ids), batch_size):
        chunk = ids[a : a + batch_size]
        fetched = {d.segment_id: d for d in backend.fetch(chunk)}
        changed: list[SegmentDocument] = []
        for sid in chunk:
            doc = fetched.get(sid)
            if doc is None:
                absent += 1
                continue
            caption = overlay.captions[sid]
            if doc.caption_source is CaptionSource.vlm:
                if doc.auto_caption_en.endswith(f" {caption.text}"):
                    already += 1
                else:
                    foreign += 1
                continue
            changed.append(
                doc.model_copy(
                    update={
                        "auto_caption_en": _append_caption(doc, caption),
                        "caption_source": CaptionSource.vlm,
                    }
                )
            )
        if text_stage is not None and changed:
            changed, n_re, n_deg = _reembed(text_stage, changed)
            reembedded += n_re
            degenerate += n_deg
        if changed:
            feed = backend.feed(changed)
            if feed.n_failed:
                raise CaptionOverlayError(
                    f"the index rejected {feed.n_failed} overlaid document(s): "
                    + "; ".join(feed.errors[:3])
                )
            overlaid += feed.n_docs
    return ApplyReport(len(ids), overlaid, already, absent, foreign, reembedded, degenerate)


def _reembed(
    stage: TextEmbedStage, docs: list[SegmentDocument]
) -> tuple[list[SegmentDocument], int, int]:
    results = stage.embed([SegmentInput.from_document(d) for d in docs])["text_emb"]
    out: list[SegmentDocument] = []
    degenerate = 0
    for doc, res in zip(docs, results, strict=True):
        if res.vector is None or res.reasons:
            degenerate += 1
        if res.vector is None:
            out.append(doc)
            continue
        vector = [float(x) for x in res.vector.astype(np.float64)]
        out.append(
            doc.model_copy(update={"vectors": doc.vectors.model_copy(update={"text_emb": vector})})
        )
    return out, len(out) - degenerate, degenerate


# ------------------------------------------------------------------- index_build.json (sidecar)
def read_overlay_identity(index_path: Path) -> dict[str, object] | None:
    """The ``er_caption_overlay`` entry of ``<index>/index_build.json`` (``None`` if absent)."""
    try:
        raw: object = json.loads((index_path / _SIDECAR_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    value = cast("dict[str, object]", raw).get(OVERLAY_IDENTITY_KEY)
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


def write_overlay_identity(index_path: Path, identity: Mapping[str, JsonValue]) -> None:
    """Merge ``identity`` into ``index_build.json`` as the single additive key
    ``er_caption_overlay`` (every other key, ``embedding_options_sha256`` included, is kept) and
    publish atomically (temp file + ``os.replace``). The manifest is never touched."""
    target = index_path / _SIDECAR_FILE
    current: dict[str, object] = {}
    try:
        raw: object = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            current = dict(cast("dict[str, object]", raw))
    except (OSError, ValueError):
        current = {}
    current[OVERLAY_IDENTITY_KEY] = dict(identity)
    data = json.dumps(current, sort_keys=True, separators=(",", ":")).encode("utf-8")
    index_path.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=index_path, prefix=".index_build.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, target)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# ----------------------------------------------------------------------------------- the driver
@dataclass(frozen=True, slots=True)
class OverlayRunReport:
    """Outcome of :func:`run_caption_overlay` (``resumed``: an unmarked index of this build was
    wiped and rebuilt because of ``resume=True``)."""

    index: IndexReport
    apply: ApplyReport
    identity: Mapping[str, JsonValue]
    resumed: bool = False

    @property
    def ok(self) -> bool:
        return self.index.ok


def _marker_payload(run_id: str, partition_id: str) -> dict[str, JsonValue]:
    return {"version": _IDENTITY_VERSION, "run_id": run_id, "partition_id": partition_id}


def _read_start_marker(index_path: Path) -> dict[str, object] | None:
    try:
        raw: object = json.loads((index_path / START_MARKER_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return cast("dict[str, object]", raw) if isinstance(raw, dict) else None


def _write_start_marker(index_path: Path, payload: Mapping[str, JsonValue]) -> None:
    """Atomically publish the start marker (creates the index directory if needed)."""
    data = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    index_path.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=index_path, prefix=".marker.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_name, index_path / START_MARKER_FILE)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


_IDENTITY_FIELDS: Final[tuple[str, ...]] = (
    "partition_id",
    "records_sha256",
    "overlay_sha256",
    "config_sha256",
)
"""What makes two overlays the same: partition, stored records, accepted captions, post-check."""


def _require_same_overlay(
    index_name: str, existing: Mapping[str, object], overlay: CaptionOverlay
) -> None:
    """Refuse to reuse an index built for another overlay (stale captions would stay in it)."""
    wanted = overlay.identity()
    differing = [k for k in _IDENTITY_FIELDS if existing.get(k) != wanted.get(k)]
    if differing:
        raise CaptionOverlayError(
            f"index {index_name!r} carries the identity of another ER caption overlay "
            f"(differs in {', '.join(differing)}): its captions would stay stale; "
            "use a new name or rebuild=True to wipe and rebuild it"
        )


def run_caption_overlay(
    run_id: str,
    *,
    index_name: str,
    partition_id: str,
    settings: Settings | None = None,
    config: CaptionConfig | None = None,
    base_index_name: str | None = None,
    providers: Mapping[str, Provider] | None = None,
    providers_config: ProvidersConfig | None = None,
    embedders_config: EmbeddersConfig | None = None,
    backend_factory: IndexBackendFactory | None = None,
    rebuild: bool = False,
    resume: bool = False,
    episode_ids: Sequence[str] | None = None,
    adopt_unmarked: bool = False,
    progress: Callable[[str, str], None] | None = None,
) -> OverlayRunReport:
    """Build (or resume) the overlay index ``index_name`` of corpus ``run_id`` from the lake.

    1. Load the overlay from the stored records of ``partition_id`` (offline, post-check in code;
       refuses before anything is built when the schema registry or the partition fail). There is
       no trust gate (ADR-0023 A-24).
    2. ``index_run`` into ``index_name``: the BASE documents, rebuilt from the annotation files
       exactly as the base index was (resumable, ledger per episode).
    3. :func:`apply_caption_overlay` on that index (local text embedder for ``text_emb``).
    4. Merge the overlay identity into ``index_build.json`` (additive key; status ``pending`` is
       written first when step 2 or 3 raises, so a resumed run recognises the index as its own).

    ``index_name`` must be a NEW name: equal to ``base_index_name`` is refused. An existing index
    WITH an overlay identity is reused only for the same overlay (partition, records, overlay and
    post-check config digests all equal; a ``pending`` identity of the same build resumes), another
    overlay raises :class:`CaptionOverlayError` unless ``rebuild`` is set, which wipes and rebuilds
    it. An existing index WITHOUT an overlay identity is never wiped by ``rebuild`` (it may be a
    base index) and is refused unless one of two explicit options is given. A hard kill (SIGKILL,
    power loss) gives the ``pending`` identity no chance to be written; that is the case both
    options are for:

    * ``resume=True`` (the safe one): the index must carry the start marker this function writes
      before step 2 (:data:`START_MARKER_FILE`) naming the same ``run_id`` and ``partition_id``;
      the interrupted index is then wiped and rebuilt from the lake (``rebuild`` semantics), so no
      half-written document survives. A marker of another run or partition, or no marker (the
      index may be a base index), is refused and nothing is touched. Without an existing unmarked
      index ``resume`` changes nothing. Never the default.
    * ``adopt_unmarked=True``: continue in place without any check (base documents resume from the
      ledger, the overlay is idempotent). Use it only when the index is known to be this build's.

    Nothing outside ``<index_dir>/<index_name>`` and the stage ledger of that name is written; the
    API is never called.
    """
    cfg = load_caption_config() if config is None else config
    cfg_settings = get_settings() if settings is None else settings
    check_name(index_name, "index name")
    if base_index_name is not None and index_name == base_index_name:
        raise CaptionOverlayError(
            f"the overlay index must have a new name, not the base index {base_index_name!r}"
        )
    index_path = cfg_settings.index_dir / index_name
    resolved = resolve_source_run(cfg_settings.runs_dir, run_id)
    resumed = False
    existing = read_overlay_identity(index_path)
    if (index_path / _MANIFEST_FILE).exists() and existing is None:
        # an index that carries no overlay identity may be a BASE index: nothing here wipes it
        if resume:
            marker = _read_start_marker(index_path)
            if marker is None or marker != _marker_payload(resolved, partition_id):
                raise CaptionOverlayError(
                    f"index {index_name!r} carries no start marker of an ER caption overlay build "
                    f"of run {resolved!r} and partition {partition_id!r}: refusing to wipe it "
                    "(use a new name; adopt_unmarked continues in place without a check)"
                )
            resumed = True
        elif rebuild:
            raise CaptionOverlayError(
                f"index {index_name!r} exists and carries no ER caption overlay identity: "
                "refusing to wipe it with rebuild=True (it may be a base index; use a new name, "
                "or resume=True for an interrupted overlay build of this run)"
            )
        elif not adopt_unmarked:
            raise CaptionOverlayError(
                f"index {index_name!r} exists and carries no ER caption overlay identity: "
                "refusing to overlay a base index (use a new name, resume=True to rebuild an "
                "interrupted overlay build, or adopt_unmarked to continue it in place)"
            )
    lake = LakePaths.from_settings(cfg_settings)
    ids = (
        tuple(episode_ids)
        if episode_ids is not None
        else tuple(r.episode_id for r in Catalog(lake).query_episodes(run_id=resolved))
    )
    overlay = load_caption_overlay(lake, partition_id, ids, cfg)
    if existing is not None and not rebuild:
        _require_same_overlay(index_name, existing, overlay)
    emb_cfg = load_embedders_config() if embedders_config is None else embedders_config
    provided: dict[str, Provider] = dict(providers or {})
    owned: list[Provider] = []
    try:
        text_provider: TextEmbedder | None = None
        if cfg.overlay.reembed_text:
            if "text_embed" not in provided:
                providers_cfg = (
                    cfg_settings.load_providers() if providers_config is None else providers_config
                )
                built = build_provider(
                    "text_embed", providers_cfg.get("text_embed"), device=cfg_settings.device
                )
                owned.append(built)
                provided["text_embed"] = built
            candidate = provided["text_embed"]
            if not isinstance(candidate, TextEmbedder):
                raise TypeError("the text_embed provider does not implement TextEmbedder")
            text_provider = candidate
        pending = overlay.identity(status="pending")
        # the marker survives a hard kill (the pending identity cannot) and any index wipe
        _write_start_marker(index_path, _marker_payload(resolved, partition_id))
        try:
            report = index_run(
                resolved,
                index_name=index_name,
                settings=cfg_settings,
                backend_factory=backend_factory,
                providers=provided,
                providers_config=providers_config,
                embedders_config=emb_cfg,
                rebuild=rebuild or resumed,
                episode_ids=episode_ids,
                progress=progress,
            )
            applied = _apply_to_index(
                index_path, overlay, text_provider, emb_cfg, backend_factory, cfg
            )
        except BaseException:
            if index_path.exists():
                write_overlay_identity(index_path, pending)
            raise
        identity = overlay.identity(reembedded_text=text_provider is not None)
        write_overlay_identity(index_path, identity)
        (index_path / START_MARKER_FILE).unlink(missing_ok=True)
        return OverlayRunReport(report, applied, identity, resumed)
    finally:
        for provider in owned:
            provider.close()


def _apply_to_index(
    index_path: Path,
    overlay: CaptionOverlay,
    text_provider: TextEmbedder | None,
    emb_cfg: EmbeddersConfig,
    backend_factory: IndexBackendFactory | None,
    cfg: CaptionConfig,
) -> ApplyReport:
    manifest = IndexManifest.model_validate_json(
        (index_path / _MANIFEST_FILE).read_text(encoding="utf-8")
    )
    factory = LocalIndexBackendFactory() if backend_factory is None else backend_factory
    backend = factory(uri_from_local_path(index_path), manifest, create=False)
    try:
        stage = None if text_provider is None else TextEmbedStage(text_provider, emb_cfg.text)
        return apply_caption_overlay(
            backend, overlay, text_stage=stage, batch_size=int(cfg.overlay.apply_batch_size)
        )
    finally:
        backend.close()
