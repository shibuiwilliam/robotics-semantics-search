"""Annotate stage: lake episodes -> per-episode annotation records (CLAUDE.md 3.2 step 5, 4.1, 4.4).

L3 (``pipeline``). For every catalog episode of a run this stage reads the stored telemetry,
detects physics events, segments the episode (``sliding_2s``, optional ``sliding_6s``,
``event_phase``) and builds, per segment, everything of a ``SegmentDocument`` except the vectors:
events in the window and ``event_sequence_tokens``, the four SAX fields and ``segment_entropy``,
the sensor statistics, the phase label, the flattened episode parameters and outcomes, the
bilingual template captions (``CaptionFacts.from_segment(segment, events, controller_params=...)``,
so event magnitudes and, for Phase 6 scenario episodes, the material class and controller style
are narrated), ``mjcf_entities`` from the stored ``model.xml`` (object bodies, surfaces, then the
scenario environment bodies), and the media pointers. The result
is one :class:`~robosearch.storage.annotation_store.AnnotationRecord` per episode, published
atomically as ``episodes/<episode_id>/annotation.json`` (the data lake stays the source of truth,
invariant 1; embeddings are INDEX-time, so there are no vectors in it).

Segment ids are ``<episode_id>:<segment_type>:<ordinal:03d>``.

Optional VLM pass (``annotator.yaml`` ``vlm.enabled``, default ``false``): the batch driver of
``pipeline/vlm_captioner.py`` runs on the RENDERED segments that are eligible under CLAUDE.md 2.2;
an accepted caption is appended to the template caption (ADR-0004), a rejected or failed one leaves
the template. The outcome of each attempted segment is kept in the record.

Episodes whose ``failure_mode`` is listed in ``skip_failure_modes`` (``divergence`` by default: a
poisoned partial rollout) and episodes shorter than one sample interval are never annotated; the
reason is returned in :attr:`AnnotateReport.skipped` and recorded in the stage manifest.

Idempotent and resumable per episode: the record is the commit marker. An episode is *committed*
when its record parses and carries the current annotation identity (``annotation_config_sha256``:
this stage's configuration and everything that feeds it, see ``_annotate.config``), the current
layout/schema versions and the catalog's current ``rendered`` flag; a re-run skips committed
episodes, a changed configuration (or a newly rendered episode) re-annotates them. Resume state
(claims, failures) lives in the stage manifest ``annotate-<run_id>-<config8>`` under the runs
directory. ``JOINT_LIMIT_HIT`` is never emitted here: it needs joint limits from the MJCF, which
the post-hoc detector does not parse (see ``pipeline.physics_events.JointLimits``).

Release support (ADR-0021 addendum D-068): a scenario episode whose ``controller_params`` carry
``place_height_m`` (world z of the bin floor, shelf board or stack top) is annotated with
``support_height_m = place_height_m - table_top_z_m`` (the robot descriptor's table top, the
surface every scenario target starts on), so a put-down on a raised support is not narrated as a
drop. Episodes without the key (every legacy episode) take the legacy detector path; an episode
whose robot descriptor cannot be loaded falls back to it with the note ``support_unknown``.

Scene collapse (review P6-RV): a failure wording that names a collapse (``task_failures`` entries
with ``requires_collapse``, today ``stack`` / ``drop``) needs to know whether the bases collapsed
or the target fell from the gripper; both are ``drop`` for the outcome monitor. For such an
episode only, the annotator reads the monitor's metrics from ``ground_truth.json``
(``outcome.metrics``, catalog-free) and passes ``CaptionFacts.scene_collapse``: True iff the
monitor recorded ``collapse_onset_sec`` earlier than every grasp-loss onset (``slip_onset_sec``,
``drop_onset_sec``; a tie goes to the grasp loss, as in the monitor's classification). Without
the collapse metrics (note ``outcome_metrics_unavailable`` when the file is unreadable) it falls
back to the episode's events: a collapse iff no ``GRASP_LOSS`` and no ``OBJECT_DROP``. Every other
episode (all legacy ones) never reads the file.
"""

from __future__ import annotations

import json
import time as _time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._annotate.config import (
    DEFAULT_ANNOTATOR_CONFIG_PATH,
    AnnotatorConfig,
    annotation_identity,
    identity_sha256,
    load_annotator_config,
)
from robosearch.pipeline._annotate.entities import read_entities
from robosearch.pipeline._annotate.stats import EpisodeSignals, build_signals, segment_sensor_stats
from robosearch.pipeline._stage import open_stage_manifest, resolve_source_run
from robosearch.pipeline._vlm.config import VlmCaptionerConfig, default_vlm_config
from robosearch.pipeline.captioner_template import (
    CaptionFacts,
    CaptionTemplateConfig,
    caption_pair,
    default_caption_templates,
)
from robosearch.pipeline.physics_events import (
    PhysicsEventConfig,
    default_physics_event_config,
    detect_episode_events,
    events_in_window,
)
from robosearch.pipeline.sax_encoder import (
    DEFAULT_SAX_CONFIG,
    SaxConfig,
    SaxSegmentEncoding,
    encode_segment,
)
from robosearch.pipeline.segmenter import (
    DEFAULT_WINDOWING_CONFIG,
    SegmentSpec,
    WindowingConfig,
    segment_episode,
    window_slice,
)
from robosearch.pipeline.vlm_captioner import (
    KeyframeMedia,
    LakeKeyframeMedia,
    VlmJob,
    caption_segments_with_vlm,
)
from robosearch.providers.base import Captioner
from robosearch.providers.factory import build_provider
from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.events import PhysicsEventType, TimedPhysicsEvent, render_event_sequence
from robosearch.schemas.index import SCHEMA_VERSION
from robosearch.schemas.segment import (
    CaptionSource,
    SegmentDocument,
    SegmentParams,
    SegmentType,
    SensorStats,
    StorageURIs,
)
from robosearch.settings import ProvidersConfig, Settings, get_settings
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
    VlmOutcome,
    placeholder_vectors,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import default_worker_id
from robosearch.storage.uri import exists, read_bytes
from robosearch.storage.zarr_store import downsampled_time, open_telemetry

__all__ = [
    "DEFAULT_ANNOTATOR_CONFIG_PATH",
    "AnnotateReport",
    "AnnotatorConfig",
    "EpisodeSkippedError",
    "annotate_episode",
    "annotate_run",
    "load_annotator_config",
    "needs_scene_collapse",
    "read_outcome_metrics",
    "release_support_height_m",
    "scene_collapse_from",
    "segment_id_of",
]

F64 = NDArray[np.float64]
_VLM_STATUSES: Final[frozenset[str]] = frozenset({"accepted", "rejected", "error"})
_PROBE_URIS: Final[StorageURIs] = StorageURIs(zarr_uri="file:///probe/telemetry.zarr")
"""Pointers of the throw-away document the template captioner reads (it never reads pointers)."""


class EpisodeSkippedError(Exception):
    """The episode cannot be annotated by design; ``reason`` is a short code."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def segment_id_of(episode_id: str, segment_type: SegmentType | str, ordinal: int) -> str:
    """``<episode_id>:<segment_type>:<ordinal:03d>`` (the id format of the planted scenarios)."""
    kind = segment_type.value if isinstance(segment_type, SegmentType) else segment_type
    return f"{episode_id}:{kind}:{ordinal:03d}"


# ------------------------------------------------------------------------------------ context
@dataclass(frozen=True)
class AnnotationContext:
    """The effective, resolved configuration of one annotate call."""

    config: AnnotatorConfig
    windowing: WindowingConfig
    events: PhysicsEventConfig
    sax: SaxConfig
    templates: CaptionTemplateConfig
    vlm: VlmCaptionerConfig  # `enabled` already folded in from ``config.vlm.enabled``
    config_sha256: str


@dataclass
class EpisodeAnnotation:
    record: AnnotationRecord
    notes: list[str] = field(default_factory=lambda: [])
    vlm_counters: dict[str, object] | None = None


@dataclass
class AnnotateReport:
    """Outcome of :func:`annotate_run` (``to_dict`` is JSON-safe)."""

    run_id: str
    annotation_config_sha256: str
    episodes_total: int = 0
    annotated: int = 0
    recovered: int = 0
    skipped: dict[str, str] = field(default_factory=lambda: {})
    failed: dict[str, str] = field(default_factory=lambda: {})
    busy: list[str] = field(default_factory=lambda: [])
    segments_annotated: int = 0
    segments_total: int = 0
    segments_by_type: dict[str, int] = field(default_factory=lambda: {})
    rendered_episodes: int = 0
    notes: dict[str, int] = field(default_factory=lambda: {})
    vlm: dict[str, object] | None = None
    wall_sec: float = 0.0

    @property
    def ok(self) -> bool:
        """No episode failed and none is held by another worker."""
        return not self.failed and not self.busy

    @property
    def sec_per_episode(self) -> float | None:
        return self.wall_sec / self.annotated if self.annotated else None

    def to_dict(self) -> dict[str, object]:
        return {
            "run_id": self.run_id,
            "annotation_config_sha256": self.annotation_config_sha256,
            "episodes_total": self.episodes_total,
            "annotated": self.annotated,
            "recovered": self.recovered,
            "skipped": dict(sorted(self.skipped.items())),
            "failed": dict(sorted(self.failed.items())),
            "busy": sorted(self.busy),
            "segments_annotated": self.segments_annotated,
            "segments_total": self.segments_total,
            "segments_by_type": dict(sorted(self.segments_by_type.items())),
            "rendered_episodes": self.rendered_episodes,
            "notes": dict(sorted(self.notes.items())),
            "vlm": self.vlm,
            "wall_sec": round(self.wall_sec, 4),
            "sec_per_episode": None
            if self.sec_per_episode is None
            else round(self.sec_per_episode, 4),
        }


# ---------------------------------------------------------------------------- one episode
def _pointers(lake: LakePaths, ep: EpisodeRecord, cfg: AnnotatorConfig) -> EpisodePointers:
    """Media pointers of a rendered episode (only the files that exist); none otherwise."""
    if not ep.rendered:
        return EpisodePointers()
    p = cfg.pointers
    eid = ep.episode_id
    wrist = p.wrist_camera if exists(str(lake.video(eid, p.wrist_camera))) else None
    third = p.third_person_camera if exists(str(lake.video(eid, p.third_person_camera))) else None
    depth = p.depth_camera if exists(str(lake.video(eid, p.depth_camera, "depth"))) else None
    return EpisodePointers(
        video_wrist_camera=wrist, video_third_person_camera=third, video_depth_camera=depth
    )


def _segment_events(
    events: Sequence[TimedPhysicsEvent], spec: SegmentSpec, last_time_sec: float
) -> list[TimedPhysicsEvent]:
    """Events of a segment window: half-open and tolerance-shifted (``events_in_window``); the
    right-closed final segment also keeps an event placed on the last sample."""
    if spec.closed_end:
        return events_in_window(
            events, spec.start_sec, max(spec.end_sec, last_time_sec), closed_end=True
        )
    return events_in_window(events, spec.start_sec, spec.end_sec)


def _template_annotation(
    ep_id: str,
    spec: SegmentSpec,
    params: SegmentParams,
    stats: SensorStats,
    entities: tuple[str, ...],
    tokens: str,
    sax: SaxSegmentEncoding,
    events: Sequence[TimedPhysicsEvent],
    templates: CaptionTemplateConfig,
    controller_params: Mapping[str, object] | None = None,
    scene_collapse: bool | None = None,
) -> SegmentAnnotation:
    """Build the annotation with its deterministic EN/JA template captions (``controller_params``
    of the episode feed the scenario facts, ADR-0021 D-11; a legacy episode has none;
    ``scene_collapse``: see "Scene collapse" in the module docstring)."""
    draft = SegmentAnnotation(
        segment_id=segment_id_of(ep_id, spec.segment_type, spec.ordinal),
        episode_id=ep_id,
        segment_type=spec.segment_type,
        start_sec=spec.start_sec,
        end_sec=spec.end_sec,
        phase_label=spec.phase_label,
        params=params,
        sensor_stats=stats,
        auto_caption_en="pending",
        auto_caption_ja="pending",
        caption_source=CaptionSource.template,
        mjcf_entities=entities,
        event_sequence_tokens=tokens,
        sax_tokens_force=sax.sax_tokens_force,
        sax_tokens_slip=sax.sax_tokens_slip,
        sax_tokens_torque=sax.sax_tokens_torque,
        sax_tokens_ee_vel=sax.sax_tokens_ee_vel,
    )
    probe = draft.to_document(_PROBE_URIS, placeholder_vectors())  # templates read no vectors
    facts = CaptionFacts.from_segment(
        probe, list(events), controller_params=controller_params, scene_collapse=scene_collapse
    )
    en, ja = caption_pair(facts, config=templates)
    return draft.model_copy(update={"auto_caption_en": en, "auto_caption_ja": ja})


@lru_cache(maxsize=16)
def _table_top_z_m(robot_model: str) -> float:
    """World z (m) of the table top of ``robot_model``'s scene (robot descriptor).

    Imported lazily: only scenario place episodes need it, so a legacy annotate run never loads
    the ``sim`` package (L2, below this layer).
    """
    from robosearch.sim.robot_descriptor import load_robot_descriptor

    return float(load_robot_descriptor(robot_model).table_top_z_m)


def release_support_height_m(ep: EpisodeRecord, notes: list[str] | None = None) -> float | None:
    """``place_height_m - table_top_z_m`` for a scene-place scenario episode, else ``None``.

    ``None`` (the legacy detector path) when ``controller_params`` has no finite numeric
    ``place_height_m`` (every legacy episode, and scenario tasks without a raised support), or
    when the robot descriptor is unavailable (note ``support_unknown``).
    """
    value = ep.controller_params.get("place_height_m")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    place_height_m = float(value)
    if not np.isfinite(place_height_m):
        return None
    try:
        table_z_m = _table_top_z_m(ep.robot_model)
    except (OSError, ValueError):
        if notes is not None:
            notes.append("support_unknown")
        return None
    return place_height_m - table_z_m


_LOSS_TOKENS: Final[frozenset[PhysicsEventType]] = frozenset(
    {PhysicsEventType.GRASP_LOSS, PhysicsEventType.OBJECT_DROP}
)
_LOSS_ONSET_KEYS: Final[tuple[str, ...]] = ("slip_onset_sec", "drop_onset_sec")
_COLLAPSE_KEYS: Final[frozenset[str]] = frozenset({"collapse_onset_sec", "max_base_displacement_m"})


def needs_scene_collapse(ep: EpisodeRecord, templates: CaptionTemplateConfig) -> bool:
    """Whether ``ep``'s failure wording depends on the collapse fact (a ``requires_collapse``
    entry of ``task_failures`` for its task type and failure mode)."""
    per_task = templates.task_failures.get(ep.task_type)
    entry = None if per_task is None else per_task.get(ep.failure_mode)
    return entry is not None and entry.requires_collapse


def read_outcome_metrics(
    lake: LakePaths, episode_id: str, notes: list[str] | None = None
) -> dict[str, object] | None:
    """``outcome.metrics`` of the episode's ``ground_truth.json`` (the outcome monitor's onsets
    and scene metrics), or ``None`` with the note ``outcome_metrics_unavailable`` when the file is
    missing, unreadable or has no such mapping."""
    try:
        raw: object = json.loads(read_bytes(str(lake.ground_truth(episode_id))))
        outcome = cast("dict[str, object]", raw).get("outcome") if isinstance(raw, dict) else None
        metrics = (
            cast("dict[str, object]", outcome).get("metrics") if isinstance(outcome, dict) else None
        )
    except (OSError, ValueError):
        metrics = None
    if not isinstance(metrics, dict):
        if notes is not None:
            notes.append("outcome_metrics_unavailable")
        return None
    return dict(cast("dict[str, object]", metrics))


def _finite_sec(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    out = float(value)
    return out if np.isfinite(out) else None


def scene_collapse_from(
    metrics: Mapping[str, object] | None, events: Sequence[TimedPhysicsEvent]
) -> bool:
    """The collapse fact of a ``drop`` failure ("Scene collapse" in the module docstring).

    With the monitor's collapse metrics (``collapse_onset_sec`` / ``max_base_displacement_m``
    present): True iff ``collapse_onset_sec`` is earlier than every grasp-loss onset. Otherwise
    the event fallback: True iff no ``GRASP_LOSS`` and no ``OBJECT_DROP`` in ``events``.
    """
    if metrics is not None and _COLLAPSE_KEYS & set(metrics):
        onset = _finite_sec(metrics.get("collapse_onset_sec"))
        if onset is None:
            return False
        losses = [v for k in _LOSS_ONSET_KEYS if (v := _finite_sec(metrics.get(k))) is not None]
        return not losses or onset < min(losses)
    return not any(e.token in _LOSS_TOKENS for e in events)


def annotate_episode(
    ep: EpisodeRecord,
    lake: LakePaths,
    ctx: AnnotationContext,
    *,
    captioner: Captioner | None = None,
    media: KeyframeMedia | None = None,
) -> EpisodeAnnotation:
    """Annotate one episode (no persistence). Raises :class:`EpisodeSkippedError` for episodes
    that cannot be annotated by design and ordinary exceptions for broken lake data."""
    eid = ep.episode_id
    with open_telemetry(str(lake.telemetry_zarr(eid))) as reader:
        time = np.array(reader.time, dtype=np.float64)
        arrays: dict[str, NDArray[Any]] = {
            "time": time,
            "canonical": reader.read_array("canonical"),
            "contact_summary": reader.read_array("contact_summary"),
        }
        can50 = np.asarray(reader.read_array("canonical_50hz"), dtype=np.float64)
    if time.shape[0] < 2 or float(time[-1]) <= 0.0:
        raise EpisodeSkippedError("too_short")
    duration = float(time[-1])
    labels50 = downsampled_time(time)
    if labels50.shape[0] != can50.shape[0]:
        raise ValueError(
            f"canonical_50hz has {can50.shape[0]} rows, expected {labels50.shape[0]} for "
            f"T={time.shape[0]}"
        )

    notes: list[str] = []
    support_m = release_support_height_m(ep, notes)
    events = (  # a legacy episode takes exactly the pre-D-068 call
        detect_episode_events(arrays, ctx.events)
        if support_m is None
        else detect_episode_events(arrays, ctx.events, support_height_m=support_m)
    )
    scene_collapse = (
        scene_collapse_from(read_outcome_metrics(lake, eid, notes), events)
        if needs_scene_collapse(ep, ctx.templates)
        else None
    )
    specs = [
        s
        for s in segment_episode(time, events, ctx.windowing, duration_sec=duration)
        if s.segment_type in ctx.config.segment_types
    ]
    signals: EpisodeSignals = build_signals(time, arrays["canonical"], ctx.config.stats)
    entities = read_entities(lake, eid, ctx.config.mjcf, notes)
    params = SegmentParams.from_episode(ep)
    atol = ctx.windowing.time_atol_sec

    annotations: list[SegmentAnnotation] = []
    seg_events: list[list[TimedPhysicsEvent]] = []
    for spec in specs:
        rows = can50[
            window_slice(
                labels50, spec.start_sec, spec.end_sec, closed_end=spec.closed_end, atol_sec=atol
            )
        ]
        sax = encode_segment(rows, ctx.sax)
        stats = segment_sensor_stats(
            signals, spec.index_slice, sax.segment_entropy, ctx.config.stats
        )
        in_window = _segment_events(events, spec, duration)
        annotations.append(
            _template_annotation(
                eid,
                spec,
                params,
                stats,
                entities,
                render_event_sequence(in_window),
                sax,
                in_window,
                ctx.templates,
                ep.controller_params,
                scene_collapse,
            )
        )
        seg_events.append(in_window)

    pointers = _pointers(lake, ep, ctx.config)
    vlm_outcomes: tuple[VlmOutcome, ...] = ()
    vlm_counters: dict[str, object] | None = None
    if ctx.vlm.enabled and captioner is not None:
        annotations, vlm_outcomes, vlm_counters = _vlm_pass(
            ep, lake, ctx, annotations, seg_events, pointers, captioner, media
        )

    record = AnnotationRecord(
        layout_version=ANNOTATION_LAYOUT_VERSION,
        segment_schema_version=SCHEMA_VERSION,
        episode_id=eid,
        run_id=ep.run_id,
        annotation_config_sha256=ctx.config_sha256,
        rendered=ep.rendered,
        duration_sec=duration,
        pointers=pointers,
        segments=tuple(annotations),
        vlm=vlm_outcomes,
    )
    return EpisodeAnnotation(record=record, notes=notes, vlm_counters=vlm_counters)


def _vlm_pass(
    ep: EpisodeRecord,
    lake: LakePaths,
    ctx: AnnotationContext,
    annotations: list[SegmentAnnotation],
    seg_events: list[list[TimedPhysicsEvent]],
    pointers: EpisodePointers,
    captioner: Captioner,
    media: KeyframeMedia | None,
) -> tuple[list[SegmentAnnotation], tuple[VlmOutcome, ...], dict[str, object]]:
    """Run the batch VLM driver on this episode's segments; fold accepted captions in."""
    has_video = ep.rendered and pointers.video_third_person_camera is not None
    # A throw-away record only provides placeholder documents with the right pointers.
    probe = AnnotationRecord(
        layout_version=ANNOTATION_LAYOUT_VERSION,
        segment_schema_version=SCHEMA_VERSION,
        episode_id=ep.episode_id,
        run_id=ep.run_id,
        annotation_config_sha256=ctx.config_sha256,
        rendered=ep.rendered,
        duration_sec=max(a.end_sec for a in annotations),
        pointers=pointers,
        segments=tuple(annotations),
    )
    docs: list[SegmentDocument] = probe.to_placeholder_documents(lake)
    jobs = [
        VlmJob(segment=doc, events=evs, rendered=has_video, controller_params=ep.controller_params)
        for doc, evs in zip(docs, seg_events, strict=True)
    ]
    keyframes = media if media is not None else LakeKeyframeMedia(lake, fps=ctx.vlm.fps)
    report = caption_segments_with_vlm(
        jobs, captioner, keyframes, config=ctx.vlm, templates=ctx.templates
    )
    updated = list(annotations)
    outcomes: list[VlmOutcome] = []
    for i, result in enumerate(report.results):
        if result.status not in _VLM_STATUSES:
            continue
        outcomes.append(
            VlmOutcome(segment_id=result.segment_id, status=result.status, reasons=result.reasons)
        )
        updated[i] = updated[i].model_copy(
            update={"auto_caption_en": result.caption_en, "caption_source": result.caption_source}
        )
    counters = report.counters.to_dict()
    counters.pop("wall_seconds", None)
    counters.pop("caption_seconds", None)
    return updated, tuple(outcomes), counters


# ------------------------------------------------------------------------------------- stage
def _is_committed(store: AnnotationStore, ep: EpisodeRecord, config_sha: str) -> int | None:
    """Number of segments of the committed record of ``ep``; ``None`` when it must be (re)done."""
    header = store.peek(ep.episode_id)
    if header is None:
        return None
    if (
        header.episode_id != ep.episode_id  # a record copied in from another episode
        or header.layout_version != ANNOTATION_LAYOUT_VERSION
        or header.segment_schema_version != SCHEMA_VERSION
        or header.annotation_config_sha256 != config_sha
        or header.rendered != ep.rendered
        or header.run_id != ep.run_id
    ):
        return None
    return header.n_segments


def _merge_counts(total: dict[str, Any], new: dict[str, object]) -> None:
    """Add the integer counters (and counter dicts) of ``new`` into ``total``."""
    for key, value in new.items():
        if isinstance(value, dict):
            sub: dict[str, int] = total.setdefault(key, {})
            for k, v in cast("dict[str, int]", value).items():
                sub[k] = sub.get(k, 0) + v
        elif isinstance(value, int) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value


def annotate_run(
    run_id: str,
    *,
    settings: Settings | None = None,
    config: AnnotatorConfig | None = None,
    captioner: Captioner | None = None,
    media: KeyframeMedia | None = None,
    providers_config: ProvidersConfig | None = None,
    windowing: WindowingConfig | None = None,
    events_config: PhysicsEventConfig | None = None,
    sax_config: SaxConfig | None = None,
    templates: CaptionTemplateConfig | None = None,
    vlm_config: VlmCaptionerConfig | None = None,
    episode_ids: Sequence[str] | None = None,
    progress: Callable[[str, str], None] | None = None,
) -> AnnotateReport:
    """Annotate every catalog episode of ``run_id`` (``"latest"`` = the newest Pass 1 run).

    Args:
        run_id: the Pass 1 run whose catalog episodes are annotated.
        settings: data directories (default ``get_settings()``).
        config: stage options (default ``configs/pipeline/annotator.yaml``).
        captioner: a ``Captioner`` provider for the optional VLM pass (``vlm.enabled``); built
            from the ``captioner`` row of the providers config when omitted (and owned, i.e.
            closed, by this call). Ignored while the pass is disabled.
        media: keyframe source of the VLM pass (default: the lake).
        providers_config / windowing / events_config / sax_config / templates / vlm_config:
            overrides of the finished stages' configurations (default: their shipped YAML files).
        episode_ids: restrict the run to these episodes (resume / tests).
        progress: ``progress(episode_id, status)`` after each episode, ``status`` one of
            ``annotated`` / ``recovered`` / ``skipped`` / ``failed`` / ``busy``; an exception it
            raises aborts the call (the run stays resumable: committed episodes are kept).

    Returns:
        An :class:`AnnotateReport`; episodes that failed are listed (the others are committed).

    Raises:
        ValueError: ``run_id`` is invalid or has no episodes in the catalog.
        ConfigMismatchError: the stage manifest of this run and configuration was created for
            another data lake (``ROBOSEARCH_LAKE_URI`` differs, ADR-0015). A configuration change
            cannot raise it: the manifest is keyed by the configuration hash.
    """
    t0 = _time.perf_counter()
    cfg_settings = get_settings() if settings is None else settings
    cfg = load_annotator_config() if config is None else config
    resolved = resolve_source_run(cfg_settings.runs_dir, run_id)
    lake = LakePaths.from_settings(cfg_settings)
    episodes = Catalog(lake).query_episodes(run_id=resolved)
    if episode_ids is not None:
        wanted = set(episode_ids)
        episodes = [e for e in episodes if e.episode_id in wanted]
    elif not episodes:
        raise ValueError(f"no episodes of run {resolved!r} in the catalog")

    vlm_effective = (default_vlm_config() if vlm_config is None else vlm_config).model_copy(
        update={"enabled": cfg.vlm.enabled}
    )
    providers_cfg = providers_config
    owned: Captioner | None = None
    captioner_identity: tuple[str, str, str | None] | None = None
    if cfg.vlm.enabled:
        if providers_cfg is None:
            providers_cfg = cfg_settings.load_providers()
        row = providers_cfg.get("captioner")
        captioner_identity = row.manifest_identity()
        if captioner is None:
            built = build_provider("captioner", row, device=cfg_settings.device)
            if not isinstance(built, Captioner):
                raise TypeError("the captioner provider does not implement Captioner")
            captioner = owned = built
    windowing_cfg = DEFAULT_WINDOWING_CONFIG if windowing is None else windowing
    events_cfg = default_physics_event_config() if events_config is None else events_config
    sax_cfg = DEFAULT_SAX_CONFIG if sax_config is None else sax_config
    templates_cfg = default_caption_templates() if templates is None else templates
    identity = annotation_identity(
        config=cfg,
        windowing=windowing_cfg,
        events=events_cfg,
        sax=sax_cfg,
        templates=templates_cfg,
        vlm=vlm_effective,
        captioner_identity=captioner_identity,
    )
    sha = identity_sha256(identity)
    ctx = AnnotationContext(
        config=cfg,
        windowing=windowing_cfg,
        events=events_cfg,
        sax=sax_cfg,
        templates=templates_cfg,
        vlm=vlm_effective,
        config_sha256=sha,
    )

    store = AnnotationStore(lake)
    manifest = open_stage_manifest(
        cfg_settings.runs_dir,
        "annotate",
        f"annotate-{resolved}-{sha[:8]}",
        identity,
        max_attempts=cfg.max_attempts,
        settings=cfg_settings,
    )
    report = AnnotateReport(
        run_id=resolved, annotation_config_sha256=sha, episodes_total=len(episodes)
    )
    notes: Counter[str] = Counter()
    by_type: Counter[str] = Counter()
    worker = default_worker_id()

    def emit(episode_id: str, status: str) -> None:
        if progress is not None:
            progress(episode_id, status)

    try:
        for ep in episodes:
            eid = ep.episode_id
            if ep.rendered:
                report.rendered_episodes += 1
            if ep.failure_mode in cfg.skip_failure_modes:
                reason = f"failure_mode:{ep.failure_mode.value}"
                report.skipped[eid] = reason
                if not manifest.is_done(eid) and manifest.claim(
                    eid, ttl_sec=cfg.claim_ttl_sec, worker=worker
                ):
                    manifest.mark_done(eid, {"status": "skipped", "reason": reason}, worker=worker)
                emit(eid, "skipped")
                continue
            committed = _is_committed(store, ep, sha)
            if committed is not None:
                report.recovered += 1
                report.segments_total += committed
                emit(eid, "recovered")
                continue
            claimed = manifest.claim(eid, ttl_sec=cfg.claim_ttl_sec, worker=worker)
            if not claimed and not manifest.is_done(eid):
                report.busy.append(eid)
                emit(eid, "busy")
                continue
            # (not claimed but done: the manifest outlived a deleted/stale record -> redo it)
            try:
                result = annotate_episode(ep, lake, ctx, captioner=captioner, media=media)
                store.write(result.record)
            except EpisodeSkippedError as skip:
                report.skipped[eid] = skip.reason
                if claimed:
                    manifest.mark_done(
                        eid, {"status": "skipped", "reason": skip.reason}, worker=worker
                    )
                emit(eid, "skipped")
                continue
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
                report.failed[eid] = text[:300]
                if claimed:
                    manifest.mark_failed(eid, text, worker=worker)
                emit(eid, "failed")
                continue
            except BaseException:
                if claimed:
                    manifest.release(eid, worker=worker)
                raise
            n = len(result.record.segments)
            if claimed:
                manifest.mark_done(eid, {"status": "annotated", "segments": n}, worker=worker)
            report.annotated += 1
            report.segments_annotated += n
            report.segments_total += n
            by_type.update(s.segment_type.value for s in result.record.segments)
            notes.update(result.notes)
            if result.vlm_counters is not None:
                vlm_totals = report.vlm if report.vlm is not None else {}
                _merge_counts(vlm_totals, result.vlm_counters)
                report.vlm = vlm_totals
            emit(eid, "annotated")
    finally:
        manifest.close()
        if owned is not None:
            owned.close()
    report.segments_by_type = dict(by_type)
    report.notes = dict(notes)
    report.wall_sec = _time.perf_counter() - t0
    return report
