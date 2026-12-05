"""Optional VLM captions on eligible rendered segments, vetted by a rule-based post-check.

CLAUDE.md 2.2 (cost-saving annotation rule), 4.4 item 3, ADR-0004, risk R-4. L3 (``pipeline``):
imports ``providers`` (the ``Captioner`` Protocol), ``storage`` and ``schemas`` only; the model is
reached through the injected provider, never directly.

Flow per segment (:func:`caption_segment_with_vlm`; every step is isolated: ANY error, timeout or
empty output falls back to the template caption with a recorded reason and never raises out of a
batch):

1. **Eligibility** (:func:`is_eligible`): the stage is enabled, the segment is RENDERED, and it is
   an ``event_phase`` segment or contains at least one physics event (``event_phase_only`` narrows
   this to ``event_phase``). Non-rendered segments never reach a VLM.
2. **Keyframes**: 6 ``third_person_cam`` frames at PERSISTED timestamps, event times first
   (:func:`~robosearch.pipeline._vlm.keyframes.select_keyframes`).
3. **Prompt A2** with human-readable facts, passed through ``CaptionRequest.prompt``.
4. **Post-check** (:func:`check_caption`): rules R1-R9 / Q0-Q5 of ADR-0004.
5. **Result**: accepted -> ``auto_caption_en = template_en + " " + vlm_text``,
   ``caption_source = vlm`` (the Japanese caption stays the template); rejected or failed -> the
   template caption only, ``caption_source = template``. The template caption is recomputed from
   the facts (never read back from the document), so re-running a segment is idempotent. The
   episode's ``controller_params`` (catalog only; :class:`VlmJob` / the ``controller_params``
   keyword) feed the Phase 6 scenario facts of that template exactly as in the annotator
   (ADR-0021 D-4, D-11: material and controller-style words); without them, or for a legacy
   episode that has none of those keys, the template is the legacy caption byte for byte.

The stage is OFF by default (``configs/pipeline/vlm_captioner.yaml``: ``enabled: false``).
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._vlm.checker import (
    CheckFacts,
    CheckResult,
    RuleHit,
    check_caption,
    facts_from_segment,
)
from robosearch.pipeline._vlm.config import (
    DEFAULT_VLM_CONFIG_PATH,
    CheckConfig,
    VlmCaptionerConfig,
    default_vlm_config,
    load_vlm_config,
)
from robosearch.pipeline._vlm.keyframes import KeyframePlan, select_keyframes
from robosearch.pipeline._vlm.prompt import build_prompt
from robosearch.pipeline.captioner_template import (
    CaptionFacts,
    CaptionTemplateConfig,
    caption_segment,
)
from robosearch.providers.base import Captioner, CaptionRequest, PhysicsFacts
from robosearch.schemas.events import TimedPhysicsEvent
from robosearch.schemas.segment import CaptionSource, SegmentDocument, SegmentType
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists
from robosearch.storage.video_io import read_video_window
from robosearch.storage.zarr_store import open_telemetry

__all__ = [
    "DEFAULT_VLM_CONFIG_PATH",
    "BatchReport",
    "CaptionCounters",
    "CheckConfig",
    "CheckFacts",
    "CheckResult",
    "KeyframeMedia",
    "KeyframePlan",
    "KeyframeStream",
    "LakeKeyframeMedia",
    "RuleHit",
    "VlmCaptionResult",
    "VlmCaptionerConfig",
    "VlmJob",
    "apply_result",
    "caption_segment_with_vlm",
    "caption_segments_with_vlm",
    "check_caption",
    "default_vlm_config",
    "facts_from_segment",
    "ineligibility_reason",
    "is_eligible",
    "load_vlm_config",
    "select_keyframes",
]

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

Status = Literal["accepted", "rejected", "error", "skipped"]


# ------------------------------------------------------------------------------------ media
@runtime_checkable
class KeyframeStream(Protocol):
    """One camera of one rendered episode."""

    @property
    def timestamps_sec(self) -> F64:
        """Persisted ``frame_timestamps_sec`` ``(F,)`` float64, strictly increasing."""
        ...

    def read_frames(self, indices: Sequence[int]) -> U8:
        """Decode the frames at ``indices`` as ``(len(indices), H, W, 3)`` uint8 RGB, same order."""
        ...


@runtime_checkable
class KeyframeMedia(Protocol):
    """Resolves ``(episode_id, camera)`` to a stream; ``None`` = the episode has no such video."""

    def open_stream(self, episode_id: str, camera: str) -> KeyframeStream | None: ...


class _LakeStream:
    def __init__(self, uri: str, timestamps_sec: F64, fps: float) -> None:
        self._uri = uri
        self._ts = timestamps_sec
        self._fps = fps

    @property
    def timestamps_sec(self) -> F64:
        return self._ts

    def read_frames(self, indices: Sequence[int]) -> U8:
        n = int(self._ts.shape[0])
        idx = [int(i) for i in indices]
        if not idx or min(idx) < 0 or max(idx) >= n:
            raise IndexError(f"frame indices outside 0..{n}")
        lo, hi = min(idx), max(idx)  # one ffmpeg call for the whole span, then pick
        decoded = read_video_window(
            self._uri, self._ts, float(self._ts[lo]), float(self._ts[hi]), fps=self._fps
        )
        return decoded.frames[np.asarray(idx, dtype=np.int64) - lo]


class LakeKeyframeMedia:
    """Data-lake :class:`KeyframeMedia`: ``frame_timestamps_sec/<cam>`` from the telemetry Zarr
    and ``<cam>.mp4`` beside it, addressed through :class:`LakePaths` (invariant 14)."""

    def __init__(self, lake: LakePaths, *, fps: float = 30.0) -> None:
        self._lake = lake
        self._fps = fps

    def open_stream(self, episode_id: str, camera: str) -> KeyframeStream | None:
        video_uri = str(self._lake.video(episode_id, camera))
        if not exists(video_uri):  # raises when a remote lake cannot answer (ADR-0015)
            return None
        with open_telemetry(str(self._lake.telemetry_zarr(episode_id))) as reader:
            if camera not in reader.camera_names():
                return None
            ts = reader.read_frame_timestamps(camera)
        return _LakeStream(video_uri, ts, self._fps)


# ------------------------------------------------------------------------------ eligibility
def ineligibility_reason(
    segment: SegmentDocument,
    events: Sequence[TimedPhysicsEvent],
    rendered: bool,
    *,
    config: VlmCaptionerConfig | None = None,
) -> str | None:
    """Why the segment must not reach the VLM (``None`` = eligible).

    Codes: ``disabled``, ``not_rendered``, ``not_event_phase`` (``event_phase_only``) and
    ``no_events`` (a sliding segment without any physics event).
    """
    cfg = config if config is not None else default_vlm_config()
    if not cfg.enabled:
        return "disabled"
    if not rendered:
        return "not_rendered"
    if segment.segment_type is SegmentType.event_phase:
        return None
    if cfg.event_phase_only:
        return "not_event_phase"
    if not events and not segment.event_sequence_tokens:
        return "no_events"
    return None


def is_eligible(
    segment: SegmentDocument,
    events: Sequence[TimedPhysicsEvent],
    rendered: bool,
    *,
    config: VlmCaptionerConfig | None = None,
) -> bool:
    """CLAUDE.md 2.2: only RENDERED segments that are ``event_phase`` or hold >= 1 physics event
    (plus the ``enabled`` switch and the ``event_phase_only`` option) reach the VLM."""
    return ineligibility_reason(segment, events, rendered, config=config) is None


# --------------------------------------------------------------------------------- results
@dataclass(frozen=True, slots=True)
class VlmCaptionResult:
    """Outcome for one segment (``to_record`` is what the run manifest / logs persist).

    ``status``: ``accepted`` (VLM text appended), ``rejected`` (post-check hit; ``reasons`` = rule
    ids), ``error`` (``reasons`` = one code such as ``no_video`` or ``error:<ExceptionClass>``),
    ``skipped`` (not eligible; ``reasons`` = the eligibility code). ``caption_en`` /
    ``caption_source`` are the values the segment must carry afterwards.
    """

    segment_id: str
    status: Status
    reasons: tuple[str, ...]
    caption_en: str
    caption_source: CaptionSource
    vlm_text: str | None = None
    keyframe_times_sec: tuple[float, ...] = ()
    called: bool = False
    seconds: float = 0.0
    soft_flags: tuple[str, ...] = ()

    def to_record(self) -> dict[str, object]:
        return {
            "segment_id": self.segment_id,
            "status": self.status,
            "reasons": list(self.reasons),
            "caption_source": self.caption_source.value,
            "vlm_text": self.vlm_text,
            "keyframe_times_sec": list(self.keyframe_times_sec),
            "called": self.called,
            "seconds": round(self.seconds, 4),
            "soft_flags": list(self.soft_flags),
        }


def apply_result(segment: SegmentDocument, result: VlmCaptionResult) -> SegmentDocument:
    """The segment carrying the result's caption (``skipped`` leaves it untouched; a rejected or
    failed attempt restores the template caption, which also undoes a stale appended VLM text)."""
    if result.status == "skipped":
        return segment
    return segment.model_copy(
        update={"auto_caption_en": result.caption_en, "caption_source": result.caption_source}
    )


def _template_en(
    segment: SegmentDocument,
    events: Sequence[TimedPhysicsEvent],
    templates: CaptionTemplateConfig | None,
    controller_params: Mapping[str, object] | None = None,
) -> str:
    try:
        facts = CaptionFacts.from_segment(
            segment, list(events) if events else None, controller_params=controller_params
        )
        return caption_segment(facts, language="en", config=templates)
    except Exception:
        return segment.auto_caption_en  # never fail the fallback on a template problem


def _fallback(
    segment: SegmentDocument,
    template_en: str,
    status: Status,
    reasons: tuple[str, ...],
    *,
    times: tuple[float, ...] = (),
    called: bool = False,
    seconds: float = 0.0,
    vlm_text: str | None = None,
    soft: tuple[str, ...] = (),
) -> VlmCaptionResult:
    return VlmCaptionResult(
        segment_id=segment.segment_id,
        status=status,
        reasons=reasons,
        caption_en=template_en,
        caption_source=CaptionSource.template,
        vlm_text=vlm_text,
        keyframe_times_sec=times,
        called=called,
        seconds=seconds,
        soft_flags=soft,
    )


def caption_segment_with_vlm(
    segment: SegmentDocument,
    events: Sequence[TimedPhysicsEvent],
    captioner: Captioner,
    media: KeyframeMedia,
    *,
    rendered: bool | None = None,
    config: VlmCaptionerConfig | None = None,
    templates: CaptionTemplateConfig | None = None,
    controller_params: Mapping[str, object] | None = None,
) -> VlmCaptionResult:
    """Caption one segment with the VLM, or fall back to the template caption.

    Args:
        segment: the segment document (its ``auto_caption_en`` is NOT trusted: the template caption
            is recomputed from ``segment`` and ``events``).
        events: timed events inside the segment window (detector output); used for the keyframe
            times and the template magnitudes. May be empty (the document tokens still drive the
            prompt and the post-check).
        captioner: a ``Captioner`` provider (``CaptionRequest.prompt`` is honoured by it).
        media: resolves the keyframe stream of ``(episode_id, camera)``.
        rendered: whether the episode has video; ``None`` = ``video_third_person_uri is not None``.
        controller_params: the episode's ``controller_params`` (catalog only); they add the
            scenario facts (material, controller style) to the recomputed template caption, as
            ``CaptionFacts.from_segment(..., controller_params=...)`` does in the annotator.
            ``None`` (or no scenario keys) keeps the legacy template.

    Never raises for per-segment problems: provider/decode errors, timeouts and empty output are
    reported as ``status="error"`` with the template caption.
    """
    cfg = config if config is not None else default_vlm_config()
    is_rendered = segment.uris.video_third_person_uri is not None if rendered is None else rendered
    template_en = segment.auto_caption_en  # replaced below once the segment is eligible
    skip = ineligibility_reason(segment, events, is_rendered, config=cfg)
    if skip is not None:
        return VlmCaptionResult(
            segment_id=segment.segment_id,
            status="skipped",
            reasons=(skip,),
            caption_en=template_en,
            caption_source=segment.caption_source,
        )
    template_en = _template_en(segment, events, templates, controller_params)
    times: tuple[float, ...] = ()
    called = False
    seconds = 0.0
    try:
        stream = media.open_stream(segment.episode_id, cfg.camera)
        if stream is None:
            return _fallback(segment, template_en, "error", ("no_video",))
        plan = select_keyframes(
            stream.timestamps_sec,
            segment.start_sec,
            segment.end_sec,
            [e.t_sec for e in events],
            cfg.keyframes,
            max_event_frames=cfg.event_frames,
        )
        times = plan.times_sec
        if len(plan.indices) < cfg.min_frames:
            return _fallback(segment, template_en, "error", ("no_frames",), times=times)
        frames = stream.read_frames(plan.indices)
        if frames.shape[0] != len(plan.indices):
            return _fallback(segment, template_en, "error", ("frame_count",), times=times)
        prompt = build_prompt(
            robot_model=segment.params.robot_model,
            mjcf_entities=segment.mjcf_entities,
            event_sequence_tokens=segment.event_sequence_tokens,
            peak_contact_force_n=segment.sensor_stats.peak_contact_force_n,
            task_success=segment.params.task_success,
            keyframe_times_sec=times,
            config=cfg.prompt,
        )
        request = CaptionRequest(
            frames=tuple(frames[i] for i in range(frames.shape[0])),
            timestamps_sec=times,
            facts=PhysicsFacts.from_segment(segment),
            language="en",
            prompt=prompt,
        )
        called = True
        t0 = time.perf_counter()
        try:
            answer = captioner.caption(request, timeout_sec=cfg.timeout_sec)
        finally:
            seconds = time.perf_counter() - t0
        text = " ".join(answer.text.split())
        if not text:
            return _fallback(
                segment, template_en, "error", ("empty_output",), times=times, called=True,
                seconds=seconds,
            )  # fmt: skip
        verdict = check_caption(
            text, facts_from_segment(segment, times, config=cfg.check), config=cfg.check
        )
    except Exception as exc:
        return _fallback(
            segment, template_en, "error", (f"error:{type(exc).__name__}",), times=times,
            called=called, seconds=seconds,
        )  # fmt: skip
    soft = tuple(sorted({h.rule for h in verdict.soft}))
    if not verdict.accepted:
        return _fallback(
            segment, template_en, "rejected", verdict.reasons, times=times, called=True,
            seconds=seconds, vlm_text=text, soft=soft,
        )  # fmt: skip
    return VlmCaptionResult(
        segment_id=segment.segment_id,
        status="accepted",
        reasons=(),
        caption_en=f"{template_en} {text}",
        caption_source=CaptionSource.vlm,
        vlm_text=text,
        keyframe_times_sec=times,
        called=True,
        seconds=seconds,
        soft_flags=soft,
    )


# ------------------------------------------------------------------------------------ batch
@dataclass(frozen=True, slots=True)
class VlmJob:
    """One segment of a batch; ``rendered=None`` = infer from the segment's video URI;
    ``controller_params`` = the episode's (scenario caption facts; ``None`` = legacy template)."""

    segment: SegmentDocument
    events: Sequence[TimedPhysicsEvent] = ()
    rendered: bool | None = None
    controller_params: Mapping[str, object] | None = None


@dataclass(slots=True)
class CaptionCounters:
    """Counts of a batch (``to_dict`` goes to the run manifest)."""

    segments: int = 0
    eligible: int = 0
    called: int = 0
    accepted: int = 0
    rejected: int = 0
    errors: int = 0
    skipped: dict[str, int] = field(default_factory=lambda: {})
    rejected_by_rule: dict[str, int] = field(default_factory=lambda: {})
    errors_by_reason: dict[str, int] = field(default_factory=lambda: {})
    caption_seconds: float = 0.0
    wall_seconds: float = 0.0

    def add(self, result: VlmCaptionResult) -> None:
        self.segments += 1
        if result.status == "skipped":
            for r in result.reasons:
                self.skipped[r] = self.skipped.get(r, 0) + 1
            return
        self.eligible += 1
        self.called += int(result.called)
        self.caption_seconds += result.seconds
        if result.status == "accepted":
            self.accepted += 1
        elif result.status == "rejected":
            self.rejected += 1
            for r in result.reasons:
                self.rejected_by_rule[r] = self.rejected_by_rule.get(r, 0) + 1
        else:
            self.errors += 1
            for r in result.reasons:
                self.errors_by_reason[r] = self.errors_by_reason.get(r, 0) + 1

    def to_dict(self) -> dict[str, object]:
        return {
            "segments": self.segments,
            "eligible": self.eligible,
            "called": self.called,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "errors": self.errors,
            "skipped": dict(sorted(self.skipped.items())),
            "rejected_by_rule": dict(sorted(self.rejected_by_rule.items())),
            "errors_by_reason": dict(sorted(self.errors_by_reason.items())),
            "caption_seconds": round(self.caption_seconds, 4),
            "wall_seconds": round(self.wall_seconds, 4),
        }


@dataclass(slots=True)
class BatchReport:
    results: list[VlmCaptionResult]
    counters: CaptionCounters


class _CachedMedia:
    """Keeps the last few streams so consecutive segments of one episode decode one timestamp
    array only once (a failed ``open_stream`` is not cached: it raises into the segment's
    isolation)."""

    def __init__(self, media: KeyframeMedia, size: int = 4) -> None:
        self._media = media
        self._size = size
        self._cache: OrderedDict[tuple[str, str], KeyframeStream | None] = OrderedDict()

    def open_stream(self, episode_id: str, camera: str) -> KeyframeStream | None:
        key = (episode_id, camera)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        stream = self._media.open_stream(episode_id, camera)
        self._cache[key] = stream
        while len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return stream


def caption_segments_with_vlm(
    jobs: Iterable[VlmJob],
    captioner: Captioner,
    media: KeyframeMedia,
    *,
    config: VlmCaptionerConfig | None = None,
    templates: CaptionTemplateConfig | None = None,
    on_result: Callable[[VlmJob, VlmCaptionResult], None] | None = None,
    keep_results: bool = True,
) -> BatchReport:
    """Run :func:`caption_segment_with_vlm` over ``jobs`` sequentially (one model, one process).

    Each segment is isolated: whatever happens inside one (including a bug in the post-check)
    becomes an ``error`` result with the template caption and the batch goes on. ``on_result`` is
    called per job (write the document / manifest there); ``keep_results=False`` drops the list
    for very large batches. Counters are returned either way.
    """
    cfg = config if config is not None else default_vlm_config()
    counters = CaptionCounters()
    results: list[VlmCaptionResult] = []
    cached = _CachedMedia(media)
    t_start = time.perf_counter()
    for job in jobs:
        try:
            result = caption_segment_with_vlm(
                job.segment,
                job.events,
                captioner,
                cached,
                rendered=job.rendered,
                config=cfg,
                templates=templates,
                controller_params=job.controller_params,
            )
        except Exception as exc:  # defensive: the per-segment function should not raise
            result = _fallback(
                job.segment,
                job.segment.auto_caption_en,
                "error",
                (f"internal:{type(exc).__name__}",),
            )
        counters.add(result)
        if on_result is not None:
            on_result(job, result)
        if keep_results:
            results.append(result)
    counters.wall_seconds = time.perf_counter() - t_start
    return BatchReport(results=results, counters=counters)
