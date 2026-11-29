"""Embedding stage: text, pooled video and time-series vectors per segment (CLAUDE.md 4.4 item 4).

L3 (``pipeline``): every model call goes through a provider Protocol (invariant 11); the stage
never imports a model library. Output vectors are L2-normalised in float64 and cast to
``float16`` (CLAUDE.md 4.1 Vectors); dims, ``model@revision`` come from the providers' ``info``
(``configs/providers.yaml``), never from constants here. :func:`check_dims` and
:func:`vector_specs_from_providers` tie the stage to the ``IndexManifest`` (invariant 12).

Three stages, one facade (:class:`EmbeddingStage`), one result per segment
(:class:`EmbeddingBundle`):

``text_emb`` (:class:`TextEmbedStage`)
    ``embed_texts(role="document")`` over ``text.template`` of ``embedders.yaml`` (default
    ``"task: {task_type}; robot: {robot_model}; {auto_caption_en}"``, whitespace-collapsed).
    **Decision:** only the canonical English caption is embedded, never ``auto_caption_ja``
    (ADR-0003: Japanese queries reach English documents through the multilingual encoder, the
    glossary and the lexical ``auto_caption_ja`` field; a mixed-language document dilutes the
    vector). A blank caption yields a ZERO row (never NaN) and a reason. Identical texts of one
    call are embedded once.

``video_emb_wrist`` / ``video_emb_third_person`` (:class:`VideoEmbedStage`)
    Rendered segments only (no persisted video for the camera -> ``None``, no reason: the
    presence flag ``has_video_emb`` is 0). Keyframes are the PERSISTED frames nearest to the
    window fractions (``centre``: 0.5; ``mean4``: 12.5/37.5/62.5/87.5 %), located by their
    persisted ``frame_timestamps_sec`` (invariant 2) and decoded through ``storage.video_io``;
    needed frames of an episode are decoded in few contiguous runs and embedded once per unique
    frame (``mean4`` windows of a 0.5 s stride share most frames). The pooled vector is the mean
    of the per-frame unit vectors, re-normalised. A missing/corrupt video, a window without a
    persisted frame, or all-degenerate frames (zero rows) yield ``None`` plus a reason; they never
    raise.

``motion_sensor_emb_canonical`` / ``motion_sensor_emb_robot`` (:class:`MotionEmbedStage`)
    The segment's ``canonical_50hz`` rows (``(n, 16)`` at 50 Hz) are cut/padded to the
    ``TSEmbedderSpec`` window ``(window_len, C)`` by :func:`pipeline._embed.windows.
    to_model_windows` (2 s = 100 rows used as is; shorter: edge padding; one extra row: centre
    crop; 6 s: ``strided_mean`` over half-overlapping windows or ``centre_crop``). A window with
    NaN/inf, an empty window or an unreadable store gives a ZERO row and a reason (the canonical
    vector is always present); a constant window (provider zero row) gives a zero row and
    ``degenerate_window``. The robot-space vector exists only when ``motion.robot_embedding`` is
    enabled, a robot-space ``TSEmbedder`` was injected and the segment's ``robot_model`` is
    listed; otherwise ``None``.

Determinism: with deterministic providers the output is bit-identical across runs; batch size
only changes how rows are grouped, so results agree to float16 tolerance (exactly on the mock).
Stages are pure functions of their inputs and sources, hence idempotent: the indexer decides
what to skip.

Reasons (:class:`EmbedReason`) carry a field, a short code and the exception CLASS name only
(never messages or paths, invariant 14).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Final, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from robosearch.pipeline._embed.config import (
    DEFAULT_EMBEDDERS_CONFIG_PATH,
    EmbeddersConfig,
    MotionConfig,
    TextConfig,
    VideoConfig,
    load_embedders_config,
)
from robosearch.pipeline._embed.integrity import (
    check_dims,
    embedding_options_digest,
    vector_specs_from_providers,
)
from robosearch.pipeline._embed.keyframes import plan_runs, select_keyframe_indices
from robosearch.pipeline._embed.sources import (
    CameraStream,
    CanonicalSource,
    LakeCanonicalSource,
    LakeMediaSource,
    MediaSource,
    MediaUnavailableError,
)
from robosearch.pipeline._embed.windows import to_model_windows
from robosearch.providers.base import ImageTextEmbedder, ProviderInfo, TextEmbedder, TSEmbedder
from robosearch.schemas.index import VectorFieldManifest
from robosearch.schemas.segment import SegmentDocument, SegmentVectors
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoError

__all__ = [
    "CANONICAL_SAMPLE_RATE_HZ",
    "DEFAULT_EMBEDDERS_CONFIG_PATH",
    "EmbedReason",
    "EmbeddersConfig",
    "EmbeddingBundle",
    "EmbeddingError",
    "EmbeddingStage",
    "MotionEmbedStage",
    "SegmentInput",
    "TextEmbedStage",
    "VectorResult",
    "VideoEmbedStage",
    "check_dims",
    "embedding_options_digest",
    "load_embedders_config",
    "vector_specs_from_providers",
]

F16 = NDArray[np.float16]
F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

CANONICAL_SAMPLE_RATE_HZ: Final[float] = 50.0
"""Rate of ``canonical_50hz``; another encoder rate would need resampling (unsupported)."""

_TEXT: Final = "text_emb"
_MOTION: Final = "motion_sensor_emb_canonical"
_MOTION_ROBOT: Final = "motion_sensor_emb_robot"
_VIDEO_FIELDS: Final = ("video_emb_wrist", "video_emb_third_person")
_MEDIA_ERRORS: Final = (VideoError, FileNotFoundError, IndexError, ValueError, OSError, KeyError)
_STORE_ERRORS: Final = (FileNotFoundError, KeyError, ValueError, OSError)


class EmbeddingError(RuntimeError):
    """A provider broke its output contract (wrong shape/dims or non-finite values)."""


# ----------------------------------------------------------------------------- data types
@dataclass(frozen=True, slots=True)
class SegmentInput:
    """What the embedders need to know about one segment (no vectors, no stats).

    ``start_sec``/``end_sec`` are on the stored ``time`` axis (seconds from episode start);
    ``auto_caption_en`` is the canonical English caption (template or VLM).
    """

    segment_id: str
    episode_id: str
    start_sec: float
    end_sec: float
    robot_model: str
    task_type: str
    auto_caption_en: str
    phase_label: str | None = None
    segment_type: str = "sliding_2s"

    @classmethod
    def from_document(cls, doc: SegmentDocument) -> SegmentInput:
        return cls(
            segment_id=doc.segment_id,
            episode_id=doc.episode_id,
            start_sec=doc.start_sec,
            end_sec=doc.end_sec,
            robot_model=doc.params.robot_model,
            task_type=doc.params.task_type,
            auto_caption_en=doc.auto_caption_en,
            phase_label=None if doc.phase_label is None else doc.phase_label.value,
            segment_type=doc.segment_type.value,
        )


@dataclass(frozen=True, slots=True)
class EmbedReason:
    """Why a vector is missing or degenerate: ``field``, short ``code``, exception class name."""

    field: str
    code: str
    detail: str = ""


@dataclass(frozen=True, slots=True, eq=False)
class VectorResult:
    """One vector of one segment: float16 ``(D,)`` or ``None``, plus the reasons for degradation."""

    vector: F16 | None
    reasons: tuple[EmbedReason, ...] = ()


@dataclass(frozen=True, slots=True, eq=False)
class EmbeddingBundle:
    """All vectors of one segment (float16, read-only) and the recorded reasons.

    ``text`` and ``motion_canonical`` are always present (zero rows when degenerate, with a
    reason); the other three are ``None`` when the modality is absent.
    """

    segment_id: str
    text: F16
    motion_canonical: F16
    video_wrist: F16 | None = None
    video_third: F16 | None = None
    motion_robot: F16 | None = None
    reasons: tuple[EmbedReason, ...] = field(default=())

    def vectors(self) -> dict[str, F16]:
        """Present vectors by ``SegmentVectors`` field name."""
        pairs: tuple[tuple[str, F16 | None], ...] = (
            (_TEXT, self.text),
            ("video_emb_wrist", self.video_wrist),
            ("video_emb_third_person", self.video_third),
            (_MOTION, self.motion_canonical),
            (_MOTION_ROBOT, self.motion_robot),
        )
        return {name: vec for name, vec in pairs if vec is not None}

    def to_segment_vectors(self) -> SegmentVectors:
        """The ``SegmentVectors`` of the document (float16 values are exact in Python floats)."""

        def as_list(vec: F16 | None) -> list[float] | None:
            return None if vec is None else [float(x) for x in vec.astype(np.float64)]

        text = as_list(self.text)
        motion = as_list(self.motion_canonical)
        assert text is not None and motion is not None
        return SegmentVectors(
            text_emb=text,
            video_emb_wrist=as_list(self.video_wrist),
            video_emb_third_person=as_list(self.video_third),
            motion_sensor_emb_canonical=motion,
            motion_sensor_emb_robot=as_list(self.motion_robot),
        )


class _Fail(Protocol):
    """The ``fail(pos, code, detail)`` callback of :meth:`VideoEmbedStage._embed_group`."""

    def __call__(self, pos: int, code: str, detail: str = "") -> None: ...


class _Closable(Protocol):
    def close(self) -> None: ...


# ----------------------------------------------------------------------------- numeric helpers
def _unit_f64(rows: NDArray[np.floating]) -> F64:
    """Rows as float64 L2-normalised; zero (or sub-1e-12) rows become exact zero rows."""
    x = np.asarray(rows, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    ok = norms > 1e-12
    return np.where(ok, x / np.where(ok, norms, 1.0), 0.0)


def _to_f16(row: NDArray[np.floating], what: str) -> F16:
    """Cast one unit/zero row to a read-only float16 vector; non-finite is a contract breach."""
    out = np.asarray(row, dtype=np.float64).astype(np.float16)
    if not bool(np.isfinite(out).all()):
        raise EmbeddingError(f"{what}: non-finite values after float16 cast")
    out.setflags(write=False)
    return out


def _checked(arr: NDArray[np.floating], n: int, info: ProviderInfo, what: str) -> F64:
    """Validate a provider output ``(n, dims)`` finite and return it as float64."""
    if arr.ndim != 2 or arr.shape[0] != n:
        raise EmbeddingError(f"{what}: expected {n} rows, got shape {tuple(arr.shape)}")
    if info.dims is not None and arr.shape[1] != info.dims:
        raise EmbeddingError(
            f"{what}: provider returned {arr.shape[1]} dims, config says {info.dims}"
        )
    out = np.asarray(arr, dtype=np.float64)
    if not bool(np.isfinite(out).all()):
        raise EmbeddingError(f"{what}: provider returned non-finite values")
    return out


def _require_dims(info: ProviderInfo, what: str) -> int:
    if info.dims is None:
        raise ValueError(f"{what}: provider reports no dims (dims come from the provider config)")
    return info.dims


def _pool(rows: F64) -> F64 | None:
    """Mean of the NON-zero unit rows, re-normalised; ``None`` if every row is zero."""
    nonzero = np.linalg.norm(rows, axis=1) > 0.0
    if not bool(nonzero.any()):
        return None
    return _unit_f64(rows[nonzero].mean(axis=0, keepdims=True))[0]


# ----------------------------------------------------------------------------- text
class TextEmbedStage:
    """``text_emb``: composed English caption + task metadata through a :class:`TextEmbedder`."""

    def __init__(self, provider: TextEmbedder, config: TextConfig | None = None) -> None:
        self._provider = provider
        self._config = config if config is not None else TextConfig()
        self._dims = _require_dims(provider.info, "text_embed")

    @property
    def info(self) -> ProviderInfo:
        return self._provider.info

    def compose(self, segment: SegmentInput) -> str:
        """The document text: the template filled and whitespace-collapsed."""
        text = self._config.template.format(
            task_type=segment.task_type,
            robot_model=segment.robot_model,
            auto_caption_en=segment.auto_caption_en,
            phase_label=segment.phase_label or "none",
            segment_type=segment.segment_type,
        )
        return " ".join(text.split())

    def embed(self, segments: Sequence[SegmentInput]) -> dict[str, list[VectorResult]]:
        """``{"text_emb": [VectorResult, ...]}`` in input order."""
        zero = _to_f16(np.zeros(self._dims), "text_emb zero row")
        results: list[VectorResult | None] = [None] * len(segments)
        slot_of: dict[str, list[int]] = {}
        for i, seg in enumerate(segments):
            if not seg.auto_caption_en.strip():
                results[i] = VectorResult(zero, (EmbedReason(_TEXT, "empty_caption"),))
                continue
            slot_of.setdefault(self.compose(seg), []).append(i)
        texts = list(slot_of)
        size = self._config.batch_size
        for a in range(0, len(texts), size):
            chunk = texts[a : a + size]
            rows = _checked(
                self._provider.embed_texts(chunk, role="document"),
                len(chunk),
                self.info,
                "text_embed",
            )
            unit = _unit_f64(rows)
            for text, row in zip(chunk, unit, strict=True):
                vec = _to_f16(row, "text_emb")
                reasons = () if bool(np.any(row)) else (EmbedReason(_TEXT, "degenerate_text"),)
                for i in slot_of[text]:
                    results[i] = VectorResult(vec, reasons)
        return {_TEXT: [r for r in results if r is not None]}


# ----------------------------------------------------------------------------- video
class VideoEmbedStage:
    """Per-segment pooled keyframe vectors for both cameras (rendered segments only)."""

    def __init__(
        self,
        provider: ImageTextEmbedder,
        media: MediaSource,
        config: VideoConfig | None = None,
    ) -> None:
        self._provider = provider
        self._media = media
        self._config = config if config is not None else VideoConfig()
        _require_dims(provider.info, "video_embed")

    @property
    def info(self) -> ProviderInfo:
        return self._provider.info

    @property
    def fields(self) -> tuple[str, ...]:
        """Vector fields this stage produces (configured cameras)."""
        return tuple(f for f in _VIDEO_FIELDS if f in self._config.cameras)

    def embed(self, segments: Sequence[SegmentInput]) -> dict[str, list[VectorResult]]:
        """``{field: [VectorResult, ...]}`` for every configured video field, in input order."""
        out: dict[str, list[VectorResult]] = {
            f: [VectorResult(None)] * len(segments) for f in self.fields
        }
        by_episode: dict[str, list[int]] = {}
        for i, seg in enumerate(segments):
            by_episode.setdefault(seg.episode_id, []).append(i)
        for fld in self.fields:
            camera = self._config.cameras[fld]
            for episode_id, positions in by_episode.items():
                self._embed_group(fld, camera, episode_id, positions, segments, out[fld])
        return out

    def _embed_group(
        self,
        fld: str,
        camera: str,
        episode_id: str,
        positions: list[int],
        segments: Sequence[SegmentInput],
        out: list[VectorResult],
    ) -> None:
        def fail(pos: int, code: str, detail: str = "") -> None:
            out[pos] = VectorResult(None, (EmbedReason(fld, code, detail),))

        try:
            stream = self._media.open_stream(episode_id, camera)
        except (MediaUnavailableError, *_MEDIA_ERRORS) as exc:
            for pos in positions:
                fail(pos, "media_unavailable", type(exc).__name__)
            return
        if stream is None:
            return  # not rendered: expected, no reason
        needed = self._select(stream, positions, segments, fail)
        if not needed:
            return
        frames, failed = self._decode(
            stream, sorted({int(k) for ks in needed.values() for k in ks})
        )
        embs = self._embed_frames(frames)
        for pos, keys in needed.items():
            bad = [k for k in keys if k in failed]
            if bad:
                fail(pos, "decode_failed", failed[bad[0]])
                continue
            pooled = _pool(np.stack([embs[int(k)] for k in keys]))
            if pooled is None:
                fail(pos, "degenerate_frames")
            else:
                out[pos] = VectorResult(_to_f16(pooled, fld))

    def _select(
        self,
        stream: CameraStream,
        positions: list[int],
        segments: Sequence[SegmentInput],
        fail: _Fail,
    ) -> dict[int, NDArray[np.int64]]:
        needed: dict[int, NDArray[np.int64]] = {}
        fractions = self._config.active_fractions
        try:
            ts = np.asarray(stream.timestamps_sec, dtype=np.float64)
        except _MEDIA_ERRORS as exc:
            for pos in positions:
                fail(pos, "media_unavailable", type(exc).__name__)
            return needed
        for pos in positions:
            seg = segments[pos]
            try:
                sel = select_keyframe_indices(ts, seg.start_sec, seg.end_sec, fractions)
            except ValueError as exc:
                fail(pos, "bad_timestamps", type(exc).__name__)
                continue
            if sel.size == 0:
                fail(pos, "no_frame_in_window")
            else:
                needed[pos] = sel
        return needed

    def _decode(
        self, stream: CameraStream, indices: list[int]
    ) -> tuple[dict[int, U8], dict[int, str]]:
        """Decode the needed frames run by run; failed runs map their frames to a reason."""
        frames: dict[int, U8] = {}
        failed: dict[int, str] = {}
        wanted = set(indices)
        dec = self._config.decode
        for start, stop in plan_runs(
            indices, max_run_frames=dec.max_run_frames, merge_gap_frames=dec.merge_gap_frames
        ):
            try:
                block = stream.read_frames(start, stop)
                if block.shape[0] != stop - start:
                    raise VideoError("short read")
            except _MEDIA_ERRORS as exc:
                for k in indices:
                    if start <= k < stop:
                        failed[k] = type(exc).__name__
                continue
            for k in range(start, stop):
                if k in wanted:
                    frames[k] = np.ascontiguousarray(block[k - start])
        return frames, failed

    def _embed_frames(self, frames: dict[int, U8]) -> dict[int, F64]:
        keys = sorted(frames)
        embs: dict[int, F64] = {}
        size = self._config.batch_size
        for a in range(0, len(keys), size):
            chunk = keys[a : a + size]
            rows = _checked(
                self._provider.embed_images([frames[k] for k in chunk]),
                len(chunk),
                self.info,
                "video_embed",
            )
            for k, row in zip(chunk, _unit_f64(rows), strict=True):
                embs[k] = row
        frames.clear()
        return embs


# ----------------------------------------------------------------------------- motion
class MotionEmbedStage:
    """Canonical-window vectors through a :class:`TSEmbedder` (plus an optional robot space)."""

    def __init__(
        self,
        provider: TSEmbedder,
        source: CanonicalSource,
        config: MotionConfig | None = None,
        *,
        robot_provider: TSEmbedder | None = None,
    ) -> None:
        self._provider = provider
        self._source = source
        self._config = config if config is not None else MotionConfig()
        self._dims = _require_dims(provider.info, "ts_embed")
        spec = provider.spec
        if abs(spec.sample_rate_hz - CANONICAL_SAMPLE_RATE_HZ) > 1e-9:
            raise ValueError(
                f"ts_embed expects {spec.sample_rate_hz} Hz windows; the lake stores "
                f"{CANONICAL_SAMPLE_RATE_HZ} Hz canonical_50hz and the stage does not resample"
            )
        robot_cfg = self._config.robot_embedding
        if robot_cfg.enabled and robot_provider is None:
            raise ValueError("motion.robot_embedding.enabled needs a robot_provider")
        if robot_provider is not None and not robot_cfg.enabled:
            raise ValueError("robot_provider given but motion.robot_embedding.enabled is false")
        if robot_provider is not None:
            _require_dims(robot_provider.info, "ts_embed (robot)")
            if robot_provider.spec != spec:
                raise ValueError("robot_provider must use the same TSEmbedderSpec as ts_embed")
        self._robot_provider = robot_provider

    @property
    def info(self) -> ProviderInfo:
        return self._provider.info

    @property
    def robot_info(self) -> ProviderInfo | None:
        return None if self._robot_provider is None else self._robot_provider.info

    def embed(self, segments: Sequence[SegmentInput]) -> dict[str, list[VectorResult]]:
        """``{"motion_sensor_emb_canonical": [...], "motion_sensor_emb_robot": [...]}``."""
        spec = self._provider.spec
        cfg = self._config
        n = len(segments)
        zero = _to_f16(np.zeros(self._dims), "motion zero row")
        canon: list[VectorResult | None] = [None] * n
        robot: list[VectorResult] = [VectorResult(None)] * n
        windows: list[NDArray[np.float32]] = []
        owner: list[int] = []  # segment position of each stacked window
        for i, seg in enumerate(segments):
            try:
                rows = self._source.read_window(seg.episode_id, seg.start_sec, seg.end_sec)
            except _STORE_ERRORS as exc:
                canon[i] = VectorResult(
                    zero, (EmbedReason(_MOTION, "canonical_unavailable", type(exc).__name__),)
                )
                continue
            if rows.ndim != 2 or rows.shape[1] != spec.channels:
                raise EmbeddingError(
                    f"canonical window of {seg.segment_id} has shape {tuple(rows.shape)}, "
                    f"expected (n, {spec.channels})"
                )
            wins, reason = to_model_windows(
                np.asarray(rows, dtype=np.float32),
                spec.window_len,
                long_window=cfg.long_window,
                length_tolerance_samples=cfg.length_tolerance_samples,
            )
            if reason is not None:
                canon[i] = VectorResult(zero, (EmbedReason(_MOTION, reason),))
                continue
            windows.extend(wins)
            owner.extend([i] * wins.shape[0])
        if windows:
            stacked = np.stack(windows)  # shape: (W, window_len, C)
            pooled = self._embed_pooled(self._provider, stacked, owner, n, "ts_embed")
            for i, row in pooled.items():
                if row is None:
                    canon[i] = VectorResult(zero, (EmbedReason(_MOTION, "degenerate_window"),))
                else:
                    canon[i] = VectorResult(_to_f16(row, _MOTION))
            if self._robot_provider is not None:
                self._embed_robot(stacked, owner, segments, robot)
        return {_MOTION: [r for r in canon if r is not None], _MOTION_ROBOT: robot}

    def _embed_robot(
        self,
        stacked: NDArray[np.float32],
        owner: list[int],
        segments: Sequence[SegmentInput],
        robot: list[VectorResult],
    ) -> None:
        assert self._robot_provider is not None
        listed = set(self._config.robot_embedding.robot_models)
        keep = [w for w, i in enumerate(owner) if segments[i].robot_model in listed]
        if not keep:
            return
        sub_owner = [owner[w] for w in keep]
        pooled = self._embed_pooled(
            self._robot_provider, stacked[keep], sub_owner, len(segments), "ts_embed (robot)"
        )
        for i, row in pooled.items():
            if row is None:
                robot[i] = VectorResult(None, (EmbedReason(_MOTION_ROBOT, "degenerate_window"),))
            else:
                robot[i] = VectorResult(_to_f16(row, _MOTION_ROBOT))

    def _embed_pooled(
        self,
        provider: TSEmbedder,
        stacked: NDArray[np.float32],
        owner: list[int],
        n_segments: int,
        what: str,
    ) -> dict[int, F64 | None]:
        """Embed the stacked windows in batches and pool the rows of each owning segment."""
        size = self._config.batch_size
        rows: list[F64] = []
        for a in range(0, stacked.shape[0], size):
            chunk = stacked[a : a + size]
            rows.append(
                _unit_f64(
                    _checked(provider.embed_windows(chunk), chunk.shape[0], provider.info, what)
                )
            )
        unit = np.concatenate(rows, axis=0)
        owner_arr = np.asarray(owner, dtype=np.int64)
        out: dict[int, F64 | None] = {}
        for i in range(n_segments):
            sel = np.flatnonzero(owner_arr == i)
            if sel.size:
                out[i] = _pool(unit[sel])
        return out


# ----------------------------------------------------------------------------- facade
class EmbeddingStage:
    """Runs the text, motion and (optional) video stages and assembles :class:`EmbeddingBundle`.

    ``text`` and ``motion`` are mandatory (the ``SegmentDocument`` requires ``text_emb`` and
    ``motion_sensor_emb_canonical``); ``video`` is optional (``configs/pipeline/embedders.yaml``
    ``video.enabled``). Stages run one after another, never concurrently (CLAUDE.md 2.1), so one
    model is hot at a time.
    """

    def __init__(
        self,
        text: TextEmbedStage,
        motion: MotionEmbedStage,
        video: VideoEmbedStage | None = None,
        *,
        closers: Sequence[_Closable] = (),
    ) -> None:
        self._text = text
        self._motion = motion
        self._video = video
        self._closers = tuple(closers)

    @classmethod
    def from_providers(
        cls,
        *,
        text_embedder: TextEmbedder,
        ts_embedder: TSEmbedder,
        image_embedder: ImageTextEmbedder | None,
        lake: LakePaths,
        config: EmbeddersConfig | None = None,
        robot_ts_embedder: TSEmbedder | None = None,
    ) -> EmbeddingStage:
        """Wire the lake-backed sources; ``image_embedder=None`` or ``video.enabled: false``
        disables video. The caller owns (and closes) the providers; call :meth:`close` here to
        release the telemetry handles."""
        cfg = config if config is not None else load_embedders_config()
        canonical = LakeCanonicalSource(lake)
        video = (
            VideoEmbedStage(image_embedder, LakeMediaSource(lake, fps=cfg.video.fps), cfg.video)
            if image_embedder is not None and cfg.video.enabled
            else None
        )
        return cls(
            TextEmbedStage(text_embedder, cfg.text),
            MotionEmbedStage(ts_embedder, canonical, cfg.motion, robot_provider=robot_ts_embedder),
            video,
            closers=(canonical,),
        )

    def provider_infos(self) -> dict[str, ProviderInfo]:
        """``SegmentVectors`` field -> provider info of every vector this stage can produce."""
        infos: dict[str, ProviderInfo] = {_TEXT: self._text.info, _MOTION: self._motion.info}
        if self._video is not None:
            for fld in self._video.fields:
                infos[fld] = self._video.info
        if self._motion.robot_info is not None:
            infos[_MOTION_ROBOT] = self._motion.robot_info
        return infos

    def vector_specs(self) -> tuple[VectorFieldManifest, ...]:
        """The manifest vector specs the indexer writes for this stage's providers."""
        return vector_specs_from_providers(self.provider_infos())

    def embed(self, segments: Sequence[SegmentInput]) -> list[EmbeddingBundle]:
        """One :class:`EmbeddingBundle` per segment, in input order."""
        if not segments:
            return []
        text = self._text.embed(segments)[_TEXT]
        motion = self._motion.embed(segments)
        video = self._video.embed(segments) if self._video is not None else {}
        bundles: list[EmbeddingBundle] = []
        for i, seg in enumerate(segments):
            parts: list[VectorResult] = [text[i], motion[_MOTION][i], motion[_MOTION_ROBOT][i]]
            wrist = video.get("video_emb_wrist", [])
            third = video.get("video_emb_third_person", [])
            parts.extend(r[i] for r in (wrist, third) if r)
            text_vec, motion_vec = text[i].vector, motion[_MOTION][i].vector
            assert text_vec is not None and motion_vec is not None
            bundles.append(
                EmbeddingBundle(
                    segment_id=seg.segment_id,
                    text=text_vec,
                    motion_canonical=motion_vec,
                    video_wrist=wrist[i].vector if wrist else None,
                    video_third=third[i].vector if third else None,
                    motion_robot=motion[_MOTION_ROBOT][i].vector,
                    reasons=tuple(r for part in parts for r in part.reasons),
                )
            )
        return bundles

    def close(self) -> None:
        """Release the stage-owned sources (providers are the caller's)."""
        for closer in self._closers:
            closer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
