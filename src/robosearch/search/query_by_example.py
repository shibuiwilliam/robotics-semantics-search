"""Query by example (L4; CLAUDE.md 3.2, 4.6 three-layer time-series search; ADR-0010).

An :class:`ExampleQuery` names what the user already has and wants more of:

* a stored **segment** (``segment_id``): the example's STORED vectors (text, wrist / third video
  when rendered, canonical / robot motion) become example-keyed query vectors, its parameters the
  ``param_only`` soft boosts and the ``param_targets``, and its own 50 Hz ``canonical_50hz`` slice
  (read from its Zarr with ``storage.zarr_store``, the reader the DTW module uses) the DTW query
  waveform, so the exact Subsequence DTW hook runs and ``ts_match`` is filled;
* a raw **waveform** ``(T, 16)`` of canonical channels at 50 Hz: embedded by the time-series
  embedder into ``motion_to_canonical`` and used for DTW;
* a video **clip** ``(N, H, W, 3)`` uint8: every frame is embedded by the image-text embedder and
  the unit rows are mean-pooled like indexing (``vectors.pool_unit_rows``) into
  ``example_video_to_video_wrist`` / ``_third`` (``camera``).

They combine: a waveform given WITH a segment overrides the segment's own slice for DTW and its
embedding overrides the stored ``motion_to_canonical``; a clip overrides the stored video vector of
its camera(s). A modality the example lacks (an unrendered segment, no robot embedding, no
embedder) simply skips its legs (the response's ``legs`` say why); nothing raises for it.

Validation (``ValueError``): exactly-shaped, finite, bounded inputs only. Length limits of a user
waveform are the ``query`` limits of ``dtw.yaml`` (``min_len_samples`` ... ``max_len_sec``); the
frame count and size of a clip come from ``query_by_example`` in ``profiles.yaml``. A SEGMENT's own
slice that is longer than the DTW limit is centre-cropped (noted in the response) and one shorter
than the minimum is not used for DTW (noted); neither fails the query.

The example's own segment is part of the result by default (``include_example``) so that "find
this again" is a meaningful self-match. NMS still applies (invariant 7): the example is dropped
only if a HIGHER-ranked kept segment of its episode overlaps it by IoU above the threshold. With a
DTW query cut from the example, same-episode neighbours whose padded window contains the query
reach the same distance (0) and the same matched interval; they rank by the reranker and, among
EXACTLY equal scores, by :func:`order_score_ties` (the segment that overlaps its own match most
first, then ``segment_id``), so the example itself comes first among its neighbours.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robosearch.schemas import (
    CandidatePayload,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    SegmentDocument,
)
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.raw import C_CANON
from robosearch.search._dtw.config import DtwConfig
from robosearch.search._orchestrator.config import ExampleConfig
from robosearch.search.postprocess import temporal_iou
from robosearch.storage.zarr_store import open_telemetry

__all__ = [
    "ExampleCamera",
    "ExampleLimits",
    "ExampleQuery",
    "WaveformReader",
    "check_limits",
    "order_score_ties",
    "prepare_segment_waveform",
    "read_segment_waveform",
]

ExampleCamera = Literal["wrist", "third", "both"]

_CAMERA_KEYS: Final[dict[str, tuple[QueryVectorKey, ...]]] = {
    "wrist": (QueryVectorKey.example_video_to_video_wrist,),
    "third": (QueryVectorKey.example_video_to_video_third,),
    "both": (
        QueryVectorKey.example_video_to_video_wrist,
        QueryVectorKey.example_video_to_video_third,
    ),
}
_MAX_TOP_K: Final[int] = 1000  # SearchRequest.top_k upper bound

WaveformReader = Callable[[SegmentDocument], NDArray[np.float32]]
"""``segment -> (n, 16)`` float32 rows of its ``canonical_50hz`` slice ``[start_sec, end_sec)``."""


@dataclass(frozen=True, slots=True)
class ExampleLimits:
    """Bounds of an example query (``profiles.yaml`` and the ``query`` limits of ``dtw.yaml``)."""

    max_frames: int
    max_clip_bytes: int
    min_waveform_samples: int
    max_waveform_samples: int

    @classmethod
    def from_configs(cls, example: ExampleConfig, dtw: DtwConfig) -> ExampleLimits:
        return cls(
            max_frames=example.max_frames,
            max_clip_bytes=int(example.max_clip_mb * 1024 * 1024),
            min_waveform_samples=dtw.query.min_len_samples,
            max_waveform_samples=dtw.max_query_samples,
        )


def _as_waveform(value: ArrayLike) -> NDArray[np.float32]:
    try:
        with np.errstate(over="ignore"):  # a float64 beyond the float32 range becomes inf: rejected
            wave = np.array(value, dtype=np.float32, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"waveform must be a numeric (T, {C_CANON}) array: {exc}") from exc
    if wave.ndim != 2 or wave.shape[0] == 0 or wave.shape[1] != C_CANON:
        raise ValueError(f"waveform must be (T, {C_CANON}) with T >= 1, got {wave.shape}")
    if not bool(np.isfinite(wave).all()):
        raise ValueError("waveform must be finite (no NaN / inf)")
    wave.setflags(write=False)
    return wave


def _check_clip(clip: object) -> NDArray[np.uint8]:
    """Runtime check (callers such as the API may pass anything)."""
    arr: NDArray[np.generic] | None = clip if isinstance(clip, np.ndarray) else None  # pyright: ignore[reportUnknownVariableType]
    if arr is None or arr.dtype != np.uint8:
        raise ValueError("clip must be a uint8 numpy array of shape (N, H, W, 3)")
    if arr.ndim != 4 or arr.shape[3] != 3 or min(arr.shape) < 1:
        raise ValueError(f"clip must be (N, H, W, 3) with N, H, W >= 1, got {arr.shape}")
    return arr.view(np.uint8)


@dataclass(frozen=True, slots=True, eq=False)
class ExampleQuery:
    """A typed query-by-example request (see the module docstring).

    ``profile`` defaults (``None``) to ``query_by_example.default_profile`` of ``profiles.yaml``
    (``sensor_anomaly_debug``) for a segment or waveform example and to ``visual_profile`` for a
    clip alone. ``include_example=None`` takes the configured default (``True``).
    ``use_segment_waveform=False`` keeps the segment vector-only (no DTW), which is what
    ``similar_to_segment`` does. ``camera`` selects the video key(s) a ``clip`` fills. ``filters``
    are hard filters; ``top_k`` defaults to the profile's. ``rrf_weights`` (``None``: the
    ``query_by_example.rrf_weights`` of ``profiles.yaml``; ``{}``: the profile's own weights only)
    override the per-channel RRF multipliers of the profile for this query. ``candidate_filter``
    (``segment_id -> keep``) drops fused hits right after RRF fusion, before hydration (see
    ``SearchOrchestrator.search``); it must be thread-safe and exceptions propagate.
    """

    segment_id: str | None = None
    waveform: NDArray[np.float32] | None = None
    clip: NDArray[np.uint8] | None = None
    camera: ExampleCamera = "wrist"
    profile: RankingProfile | None = None
    top_k: int | None = None
    filters: tuple[RangeFilter, ...] = ()
    include_example: bool | None = None
    use_segment_waveform: bool = True
    query_id: str | None = None
    rrf_weights: Mapping[RecallChannel, float] | None = None
    candidate_filter: Callable[[str], bool] | None = None

    def __post_init__(self) -> None:
        segment_id = self.segment_id
        if segment_id is not None:
            segment_id = segment_id.strip()
            if not segment_id:
                raise ValueError("segment_id must be non-empty")
            object.__setattr__(self, "segment_id", segment_id)
        if self.waveform is not None:
            object.__setattr__(self, "waveform", _as_waveform(self.waveform))
        if self.clip is not None:
            object.__setattr__(self, "clip", _check_clip(self.clip))
        if self.segment_id is None and self.waveform is None and self.clip is None:
            raise ValueError("an example query needs a segment_id, a waveform or a clip")
        if self.camera not in _CAMERA_KEYS:
            raise ValueError(f"camera must be one of {sorted(_CAMERA_KEYS)}, got {self.camera!r}")
        if self.top_k is not None and not 1 <= self.top_k <= _MAX_TOP_K:
            raise ValueError(f"top_k must be in [1, {_MAX_TOP_K}], got {self.top_k}")
        if self.profile is not None:
            object.__setattr__(self, "profile", RankingProfile(self.profile))
        if self.rrf_weights is not None:
            weights = {RecallChannel(c): float(w) for c, w in self.rrf_weights.items()}
            if any(not (math.isfinite(w) and w > 0.0) for w in weights.values()):
                raise ValueError("rrf_weights must be finite and > 0")
            object.__setattr__(self, "rrf_weights", weights)

    @property
    def clip_keys(self) -> tuple[QueryVectorKey, ...]:
        """The ``example_video_to_video_*`` keys a clip of this query fills."""
        return _CAMERA_KEYS[self.camera] if self.clip is not None else ()


def check_limits(query: ExampleQuery, limits: ExampleLimits) -> None:
    """Config-dependent validation (``ValueError``): clip frames / bytes, user waveform length."""
    clip = query.clip
    if clip is not None:
        if clip.shape[0] > limits.max_frames:
            raise ValueError(f"clip has {clip.shape[0]} frames, the limit is {limits.max_frames}")
        if clip.nbytes > limits.max_clip_bytes:
            raise ValueError(
                f"clip is {clip.nbytes / 2**20:.1f} MiB, the limit is "
                f"{limits.max_clip_bytes / 2**20:.0f} MiB"
            )
    wave = query.waveform
    if wave is not None and not (
        limits.min_waveform_samples <= wave.shape[0] <= limits.max_waveform_samples
    ):
        raise ValueError(
            f"waveform has {wave.shape[0]} samples (50 Hz); it must have between "
            f"{limits.min_waveform_samples} and {limits.max_waveform_samples} "
            f"(dtw.yaml query limits)"
        )


# ----------------------------------------------------------------------------- segment slice
def read_segment_waveform(segment: SegmentDocument) -> NDArray[np.float32]:
    """The ``canonical_50hz`` rows of ``segment`` (labels in ``[start_sec, end_sec)``), ``(n, 16)``.

    The reader of the DTW module (``open_telemetry`` / ``read_window_50hz``), opened and closed
    here (invariant 10); the candidate window the DTW hook later searches for this very segment
    contains these samples, which is why the example matches itself exactly.
    """
    with open_telemetry(str(segment.uris.zarr_uri)) as reader:
        window = reader.read_window_50hz(segment.start_sec, segment.end_sec)
    return np.array(window.arrays["canonical_50hz"], dtype=np.float32, copy=True)


def prepare_segment_waveform(
    rows: NDArray[np.float32], limits: ExampleLimits
) -> tuple[NDArray[np.float32] | None, str | None]:
    """Fit a segment's own slice to the DTW query limits: ``(waveform | None, note | None)``.

    Too short -> ``None`` (vectors only); too long -> the central ``max_waveform_samples`` rows;
    non-finite -> ``None``. The note says what happened.
    """
    n = int(rows.shape[0])
    if rows.ndim != 2 or rows.shape[1] != C_CANON or n == 0:
        return None, "example waveform not used: the segment has no canonical_50hz samples"
    if not bool(np.isfinite(rows).all()):
        return None, "example waveform not used: the segment slice is not finite"
    if n < limits.min_waveform_samples:
        return None, (
            f"example waveform not used: the segment slice has {n} samples "
            f"(< {limits.min_waveform_samples})"
        )
    if n > limits.max_waveform_samples:
        lo = (n - limits.max_waveform_samples) // 2
        cut = rows[lo : lo + limits.max_waveform_samples]
        return np.array(cut, dtype=np.float32, copy=True), (
            f"example waveform cropped to its central {limits.max_waveform_samples} of {n} samples"
        )
    return np.array(rows, dtype=np.float32, copy=True), None


# ----------------------------------------------------------------------------- tie order
def order_score_ties(
    ordered: Sequence[CandidatePayload], scores: dict[str, float]
) -> list[CandidatePayload]:
    """Reorder runs of EXACTLY equal scores: best self-overlap with the DTW match first.

    ``ordered`` is the reranker's output (best first). Within a run of candidates with the very
    same score, same-episode segments that overlap the query's source share one matched interval;
    the segment whose own interval has the highest IoU with its matched interval (then the
    smaller ``segment_id``) goes first. Candidates without a ``ts_match`` count as IoU 0. Distinct
    scores are never touched, so the reranker keeps full authority; the logged
    ``rank_pre_postprocess`` is the reranker's order, this only feeds NMS / MMR / top-K.
    """
    out: list[CandidatePayload] = []
    i = 0
    n = len(ordered)
    while i < n:
        j = i + 1
        while j < n and scores[ordered[j].segment_id] == scores[ordered[i].segment_id]:
            j += 1
        run = list(ordered[i:j])
        if len(run) > 1:
            run.sort(key=lambda c: (-_self_overlap(c), c.segment_id))
        out.extend(run)
        i = j
    return out


def _self_overlap(cand: CandidatePayload) -> float:
    match = cand.ts_match
    if match is None:
        return 0.0
    seg = cand.segment
    if not (math.isfinite(match.match_start_sec) and math.isfinite(match.match_end_sec)):
        return 0.0
    return temporal_iou(seg.start_sec, seg.end_sec, match.match_start_sec, match.match_end_sec)
