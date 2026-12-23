"""Light pieces of the media evaluation (ADR-0023 D-11, task P7-D3a): configuration, the stored
keyframe and the route's decoder.

Deliberately free of ``duckdb``, ``tantivy``, ``torch`` and the catalog: the ``embed`` command loads
the image embedder in a process that must not hold an index, and imports only this module and
:mod:`robosearch.api.media_embed`. :mod:`robosearch.api.media_eval` re-exports every name.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from robosearch.providers._images import encode_png
from robosearch.schemas.er import canonical_json_bytes
from robosearch.search.media_query import FfmpegMediaDecoder, MediaConfig, MediaDecoder

if TYPE_CHECKING:
    from robosearch.pipeline.vlm_captioner import KeyframeMedia

__all__ = [
    "KeyframePng",
    "KeyframeSource",
    "LakeKeyframeSource",
    "MediaEvalConfig",
    "MediaEvalError",
    "default_decoder",
    "pick_frame_index",
]


class MediaEvalError(RuntimeError):
    """A usage or data problem of the media evaluation (the CLI prints it as one error line)."""


@dataclass(frozen=True, slots=True)
class MediaEvalConfig:
    """Everything the evaluation chooses itself (no configuration file: the media route's own
    limits and prompts come from ``configs/search/media_query.yaml``).

    ``frame_fraction`` is the position of the keyframe in the episode (0 first stored frame, 1 the
    last; 0.5 the middle). ``resolution`` is the stored frame size ``(width, height)`` that the
    options hash records; a frame of another size is skipped, never resized. ``top_k`` is the
    depth of the end-to-end hit (10).
    """

    seed: int = 7001
    tag: int = 13
    frame_fraction: float = 0.5
    camera: str = "third_person_cam"
    resolution: tuple[int, int] = (320, 240)
    top_k: int = 10
    min_stratum_n: int = 20

    def __post_init__(self) -> None:
        if not 0.0 <= self.frame_fraction <= 1.0:
            raise ValueError(f"frame_fraction must be in [0, 1], got {self.frame_fraction}")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")

    def keyframe_rule(self, media: MediaConfig) -> str:
        """The rule id of the options hash: it carries the fraction, the PNG route, the long side
        and a digest of the prompt texts, so another prompt or frame is another partition."""
        parse = media.parse
        material = {
            "system_instruction": parse.system_instruction,
            "prompt_image": parse.prompt_image,
            "camera_label": parse.camera_label,
        }
        digest = hashlib.sha256(canonical_json_bytes(material)).hexdigest()[:8]
        return (
            f"media-frame-v1:frac={self.frame_fraction:.2f}:png:"
            f"long-side={media.limits.long_side_px}:prompt={digest}"
        )


def pick_frame_index(timestamps_sec: NDArray[np.float64], fraction: float) -> int:
    """Index of the stored frame nearest to ``t0 + fraction * (t_last - t0)`` (ties: lowest).

    Time maps to a frame only through the persisted ``frame_timestamps_sec`` (invariant 2).
    """
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if ts.ndim != 1 or ts.size == 0 or not bool(np.isfinite(ts).all()):
        raise MediaEvalError("frame timestamps must be a non-empty finite vector")
    target = float(ts[0]) + fraction * float(ts[-1] - ts[0])
    return int(np.argmin(np.abs(ts - target)))


@dataclass(frozen=True, slots=True)
class KeyframePng:
    """One stored keyframe as PNG bytes, with the stored frame index and time it came from."""

    png: bytes
    frame_index: int
    t_sec: float
    width: int
    height: int


class KeyframeSource(Protocol):
    """Where the keyframe of an episode comes from (a seam; the default reads the lake)."""

    def keyframe(self, episode_id: str) -> KeyframePng | None:
        """``None`` when the episode has no rendered camera."""
        ...


class LakeKeyframeSource:
    """:class:`KeyframeSource` over a rendered lake: the stored video of one camera, decoded at the
    frame nearest to ``fraction`` of the episode (no renderer, no GL)."""

    def __init__(self, media: KeyframeMedia, *, camera: str, fraction: float) -> None:
        self._media = media
        self._camera = camera
        self._fraction = fraction

    def keyframe(self, episode_id: str) -> KeyframePng | None:
        stream = self._media.open_stream(episode_id, self._camera)
        if stream is None:
            return None
        ts = np.asarray(stream.timestamps_sec, dtype=np.float64)
        index = pick_frame_index(ts, self._fraction)
        frame = np.asarray(stream.read_frames([index]), dtype=np.uint8)[0]
        return KeyframePng(
            png=encode_png(frame),
            frame_index=index,
            t_sec=float(ts[index]),
            width=int(frame.shape[1]),
            height=int(frame.shape[0]),
        )


def default_decoder(cfg: MediaConfig) -> MediaDecoder:
    lim = cfg.limits
    return FfmpegMediaDecoder(
        timeout_sec=lim.decode_timeout_sec, max_side_px=lim.max_side_px, max_pixels=lim.max_pixels
    )
