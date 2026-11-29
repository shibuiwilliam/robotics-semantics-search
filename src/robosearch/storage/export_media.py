"""Videos of an export: keep H.264, copy whole episodes, re-encode segment windows.

L2 (``storage``). Choice (declared in every export manifest):

* An item that covers ALL frames of a stored video gets a byte copy of the lake mp4: no decode,
  no second lossy generation, the exact stored pixels.
* A shorter window is decoded (``video_io.read_video_window``, frames chosen by their persisted
  timestamps) and encoded again with the project's encoder settings (``video_io.X264_ARGS``:
  libx264, crf 20, yuv420p, GOP 15, faststart). A stream copy could only cut at keyframes, so the
  clip would not match its rows. This is one extra lossy H.264 generation.

Every produced file is probed: the codec must be ``h264`` and the frame count must equal the number
of frame rows exported with it.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.export_source import CameraSource, source_errors
from robosearch.storage.export_types import ExportError, ExportErrorKind
from robosearch.storage.video_io import VideoWriter, find_ffmpeg, read_video_window

__all__ = [
    "VIDEO_CODEC",
    "VIDEO_PIX_FMT",
    "ClipInfo",
    "VideoProbe",
    "channel_histograms",
    "materialize_clip",
    "probe_video",
]

VIDEO_CODEC: Final[str] = "h264"
VIDEO_PIX_FMT: Final[str] = "yuv420p"
CHUNK_FRAMES: Final[int] = 120
"""Frames decoded at once (bounds memory: 120 frames of 320x240 RGB are 28 MB)."""
_COPY_CHUNK_BYTES: Final[int] = 1024 * 1024

_PROBE_TIMEOUT_SEC: Final[float] = 60.0
_STREAM: Final[re.Pattern[str]] = re.compile(
    r"Video: (?P<codec>\w+)[^\n]*?, (?P<pix>[a-z0-9]+)(?:\([^)\n]*\))?, (?P<w>\d+)x(?P<h>\d+)"
)
_FRAME: Final[re.Pattern[str]] = re.compile(r"^frame=\s*(\d+)\s*$", re.MULTILINE)


@dataclass(frozen=True, slots=True)
class VideoProbe:
    codec: str
    pix_fmt: str
    width: int
    height: int
    n_frames: int


@dataclass(frozen=True, slots=True)
class ClipInfo:
    camera: str
    handling: str  # "copied" | "re-encoded"
    probe: VideoProbe


def probe_video(path: Path, *, ffmpeg_exe: str | None = None) -> VideoProbe:
    """Codec, pixel format, size and frame count of the first video stream (packets, no decode)."""
    command = [
        ffmpeg_exe or find_ffmpeg(),
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-progress",
        "pipe:1",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-c",
        "copy",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(command, capture_output=True, timeout=_PROBE_TIMEOUT_SEC, check=False)
    log = proc.stderr.decode("utf-8", errors="replace")
    stream = _STREAM.search(log)
    counts = _FRAME.findall(proc.stdout.decode("utf-8", errors="replace"))
    if proc.returncode != 0 or stream is None or not counts:
        raise ValueError("ffmpeg could not probe the video")
    return VideoProbe(
        codec=stream["codec"],
        pix_fmt=stream["pix"],
        width=int(stream["w"]),
        height=int(stream["h"]),
        n_frames=int(counts[-1]),
    )


def _chunks(
    path: Path, timestamps: NDArray[np.float64], lo: int, hi: int, fps: int
) -> Iterator[NDArray[np.uint8]]:
    """Decoded frames ``[lo, hi)`` of ``path`` in chunks of at most :data:`CHUNK_FRAMES`."""
    uri = uri_from_local_path(path)
    for start in range(lo, hi, CHUNK_FRAMES):
        stop = min(start + CHUNK_FRAMES, hi)
        decoded = read_video_window(
            uri,
            timestamps,
            float(timestamps[start]),
            float(timestamps[stop - 1]),
            fps=float(fps),
        )
        yield decoded.frames


def _copy_video(source: Path, dest: Path, *, episode_id: str) -> None:
    """Byte copy of the lake video: only the READS are source errors."""
    with source_errors(episode_id):
        reader = source.open("rb")
    with reader, dest.open("wb") as writer:
        while True:
            with source_errors(episode_id):
                chunk = reader.read(_COPY_CHUNK_BYTES)
            if not chunk:
                return
            writer.write(chunk)


def _reencode_clip(source: CameraSource, dest: Path, *, fps: int, episode_id: str) -> None:
    """Decode the wanted frames (source errors) and encode them into ``dest`` (not source errors:
    a failure of the encoder or of the destination, e.g. a full disk, propagates as it is)."""
    with source_errors(episode_id):
        chunks = _chunks(source.path, source.timestamps_sec, source.lo, source.hi, fps)
        first = next(chunks)
        height, width = int(first.shape[1]), int(first.shape[2])
        writer = VideoWriter(uri_from_local_path(dest), width, height, float(fps))
    with writer:
        frames: NDArray[np.uint8] | None = first
        while frames is not None:
            writer.write_frames(frames)
            with source_errors(episode_id):
                frames = next(chunks, None)


def materialize_clip(source: CameraSource, dest: Path, *, fps: int, episode_id: str) -> ClipInfo:
    """Write the frames ``[source.lo, source.hi)`` of one camera to ``dest`` (mp4)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source.whole:
        handling = "copied"
        _copy_video(source.path, dest, episode_id=episode_id)
    else:
        handling = "re-encoded"
        _reencode_clip(source, dest, fps=fps, episode_id=episode_id)
    with source_errors(episode_id):
        probe = probe_video(dest)
    if probe.codec != VIDEO_CODEC or probe.pix_fmt != VIDEO_PIX_FMT:
        raise ExportError(
            ExportErrorKind.source,
            "unexpected_video_format",
            f"episode {episode_id}: {source.camera} is not {VIDEO_CODEC}/{VIDEO_PIX_FMT}",
        )
    if probe.n_frames != source.n_frames:
        raise ExportError(
            ExportErrorKind.source,
            "video_frame_mismatch",
            f"episode {episode_id}: {source.camera} holds {probe.n_frames} frames but "
            f"{source.n_frames} frame timestamps were selected",
        )
    return ClipInfo(source.camera, handling, probe)


def channel_histograms(
    path: Path, n_frames: int, *, fps: int, episode_id: str
) -> NDArray[np.int64]:
    """``(3, 256)`` pixel-value counts per RGB channel over all frames of an exported clip."""
    counts = np.zeros((3, 256), dtype=np.int64)
    positions = np.arange(n_frames, dtype=np.float64) / fps
    with source_errors(episode_id):
        for frames in _chunks(path, positions, 0, n_frames, fps):
            for channel in range(3):
                counts[channel] += np.bincount(frames[..., channel].ravel(), minlength=256)
    return counts
