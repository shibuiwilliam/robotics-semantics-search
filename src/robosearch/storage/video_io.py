"""Video and image-array storage for rendered episodes (CLAUDE.md 4.1 Video, invariants 2, 10, 14).

L2 (``storage``): imports ``schemas`` and other ``storage`` modules only (plus numpy, zarr,
ffmpeg as a subprocess). Never mujoco.

Three artifacts per camera (names from :mod:`robosearch.storage.lake_paths`):

* ``<cam>.mp4`` -- RGB, H.264, written by :class:`VideoWriter`, read back by
  :func:`read_video_window`.
* ``<cam>_depth.zarr`` -- 16-bit **millimetre** depth, ``uint16 (F, H, W)``, lossless Blosc.
  :class:`DepthWriter` / :func:`write_depth_mm` / :func:`read_depth_mm`.
* ``<cam>_seg.zarr`` -- segmentation ids, ``int32 (F, H, W)``, lossless. :class:`SegWriter` /
  :func:`write_seg_ids` / :func:`read_seg_ids`.

ffmpeg selection (one rule, no PATH surprises): the binary bundled with ``imageio-ffmpeg`` (a
core dependency, version pinned by ``uv.lock``, so every checkout encodes with the same
libx264) is preferred; only if that package is unusable does :func:`find_ffmpeg` fall back to
``ffmpeg`` on ``PATH`` (Homebrew). Callers/tests may pass an explicit ``ffmpeg_exe``. Hardware
encoders (``h264_videotoolbox``) are never used (CLAUDE.md 2.3).

Time <-> frame mapping (invariant 2). Persisted ``frame_timestamps_sec[k]`` are *simulation*
times (the nearest stored physics step to ``k/fps``), not ``k/fps`` itself. A time window is
therefore mapped to frame indices with ``searchsorted`` on the persisted array
(:func:`frame_index_range`); only the *video container* position of frame ``i`` is derived as
``i / fps``, which is exact because the encoder writes a constant-frame-rate stream. Telemetry
is never indexed by frame arithmetic.

Seeking: ``ffmpeg -ss`` placed before ``-i`` seeks the demuxer to the nearest keyframe at or
before the target (a keyframe exists every 15 frames, ``-g 15 -keyint_min 15``) and decodes
forward to the exact frame, so a seek costs at most one GOP of decode.

Atomicity: videos are encoded into a private temp directory and published with
:func:`robosearch.storage.uri.open_write` (temp file + rename for ``file://``, one object upload
for ``s3://``), so a reader never sees a half-written MP4 and an exception leaves any previous
file untouched. Local Zarr stores are built in a sibling ``.<8 hex>.tmp`` directory and renamed
into place on a clean exit; ``s3://`` stores are built in a local temporary directory and
published with :func:`robosearch.storage.uri.publish_tree` (root ``zarr.json`` committed last;
ADR-0015). Other schemes raise :class:`StorageError`.
"""

from __future__ import annotations

import contextlib
import importlib
import re
import secrets
import shutil
import subprocess
import tempfile
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Literal, Protocol, Self, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.uri import is_local, validate_storage_uri
from robosearch.storage import _s3
from robosearch.storage._remote_zarr import RemoteTree
from robosearch.storage.uri import exists, local_store_path, open_write, publish_tree, resolve
from robosearch.storage.zarr_store import publish_dir

__all__ = [
    "DEFAULT_FPS",
    "DEPTH_MAX_MM",
    "GOP_FRAMES",
    "LOSSLESS_CODECS",
    "X264_ARGS",
    "DecodedFrames",
    "DepthFormatError",
    "DepthWriter",
    "SegWriter",
    "VideoError",
    "VideoWriter",
    "build_encode_command",
    "depth_m_to_mm",
    "find_ffmpeg",
    "frame_index_range",
    "read_depth_mm",
    "read_seg_ids",
    "read_video_window",
    "write_depth_mm",
    "write_seg_ids",
]

DEFAULT_FPS: Final[float] = 30.0
GOP_FRAMES: Final[int] = 15
"""Keyframe interval in frames (0.5 s at 30 fps); bounds the decode cost of one seek."""

X264_ARGS: Final[tuple[str, ...]] = (
    "-c:v",
    "libx264",
    "-crf",
    "20",
    "-pix_fmt",
    "yuv420p",
    "-g",
    str(GOP_FRAMES),
    "-keyint_min",
    str(GOP_FRAMES),
    "-sc_threshold",
    "0",
    "-movflags",
    "+faststart",
)
"""The encoder flags of CLAUDE.md 4.1, verbatim (tests pin them)."""

DEPTH_MAX_MM: Final[int] = 65535
"""Saturation value of ``uint16`` millimetre depth (65.535 m)."""

LOSSLESS_CODECS: Final[frozenset[str]] = frozenset({"zstd", "lz4", "lz4hc", "zlib", "blosclz"})
"""Blosc compressor names accepted for depth/segmentation arrays (all lossless)."""

_LOSSLESS_CODEC_CLASSES: Final[frozenset[str]] = frozenset(
    {"BytesCodec", "BloscCodec", "ZstdCodec", "GzipCodec", "Crc32cCodec", "TransposeCodec"}
)
_ENCODE_TIMEOUT_SEC: Final[float] = 120.0
_DECODE_TIMEOUT_SEC: Final[float] = 60.0
_STREAM_LINE: Final[re.Pattern[str]] = re.compile(r"Video:.*?, (\d{2,5})x(\d{2,5})[ ,\[]")
_TMP_SUFFIX: Final[str] = ".tmp"


class VideoError(RuntimeError):
    """ffmpeg is missing/failed, or a video does not match its frame timestamps."""


class DepthFormatError(ValueError):
    """Depth/segmentation input is not the exact lossless format required (dtype, shape, codec)."""


# -------------------------------------------------------------------------------------- ffmpeg
def find_ffmpeg() -> str:
    """Path of the ffmpeg executable: ``imageio-ffmpeg``'s bundled binary, else ``PATH``."""
    try:
        module: Any = importlib.import_module("imageio_ffmpeg")
        exe = str(module.get_ffmpeg_exe())
        if Path(exe).is_file():
            return exe
    except (ImportError, RuntimeError):
        pass
    found = shutil.which("ffmpeg")
    if found is None:
        raise VideoError(
            "ffmpeg not found: install imageio-ffmpeg (uv sync) or `brew install ffmpeg`"
        )
    return found


def _fps_arg(fps: float) -> str:
    return f"{fps:.6g}"


def build_encode_command(
    ffmpeg_exe: str, width: int, height: int, fps: float, out_path: str
) -> list[str]:
    """ffmpeg argv: raw RGB24 frames on stdin -> ``out_path`` encoded with ``X264_ARGS``."""
    return [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        _fps_arg(fps),
        "-i",
        "-",
        "-an",
        *X264_ARGS,
        out_path,
    ]


def _tail(path: Path, limit: int = 1500) -> str:
    try:
        text = path.read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return text[-limit:].strip()


# ---------------------------------------------------------------------------------- video writer
class VideoWriter:
    """Streaming H.264 writer: ``with VideoWriter(uri, w, h, fps) as v: v.write(frame)``.

    Frames are ``uint8 (H, W, 3)`` RGB. ``width``/``height`` must be even (``yuv420p``). The
    encoder subprocess is killed and reaped on every exit path, including exceptions raised in
    the ``with`` body; the destination is only published after a clean exit with >= 1 frame.
    """

    def __init__(
        self,
        uri: str,
        width: int,
        height: int,
        fps: float = DEFAULT_FPS,
        *,
        ffmpeg_exe: str | None = None,
    ) -> None:
        validate_storage_uri(uri)
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError(f"width and height must be positive and even, got {width}x{height}")
        if not (np.isfinite(fps) and fps > 0):
            raise ValueError(f"fps must be a positive finite number, got {fps}")
        self._uri = uri
        self._width = width
        self._height = height
        self._fps = float(fps)
        self._ffmpeg = ffmpeg_exe
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_path: Path | None = None
        self._n_frames = 0

    @property
    def n_frames(self) -> int:
        """Frames accepted so far."""
        return self._n_frames

    @property
    def encoder_pid(self) -> int | None:
        """PID of the running ffmpeg process (``None`` outside the ``with`` block)."""
        return None if self._proc is None else self._proc.pid

    def __enter__(self) -> Self:
        if self._proc is not None:
            raise RuntimeError("VideoWriter is not re-entrant")
        exe = self._ffmpeg or find_ffmpeg()
        self._tmp = tempfile.TemporaryDirectory(prefix="robosearch-video-")
        tmp = Path(self._tmp.name)
        self._log_path = tmp / "ffmpeg.log"
        cmd = build_encode_command(exe, self._width, self._height, self._fps, str(tmp / "out.mp4"))
        try:
            with self._log_path.open("wb") as log:
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
                )
        except BaseException:
            self._cleanup()
            raise
        return self

    def write(self, frame: NDArray[np.uint8]) -> None:
        """Append one ``uint8 (H, W, 3)`` RGB frame."""
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("VideoWriter.write must be called inside its `with` context")
        if frame.dtype != np.uint8:
            raise ValueError(f"frame dtype must be uint8, got {frame.dtype}")
        if frame.shape != (self._height, self._width, 3):
            raise ValueError(
                f"frame shape must be (H, W, 3) = {(self._height, self._width, 3)}, "
                f"got {frame.shape}"
            )
        try:
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, ValueError, OSError) as exc:
            raise VideoError(f"ffmpeg stopped accepting frames: {self._diagnostics()}") from exc
        self._n_frames += 1

    def write_frames(self, frames: NDArray[np.uint8]) -> None:
        """Append ``uint8 (F, H, W, 3)`` frames in order."""
        if frames.ndim != 4:
            raise ValueError(f"frames must have shape (F, H, W, 3), got {frames.shape}")
        for k in range(frames.shape[0]):
            self.write(frames[k])

    def _diagnostics(self) -> str:
        proc = self._proc
        code = None if proc is None else proc.poll()
        log = "" if self._log_path is None else _tail(self._log_path)
        return f"exit code {code}; {log}" if log else f"exit code {code}"

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(BrokenPipeError, OSError):
                proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()

    def _cleanup(self) -> None:
        self._kill()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None

    def _finish(self) -> None:
        proc, tmp = self._proc, self._tmp
        if proc is None or tmp is None or proc.stdin is None:
            raise RuntimeError("VideoWriter is not open")
        if self._n_frames == 0:
            raise VideoError("no frames were written; refusing to publish an empty video")
        try:
            proc.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            raise VideoError(f"ffmpeg failed while finishing: {self._diagnostics()}") from exc
        try:
            code = proc.wait(timeout=_ENCODE_TIMEOUT_SEC)
        except subprocess.TimeoutExpired as exc:
            raise VideoError("ffmpeg did not finish encoding in time") from exc
        out = Path(tmp.name) / "out.mp4"
        if code != 0 or not out.is_file() or out.stat().st_size == 0:
            raise VideoError(f"ffmpeg failed: {self._diagnostics()}")
        with out.open("rb") as src, open_write(self._uri) as dst:
            shutil.copyfileobj(src, dst)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        try:
            if exc_type is None:
                self._finish()
        finally:
            self._cleanup()


# ------------------------------------------------------------------------------------ the seeker
@dataclass(frozen=True)
class DecodedFrames:
    """Frames of a time window: ``frames uint8 (n, H, W, 3)``, their ``indices`` in the video and
    the persisted ``timestamps_sec`` (float64, ``n``) of exactly those frames."""

    frames: NDArray[np.uint8]  # shape: (n, H, W, 3)
    indices: NDArray[np.int64]  # shape: (n,)
    timestamps_sec: NDArray[np.float64]  # shape: (n,)


def _validate_timestamps(frame_timestamps_sec: NDArray[np.float64]) -> None:
    if frame_timestamps_sec.dtype != np.float64 or frame_timestamps_sec.ndim != 1:
        raise ValueError(
            "frame_timestamps_sec must be a 1-D float64 array, got "
            f"{frame_timestamps_sec.dtype} with shape {frame_timestamps_sec.shape}"
        )
    if not np.isfinite(frame_timestamps_sec).all():
        raise ValueError("frame_timestamps_sec must be finite")
    if frame_timestamps_sec.size > 1 and not (np.diff(frame_timestamps_sec) > 0).all():
        raise ValueError("frame_timestamps_sec must be strictly increasing")


def frame_index_range(
    frame_timestamps_sec: NDArray[np.float64], t0_sec: float, t1_sec: float
) -> tuple[int, int]:
    """Half-open frame index range ``[i0, i1)`` with ``t0_sec <= ts[k] <= t1_sec``.

    Pure ``searchsorted`` on the persisted timestamps (never ``t * fps``); an empty selection
    returns ``i0 == i1``. Raises ``ValueError`` for ``t0_sec > t1_sec`` or invalid timestamps.
    """
    _validate_timestamps(frame_timestamps_sec)
    if not (np.isfinite(t0_sec) and np.isfinite(t1_sec)):
        raise ValueError("t0_sec and t1_sec must be finite")
    if t0_sec > t1_sec:
        raise ValueError(f"t0_sec must be <= t1_sec, got {t0_sec} > {t1_sec}")
    i0 = int(np.searchsorted(frame_timestamps_sec, t0_sec, side="left"))
    i1 = int(np.searchsorted(frame_timestamps_sec, t1_sec, side="right"))
    return i0, i1


def _decode(
    ffmpeg_exe: str, path: str, start_index: int, count: int, fps: float
) -> tuple[NDArray[np.uint8], tuple[int, int]]:
    seek_sec = max(0.0, (start_index - 0.5) / fps)  # half a frame early: first kept pts == start
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "info",
        "-ss",
        f"{seek_sec:.6f}",
        "-i",
        path,
        "-an",
        "-sn",
        "-frames:v",
        str(count),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=_DECODE_TIMEOUT_SEC, check=False)
    except subprocess.TimeoutExpired as exc:
        raise VideoError("ffmpeg timed out while decoding") from exc
    stderr = proc.stderr.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        raise VideoError(f"ffmpeg decode failed (exit {proc.returncode}): {stderr[-1000:].strip()}")
    match = _STREAM_LINE.search(stderr)
    if match is None:
        raise VideoError(f"could not read the video size from ffmpeg output: {stderr[-500:]}")
    width, height = int(match.group(1)), int(match.group(2))
    frame_bytes = width * height * 3
    got = len(proc.stdout) // frame_bytes
    if got < count:
        raise VideoError(
            f"video holds only {got} of the {count} requested frames starting at index "
            f"{start_index}: frame_timestamps_sec has more entries than the video"
        )
    frames = np.frombuffer(proc.stdout, dtype=np.uint8, count=count * frame_bytes).copy()
    return frames.reshape(count, height, width, 3), (width, height)


def read_video_window(
    uri: str,
    frame_timestamps_sec: NDArray[np.float64],
    t0_sec: float,
    t1_sec: float,
    *,
    fps: float = DEFAULT_FPS,
    ffmpeg_exe: str | None = None,
) -> DecodedFrames:
    """Decode the frames whose persisted timestamps lie in ``[t0_sec, t1_sec]`` (inclusive).

    ``frame_timestamps_sec`` is the full persisted ``float64 (F,)`` array of this video
    (strictly increasing). An empty window returns zero frames of shape ``(0, 0, 0, 3)`` without
    running ffmpeg. Raises ``FileNotFoundError`` for a missing video and :class:`VideoError`
    when the video has fewer frames than the timestamps imply.
    """
    i0, i1 = frame_index_range(frame_timestamps_sec, t0_sec, t1_sec)
    if i0 == i1:
        return DecodedFrames(
            frames=np.zeros((0, 0, 0, 3), dtype=np.uint8),
            indices=np.zeros(0, dtype=np.int64),
            timestamps_sec=np.zeros(0, dtype=np.float64),
        )
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError(f"fps must be a positive finite number, got {fps}")
    exe = ffmpeg_exe or find_ffmpeg()
    if not exists(uri):
        raise FileNotFoundError(uri)
    fs, path = resolve(uri)
    if is_local(uri):
        frames, _ = _decode(exe, path, i0, i1 - i0, float(fps))
    else:  # ffmpeg needs a seekable local file: stage the object once
        with tempfile.TemporaryDirectory(prefix="robosearch-video-") as tmp:
            staged = Path(tmp) / "in.mp4"
            fs.get_file(path, str(staged))
            frames, _ = _decode(exe, str(staged), i0, i1 - i0, float(fps))
    return DecodedFrames(
        frames=frames,
        indices=np.arange(i0, i1, dtype=np.int64),
        timestamps_sec=frame_timestamps_sec[i0:i1].copy(),
    )


# ----------------------------------------------------------------------------- zarr array stores
class _ZarrArray(Protocol):
    """The slice of ``zarr.Array`` used here (zarr's own typing is partly unknown to pyright)."""

    shape: tuple[int, ...]
    dtype: np.dtype[Any]

    def append(self, data: NDArray[Any], axis: int = ...) -> tuple[int, ...]: ...
    def __getitem__(self, key: Any) -> NDArray[Any]: ...


def _check_codec(codec: str) -> None:
    if codec not in LOSSLESS_CODECS:
        raise DepthFormatError(
            f"only lossless codecs are accepted ({sorted(LOSSLESS_CODECS)}), got {codec!r}"
        )


def _create_array(
    path: Path, height: int, width: int, dtype: str, chunk_frames: int, codec: str
) -> _ZarrArray:
    zarr: Any = importlib.import_module("zarr")
    storage: Any = importlib.import_module("zarr.storage")
    codecs: Any = importlib.import_module("zarr.codecs")
    arr = zarr.create_array(
        storage.LocalStore(path),
        shape=(0, height, width),
        chunks=(chunk_frames, height, width),
        dtype=dtype,
        compressors=codecs.BloscCodec(cname=codec, clevel=3, shuffle="bitshuffle"),
        fill_value=0,
    )
    return cast(_ZarrArray, arr)


@contextlib.contextmanager
def _open_array(uri: str, expected_dtype: str, what: str) -> Generator[_ZarrArray]:
    """The validated array of an image store, readable inside the ``with`` block."""
    path = local_store_path(uri)
    zarr: Any = importlib.import_module("zarr")
    if path is not None:
        if not path.is_dir():
            raise FileNotFoundError(uri)
        storage: Any = importlib.import_module("zarr.storage")
        local = storage.LocalStore(path, read_only=True)
        yield _check_array(zarr.open_array(local, mode="r"), expected_dtype, what)
        return
    tree = RemoteTree(uri)
    try:
        with _s3.scrubbed_errors():
            yield _check_array(zarr.open_array(tree.store, mode="r"), expected_dtype, what)
    finally:
        tree.close()


def _check_array(arr: Any, expected_dtype: str, what: str) -> _ZarrArray:
    if arr.dtype != np.dtype(expected_dtype) or len(arr.shape) != 3:
        raise DepthFormatError(
            f"{what} store must be {expected_dtype} (F, H, W); found {arr.dtype} {arr.shape}"
        )
    codecs: tuple[object, ...] = tuple(getattr(arr.metadata, "codecs", ()))
    foreign = sorted({type(c).__name__ for c in codecs} - _LOSSLESS_CODEC_CLASSES)
    if foreign:
        raise DepthFormatError(f"{what} store uses non-lossless or unknown codecs: {foreign}")
    return cast(_ZarrArray, arr)


class _FrameArrayWriter:
    """Append-only, atomically published ``(F, H, W)`` Zarr store of a fixed lossless dtype."""

    _dtype: Literal["uint16", "int32"]
    _what: str

    def __init__(
        self, uri: str, *, height: int, width: int, chunk_frames: int = 4, codec: str = "zstd"
    ) -> None:
        self._uri = uri
        self._final = local_store_path(uri)  # None: staged locally and uploaded on exit
        self._stage: tempfile.TemporaryDirectory[str] | None = None
        _check_codec(codec)
        if height <= 0 or width <= 0 or chunk_frames <= 0:
            raise ValueError("height, width and chunk_frames must be positive")
        self._height, self._width = height, width
        self._chunk_frames = chunk_frames
        self._codec = codec
        self._tmp_path: Path | None = None
        self._array: _ZarrArray | None = None

    @property
    def n_frames(self) -> int:
        """Frames appended so far."""
        return 0 if self._array is None else int(self._array.shape[0])

    def __enter__(self) -> Self:
        if self._array is not None:
            raise RuntimeError(f"{type(self).__name__} is not re-entrant")
        if self._final is None:
            self._stage = tempfile.TemporaryDirectory(prefix="robosearch-zarr-")
            self._tmp_path = Path(self._stage.name) / "store.zarr"
        else:
            self._final.parent.mkdir(parents=True, exist_ok=True)
            self._tmp_path = self._final.parent / f".{secrets.token_hex(4)}{_TMP_SUFFIX}"
        try:
            self._array = _create_array(
                self._tmp_path,
                self._height,
                self._width,
                self._dtype,
                self._chunk_frames,
                self._codec,
            )
        except BaseException:
            self._discard()
            raise
        return self

    def append(self, frames: NDArray[Any]) -> None:
        """Append ``(F, H, W)`` frames of exactly this store's dtype."""
        if self._array is None:
            raise RuntimeError("append must be called inside the `with` context")
        _check_frames(frames, self._dtype, self._what, (self._height, self._width))
        self._array.append(np.ascontiguousarray(frames), axis=0)

    def _discard(self) -> None:
        self._array = None
        if self._tmp_path is not None:
            shutil.rmtree(self._tmp_path, ignore_errors=True)
            self._tmp_path = None
        if self._stage is not None:
            self._stage.cleanup()
            self._stage = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        tmp = self._tmp_path
        try:
            if exc_type is None and tmp is not None:
                if self._final is None:
                    publish_tree(tmp, self._uri)  # old, absent, then new: never partial
                else:
                    publish_dir(tmp, self._final)  # move-aside publish: old or new, never none
                    self._tmp_path = None
        finally:
            self._discard()


def _check_frames(
    frames: NDArray[Any], dtype: str, what: str, hw: tuple[int, int] | None = None
) -> None:
    if frames.dtype != np.dtype(dtype):
        hint = (
            " (convert float metres explicitly with depth_m_to_mm)"
            if what == "depth" and frames.dtype.kind == "f"
            else ""
        )
        raise DepthFormatError(f"{what} frames must be {dtype}, got {frames.dtype}{hint}")
    if frames.ndim != 3:
        raise DepthFormatError(f"{what} frames must have shape (F, H, W), got {frames.shape}")
    if hw is not None and frames.shape[1:] != hw:
        raise DepthFormatError(f"{what} frame size must be {hw}, got {frames.shape[1:]}")


class DepthWriter(_FrameArrayWriter):
    """Streaming writer of ``uint16`` millimetre depth (context manager)."""

    _dtype = "uint16"
    _what = "depth"


class SegWriter(_FrameArrayWriter):
    """Streaming writer of ``int32`` segmentation ids."""

    _dtype = "int32"
    _what = "segmentation"


def _write_all(
    writer_cls: type[_FrameArrayWriter],
    uri: str,
    frames: NDArray[Any],
    dtype: str,
    what: str,
    chunk_frames: int,
    codec: str,
) -> None:
    _check_frames(frames, dtype, what)  # validate before touching the filesystem
    _check_codec(codec)
    with writer_cls(
        uri, height=frames.shape[1], width=frames.shape[2], chunk_frames=chunk_frames, codec=codec
    ) as writer:
        if frames.shape[0]:
            writer.append(frames)


def write_depth_mm(
    uri: str, depth_mm: NDArray[np.uint16], *, chunk_frames: int = 4, codec: str = "zstd"
) -> None:
    """Store ``uint16 (F, H, W)`` millimetre depth losslessly (replaces an existing store).

    Anything but ``uint16`` is refused with :class:`DepthFormatError` (float depth must go
    through :func:`depth_m_to_mm`); so is a codec outside :data:`LOSSLESS_CODECS`.
    """
    _write_all(DepthWriter, uri, depth_mm, "uint16", "depth", chunk_frames, codec)


def write_seg_ids(
    uri: str, seg_ids: NDArray[np.int32], *, chunk_frames: int = 4, codec: str = "zstd"
) -> None:
    """Store ``int32 (F, H, W)`` segmentation ids losslessly (replaces an existing store)."""
    _write_all(SegWriter, uri, seg_ids, "int32", "segmentation", chunk_frames, codec)


def _read(uri: str, dtype: str, what: str, start: int, stop: int | None) -> NDArray[Any]:
    with _open_array(uri, dtype, what) as arr:
        n = int(arr.shape[0])
        lo = max(0, start)
        hi = n if stop is None else min(n, stop)
        return np.asarray(arr[lo:hi] if hi > lo else arr[0:0])


def read_depth_mm(uri: str, start: int = 0, stop: int | None = None) -> NDArray[np.uint16]:
    """Read frames ``[start, stop)`` of a depth store as ``uint16 (n, H, W)`` (bit-exact).

    Raises :class:`DepthFormatError` if the store is not ``uint16 (F, H, W)`` with lossless codecs.
    """
    return cast(NDArray[np.uint16], _read(uri, "uint16", "depth", start, stop))


def read_seg_ids(uri: str, start: int = 0, stop: int | None = None) -> NDArray[np.int32]:
    """Read frames ``[start, stop)`` of a segmentation store as ``int32 (n, H, W)``."""
    return cast(NDArray[np.int32], _read(uri, "int32", "segmentation", start, stop))


def depth_m_to_mm(depth_m: NDArray[np.floating[Any]]) -> NDArray[np.uint16]:
    """Explicit float-metres -> ``uint16`` millimetres conversion.

    Rule: ``mm = rint(depth_m * 1000)`` (round half to even, computed in float64), then
    ``NaN``, negative values and ``-inf`` -> ``0`` (the "no measurement" value) and anything
    that rounds above 65535 (including ``+inf``) saturates to ``65535`` (65.535 m). Integer input
    is refused: only floating-point depth in metres is converted.
    """
    if depth_m.dtype.kind != "f":
        raise DepthFormatError(f"depth in metres must be a float array, got {depth_m.dtype}")
    mm = np.rint(depth_m.astype(np.float64) * 1000.0)
    mm = np.where(np.isnan(mm), 0.0, mm)
    return np.clip(mm, 0.0, float(DEPTH_MAX_MM)).astype(np.uint16)
