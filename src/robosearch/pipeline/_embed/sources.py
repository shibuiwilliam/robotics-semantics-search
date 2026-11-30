"""Where frames and canonical windows come from: Protocols plus data-lake implementations.

The lake implementations address everything through :class:`~robosearch.storage.lake_paths.
LakePaths` (``StorageURI`` values, invariant 14) and the storage readers; tests inject in-memory
fakes that satisfy the same Protocols.

Errors on a remote lake (ADR-0015): a request that fails (refused, server error, time-out, missing
bucket) raises :class:`~robosearch.storage.uri.StorageError`, because it says nothing about the
episode and the embed stages would persist an ``OSError`` as a missing or zero vector. A definite
``FileNotFoundError`` and every ``file://`` error pass through as they are.
"""

from __future__ import annotations

import contextlib
from collections import OrderedDict
from collections.abc import Generator
from types import TracebackType
from typing import Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.uri import is_local
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import StorageError, exists
from robosearch.storage.video_io import read_video_window
from robosearch.storage.zarr_store import TelemetryReader, open_telemetry

__all__ = [
    "CameraStream",
    "CanonicalSource",
    "LakeCameraStream",
    "LakeCanonicalSource",
    "LakeMediaSource",
    "MediaSource",
    "MediaUnavailableError",
]

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]

_MAX_OPEN_EPISODES = 4


class MediaUnavailableError(RuntimeError):
    """An episode that has persisted frame timestamps (or a video) has no usable video."""


@contextlib.contextmanager
def _remote_failures(uri: str, what: str) -> Generator[None]:
    """Around reads of ``uri``: on a remote lake an ``OSError`` other than not-found is re-raised
    as :class:`StorageError` (see the module docstring)."""
    try:
        yield
    except FileNotFoundError:
        raise
    except OSError as exc:
        if is_local(uri):
            raise
        raise StorageError(f"{what}: lake request failed ({type(exc).__name__})") from exc


@runtime_checkable
class CameraStream(Protocol):
    """One camera of one rendered episode."""

    @property
    def timestamps_sec(self) -> F64:
        """Persisted ``frame_timestamps_sec`` ``(F,)`` float64, strictly increasing."""
        ...

    def read_frames(self, start_index: int, stop_index: int) -> U8:
        """Decode frames ``[start_index, stop_index)`` as ``(n, H, W, 3)`` uint8 RGB."""
        ...


@runtime_checkable
class MediaSource(Protocol):
    """Resolves ``(episode_id, camera)`` to a stream."""

    def open_stream(self, episode_id: str, camera: str) -> CameraStream | None:
        """``None`` when the episode has no rendering for this camera (not an error); raises
        :class:`MediaUnavailableError` when it should have one but the video or its timestamps
        are missing or unreadable."""
        ...


@runtime_checkable
class CanonicalSource(Protocol):
    """Resolves an episode time window to its ``canonical_50hz`` rows."""

    def read_window(self, episode_id: str, start_sec: float, end_sec: float) -> F32:
        """Rows ``(n, C)`` float32 with sample time in ``[start_sec, end_sec)``."""
        ...


class LakeCameraStream:
    """mp4 + persisted timestamps of one camera (decoded with ``storage.video_io``)."""

    def __init__(self, uri: str, timestamps_sec: F64, fps: float) -> None:
        self._uri = uri
        self._ts = timestamps_sec
        self._fps = fps

    @property
    def timestamps_sec(self) -> F64:
        return self._ts

    def read_frames(self, start_index: int, stop_index: int) -> U8:
        n = int(self._ts.shape[0])
        if not 0 <= start_index < stop_index <= n:
            raise IndexError(f"frame range [{start_index}, {stop_index}) outside 0..{n}")
        with _remote_failures(self._uri, self._uri):
            decoded = read_video_window(
                self._uri,
                self._ts,
                float(self._ts[start_index]),
                float(self._ts[stop_index - 1]),
                fps=self._fps,
            )
        return decoded.frames


class LakeMediaSource:
    """Data-lake :class:`MediaSource`: ``frame_timestamps_sec/<cam>`` from the telemetry Zarr and
    ``<cam>.mp4`` beside it.

    Rule: no timestamps and no mp4 -> not rendered (``None``); timestamps without an mp4, an mp4
    without timestamps, or an unreadable store -> :class:`MediaUnavailableError`. A failed request
    on a remote lake is none of these (module docstring). Timestamp arrays are cached per episode
    (a few episodes at a time).
    """

    def __init__(self, lake: LakePaths, *, fps: float = 30.0) -> None:
        self._lake = lake
        self._fps = fps
        self._cache: OrderedDict[tuple[str, str], LakeCameraStream | None] = OrderedDict()

    def open_stream(self, episode_id: str, camera: str) -> CameraStream | None:
        key = (episode_id, camera)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        stream = self._open(episode_id, camera)
        self._cache[key] = stream
        while len(self._cache) > 8 * _MAX_OPEN_EPISODES:
            self._cache.popitem(last=False)
        return stream

    def _open(self, episode_id: str, camera: str) -> LakeCameraStream | None:
        video_uri = str(self._lake.video(episode_id, camera))
        what = f"{episode_id}/{camera}"
        with _remote_failures(video_uri, what):
            has_video = exists(video_uri)
        try:
            telemetry_uri = str(self._lake.telemetry_zarr(episode_id))
            with _remote_failures(telemetry_uri, what), open_telemetry(telemetry_uri) as reader:
                has_ts = camera in reader.camera_names()
                ts = reader.read_frame_timestamps(camera) if has_ts else None
        except (FileNotFoundError, KeyError, ValueError, OSError) as exc:
            if has_video:
                raise MediaUnavailableError(
                    f"{episode_id}/{camera}: unreadable telemetry ({type(exc).__name__})"
                ) from exc
            return None
        if ts is None and not has_video:
            return None
        if ts is None:
            raise MediaUnavailableError(f"{episode_id}/{camera}: mp4 without frame_timestamps_sec")
        if not has_video:
            raise MediaUnavailableError(f"{episode_id}/{camera}: frame timestamps but no mp4")
        return LakeCameraStream(video_uri, ts, self._fps)


class LakeCanonicalSource:
    """Data-lake :class:`CanonicalSource`; keeps the last few telemetry handles open.

    Use as a context manager (or call :meth:`close`) so the Zarr handles are released.
    """

    def __init__(self, lake: LakePaths) -> None:
        self._lake = lake
        self._readers: OrderedDict[str, TelemetryReader] = OrderedDict()

    def read_window(self, episode_id: str, start_sec: float, end_sec: float) -> F32:
        uri = str(self._lake.telemetry_zarr(episode_id))
        with _remote_failures(uri, f"{episode_id}/canonical_50hz"):
            reader = self._readers.get(episode_id)
            if reader is None:
                reader = open_telemetry(uri)
                self._readers[episode_id] = reader
                while len(self._readers) > _MAX_OPEN_EPISODES:
                    _, old = self._readers.popitem(last=False)
                    old.close()
            else:
                self._readers.move_to_end(episode_id)
            return reader.read_window_50hz(start_sec, end_sec).arrays["canonical_50hz"]

    def close(self) -> None:
        """Close every open handle (idempotent)."""
        while self._readers:
            _, reader = self._readers.popitem()
            reader.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
