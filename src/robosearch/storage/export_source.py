"""What an export reads from the lake: planning (ids, windows, frames, caps) and telemetry.

L2 (``storage``). Every read goes through the ``storage`` readers (``Catalog``, ``AnnotationStore``,
``zarr_store``) on a ``StorageURI``; nothing here writes.

* An episode (and its catalog row and annotation record) comes from the FIRST lake root that holds
  its ``telemetry.zarr``. Real paths (symlinks resolved) must stay inside ``<root>/episodes``, the
  rule of the media routes; an escaping link is treated as a missing file.
* A segment id is resolved in the annotation record of its episode (the part before the first
  ``:``). A segment is the half-open window ``[start_sec, end_sec)`` on ``data.time``.
* ``data.time`` is the sync key (invariant 2). 500 Hz rows and 50 Hz rows are located with the
  reader's ``searchsorted`` window; video frames by their persisted ``frame_timestamps_sec``, which
  must be exact members of ``time`` and lie within ``timestep / 2`` of ``k / fps``. Without video
  the frame grid is the stored step nearest to ``k / fps`` (the rule Pass 2 renders with).
* The caps of :class:`~robosearch.storage.export_types.ExportLimits` that depend only on the
  selection are enforced here, before anything is written.
"""

from __future__ import annotations

import math
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from robosearch.schemas.episode import ULID_PATTERN, EpisodeRecord
from robosearch.schemas.raw import (
    TIMESTEP_SEC_DEFAULT,
    ZARR_ARRAY_NAMES,
    ZARR_OPTIONAL_ARRAY_NAMES,
)
from robosearch.schemas.search import RangeFilter
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.storage.annotation_store import (
    AnnotationError,
    AnnotationStore,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog, CatalogError
from robosearch.storage.export_types import (
    ExportError,
    ExportErrorKind,
    ExportFormat,
    ExportLimits,
    ExportRequest,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import TelemetryReader, open_telemetry

__all__ = [
    "TELEMETRY_NAMES",
    "CameraSource",
    "ExportPlan",
    "ItemTelemetry",
    "SourceItem",
    "plan_export",
    "read_item_telemetry",
    "source_errors",
    "time_grid_steps",
]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

TELEMETRY_NAMES: Final[tuple[str, ...]] = tuple(
    n for n in ZARR_ARRAY_NAMES if n not in ("time", "canonical_50hz")
)
"""The mandatory 500 Hz arrays of an export (mocap arrays are added when the episode has them)."""

_ATOL_SEC: Final[float] = 1e-9  # the window tolerance of ``TelemetryReader.index_range``
_BOUND_EPS_SEC: Final[float] = 1e-12
_WINDOW_ATTRS_BYTES: Final[int] = 16  # time (float64) + step index (int64) of one row
_ROW_50HZ_BYTES: Final[int] = 16 * 4 + 8
_LEROBOT_INDEX_BYTES: Final[int] = 48


@dataclass(frozen=True, eq=False)
class CameraSource:
    """One camera video of one item: the whole mp4 and the frame range ``[lo, hi)`` wanted."""

    camera: str
    path: Path
    timestamps_sec: F64  # shape: (F,) all frames of the stored video
    lo: int
    hi: int
    source_bytes: int

    @property
    def n_frames(self) -> int:
        return self.hi - self.lo

    @property
    def whole(self) -> bool:
        return self.lo == 0 and self.hi == int(self.timestamps_sec.shape[0])


@dataclass(frozen=True, eq=False)
class SourceItem:
    """One requested episode or segment, resolved against the lake."""

    index: int
    item_id: str
    episode: EpisodeRecord
    segment: SegmentAnnotation | None
    telemetry_uri: str
    timestep_sec: float
    step_lo: int
    step_hi: int
    row50_lo: int
    row50_hi: int
    frame_steps: I64
    """Stored step index of every frame of the ``fps`` grid inside the item (ascending)."""
    cameras: tuple[CameraSource, ...]
    array_shapes: Mapping[str, tuple[int, ...]]
    """Per-row shape of every exported 500 Hz array."""

    @property
    def n_steps(self) -> int:
        return self.step_hi - self.step_lo

    @property
    def n_frames(self) -> int:
        return int(self.frame_steps.shape[0])

    @property
    def window(self) -> tuple[float, float] | None:
        """``(start_sec, end_sec)`` of a segment item; ``None`` for a whole episode."""
        return None if self.segment is None else (self.segment.start_sec, self.segment.end_sec)


@dataclass(frozen=True, eq=False)
class ExportPlan:
    items: tuple[SourceItem, ...]
    n_episodes: int
    n_steps: int
    n_frames: int
    estimated_bytes: int
    notes: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class ItemTelemetry:
    """The rows of one item (private copies)."""

    time: F64  # shape: (T,)
    step_index: I64  # shape: (T,) index into the source episode's time axis
    arrays: Mapping[str, NDArray[np.float32]]  # name -> (T, ...)
    time_50hz: F64  # shape: (M,)
    canonical_50hz: NDArray[np.float32]  # shape: (M, 16)

    def nonfinite(self) -> dict[str, int]:
        """``array -> number of non-finite values`` over ALL rows of the item: ``time``, every
        500 Hz array (not only the rows of a video-rate grid) and ``canonical_50hz``. Only arrays
        that have any appear."""
        checked: list[tuple[str, NDArray[Any]]] = [
            ("time", self.time),
            *self.arrays.items(),
            ("canonical_50hz", self.canonical_50hz),
        ]
        found = {
            name: int(values.size - np.count_nonzero(np.isfinite(values)))
            for name, values in checked
        }
        return {name: count for name, count in found.items() if count}


# ----------------------------------------------------------------------------------- errors
def _too_large(cap: str, value: int, limit: int) -> ExportError:
    return ExportError(
        ExportErrorKind.too_large,
        "export_too_large",
        f"the selection needs {value} against the cap {cap}={limit}; select less",
    )


def _source_error(episode_id: str, code: str, what: str) -> ExportError:
    return ExportError(ExportErrorKind.source, code, f"episode {episode_id}: {what}")


@contextmanager
def source_errors(episode_id: str) -> Generator[None]:
    """Turn a failure while processing one episode's data into a typed, path-free
    :class:`ExportError`."""
    try:
        yield
    except ExportError:
        raise
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        CatalogError,
        AnnotationError,
        ValidationError,
    ) as exc:
        reason = f"the episode's data could not be processed ({type(exc).__name__})"
        raise _source_error(episode_id, "export_source_unreadable", reason) from exc


# ----------------------------------------------------------------------------------- locating
def _contained(uri: str, base_uri: str, *, directory: bool) -> Path | None:
    """The real path behind ``uri`` if it exists and stays inside ``base_uri``, else ``None``."""
    try:
        real = local_path_from_uri(uri).resolve(strict=True)
        base = local_path_from_uri(base_uri).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    if not (real.is_dir() if directory else real.is_file()):
        return None
    return real if real.is_relative_to(base) else None


def _locate(episode_id: str, lakes: Sequence[LakePaths]) -> tuple[LakePaths, Path] | None:
    for lake in lakes:
        found = _contained(lake.telemetry_zarr(episode_id), lake.episodes_root(), directory=True)
        if found is not None:
            return lake, found
    return None


def time_grid_steps(time_sec: F64, fps: float, timestep_sec: float) -> I64:
    """Step nearest to ``k / fps`` for ``k = 0 .. K-1``: the longest prefix within ``timestep/2``.

    Ties pick the earlier step (the rule of ``sim`` Pass 2, restated because L2 ``storage`` may
    not import ``sim``).
    """
    if time_sec.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    half = timestep_sec / 2.0
    k_max = max(0, math.floor((float(time_sec[-1]) + half) * fps + 1e-9))
    target = np.arange(k_max + 1, dtype=np.float64) / fps
    pos = np.searchsorted(time_sec, target, side="left")
    hi = np.minimum(pos, time_sec.shape[0] - 1)
    lo = np.maximum(pos - 1, 0)
    pick = np.where(np.abs(time_sec[lo] - target) <= np.abs(time_sec[hi] - target), lo, hi)
    valid = np.abs(time_sec[pick] - target) <= half + _BOUND_EPS_SEC
    n_valid = int(valid.shape[0]) if bool(valid.all()) else int(np.argmin(valid))
    return pick[:n_valid].astype(np.int64)


def _window_bounds(axis: F64, window: tuple[float, float] | None) -> tuple[int, int]:
    if window is None:
        return 0, int(axis.shape[0])
    lo = int(np.searchsorted(axis, window[0] - _ATOL_SEC, side="left"))
    hi = int(np.searchsorted(axis, window[1] - _ATOL_SEC, side="left"))
    return lo, max(lo, hi)


# ----------------------------------------------------------------------------------- planning
@dataclass(frozen=True, eq=False)
class _Video:
    camera: str
    path: Path
    timestamps_sec: F64
    steps: I64
    source_bytes: int


@dataclass(frozen=True, eq=False)
class _EpisodeSource:
    record: EpisodeRecord
    telemetry_uri: str
    timestep_sec: float
    time: F64
    array_shapes: Mapping[str, tuple[int, ...]]
    videos: tuple[_Video, ...]
    notes: tuple[str, ...]


def _read_video(
    reader: TelemetryReader, episode_id: str, camera: str, path: Path, fps: int, timestep: float
) -> _Video:
    stamps = reader.read_frame_timestamps(camera)
    time = reader.time
    if stamps.ndim != 1 or stamps.shape[0] < 1 or not bool((np.diff(stamps) > 0.0).all()):
        raise _source_error(
            episode_id, "invalid_frame_timestamps", f"{camera}: not strictly increasing"
        )
    steps = np.searchsorted(time, stamps, side="left").astype(np.int64)
    inside = steps < time.shape[0]
    if not (bool(inside.all()) and bool((time[steps] == stamps).all())):
        raise _source_error(
            episode_id,
            "invalid_frame_timestamps",
            f"{camera}: a frame timestamp is not a member of the stored time array",
        )
    ideal = np.arange(stamps.shape[0], dtype=np.float64) / fps
    if not bool((np.abs(stamps - ideal) <= timestep / 2.0 + _BOUND_EPS_SEC).all()):
        raise ExportError(
            ExportErrorKind.unprocessable,
            "fps_mismatch",
            f"episode {episode_id}: {camera} was not rendered at the export frame rate ({fps} fps)",
        )
    return _Video(camera, path, stamps, steps, path.stat().st_size)


def _load_episode(
    episode_id: str,
    lake: LakePaths,
    record: EpisodeRecord,
    cameras: Sequence[str],
    fps: int,
    include_video: bool,
) -> _EpisodeSource:
    uri = lake.telemetry_zarr(episode_id)
    notes: list[str] = []
    videos: list[_Video] = []
    with source_errors(episode_id), open_telemetry(uri) as reader:
        raw_step = reader.attrs.get("timestep_sec", TIMESTEP_SEC_DEFAULT)
        timestep = float(raw_step) if isinstance(raw_step, (int, float)) else math.nan
        if not (math.isfinite(timestep) and timestep > 0.0):
            raise _source_error(episode_id, "export_source_unreadable", "invalid timestep_sec")
        time = reader.time.copy()
        names = [*TELEMETRY_NAMES, *(n for n in ZARR_OPTIONAL_ARRAY_NAMES if reader.has_array(n))]
        # an empty window reads no chunk and reports the per-row shape of every array
        empty = reader.read_window(float(time[0]), float(time[0]), names)
        shapes = {name: tuple(int(d) for d in empty.arrays[name].shape[1:]) for name in names}
        if include_video:
            timed = set(reader.camera_names())
            for camera in cameras:
                path = _contained(
                    lake.video(episode_id, camera), lake.episodes_root(), directory=False
                )
                if path is None and camera not in timed:
                    continue
                if path is None or camera not in timed:
                    notes.append(
                        f"episode {episode_id}: {camera} has no complete video "
                        "(mp4 and frame timestamps); omitted"
                    )
                    continue
                videos.append(_read_video(reader, episode_id, camera, path, fps, timestep))
    if videos and any(
        not np.array_equal(v.timestamps_sec, videos[0].timestamps_sec) for v in videos[1:]
    ):
        raise _source_error(
            episode_id, "inconsistent_cameras", "the cameras have different frame timestamps"
        )
    return _EpisodeSource(record, uri, timestep, time, shapes, tuple(videos), tuple(notes))


def _plan_item(
    index: int,
    item_id: str,
    source: _EpisodeSource,
    segment: SegmentAnnotation | None,
    fps: int,
) -> SourceItem:
    window = None if segment is None else (segment.start_sec, segment.end_sec)
    step_lo, step_hi = _window_bounds(source.time, window)
    if step_hi <= step_lo:
        raise ExportError(
            ExportErrorKind.unprocessable,
            "empty_window",
            f"{item_id} selects no telemetry step",
        )
    # label of 50 Hz sample i is time[10 i] (``zarr_store.downsampled_time``)
    labels = source.time[::10][: source.time.shape[0] // 10]
    row50_lo, row50_hi = _window_bounds(labels, window)
    cameras: list[CameraSource] = []
    if source.videos:
        first = source.videos[0]
        frame_lo, frame_hi = _window_bounds(first.timestamps_sec, window)
        frame_steps = first.steps[frame_lo:frame_hi]
        if frame_hi > frame_lo:
            cameras = [
                CameraSource(v.camera, v.path, v.timestamps_sec, frame_lo, frame_hi, v.source_bytes)
                for v in source.videos
            ]
    else:
        grid = time_grid_steps(source.time, fps, source.timestep_sec)
        frame_lo, frame_hi = _window_bounds(source.time[grid], window)
        frame_steps = grid[frame_lo:frame_hi]
    return SourceItem(
        index=index,
        item_id=item_id,
        episode=source.record,
        segment=segment,
        telemetry_uri=source.telemetry_uri,
        timestep_sec=source.timestep_sec,
        step_lo=step_lo,
        step_hi=step_hi,
        row50_lo=row50_lo,
        row50_hi=row50_hi,
        frame_steps=np.array(frame_steps, dtype=np.int64, copy=True),
        cameras=tuple(cameras),
        array_shapes=source.array_shapes,
    )


def _estimated_bytes(item: SourceItem, fmt: ExportFormat) -> int:
    """Uncompressed numeric rows plus the size of every source video the item draws from."""
    row = sum(4 * math.prod(shape) for shape in item.array_shapes.values())
    videos = sum(c.source_bytes for c in item.cameras)
    if fmt is ExportFormat.lerobot_v3:
        return item.n_frames * (row + _LEROBOT_INDEX_BYTES) + videos
    rows50 = (item.row50_hi - item.row50_lo) * _ROW_50HZ_BYTES
    return item.n_steps * (row + _WINDOW_ATTRS_BYTES) + rows50 + videos


def _catalog_records(
    by_lake: Mapping[str, tuple[LakePaths, list[str]]],
) -> dict[str, EpisodeRecord]:
    records: dict[str, EpisodeRecord] = {}
    for lake, ids in by_lake.values():
        with source_errors(ids[0]):
            wanted = RangeFilter.model_validate({"field": "episode_id", "in": ids})
            for record in Catalog(lake).query_episodes([wanted]):
                records[record.episode_id] = record
    return records


def _segments_of(episode_id: str, lake: LakePaths) -> dict[str, SegmentAnnotation]:
    store = AnnotationStore(lake)
    if _contained(store.uri(episode_id), lake.episodes_root(), directory=False) is None:
        return {}
    with source_errors(episode_id):
        record = store.read(episode_id)
    return {} if record is None else {s.segment_id: s for s in record.segments}


def _check_expected(request: ExportRequest, segment: SegmentAnnotation) -> None:
    expected = request.expected_segments.get(segment.segment_id)
    if expected is None:
        return
    episode_id, start, end = expected
    if (
        episode_id != segment.episode_id
        or abs(start - segment.start_sec) > _ATOL_SEC
        or abs(end - segment.end_sec) > _ATOL_SEC
    ):
        raise ExportError(
            ExportErrorKind.conflict,
            "segment_stale",
            f"{segment.segment_id} differs between the search index and the lake; "
            "re-run `robosearch index`",
        )


def plan_export(
    request: ExportRequest,
    lake_roots: Sequence[str],
    *,
    cameras: Sequence[str],
    fps: int,
    limits: ExportLimits,
) -> ExportPlan:
    """Resolve ``request`` against the lakes and enforce the selection caps."""
    segments = bool(request.segment_ids)
    ids = request.segment_ids if segments else request.episode_ids
    if len(ids) > limits.max_items:
        raise _too_large("max_items", len(ids), limits.max_items)
    missing_code = "segment_not_found" if segments else "episode_not_found"

    def missing(item_id: str) -> ExportError:
        return ExportError(
            ExportErrorKind.not_found, missing_code, f"{item_id[:128]!r} is not in the lake"
        )

    episode_of: dict[str, str] = {}
    for item_id in ids:
        episode_id = item_id.split(":", 1)[0] if segments else item_id
        if not re.fullmatch(ULID_PATTERN, episode_id):
            raise missing(item_id)
        episode_of[item_id] = episode_id
    distinct = list(dict.fromkeys(episode_of.values()))
    if len(distinct) > limits.max_episodes:
        raise _too_large("max_episodes", len(distinct), limits.max_episodes)

    lakes = [LakePaths(root=uri_from_local_path(local_path_from_uri(r))) for r in lake_roots]
    located: dict[str, LakePaths] = {}
    by_lake: dict[str, tuple[LakePaths, list[str]]] = {}
    for item_id, episode_id in episode_of.items():
        if episode_id in located:
            continue
        found = _locate(episode_id, lakes)
        if found is None:
            raise missing(item_id)
        lake = found[0]
        located[episode_id] = lake
        by_lake.setdefault(lake.root, (lake, []))[1].append(episode_id)
    records = _catalog_records(by_lake)

    annotations: dict[str, dict[str, SegmentAnnotation]] = {}
    sources: dict[str, _EpisodeSource] = {}
    items: list[SourceItem] = []
    notes: list[str] = []
    steps = frames = estimate = 0
    for index, item_id in enumerate(ids):
        episode_id = episode_of[item_id]
        record = records.get(episode_id)
        if record is None:
            raise missing(item_id)
        segment: SegmentAnnotation | None = None
        if segments:
            if episode_id not in annotations:
                annotations[episode_id] = _segments_of(episode_id, located[episode_id])
            segment = annotations[episode_id].get(item_id)
            if segment is None:
                raise missing(item_id)
            _check_expected(request, segment)
        source = sources.get(episode_id)
        if source is None:
            source = _load_episode(
                episode_id, located[episode_id], record, cameras, fps, request.include_video
            )
            sources[episode_id] = source
            notes.extend(source.notes)
        item = _plan_item(index, item_id, source, segment, fps)
        steps += item.n_steps
        frames += item.n_frames
        estimate += _estimated_bytes(item, request.format)
        if steps > limits.max_steps:
            raise _too_large("max_steps", steps, limits.max_steps)
        if frames > limits.max_frames:
            raise _too_large("max_frames", frames, limits.max_frames)
        if estimate > limits.max_bytes:
            raise _too_large("max_bytes", estimate, limits.max_bytes)
        items.append(item)
    return ExportPlan(tuple(items), len(distinct), steps, frames, estimate, tuple(notes))


def read_item_telemetry(item: SourceItem) -> ItemTelemetry:
    """The 500 Hz and 50 Hz rows of ``item`` (read by ``time``, invariant 2)."""
    names = list(item.array_shapes)
    episode_id = item.episode.episode_id
    with source_errors(episode_id), open_telemetry(item.telemetry_uri) as reader:
        arrays: dict[str, Any] = {}
        if item.window is None:
            for name in names:
                arrays[name] = reader.read_array(name)
            time = reader.time.copy()
            canonical_50hz: Any = reader.read_array("canonical_50hz")
            time_50hz = time[::10][: time.shape[0] // 10].copy()
        else:
            window = reader.read_window(*item.window, names)
            arrays = dict(window.arrays)
            time = window.time
            small = reader.read_window_50hz(*item.window)
            canonical_50hz = small.arrays["canonical_50hz"]
            time_50hz = small.time
    rows = item.n_steps
    if time.shape[0] != rows or any(a.shape[0] != rows for a in arrays.values()):
        raise _source_error(episode_id, "export_source_unreadable", "the telemetry changed")
    return ItemTelemetry(
        time=time,
        step_index=np.arange(item.step_lo, item.step_hi, dtype=np.int64),
        arrays=arrays,
        time_50hz=time_50hz,
        canonical_50hz=canonical_50hz,
    )
