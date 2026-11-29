"""LeRobotDataset **v3.0-style** export.

Format record
    ``codebase_version``: ``v3.0``.
    Source: https://github.com/huggingface/lerobot (``main`` branch, no pinned commit),
    https://huggingface.co/docs/lerobot/lerobot-dataset-v3 and
    https://huggingface.co/datasets/lerobot/pusht (``meta/info.json``, ``meta/stats.json``).
    Retrieval date: 2026-11-29, as recorded in ``docs/reference-lerobot-v3.md``, which this module
    follows (it was not fetched again while implementing).

**No compatibility with the ``lerobot`` package is claimed.** It is not a dependency and nothing
here was loaded with it.

UNVERIFIED points of the reference (a reader may disagree with each of them)
    1. the field list of the video ``info`` dict (``video.height`` ... ``is_depth_map``) and the key
       name ``info`` (the pusht sample says ``video_info``);
    2. the ``/`` separator of the ``stats/<feature>/<stat>`` columns of ``meta/episodes``;
    3. the Arrow types of the ``meta/episodes`` columns (the writer there infers them);
    4. the layout of ``meta/tasks.parquet`` (a pandas index named ``task``);
    5. the reader's row selection code was not read, ``video_utils.py`` only in summary, no pusht
       parquet file was read and no conformance check was made;
    6. reader support for H.264 video (the upstream writer's default is AV1, ``libsvtav1``, g=2).

UNVERIFIED choices of this module (not stated by the reference)
    7. ``names`` as a flat list of strings (``null`` for the default features);
    8. a ``float64`` feature (``observation.sim_time_sec``);
    9. one video file per episode and camera (``file k`` = episode ``k``, so ``from_timestamp`` is
       always 0);
    10. statistics: population standard deviation, linear quantiles for numbers and nearest-rank
        quantiles for pixels, image statistics over ALL frames (the upstream writer samples),
        dataset statistics computed over all rows (not aggregated from the episode statistics);
    11. data parquet without the Hugging Face ``datasets`` schema metadata;
    12. the extra file ``robosearch_export.json`` at the dataset root.

Mapping (one requested episode or segment = one LeRobot episode, in request order)
    * Frames are the ``fps`` grid: row ``k`` is the stored 500 Hz step of video frame ``k`` (its
      persisted ``frame_timestamps_sec``, or without video the step nearest to ``k / fps``).
      ``timestamp = frame_index / fps`` is episode-relative as the format requires; the exact
      ``data.time`` of the row is ``observation.sim_time_sec`` (it differs from
      ``window start + timestamp`` by at most about one frame period for a segment and
      ``timestep / 2`` for a whole episode).
    * ``action`` = ``ctrl`` (the actuator command stored AT that step, not a next-state target);
      ``observation.state`` = the full ``qpos`` (it contains the simulated object pose, which a
      real robot would not observe); ``observation.velocity`` / ``.acceleration`` /
      ``.activation`` / ``.effort`` / ``.sensor`` = ``qvel`` / ``qacc`` / ``act`` /
      ``actuator_force`` / ``sensordata``; ``observation.canonical`` and
      ``observation.contact_summary``; mocap arrays flattened. Arrays of width 0 are left out.
      Shape-(1,) features are scalar columns, others fixed-size lists. No filtering or
      resampling filter is applied (point samples of the 500 Hz signals).
    * ``observation.images.<camera>``: H.264 yuv420p, declared per feature. Whole episodes are byte
      copies of the lake video; segment windows are re-encoded once (``export_media``). H.264 is
      kept instead of transcoding to AV1: whole episodes stay lossless with respect to the stored
      data, and the codec is recorded in ``info.json``; random access is slower than with g=2
      (the stored GOP is 15).
    * The task string is ``task_type`` with ``_`` replaced by spaces.
    * Refused (422): different robot models or feature shapes in one dataset, an item without a
      single frame, and every CORRUPTED item (this format is training data; CLAUDE.md 1.3: 0%
      corrupted rollouts). Only the cameras EVERY item has are exported; the others are named in
      the manifest notes.

Corrupted rollouts (ADR-0009 D3; the whole request is refused, nothing is published)
    * ``corrupted_rollout``: the episode has ``failure_mode == divergence`` or
      ``physics_stability_score < corrupt_stability_below``. The threshold is the caller's (L6
      reads ``rules.training_data_mining`` of ``configs/ltr/labels.yaml``; it is not copied here).
      A segment inherits both facts from its episode.
    * ``non_finite_data``: a non-finite value ANYWHERE in the item's window at 500 Hz (every array,
      also rows between two video frames, which this format would not carry) or in its
      ``canonical_50hz`` rows.
    A failed but physically valid rollout (``task_success`` false) is not corrupted; the manifest
    records ``task_success``, ``failure_mode``, ``physics_stability_score`` and the non-finite
    counts of every item.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.raw import CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS
from robosearch.storage.export_media import (
    VIDEO_CODEC,
    VIDEO_PIX_FMT,
    channel_histograms,
    materialize_clip,
)
from robosearch.storage.export_metadata import quality_facts
from robosearch.storage.export_source import SourceItem, read_item_telemetry
from robosearch.storage.export_table import (
    arrow,
    fixed_list_column,
    pandas_index_metadata,
    typed_column,
    write_table,
    write_tables,
)
from robosearch.storage.export_types import (
    Checkpoint,
    ExportError,
    ExportErrorKind,
    WriterOutput,
)

__all__ = [
    "CHUNKS_SIZE",
    "CODEBASE_VERSION",
    "DATA_FILES_SIZE_MB",
    "DATA_PATH",
    "LEROBOT_SCHEMA",
    "QUANTILES",
    "VIDEO_FILES_SIZE_MB",
    "VIDEO_PATH",
    "chunk_and_file",
    "corruption_reasons",
    "video_key",
    "write_lerobot_dataset",
]

CODEBASE_VERSION: Final[str] = "v3.0"
LEROBOT_SCHEMA: Final[str] = "lerobot-v3.0-style"
CHUNKS_SIZE: Final[int] = 1000
DATA_FILES_SIZE_MB: Final[int] = 100
VIDEO_FILES_SIZE_MB: Final[int] = 200
DATA_PATH: Final[str] = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH: Final[str] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH: Final[str] = "meta/episodes/chunk-000/file-000.parquet"
QUANTILES: Final[tuple[tuple[str, float], ...]] = (
    ("q01", 0.01),
    ("q10", 0.10),
    ("q50", 0.50),
    ("q90", 0.90),
    ("q99", 0.99),
)

_LISTED_ITEMS: Final[int] = 5
"""Corrupted items named in a refusal (the count covers all of them)."""
_SIM_TIME: Final[str] = "observation.sim_time_sec"
_SOURCES: Final[tuple[tuple[str, str], ...]] = (
    ("observation.state", "qpos"),
    ("action", "ctrl"),
    ("observation.velocity", "qvel"),
    ("observation.acceleration", "qacc"),
    ("observation.activation", "act"),
    ("observation.effort", "actuator_force"),
    ("observation.sensor", "sensordata"),
    ("observation.canonical", "canonical"),
    ("observation.contact_summary", "contact_summary"),
    ("observation.mocap_pos", "mocap_pos"),
    ("observation.mocap_quat", "mocap_quat"),
)
_DEFAULT_FEATURES: Final[tuple[tuple[str, str], ...]] = (
    ("timestamp", "float32"),
    ("frame_index", "int64"),
    ("episode_index", "int64"),
    ("index", "int64"),
    ("task_index", "int64"),
)


@dataclass(frozen=True, slots=True)
class _Feature:
    key: str
    source: str | None  # the 500 Hz array (``None``: sim time or a default feature)
    dtype: str
    width: int


def chunk_and_file(index: int) -> tuple[int, int]:
    """``(chunk_index, file_index)`` of file number ``index`` (reference: Version and layout)."""
    return index // CHUNKS_SIZE, index % CHUNKS_SIZE


def video_key(camera: str) -> str:
    return f"observation.images.{camera}"


def _names(source: str, width: int) -> list[str]:
    if source == "canonical" and width == len(CANONICAL_CHANNELS):
        return list(CANONICAL_CHANNELS)
    if source == "contact_summary" and width == len(CONTACT_SUMMARY_COLUMNS):
        return list(CONTACT_SUMMARY_COLUMNS)
    return [f"{source}_{i}" for i in range(width)]


def _incompatible(detail: str) -> ExportError:
    return ExportError(ExportErrorKind.unprocessable, "incompatible_episodes", detail)


def _check_compatible(items: Sequence[SourceItem]) -> None:
    robots = sorted({i.episode.robot_model for i in items})
    if len(robots) > 1:
        raise _incompatible(
            f"one LeRobot dataset holds one robot; the selection has {', '.join(robots[:5])}"
        )
    shapes = dict(items[0].array_shapes)
    for item in items:
        if dict(item.array_shapes) != shapes:
            raise _incompatible(
                f"{item.item_id} has other array shapes than {items[0].item_id}; "
                "export them separately"
            )
        if item.n_frames < 1:
            raise ExportError(
                ExportErrorKind.unprocessable,
                "empty_window",
                f"{item.item_id} holds no frame of the video-rate grid",
            )


def corruption_reasons(item: SourceItem, stability_below: float) -> tuple[str, ...]:
    """Why the episode of ``item`` is a corrupted rollout (ADR-0009 D3; empty: it is not)."""
    reasons: list[str] = []
    if item.episode.failure_mode is FailureMode.divergence:
        reasons.append("failure_mode=divergence")
    score = item.episode.physics_stability_score
    if not score >= stability_below:  # a NaN score counts as corrupted: this is a safety floor
        reasons.append(f"physics_stability_score={score!r} < {stability_below!r}")
    return tuple(reasons)


def _check_uncorrupted(items: Sequence[SourceItem], stability_below: float) -> None:
    """Refuse from the catalog facts alone, before any telemetry or video is processed."""
    found = [(i.item_id, r) for i in items if (r := corruption_reasons(i, stability_below))]
    if not found:
        return
    listed = "; ".join(f"{item_id} ({', '.join(r)})" for item_id, r in found[:_LISTED_ITEMS])
    more = len(found) - _LISTED_ITEMS
    raise ExportError(
        ExportErrorKind.unprocessable,
        "corrupted_rollout",
        f"{len(found)} of {len(items)} items are corrupted rollouts and are not exported as "
        f"training data: {listed}{f'; and {more} more' if more > 0 else ''}",
    )


def _features(item: SourceItem) -> list[_Feature]:
    found: list[_Feature] = []
    for key, source in _SOURCES:
        shape = item.array_shapes.get(source)
        if shape is None:
            continue
        width = math.prod(shape)
        if width > 0:
            found.append(_Feature(key, source, "float32", width))
    found.append(_Feature(_SIM_TIME, None, "float64", 1))
    found.extend(_Feature(key, None, dtype, 1) for key, dtype in _DEFAULT_FEATURES)
    return found


# ------------------------------------------------------------------------------------ statistics
def _numeric_stats(values: NDArray[Any]) -> dict[str, Any]:
    """Per-column statistics of ``(N, W)`` finite values."""
    x = values.astype(np.float64)
    stats: dict[str, Any] = {
        "min": x.min(axis=0).tolist(),
        "max": x.max(axis=0).tolist(),
        "mean": x.mean(axis=0).tolist(),
        "std": x.std(axis=0).tolist(),
        "count": [int(x.shape[0])],
    }
    levels = np.quantile(x, [q for _, q in QUANTILES], axis=0)
    for row, (name, _) in zip(levels, QUANTILES, strict=True):
        stats[name] = row.tolist()
    return stats


def _per_channel(values: NDArray[np.float64]) -> list[list[list[float]]]:
    return [[[float(v)]] for v in values]  # shape (3, 1, 1)


def _image_stats(histograms: NDArray[np.int64], n_frames: int) -> dict[str, Any]:
    """Per RGB channel statistics, pixel values divided by 255, from ``(3, 256)`` counts."""
    levels = np.arange(256, dtype=np.float64) / 255.0
    weights = histograms.astype(np.float64)
    total = weights.sum(axis=1)
    mean = (weights @ levels) / total
    variance = np.maximum((weights @ (levels**2)) / total - mean**2, 0.0)
    present: NDArray[np.bool_] = histograms > 0
    cumulative: NDArray[np.float64] = np.cumsum(weights, axis=1)
    stats: dict[str, Any] = {
        "min": _per_channel(levels[np.argmax(present, axis=1)]),
        "max": _per_channel(levels[255 - np.argmax(present[:, ::-1], axis=1)]),
        "mean": _per_channel(mean),
        "std": _per_channel(np.sqrt(variance)),
        "count": [int(n_frames)],
    }
    for name, q in QUANTILES:
        # nearest rank: the smallest pixel value whose cumulative count reaches q * total
        ranks = np.argmax(cumulative >= q * total[:, None], axis=1)
        stats[name] = _per_channel(levels[ranks])
    return stats


def _stats_columns(rows: Sequence[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """``stats/<feature>/<stat>`` columns (one value per episode)."""
    pa = arrow()
    columns: dict[str, Any] = {}
    for key, stats in rows[0].items():
        image = key.startswith("observation.images.")
        for stat in stats:
            if stat == "count":
                kind = pa.list_(pa.int64())
            elif image:
                kind = pa.list_(pa.list_(pa.list_(pa.float64())))
            else:
                kind = pa.list_(pa.float64())
            columns[f"stats/{key}/{stat}"] = typed_column([r[key][stat] for r in rows], kind)
    return columns


# ------------------------------------------------------------------------------------ writing
def _data_columns(features: Sequence[_Feature], values: dict[str, NDArray[Any]]) -> dict[str, Any]:
    pa = arrow()
    columns: dict[str, Any] = {}
    for feature in features:
        block = values[feature.key]
        if feature.width == 1:
            columns[feature.key] = typed_column(block[:, 0], getattr(pa, feature.dtype)())
        else:
            columns[feature.key] = fixed_list_column(block, feature.dtype)
    return columns


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_lerobot_dataset(
    root: Path,
    items: Sequence[SourceItem],
    *,
    fps: int,
    checkpoint: Checkpoint,
    corrupt_stability_below: float,
) -> WriterOutput:
    """Write a LeRobotDataset v3.0-style tree under ``root`` (see the module docstring).

    ``corrupt_stability_below``: episodes with a lower ``physics_stability_score`` are refused.
    """
    pa = arrow()
    _check_compatible(items)
    _check_uncorrupted(items, corrupt_stability_below)
    features = _features(items[0])
    cameras = [
        c.camera
        for c in items[0].cameras
        if all(any(o.camera == c.camera for o in item.cameras) for item in items)
    ]
    omitted = sorted({c.camera for item in items for c in item.cameras} - set(cameras))
    notes = (
        (f"cameras not present in every item are not exported: {', '.join(omitted)}",)
        if omitted
        else ()
    )

    tasks: dict[str, int] = {}
    video_shapes: dict[str, tuple[int, int]] = {}
    all_values: dict[str, list[NDArray[Any]]] = {f.key: [] for f in features}
    histograms = {c: np.zeros((3, 256), dtype=np.int64) for c in cameras}
    episode_rows: list[dict[str, Any]] = []
    episode_stats: list[dict[str, dict[str, Any]]] = []
    manifest: list[dict[str, JsonValue]] = []
    pending: list[dict[str, Any]] = []  # row groups of the open data file
    pending_bytes = 0
    data_file = 0
    offset = 0

    def flush() -> None:
        chunk, file = chunk_and_file(data_file)
        write_tables(root / DATA_PATH.format(chunk_index=chunk, file_index=file), pending)

    for episode_index, item in enumerate(items):
        data = read_item_telemetry(item)
        # the WHOLE 500 Hz window, not only the frame rows written below
        nonfinite = data.nonfinite()
        if nonfinite:
            counts_text = ", ".join(f"{name}: {n}" for name, n in nonfinite.items())
            raise ExportError(
                ExportErrorKind.unprocessable,
                "non_finite_data",
                f"{item.item_id} has non-finite values at 500 Hz ({counts_text}); a diverged or "
                "corrupted rollout is not exported as training data",
            )
        rows = item.frame_steps - item.step_lo
        length = int(rows.shape[0])
        task = item.episode.task_type.replace("_", " ")
        task_index = tasks.setdefault(task, len(tasks))
        values: dict[str, NDArray[Any]] = {}
        defaults: dict[str, NDArray[Any]] = {
            "timestamp": (np.arange(length, dtype=np.float64) / fps).astype(np.float32),
            "frame_index": np.arange(length, dtype=np.int64),
            "episode_index": np.full(length, episode_index, dtype=np.int64),
            "index": np.arange(offset, offset + length, dtype=np.int64),
            "task_index": np.full(length, task_index, dtype=np.int64),
        }
        for feature in features:
            if feature.source is not None:
                block = data.arrays[feature.source][rows].reshape(length, feature.width)
            elif feature.key == _SIM_TIME:
                block = data.time[rows].reshape(length, 1)
            else:
                block = defaults[feature.key].reshape(length, 1)
            values[feature.key] = block
            all_values[feature.key].append(block)
        stats = {f.key: _numeric_stats(values[f.key]) for f in features}

        row: dict[str, Any] = {
            "episode_index": episode_index,
            "tasks": [task],
            "length": length,
            "dataset_from_index": offset,
            "dataset_to_index": offset + length,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        handling: dict[str, JsonValue] = {}
        for camera in cameras:
            source = next(c for c in item.cameras if c.camera == camera)
            if source.n_frames != length:
                raise ExportError(
                    ExportErrorKind.source,
                    "video_frame_mismatch",
                    f"episode {item.episode.episode_id}: {camera} frames differ from the rows",
                )
            key = video_key(camera)
            chunk, file = chunk_and_file(episode_index)
            path = root / VIDEO_PATH.format(video_key=key, chunk_index=chunk, file_index=file)
            info = materialize_clip(source, path, fps=fps, episode_id=item.episode.episode_id)
            shape = (info.probe.height, info.probe.width)
            if video_shapes.setdefault(camera, shape) != shape:
                raise _incompatible(f"{camera} has different frame sizes across the selection")
            counts = channel_histograms(path, length, fps=fps, episode_id=item.episode.episode_id)
            histograms[camera] += counts
            stats[key] = _image_stats(counts, length)
            row[f"videos/{key}/chunk_index"] = chunk
            row[f"videos/{key}/file_index"] = file
            row[f"videos/{key}/from_timestamp"] = 0.0
            row[f"videos/{key}/to_timestamp"] = length / fps
            handling[camera] = info.handling

        columns = _data_columns(features, values)
        size = sum(int(v.nbytes) for v in values.values())
        if pending and pending_bytes + size > DATA_FILES_SIZE_MB * 1024 * 1024:
            flush()
            pending.clear()
            pending_bytes = 0
            data_file += 1
        row["data/chunk_index"], row["data/file_index"] = chunk_and_file(data_file)
        pending.append(columns)
        pending_bytes += size
        episode_rows.append(row)
        episode_stats.append(stats)
        offset += length
        manifest.append(
            {
                "item_index": item.index,
                "episode_index": episode_index,
                "item_id": item.item_id,
                "episode_id": item.episode.episode_id,
                "n_steps": item.n_steps,
                "n_frames": length,
                "sim_time_first_sec": float(data.time[rows[0]]),
                "sim_time_last_sec": float(data.time[rows[-1]]),
                "videos": handling,
                **quality_facts(item, data),
            }
        )
        checkpoint()
    flush()

    # meta/episodes
    episode_columns: dict[str, Any] = {}
    for name in episode_rows[0]:
        column = [r[name] for r in episode_rows]
        if name == "tasks":
            kind = pa.list_(pa.string())
        elif name.endswith("_timestamp"):
            kind = pa.float64()
        else:
            kind = pa.int64()
        episode_columns[name] = typed_column(column, kind)
    episode_columns.update(_stats_columns(episode_stats))
    write_table(root / EPISODES_PATH, episode_columns)

    # meta/tasks.parquet
    write_table(
        root / "meta" / "tasks.parquet",
        {
            "task_index": typed_column(list(tasks.values()), pa.int64()),
            "task": typed_column(list(tasks), pa.string()),
        },
        metadata=pandas_index_metadata(
            "task", [("task_index", "int64", "int64"), ("task", "unicode", "object")]
        ),
    )

    # meta/stats.json
    dataset_stats: dict[str, Any] = {
        f.key: _numeric_stats(np.concatenate(all_values[f.key], axis=0)) for f in features
    }
    for camera in cameras:
        dataset_stats[video_key(camera)] = _image_stats(histograms[camera], offset)
    _write_json(root / "meta" / "stats.json", dataset_stats)

    # meta/info.json
    declared: dict[str, Any] = {}
    for camera in cameras:
        height, width = video_shapes[camera]
        declared[video_key(camera)] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channel"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": VIDEO_CODEC,
                "video.pix_fmt": VIDEO_PIX_FMT,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
                "is_depth_map": False,
            },
        }
    for feature in features:
        default = any(feature.key == key for key, _ in _DEFAULT_FEATURES)
        if default:
            names: list[str] | None = None
        elif feature.source is None:
            names = ["sim_time_sec"]
        else:
            names = _names(feature.source, feature.width)
        declared[feature.key] = {"dtype": feature.dtype, "shape": [feature.width], "names": names}
    _write_json(
        root / "meta" / "info.json",
        {
            "codebase_version": CODEBASE_VERSION,
            "fps": fps,
            "features": declared,
            "total_episodes": len(items),
            "total_frames": offset,
            "total_tasks": len(tasks),
            "chunks_size": CHUNKS_SIZE,
            "data_files_size_in_mb": DATA_FILES_SIZE_MB,
            "video_files_size_in_mb": VIDEO_FILES_SIZE_MB,
            "data_path": DATA_PATH,
            "video_path": VIDEO_PATH if cameras else None,
            "robot_type": items[0].episode.robot_model,
            "splits": {"train": f"0:{len(items)}"},
        },
    )
    return WriterOutput(
        LEROBOT_SCHEMA,
        tuple(manifest),
        tuple(sorted(cameras)),
        notes,
        {
            "codebase_version": CODEBASE_VERSION,
            "lerobot_compatibility": "not verified",
            "refused_as_corrupted": {
                "failure_mode": FailureMode.divergence.value,
                "physics_stability_score_below": corrupt_stability_below,
                "non_finite_values": "anywhere in the item window",
            },
        },
    )
