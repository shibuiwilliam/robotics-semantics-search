"""Parquet export (schema ``robosearch-export-parquet-v1``). A RoboSearch layout, not a standard.

L2 (``storage``). Layout inside the archive (``NNNNN`` = zero-padded ``item_index``; one *item* is
one requested episode or segment)::

    robosearch_export.json            manifest (written by the exporter)
    episodes.parquet                  one row per item: identity, window, episode columns (units in
                                      their suffixes), segment captions/events (null for whole
                                      episodes), relative file paths, videos
    telemetry/item-NNNNN.parquet      one row per 500 Hz step: item_index int32, step_index int64
                                      (index into the source episode), time_sec float64
                                      (``data.time``), then qpos qvel qacc ctrl act actuator_force
                                      sensordata canonical contact_summary [mocap_pos mocap_quat]
                                      as fixed_size_list<float32> (C order of the per-step shape;
                                      arrays of width 0 have no column)
    canonical_50hz/item-NNNNN.parquet item_index, time_sec, canonical_50hz fixed_size_list<float32>
    frames/item-NNNNN.parquet         (items with video) camera string, frame_index int32 (position
                                      in the exported clip), source_frame_index int32, time_sec
                                      float64 (the persisted frame timestamp: a member of the
                                      telemetry ``time_sec``)
    videos/item-NNNNN/<camera>.mp4    H.264 yuv420p (see ``export_media``)

Values are exported as stored: this is an inspection format, so a diverged or corrupted rollout
is included and keeps its NaN/inf. The manifest records ``task_success``, ``failure_mode``,
``physics_stability_score`` and the non-finite counts of every item; a training consumer must
filter on them. ``time_sec`` is the only sync key between the tables and the frames. Depth and
segmentation stores are not exported.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import JsonValue

from robosearch.storage.export_media import ClipInfo, materialize_clip
from robosearch.storage.export_metadata import item_metadata, quality_facts
from robosearch.storage.export_source import ItemTelemetry, SourceItem, read_item_telemetry
from robosearch.storage.export_table import (
    arrow,
    fixed_list_column,
    typed_column,
    write_table,
)
from robosearch.storage.export_types import Checkpoint, WriterOutput

__all__ = ["PARQUET_SCHEMA", "write_parquet_dataset"]

PARQUET_SCHEMA: Final[str] = "robosearch-export-parquet-v1"

_INT64: Final[frozenset[str]] = frozenset({"n_steps", "n_frames", "random_seed"})
_FLOAT64: Final[frozenset[str]] = frozenset(
    {
        "window_start_sec",
        "window_end_sec",
        "timestep_sec",
        "object_mass_kg",
        "surface_friction",
        "gravity_mps2",
        "disturbance_force_n",
        "duration_sec",
        "total_energy_j",
        "physics_stability_score",
    }
)
_BOOL: Final[frozenset[str]] = frozenset({"task_success", "rendered"})


def _item_type(name: str) -> Any:
    pa = arrow()
    if name == "item_index":
        return pa.int32()
    if name in _INT64:
        return pa.int64()
    if name in _FLOAT64:
        return pa.float64()
    if name in _BOOL:
        return pa.bool_()
    return pa.string()


def _write_telemetry(path: Path, item: SourceItem, data: ItemTelemetry) -> list[str]:
    """Write the 500 Hz table; returns the arrays of width 0 (they get no column)."""
    pa = arrow()
    rows = data.time.shape[0]
    columns: dict[str, Any] = {
        "item_index": typed_column(np.full(rows, item.index, dtype=np.int32), pa.int32()),
        "step_index": typed_column(data.step_index, pa.int64()),
        "time_sec": typed_column(data.time, pa.float64()),
    }
    empty: list[str] = []
    for name, values in data.arrays.items():
        width = math.prod(values.shape[1:])
        if width == 0:
            empty.append(name)
            continue
        columns[name] = fixed_list_column(values.reshape(rows, width), "float32")
    write_table(path, columns)
    return empty


def _write_canonical(path: Path, item: SourceItem, data: ItemTelemetry) -> None:
    pa = arrow()
    rows = data.time_50hz.shape[0]
    write_table(
        path,
        {
            "item_index": typed_column(np.full(rows, item.index, dtype=np.int32), pa.int32()),
            "time_sec": typed_column(data.time_50hz, pa.float64()),
            "canonical_50hz": fixed_list_column(data.canonical_50hz, "float32"),
        },
    )


def _write_frames(path: Path, item: SourceItem) -> None:
    pa = arrow()
    camera: list[str] = []
    frame: list[int] = []
    source: list[int] = []
    stamps: list[float] = []
    for clip in item.cameras:
        camera.extend([clip.camera] * clip.n_frames)
        frame.extend(range(clip.n_frames))
        source.extend(range(clip.lo, clip.hi))
        stamps.extend(clip.timestamps_sec[clip.lo : clip.hi].tolist())
    write_table(
        path,
        {
            "camera": typed_column(camera, pa.string()),
            "frame_index": typed_column(frame, pa.int32()),
            "source_frame_index": typed_column(source, pa.int32()),
            "time_sec": typed_column(stamps, pa.float64()),
        },
    )


def write_parquet_dataset(
    root: Path, items: Sequence[SourceItem], *, fps: int, checkpoint: Checkpoint
) -> WriterOutput:
    """Write the layout of the module docstring under ``root``."""
    pa = arrow()
    rows: list[dict[str, Any]] = []
    manifest: list[dict[str, JsonValue]] = []
    cameras: set[str] = set()
    for item in items:
        stem = f"item-{item.index:05d}"
        data = read_item_telemetry(item)
        telemetry = f"telemetry/{stem}.parquet"
        canonical = f"canonical_50hz/{stem}.parquet"
        empty = _write_telemetry(root / telemetry, item, data)
        _write_canonical(root / canonical, item, data)
        clips: list[tuple[str, ClipInfo]] = []
        for source in item.cameras:
            relative = f"videos/{stem}/{source.camera}.mp4"
            info = materialize_clip(
                source, root / relative, fps=fps, episode_id=item.episode.episode_id
            )
            clips.append((relative, info))
            cameras.add(source.camera)
        frames: str | None = None
        if item.cameras:
            frames = f"frames/{stem}.parquet"
            _write_frames(root / frames, item)
        rows.append(
            {
                **item_metadata(item),
                "telemetry_path": telemetry,
                "canonical_50hz_path": canonical,
                "frames_path": frames,
                "videos": [
                    {
                        "camera": info.camera,
                        "path": relative,
                        "handling": info.handling,
                        "width": info.probe.width,
                        "height": info.probe.height,
                        "n_frames": info.probe.n_frames,
                    }
                    for relative, info in clips
                ],
            }
        )
        manifest.append(
            {
                "item_index": item.index,
                "item_id": item.item_id,
                "episode_id": item.episode.episode_id,
                "n_steps": item.n_steps,
                "n_rows_50hz": int(data.time_50hz.shape[0]),
                "n_frames": item.n_frames,
                "videos": {info.camera: info.handling for _, info in clips},
                "array_shapes": {k: list(v) for k, v in item.array_shapes.items()},
                "empty_arrays": list(empty),
                **quality_facts(item, data),
            }
        )
        checkpoint()

    video_type = pa.list_(
        pa.struct(
            [
                ("camera", pa.string()),
                ("path", pa.string()),
                ("handling", pa.string()),
                ("width", pa.int32()),
                ("height", pa.int32()),
                ("n_frames", pa.int64()),
            ]
        )
    )
    columns: dict[str, Any] = {}
    for name in rows[0]:
        kind = video_type if name == "videos" else _item_type(name)
        columns[name] = typed_column([row[name] for row in rows], kind)
    write_table(root / "episodes.parquet", columns)
    return WriterOutput(PARQUET_SCHEMA, tuple(manifest), tuple(sorted(cameras)))
