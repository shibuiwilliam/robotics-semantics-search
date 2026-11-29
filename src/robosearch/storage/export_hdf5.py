"""HDF5 export (schema ``robosearch-export-hdf5-v1``). A RoboSearch layout, not a standard.

L2 (``storage``). Layout inside the archive (``NNNNN`` = zero-padded ``item_index``; one *item* is
one requested episode or segment)::

    robosearch_export.json            manifest (written by the exporter)
    dataset.h5
      attrs: schema, n_items
      items/NNNNN/                    attrs: item_id, episode_id, metadata_json (identity, window,
                                      episode columns, segment captions/events), video_files_json
                                      (camera -> relative mp4 path)
        time                          float64 (T,)  ``data.time`` [s]
        step_index                    int64 (T,)    index into the source episode
        qpos qvel qacc ctrl act actuator_force sensordata canonical contact_summary
        [mocap_pos mocap_quat]        float32 (T, ...) exactly the stored per-step shapes
        time_50hz                     float64 (M,)
        canonical_50hz                float32 (M, 16)
        frame_timestamps_sec/<camera>  float64 (F,)  members of ``time``
        source_frame_index/<camera>    int64 (F,)
    videos/item-NNNNN/<camera>.mp4    H.264 yuv420p (see ``export_media``); videos are files beside
                                      the HDF5 file, not embedded

Non-empty datasets are gzip compressed. Values are exported as stored: this is an inspection
format, so a diverged or corrupted rollout is included and keeps its NaN/inf. The manifest records
``task_success``, ``failure_mode``, ``physics_stability_score`` and the non-finite counts of every
item; a training consumer must filter on them. Depth and segmentation stores are not exported.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from robosearch.storage.export_media import materialize_clip
from robosearch.storage.export_metadata import item_metadata, quality_facts
from robosearch.storage.export_source import SourceItem, read_item_telemetry
from robosearch.storage.export_types import Checkpoint, WriterOutput

__all__ = ["HDF5_FILE", "HDF5_SCHEMA", "write_hdf5_dataset"]

HDF5_SCHEMA: Final[str] = "robosearch-export-hdf5-v1"
HDF5_FILE: Final[str] = "dataset.h5"
_GZIP_LEVEL: Final[int] = 4


def _dataset(group: Any, name: str, data: NDArray[Any]) -> None:
    if data.size == 0:  # HDF5 filters need a non-empty chunk; zero-size arrays stay contiguous
        group.create_dataset(name, data=data)
    else:
        group.create_dataset(
            name, data=data, compression="gzip", compression_opts=_GZIP_LEVEL, shuffle=True
        )


def write_hdf5_dataset(
    root: Path, items: Sequence[SourceItem], *, fps: int, checkpoint: Checkpoint
) -> WriterOutput:
    """Write the layout of the module docstring under ``root``."""
    h5py: Any = importlib.import_module("h5py")
    root.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, JsonValue]] = []
    cameras: set[str] = set()
    with h5py.File(root / HDF5_FILE, "w") as handle:
        handle.attrs["schema"] = HDF5_SCHEMA
        handle.attrs["n_items"] = len(items)
        parent = handle.create_group("items")
        for item in items:
            data = read_item_telemetry(item)
            videos: dict[str, str] = {}
            handling: dict[str, JsonValue] = {}
            for source in item.cameras:
                relative = f"videos/item-{item.index:05d}/{source.camera}.mp4"
                info = materialize_clip(
                    source, root / relative, fps=fps, episode_id=item.episode.episode_id
                )
                videos[source.camera] = relative
                handling[source.camera] = info.handling
                cameras.add(source.camera)
            group = parent.create_group(f"{item.index:05d}")
            group.attrs["item_id"] = item.item_id
            group.attrs["episode_id"] = item.episode.episode_id
            group.attrs["metadata_json"] = json.dumps(
                item_metadata(item), sort_keys=True, ensure_ascii=False
            )
            group.attrs["video_files_json"] = json.dumps(videos, sort_keys=True)
            _dataset(group, "time", data.time)
            _dataset(group, "step_index", data.step_index)
            for name, values in data.arrays.items():
                _dataset(group, name, values)
            _dataset(group, "time_50hz", data.time_50hz)
            _dataset(group, "canonical_50hz", data.canonical_50hz)
            for source in item.cameras:
                _dataset(
                    group,
                    f"frame_timestamps_sec/{source.camera}",
                    np.asarray(source.timestamps_sec[source.lo : source.hi], dtype=np.float64),
                )
                _dataset(
                    group,
                    f"source_frame_index/{source.camera}",
                    np.arange(source.lo, source.hi, dtype=np.int64),
                )
            handle.flush()
            manifest.append(
                {
                    "item_index": item.index,
                    "item_id": item.item_id,
                    "episode_id": item.episode.episode_id,
                    "n_steps": item.n_steps,
                    "n_rows_50hz": int(data.time_50hz.shape[0]),
                    "n_frames": item.n_frames,
                    "videos": handling,
                    "array_shapes": {k: list(v) for k, v in item.array_shapes.items()},
                    **quality_facts(item, data),
                }
            )
            checkpoint()
    return WriterOutput(HDF5_SCHEMA, tuple(manifest), tuple(sorted(cameras)))
