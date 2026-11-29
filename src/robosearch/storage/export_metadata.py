"""The descriptive facts of an exported item, free of any machine path (invariant 14).

L2 (``storage``). The catalog row's URI columns (``mjcf_uri``, ``policy_checkpoint_uri``) are left
out (``mjcf_sha256`` and ``asset_manifest_sha256`` identify the model); a ``controller_params``
string that looks like a path or URI is replaced by ``<redacted>``.
"""

from __future__ import annotations

import json
import re
from typing import Final, cast

from pydantic import JsonValue

from robosearch.schemas.episode import EpisodeRecord
from robosearch.storage.export_source import ItemTelemetry, SourceItem

__all__ = [
    "EPISODE_FIELDS",
    "SEGMENT_FIELDS",
    "episode_metadata",
    "item_metadata",
    "quality_facts",
]

_DROPPED: Final[frozenset[str]] = frozenset(
    {"mjcf_uri", "policy_checkpoint_uri", "controller_params_json", "episode_id"}
)
EPISODE_FIELDS: Final[tuple[str, ...]] = tuple(
    name for name in EpisodeRecord.model_fields if name not in {*_DROPPED, "controller_params"}
)
"""Catalog columns copied into every export (plus ``controller_params_json``)."""

SEGMENT_FIELDS: Final[tuple[str, ...]] = (
    "segment_type",
    "phase_label",
    "auto_caption_en",
    "auto_caption_ja",
    "caption_source",
    "event_sequence_tokens",
)

_PATH_LIKE: Final[re.Pattern[str]] = re.compile(
    r"://|^\s*[/~]|[\s\"'=:(]/[^\s/]+/|^[A-Za-z]:\\|\\\\"
)


def _sanitized(value: JsonValue) -> JsonValue:
    if isinstance(value, str):
        return "<redacted>" if _PATH_LIKE.search(value) else value
    if isinstance(value, list):
        return [_sanitized(v) for v in value]
    if isinstance(value, dict):
        return {str(_sanitized(k)): _sanitized(v) for k, v in value.items()}
    return value


def episode_metadata(episode: EpisodeRecord) -> dict[str, JsonValue]:
    """The exportable catalog columns of one episode."""
    row = cast("dict[str, JsonValue]", episode.model_dump(mode="json"))
    out: dict[str, JsonValue] = {name: row[name] for name in EPISODE_FIELDS}
    out["controller_params_json"] = json.dumps(
        _sanitized(row["controller_params"]), sort_keys=True, separators=(",", ":")
    )
    return out


def quality_facts(item: SourceItem, data: ItemTelemetry) -> dict[str, JsonValue]:
    """What EVERY format records per item in the export manifest: the rollout outcomes of the
    episode (episode level, also for a segment) and the non-finite counts of the item's rows."""
    return {
        "task_success": item.episode.task_success,
        "failure_mode": item.episode.failure_mode.value,
        "physics_stability_score": item.episode.physics_stability_score,
        "nonfinite_values": dict(data.nonfinite()),
    }


def item_metadata(item: SourceItem) -> dict[str, JsonValue]:
    """Identity, window, counts, episode columns and (for a segment) its annotation text."""
    window = item.window
    segment: dict[str, JsonValue] = (
        {name: None for name in SEGMENT_FIELDS}
        if item.segment is None
        else cast(
            "dict[str, JsonValue]",
            item.segment.model_dump(mode="json", include=set(SEGMENT_FIELDS)),
        )
    )
    return {
        "item_index": item.index,
        "item_id": item.item_id,
        "kind": "episode" if item.segment is None else "segment",
        "episode_id": item.episode.episode_id,
        "segment_id": None if item.segment is None else item.segment.segment_id,
        "window_start_sec": None if window is None else window[0],
        "window_end_sec": None if window is None else window[1],
        "timestep_sec": item.timestep_sec,
        "n_steps": item.n_steps,
        "n_frames": item.n_frames,
        **episode_metadata(item.episode),
        **segment,
    }
