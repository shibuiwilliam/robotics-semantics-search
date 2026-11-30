"""Data-lake layout as ``StorageURI`` values (CLAUDE.md 4.1, invariant 14).

L2: imports ``schemas``, ``settings`` and ``storage.uri`` only. Pure path arithmetic; nothing
here touches the filesystem.

Layout under the lake root (``<data_dir>/lake`` by default, ``ROBOSEARCH_LAKE_URI`` may move it,
including to ``s3://bucket/prefix``; ADR-0015)::

    episodes/<episode_id>/telemetry.zarr          Tier-3 raw stream
    episodes/<episode_id>/ground_truth.json       deterministic event/annotation record
    episodes/<episode_id>/model.xml               exact MJCF used for the rollout
    episodes/<episode_id>/<camera>.mp4            RGB video  (kind "rgb")
    episodes/<episode_id>/<camera>_depth.zarr     16-bit mm depth (kind "depth")
    episodes/<episode_id>/<camera>_seg.zarr       segmentation ids (kind "seg")
    catalog/episodes.parquet                      Tier-1 episode catalog
    catalog/segments.parquet                      Tier-2 segment catalog
    lake-id                                       identity of a remote lake (run_manifest);
                                                  local lakes have none

Fixture mapping: ``tests/fixtures`` mirrors this tree with ``episodes/<ULID>/telemetry.zarr``
and ``ground_truth.json`` identical to the lake, but its catalog is human-readable JSON
(``catalog/episodes.json``, ``catalog/segments.json``) because Parquet is binary and
reviewable diffs matter for committed contracts. The lake always uses Parquet; the JSON/Parquet
pair differs only in file extension and encoding (see :func:`LakePaths.catalog_episodes`).
"""

from __future__ import annotations

import re
from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict

from robosearch.schemas import ULID_PATTERN
from robosearch.schemas.uri import StorageURI
from robosearch.settings import Settings
from robosearch.storage.uri import join

__all__ = ["CAMERA_PATTERN", "LakePaths", "VideoKind"]

VideoKind = Literal["rgb", "depth", "seg"]

CAMERA_PATTERN: Final[str] = r"^[a-z][a-z0-9_]{0,63}$"
"""Camera names (``wrist_cam``, ``third_person_cam``): lower-case identifiers, so a camera name
can never contain a separator, dot-segment or escape sequence."""

_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_CAMERA: Final[re.Pattern[str]] = re.compile(CAMERA_PATTERN)
_VIDEO_SUFFIX: Final[dict[str, str]] = {"rgb": ".mp4", "depth": "_depth.zarr", "seg": "_seg.zarr"}


class LakePaths(BaseModel):
    """Pure functions from ids to lake ``StorageURI`` values, anchored at ``root``."""

    model_config = ConfigDict(frozen=True)

    root: StorageURI

    @classmethod
    def from_settings(cls, settings: Settings) -> LakePaths:
        """Anchor at the active lake, ``settings.lake_root_uri`` (``ROBOSEARCH_LAKE_URI``, else
        ``file://<data_dir>/lake``). ``settings.lake_dir`` is only the local default."""
        return cls(root=settings.lake_root_uri)

    # ------------------------------------------------------------------ roots
    def episodes_root(self) -> StorageURI:
        return join(self.root, "episodes")

    def catalog_root(self) -> StorageURI:
        return join(self.root, "catalog")

    def lake_id(self) -> StorageURI:
        """``lake-id``: the random identity object of a remote lake (``storage.run_manifest``)."""
        return join(self.root, "lake-id")

    # --------------------------------------------------------------- episodes
    def episode_dir(self, episode_id: str) -> StorageURI:
        """``episodes/<episode_id>``; ``episode_id`` must match the ULID pattern."""
        if not _ULID.fullmatch(episode_id):
            raise ValueError(f"episode_id is not a valid ULID: {episode_id!r}")
        return join(self.episodes_root(), episode_id)

    def telemetry_zarr(self, episode_id: str) -> StorageURI:
        return join(self.episode_dir(episode_id), "telemetry.zarr")

    def ground_truth(self, episode_id: str) -> StorageURI:
        return join(self.episode_dir(episode_id), "ground_truth.json")

    def mjcf(self, episode_id: str) -> StorageURI:
        return join(self.episode_dir(episode_id), "model.xml")

    def video(self, episode_id: str, camera: str, kind: VideoKind = "rgb") -> StorageURI:
        """``<camera>.mp4`` (rgb), ``<camera>_depth.zarr`` (depth), ``<camera>_seg.zarr`` (seg)."""
        if kind not in get_args(VideoKind):
            raise ValueError(f"video kind must be one of {get_args(VideoKind)}, got {kind!r}")
        if not _CAMERA.fullmatch(camera):
            raise ValueError(f"camera must match {CAMERA_PATTERN}, got {camera!r}")
        return join(self.episode_dir(episode_id), camera + _VIDEO_SUFFIX[kind])

    # ---------------------------------------------------------------- catalog
    def catalog_episodes(self) -> StorageURI:
        """``catalog/episodes.parquet`` (fixtures: ``catalog/episodes.json``)."""
        return join(self.catalog_root(), "episodes.parquet")

    def catalog_segments(self) -> StorageURI:
        """``catalog/segments.parquet`` (fixtures: ``catalog/segments.json``)."""
        return join(self.catalog_root(), "segments.parquet")
