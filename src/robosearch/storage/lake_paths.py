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
    episodes/<episode_id>/er/<partition_id>.json  embodied-reasoning record (ADR-0023 D-5)
    episodes/<episode_id>/er/<partition_id>.plan.json  lifted ER plan of that partition (A-22)
    agent/<partition_id>/<task_id>__<arm>.json    ER agent trace record (ADR-0023 A-21)
    agent_attempts/<attempt_key>/frames_<W>x<H>/  frames of one agent attempt (A-21)
    agent_sealed/<attempt_key>.json               sealed physics outcome of an attempt (A-18, A-21)
    agent_initial/<scene_key>/frames_<W>x<H>/     initial frame ``I0`` of a scene, no rollout (A-21)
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
from robosearch.schemas.er import PARTITION_ID_PATTERN
from robosearch.schemas.uri import StorageURI
from robosearch.settings import Settings
from robosearch.storage.uri import join

__all__ = ["AGENT_TASK_ID_PATTERN", "CAMERA_PATTERN", "LakePaths", "VideoKind"]

VideoKind = Literal["rgb", "depth", "seg"]

CAMERA_PATTERN: Final[str] = r"^[a-z][a-z0-9_]{0,63}$"
"""Camera names (``wrist_cam``, ``third_person_cam``): lower-case identifiers, so a camera name
can never contain a separator, dot-segment or escape sequence."""

_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_CAMERA: Final[re.Pattern[str]] = re.compile(CAMERA_PATTERN)
_PARTITION: Final[re.Pattern[str]] = re.compile(PARTITION_ID_PATTERN)
AGENT_TASK_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
"""Agent task ids (``schemas.er`` ``ERAgentTraceRecord.task_id``): no separator or dot segment."""
_AGENT_TASK: Final[re.Pattern[str]] = re.compile(AGENT_TASK_ID_PATTERN)
_ATTEMPT_KEY: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_VIDEO_SUFFIX: Final[dict[str, str]] = {"rgb": ".mp4", "depth": "_depth.zarr", "seg": "_seg.zarr"}


def _check_attempt_key(attempt_key: str) -> None:
    if not _ATTEMPT_KEY.fullmatch(attempt_key):
        raise ValueError("attempt_key must be 64 lower-case hex digits")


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

    def er_dir(self, episode_id: str) -> StorageURI:
        """``episodes/<episode_id>/er``: the embodied-reasoning records of one episode."""
        return join(self.episode_dir(episode_id), "er")

    def er_record(self, episode_id: str, partition_id: str) -> StorageURI:
        """``episodes/<episode_id>/er/<partition_id>.json``; ``partition_id`` must match
        ``PARTITION_ID_PATTERN`` (``<model-slug>__<prompt_version>__<options_hash8>``)."""
        if not _PARTITION.fullmatch(partition_id):
            raise ValueError(f"partition_id is not a valid ER partition id: {partition_id!r}")
        return join(self.er_dir(episode_id), f"{partition_id}.json")

    def er_plan_record(self, episode_id: str, partition_id: str) -> StorageURI:
        """``episodes/<episode_id>/er/<partition_id>.plan.json``: the lifted plan of the ER record
        of the same partition (``ERPlanRecord``, ADR-0023 A-22)."""
        if not _PARTITION.fullmatch(partition_id):
            raise ValueError(f"partition_id is not a valid ER partition id: {partition_id!r}")
        return join(self.er_dir(episode_id), f"{partition_id}.plan.json")

    def er_frames_dir(self, episode_id: str) -> StorageURI:
        """``episodes/<episode_id>/er_frames``: derived keyframe sets and Pass 0 scene facts."""
        return join(self.episode_dir(episode_id), "er_frames")

    # ------------------------------------------------------------ ER agent (E1)
    def agent_root(self) -> StorageURI:
        """``agent``: the ER agent trace records, one directory per partition."""
        return join(self.root, "agent")

    def agent_partition_dir(self, partition_id: str) -> StorageURI:
        """``agent/<partition_id>``; ``partition_id`` must match ``PARTITION_ID_PATTERN``."""
        if not _PARTITION.fullmatch(partition_id):
            raise ValueError(f"partition_id is not a valid ER partition id: {partition_id!r}")
        return join(self.agent_root(), partition_id)

    def agent_record(self, partition_id: str, task_id: str, arm: str) -> StorageURI:
        """``agent/<partition_id>/<task_id>__<arm>.json`` (``arm`` is ``n`` or ``t``)."""
        if not _AGENT_TASK.fullmatch(task_id) or "__" in task_id:
            raise ValueError(f"task_id is not a valid agent task id: {task_id!r}")
        if arm not in ("n", "t"):
            raise ValueError(f"arm must be 'n' or 't', got {arm!r}")
        return join(self.agent_partition_dir(partition_id), f"{task_id}__{arm}.json")

    def agent_sealed(self, attempt_key: str) -> StorageURI:
        """``agent_sealed/<attempt_key>.json``: the sealed outcome of an attempt (never read by
        the agent loop; only the experiment harness opens it)."""
        _check_attempt_key(attempt_key)
        return join(self.root, "agent_sealed", f"{attempt_key}.json")

    def agent_attempt_frames(self, attempt_key: str, width: int, height: int) -> StorageURI:
        """``agent_attempts/<attempt_key>/frames_<W>x<H>``: the rendered frames of an attempt."""
        _check_attempt_key(attempt_key)
        if width < 1 or height < 1:
            raise ValueError(f"size must be positive, got {width}x{height}")
        return join(self.root, "agent_attempts", attempt_key, f"frames_{width}x{height}")

    def agent_initial_frames(self, scene_key: str, width: int, height: int) -> StorageURI:
        """``agent_initial/<scene_key>/frames_<W>x<H>``: the initial frame of a scene (rendered
        before any motion; no outcome exists for it). ``scene_key`` is 64 lower-case hex digits and
        lives in its own directory, so it never collides with an attempt key."""
        _check_attempt_key(scene_key)
        if width < 1 or height < 1:
            raise ValueError(f"size must be positive, got {width}x{height}")
        return join(self.root, "agent_initial", scene_key, f"frames_{width}x{height}")

    # ---------------------------------------------------------------- catalog
    def catalog_episodes(self) -> StorageURI:
        """``catalog/episodes.parquet`` (fixtures: ``catalog/episodes.json``)."""
        return join(self.catalog_root(), "episodes.parquet")

    def catalog_segments(self) -> StorageURI:
        """``catalog/segments.parquet`` (fixtures: ``catalog/segments.json``)."""
        return join(self.catalog_root(), "segments.parquet")
