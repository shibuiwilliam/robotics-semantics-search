"""Safe resolution of lake files for the media routes (CLAUDE.md 4.1 layout, invariant 14).

Only ids that match the strict ULID / camera patterns reach the file system, paths are built by
``storage.lake_paths.LakePaths`` (``join`` refuses separators and dot-segments), and the REAL path
(symlinks resolved) must stay inside ``<root>/episodes`` of a configured lake root. A symlink that
escapes the lake is refused exactly like a missing file: the caller sees ``None`` and answers
404, so the response does not reveal whether the target exists.

Symlinks INSIDE a Zarr store (``telemetry.zarr/**``) are not walked: the store directory itself is
contained, its contents are trusted lake data written by the pipeline.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from robosearch.schemas.uri import StorageURI, local_path_from_uri, uri_from_local_path
from robosearch.storage.lake_paths import LakePaths

__all__ = ["MediaRoots"]

_log = logging.getLogger(__name__)


class MediaRoots:
    """The lake roots the API may read from (local directories, first match wins)."""

    def __init__(self, roots: Sequence[Path]) -> None:
        self._roots: tuple[Path, ...] = tuple(Path(r).expanduser().absolute() for r in roots)

    def __len__(self) -> int:
        return len(self._roots)

    def _contained(self, uri: StorageURI, episodes_root: Path, *, directory: bool) -> Path | None:
        candidate = local_path_from_uri(uri)
        try:
            real = candidate.resolve(strict=True)
        except (OSError, RuntimeError):  # missing, a symlink loop, permission denied
            return None
        if not (real.is_dir() if directory else real.is_file()):
            return None
        try:
            base = episodes_root.resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        if not real.is_relative_to(base):
            _log.warning("refused a lake path that resolves outside the episodes root")
            return None
        return real

    def _find(
        self, episode_id: str, *, directory: bool, kind: str, camera: str = ""
    ) -> Path | None:
        for root in self._roots:
            lake = LakePaths(root=uri_from_local_path(root))
            episodes_root = local_path_from_uri(lake.episodes_root())
            if kind == "video":
                uri = lake.video(episode_id, camera)
            else:
                uri = lake.telemetry_zarr(episode_id)
            found = self._contained(uri, episodes_root, directory=directory)
            if found is not None:
                return found
        return None

    def video_file(self, episode_id: str, camera: str) -> Path | None:
        """Real path of ``episodes/<id>/<camera>.mp4`` inside a lake, else ``None``.

        ``ValueError`` (from ``LakePaths``) for an id or camera that breaks the strict patterns.
        """
        return self._find(episode_id, directory=False, kind="video", camera=camera)

    def telemetry_dir(self, episode_id: str) -> Path | None:
        """Real path of ``episodes/<id>/telemetry.zarr`` inside a lake, else ``None``."""
        return self._find(episode_id, directory=True, kind="telemetry")
