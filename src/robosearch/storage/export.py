"""Dataset export from the lake: Parquet, HDF5 and LeRobot v3.0-style archives (PLAN.md P4-03).

L2 (``storage``); L6 builds one :class:`DatasetExporter` (``api/serving.py``) and only calls it.

``export(request)`` plans the selection against the lake (``export_source``), writes the dataset of
the requested format into a private temp directory (``export_parquet`` / ``export_hdf5`` /
``export_lerobot``), adds ``robosearch_export.json`` (items, their outcomes and non-finite counts,
caveats, size and sha256 of every file) and publishes ONE zip archive
``<export root>/<export_id>.zip``: the archive is fsynced, renamed atomically and the export
directory is fsynced. The lake is only read. A refused or failed export publishes nothing and
removes its temp directory (a killed process leaves a hidden ``.<8 hex>.tmp`` directory that counts
against the storage cap). A full disk or an exhausted quota on the destination is ``storage_full``.

The training-data format (``lerobot_v3``) refuses corrupted rollouts (ADR-0009 D3, see
``export_lerobot``); it needs ``corrupt_stability_below`` and is ``unavailable`` without it. The
inspection formats (``parquet``, ``hdf5``) keep every rollout and record the facts.

Safety: export ids are random and server-chosen, no client string ever becomes part of a path, one
export runs at a time, and the caps of ``configs/api/export.yaml`` bound items, episodes, 500 Hz
rows, frames, bytes of one export and bytes retained. Nothing is deleted automatically: when the
retained archives reach the cap the operator removes them. Results and errors name only paths
relative to the archive (invariant 14).
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shutil
import threading
import zipfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Final, assert_never

from pydantic import JsonValue

from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path, validate_storage_uri
from robosearch.storage.export_hdf5 import write_hdf5_dataset
from robosearch.storage.export_lerobot import write_lerobot_dataset
from robosearch.storage.export_media import VIDEO_CODEC, VIDEO_PIX_FMT
from robosearch.storage.export_parquet import write_parquet_dataset
from robosearch.storage.export_source import ExportPlan, plan_export
from robosearch.storage.export_types import (
    Checkpoint,
    ExportConfig,
    ExportConfigError,
    ExportedFile,
    ExportError,
    ExportErrorKind,
    ExportFormat,
    ExportLimits,
    ExportRequest,
    ExportResult,
    WriterOutput,
    default_export_config_path,
    load_export_config,
)
from robosearch.storage.uri import StorageError

__all__ = [
    "EXPORT_ID_PATTERN",
    "MANIFEST_FILE",
    "MANIFEST_SCHEMA",
    "DatasetExporter",
    "ExportConfig",
    "ExportConfigError",
    "ExportError",
    "ExportErrorKind",
    "ExportFormat",
    "ExportLimits",
    "ExportRequest",
    "ExportResult",
    "ExportedFile",
    "default_export_config_path",
    "load_export_config",
]

EXPORT_ID_PATTERN: Final[str] = r"^[0-9a-f]{32}$"
MANIFEST_FILE: Final[str] = "robosearch_export.json"
MANIFEST_SCHEMA: Final[str] = "robosearch-export-v1"

_EXPORT_ID: Final[re.Pattern[str]] = re.compile(EXPORT_ID_PATTERN)
_HASH_CHUNK: Final[int] = 1024 * 1024
_DISK_FULL_ERRNOS: Final[frozenset[int]] = frozenset({errno.ENOSPC, errno.EDQUOT})
_DISK_FULL_TEXTS: Final[tuple[str, ...]] = (
    "No space left on device",  # ffmpeg's log (carried by VideoError), HDF5 and Arrow messages
    "Disc quota exceeded",
    "Disk quota exceeded",
)

_log = logging.getLogger(__name__)


def _tree_bytes(root: Path) -> int:
    total = 0
    if root.is_dir():
        for path in root.rglob("*"):
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
    return total


def _describe(root: Path, path: Path) -> ExportedFile:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return ExportedFile(path.relative_to(root).as_posix(), path.stat().st_size, digest.hexdigest())


def _dataset_files(root: Path) -> list[Path]:
    return sorted(
        (p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix()
    )


def _is_disk_full(exc: BaseException) -> bool:
    """True when ``exc`` (or what it was raised from) says the destination has no space left.

    Only failures outside ``export_source.source_errors`` reach this test as such: a failure while
    reading the lake is already an :class:`ExportError`.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, OSError) and current.errno in _DISK_FULL_ERRNOS:
            return True
        if any(text in str(current) for text in _DISK_FULL_TEXTS):
            return True
        current = current.__cause__ or current.__context__
    return False


def _fsync_directory(path: Path) -> None:
    """Make a rename inside ``path`` durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write_archive(archive: Path, dataset: Path) -> None:
    """Zip the files of ``dataset`` into ``archive`` and fsync it."""
    with archive.open("wb") as handle:
        with zipfile.ZipFile(handle, "w", compression=zipfile.ZIP_STORED) as bundle:
            for path in _dataset_files(dataset):
                bundle.write(path, path.relative_to(dataset).as_posix())
        handle.flush()
        os.fsync(handle.fileno())


def _publish(archive: Path, target: Path) -> None:
    """Atomic rename plus directory fsync; a failure leaves nothing published."""
    archive.replace(target)
    try:
        _fsync_directory(target.parent)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _local(uri: str) -> Path:
    validate_storage_uri(uri)
    if not uri.startswith("file://"):
        raise StorageError(
            "dataset export supports file:// lakes and export roots only; exporting from or to "
            "a remote lake is not supported (ADR-0015)"
        )
    return local_path_from_uri(uri)


class DatasetExporter:
    """Writes export archives under ``export_root`` from the lakes ``lake_roots`` (``file://``
    URIs, first match wins). Thread safe: a second export while one runs is refused (``busy``).
    Constructing it touches no file.

    ``corrupt_stability_below`` is the stability floor of ADR-0009 D3 (the caller reads it from
    ``configs/ltr/labels.yaml``); ``None`` (not configured) refuses every ``lerobot_v3`` export."""

    def __init__(
        self,
        lake_roots: Sequence[str],
        export_root: str,
        config: ExportConfig,
        *,
        cameras: Sequence[str],
        corrupt_stability_below: float | None = None,
    ) -> None:
        for root in lake_roots:
            _local(root)
        if corrupt_stability_below is not None and not (
            math.isfinite(corrupt_stability_below) and 0.0 <= corrupt_stability_below <= 1.0
        ):
            raise ExportConfigError("corrupt_stability_below must be a number in [0, 1]")
        self._corrupt_stability_below = corrupt_stability_below
        self._lake_roots = tuple(lake_roots)
        self._root = _local(export_root)
        self._config = config
        self._cameras = tuple(cameras)
        self._lock = threading.Lock()

    @property
    def limits(self) -> ExportLimits:
        return self._config.limits

    @property
    def config(self) -> ExportConfig:
        return self._config

    @property
    def corrupt_stability_below(self) -> float | None:
        return self._corrupt_stability_below

    def archive(self, export_id: str) -> tuple[str, int] | None:
        """``(uri, size)`` of a published archive, else ``None`` (also for a malformed id or a
        link that leaves the export directory)."""
        if _EXPORT_ID.fullmatch(export_id) is None:
            return None
        try:
            root = self._root.resolve(strict=True)
            real = (root / f"{export_id}.zip").resolve(strict=True)
            if real.parent != root or not real.is_file():
                return None
            return uri_from_local_path(real), real.stat().st_size
        except (OSError, RuntimeError):
            return None

    def export(self, request: ExportRequest) -> ExportResult:
        """Run one export (blocking). Raises :class:`ExportError`; publishes all or nothing."""
        if not self._lock.acquire(blocking=False):
            raise ExportError(
                ExportErrorKind.busy, "export_busy", "another export is running; try again later"
            )
        try:
            return self._export(request)
        finally:
            self._lock.release()

    # ------------------------------------------------------------------ internals
    def _storage_full(self) -> ExportError:
        return ExportError(
            ExportErrorKind.storage_full,
            "export_storage_full",
            f"the retained exports reach the cap max_stored_bytes="
            f"{self.limits.max_stored_bytes}; remove old archives from the export directory",
        )

    def _disk_full(self) -> ExportError:
        return ExportError(
            ExportErrorKind.storage_full,
            "export_storage_full",
            "no space is left for the export (disk full or quota exceeded); free space in the "
            "data directory or the temporary directory",
        )

    def _check_size(self, size: int) -> None:
        if size > self.limits.max_bytes:
            raise ExportError(
                ExportErrorKind.too_large,
                "export_too_large",
                f"the export needs more than the cap max_bytes={self.limits.max_bytes}",
            )

    def _export(self, request: ExportRequest) -> ExportResult:
        if (
            request.format is ExportFormat.lerobot_v3 and self._corrupt_stability_below is None
        ):  # fail closed: no training data without the corrupted-rollout rule
            raise ExportError(
                ExportErrorKind.unavailable,
                "corruption_rule_unavailable",
                "lerobot_v3 export is off: the corrupted-rollout threshold is not configured "
                "(configs/ltr/labels.yaml); parquet and hdf5 are available",
            )
        stored = _tree_bytes(self._root)
        if stored >= self.limits.max_stored_bytes:
            raise self._storage_full()
        plan = plan_export(
            request,
            self._lake_roots,
            cameras=self._cameras,
            fps=self._config.fps,
            limits=self.limits,
        )
        export_id = secrets.token_hex(16)
        work = self._root / f".{secrets.token_hex(4)}.tmp"
        try:
            work.mkdir(parents=True)
            dataset = work / "dataset"
            dataset.mkdir()
            output = self._write(request.format, dataset, plan, lambda: self._checkpoint(dataset))
            files = tuple(_describe(dataset, p) for p in _dataset_files(dataset))
            notes = (*plan.notes, *output.notes)
            self._write_manifest(dataset, export_id, request, output, files, notes)
            self._checkpoint(dataset)
            archive = work / "archive.zip"
            _write_archive(archive, dataset)
            size = archive.stat().st_size
            self._check_size(size)
            if stored + size > self.limits.max_stored_bytes:
                raise self._storage_full()
            manifest = _describe(dataset, dataset / MANIFEST_FILE)
            _publish(archive, self._root / f"{export_id}.zip")
        except ExportError:
            raise
        except Exception as exc:
            _log.error("export failed", exc_info=exc)
            if _is_disk_full(exc):
                raise self._disk_full() from exc
            raise ExportError(
                ExportErrorKind.source,
                "export_failed",
                f"the export could not be written ({type(exc).__name__})",
            ) from exc
        finally:
            shutil.rmtree(work, ignore_errors=True)
        return ExportResult(
            export_id=export_id,
            format=request.format,
            n_items=len(plan.items),
            n_episodes=plan.n_episodes,
            n_steps=plan.n_steps,
            n_frames=plan.n_frames,
            archive_bytes=size,
            files=(*files, manifest),
            cameras=output.cameras,
            notes=notes,
        )

    def _checkpoint(self, dataset: Path) -> None:
        self._check_size(_tree_bytes(dataset))

    def _write(
        self, fmt: ExportFormat, dataset: Path, plan: ExportPlan, checkpoint: Checkpoint
    ) -> WriterOutput:
        writer: Callable[..., WriterOutput]
        if fmt is ExportFormat.parquet:
            writer = write_parquet_dataset
        elif fmt is ExportFormat.hdf5:
            writer = write_hdf5_dataset
        elif fmt is ExportFormat.lerobot_v3:
            threshold = self._corrupt_stability_below
            assert threshold is not None  # refused at the start of _export
            writer = partial(write_lerobot_dataset, corrupt_stability_below=threshold)
        else:  # pragma: no cover - exhaustive
            assert_never(fmt)
        return writer(dataset, plan.items, fps=self._config.fps, checkpoint=checkpoint)

    def _write_manifest(
        self,
        dataset: Path,
        export_id: str,
        request: ExportRequest,
        output: WriterOutput,
        files: Sequence[ExportedFile],
        notes: Sequence[str],
    ) -> None:
        listed: list[JsonValue] = [
            {"path": f.path, "bytes": f.bytes, "sha256": f.sha256} for f in files
        ]
        items: list[JsonValue] = [dict(i) for i in output.items]
        document: dict[str, JsonValue] = {
            "schema": MANIFEST_SCHEMA,
            "export_id": export_id,
            "created_utc": datetime.now(UTC).isoformat(),
            "format": request.format.value,
            "format_schema": output.format_schema,
            "fps": self._config.fps,
            "include_video": request.include_video,
            "cameras": list(output.cameras),
            "video": {
                "codec": VIDEO_CODEC,
                "pix_fmt": VIDEO_PIX_FMT,
                "copied": "byte copy of the stored mp4 (the item covers every frame)",
                "re-encoded": "frame window decoded and encoded once with libx264 (crf 20, GOP 15)",
            },
            "notes": list(notes),
            **output.extra,
            "items": items,
            "files": listed,
        }
        (dataset / MANIFEST_FILE).write_text(
            json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
