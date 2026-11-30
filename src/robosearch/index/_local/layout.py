"""On-disk layout of one local index directory, the writer lock and atomic small-file writes.

``<location>/``
    ``index_manifest.json``  embedding-space manifest; written LAST when an index is created, so a
                             directory without it is not an index (a crashed creation).
    ``docs.duckdb``          DuckDB database: the transactional source of truth (see duck_store).
    ``tantivy/``             derived lexical index.
    ``tantivy_generation``   ``"<generation> <retired>"``: the DuckDB generation the tantivy index
                             reflects and how many documents were deleted or replaced in it since
                             it was last rebuilt (those still weigh on the BM25 statistics).
                             Written after every tantivy commit; a generation mismatch at open
                             triggers a rebuild (a bare ``"<generation>"`` is read as "unknown").
    ``writer.lock``          ``flock``-ed for the lifetime of an open backend (single writer).

A directory holding ``vespa_index.json`` belongs to the Vespa backend (ADR-0014): it is neither
opened nor reset here.
"""

from __future__ import annotations

import fcntl
import os
import shutil
from pathlib import Path
from typing import Final

from robosearch.index.base import VESPA_POINTER_FILE

from .errors import IndexLockedError

MANIFEST_FILE: Final[str] = "index_manifest.json"
DB_FILE: Final[str] = "docs.duckdb"
TANTIVY_DIR: Final[str] = "tantivy"
SIDECAR_FILE: Final[str] = "tantivy_generation"
LOCK_FILE: Final[str] = "writer.lock"


def acquire_lock(directory: Path) -> int:
    """Take the exclusive writer lock (fail fast with :class:`IndexLockedError`)."""
    fd = os.open(directory / LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        os.close(fd)
        raise IndexLockedError(
            f"index {directory.name!r} is already open for writing (by this or another "
            "process); a local index has a single writer, close the other handle first"
        ) from exc
    return fd


def release_lock(fd: int) -> None:
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def refuse_vespa_index(directory: Path) -> None:
    """``ValueError`` for a directory holding an index of the Vespa backend."""
    if (directory / VESPA_POINTER_FILE).exists():
        raise ValueError(
            f"index directory {directory.name!r} holds a Vespa index ({VESPA_POINTER_FILE}); "
            "use another index name for the local backend"
        )


def fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` so that readers (and a crash) see the old or the new file, never half."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_dir(path.parent)


def _sidecar_tokens(directory: Path) -> list[str]:
    try:
        return (directory / SIDECAR_FILE).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return []


def read_sidecar(directory: Path) -> int | None:
    tokens = _sidecar_tokens(directory)
    try:
        return int(tokens[0])
    except (IndexError, ValueError):
        return None


def read_sidecar_retired(directory: Path) -> int | None:
    """Documents retired in tantivy since its last rebuild (``None`` when not recorded)."""
    tokens = _sidecar_tokens(directory)
    try:
        return int(tokens[1])
    except (IndexError, ValueError):
        return None


def write_sidecar(directory: Path, generation: int, retired: int = 0) -> None:
    write_atomic(directory / SIDECAR_FILE, f"{generation} {retired}")


def remove_sidecar(directory: Path) -> None:
    try:
        (directory / SIDECAR_FILE).unlink()
    except FileNotFoundError:
        return
    fsync_dir(directory)


def wipe_partial_index(directory: Path) -> None:
    """Remove what a crashed ``create`` may have left (only called when the manifest is absent)."""
    for name in (DB_FILE, DB_FILE + ".wal", SIDECAR_FILE, SIDECAR_FILE + ".tmp"):
        (directory / name).unlink(missing_ok=True)
    shutil.rmtree(directory / TANTIVY_DIR, ignore_errors=True)


def wipe_index_files(directory: Path) -> None:
    """Delete every file the backend owns (manifest FIRST, so a crash leaves a non-index).

    Unrelated files and the writer lock file are left alone. The caller holds the writer lock.
    """
    for name in (MANIFEST_FILE, MANIFEST_FILE + ".tmp"):
        (directory / name).unlink(missing_ok=True)
    fsync_dir(directory)
    wipe_partial_index(directory)
    fsync_dir(directory)


def reset_index_directory(directory: Path) -> None:
    """Wipe the index in ``directory`` under the writer lock (a live holder is refused).

    A directory that does not exist is left alone (nothing to wipe, nothing created).
    Raises :class:`IndexLockedError` when a backend (any process) has the index open and
    ``ValueError``, removing nothing, for a directory holding a Vespa index.
    """
    if not directory.is_dir():
        return
    fd = acquire_lock(directory)
    try:
        refuse_vespa_index(directory)
        wipe_index_files(directory)
    finally:
        release_lock(fd)
