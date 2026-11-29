"""On-disk layout, atomic writes, query-vector files and the stale-temp sweep of the search log.

Layout under the log root::

    queries/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
    features/dt=YYYY-MM-DD/part-<seq>-<uuid32>.parquet
    vectors/<sha256(query_id)[:2]>/<sha256(query_id)>.npz

Query vectors: ONE small ``.npz`` per query (exact float32, one array per ``QueryVectorKey``).
Why a file per query instead of a partitioned vector table: ``query_vectors_ref`` can be derived
from the query id alone (``ref_for``) BEFORE anything is written, a replay loads exactly one tiny
file by ref (no scan, no join), an idempotent re-log of the same query overwrites the same path,
and each file is trivially atomic (temp -> fsync -> ``os.replace``). The 256 shard directories
keep directory sizes bounded. The price is many small files at very high query rates, acceptable
for a local-first system (retention can drop whole shards of old queries by ``query_log`` join).

Persisted records never hold absolute paths (invariant 14): ``query_vectors_ref`` is a
LOG-ROOT-ANCHORED URI ``file:///search-log/vectors/<xx>/<sha256>.npz`` (a valid ``StorageURI``;
``/search-log`` is a placeholder root, the same technique as the fixture lake's
``file:///fixture-lake``), resolved against the log root by :func:`vectors_path`.

Crash safety: every file is written under a hidden temp name in the SAME directory
(``.<final>.<pid>.<8 hex>.logtmp``), flushed and fsynced, then ``os.replace``d and the directory
fsynced. Readers only open names that match the final patterns, so a kill at any point leaves
only complete files plus ignorable temp leftovers, which :func:`sweep_stale_temps` removes.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, BinaryIO, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import QueryVectorKey

__all__ = [
    "LOG_URI_ANCHOR",
    "TEMP_NAME_RE",
    "FeatureLogError",
    "atomic_write",
    "fsync_dir",
    "is_partition_name",
    "load_vectors_file",
    "new_uuid_hex",
    "partition_dirs",
    "partition_files",
    "pid_alive",
    "query_vectors_ref_for",
    "scrub_message",
    "sweep_stale_temps",
    "vectors_path",
    "write_vectors_file",
]

LOG_URI_ANCHOR: Final[str] = "file:///search-log"
QUERIES_DIR: Final[str] = "queries"
FEATURES_DIR: Final[str] = "features"
VECTORS_DIR: Final[str] = "vectors"

_PART_RE: Final[re.Pattern[str]] = re.compile(r"part-(\d{6,})-([0-9a-f]{32})\.parquet")
_DT_RE: Final[re.Pattern[str]] = re.compile(r"dt=(\d{4}-\d{2}-\d{2})")
TEMP_NAME_RE: Final[re.Pattern[str]] = re.compile(r"\..+\.(\d+)\.[0-9a-f]{8}\.logtmp")
"""Name of a temp file of :func:`atomic_write` (group 1: the owning process id)."""
_VEC_REF_RE: Final[re.Pattern[str]] = re.compile(r"vectors/([0-9a-f]{2})/([0-9a-f]{64})\.npz")

# Indirections so tests can inject failures at exactly the crash points that matter.
_replace: Callable[[Path, Path], None] = os.replace
_fsync: Callable[[int], None] = os.fsync


class FeatureLogError(RuntimeError):
    """The search log is malformed, unreadable or cannot be replayed."""


_POSIX_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w:/.~-])/[^\s'\"`<>|)\]},;:]+")
_HOME_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w])~/[^\s'\"`<>|)\]},;:]+")
_SECRET: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:key|token|secret|password|passwd))(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)


def scrub_message(text: str, limit: int = 500) -> str:
    """Absolute paths -> ``<path>``, secret-looking assignments redacted, capped at ``limit``."""
    text = _SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text)
    text = _HOME_PATH.sub("<path>", text)
    text = _POSIX_PATH.sub("<path>", text)
    return text[:limit]


# ------------------------------------------------------------------------------ atomic write
def new_uuid_hex() -> str:
    """Random 32-hex id used in partition names (uniqueness across restarts and processes)."""
    return uuid.uuid4().hex


def fsync_dir(directory: Path) -> None:
    """Best-effort durability of a rename (not every filesystem allows opening a directory)."""
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            _fsync(fd)
        finally:
            os.close(fd)


def _temp_path_for(final: Path) -> Path:
    return final.with_name(f".{final.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.logtmp")


def atomic_write(final: Path, write: Callable[[BinaryIO], None]) -> None:
    """Write ``final`` atomically: temp (same dir) -> flush -> fsync -> ``os.replace``.

    On ANY exception (``BaseException`` included) the temp file is removed and ``final`` is left
    untouched. A kill (SIGKILL) leaves the hidden temp for :func:`sweep_stale_temps`.
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_path_for(final)
    try:
        with open(tmp, "wb") as handle:
            write(handle)
            handle.flush()
            _fsync(handle.fileno())
        _replace(tmp, final)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    fsync_dir(final.parent)


# ------------------------------------------------------------------------------ vectors
def _vector_hash(query_id: str) -> str:
    return hashlib.sha256(query_id.encode("utf-8")).hexdigest()


def query_vectors_ref_for(query_id: str) -> str:
    """The log-root-anchored URI under which the vectors of ``query_id`` are (to be) stored."""
    digest = _vector_hash(query_id)
    return f"{LOG_URI_ANCHOR}/{VECTORS_DIR}/{digest[:2]}/{digest}.npz"


def vectors_path(root: Path, ref: str) -> Path:
    """Resolve an anchored ``ref`` against ``root`` (strict grammar: no traversal possible)."""
    prefix = LOG_URI_ANCHOR + "/"
    if not ref.startswith(prefix):
        raise FeatureLogError(f"query_vectors_ref is not anchored at {LOG_URI_ANCHOR}: {ref!r}")
    match = _VEC_REF_RE.fullmatch(ref[len(prefix) :])
    if match is None or match.group(2)[:2] != match.group(1):
        raise FeatureLogError(f"malformed query_vectors_ref: {ref!r}")
    return root / VECTORS_DIR / match.group(1) / f"{match.group(2)}.npz"


def write_vectors_file(
    root: Path, query_id: str, vectors: Mapping[str, NDArray[np.float32]]
) -> None:
    """Persist ``vectors`` (``QueryVectorKey`` value -> float32 array) for ``query_id``."""
    path = vectors_path(root, query_vectors_ref_for(query_id))

    def _write(handle: BinaryIO) -> None:
        arrays: dict[str, Any] = {
            key: np.ascontiguousarray(v, dtype=np.float32) for key, v in vectors.items()
        }
        np.savez(handle, **arrays)

    atomic_write(path, _write)


def load_vectors_file(path: Path) -> dict[QueryVectorKey, NDArray[np.float32]]:
    """Load the exact float32 vectors of one query file (insertion order of the writer)."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            out: dict[QueryVectorKey, NDArray[np.float32]] = {}
            for name in archive.files:
                array = np.asarray(archive[name])
                if array.dtype != np.float32 or array.ndim != 1:
                    raise FeatureLogError(f"{path.name}: {name} is not a 1-D float32 vector")
                out[QueryVectorKey(name)] = array
            return out
    except FeatureLogError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise FeatureLogError(f"cannot read query vectors {path.name}: {exc}") from exc


# ------------------------------------------------------------------------------ discovery
def is_partition_name(name: str) -> bool:
    """True for a final (visible) partition file name; temp and unknown names are False."""
    return _PART_RE.fullmatch(name) is not None


def partition_dirs(root: Path, kind: str) -> list[tuple[str, Path]]:
    """``(dt, directory)`` of every ``<root>/<kind>/dt=YYYY-MM-DD`` directory, sorted by date."""
    base = root / kind
    if not base.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for entry in base.iterdir():
        match = _DT_RE.fullmatch(entry.name)
        if match is not None and entry.is_dir():
            found.append((match.group(1), entry))
    return sorted(found)


def partition_files(
    root: Path, kind: str, *, date_from: str | None = None, date_to: str | None = None
) -> list[Path]:
    """Visible partitions of ``kind`` (inclusive ISO date bounds), ordered by (dt, name)."""
    files: list[Path] = []
    for dt, directory in partition_dirs(root, kind):
        if (date_from is not None and dt < date_from) or (date_to is not None and dt > date_to):
            continue
        files.extend(
            sorted(
                (p for p in directory.iterdir() if is_partition_name(p.name) and p.is_file()),
                key=lambda p: p.name,
            )
        )
    return files


# ------------------------------------------------------------------------------ sweep
def pid_alive(pid: int) -> bool:
    """True when ``pid`` may name a live process (the staleness test of a temp-file sweep)."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def sweep_stale_temps(root: Path, *, stale_after_sec: float) -> int:
    """Remove the logger's OWN stale temp files below ``root``; return how many were removed.

    A name must match ``.<final>.<pid>.<8 hex>.logtmp``. It is stale when its owning process is
    gone, or its mtime is older than ``stale_after_sec`` (a live sibling process keeps its
    in-flight temp file). Files with any other name are never touched.
    """
    removed = 0
    now = time.time()
    directories: list[Path] = [d for _, d in partition_dirs(root, QUERIES_DIR)]
    directories += [d for _, d in partition_dirs(root, FEATURES_DIR)]
    vectors = root / VECTORS_DIR
    if vectors.is_dir():
        directories += [d for d in vectors.iterdir() if d.is_dir()]
    for directory in directories:
        try:
            entries = list(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            match = TEMP_NAME_RE.fullmatch(entry.name)
            if match is None:
                continue
            try:
                age = now - entry.stat().st_mtime
                if pid_alive(int(match.group(1))) and age < stale_after_sec:
                    continue
                entry.unlink()
                removed += 1
            except OSError:
                continue
    return removed
