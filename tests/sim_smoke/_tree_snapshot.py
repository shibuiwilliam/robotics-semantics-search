"""Read-only filesystem snapshots for the G1 hygiene checks (``test_g1_zz_hygiene.py``).

Built for a developer checkout whose ``data/`` holds hundreds of thousands of Zarr chunk files:

* :func:`snapshot_tree` walks with ``os.scandir`` (one ``stat`` per file, relative paths built by
  concatenation) and scans independent subtrees in a small thread pool (``scandir`` and ``stat``
  release the GIL).
* :func:`snapshot_root_entries` looks only at the entries directly in the repo root and asks
  ``git check-ignore`` about them, so nothing below the root is traversed (unlike
  ``git status --ignored``, which walks into the ignored ``data/``).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

Signature = tuple[int, int]  # (size in bytes, mtime_ns)
Snapshot = dict[str, Signature]  # relative POSIX path -> signature
RootSnapshot = dict[str, Signature | None]  # "dir/" -> None, ignored "file" -> signature

# Measured on the reference machine (APFS, ~476k files): 4 threads walk ~2.5x faster than 1,
# and 8 are slower than 4 (kernel contention).
WALK_THREADS: Final[int] = 4
# The tree is expanded breadth-first until there are this many subtrees per thread, so that one
# huge top-level directory (``data/lake``) does not end up on a single thread.
_SUBTREES_PER_THREAD: Final[int] = 64

# Top-level caches that pytest / ruff / hypothesis / import-linter may create at any time.
TOOL_CACHE_DIRS: Final[frozenset[str]] = frozenset(
    {".pytest_cache/", ".ruff_cache/", ".hypothesis/", ".import_linter_cache/", "__pycache__/"}
)


def _scan_dir(path: str, rel: str, skip: tuple[str, ...], files: Snapshot) -> list[tuple[str, str]]:
    """Add the files directly in ``path`` to ``files``; return its ``(path, rel)`` subdirectories.

    Symlinked directories are not followed; a symlink to a file counts as a file (target stat).
    An entry that vanishes while being scanned is left out (it then shows up as "removed" if an
    earlier snapshot had it). Every other ``OSError`` propagates.
    """
    subdirs: list[tuple[str, str]] = []
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                name = rel + entry.name
                if name.startswith(skip):  # an empty tuple matches nothing
                    continue
                if entry.is_dir(follow_symlinks=False):
                    subdirs.append((entry.path, name + "/"))
                elif entry.is_file():
                    try:
                        st = entry.stat()
                    except FileNotFoundError:
                        continue
                    files[name] = (st.st_size, st.st_mtime_ns)
    except FileNotFoundError:
        pass
    return subdirs


def snapshot_tree(
    root: Path, skip: tuple[str, ...] = (), *, threads: int = WALK_THREADS
) -> Snapshot:
    """``relative path -> (size, mtime_ns)`` of every file under ``root`` (``{}`` if no such dir).

    ``skip`` lists prefixes of relative paths to leave out.
    """
    files: Snapshot = {}
    if not root.is_dir():
        return files
    frontier: list[tuple[str, str]] = [(str(root), "")]
    while frontier and len(frontier) < threads * _SUBTREES_PER_THREAD:
        frontier = [sub for path, rel in frontier for sub in _scan_dir(path, rel, skip, files)]

    def walk(top: tuple[str, str]) -> Snapshot:
        found: Snapshot = {}
        stack = [top]
        while stack:
            path, rel = stack.pop()
            stack.extend(_scan_dir(path, rel, skip, found))
        return found

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for part in pool.map(walk, frontier):
            files.update(part)
    return files


def diff_snapshots(before: Mapping[str, Signature], after: Mapping[str, Signature]) -> list[str]:
    """``"created|removed|changed <path>"`` lines; empty exactly when the snapshots are equal."""
    created = [f"created {p}" for p in sorted(after.keys() - before.keys())]
    removed = [f"removed {p}" for p in sorted(before.keys() - after.keys())]
    changed = [
        f"changed {p}" for p in sorted(before.keys() & after.keys()) if before[p] != after[p]
    ]
    return created + removed + changed


def _ignored_names(root: Path, names: list[str]) -> set[str]:
    """The subset of ``names`` (relative to the work tree ``root``) that git ignores."""
    if not names:
        return set()
    proc = subprocess.run(
        ["git", "check-ignore", "-z", "--stdin"],
        cwd=root,
        input=b"".join(os.fsencode(n) + b"\0" for n in names),
        check=False,
        capture_output=True,
        timeout=60,
    )
    if proc.returncode not in (0, 1):  # 1: none of the names is ignored
        proc.check_returncode()
    return {os.fsdecode(n) for n in proc.stdout.split(b"\0") if n}


def snapshot_root_entries(root: Path) -> RootSnapshot:
    """Entries directly in the work tree ``root`` that ``git status`` can hide (not recursive).

    Every directory is listed as ``"name/" -> None`` (ignored and empty ones included; only its
    existence matters). Every gitignored non-directory is listed with its signature. Files git
    does not ignore are left to the ``git status`` check.
    """
    out: RootSnapshot = {}
    files: dict[str, os.DirEntry[str]] = {}
    with os.scandir(root) as entries:
        for entry in entries:
            if entry.is_dir():
                out[entry.name + "/"] = None
            else:
                files[entry.name] = entry
    for name in _ignored_names(root, sorted(files)):
        entry = files[name]
        # a dangling symlink has no target to stat: use the link itself
        st = entry.stat(follow_symlinks=entry.is_file())
        out[name] = (st.st_size, st.st_mtime_ns)
    return out


def root_findings(before: RootSnapshot, after: RootSnapshot) -> tuple[list[str], list[str]]:
    """``(created, changed)`` root entries; newly created tool caches are not reported."""
    created = sorted(after.keys() - before.keys() - TOOL_CACHE_DIRS)
    changed = sorted(n for n in after.keys() & before.keys() if after[n] != before[n])
    return created, changed
