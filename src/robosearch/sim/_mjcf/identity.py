"""Reproducibility identity: asset-manifest hash and Menagerie commit cross-check (no network).

``asset_manifest_sha256`` pins the mesh/texture files the XML text refers to (the XML hash alone
does not). The commit check reads the submodule HEAD straight from the ``.git`` metadata (no
``git`` subprocess), so it works offline and in sandboxes.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Final

__all__ = [
    "MenagerieCommitError",
    "MenagerieCommitMismatch",
    "check_menagerie_commit",
    "compute_asset_manifest_sha256",
    "read_menagerie_head",
]

_SHA1_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{40}$")
_CHUNK: Final[int] = 1 << 20

_FILE_HASH_MEMO: dict[tuple[str, int, int], str] = {}
"""``(absolute path, size, mtime_ns) -> sha256``; process-local, never persisted."""


class MenagerieCommitError(RuntimeError):
    """The Menagerie checkout cannot be tied to the pinned commit."""


class MenagerieCommitMismatch(MenagerieCommitError):
    """The checkout HEAD differs from the commit pinned in the robot descriptor."""


def _file_sha256(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    cached = _FILE_HASH_MEMO.get(key)
    if cached is not None:
        return cached
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    _FILE_HASH_MEMO[key] = digest.hexdigest()
    return _FILE_HASH_MEMO[key]


def _manifest_files(directory: Path) -> Iterable[tuple[Path, str]]:
    """Regular files below ``directory`` (symlinked files included), skipping dot-files/dirs."""
    for current, dirs, files in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            if not name.startswith("."):
                path = Path(current) / name
                yield path, path.relative_to(directory).as_posix()


def compute_asset_manifest_sha256(asset_dirs: Iterable[str], root: Path) -> str:
    """Hash of the sorted ``(relative path, file sha256)`` list of every file in ``asset_dirs``.

    ``asset_dirs`` are POSIX paths relative to ``root`` (the Menagerie checkout); the manifest
    paths are relative to ``root`` too, so the hash does not depend on where the checkout lives.
    Hidden files and directories (``.DS_Store``, ``.git``) are ignored. The text hashed is
    ``"<sha256>  <relative path>\\n"`` per file, sorted by path (``sha256sum`` format).

    Raises:
        FileNotFoundError: a directory is missing.
        ValueError: absolute / parent-relative directory, or a directory without files.
    """
    entries: dict[str, str] = {}
    for rel_dir in asset_dirs:
        rel = PurePosixPath(rel_dir)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"asset dir must be relative to the checkout, got {rel_dir!r}")
        directory = root / rel
        if not directory.is_dir():
            raise FileNotFoundError(f"asset dir not found: {directory}")
        found = 0
        for path, inner in _manifest_files(directory):
            entries[(rel / inner).as_posix()] = _file_sha256(path)
            found += 1
        if found == 0:
            raise ValueError(f"asset dir {rel_dir!r} contains no files")
    lines = "".join(f"{entries[name]}  {name}\n" for name in sorted(entries))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------- git HEAD
def _resolve_gitdir(repo: Path) -> Path | None:
    dotgit = repo / ".git"
    if dotgit.is_dir():
        return dotgit
    if dotgit.is_file():
        first = dotgit.read_text(encoding="utf-8", errors="replace").strip()
        if first.startswith("gitdir:"):
            target = Path(first.removeprefix("gitdir:").strip())
            return target if target.is_absolute() else Path(os.path.normpath(repo / target))
    return None


def _packed_ref(gitdir: Path, ref: str) -> str | None:
    packed = gitdir / "packed-refs"
    if not packed.is_file():
        return None
    for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
        if line and line[0] not in "#^":
            sha, _, name = line.partition(" ")
            if name.strip() == ref and _SHA1_RE.match(sha):
                return sha
    return None


def read_menagerie_head(repo: Path) -> str | None:
    """Commit sha of ``repo``'s HEAD from its ``.git`` metadata, or ``None`` if undeterminable.

    Handles plain repos, submodules (``.git`` file), detached HEAD, loose refs and
    ``packed-refs``; never runs ``git`` and never touches the network.
    """
    gitdir = _resolve_gitdir(repo)
    if gitdir is None:
        return None
    head_file = gitdir / "HEAD"
    if not head_file.is_file():
        return None
    head = head_file.read_text(encoding="utf-8", errors="replace").strip()
    if _SHA1_RE.match(head):
        return head
    if not head.startswith("ref:"):
        return None
    ref = head.removeprefix("ref:").strip()
    common = gitdir / "commondir"
    candidates = [gitdir]
    if common.is_file():
        candidates.append(Path(os.path.normpath(gitdir / common.read_text().strip())))
    for base in candidates:
        loose = base / ref
        if loose.is_file():
            sha = loose.read_text(encoding="utf-8", errors="replace").strip()
            if _SHA1_RE.match(sha):
                return sha
        packed = _packed_ref(base, ref)
        if packed is not None:
            return packed
    return None


def check_menagerie_commit(expected: str, root: Path, observed: str | None = None) -> None:
    """Raise unless the checkout at ``root`` is at ``expected``.

    Args:
        expected: pinned commit (robot descriptor / built scene).
        root: the Menagerie checkout.
        observed: explicit HEAD to use instead of reading ``root`` (tests, relocated copies
            without ``.git``). The caller vouches for it.

    Raises:
        MenagerieCommitMismatch: HEAD differs from ``expected``.
        MenagerieCommitError: HEAD cannot be determined and no ``observed`` was given
            (fails closed).
    """
    head = observed if observed is not None else read_menagerie_head(root)
    if head is None:
        raise MenagerieCommitError(
            f"cannot determine the Menagerie HEAD of {root} (no readable .git); pass "
            "observed_menagerie_commit=<sha> to vouch for the checkout explicitly"
        )
    if head != expected:
        raise MenagerieCommitMismatch(
            f"Menagerie checkout is at {head[:12]} but the robot descriptor pins "
            f"{expected[:12]}; run `git submodule update --init third_party/mujoco_menagerie` "
            "or update the descriptor (and re-generate episodes)"
        )
