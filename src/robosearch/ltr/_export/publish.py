"""Find exported versions by model hash and publish a candidate into a served root (D-8.5).

Publication is a verified atomic copy: the source passes the integrity check, every file is copied
into a hidden sibling directory of the target, fsynced and verified again, then renamed. An
existing target with identical files is accepted (a resumed run publishes again); an existing target
that differs is refused and left untouched. Nothing is ever deleted except this module's own temp
directory.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import uuid
from pathlib import Path

from robosearch.ltr._export.fsio import fsync_dir, write_durable
from robosearch.ltr.exporter import (
    ModelExistsError,
    ModelManifest,
    ModelRef,
    list_models,
    load_manifest,
)
from robosearch.schemas import RankingProfile

__all__ = ["find_versions_by_sha", "publish_model_dir"]


def find_versions_by_sha(root: Path, profile: RankingProfile, model_sha256: str) -> list[ModelRef]:
    """The versions of ``profile`` under ``root`` whose VERIFIED manifest has this model hash,
    sorted by version name. Directories that fail the integrity check are skipped."""
    found: list[ModelRef] = []
    for ref in list_models(root):
        if ref.profile != profile.value or not ref.version.endswith(model_sha256[:12]):
            continue
        try:
            manifest = load_manifest(ref.path)
        except ValueError:
            continue
        if manifest.model_sha256 == model_sha256 and manifest.profile is profile:
            found.append(ref)
    return sorted(found, key=lambda r: r.version)


def _files_of(directory: Path) -> dict[str, bytes]:
    return {
        p.name: p.read_bytes()
        for p in sorted(directory.iterdir())
        if p.is_file() and not p.name.startswith(".")
    }


def publish_model_dir(source: Path, dest_root: Path) -> ModelManifest:
    """Copy the version directory ``source`` to ``<dest_root>/<profile>/<version>`` atomically.

    Returns the verified manifest. :class:`ModelExistsError` if the target exists with other
    content.
    """
    manifest = load_manifest(source)
    if source.name != manifest.version:
        raise ValueError("the source directory name differs from the manifest version")
    files = _files_of(source)
    final = Path(dest_root) / manifest.profile.value / manifest.version

    def same_target() -> bool:
        return final.is_dir() and _files_of(final) == files

    if os.path.lexists(final):
        if same_target():
            return manifest
        raise ModelExistsError(
            f"{manifest.profile.value}/{manifest.version} already exists with other content"
        )
    parent = final.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = parent / f".{final.name}.tmp-{uuid.uuid4().hex[:12]}"
    tmp.mkdir()
    try:
        for name, data in files.items():
            write_durable(tmp / name, data)
        fsync_dir(tmp)
        if load_manifest(tmp) != manifest or _files_of(tmp) != files:
            raise ValueError("the copied model differs from its source")
        try:
            os.rename(tmp, final)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            if not same_target():
                raise ModelExistsError(
                    f"{manifest.profile.value}/{manifest.version} already exists with other content"
                ) from None
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    with contextlib.suppress(OSError):
        fsync_dir(parent)
    return manifest
