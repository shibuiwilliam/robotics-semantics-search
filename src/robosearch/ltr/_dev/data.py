"""Read-only loading of a PINNED Tier 1 qrels version (never "the newest")."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from robosearch.ltr._dev.guards import (
    DevInputError,
    check_corpus,
    check_no_protected_path,
    check_version,
)
from robosearch.ltr._labels.tier1_qrels import MANIFEST_FILE, Qrels, read_tier1_qrels

__all__ = ["PinnedQrels", "load_pinned_qrels"]


@dataclass(frozen=True, slots=True, eq=False)
class PinnedQrels:
    """The qrels of one explicit version and the sha256 of its manifest (an input hash)."""

    qrels: Qrels
    version: str
    manifest_sha256: str


def load_pinned_qrels(labels_root: Path, corpus: str, version: str | None) -> PinnedQrels:
    """``labels_root/<corpus>/<version>`` with every file hash verified (``read_tier1_qrels``).

    ``version`` must be a pinned name (:func:`~robosearch.ltr._dev.guards.check_version`); a
    directory that does not exist is an error, there is no fallback to another version.
    """
    pinned = check_version(version)
    check_corpus(corpus)
    check_no_protected_path(labels_root)
    location = labels_root / corpus / pinned
    manifest = location / MANIFEST_FILE
    if not manifest.is_file():
        raise DevInputError(f"no Tier 1 qrels version {pinned!r} for corpus {corpus!r}")
    blob = manifest.read_bytes()
    return PinnedQrels(read_tier1_qrels(str(location)), pinned, hashlib.sha256(blob).hexdigest())
