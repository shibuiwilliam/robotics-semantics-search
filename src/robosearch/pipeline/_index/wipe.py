"""The ONE place where an index and its resume ledger are destroyed.

``index_run(rebuild=True)`` (and the "ledger without index" cleanup) go through these two
functions. The index itself is reset by the backend (``index.local_backend.reset_local_index``):
it takes the writer lock, so a live holder (this or another process) makes it raise
:class:`~robosearch.index.local_backend.IndexLockedError` BEFORE anything is deleted, and only
files the backend owns are removed (unrelated files in the directory survive). The ledger is
removed only after the index reset succeeded.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from robosearch.index.local_backend import reset_local_index
from robosearch.schemas.uri import uri_from_local_path

__all__ = ["drop_orphan_ledger", "wipe_index"]


def wipe_index(index_path: Path, ledger_dir: Path) -> None:
    """Reset the local index at ``index_path`` and delete its resume ledger.

    Raises:
        IndexLockedError: a live writer holds the index; nothing was deleted.
    """
    reset_local_index(uri_from_local_path(index_path))
    shutil.rmtree(ledger_dir, ignore_errors=True)


def drop_orphan_ledger(ledger_dir: Path) -> None:
    """A ledger without its index is meaningless: delete just the ledger."""
    shutil.rmtree(ledger_dir, ignore_errors=True)
