"""The ONE place where an index and its resume ledger are destroyed.

``index_run(rebuild=True)`` (and the "ledger without index" cleanup) go through these two
functions. The index itself is reset by its backend: the injected factory's ``reset`` when it has
one (`ResettableIndexBackendFactory`), else the local backend's. A reset takes the writer lock,
so a live holder (this or another process) makes it raise
:class:`~robosearch.index.local_backend.IndexLockedError` BEFORE anything is deleted; it refuses
a directory holding another backend's index (``ValueError``) and removes only what its backend
owns (unrelated files in the directory survive). The ledger is removed only after the index reset
succeeded.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from robosearch.index.base import IndexBackendFactory, ResettableIndexBackendFactory
from robosearch.index.local_backend import reset_local_index
from robosearch.schemas.uri import uri_from_local_path

__all__ = ["drop_orphan_ledger", "wipe_index"]


def wipe_index(
    index_path: Path, ledger_dir: Path, factory: IndexBackendFactory | None = None
) -> None:
    """Reset the index at ``index_path`` and delete its resume ledger.

    Raises:
        IndexLockedError: a live writer holds the index; nothing was deleted.
        ValueError: the directory holds an index of another backend; nothing was deleted.
        IndexUnavailableError: a server-backed index could not be reset; the ledger is kept.
    """
    location = uri_from_local_path(index_path)
    if isinstance(factory, ResettableIndexBackendFactory):
        factory.reset(location)
    else:
        reset_local_index(location)
    shutil.rmtree(ledger_dir, ignore_errors=True)


def drop_orphan_ledger(ledger_dir: Path) -> None:
    """A ledger without its index is meaningless: delete just the ledger.

    Call it only after the backend factory accepted the location, so that nothing is removed
    next to another backend's index.
    """
    shutil.rmtree(ledger_dir, ignore_errors=True)
