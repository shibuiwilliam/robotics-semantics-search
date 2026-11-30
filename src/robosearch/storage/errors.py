"""Errors shared by the storage modules (re-exported as ``storage.uri.StorageError``)."""

from __future__ import annotations

__all__ = ["StorageError"]


class StorageError(RuntimeError):
    """A storage backend is unavailable or failed for a reason other than a missing path."""
