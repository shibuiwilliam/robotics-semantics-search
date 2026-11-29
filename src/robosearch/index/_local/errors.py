"""Errors raised by the local index backend (all subclass ``RuntimeError``)."""

from __future__ import annotations


class LocalIndexError(RuntimeError):
    """Base class of the local backend's operational errors."""


class IndexLockedError(LocalIndexError):
    """Another writer (this or another process) holds the index directory."""


class IndexCorruptedError(LocalIndexError):
    """The on-disk index is damaged or was written by an incompatible layout."""


class IndexClosedError(LocalIndexError):
    """The backend was closed, or a failed write poisoned it; reopen the index."""
