"""Reading a committed Zarr tree from an object store (ADR-0015). L2 private module.

An object store has no snapshot, and zarr treats a chunk object that does not exist as "all fill
value". A tree that is rewritten under an open reader would therefore be read as a mix: ``time``
of the old version, chunks of the new one, or silent zeros. :class:`RemoteTree` prevents that by
fixing the version of every object when it is opened:

* the tree is listed twice; no root ``zarr.json``: it is not committed (``FileNotFoundError``);
  the two listings differ (keys or ETags): it is being rewritten
  (:class:`~robosearch.storage.errors.StorageError`);
* the reader sees exactly the listed objects: whatever appears later does not exist for it;
* every fetch is one GET whose ETag must equal the listed one; a replaced or deleted object
  raises :class:`StorageError`. (Replacing an object by identical bytes keeps its ETag and is
  harmless.)

Chunks that never existed (zarr does not store chunks holding only the fill value) read as that
value, exactly as on a local disk. A chunk deleted by someone else *before* the tree is opened
cannot be told apart from those.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterable, Mapping
from types import MappingProxyType
from typing import Any, Self

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.core.sync import sync
from zarr.storage import FsspecStore

from robosearch.storage import _s3
from robosearch.storage.errors import StorageError
from robosearch.storage.uri import ZARR_MARKER, object_versions, require_bucket, resolve

__all__ = ["RemoteTree"]


def _slice(data: bytes, byte_range: ByteRequest | None) -> bytes:
    if byte_range is None:
        return data
    if isinstance(byte_range, RangeByteRequest):
        return data[byte_range.start : byte_range.end]
    if isinstance(byte_range, OffsetByteRequest):
        return data[byte_range.offset :]
    suffix = getattr(byte_range, "suffix", None)  # SuffixByteRequest, or something unknown
    if not isinstance(suffix, int):
        raise ValueError(f"unexpected byte range {byte_range!r}")
    return data[max(0, len(data) - suffix) :]


class _SnapshotStore(FsspecStore):
    """A read-only view of exactly the object versions listed when the tree was opened."""

    versions: Mapping[str, str] = MappingProxyType({})  # relative key -> ETag
    label: str = ""

    def with_read_only(self, read_only: bool = False) -> Self:
        clone = type(self)(fs=self.fs, path=self.path, read_only=read_only)
        clone.versions, clone.label = self.versions, self.label
        return clone

    def _changed(self, key: str, what: str) -> StorageError:
        return StorageError(
            f"object {key!r} of {self.label} {what} while the store was being read "
            "(it was rewritten or deleted); open it again"
        )

    async def get(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        version = self.versions.get(key)
        if version is None:
            return None  # did not exist when the tree was opened
        try:
            data, found = await _s3.get_object(self.fs, f"{self.path}/{key}")
        except FileNotFoundError:
            raise self._changed(key, "disappeared") from None
        if found.strip('"') != version:
            raise self._changed(key, "was replaced")
        return prototype.buffer.from_bytes(_slice(data, byte_range))

    async def get_partial_values(
        self, prototype: BufferPrototype, key_ranges: Iterable[tuple[str, ByteRequest | None]]
    ) -> list[Buffer | None]:
        return [await self.get(key, prototype, wanted) for key, wanted in key_ranges]

    async def exists(self, key: str) -> bool:
        return key in self.versions

    async def list(self) -> AsyncIterator[str]:
        for key in self.versions:
            yield key

    async def list_prefix(self, prefix: str) -> AsyncIterator[str]:
        for key in self.versions:
            if key.startswith(prefix):
                yield key

    async def list_dir(self, prefix: str) -> AsyncIterator[str]:
        base = f"{prefix.rstrip('/')}/" if prefix.rstrip("/") else ""
        children = {k[len(base) :].split("/", 1)[0] for k in self.versions if k.startswith(base)}
        for name in sorted(children):
            yield name


class RemoteTree:
    """One open remote tree: ``store`` for zarr, :meth:`close` to release its client."""

    def __init__(self, uri: str) -> None:
        _, root = resolve(uri)
        try:
            listed = object_versions(uri)
        except FileNotFoundError:
            listed = {}
        if f"{root}/{ZARR_MARKER}" not in listed:
            require_bucket(uri)  # a missing bucket is not a missing store
            raise FileNotFoundError(f"no committed Zarr store at {uri}")
        if object_versions(uri) != listed:
            raise StorageError(
                f"{uri} changed while it was being opened (it is being rewritten or deleted); "
                "open it again"
            )
        self._client: Any = _s3.async_filesystem()
        self.store = _SnapshotStore(fs=self._client, read_only=True, path=root)
        self.store.versions = {key.removeprefix(f"{root}/"): v for key, v in listed.items()}
        self.store.label = uri

    def close(self) -> None:
        """Close the store and the HTTP session of its client (idempotent)."""
        client, self._client = self._client, None
        if client is None:
            return
        self.store.close()
        creator: Any = getattr(client, "_s3creator", None)  # set once the client connected
        if creator is not None:
            with _s3.scrubbed_errors():
                sync(creator.__aexit__(None, None, None))
