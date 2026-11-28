"""URI-based storage access (CLAUDE.md invariant 14): everything resolves through fsspec.

L2: imports ``schemas`` (the frozen URI validator/codec), the stdlib and ``fsspec`` only.

Error contract:

* ``ValueError`` -- the *URI or arguments* are malformed (bad scheme, traversal attempt in a
  :func:`join` part, negative range...). Raised by ``schemas.uri`` validation or this module.
* :class:`StorageError` -- the *backend* is unusable (``s3fs``/``gcsfs`` not installed).
* ``FileNotFoundError`` / ``OSError`` -- propagated unchanged from the filesystem.

All functions take and return validated :data:`robosearch.schemas.uri.StorageURI` strings;
local ``file://`` URIs are percent-decoded via ``local_path_from_uri`` (never by hand).

Symlinks: a ``file://`` URI is resolved by the operating system, so it FOLLOWS symlinks and
there is no containment check -- a symlink inside the lake may point anywhere the process can
read or write, and ``join`` only guarantees that a *part* cannot climb out of its base lexically.
The lake directory is trusted; do not place untrusted symlinks in it (a test pins this).

Local files are created with mode ``0o666 & ~umask`` (like ``open(..., "wb")``), not the
owner-only ``0o600`` of ``tempfile.mkstemp``.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
import secrets
from collections.abc import Generator
from pathlib import Path
from typing import Any, BinaryIO, Final, Protocol, cast
from urllib.parse import quote, unquote, urlsplit

from robosearch.schemas.uri import (
    is_local,
    local_path_from_uri,
    uri_scheme,
    validate_storage_uri,
)

__all__ = [
    "FileSystem",
    "StorageError",
    "exists",
    "join",
    "list_dir",
    "makedirs",
    "open_read",
    "open_write",
    "parent",
    "read_bytes",
    "read_range",
    "remove",
    "resolve",
    "size",
    "write_bytes",
]

MAX_RANGE_BYTES: Final[int] = 256 * 1024 * 1024
"""Upper bound for one :func:`read_range` call (a larger ``length`` is a ``ValueError``), so a
hostile byte-range request cannot allocate unbounded memory. Callers page through bigger objects."""

_REMOTE_PACKAGES: Final[dict[str, str]] = {"s3": "s3fs", "gs": "gcsfs"}

_TEMP_NAME: Final[re.Pattern[str]] = re.compile(r"\.[0-9a-f]{8}\.tmp")
"""Name of an in-flight/leftover atomic-write temp file (``.<8 hex>.tmp``). Short on purpose so
that destination names up to the filesystem limit (255 bytes) remain writable."""


class StorageError(RuntimeError):
    """A storage backend is unavailable or failed for a reason other than a missing path."""


class FileSystem(Protocol):
    """The slice of ``fsspec.AbstractFileSystem`` this module uses.

    fsspec ships no type information (no ``py.typed``), so under pyright strict its methods are
    "partially unknown". Every ``fsspec.AbstractFileSystem`` satisfies this protocol; the
    single untyped call site is :func:`_filesystem` (``importlib``, so no ignore comment).
    """

    def exists(self, path: str) -> bool: ...
    def makedirs(self, path: str, exist_ok: bool = ...) -> None: ...
    def size(self, path: str) -> int: ...
    def ls(self, path: str, detail: bool = ...) -> list[str]: ...
    def rm(self, path: str, recursive: bool = ...) -> None: ...
    def open(self, path: str, mode: str = ...) -> BinaryIO: ...


def _filesystem(scheme: str) -> FileSystem:
    try:
        fsspec_module: Any = importlib.import_module("fsspec")
        return cast(FileSystem, fsspec_module.filesystem(scheme))
    except ImportError as exc:
        package = _REMOTE_PACKAGES.get(scheme, scheme)
        raise StorageError(f"install {package} (Phase 5) to use {scheme}:// URIs") from exc


def resolve(uri: str) -> tuple[FileSystem, str]:
    """Validate ``uri`` and return ``(filesystem, path_inside_that_filesystem)``.

    ``file://`` -> ``(LocalFileSystem, absolute decoded path)``; ``s3://b/k`` -> ``(fs,
    "b/<decoded k>")``. Raises :class:`StorageError` when the remote backend package is absent.
    """
    validate_storage_uri(uri)
    scheme = uri_scheme(uri)
    fs = _filesystem(scheme)
    if is_local(uri):
        return fs, str(local_path_from_uri(uri))
    parts = urlsplit(uri)
    return fs, f"{parts.netloc}{unquote(parts.path, errors='strict')}"


def exists(uri: str) -> bool:
    fs, path = resolve(uri)
    return fs.exists(path)


def makedirs(uri: str, *, exist_ok: bool = True) -> None:
    fs, path = resolve(uri)
    fs.makedirs(path, exist_ok=exist_ok)


def size(uri: str) -> int:
    """Size in bytes of the file at ``uri`` (``FileNotFoundError`` if absent)."""
    fs, path = resolve(uri)
    return fs.size(path)


def list_dir(uri: str) -> list[str]:
    """Sorted *names* (decoded, not URIs) of the direct children of the directory ``uri``.

    Compose child URIs with :func:`join`. Leftover atomic-write temp files (``.<8 hex>.tmp``)
    are not listed.
    """
    fs, path = resolve(uri)
    entries = fs.ls(path, detail=False)
    names = (e.rstrip("/").rsplit("/", 1)[-1] for e in entries)
    return sorted(n for n in names if not _TEMP_NAME.fullmatch(n))


def remove(uri: str, *, recursive: bool = False) -> None:
    """Delete the file (or, with ``recursive=True``, the directory tree) at ``uri``."""
    fs, path = resolve(uri)
    fs.rm(path, recursive=recursive)


@contextlib.contextmanager
def open_read(uri: str) -> Generator[BinaryIO]:
    """Open ``uri`` for binary reading (context-managed)."""
    fs, path = resolve(uri)
    with fs.open(path, "rb") as handle:
        yield handle


def _create_temp(directory: Path) -> tuple[int, Path]:
    """Exclusively create ``<directory>/.<8 hex>.tmp`` with mode ``0o666 & ~umask``."""
    for _ in range(100):
        tmp = directory / f".{secrets.token_hex(4)}.tmp"
        try:
            return os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666), tmp
        except FileExistsError:
            continue
    raise StorageError(f"could not create a temp file in {directory}")


@contextlib.contextmanager
def _atomic_local_write(target: Path) -> Generator[BinaryIO]:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = _create_temp(target.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            yield cast(BinaryIO, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def open_write(uri: str) -> Generator[BinaryIO]:
    """Open ``uri`` for binary writing (context-managed, parents created).

    Local files are written atomically: data goes to a temp file in the destination directory
    and ``os.replace`` publishes it on clean exit; if the body raises, the temp file is removed
    and any previous content of ``uri`` is left untouched. Remote objects rely on the
    backend's commit-on-close semantics (and are discarded on error where supported).
    """
    validate_storage_uri(uri)
    if is_local(uri):
        with _atomic_local_write(local_path_from_uri(uri)) as handle:
            yield handle
        return
    fs, path = resolve(uri)
    handle = fs.open(path, "wb")
    try:
        yield handle
    except BaseException:
        discard = getattr(handle, "discard", None)
        if callable(discard):
            discard()
        handle.close()
        raise
    handle.close()


def read_bytes(uri: str) -> bytes:
    with open_read(uri) as handle:
        return handle.read()


def write_bytes(uri: str, data: bytes) -> None:
    """Write ``data`` to ``uri`` with :func:`open_write` semantics (atomic when local)."""
    with open_write(uri) as handle:
        handle.write(data)


def read_range(uri: str, start: int, length: int) -> bytes:
    """Read up to ``length`` bytes beginning at byte offset ``start``.

    Used for MP4/Zarr streaming. A range that runs past EOF returns only the bytes that exist
    (possibly ``b""``); it is not an error. ``start < 0``, ``length < 0``, ``length`` above
    :data:`MAX_RANGE_BYTES` or non-int arguments raise ``ValueError``; so does an invalid ``uri``
    (validated first, also when ``length == 0``).
    """
    validate_storage_uri(uri)
    for name, value in (("start", start), ("length", length)):
        if isinstance(value, bool) or not isinstance(value, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"{name} must be an int, got {value!r}")
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
    if length > MAX_RANGE_BYTES:
        raise ValueError(f"length must be <= {MAX_RANGE_BYTES} bytes, got {length}")
    if length == 0:
        return b""
    with open_read(uri) as handle:
        handle.seek(start)
        return handle.read(length)


def join(base_uri: str, *parts: str) -> str:
    """Append path segments to ``base_uri``; a part can never escape the base.

    Each part is a single segment: non-empty, not ``.``/``..``, no ``/`` or ``\\``, no control
    characters. Parts are percent-encoded (space -> ``%20``, ``%`` -> ``%25``, ``?`` -> ``%3F``,
    ``#`` -> ``%23``, non-ASCII -> UTF-8 escapes), so encoded sequences in a part are literal
    text, never re-interpreted. The result is re-validated. Raises ``ValueError``.
    """
    validate_storage_uri(base_uri)
    segments: list[str] = []
    for part in parts:
        if not part:
            raise ValueError("join: empty path segment")
        if part in (".", ".."):
            raise ValueError(f"join: {part!r} segments are not allowed")
        if "/" in part or "\\" in part:
            raise ValueError(f"join: a part must be one segment, got separator in {part!r}")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in part):
            raise ValueError(f"join: control character in part {part!r}")
        segments.append(quote(part, safe=""))
    return validate_storage_uri("/".join([base_uri, *segments]))


def parent(uri: str) -> str:
    """URI of the containing directory; ``ValueError`` if ``uri`` is already a root."""
    validate_storage_uri(uri)
    head, _, _ = uri.rpartition("/")
    try:
        return validate_storage_uri(head)
    except ValueError:
        raise ValueError(f"URI has no representable parent: {uri!r}") from None
