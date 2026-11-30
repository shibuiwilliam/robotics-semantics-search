"""URI-based storage access (CLAUDE.md invariant 14): everything resolves through fsspec.

L2: imports ``schemas`` (the frozen URI validator/codec), the stdlib and ``fsspec`` only
(plus the private ``storage`` modules).

Error contract:

* ``ValueError`` -- the *URI or arguments* are malformed (bad scheme, traversal attempt in a
  :func:`join` part, negative range...). Raised by ``schemas.uri`` validation or this module.
* :class:`StorageError` -- the *backend* is unusable (``s3fs``/``gcsfs`` not installed, no S3
  endpoint configured, request failed) or an operation is not supported on it.
* ``FileNotFoundError`` / ``OSError`` -- propagated unchanged from the filesystem.

Existence (:func:`exists`): callers redo, overwrite or delete work when something "is not
there", so on a remote store ``False`` means a definite "no such object". A refused, failed or
timed-out request raises, and so does a missing bucket. ``file://`` keeps the filesystem's own
answer, which is also ``False`` when the path cannot be examined (``PermissionError``): to
tell the two apart, read the object (:func:`size`, :func:`read_bytes`).

All functions take and return validated :data:`robosearch.schemas.uri.StorageURI` strings;
local ``file://`` URIs are percent-decoded via ``local_path_from_uri`` (never by hand).

Symlinks: a ``file://`` URI is resolved by the operating system, so it FOLLOWS symlinks and
there is no containment check -- a symlink inside the lake may point anywhere the process can
read or write, and ``join`` only guarantees that a *part* cannot climb out of its base lexically.
The lake directory is trusted; do not place untrusted symlinks in it (a test pins this).

Local files are created with mode ``0o666 & ~umask`` (like ``open(..., "wb")``), not the
owner-only ``0o600`` of ``tempfile.mkstemp``.

``s3://`` (ADR-0015; client configuration and error scrubbing in ``storage._s3``). An object
store has no directories and no rename, so:

* a single object is published by uploading a finished local file (all or nothing);
* a *tree* (a Zarr store) is published by :func:`publish_tree` and committed by its marker
  object, deleted first and uploaded last. A ``*.zarr`` tree without its root ``zarr.json``
  does not exist for readers (:func:`exists`);
* :func:`makedirs` creates nothing, and no function here ever creates a bucket;
* a server may keep emptied folders and report them as directory entries: only *objects* count
  (:func:`object_sizes`);
* concurrent writers of one object use :func:`read_versioned` and :func:`put_if` (``If-Match`` /
  ``If-None-Match``); a server that ignores those conditions is refused.
"""

from __future__ import annotations

import contextlib
import importlib
import os
import re
import secrets
import shutil
import tempfile
from collections.abc import Generator
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Final, Protocol, cast
from urllib.parse import quote, unquote, urlsplit

from robosearch.schemas.uri import (
    is_local,
    local_path_from_uri,
    uri_scheme,
    validate_storage_uri,
)
from robosearch.storage import _s3
from robosearch.storage.errors import StorageError

__all__ = [
    "FileSystem",
    "StorageError",
    "exists",
    "join",
    "list_dir",
    "local_store_path",
    "makedirs",
    "object_sizes",
    "object_versions",
    "open_read",
    "open_write",
    "parent",
    "publish_tree",
    "put_if",
    "read_bytes",
    "read_range",
    "read_versioned",
    "remove",
    "require_bucket",
    "resolve",
    "size",
    "tree_size",
    "upload",
    "write_bytes",
]

MAX_RANGE_BYTES: Final[int] = 256 * 1024 * 1024
"""Upper bound for one :func:`read_range` call (a larger ``length`` is a ``ValueError``), so a
hostile byte-range request cannot allocate unbounded memory. Callers page through bigger objects."""

_REMOTE_PACKAGES: Final[dict[str, str]] = {"s3": "s3fs", "gs": "gcsfs"}

_TEMP_NAME: Final[re.Pattern[str]] = re.compile(r"\.[0-9a-f]{8}\.tmp")
"""Name of an in-flight/leftover atomic-write temp file (``.<8 hex>.tmp``). Short on purpose so
that destination names up to the filesystem limit (255 bytes) remain writable."""

ZARR_MARKER: Final[str] = "zarr.json"
"""Root metadata object of a Zarr v3 store: the commit marker of a remote tree."""

_EPISODE_MARKER: Final[str] = "ground_truth.json"
_ZARR_SUFFIX: Final[str] = ".zarr"
_MAX_SUFFIX_CHARS: Final[int] = 16


class FileSystem(Protocol):
    """The slice of ``fsspec.AbstractFileSystem`` this module uses.

    fsspec ships no type information (no ``py.typed``), so under pyright strict its methods are
    "partially unknown". Every ``fsspec.AbstractFileSystem`` satisfies this protocol; the
    single untyped call site is :func:`_filesystem` (``importlib``, so no ignore comment).
    """

    def exists(self, path: str) -> bool: ...
    def info(self, path: str) -> dict[str, Any]: ...
    def makedirs(self, path: str, exist_ok: bool = ...) -> None: ...
    def size(self, path: str) -> int: ...
    def ls(self, path: str, detail: bool = ...) -> list[str]: ...
    def rm(self, path: str, recursive: bool = ...) -> None: ...
    def open(self, path: str, mode: str = ...) -> BinaryIO: ...
    def find(self, path: str, detail: bool = ...) -> Any: ...
    def rm_file(self, path: str) -> None: ...
    def put_file(self, lpath: str, rpath: str) -> None: ...
    def get_file(self, rpath: str, lpath: str) -> None: ...


def _filesystem(scheme: str) -> FileSystem:
    if scheme == "s3":  # explicit endpoint and credentials from the settings only
        return cast(FileSystem, _s3.filesystem())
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


def local_store_path(uri: str) -> Path | None:
    """For a data-lake store: the local path of a ``file://`` URI, ``None`` for ``s3://``.

    Any other scheme (``gs://``) is not supported for lake data: :class:`StorageError`.
    """
    validate_storage_uri(uri)
    if is_local(uri):
        return local_path_from_uri(uri)
    if uri_scheme(uri) == "s3":
        return None
    raise StorageError(
        f"{uri_scheme(uri)}:// is not supported for the data lake; use file:// or s3:// (ADR-0015)"
    )


def exists(uri: str) -> bool:
    """Whether ``uri`` exists. On a remote store a ``*.zarr`` tree exists only when committed
    (its root ``zarr.json`` is there): the leftovers of a killed writer count as absent.

    Remote: ``False`` only for a definite "not found"; any other failure (permissions, server
    error, time-out, unreachable) propagates and a missing bucket is a :class:`StorageError`.
    ``file://``: ``False`` also when the path cannot be examined (see the module docstring).
    """
    fs, path = resolve(uri)
    if is_local(uri):
        return fs.exists(path)
    if path.endswith(_ZARR_SUFFIX):
        path = f"{path}/{ZARR_MARKER}"
    return _present(fs, path)


def _present(fs: FileSystem, path: str) -> bool:
    """Existence on a remote store. Never ``fs.exists``: backends swallow errors there."""
    try:
        fs.info(path)
    except FileNotFoundError:
        _require_bucket(fs, path)
        return False
    return True


def makedirs(uri: str, *, exist_ok: bool = True) -> None:
    """Create the directory ``uri``. A no-op on a remote store (object stores have none, and a
    backend ``makedirs`` could create a bucket); ``exist_ok=False`` is still honoured."""
    fs, path = resolve(uri)
    if is_local(uri):
        fs.makedirs(path, exist_ok=exist_ok)
    elif not exist_ok and _present(fs, path):
        raise FileExistsError(f"already exists: {uri}")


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


def object_sizes(uri: str) -> dict[str, int]:
    """``bucket/key -> size`` of every object at or below ``uri`` on a remote store, sorted.

    Directory entries (a server's emptied folders) are not objects and are left out. A missing
    prefix gives ``{}``. ``file://`` URIs are refused (``ValueError``).
    """
    if is_local(uri):
        raise ValueError(f"object listings are for remote stores only, got {uri!r}")
    fs, path = resolve(uri)
    return _objects(fs, path)


def _listing(fs: FileSystem, path: str) -> dict[str, dict[str, Any]]:
    listing = cast("dict[str, dict[str, Any]]", fs.find(path, detail=True))
    return {
        key.lstrip("/"): info
        for key, info in sorted(listing.items())
        if info.get("type") != "directory"
    }


def _objects(fs: FileSystem, path: str) -> dict[str, int]:
    return {key: int(info["size"]) for key, info in _listing(fs, path).items()}


def object_versions(uri: str) -> dict[str, str]:
    """``bucket/key -> ETag`` (unquoted) of every object at or below ``uri`` on a remote store;
    like :func:`object_sizes`. :class:`StorageError` if the server reports no ETag."""
    if is_local(uri):
        raise ValueError(f"object listings are for remote stores only, got {uri!r}")
    fs, path = resolve(uri)
    versions = {key: str(info.get("ETag") or "") for key, info in _listing(fs, path).items()}
    if not all(versions.values()):
        raise StorageError(f"the server lists objects of {uri} without an ETag")
    return {key: etag.strip('"') for key, etag in versions.items()}


def _remote_key(uri: str) -> tuple[FileSystem, str]:
    if local_store_path(uri) is not None:
        raise ValueError(f"versioned objects are for remote stores only, got {uri!r}")
    return resolve(uri)


def read_versioned(uri: str) -> tuple[bytes, str] | None:
    """The remote object ``uri`` as ``(bytes, version)`` of one and the same read; ``None`` when
    it does not exist (a missing bucket is a :class:`StorageError`)."""
    fs, key = _remote_key(uri)
    try:
        return _s3.read_versioned(key)
    except FileNotFoundError:
        _require_bucket(fs, key)
        return None


def put_if(uri: str, data: bytes, version: str | None) -> bool:
    """Write the remote object ``uri`` only if it is still at ``version`` (from
    :func:`read_versioned`), or only if it does not exist (``version=None``).

    ``False``: someone else wrote or removed it, nothing was written (read it again and retry).
    :class:`StorageError`: missing bucket, or a server that ignores conditional writes.
    """
    fs, key = _remote_key(uri)
    try:
        _s3.require_conditional_writes(key)
        return _s3.put_if(key, data, version)
    except OSError:
        _require_bucket(fs, key)
        raise


def _require_bucket(fs: FileSystem, key: str) -> None:
    """:class:`StorageError` when the bucket is missing or refused; other failures of the check
    propagate as they are."""
    bucket = key.split("/", 1)[0]
    try:
        fs.info(bucket)
    except (FileNotFoundError, PermissionError):
        raise StorageError(
            f"the bucket {bucket!r} does not exist or is not accessible "
            "(the lake never creates buckets)"
        ) from None


def require_bucket(uri: str) -> None:
    """:class:`StorageError` unless the bucket of the remote ``uri`` exists and is accessible."""
    fs, path = resolve(uri)
    if not is_local(uri):
        _require_bucket(fs, path)


def _upload(fs: FileSystem, source: Path, key: str) -> None:
    """Upload one finished file as the object ``key`` (all or nothing)."""
    try:
        fs.put_file(str(source), key)
    except OSError:
        _require_bucket(fs, key)  # a server may report a missing bucket as "access denied"
        raise


def upload(source: Path, uri: str) -> None:
    """Publish the local file ``source`` as the single remote object ``uri``."""
    if is_local(uri):
        raise ValueError(f"upload is for remote stores only, got {uri!r}")
    fs, path = resolve(uri)
    _upload(fs, source, path)


def _delete_object(fs: FileSystem, key: str) -> None:
    """Delete one object; failures raise (bulk deletion would silently skip them)."""
    with contextlib.suppress(FileNotFoundError):
        fs.rm_file(key)


def _is_commit_marker(key: str) -> bool:
    head, _, name = key.rpartition("/")
    return name == _EPISODE_MARKER or (name == ZARR_MARKER and head.endswith(_ZARR_SUFFIX))


def remove(uri: str, *, recursive: bool = False) -> None:
    """Delete the file (or, with ``recursive=True``, the directory tree) at ``uri``.

    On a remote store the commit markers of a tree (``ground_truth.json``, ``*.zarr/zarr.json``)
    are deleted first, so an interrupted removal never leaves something that reads as complete.
    """
    fs, path = resolve(uri)
    if is_local(uri):
        fs.rm(path, recursive=recursive)
        return
    keys = list(_objects(fs, path))
    if not keys:
        raise FileNotFoundError(f"nothing to remove at {uri}")
    if not recursive and keys != [path]:
        raise ValueError(f"{uri} holds several objects; pass recursive=True")
    for key in sorted(keys, key=lambda k: not _is_commit_marker(k)):
        _delete_object(fs, key)


@contextlib.contextmanager
def open_read(uri: str) -> Generator[BinaryIO]:
    """Open ``uri`` for binary reading (context-managed)."""
    fs, path = resolve(uri)
    guard = contextlib.nullcontext() if is_local(uri) else _s3.scrubbed_errors()
    with guard, fs.open(path, "rb") as handle:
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
    and any previous content of ``uri`` is left untouched. Remote objects are written to a local
    temporary file that is uploaded only on clean exit (a backend write handle would publish the
    partial data of a failed body).
    """
    validate_storage_uri(uri)
    if is_local(uri):
        with _atomic_local_write(local_path_from_uri(uri)) as handle:
            yield handle
        return
    fs, path = resolve(uri)
    suffix = PurePosixPath(path).suffix[:_MAX_SUFFIX_CHARS]  # the backend derives a content type
    with tempfile.TemporaryDirectory(prefix="robosearch-upload-") as scratch:
        staged = Path(scratch) / f"object{suffix}"
        with staged.open("wb") as handle:
            yield handle
        _upload(fs, staged, path)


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


# ------------------------------------------------------------------------------------- trees
def _local_files(base: Path) -> dict[str, Path]:
    """``relative posix path -> file`` of every file below ``base``, in sorted order."""
    found = {p.relative_to(base).as_posix(): p for p in base.rglob("*") if p.is_file()}
    return dict(sorted(found.items()))


def publish_tree(local_dir: Path, uri: str, commit_marker: str = ZARR_MARKER) -> None:
    """Publish the finished directory ``local_dir`` as the tree ``uri`` (replacing it).

    ``commit_marker`` is the relative path of the file whose presence means "complete"; it must
    exist in ``local_dir``. Local: a copy renamed into place (``zarr_store.publish_dir``).
    Remote: (1) delete the old marker, (2) delete every other old object and check that none is
    left, (3) upload every file but the marker and check that all of them are stored with their
    size, (4) upload the marker. A writer that fails or is killed at any point leaves the tree
    absent (never partial); publishing again repairs it. Concurrent publishers of one tree are
    not supported.

    Raises:
        ValueError: ``local_dir`` has no ``commit_marker`` (nothing is touched).
        StorageError: old objects survived deletion, or uploaded objects are missing.
    """
    validate_storage_uri(uri)
    files = _local_files(local_dir)
    if commit_marker not in files:
        raise ValueError(f"the tree to publish has no commit marker {commit_marker!r}")
    if is_local(uri):
        from robosearch.storage.zarr_store import publish_dir  # zarr_store imports this module

        target = local_path_from_uri(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{secrets.token_hex(4)}.tmp"
        try:
            shutil.copytree(local_dir, tmp)
            publish_dir(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return
    fs, root = resolve(uri)
    _require_bucket(fs, root)
    marker_key = f"{root}/{commit_marker}"
    _delete_object(fs, marker_key)
    for key in _objects(fs, root):
        _delete_object(fs, key)
    survivors = _objects(fs, root)
    if survivors:
        raise StorageError(f"could not delete {len(survivors)} old object(s) of {uri}")
    expected: dict[str, int] = {}
    for rel, source in files.items():
        if rel != commit_marker:
            expected[f"{root}/{rel}"] = source.stat().st_size
            _upload(fs, source, f"{root}/{rel}")
    stored = _objects(fs, root)
    wrong = sorted(key for key, size_ in expected.items() if stored.get(key) != size_)
    if wrong:
        raise StorageError(
            f"upload of {uri} is incomplete: {len(wrong)} of {len(expected)} objects are "
            "missing or have the wrong size; the tree was not committed"
        )
    _upload(fs, files[commit_marker], marker_key)


def tree_size(uri: str) -> int:
    """Bytes of the file at ``uri``, or of every file below it (``FileNotFoundError`` if none)."""
    fs, path = resolve(uri)
    if is_local(uri):
        local = local_path_from_uri(uri)
        if local.is_file():
            return local.stat().st_size
        if not local.is_dir():
            raise FileNotFoundError(f"nothing at {uri}")
        return sum(f.stat().st_size for f in local.rglob("*") if f.is_file())
    sizes = _objects(fs, path)
    if not sizes:
        raise FileNotFoundError(f"nothing at {uri}")
    return sum(sizes.values())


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
