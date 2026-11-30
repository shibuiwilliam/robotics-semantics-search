"""An in-memory stand-in for an object store, for hermetic tests of the ``s3://`` code paths.

It replaces the two client factories of ``storage._s3`` (so neither ``s3fs`` nor a server is
needed) with fsspec's memory filesystem plus the server behaviour the lake has to cope with:

* an upload into a missing bucket is refused ("Access Denied", as the test server does) while
  listing one raises ``FileNotFoundError``;
* emptied folders linger, and ``find`` of one reports the folder itself as a *directory* entry
  (SeaweedFS behind ``s3fs``);

* every object has an ETag (the MD5 of its bytes), reported by ``find`` and by each read, and
  conditional writes are honoured (``ignore_conditions`` makes a server that does not);

and every mutating call is recorded so that tests can assert the publish order and inject
failures (``before_put`` runs just before a write is applied: "another writer").
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from robosearch.storage import _s3
from robosearch.storage import uri as su

BUCKET = "lake-bucket"
ROOT = f"s3://{BUCKET}/lake"

# fsspec ships no type information: it is reached through ``Any`` (as in ``storage.uri``).
_MEMORY: Any = importlib.import_module("fsspec.implementations.memory").MemoryFileSystem
_ASYNC_WRAPPER: Any = importlib.import_module(
    "fsspec.implementations.asyn_wrapper"
).AsyncFileSystemWrapper


class InjectedFault(OSError):
    """The failure a test injects into the fake store."""


def _key(path: object) -> str:
    return str(path).lstrip("/")


def etag_of(data: bytes) -> str:
    return f'"{hashlib.md5(data).hexdigest()}"'


def _reset_memory() -> None:
    _MEMORY.store.clear()
    _MEMORY.pseudo_dirs[:] = [""]


class FakeObjectStore:
    """A memory filesystem (``fs``) with S3-like bucket rules, a log and fault injection."""

    def __init__(self) -> None:
        self.fs: Any = _MEMORY(skip_instance_cache=True)
        self.ops: list[tuple[str, str]] = []
        self.fail_put: Callable[[str], bool] = lambda key: False
        self.drop_put: Callable[[str], bool] = lambda key: False
        self.before_put: Callable[[str], None] = lambda key: None
        self.ignore_conditions = False
        real_remove: Callable[[str], None] = self.fs.rm_file
        real_makedirs: Callable[..., None] = self.fs.makedirs
        real_find: Callable[..., dict[str, Any]] = self.fs.find
        folders: set[str] = set()

        def put_file(lpath: str, rpath: str) -> None:
            self._write(_key(rpath), Path(lpath).read_bytes())

        def rm_file(path: str) -> None:
            self.ops.append(("rm", _key(path)))
            if self.fs.exists(path):
                real_remove(path)

        def makedirs(path: str, exist_ok: bool = False) -> None:
            self.ops.append(("makedirs", _key(path)))
            real_makedirs(path, exist_ok=exist_ok)

        def find(path: str, *args: Any, detail: bool = False, **kwargs: Any) -> Any:
            if not self.fs.exists(_key(path).split("/", 1)[0]):
                raise FileNotFoundError("The specified bucket does not exist")
            entries = dict(real_find(path, detail=True))
            root = _key(path).rstrip("/")
            for name in entries:
                parts = _key(name).split("/")
                folders.update("/".join(parts[:i]) for i in range(1, len(parts)))
            if not entries and root in folders:
                entries[root] = {"name": root, "size": 0, "type": "directory"}
            for name, info in list(entries.items()):
                if info["type"] != "directory":
                    entries[name] = {**info, "ETag": etag_of(self.read(_key(name)))}
            return entries if detail else sorted(entries)

        self.fs.find = find
        self.fs.put_file = put_file
        self.fs.rm_file = rm_file
        self.fs.makedirs = makedirs
        self.delete: Callable[[str], None] = real_remove  # not recorded: the "other process"
        self.fs.mkdir(BUCKET)

    def _write(self, key: str, data: bytes, condition: tuple[str | None] | None = None) -> bool:
        """One object write; ``condition`` is ``(required ETag or None for "absent",)``."""
        if not self.fs.exists(key.split("/", 1)[0]):
            raise PermissionError("Access Denied.")
        self.before_put(key)
        if condition is not None and not self.ignore_conditions:
            current = etag_of(self.read(key)) if self.fs.isfile(key) else None
            if current != condition[0]:
                return False
        self.ops.append(("put", key))
        if self.fail_put(key):
            raise InjectedFault(f"injected upload failure: {key.rsplit('/', 1)[-1]}")
        if not self.drop_put(key):  # a dropped upload "succeeds" and stores nothing
            self.put(key, data)
        return True

    # -- the versioned-object primitives of ``storage._s3``
    async def get_object(self, client: object, key: str) -> tuple[bytes, str]:
        return self.read_versioned(key)

    def read_versioned(self, key: str) -> tuple[bytes, str]:
        if not self.fs.isfile(key):
            raise FileNotFoundError("The specified key does not exist.")
        data = self.read(key)
        return data, etag_of(data)

    def put_if(self, key: str, data: bytes, etag: str | None) -> bool:
        return self._write(_key(key), data, (etag,))

    # -- test helpers (none of them is recorded)
    def put(self, key: str, data: bytes) -> None:
        self.fs.pipe_file(key, data)

    def read(self, key: str) -> bytes:
        return cast("bytes", self.fs.cat_file(key))

    def exists(self, path: str) -> bool:
        return bool(self.fs.exists(path))

    def keys(self, prefix: str = BUCKET) -> list[str]:
        """The keys of the objects at or below ``prefix`` (folder entries excluded)."""
        found = cast("dict[str, dict[str, Any]]", self.fs.find(prefix, detail=True))
        return sorted(_key(k) for k, info in found.items() if info["type"] != "directory")

    def objects_below(self, uri: str) -> dict[str, bytes]:
        """``relative key -> bytes`` of every object below ``uri``."""
        root = uri.removeprefix("s3://")
        return {key[len(root) + 1 :]: self.read(key) for key in self.keys(root)}


def local_tree(path: Path) -> dict[str, bytes]:
    return {p.relative_to(path).as_posix(): p.read_bytes() for p in path.rglob("*") if p.is_file()}


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeObjectStore]:
    """A fresh fake object store serving every ``s3://`` URI; the bucket ``lake-bucket`` exists."""
    _reset_memory()
    fake = FakeObjectStore()

    def sync_client() -> su.FileSystem:
        return cast("su.FileSystem", fake.fs)

    def async_client() -> Any:
        return _ASYNC_WRAPPER(fake.fs, asynchronous=True)

    monkeypatch.setattr(_s3, "filesystem", sync_client)
    monkeypatch.setattr(_s3, "async_filesystem", async_client)
    monkeypatch.setattr(_s3, "get_object", fake.get_object)
    monkeypatch.setattr(_s3, "read_versioned", fake.read_versioned)
    monkeypatch.setattr(_s3, "put_if", fake.put_if)
    _s3.reset_clients()
    try:
        yield fake
    finally:
        _reset_memory()
