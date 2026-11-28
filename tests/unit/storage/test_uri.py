"""``storage.uri``: fsspec-backed resolution, atomic writes, range reads, safe ``join``."""

from __future__ import annotations

import importlib.util
import os
import re
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path, validate_storage_uri
from robosearch.storage import uri as su
from robosearch.storage.uri import StorageError

pytestmark = pytest.mark.unit

HOSTILE_NAMES = [
    "plain.bin",
    "with space.bin",
    "literal%20percent.bin",
    "100%.bin",
    "héllo-日本語.bin",
    "hash#tag.bin",
    "what?.bin",
    "a&b=c;d.bin",
    "emoji-\U0001f916.bin",
]


@pytest.mark.parametrize("name", HOSTILE_NAMES)
def test_file_roundtrip_hostile_names(tmp_path: Path, name: str) -> None:
    base = uri_from_local_path(tmp_path / "dir with space")
    target = su.join(base, name)
    validate_storage_uri(target)
    su.makedirs(base)
    with su.open_write(target) as fh:
        fh.write(b"payload")
    assert su.exists(target)
    assert (tmp_path / "dir with space" / name).read_bytes() == b"payload"
    assert local_path_from_uri(target) == tmp_path / "dir with space" / name
    assert su.read_bytes(target) == b"payload"
    assert su.size(target) == 7
    assert su.list_dir(base) == [name]
    assert su.parent(target) == base
    su.remove(target)
    assert not su.exists(target)


def test_percent_literal_not_double_decoded(tmp_path: Path) -> None:
    base = uri_from_local_path(tmp_path)
    literal = su.join(base, "a%20b")
    spaced = su.join(base, "a b")
    assert literal != spaced
    with su.open_write(literal) as fh:
        fh.write(b"L")
    assert not su.exists(spaced)
    assert (tmp_path / "a%20b").read_bytes() == b"L"


def test_resolve_local_returns_decoded_path(tmp_path: Path) -> None:
    uri = uri_from_local_path(tmp_path / "x y")
    fs, path = su.resolve(uri)
    assert path == str(tmp_path / "x y")
    assert type(fs).__name__ == "LocalFileSystem"


@pytest.mark.parametrize(
    ("bad", "pattern"),
    [
        ("", "non-empty"),
        ("relative/path", "scheme"),
        ("http://x/y", "unsupported storage URI scheme"),
        ("file://rel/x", "host"),
        ("file:///a/../b", r"'\.' or '\.\.'"),
    ],
)
def test_resolve_rejects_invalid_uri(bad: str, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        su.resolve(bad)


def test_open_write_creates_parents(tmp_path: Path) -> None:
    target = su.join(uri_from_local_path(tmp_path), "a", "b", "c.bin")
    with su.open_write(target) as fh:
        fh.write(b"x")
    assert (tmp_path / "a" / "b" / "c.bin").read_bytes() == b"x"


def test_atomic_write_failure_leaves_no_temp_and_keeps_old(tmp_path: Path) -> None:
    target_path = tmp_path / "t.bin"
    target_path.write_bytes(b"old")
    target = uri_from_local_path(target_path)
    with pytest.raises(RuntimeError, match="boom"), su.open_write(target) as fh:
        fh.write(b"partial")
        raise RuntimeError("boom")
    assert target_path.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["t.bin"]


def test_atomic_write_failure_on_new_file_leaves_nothing(tmp_path: Path) -> None:
    target = uri_from_local_path(tmp_path / "new.bin")
    with pytest.raises(KeyError, match="x"), su.open_write(target) as fh:
        fh.write(b"partial")
        raise KeyError("x")
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_success_leaves_only_target(tmp_path: Path) -> None:
    target = uri_from_local_path(tmp_path / "ok.bin")
    with su.open_write(target) as fh:
        fh.write(b"one")
    with su.open_write(target) as fh:
        fh.write(b"two")
    assert [p.name for p in tmp_path.iterdir()] == ["ok.bin"]
    assert su.read_bytes(target) == b"two"


@pytest.fixture
def blob(tmp_path: Path) -> str:
    uri = uri_from_local_path(tmp_path / "blob.bin")
    (tmp_path / "blob.bin").write_bytes(bytes(range(100)))
    return uri


def test_read_range_basic(blob: str) -> None:
    assert su.read_range(blob, 0, 4) == bytes([0, 1, 2, 3])
    assert su.read_range(blob, 10, 5) == bytes(range(10, 15))
    assert su.read_range(blob, 99, 1) == bytes([99])


def test_read_range_short_at_eof(blob: str) -> None:
    assert su.read_range(blob, 95, 50) == bytes(range(95, 100))
    assert su.read_range(blob, 100, 10) == b""
    assert su.read_range(blob, 5000, 10) == b""
    assert su.read_range(blob, 0, 10_000) == bytes(range(100))


def test_read_range_zero_length(blob: str) -> None:
    assert su.read_range(blob, 3, 0) == b""


@pytest.mark.parametrize(("start", "length"), [(-1, 4), (0, -1), (-5, -5)])
def test_read_range_negative_args(blob: str, start: int, length: int) -> None:
    with pytest.raises(ValueError, match=r"(start|length) must be >= 0"):
        su.read_range(blob, start, length)


def test_read_range_non_int_args(blob: str) -> None:
    with pytest.raises(ValueError, match="start must be an int"):
        su.read_range(blob, 1.5, 3)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="length must be an int"):
        su.read_range(blob, 0, True)
    with pytest.raises(ValueError, match="start must be an int"):
        su.read_range(blob, "0", 3)  # pyright: ignore[reportArgumentType]


def test_read_range_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope"):
        su.read_range(uri_from_local_path(tmp_path / "nope"), 0, 4)


def test_list_dir_sorted_and_remove_recursive(tmp_path: Path) -> None:
    root = uri_from_local_path(tmp_path / "d")
    for name in ("b", "a", "c d"):
        with su.open_write(su.join(root, name, "f.bin")) as fh:
            fh.write(b"1")
    assert su.list_dir(root) == ["a", "b", "c d"]
    su.remove(root, recursive=True)
    assert not su.exists(root)


def test_makedirs_exist_ok(tmp_path: Path) -> None:
    uri = su.join(uri_from_local_path(tmp_path), "m", "n")
    su.makedirs(uri)
    su.makedirs(uri)
    with pytest.raises(FileExistsError, match="n"):
        su.makedirs(uri, exist_ok=False)


# ------------------------------------------------------------------------------------ join


@pytest.mark.parametrize(
    "parts",
    [
        ("..",),
        (".",),
        ("",),
        ("a/b",),
        ("a/../b",),
        ("/abs",),
        ("a\\b",),
        ("..\\x",),
        ("ok", ""),
        ("ok", ".."),
        ("tab\there",),
        ("nul\x00",),
        ("new\nline",),
    ],
)
def test_join_rejects_traversal_and_separators(tmp_path: Path, parts: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="join:"):
        su.join(uri_from_local_path(tmp_path), *parts)


def test_join_encoded_traversal_is_literal(tmp_path: Path) -> None:
    base = uri_from_local_path(tmp_path)
    for sneaky in ("%2e%2e", "..%2f..", "%2F", "a%2fb"):
        uri = su.join(base, sneaky)
        assert local_path_from_uri(uri) == tmp_path / sneaky
        assert su.parent(uri) == base


def test_join_encodes_specials(tmp_path: Path) -> None:
    base = uri_from_local_path(tmp_path)
    uri = su.join(base, "a b#c?d%e")
    assert uri.endswith("/a%20b%23c%3Fd%25e")
    assert local_path_from_uri(uri).name == "a b#c?d%e"


def test_join_multiple_parts_and_no_parts(tmp_path: Path) -> None:
    base = uri_from_local_path(tmp_path)
    assert su.join(base) == base
    assert su.join(base, "x", "y z") == base + "/x/y%20z"


def test_join_validates_base() -> None:
    with pytest.raises(ValueError, match="whitespace"):
        su.join("not a uri", "x")
    with pytest.raises(ValueError, match="empty segment or a trailing slash"):
        su.join("file:///a/", "x")


def test_join_remote_base() -> None:
    assert su.join("s3://bucket/prefix", "a b") == "s3://bucket/prefix/a%20b"
    assert su.join("gs://bucket/p", "k") == "gs://bucket/p/k"


def test_parent_and_root() -> None:
    assert su.parent("file:///a/b/c") == "file:///a/b"
    assert su.parent("s3://bucket/a/b") == "s3://bucket/a"
    with pytest.raises(ValueError, match="no representable parent"):
        su.parent("file:///a")
    with pytest.raises(ValueError, match="no representable parent"):
        su.parent("s3://bucket/key")
    with pytest.raises(ValueError, match="scheme"):
        su.parent("nonsense")


# --------------------------------------------------------------------------------- remote


@pytest.mark.skipif(importlib.util.find_spec("s3fs") is not None, reason="s3fs is installed")
def test_s3_without_s3fs_raises_storage_error() -> None:
    with pytest.raises(StorageError, match="s3fs"):
        su.resolve("s3://bucket/key")
    with pytest.raises(StorageError, match="s3fs"):
        su.exists("s3://bucket/key")


@pytest.mark.skipif(importlib.util.find_spec("gcsfs") is not None, reason="gcsfs is installed")
def test_gs_without_gcsfs_raises_storage_error() -> None:
    with pytest.raises(StorageError, match="gcsfs"):
        su.resolve("gs://bucket/key")


def test_storage_error_is_runtime_error() -> None:
    assert issubclass(StorageError, RuntimeError)


def test_remote_path_mapping_when_backend_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Path mapping for s3/gs does not depend on the real backend: stub the factory."""

    class _Stub:
        pass

    def _fake_filesystem(scheme: str) -> su.FileSystem:
        return cast(su.FileSystem, _Stub())

    monkeypatch.setattr(su, "_filesystem", _fake_filesystem)
    _, path = su.resolve("s3://bucket/dir/a%20b%23c")
    assert path == "bucket/dir/a b#c"


# ------------------------------------------------------------------- P0-27 hardening
@pytest.fixture
def umask_restore() -> Iterator[None]:
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
@pytest.mark.parametrize(("mask", "expected"), [(0o022, 0o644), (0o077, 0o600), (0o000, 0o666)])
def test_written_files_get_umask_mode(
    tmp_path: Path, umask_restore: None, mask: int, expected: int
) -> None:
    os.umask(mask)
    via_open = su.join(uri_from_local_path(tmp_path), "o.bin")
    with su.open_write(via_open) as fh:
        fh.write(b"x")
    via_helper = su.join(uri_from_local_path(tmp_path), "w.bin")
    su.write_bytes(via_helper, b"y")
    assert su.read_bytes(via_helper) == b"y"
    for name in ("o.bin", "w.bin"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == expected, name


def test_write_bytes_replaces_atomically(tmp_path: Path) -> None:
    target = uri_from_local_path(tmp_path / "w.bin")
    su.write_bytes(target, b"one")
    su.write_bytes(target, b"")
    assert su.read_bytes(target) == b""
    assert [p.name for p in tmp_path.iterdir()] == ["w.bin"]


def test_read_range_length_cap(blob: str) -> None:
    assert su.MAX_RANGE_BYTES == 256 * 1024 * 1024
    assert su.read_range(blob, 0, su.MAX_RANGE_BYTES) == bytes(range(100))
    with pytest.raises(ValueError, match="length must be <="):
        su.read_range(blob, 0, su.MAX_RANGE_BYTES + 1)
    with pytest.raises(ValueError, match="length must be <="):
        su.read_range(blob, 0, 1 << 62)


def test_read_range_cap_checked_before_any_io(tmp_path: Path) -> None:
    missing = uri_from_local_path(tmp_path / "missing")
    with pytest.raises(ValueError, match="length must be <="):
        su.read_range(missing, 0, su.MAX_RANGE_BYTES + 1)


@pytest.mark.parametrize("length", [0, 5])
def test_read_range_validates_uri_even_for_zero_length(length: int) -> None:
    with pytest.raises(ValueError, match="storage URI"):
        su.read_range("not a uri", 0, length)
    with pytest.raises(ValueError, match="scheme"):
        su.read_range("relative/path", 0, length)


@pytest.mark.parametrize("name_bytes", [255, 250])
def test_long_names_up_to_255_bytes_are_writable(tmp_path: Path, name_bytes: int) -> None:
    ascii_name = "a" * name_bytes
    unicode_name = "日" * (name_bytes // 3)  # 3 UTF-8 bytes each
    base = uri_from_local_path(tmp_path)
    for name in (ascii_name, unicode_name):
        assert len(name.encode("utf-8")) <= 255
        target = su.join(base, name)
        su.write_bytes(target, b"data")
        assert su.read_bytes(target) == b"data"
    assert sorted(su.list_dir(base)) == sorted([ascii_name, unicode_name])
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([ascii_name, unicode_name])


def test_temp_name_is_short_and_in_destination_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real_replace = os.replace

    def spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        seen.append(os.fspath(src))
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy)
    su.write_bytes(su.join(uri_from_local_path(tmp_path), "n" * 200), b"1")
    (src,) = seen
    assert Path(src).parent == tmp_path
    assert re.fullmatch(r"\.[0-9a-f]{8}\.tmp", Path(src).name)


def test_list_dir_ignores_leftover_temp_files(tmp_path: Path) -> None:
    (tmp_path / "real.bin").write_bytes(b"1")
    (tmp_path / ".0123abcd.tmp").write_bytes(b"partial")  # crashed writer's leftover
    (tmp_path / "user.tmp").write_bytes(b"1")  # a user's own *.tmp is NOT a leftover
    (tmp_path / ".hidden").write_bytes(b"1")
    assert su.list_dir(uri_from_local_path(tmp_path)) == [".hidden", "real.bin", "user.tmp"]


def test_remove_non_recursive_on_nonempty_dir_raises(tmp_path: Path) -> None:
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "sub" / "f.bin").write_bytes(b"1")
    uri = uri_from_local_path(d)
    with pytest.raises(ValueError, match="recursive"):
        su.remove(uri)
    assert (d / "sub" / "f.bin").exists()
    su.remove(uri, recursive=True)
    assert not d.exists()


def test_remove_missing_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="gone"):
        su.remove(uri_from_local_path(tmp_path / "gone"))


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_uris_follow_symlinks_without_containment(tmp_path: Path) -> None:
    """Pinned behaviour (documented in ``storage/uri.py``): no containment check on symlinks."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"outside-data")
    lake = tmp_path / "lake"
    lake.mkdir()
    (lake / "link").symlink_to(outside, target_is_directory=True)
    through = su.join(uri_from_local_path(lake), "link", "secret.bin")
    assert su.read_bytes(through) == b"outside-data"
    su.write_bytes(su.join(uri_from_local_path(lake), "link", "new.bin"), b"w")
    assert (outside / "new.bin").read_bytes() == b"w"


class _FakeHandle:
    def __init__(self) -> None:
        self.events: list[str] = []

    def write(self, data: bytes) -> int:
        self.events.append(f"write:{len(data)}")
        return len(data)

    def discard(self) -> None:
        self.events.append("discard")

    def close(self) -> None:
        self.events.append("close")


class _FakeFs:
    def __init__(self) -> None:
        self.handle = _FakeHandle()
        self.opened: list[tuple[str, str]] = []

    def open(self, path: str, mode: str = "rb") -> _FakeHandle:
        self.opened.append((path, mode))
        return self.handle


def _install_fake_fs(monkeypatch: pytest.MonkeyPatch) -> _FakeFs:
    fake = _FakeFs()

    def factory(scheme: str) -> su.FileSystem:
        return cast(su.FileSystem, fake)

    monkeypatch.setattr(su, "_filesystem", factory)
    return fake


def test_remote_open_write_discards_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_fs(monkeypatch)
    with pytest.raises(RuntimeError, match="boom"), su.open_write("s3://bkt/a%20b/k") as fh:
        fh.write(b"abc")
        raise RuntimeError("boom")
    assert fake.opened == [("bkt/a b/k", "wb")]
    assert fake.handle.events == ["write:3", "discard", "close"]


def test_remote_open_write_commits_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_fs(monkeypatch)
    with su.open_write("gs://bkt/k") as fh:
        fh.write(b"abc")
    assert fake.handle.events == ["write:3", "close"]


def test_remote_open_write_error_without_discard_support(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _install_fake_fs(monkeypatch)
    fake.handle.discard = None  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(RuntimeError, match="boom"), su.open_write("s3://bkt/k"):
        raise RuntimeError("boom")
    assert fake.handle.events == ["close"]
