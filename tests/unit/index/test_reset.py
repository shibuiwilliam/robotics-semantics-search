"""``reset_local_index``: wipe a local index under the writer lock, never under a live writer."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from robosearch.index._local import layout
from robosearch.index._local.layout import (
    DB_FILE,
    LOCK_FILE,
    MANIFEST_FILE,
    SIDECAR_FILE,
    TANTIVY_DIR,
)
from robosearch.index.local_backend import IndexLockedError, reset_local_index
from robosearch.schemas import uri_from_local_path
from tests.unit.index.support import bm25, docs_n, ids_of, open_index

ROOT = Path(__file__).resolve().parents[3]
HOLDER = (
    "import sys\n"
    "from pathlib import Path\n"
    "from robosearch.index.local_backend import make_local_backend\n"
    "from robosearch.schemas import uri_from_local_path\n"
    "from tests.integration.contract_support import base_manifest\n"
    "uri = uri_from_local_path(Path(sys.argv[1]))\n"
    "b = make_local_backend(uri, base_manifest(), create=False)\n"
    "print('READY', flush=True)\n"
    "sys.stdin.readline()\n"
    "b.close()\n"
)


def test_wipes_an_idle_index_and_keeps_unrelated_files_and_the_lock_file(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(5))
    (index / "notes.txt").write_text("keep me")
    (index / "sub").mkdir()
    (index / "sub" / "other.bin").write_bytes(b"\x00\x01")
    assert {MANIFEST_FILE, DB_FILE, TANTIVY_DIR, SIDECAR_FILE, LOCK_FILE} <= {
        p.name for p in index.iterdir()
    }
    reset_local_index(uri_from_local_path(index))
    assert {p.name for p in index.iterdir()} == {LOCK_FILE, "notes.txt", "sub"}
    assert (index / "notes.txt").read_text() == "keep me"
    assert (index / "sub" / "other.bin").read_bytes() == b"\x00\x01"
    with pytest.raises(FileNotFoundError):  # no longer an index
        open_index(index, create=False)
    with open_index(index) as fresh:  # and a rebuild starts from an empty index
        assert fresh.count() == 0
        fresh.feed(docs_n(2, caption="zorblax"))
        assert len(ids_of(fresh.recall(bm25("zorblax")))) == 2
        assert ids_of(fresh.recall(bm25("alpha"))) == []
    assert (index / "notes.txt").exists()


def test_leftovers_of_an_interrupted_write_are_wiped_too(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(3))
    for name in (MANIFEST_FILE + ".tmp", SIDECAR_FILE + ".tmp", DB_FILE + ".wal"):
        (index / name).write_text("x")
    reset_local_index(uri_from_local_path(index))
    assert {p.name for p in index.iterdir()} == {LOCK_FILE}


def test_refuses_a_backend_held_by_this_process_and_changes_nothing(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(5))
        names = {p.name for p in index.iterdir()}
        with pytest.raises(IndexLockedError, match="single writer"):
            reset_local_index(uri_from_local_path(index))
        assert {p.name for p in index.iterdir()} == names
        assert (
            backend.count() == 5 and len(backend.fetch(ids_of(backend.recall(bm25("alpha"))))) == 5
        )
    reset_local_index(uri_from_local_path(index))  # the lock is free again after close


def test_refuses_a_live_writer_in_another_process(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(4))
    env = {"HF_HUB_OFFLINE": "1", "PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    holder = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(index)],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "READY"
        with pytest.raises(IndexLockedError):
            reset_local_index(uri_from_local_path(index))
        assert (index / MANIFEST_FILE).exists() and (index / DB_FILE).exists()
    finally:
        assert holder.stdin is not None
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.communicate(timeout=60)
    assert holder.returncode == 0
    with open_index(index, create=False) as backend:  # untouched by the refused reset
        assert backend.count() == 4
    reset_local_index(uri_from_local_path(index))
    assert not (index / MANIFEST_FILE).exists()


def test_missing_directory_is_a_no_op_that_creates_nothing(tmp_path: Path) -> None:
    target = tmp_path / "nowhere" / "idx"
    reset_local_index(uri_from_local_path(target))
    assert not target.exists() and not target.parent.exists()


def test_empty_directory_gets_only_the_lock_file(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    index.mkdir()
    reset_local_index(uri_from_local_path(index))
    assert {p.name for p in index.iterdir()} <= {LOCK_FILE}


def test_non_file_uri_is_rejected() -> None:
    with pytest.raises(ValueError):
        reset_local_index("s3://bucket/index")  # type: ignore[arg-type]


def test_manifest_is_removed_first_so_an_interrupted_reset_is_not_an_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(3))

    def boom(directory: Path) -> None:
        raise KeyboardInterrupt("killed mid-wipe")

    monkeypatch.setattr(layout, "wipe_partial_index", boom)
    with pytest.raises(KeyboardInterrupt):
        reset_local_index(uri_from_local_path(index))
    monkeypatch.undo()
    assert not (index / MANIFEST_FILE).exists() and (index / DB_FILE).exists()
    with pytest.raises(FileNotFoundError):  # a half-wiped directory is never opened as an index
        open_index(index, create=False)
    with open_index(index) as backend:  # and the lock was released: creating wipes the rest
        assert backend.count() == 0
