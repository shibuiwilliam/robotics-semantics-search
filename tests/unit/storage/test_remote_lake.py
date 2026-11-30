"""The ``s3://`` lake paths against an in-memory object store (ADR-0015); no server, no s3fs.

What the real server does differently is covered by ``tests/integration/test_s3_*.py``.
"""

from __future__ import annotations

import dataclasses
import errno
import hashlib
import json
import os
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pytest
from numpy.typing import NDArray
from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.settings import Settings, get_settings, settings_override
from robosearch.storage import _s3, video_io
from robosearch.storage import run_manifest as rm
from robosearch.storage import uri as su
from robosearch.storage import zarr_store as zs
from robosearch.storage._remote_zarr import RemoteTree
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog, CatalogError
from robosearch.storage.export import DatasetExporter, ExportConfig
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import StorageError
from tests.unit.storage.remote_support import (
    BUCKET,
    ROOT,
    FakeObjectStore,
    InjectedFault,
    local_tree,
    store,
)
from tests.unit.storage.test_zarr_store import EPISODE_ID, make_arrays

pytestmark = pytest.mark.unit

__all__ = ["store"]

F64 = NDArray[np.float64]

TREE = f"{ROOT}/episodes/{EPISODE_ID}/telemetry.zarr"
TREE_KEY = TREE.removeprefix("s3://")


def _stage(tmp_path: Path, files: dict[str, bytes], name: str = "stage") -> Path:
    base = tmp_path / name
    for rel, data in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return base


FILES = {"zarr.json": b"root", "a/zarr.json": b"meta", "a/c/0": b"chunk0", "a/c/1": b"chunk1"}


# --------------------------------------------------------------------------------- open_write
def test_open_write_uploads_one_object_only_on_clean_exit(store: FakeObjectStore) -> None:
    target = f"{ROOT}/x/y.bin"
    with su.open_write(target) as handle:
        handle.write(b"abc")
        assert store.ops == []  # nothing reaches the store while the body runs
    assert su.read_bytes(target) == b"abc"
    assert store.ops == [("put", f"{BUCKET}/lake/x/y.bin")]


def test_open_write_failure_keeps_the_old_object_and_the_original_error(
    store: FakeObjectStore,
) -> None:
    target = f"{ROOT}/x/y.bin"
    su.write_bytes(target, b"old")
    store.ops.clear()
    with pytest.raises(RuntimeError, match="boom"), su.open_write(target) as handle:
        handle.write(b"partial")
        raise RuntimeError("boom")
    assert store.ops == []
    assert su.read_bytes(target) == b"old"


def test_open_write_upload_failure_keeps_the_old_object(store: FakeObjectStore) -> None:
    target = f"{ROOT}/x/y.bin"
    su.write_bytes(target, b"old")
    store.fail_put = lambda key: True
    with pytest.raises(InjectedFault):
        su.write_bytes(target, b"new")
    assert su.read_bytes(target) == b"old"


def test_open_write_staging_directory_is_removed(
    store: FakeObjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    su.write_bytes(f"{ROOT}/a.bin", b"1")
    with pytest.raises(KeyError), su.open_write(f"{ROOT}/b.bin"):
        raise KeyError("x")
    assert list(scratch.iterdir()) == []


# ------------------------------------------------------------------------ exists / list / rm
def test_exists_of_a_zarr_tree_means_committed(store: FakeObjectStore) -> None:
    store.put(f"{TREE_KEY}/a/c/0", b"x")
    assert not su.exists(TREE)  # objects without the commit marker: absent
    store.put(f"{TREE_KEY}/zarr.json", b"{}")
    assert su.exists(TREE)
    assert su.exists(f"{TREE}/a/c/0")
    assert not su.exists(f"{TREE}/a/c/1")


def test_makedirs_creates_nothing(store: FakeObjectStore) -> None:
    su.makedirs(f"{ROOT}/m/n")
    su.makedirs("s3://no-such-bucket/m")
    assert store.ops == []
    assert not store.exists("no-such-bucket")
    store.put(f"{BUCKET}/lake/m/k", b"1")
    with pytest.raises(FileExistsError):
        su.makedirs(f"{ROOT}/m", exist_ok=False)


def test_remove_deletes_commit_markers_first(store: FakeObjectStore) -> None:
    episode = f"{ROOT}/episodes/{EPISODE_ID}"
    key = episode.removeprefix("s3://")
    for rel in ("aaa.bin", "ground_truth.json", "t.zarr/a/c/0", "t.zarr/zarr.json", "zz.bin"):
        store.put(f"{key}/{rel}", b"1")
    store.ops.clear()
    su.remove(episode, recursive=True)
    removed = [k.removeprefix(f"{key}/") for op, k in store.ops if op == "rm"]
    assert set(removed[:2]) == {"ground_truth.json", "t.zarr/zarr.json"}
    assert store.keys(key) == []


def test_remove_single_object_prefix_and_missing(store: FakeObjectStore) -> None:
    store.put(f"{BUCKET}/lake/d/f", b"1")
    with pytest.raises(ValueError, match="recursive"):
        su.remove(f"{ROOT}/d")
    su.remove(f"{ROOT}/d/f")
    assert not su.exists(f"{ROOT}/d/f")
    with pytest.raises(FileNotFoundError):
        su.remove(f"{ROOT}/d/f")
    with pytest.raises(FileNotFoundError):
        su.remove(f"{ROOT}/nothing", recursive=True)


# --------------------------------------------------- "not there" must be a definite answer
BACKEND_FAILURES: list[Callable[[], Exception]] = [
    lambda: PermissionError("Access Denied."),
    lambda: OSError(errno.EIO, "InternalError (500)"),
    lambda: TimeoutError("read timed out"),
    lambda: StorageError("S3 request failed (EndpointConnectionError)"),
]
FAILURE_IDS = ["access-denied", "server-500", "timeout", "unreachable"]


def _failing_requests(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    """Every metadata request fails; the backend's own ``exists`` swallows that (as generic
    fsspec filesystems do)."""

    def info(path: str, **kwargs: Any) -> Any:
        raise error()

    def exists(path: str, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(store.fs, "info", info)
    monkeypatch.setattr(store.fs, "exists", exists)


@pytest.mark.parametrize("error", BACKEND_FAILURES, ids=FAILURE_IDS)
def test_a_remote_existence_check_that_fails_raises_instead_of_answering_no(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch, error: Callable[[], Exception]
) -> None:
    paths = LakePaths(root=ROOT)
    annotations = AnnotationStore(paths)
    su.write_bytes(annotations.uri(EPISODE_ID), b"{}")
    zs.write_episode(TREE, make_arrays(200), episode_id=EPISODE_ID)
    kind = type(error())
    _failing_requests(store, monkeypatch, error)
    calls: dict[str, Callable[[], object]] = {
        "object": lambda: su.exists(paths.ground_truth(EPISODE_ID)),
        "tree": lambda: su.exists(TREE),
        "makedirs": lambda: su.makedirs(f"{ROOT}/d", exist_ok=False),
        "has": lambda: annotations.has(EPISODE_ID),
        "peek": lambda: annotations.peek(EPISODE_ID),
        "read": lambda: annotations.read(EPISODE_ID),
        "delete": lambda: annotations.delete(EPISODE_ID),
        "video": lambda: video_io.read_video_window(
            f"{ROOT}/v.mp4", np.arange(3, dtype=np.float64), 0.0, 1.0
        ),
    }
    store.ops.clear()
    for name, call in calls.items():
        with pytest.raises(kind) as caught:
            call()
        assert type(caught.value) is kind, name
    assert store.ops == []  # nothing was redone, overwritten or deleted


def test_remote_existence_answers_no_only_for_a_missing_object(store: FakeObjectStore) -> None:
    store.put(f"{BUCKET}/lake/d/f", b"1")
    assert su.exists(f"{ROOT}/d/f") and su.exists(f"{ROOT}/d")
    assert not su.exists(f"{ROOT}/d/g") and not su.exists(f"{ROOT}/none.zarr")


@pytest.mark.parametrize("what", ["object", "tree", "telemetry", "annotation"])
def test_a_missing_bucket_is_not_a_missing_object(store: FakeObjectStore, what: str) -> None:
    ghost = LakePaths(root="s3://no-such-bucket/lake")
    calls: dict[str, Callable[[], object]] = {
        "object": lambda: su.exists(ghost.ground_truth(EPISODE_ID)),
        "tree": lambda: su.exists(ghost.telemetry_zarr(EPISODE_ID)),
        "telemetry": lambda: zs.open_telemetry(ghost.telemetry_zarr(EPISODE_ID)),
        "annotation": lambda: AnnotationStore(ghost).peek(EPISODE_ID),
    }
    with pytest.raises(StorageError, match="bucket"):
        calls[what]()


def test_a_failing_bucket_check_does_not_replace_the_real_error(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An upload that fails during an outage reports the outage, not "no such bucket"."""
    real = store.fs.info

    def info(path: str, **kwargs: Any) -> Any:
        if path == BUCKET:
            raise TimeoutError("read timed out")
        return real(path, **kwargs)

    def exists(path: str, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(store.fs, "info", info)
    monkeypatch.setattr(store.fs, "exists", exists)
    store.fail_put = lambda key: True
    with pytest.raises(TimeoutError):
        su.write_bytes(f"{ROOT}/k", b"1")


@pytest.mark.skipif(os.geteuid() == 0, reason="permissions do not restrict the superuser")
def test_local_existence_is_unchanged_and_local_stores_never_overwrite_on_errors(
    tmp_path: Path,
) -> None:
    """``file://``: ``exists`` keeps answering ``False`` when the path cannot be examined; the
    readers and writers behind it raise instead of treating the artifact as absent."""
    uri = uri_from_local_path(tmp_path / "ep" / "telemetry.zarr")
    zs.write_episode(uri, make_arrays(100), episode_id=EPISODE_ID)
    catalog = Catalog(LakePaths(root=uri_from_local_path(tmp_path / "ep")))
    (tmp_path / "ep" / "catalog").mkdir()
    locked = [tmp_path / "ep" / "catalog", tmp_path / "ep"]
    for path in locked:
        path.chmod(0)
    try:
        assert su.exists(uri) is False
        for call in (
            lambda: zs.open_telemetry(uri),
            lambda: zs.write_episode(uri, make_arrays(100), episode_id=EPISODE_ID),
            lambda: zs.sweep_temp_entries(uri),
            catalog.count_episodes,
            lambda: video_io.read_depth_mm(uri),
        ):
            with pytest.raises(PermissionError):
                call()
    finally:
        for path in reversed(locked):
            path.chmod(0o755)
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 100


# ------------------------------------------------------------------------------ publish_tree
def test_publish_tree_order_marker_deleted_first_and_uploaded_last(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    su.publish_tree(_stage(tmp_path, FILES), TREE)
    assert store.objects_below(TREE) == FILES
    assert [k for op, k in store.ops if op == "put"][-1] == f"{TREE_KEY}/zarr.json"
    store.ops.clear()
    new = {"zarr.json": b"root2", "a/c/0": b"new"}
    su.publish_tree(_stage(tmp_path, new, "stage2"), TREE)
    assert store.ops[0] == ("rm", f"{TREE_KEY}/zarr.json")
    kinds = [op for op, _ in store.ops]
    assert kinds.index("put") > max(i for i, op in enumerate(kinds) if op == "rm")
    assert store.ops[-1] == ("put", f"{TREE_KEY}/zarr.json")
    assert store.objects_below(TREE) == new  # nothing of the previous tree is left


@pytest.mark.parametrize("failing", ["a/zarr.json", "a/c/1", "zarr.json"])
def test_publish_tree_failure_leaves_the_tree_absent_and_a_retry_repairs_it(
    store: FakeObjectStore, tmp_path: Path, failing: str
) -> None:
    stage = _stage(tmp_path, FILES)
    su.publish_tree(stage, TREE)
    store.fail_put = lambda key: key == f"{TREE_KEY}/{failing}"
    with pytest.raises(InjectedFault):
        su.publish_tree(stage, TREE)
    assert not su.exists(TREE)
    store.fail_put = lambda key: False
    su.publish_tree(stage, TREE)
    assert su.exists(TREE) and store.objects_below(TREE) == FILES


def test_publish_tree_does_not_commit_when_an_object_is_missing(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    store.drop_put = lambda key: key.endswith("a/c/1")
    with pytest.raises(StorageError, match="incomplete"):
        su.publish_tree(_stage(tmp_path, FILES), TREE)
    assert not su.exists(TREE)


def test_publish_tree_does_not_upload_over_undeletable_objects(
    store: FakeObjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.put(f"{TREE_KEY}/stale", b"1")

    def keep(path: str) -> None:
        return None

    monkeypatch.setattr(store.fs, "rm_file", keep)
    with pytest.raises(StorageError, match="delete"):
        su.publish_tree(_stage(tmp_path, FILES), TREE)
    assert not su.exists(TREE)


def test_emptied_folders_are_not_objects(store: FakeObjectStore, tmp_path: Path) -> None:
    """The server keeps empty folders after a deletion; they are neither survivors nor data."""
    su.publish_tree(_stage(tmp_path, FILES), TREE)
    su.remove(TREE, recursive=True)
    assert store.fs.find(TREE_KEY) == [TREE_KEY]  # the folder entry the server reports
    for call in (
        lambda: su.tree_size(TREE),
        lambda: su.remove(TREE, recursive=True),
        lambda: su.remove(TREE),
        lambda: zs.open_telemetry(TREE),
    ):
        with pytest.raises(FileNotFoundError):
            call()
    su.publish_tree(_stage(tmp_path, FILES, "again"), TREE)
    assert store.objects_below(TREE) == FILES


@pytest.mark.parametrize("writer", ["object", "tree", "catalog"])
def test_a_write_into_a_missing_bucket_names_the_problem(
    store: FakeObjectStore, tmp_path: Path, writer: str, fixture_episodes: list[EpisodeRecord]
) -> None:
    root = "s3://no-such-bucket/lake"
    calls: dict[str, Any] = {
        "object": lambda: su.write_bytes(f"{root}/k", b"1"),
        "tree": lambda: su.publish_tree(_stage(tmp_path, FILES), f"{root}/t.zarr"),
        "catalog": lambda: Catalog(LakePaths(root=root)).append_episodes(fixture_episodes[:1]),
    }
    with pytest.raises(StorageError, match="bucket"):
        calls[writer]()
    assert not store.exists("no-such-bucket")


def test_publish_tree_needs_the_marker_before_touching_anything(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    store.put(f"{TREE_KEY}/zarr.json", b"old")
    with pytest.raises(ValueError, match="commit marker"):
        su.publish_tree(_stage(tmp_path, {"a": b"1"}), TREE)
    assert store.ops == []


def test_publish_tree_and_tree_size_local(tmp_path: Path) -> None:
    target = uri_from_local_path(tmp_path / "out" / "t.zarr")
    su.publish_tree(_stage(tmp_path, FILES), target)
    assert local_tree(tmp_path / "out" / "t.zarr") == FILES
    su.publish_tree(_stage(tmp_path, {"zarr.json": b"2"}, "s2"), target)
    assert local_tree(tmp_path / "out" / "t.zarr") == {"zarr.json": b"2"}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["t.zarr"]


def test_tree_size_is_the_same_local_and_remote(store: FakeObjectStore, tmp_path: Path) -> None:
    total = sum(len(v) for v in FILES.values())
    stage = _stage(tmp_path, FILES)
    su.publish_tree(stage, TREE)
    assert su.tree_size(TREE) == total == su.tree_size(uri_from_local_path(stage))
    assert su.tree_size(f"{TREE}/a/c/0") == 6
    assert su.tree_size(uri_from_local_path(stage / "a" / "c" / "0")) == 6
    for missing in (f"{ROOT}/nope", uri_from_local_path(tmp_path / "nope")):
        with pytest.raises(FileNotFoundError):
            su.tree_size(missing)


# --------------------------------------------------------------------------------- telemetry
def test_telemetry_roundtrip_and_stored_bytes_equal_local(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    arrays = make_arrays(2500, mocap=True)
    local = uri_from_local_path(tmp_path / "telemetry.zarr")
    zs.write_episode(local, arrays, episode_id=EPISODE_ID, extra_attrs={"run_id": "r"})
    zs.write_episode(TREE, arrays, episode_id=EPISODE_ID, extra_attrs={"run_id": "r"})
    assert store.objects_below(TREE) == local_tree(local_path_from_uri(local))
    assert [k for op, k in store.ops if op == "put"][-1] == f"{TREE_KEY}/zarr.json"
    with zs.open_telemetry(TREE) as remote, zs.open_telemetry(local) as ref:
        np.testing.assert_array_equal(remote.time, ref.time)
        assert remote.attrs == ref.attrs
        for name in ("qpos", "act", "canonical", "canonical_50hz", "mocap_quat"):
            np.testing.assert_array_equal(remote.read_array(name), ref.read_array(name))
        a, b = remote.read_window(1.5, 3.5), ref.read_window(1.5, 3.5)
        assert (a.index_start, a.index_stop) == (b.index_start, b.index_stop)
        for name, block in b.arrays.items():
            np.testing.assert_array_equal(a.arrays[name], block)
        np.testing.assert_array_equal(
            remote.read_window_50hz(0.0, 2.0).arrays["canonical_50hz"],
            ref.read_window_50hz(0.0, 2.0).arrays["canonical_50hz"],
        )
        assert remote.camera_names() == ()
    with pytest.raises(ValueError, match="closed"):
        remote.read_array("qpos")


def test_uncommitted_telemetry_reads_as_missing(store: FakeObjectStore) -> None:
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(TREE)
    zs.write_episode(TREE, make_arrays(200), episode_id=EPISODE_ID)
    store.delete(f"{TREE_KEY}/zarr.json")
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(TREE)


def test_failed_telemetry_rewrite_is_absent_never_partial(store: FakeObjectStore) -> None:
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    store.fail_put = lambda key: "/canonical/c/" in key
    with pytest.raises(InjectedFault):
        zs.write_episode(TREE, make_arrays(2500, seed=1), episode_id=EPISODE_ID)
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(TREE)
    assert not su.exists(TREE)


@pytest.mark.parametrize("array", ["canonical_50hz", "qpos"])
def test_a_chunk_that_disappears_after_open_is_an_error_not_zeros(
    store: FakeObjectStore, array: str
) -> None:
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    with zs.open_telemetry(TREE) as reader:
        store.delete(f"{TREE_KEY}/{array}/c/0/0")
        with pytest.raises(StorageError, match="disappeared"):
            reader.read_array(array)
        with pytest.raises(StorageError, match="disappeared"):
            if array == "qpos":
                reader.read_window(0.0, 1.0, [array])
            else:
                reader.read_window_50hz(0.0, 1.0)


def test_byte_ranges_of_a_snapshot_object(store: FakeObjectStore) -> None:
    """zarr's partial reads are served from the one verified GET of the whole object."""
    store.put(f"{TREE_KEY}/zarr.json", b"{}")
    store.put(f"{TREE_KEY}/x", b"0123456789")
    tree = RemoteTree(TREE)
    prototype = default_buffer_prototype()
    try:
        wanted = [
            ("x", None),
            ("x", RangeByteRequest(2, 5)),
            ("x", OffsetByteRequest(7)),
            ("x", SuffixByteRequest(3)),
            ("absent", None),
        ]
        got = sync(tree.store.get_partial_values(prototype, wanted))
        assert [None if b is None else b.to_bytes() for b in got] == [
            b"0123456789",
            b"234",
            b"789",
            b"789",
            None,
        ]
    finally:
        tree.close()


def test_an_all_zero_chunk_still_reads_as_zeros(store: FakeObjectStore) -> None:
    """zarr omits chunks that hold only the fill value: that is data, not damage."""
    base = make_arrays(1500)
    zeros = dataclasses.replace(base, ctrl=np.zeros_like(base.ctrl))
    zs.write_episode(TREE, zeros, episode_id=EPISODE_ID)
    assert not any("/ctrl/c/" in k for k in store.keys(TREE_KEY))
    with zs.open_telemetry(TREE) as reader:
        assert not reader.read_array("ctrl").any()


# ------------------------------------------------------------------ rewrite under a reader
@pytest.mark.parametrize(("steps", "seed"), [(4000, 0), (2500, 1)], ids=["longer", "same-shape"])
@pytest.mark.parametrize("how", ["read_array", "read_window", "read_window_50hz"])
def test_a_rewrite_under_an_open_reader_is_an_error_never_a_mix(
    store: FakeObjectStore, steps: int, seed: int, how: str
) -> None:
    """``time`` was read at open: nothing read later may come from another version."""
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    with zs.open_telemetry(TREE) as reader:
        zs.write_episode(TREE, make_arrays(steps, seed=seed), episode_id=EPISODE_ID)
        reads: dict[str, Any] = {
            "read_array": lambda: reader.read_array("qvel"),
            "read_window": lambda: reader.read_window(0.0, 1.0, ["qvel"]),
            "read_window_50hz": lambda: reader.read_window_50hz(0.0, 1.0),
        }
        with pytest.raises(StorageError, match="was replaced"):
            reads[how]()


def test_an_identical_rewrite_under_a_reader_is_harmless(store: FakeObjectStore) -> None:
    arrays = make_arrays(2500)
    zs.write_episode(TREE, arrays, episode_id=EPISODE_ID)
    with zs.open_telemetry(TREE) as reader:
        zs.write_episode(TREE, arrays, episode_id=EPISODE_ID)
        np.testing.assert_array_equal(reader.read_array("qvel"), arrays.qvel)


def test_a_reader_never_sees_objects_that_appeared_after_it_opened(
    store: FakeObjectStore,
) -> None:
    base = make_arrays(1500)
    zeros = dataclasses.replace(base, ctrl=np.zeros_like(base.ctrl))
    zs.write_episode(TREE, zeros, episode_id=EPISODE_ID)
    with zs.open_telemetry(TREE) as reader:
        zs.write_episode(TREE, base, episode_id=EPISODE_ID)  # now ctrl has chunks
        assert not reader.read_array("ctrl").any()  # the version that was opened
    with zs.open_telemetry(TREE) as reader:
        assert reader.camera_names() == ()
        zs.write_frame_timestamps(TREE, "wrist_cam", _stamps(5))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert reader.camera_names() == ()


def test_replaced_frame_timestamps_are_an_error(store: FakeObjectStore) -> None:
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    zs.write_frame_timestamps(TREE, "wrist_cam", _stamps(20))
    with zs.open_telemetry(TREE) as reader:
        zs.write_frame_timestamps(TREE, "wrist_cam", _stamps(20, 3))
        with pytest.raises(StorageError, match="was replaced"):
            reader.read_frame_timestamps("wrist_cam")


def test_a_tree_that_changes_while_it_is_listed_is_not_opened(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    real = store.fs.find
    writes: list[str] = []

    def find(path: str, *args: Any, **kwargs: Any) -> Any:
        listing = real(path, *args, **kwargs)
        if path == TREE_KEY and not writes:
            writes.append(path)
            store.put(f"{TREE_KEY}/qvel/c/0/0", b"another writer")
        return listing

    monkeypatch.setattr(store.fs, "find", find)
    with pytest.raises(StorageError, match="while it was being opened"):
        zs.open_telemetry(TREE)


def test_a_rewritten_image_store_under_a_reader_is_an_error(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_io.write_depth_mm(DEPTH, _depth_frames())
    real = video_io._check_array  # pyright: ignore[reportPrivateUsage]

    def rewrite_then_check(*args: Any) -> Any:
        checked = real(*args)
        video_io.write_depth_mm(DEPTH, _depth_frames() + 1)
        return checked

    monkeypatch.setattr(video_io, "_check_array", rewrite_then_check)
    with pytest.raises(StorageError, match="was replaced"):
        video_io.read_depth_mm(DEPTH)


def test_sweep_is_a_noop_on_a_remote_lake(store: FakeObjectStore) -> None:
    store.put(f"{BUCKET}/lake/episodes/x/.deadbeef.tmp", b"1")
    assert zs.sweep_temp_entries(f"{ROOT}/episodes/x") == 0
    assert store.keys() == [f"{BUCKET}/lake/episodes/x/.deadbeef.tmp"]


# -------------------------------------------------------------------------- frame timestamps
def _stamps(n: int, offset: int = 0) -> F64:
    arrays = make_arrays(2500)
    return np.asarray(arrays.time[offset : offset + n * 10 : 10], dtype=np.float64).copy()


def test_frame_timestamps_remote_roundtrip_bytes_and_order(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    local = uri_from_local_path(tmp_path / "telemetry.zarr")
    for target in (local, TREE):
        zs.write_episode(target, make_arrays(2500), episode_id=EPISODE_ID)
        zs.write_frame_timestamps(target, "wrist_cam", _stamps(20))
        store.ops.clear()
        zs.write_frame_timestamps(target, "third_person_cam", _stamps(30, 1))
        zs.write_frame_timestamps(target, "wrist_cam", _stamps(25, 2))  # replace
    assert store.objects_below(TREE) == local_tree(local_path_from_uri(local))
    cam = f"{TREE_KEY}/frame_timestamps_sec/wrist_cam"
    mine = [(op, k) for op, k in store.ops if k.startswith(cam)]
    assert mine[0] == ("rm", f"{cam}/zarr.json")
    assert mine[-1] == ("put", f"{cam}/zarr.json")
    assert ("put", f"{cam}/c/0") in mine
    assert ("put", f"{TREE_KEY}/zarr.json") not in store.ops  # the episode is not re-committed
    with zs.open_telemetry(TREE) as reader:
        assert reader.camera_names() == ("third_person_cam", "wrist_cam")
        np.testing.assert_array_equal(reader.read_frame_timestamps("wrist_cam"), _stamps(25, 2))


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_interrupted_frame_timestamps_leave_the_camera_absent(store: FakeObjectStore) -> None:
    zs.write_episode(TREE, make_arrays(2500), episode_id=EPISODE_ID)
    zs.write_frame_timestamps(TREE, "wrist_cam", _stamps(20))
    marker = f"{TREE_KEY}/frame_timestamps_sec/third_person_cam/zarr.json"
    store.fail_put = lambda key: key == marker
    with pytest.raises(InjectedFault):
        zs.write_frame_timestamps(TREE, "third_person_cam", _stamps(20))
    assert f"{TREE_KEY}/frame_timestamps_sec/third_person_cam/c/0" in store.keys(TREE_KEY)
    with zs.open_telemetry(TREE) as reader:
        assert reader.camera_names() == ("wrist_cam",)
        with pytest.raises(KeyError):
            reader.read_frame_timestamps("third_person_cam")
    store.fail_put = lambda key: False
    zs.write_frame_timestamps(TREE, "third_person_cam", _stamps(20))
    with zs.open_telemetry(TREE) as reader:
        assert reader.camera_names() == ("third_person_cam", "wrist_cam")


def test_frame_timestamps_need_a_committed_episode(store: FakeObjectStore) -> None:
    with pytest.raises(FileNotFoundError):
        zs.write_frame_timestamps(TREE, "wrist_cam", _stamps(5))
    assert store.keys(BUCKET) == []


# ------------------------------------------------------------------------------------- video
DEPTH = f"{ROOT}/episodes/{EPISODE_ID}/wrist_cam_depth.zarr"
SEG = f"{ROOT}/episodes/{EPISODE_ID}/wrist_cam_seg.zarr"


def _depth_frames(n: int = 9) -> np.ndarray[Any, np.dtype[np.uint16]]:
    return np.random.default_rng(2).integers(1, 4000, size=(n, 12, 16), dtype=np.uint16)


def test_depth_and_seg_roundtrip_and_bytes_equal_local(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    depth = _depth_frames()
    seg = depth.astype(np.int32)
    local_depth = uri_from_local_path(tmp_path / "d.zarr")
    local_seg = uri_from_local_path(tmp_path / "s.zarr")
    for d, s in ((local_depth, local_seg), (DEPTH, SEG)):
        video_io.write_depth_mm(d, depth)
        video_io.write_seg_ids(s, seg)
    assert store.objects_below(DEPTH) == local_tree(tmp_path / "d.zarr")
    assert store.objects_below(SEG) == local_tree(tmp_path / "s.zarr")
    np.testing.assert_array_equal(video_io.read_depth_mm(DEPTH), depth)
    np.testing.assert_array_equal(video_io.read_seg_ids(SEG, 2, 7), seg[2:7])


def test_depth_writer_failures_publish_nothing(store: FakeObjectStore) -> None:
    writer_of_depth = video_io.DepthWriter(DEPTH, height=12, width=16)
    with pytest.raises(RuntimeError, match="boom"), writer_of_depth as writer:
        writer.append(_depth_frames())
        raise RuntimeError("boom")
    assert store.keys(BUCKET) == [] and store.ops == []
    with pytest.raises(FileNotFoundError):
        video_io.read_depth_mm(DEPTH)
    video_io.write_depth_mm(DEPTH, _depth_frames())
    store.fail_put = lambda key: key.endswith("/c/1/0/0")
    with pytest.raises(InjectedFault):
        video_io.write_depth_mm(DEPTH, _depth_frames())
    with pytest.raises(FileNotFoundError):
        video_io.read_depth_mm(DEPTH)


def test_depth_chunk_that_disappears_is_an_error(
    store: FakeObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    video_io.write_depth_mm(DEPTH, _depth_frames())
    key = DEPTH.removeprefix("s3://") + "/c/1/0/0"
    real = video_io._check_array  # pyright: ignore[reportPrivateUsage]

    def delete_then_check(*args: Any) -> Any:
        store.delete(key)
        return real(*args)

    monkeypatch.setattr(video_io, "_check_array", delete_then_check)
    with pytest.raises(StorageError, match="disappeared"):
        video_io.read_depth_mm(DEPTH)


def test_mp4_remote_roundtrip_bytes_equal_local(store: FakeObjectStore, tmp_path: Path) -> None:
    frames = np.random.default_rng(3).integers(0, 255, size=(20, 16, 24, 3), dtype=np.uint8)
    local = uri_from_local_path(tmp_path / "cam.mp4")
    remote = f"{ROOT}/episodes/{EPISODE_ID}/cam.mp4"
    for target in (local, remote):
        with video_io.VideoWriter(target, 24, 16, 30.0) as writer:
            writer.write_frames(frames)
    assert su.read_bytes(remote) == su.read_bytes(local)
    stamps = np.arange(20, dtype=np.float64) / 30.0
    a = video_io.read_video_window(remote, stamps, 0.1, 0.4)
    b = video_io.read_video_window(local, stamps, 0.1, 0.4)
    np.testing.assert_array_equal(a.frames, b.frames)
    with pytest.raises(FileNotFoundError):
        video_io.read_video_window(f"{ROOT}/none.mp4", stamps, 0.0, 0.1)


# ----------------------------------------------------------------------------------- catalog
def _parquet_key(paths: LakePaths) -> str:
    return paths.catalog_episodes().removeprefix("s3://")


def test_catalog_remote_roundtrip_equals_local(
    store: FakeObjectStore, tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    remote = Catalog(LakePaths(root=ROOT))
    local_paths = LakePaths(root=uri_from_local_path(tmp_path / "lake"))
    local = Catalog(local_paths)
    assert remote.query_episodes() == [] and remote.count_episodes() == 0
    for catalog in (remote, local):
        assert catalog.append_episodes(fixture_episodes[:2]) == 2
        assert catalog.append_episodes(fixture_episodes[1:]) == 2
    assert remote.query_episodes() == local.query_episodes()
    assert store.read(_parquet_key(remote.paths)) == (
        local_path_from_uri(local_paths.catalog_episodes()).read_bytes()
    )
    assert store.keys() == [_parquet_key(remote.paths)]  # no lock or temp object
    first = fixture_episodes[0].episode_id
    assert remote.get_episode(first) == local.get_episode(first)
    assert remote.delete_episode(first) == (1, 0)
    assert remote.count_episodes() == 2


def test_catalog_failed_upload_or_merge_leaves_the_old_table(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes[:1])
    before = store.read(_parquet_key(catalog.paths))
    store.fail_put = lambda key: True
    with pytest.raises(InjectedFault):
        catalog.append_episodes(fixture_episodes[1:])
    with pytest.raises(InjectedFault):
        catalog.delete_episode(fixture_episodes[0].episode_id)
    assert store.read(_parquet_key(catalog.paths)) == before
    assert catalog.query_episodes() == fixture_episodes[:1]


def _writer(tmp_path: Path, name: str, call: Any) -> Any:
    """``call()`` as a second process with its OWN data directory (hence its own lock file)."""

    def run() -> Any:
        with settings_override(data_dir=tmp_path / name):
            return call()

    return run


def _interleave(store: FakeObjectStore, key: str, other: Any) -> list[str]:
    """Run ``other`` once, between the next writer's download of ``key`` and its upload."""
    done: list[str] = []

    def hook(written: str) -> None:
        if written == key and not done:
            done.append(written)
            other()

    store.before_put = hook
    return done


@pytest.mark.parametrize("existing", [0, 1], ids=["first-write", "update"])
def test_concurrent_writers_with_different_data_dirs_lose_no_row(
    store: FakeObjectStore, tmp_path: Path, fixture_episodes: list[EpisodeRecord], existing: int
) -> None:
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes[:existing])
    other = _writer(tmp_path, "b", lambda: catalog.append_episodes(fixture_episodes[2:3]))
    done = _interleave(store, _parquet_key(catalog.paths), other)
    assert _writer(tmp_path, "a", lambda: catalog.append_episodes(fixture_episodes[1:2]))() == 1
    assert done
    expected = [e.episode_id for e in fixture_episodes[:existing] + fixture_episodes[1:3]]
    assert [e.episode_id for e in catalog.query_episodes()] == sorted(expected)


def test_a_delete_racing_an_append_keeps_the_appended_row(
    store: FakeObjectStore, tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes[:2])
    other = _writer(tmp_path, "b", lambda: catalog.append_episodes(fixture_episodes[2:3]))
    _interleave(store, _parquet_key(catalog.paths), other)
    assert catalog.delete_episode(fixture_episodes[0].episode_id) == (1, 0)
    assert catalog.query_episodes() == sorted(fixture_episodes[1:3], key=lambda e: e.episode_id)


def test_a_catalog_that_never_stops_changing_is_an_error_not_a_loss(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes[:1])
    before = store.read(_parquet_key(catalog.paths))
    real = store.put_if

    def refuse(key: str, data: bytes, etag: str | None) -> bool:
        return False if key.endswith("episodes.parquet") else real(key, data, etag)

    monkeypatch.setattr(_s3, "put_if", refuse)

    def no_wait(seconds: float) -> None:
        return None

    monkeypatch.setattr("time.sleep", no_wait)
    with pytest.raises(CatalogError, match="another writer"):
        catalog.append_episodes(fixture_episodes[1:2])
    assert store.read(_parquet_key(catalog.paths)) == before


def test_a_server_that_ignores_conditional_writes_is_reported(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord]
) -> None:
    store.ignore_conditions = True
    catalog = Catalog(LakePaths(root=ROOT))
    with pytest.raises(StorageError, match="conditional writes"):
        catalog.append_episodes(fixture_episodes[:1])
    assert store.keys() == []  # detected before any table was written; no probe object left


def test_catalog_download_failure_never_overwrites(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only "no such object" means "empty catalog"; any other read failure aborts the write."""
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes[:1])
    store.ops.clear()

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise PermissionError("Access Denied")

    monkeypatch.setattr(_s3, "read_versioned", refuse)
    with pytest.raises(PermissionError):
        catalog.append_episodes(fixture_episodes[1:])
    with pytest.raises(PermissionError):
        catalog.count_episodes()
    assert store.ops == []


def test_catalog_corrupt_remote_object_is_refused(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog = Catalog(LakePaths(root=ROOT))
    store.put(_parquet_key(catalog.paths), b"not parquet")
    with pytest.raises(CatalogError, match=r"episodes\.parquet"):
        catalog.append_episodes(fixture_episodes[:1])
    assert store.read(_parquet_key(catalog.paths)) == b"not parquet"


def test_catalog_missing_bucket_is_an_error_not_an_empty_lake(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog = Catalog(LakePaths(root="s3://no-such-bucket/lake"))
    for call in (catalog.count_episodes, catalog.query_episodes):
        with pytest.raises(StorageError, match="bucket"):
            call()
    with pytest.raises(StorageError, match="bucket"):
        catalog.append_episodes(fixture_episodes[:1])
    assert not store.exists("no-such-bucket")


def test_catalog_lock_is_local_and_duckdb_never_sees_s3(
    store: FakeObjectStore, fixture_episodes: list[EpisodeRecord], monkeypatch: pytest.MonkeyPatch
) -> None:
    paths_given: list[str] = []  # every file DuckDB was told to read or write
    configs: list[tuple[Any, ...]] = []
    real_connect = duckdb.connect

    class Spy:
        def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
            self._con = con

        def execute(self, sql: str, params: Sequence[Any] | None = None) -> Any:
            if "read_parquet(?)" in sql:
                assert params
                paths_given.append(str(params[0]))
            if sql.startswith("COPY"):
                paths_given.append(sql.rsplit(" TO '", 1)[1].split("'", 1)[0])
            return self._con.execute(sql, params)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._con, name)

    def connect(*args: Any, **kwargs: Any) -> Any:
        con = real_connect(*args, **kwargs)
        row = con.execute(
            "SELECT current_setting('autoinstall_known_extensions'), "
            "current_setting('autoload_known_extensions')"
        ).fetchone()
        assert row is not None
        configs.append(row)
        return Spy(con)

    monkeypatch.setattr(duckdb, "connect", connect)
    catalog = Catalog(LakePaths(root=ROOT))
    catalog.append_episodes(fixture_episodes)
    catalog.append_episodes(fixture_episodes[:1])
    assert catalog.count_episodes() == 3
    assert paths_given and all(p.startswith("/") for p in paths_given)
    assert configs and all(c == (False, False) for c in configs)
    uri = catalog.paths.catalog_episodes()
    lock = get_settings().locks_dir / f"catalog-{hashlib.sha256(uri.encode()).hexdigest()}.lock"
    assert lock.is_file()


def test_annotation_records_work_on_a_remote_lake(store: FakeObjectStore) -> None:
    annotations = AnnotationStore(LakePaths(root=ROOT))
    assert annotations.peek(EPISODE_ID) is None and not annotations.delete(EPISODE_ID)
    su.write_bytes(annotations.uri(EPISODE_ID), b"{}")
    assert annotations.has(EPISODE_ID)
    assert annotations.delete(EPISODE_ID) and not annotations.has(EPISODE_ID)


# ----------------------------------------------------------------------------- refusals etc.
@pytest.mark.parametrize(
    "call",
    [
        lambda: zs.write_episode("gs://b/e/telemetry.zarr", make_arrays(50), episode_id=EPISODE_ID),
        lambda: zs.open_telemetry("gs://b/e/telemetry.zarr"),
        lambda: zs.sweep_temp_entries("gs://b/e"),
        lambda: video_io.write_depth_mm("gs://b/d.zarr", _depth_frames(1)),
        lambda: video_io.read_depth_mm("gs://b/d.zarr"),
        lambda: Catalog(LakePaths(root="gs://b/lake")).count_episodes(),
    ],
)
def test_gs_stays_refused(call: Any) -> None:
    with pytest.raises(StorageError):
        call()


def test_export_refuses_a_remote_lake_and_names_the_decision(tmp_path: Path) -> None:
    with pytest.raises(StorageError, match="ADR-0015"):
        DatasetExporter(
            [ROOT],
            uri_from_local_path(tmp_path),
            cast("ExportConfig", None),
            cameras=("wrist_cam",),
        )


def _remote_settings(tmp_path: Path, **kwargs: Any) -> Settings:
    kwargs.setdefault("lake_uri", ROOT)
    kwargs.setdefault("s3_endpoint_url", "http://127.0.0.1:1")
    return Settings(data_dir=tmp_path / "data", **kwargs)


def test_lake_paths_follow_the_configured_lake(tmp_path: Path) -> None:
    default = Settings(data_dir=tmp_path / "data")
    assert LakePaths.from_settings(default).root == uri_from_local_path(default.lake_dir)
    assert LakePaths.from_settings(_remote_settings(tmp_path)).root == ROOT
    other = uri_from_local_path(tmp_path / "elsewhere")
    assert LakePaths.from_settings(Settings(lake_uri=other)).root == other


def test_missing_endpoint_is_a_storage_error() -> None:
    pytest.importorskip("s3fs")
    _s3.reset_clients()
    with pytest.raises(StorageError, match="ROBOSEARCH_S3_ENDPOINT_URL"):
        su.exists(f"{ROOT}/x")


# ------------------------------------------------------------------------------ error hygiene
ENDPOINT = "http://127.0.0.1:18333"
KEY_ID, SECRET = "AKIDEXAMPLEKEY", "s3cr3t-value-not-to-leak"


def test_errors_never_carry_the_endpoint_or_credentials() -> None:
    with settings_override(
        s3_endpoint_url=ENDPOINT,
        ROBOSEARCH_S3_ACCESS_KEY_ID=KEY_ID,
        ROBOSEARCH_S3_SECRET_ACCESS_KEY=SECRET,
    ):
        for cls in (OSError, FileNotFoundError, PermissionError, ValueError):
            leaking = cls(f"cannot reach {ENDPOINT}/b/k as {KEY_ID} with {SECRET}")
            with pytest.raises(Exception) as caught, _s3.scrubbed_errors():
                raise leaking
            text = f"{caught.value} {caught.value!r}"
            assert ENDPOINT not in text and "127.0.0.1:18333" not in text
            assert KEY_ID not in text and SECRET not in text
            assert caught.value.__cause__ is None and caught.value.__suppress_context__
            expected = cls if issubclass(cls, OSError) else StorageError
            assert type(caught.value) is expected
        harmless = FileNotFoundError("The specified key does not exist.")
        with pytest.raises(FileNotFoundError) as same, _s3.scrubbed_errors():
            raise harmless
        assert same.value is harmless
        chained = OSError("request failed")
        chained.__cause__ = RuntimeError(f"url {ENDPOINT}")
        with pytest.raises(OSError, match="request failed") as clean, _s3.scrubbed_errors():
            raise chained
        assert clean.value is not chained and clean.value.__cause__ is None


def test_client_library_errors_become_storage_errors() -> None:
    class EndpointConnectionError(Exception):
        pass

    EndpointConnectionError.__module__ = "botocore.exceptions"
    with (
        settings_override(s3_endpoint_url=ENDPOINT),
        pytest.raises(StorageError, match="EndpointConnectionError") as caught,
        _s3.scrubbed_errors(),
    ):
        raise EndpointConnectionError(f'Could not connect to "{ENDPOINT}/b"')
    assert ENDPOINT not in str(caught.value)


@pytest.mark.parametrize("kind", [OSError, RuntimeError])
def test_a_scrubbed_error_is_not_wrapped_again(kind: type[Exception]) -> None:
    """Nested guards (a proxy call inside a reader) pass an already clean error through."""
    seen: list[BaseException] = []
    with (
        settings_override(s3_endpoint_url=ENDPOINT),
        pytest.raises((OSError, StorageError)) as caught,
        _s3.scrubbed_errors(),
    ):
        try:
            with _s3.scrubbed_errors():
                raise kind(f"cannot reach {ENDPOINT}/b")
        except Exception as first:
            seen.append(first)
            raise
    assert caught.value is seen[0]
    assert str(caught.value).count("S3 request failed") <= 1
    assert ENDPOINT not in str(caught.value)


def test_a_shown_context_is_still_scrubbed() -> None:
    """Only a context the traceback would NOT show may be ignored."""
    with (
        settings_override(s3_endpoint_url=ENDPOINT),
        pytest.raises(StorageError) as caught,
        _s3.scrubbed_errors(),
    ):
        try:
            raise ValueError(f"url {ENDPOINT}")
        except ValueError:
            raise KeyError("while handling it")  # noqa: B904 - implicit context is the point
    assert caught.value.__suppress_context__


# ------------------------------------------------------------------------------ run identity
def test_default_lake_leaves_the_run_manifest_bytes_unchanged(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    spelled = Settings(data_dir=tmp_path / "data", lake_uri=uri_from_local_path(settings.lake_dir))
    for i, active in enumerate((settings, spelled)):
        run = rm.create_run(settings.runs_dir, "pass1", {"k": 1}, run_id=f"r{i}", settings=active)
        raw = json.loads((run.run_dir / rm.MANIFEST_NAME).read_text())
        assert sorted(raw) == ["config_sha256", "created", "run_id", "schema_version", "stage"]
        assert raw["config_sha256"] == rm.config_sha256({"k": 1})
        rm.open_run(run.run_dir, {"k": 1}, settings=settings).close()


@pytest.mark.parametrize("kind", ["s3", "file"])
def test_a_ledger_belongs_to_one_lake(store: FakeObjectStore, tmp_path: Path, kind: str) -> None:
    default = Settings(data_dir=tmp_path / "data")
    if kind == "s3":
        other = _remote_settings(tmp_path)
        third = _remote_settings(tmp_path, lake_uri=f"s3://{BUCKET}/other")
    else:
        other = Settings(data_dir=default.data_dir, lake_uri=uri_from_local_path(tmp_path / "a"))
        third = Settings(data_dir=default.data_dir, lake_uri=uri_from_local_path(tmp_path / "b"))
    mine = rm.create_run(default.runs_dir, "pass1", {"k": 1}, run_id="mine", settings=other)
    base = rm.create_run(default.runs_dir, "pass1", {"k": 1}, run_id="base", settings=default)
    text = (mine.run_dir / rm.MANIFEST_NAME).read_text()
    assert "s3://" not in text and "file://" not in text and str(tmp_path) not in text
    rm.open_run(mine.run_dir, {"k": 1}, settings=other).close()
    for run_dir, wrong in (
        (mine.run_dir, default),
        (mine.run_dir, third),
        (base.run_dir, other),
    ):
        for allow in (False, True):
            with pytest.raises(rm.ConfigMismatchError, match="lake"):
                rm.open_run(run_dir, {"k": 1}, allow_config_change=allow, settings=wrong)
        assert not (run_dir / rm.EVENTS_NAME).exists()  # nothing was recorded
    rm.open_run(mine.run_dir).close()  # workers open without a config: no identity check
    assert rm.read_run_summary(mine.run_dir).meta.run_id == "mine"


def test_the_process_settings_decide_the_lake_when_none_are_given(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    runs = tmp_path / "runs"
    with settings_override(lake_uri=ROOT, s3_endpoint_url="http://127.0.0.1:1"):
        rm.create_run(runs, "index", {"k": 1}, run_id="r").close()
        rm.open_run(runs / "r", {"k": 1}).close()
    with settings_override(lake_uri=None), pytest.raises(rm.ConfigMismatchError, match="lake"):
        rm.open_run(runs / "r", {"k": 1})


# ---------------------------------------------------- a remote lake is identified by its content
ID_KEY = f"{BUCKET}/lake/lake-id"


def _ledger(tmp_path: Path, run_id: str = "r", **settings: Any) -> tuple[Settings, Path]:
    active = _remote_settings(tmp_path, **settings)
    rm.create_run(active.runs_dir, "pass1", {"k": 1}, run_id=run_id, settings=active).close()
    return active, active.runs_dir / run_id


def test_the_lake_id_is_created_once_and_only_its_hash_is_persisted(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    active, first = _ledger(tmp_path, "one")
    lake_id = store.read(ID_KEY)
    assert len(lake_id.strip()) == 32
    _, second = _ledger(tmp_path, "two")
    assert store.read(ID_KEY) == lake_id
    texts = [(run / rm.MANIFEST_NAME).read_text() for run in (first, second)]
    shas = {json.loads(text)["lake_sha256"] for text in texts}
    assert shas == {rm.lake_identity(active)}
    assert all(lake_id.strip().decode() not in t and "s3://" not in t for t in texts)
    assert store.keys() == [ID_KEY]


@pytest.mark.parametrize("replacement", [None, b"0123456789abcdef0123456789abcdef\n"])
def test_a_ledger_is_refused_by_another_server_with_the_same_bucket_name(
    store: FakeObjectStore, tmp_path: Path, replacement: bytes | None
) -> None:
    """Same URI, other content: an empty lake, or a lake that was started elsewhere."""
    active, run = _ledger(tmp_path)
    store.delete(ID_KEY)
    if replacement is not None:
        store.put(ID_KEY, replacement)
    store.ops.clear()
    other = _remote_settings(tmp_path, s3_endpoint_url="http://127.0.0.1:2")
    for settings in (active, other):
        with pytest.raises(rm.ConfigMismatchError, match="another data lake"):
            rm.open_run(run, {"k": 1}, settings=settings)
    assert store.ops == []  # checking an identity writes nothing


def test_a_ledger_survives_a_new_endpoint_when_the_lake_moves_with_its_id(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    _, run = _ledger(tmp_path)
    moved = _remote_settings(tmp_path, s3_endpoint_url="http://localhost:9999")
    rm.open_run(run, {"k": 1}, settings=moved).close()


def test_a_copy_under_another_prefix_is_another_lake(
    store: FakeObjectStore, tmp_path: Path
) -> None:
    """Catalog rows and index documents hold the lake URI, so a re-addressed copy is refused."""
    _, run = _ledger(tmp_path)
    store.put(f"{BUCKET}/copy/lake-id", store.read(ID_KEY))
    with pytest.raises(rm.ConfigMismatchError, match="another data lake"):
        rm.open_run(
            run, {"k": 1}, settings=_remote_settings(tmp_path, lake_uri=f"s3://{BUCKET}/copy")
        )


def test_a_concurrently_created_lake_id_wins(store: FakeObjectStore, tmp_path: Path) -> None:
    theirs = b"f" * 32 + b"\n"

    def other_creator(key: str) -> None:
        if key == ID_KEY:
            store.put(ID_KEY, theirs)

    store.before_put = other_creator
    active, run = _ledger(tmp_path)
    assert store.read(ID_KEY) == theirs
    rm.open_run(run, {"k": 1}, settings=active).close()


def test_a_damaged_lake_id_is_an_error(store: FakeObjectStore, tmp_path: Path) -> None:
    store.put(ID_KEY, b"not an id")
    with pytest.raises(rm.RunManifestError, match="lake-id"):
        _ledger(tmp_path)
    assert store.read(ID_KEY) == b"not an id"
    assert not (tmp_path / "data" / "runs" / "r").exists()
