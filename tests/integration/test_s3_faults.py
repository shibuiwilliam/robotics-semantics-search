"""ADR-0015 fault tests against the S3 server: a writer that fails or is killed never leaves an
artifact that reads as complete, a resume redoes exactly the unfinished episode, and errors are
clear and free of endpoints and credentials.

Uploads fail by injection into the S3 request layer of ``s3fs`` (everything above it is real).
The Pass 2 test renders, so run this file under the heavy lock like ``test_s3_pipeline.py``.
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import textwrap
import time
import traceback
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.schemas.episode import EpisodeRecord
from robosearch.settings import clear_settings_cache, get_settings, settings_override
from robosearch.sim.corpus import load_corpus_config
from robosearch.sim.pass1_physics import Pass1Config, run_pass1
from robosearch.sim.pass2_render import Pass2Config, render_shard, run_pass2
from robosearch.storage import _s3, video_io
from robosearch.storage import uri as su
from robosearch.storage import zarr_store as zs
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.run_manifest import ConfigMismatchError
from robosearch.storage.uri import StorageError
from tests.integration.test_s3_support import GUARD_LOG_ENV, S3Bucket, s3_bucket
from tests.unit.storage.test_zarr_store import EPISODE_ID, make_arrays

pytestmark = pytest.mark.s3

__all__ = ["s3_bucket"]

REPO_ROOT = Path(__file__).resolve().parents[2]
_UPLOADS = ("put_object", "upload_part")
FAULT_KEY_ENV = "S3_TEST_FAULT_KEY"
FAULT_FLAG_ENV = "S3_TEST_FAULT_FLAG"


class InjectedFault(OSError):
    """The upload failure injected by these tests."""


def _patch_uploads(should_fail: Callable[[str], bool]) -> Callable[[], None]:
    """Fail every upload request whose object key satisfies ``should_fail``; returns the undo."""
    s3fs: Any = importlib.import_module("s3fs")
    original = s3fs.S3FileSystem._call_s3

    async def call(self: Any, method: Any, *args: Any, **kwargs: Any) -> Any:
        if method in _UPLOADS and should_fail(str(kwargs.get("Key", ""))):
            raise InjectedFault("injected upload failure")
        return await original(self, method, *args, **kwargs)

    s3fs.S3FileSystem._call_s3 = call

    def undo() -> None:
        s3fs.S3FileSystem._call_s3 = original

    return undo


type Arm = Callable[[Callable[[str], bool]], None]


@pytest.fixture
def upload_fault() -> Iterator[Arm]:
    undo: list[Callable[[], None]] = []

    def arm(should_fail: Callable[[str], bool]) -> None:
        undo.append(_patch_uploads(should_fail))

    yield arm
    while undo:
        undo.pop()()


def _use_lake(monkeypatch: pytest.MonkeyPatch, bucket: S3Bucket, data_dir: Path) -> LakePaths:
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(data_dir))
    monkeypatch.setenv("ROBOSEARCH_LAKE_URI", bucket.lake_uri)
    clear_settings_cache()
    return LakePaths.from_settings(get_settings())


def _key(uri: str) -> str:
    return uri.split("/", 3)[3]


# ----------------------------------------------------------------------------- single objects
@pytest.mark.parametrize("nbytes", [100, 12 * 1024 * 1024])
def test_a_failing_body_leaves_the_old_object(s3_bucket: S3Bucket, nbytes: int) -> None:
    target = f"{s3_bucket.lake_uri}/a/object.bin"
    su.write_bytes(target, b"OLD")
    with pytest.raises(RuntimeError, match="boom"), su.open_write(target) as handle:
        handle.write(b"x" * nbytes)
        raise RuntimeError("boom")
    assert su.read_bytes(target) == b"OLD"


@pytest.mark.parametrize("nbytes", [1000, 101 * 1024 * 1024])  # one request / multipart
def test_a_failing_upload_leaves_the_old_object(
    s3_bucket: S3Bucket, upload_fault: Arm, nbytes: int
) -> None:
    target = f"{s3_bucket.lake_uri}/a/object.bin"
    su.write_bytes(target, b"OLD")
    upload_fault(lambda key: key.endswith("object.bin"))
    with pytest.raises(OSError, match="injected"):
        su.write_bytes(target, b"y" * nbytes)
    assert su.read_bytes(target) == b"OLD"
    assert list(s3_bucket.objects()) == ["lake/a/object.bin"]


def test_emptied_folders_are_neither_survivors_nor_data(s3_bucket: S3Bucket) -> None:
    uri = LakePaths(root=s3_bucket.lake_uri).telemetry_zarr(EPISODE_ID)
    arrays = make_arrays(1500)
    for _ in range(2):
        zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
        zs.write_episode(uri, arrays, episode_id=EPISODE_ID)  # overwrite
        su.remove(uri, recursive=True)
        assert s3_bucket.objects() == {}
        for call in (
            lambda: su.tree_size(uri),
            lambda: su.remove(uri, recursive=True),
            lambda: zs.open_telemetry(uri),
        ):
            with pytest.raises(FileNotFoundError):
                call()


def test_range_reads_and_listing_behave_like_the_local_lake(s3_bucket: S3Bucket) -> None:
    base = f"{s3_bucket.lake_uri}/d"
    target = su.join(base, "a b#c.bin")
    su.write_bytes(target, bytes(range(100)))
    assert su.size(target) == 100 == su.tree_size(base)
    assert su.read_range(target, 10, 5) == bytes(range(10, 15))
    assert su.read_range(target, 95, 50) == bytes(range(95, 100))
    assert su.read_range(target, 500, 10) == b""
    assert su.list_dir(base) == ["a b#c.bin"]
    su.makedirs(f"{base}/sub")
    su.remove(target)
    assert not su.exists(target)
    with pytest.raises(FileNotFoundError):
        su.read_bytes(target)
    with pytest.raises(FileNotFoundError):
        su.remove(target)


# -------------------------------------------------------------------------------------- trees
def test_a_failed_telemetry_overwrite_is_absent_and_a_retry_repairs_it(
    s3_bucket: S3Bucket, upload_fault: Arm
) -> None:
    paths = LakePaths(root=s3_bucket.lake_uri)
    uri = paths.telemetry_zarr(EPISODE_ID)
    old, new = make_arrays(2500), make_arrays(2500, seed=1)
    zs.write_episode(uri, old, episode_id=EPISODE_ID)
    undo = _patch_uploads(lambda key: "/qvel/c/" in key)
    try:
        with pytest.raises(OSError, match="injected"):
            zs.write_episode(uri, new, episode_id=EPISODE_ID)
    finally:
        undo()
    left = s3_bucket.objects(_key(uri))
    assert left and f"{_key(uri)}/zarr.json" not in left  # objects, but no commit marker
    assert not su.exists(uri)
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(uri)
    zs.write_episode(uri, new, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        np.testing.assert_array_equal(reader.read_array("qvel"), new.qvel)


_KILLED_WRITER = textwrap.dedent(
    """
    import os, signal, sys
    import s3fs
    from robosearch.storage import zarr_store as zs
    from tests.unit.storage.test_zarr_store import EPISODE_ID, make_arrays

    original = s3fs.S3FileSystem._call_s3
    done = 0

    async def call(self, method, *args, **kwargs):
        global done
        if method == "put_object":
            if done == int(sys.argv[2]):
                os.kill(os.getpid(), signal.SIGKILL)
            done += 1
        return await original(self, method, *args, **kwargs)

    s3fs.S3FileSystem._call_s3 = call
    zs.write_episode(sys.argv[1], make_arrays(2500), episode_id=EPISODE_ID)
    """
)


@pytest.mark.parametrize("uploads_before_kill", [1, 12])
def test_a_killed_writer_leaves_no_readable_store(
    s3_bucket: S3Bucket, uploads_before_kill: int
) -> None:
    uri = LakePaths(root=s3_bucket.lake_uri).telemetry_zarr(EPISODE_ID)
    done = subprocess.run(
        [sys.executable, "-c", _KILLED_WRITER, uri, str(uploads_before_kill)],
        cwd=REPO_ROOT,
        capture_output=True,
        timeout=90,
        check=False,
    )
    assert done.returncode == -9, done.stderr.decode()[-2000:]
    assert len(s3_bucket.objects(_key(uri))) == uploads_before_kill
    assert not su.exists(uri)
    with pytest.raises(FileNotFoundError):
        zs.open_telemetry(uri)
    zs.write_episode(uri, make_arrays(2500), episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == 2500


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
def test_interrupted_frame_timestamps_leave_the_camera_absent(
    s3_bucket: S3Bucket, upload_fault: Arm
) -> None:
    """Also settles ADR-0015's unverified case: a camera chunk without its array metadata."""
    uri = LakePaths(root=s3_bucket.lake_uri).telemetry_zarr(EPISODE_ID)
    arrays = make_arrays(2500)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    stamps = arrays.time[::25].copy()
    zs.write_frame_timestamps(uri, "wrist_cam", stamps)
    undo = _patch_uploads(lambda key: key.endswith("third_person_cam/zarr.json"))
    try:
        with pytest.raises(OSError, match="injected"):
            zs.write_frame_timestamps(uri, "third_person_cam", stamps)
    finally:
        undo()
    chunk = f"{_key(uri)}/frame_timestamps_sec/third_person_cam/c/0"
    assert chunk in s3_bucket.objects(_key(uri))
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ("wrist_cam",)
        with pytest.raises(KeyError):
            reader.read_frame_timestamps("third_person_cam")
    zs.write_frame_timestamps(uri, "third_person_cam", stamps)
    zs.write_frame_timestamps(uri, "wrist_cam", stamps[:-1])  # replace
    with zs.open_telemetry(uri) as reader:
        assert reader.camera_names() == ("third_person_cam", "wrist_cam")
        np.testing.assert_array_equal(reader.read_frame_timestamps("wrist_cam"), stamps[:-1])


def test_a_chunk_deleted_under_a_reader_is_an_error(s3_bucket: S3Bucket) -> None:
    paths = LakePaths(root=s3_bucket.lake_uri)
    uri = paths.telemetry_zarr(EPISODE_ID)
    zs.write_episode(uri, make_arrays(2500), episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        s3_bucket.client().rm_file(f"{s3_bucket.name}/{_key(uri)}/canonical_50hz/c/0/0")
        with pytest.raises(StorageError, match="disappeared"):
            reader.read_window_50hz(0.0, 1.0)
    depth = paths.video(EPISODE_ID, "wrist_cam", "depth")
    video_io.write_depth_mm(depth, np.ones((9, 12, 16), dtype=np.uint16))
    np.testing.assert_array_equal(video_io.read_depth_mm(depth), 1)
    undo = _patch_uploads(lambda key: key.endswith("_depth.zarr/c/1/0/0"))
    try:
        with pytest.raises(OSError, match="injected"):
            video_io.write_depth_mm(depth, np.full((9, 12, 16), 2, dtype=np.uint16))
    finally:
        undo()
    with pytest.raises(FileNotFoundError):
        video_io.read_depth_mm(depth)


def test_a_failed_catalog_upload_keeps_the_old_table(
    s3_bucket: S3Bucket, upload_fault: Arm, fixture_episodes: list[EpisodeRecord]
) -> None:
    catalog = Catalog(LakePaths(root=s3_bucket.lake_uri))
    catalog.append_episodes(fixture_episodes[:2])
    before = s3_bucket.objects()
    upload_fault(lambda key: key.endswith("episodes.parquet"))
    with pytest.raises(OSError, match="injected"):
        catalog.append_episodes(fixture_episodes[2:])
    with pytest.raises(OSError, match="injected"):
        catalog.delete_episode(fixture_episodes[0].episode_id)
    assert s3_bucket.objects() == before
    assert catalog.count_episodes() == 2


# ------------------------------------------------------------------------------------- resume
def _small_pass1(n_episodes: int) -> Pass1Config:
    config = load_corpus_config("bench-tiny").pass1
    return config.model_copy(update={"n_episodes": n_episodes, "workers": 0})


@pytest.mark.timeout(300)
def test_pass1_resume_redoes_exactly_the_failed_episode(
    s3_bucket: S3Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _use_lake(monkeypatch, s3_bucket, tmp_path / "data")
    config = _small_pass1(4)  # shard_size 2: episodes (0, 1) and (2, 3)
    ids: list[str] = []

    def second_episode_of_the_second_shard(key: str) -> bool:
        parts = key.split("/")
        if len(parts) > 2 and parts[1] == "episodes" and parts[2] not in ids:
            ids.append(parts[2])
        return len(ids) == 4 and parts[2:3] == [ids[3]] and "/canonical/c/" in key

    undo = _patch_uploads(second_episode_of_the_second_shard)
    try:
        first = run_pass1(config, run_id="faulty")
    finally:
        undo()
    assert first.failed_shards == ["shard-000001"] and first.episodes_done == 2
    broken = ids[3]
    assert not su.exists(paths.telemetry_zarr(broken))
    assert not su.exists(paths.ground_truth(broken))
    untouched = {k: v for k, v in s3_bucket.objects("lake/episodes").items() if broken not in k}

    second = run_pass1(config, run_id="faulty")
    assert second.failed_shards == [] and second.episodes_done == 4
    assert second.episodes_run == 1 and second.episodes_recovered == 1
    after = s3_bucket.objects("lake/episodes")
    assert {k: v for k, v in after.items() if broken not in k} == untouched  # not rewritten
    rows = Catalog(paths).query_episodes(run_id="faulty")
    assert [r.episode_id for r in rows] == sorted(ids)
    for episode_id in ids:
        with zs.open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
            assert reader.n_steps > 100


def faulty_render_shard(payload: Any, send: Callable[[object], None]) -> None:
    """Spawned worker target: the first upload matching ``S3_TEST_FAULT_KEY`` fails (once)."""
    fragment, flag = os.environ[FAULT_KEY_ENV], Path(os.environ[FAULT_FLAG_ENV])

    def once(key: str) -> bool:
        if fragment not in key or flag.exists():
            return False
        flag.write_text("fired", encoding="utf-8")
        return True

    _patch_uploads(once)
    render_shard(payload, send)


@pytest.mark.timeout(300)
def test_pass2_resume_redoes_exactly_the_failed_episode(
    s3_bucket: S3Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _use_lake(monkeypatch, s3_bucket, tmp_path / "data")
    run_pass1(_small_pass1(2), run_id="faulty")
    corpus = load_corpus_config("bench-tiny")
    selection = corpus.pass2.selection.model_copy(
        update={"render_fraction": None, "render_count": 2}
    )
    config = Pass2Config(selection=selection, render=corpus.pass2.render)
    ids = [r.episode_id for r in Catalog(paths).query_episodes(run_id="faulty")]
    victim, other = ids[0], ids[1]
    flag = tmp_path / "fault-fired"
    monkeypatch.setenv(FAULT_KEY_ENV, f"{victim}/third_person_cam_depth.zarr/c/")
    monkeypatch.setenv(FAULT_FLAG_ENV, str(flag))

    first = run_pass2(config, run_id="faulty", shard_target=faulty_render_shard)
    assert flag.exists()
    assert list(first.failed) == [victim] and first.rendered == (other,)
    assert "injected upload failure" in first.failed[victim]
    assert [r.episode_id for r in Catalog(paths).query_episodes(rendered=True)] == [other]
    assert not su.exists(paths.video(victim, "third_person_cam", "depth"))
    with zs.open_telemetry(paths.telemetry_zarr(victim)) as reader:
        assert reader.camera_names() == ()
    done = s3_bucket.objects(f"lake/episodes/{other}")

    second = run_pass2(config, run_id="faulty", shard_target=faulty_render_shard)
    assert second.rendered == (victim,) and not second.failed
    assert s3_bucket.objects(f"lake/episodes/{other}") == done
    assert Catalog(paths).count_episodes(rendered=True) == 2
    for episode_id in ids:
        for camera in config.render.cameras:
            frames = video_io.read_depth_mm(paths.video(episode_id, camera, "depth")).shape[0]
            assert frames == video_io.read_seg_ids(paths.video(episode_id, camera, "seg")).shape[0]
            with zs.open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
                assert reader.read_frame_timestamps(camera).shape == (frames,)


# ------------------------------------------------------------------ rewrite under a reader
@pytest.mark.parametrize(("steps", "seed"), [(4000, 0), (2500, 1)], ids=["longer", "same-shape"])
def test_a_rewrite_under_an_open_reader_is_an_error_never_a_mix(
    s3_bucket: S3Bucket, steps: int, seed: int
) -> None:
    uri = LakePaths(root=s3_bucket.lake_uri).telemetry_zarr(EPISODE_ID)
    old, new = make_arrays(2500), make_arrays(steps, seed=seed)
    zs.write_episode(uri, old, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        np.testing.assert_array_equal(reader.read_array("qpos"), old.qpos)
        zs.write_episode(uri, new, episode_id=EPISODE_ID)
        for read in (lambda: reader.read_array("qvel"), lambda: reader.read_window_50hz(0.0, 1.0)):
            with pytest.raises(StorageError, match="was replaced"):
                read()
    with zs.open_telemetry(uri) as reader:
        assert reader.n_steps == steps
        np.testing.assert_array_equal(reader.read_array("qvel"), new.qvel)


def test_identical_rewrites_are_harmless_and_images_are_guarded_too(
    s3_bucket: S3Bucket, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = LakePaths(root=s3_bucket.lake_uri)
    uri = paths.telemetry_zarr(EPISODE_ID)
    arrays = make_arrays(2500)
    zs.write_episode(uri, arrays, episode_id=EPISODE_ID)
    with zs.open_telemetry(uri) as reader:
        zs.write_episode(uri, arrays, episode_id=EPISODE_ID)  # same bytes, same ETags
        np.testing.assert_array_equal(reader.read_array("qvel"), arrays.qvel)
    depth = paths.video(EPISODE_ID, "wrist_cam", "depth")
    video_io.write_depth_mm(depth, np.ones((9, 12, 16), dtype=np.uint16))
    check = video_io._check_array  # pyright: ignore[reportPrivateUsage]

    def rewrite_then_check(*args: Any) -> Any:
        checked = check(*args)
        video_io.write_depth_mm(depth, np.full((9, 12, 16), 7, dtype=np.uint16))
        return checked

    monkeypatch.setattr(video_io, "_check_array", rewrite_then_check)
    with pytest.raises(StorageError, match="was replaced"):
        video_io.read_depth_mm(depth)


# ------------------------------------------------------------------------- concurrent writers
def test_a_writer_that_lost_the_race_merges_again(
    s3_bucket: S3Bucket,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_episodes: list[EpisodeRecord],
) -> None:
    """Deterministic interleaving: writer B (another data directory) appends between writer A's
    download and upload; the server must refuse A's stale upload."""
    catalog = Catalog(LakePaths(root=s3_bucket.lake_uri))
    catalog.append_episodes(fixture_episodes[:1])
    real = _s3.put_if
    outcomes: list[bool] = []
    raced: list[bool] = []

    def racing(key: str, data: bytes, etag: str | None) -> bool:
        table = key.endswith("episodes.parquet")
        if table and not raced:
            raced.append(True)
            with settings_override(data_dir=tmp_path / "writer-b"):
                catalog.append_episodes(fixture_episodes[2:3])
        written = real(key, data, etag)
        if table:
            outcomes.append(written)
        return written

    monkeypatch.setattr(_s3, "put_if", racing)
    catalog.append_episodes(fixture_episodes[1:2])
    assert outcomes == [True, False, True]  # B wrote, A was refused, A's second merge went in
    assert [r.episode_id for r in catalog.query_episodes()] == sorted(
        e.episode_id for e in fixture_episodes
    )
    assert list(s3_bucket.objects()) == ["lake/catalog/episodes.parquet"]


_APPENDER = textwrap.dedent(
    """
    import json, sys, time
    from pathlib import Path
    from robosearch.schemas.episode import EpisodeRecord
    from robosearch.settings import get_settings
    from robosearch.storage import _s3
    from robosearch.storage.catalog import Catalog
    from robosearch.storage.lake_paths import LakePaths

    letter, count, go = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    base = json.loads(Path(sys.argv[4]).read_text())
    refused = 0
    real = _s3.put_if

    def counting(key, data, etag):
        global refused
        written = real(key, data, etag)
        if not written and key.endswith("episodes.parquet"):
            refused += 1
        return written

    _s3.put_if = counting
    catalog = Catalog(LakePaths.from_settings(get_settings()))
    catalog.count_episodes()  # connect before the start signal
    Path(f"{go}.{letter}").write_text("ready")
    while not go.exists():
        time.sleep(0.01)
    for n in range(count):
        episode_id = f"01JDK3M9Q2R7T5V8X1ZB4C{letter}{n:03d}"
        catalog.append_episodes([EpisodeRecord.model_validate({**base, "episode_id": episode_id})])
    print(refused)
    """
)


@pytest.mark.timeout(240)
def test_two_processes_with_their_own_data_dirs_lose_no_row(
    s3_bucket: S3Bucket, tmp_path: Path, fixture_episodes: list[EpisodeRecord]
) -> None:
    """Two worktrees sharing one lake URI (one machine each as far as the lock knows)."""
    count = 20
    base = tmp_path / "episode.json"
    base.write_text(fixture_episodes[0].model_dump_json(), encoding="utf-8")
    go = tmp_path / "go"
    writers: dict[str, subprocess.Popen[str]] = {}
    for letter in ("A", "B"):
        environment = {
            **os.environ,
            "ROBOSEARCH_DATA_DIR": str(tmp_path / f"data-{letter}"),
            "ROBOSEARCH_LAKE_URI": s3_bucket.lake_uri,
        }
        writers[letter] = subprocess.Popen(
            [sys.executable, "-c", _APPENDER, letter, str(count), str(go), str(base)],
            cwd=REPO_ROOT,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    try:
        deadline = time.monotonic() + 60
        while not all(Path(f"{go}.{letter}").exists() for letter in writers):
            assert time.monotonic() < deadline, "the writers did not start"
            assert all(w.poll() is None for w in writers.values()), "a writer ended early"
            time.sleep(0.05)
        go.write_text("go")
        refused: dict[str, int] = {}
        for letter, writer in writers.items():
            out, err = writer.communicate(timeout=150)
            assert writer.returncode == 0, err[-2000:]
            refused[letter] = int(out.split()[-1])
    finally:
        for writer in writers.values():
            if writer.poll() is None:
                writer.kill()
                writer.wait()
    catalog = Catalog(LakePaths(root=s3_bucket.lake_uri))
    ids = [r.episode_id for r in catalog.query_episodes()]
    assert len(ids) == 2 * count == len(set(ids))
    print(f"\n[s3-writers] refused conditional uploads per writer: {refused}")


# ------------------------------------------------------------------------------- lake identity
@pytest.mark.timeout(300)
def test_a_resume_follows_the_lake_not_the_endpoint(
    s3_bucket: S3Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_lake(monkeypatch, s3_bucket, tmp_path / "data")
    config = _small_pass1(2)
    assert run_pass1(config, run_id="r").episodes_run == 2
    # the same lake behind another endpoint URL: the same lake
    monkeypatch.setenv(
        "ROBOSEARCH_S3_ENDPOINT_URL", s3_bucket.endpoint.replace("127.0.0.1", "localhost")
    )
    clear_settings_cache()
    again = run_pass1(config, run_id="r")
    assert again.episodes_done == 2 and again.episodes_run == 0
    # "another server": the same bucket name and URI, an empty lake
    client = s3_bucket.client()
    for key in s3_bucket.objects():
        client.rm_file(f"{s3_bucket.name}/{key}")
    with pytest.raises(ConfigMismatchError, match="another data lake"):
        run_pass1(config, run_id="r")
    assert s3_bucket.objects() == {}  # neither resumed as "all done" nor written to


# ------------------------------------------------------------------------------- clear errors
KEY_ID, SECRET = "AKIDS3TESTKEY", "very-secret-value-for-the-s3-test"


def test_an_unreachable_server_is_a_clear_error_without_secrets(
    s3_bucket: S3Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    endpoint = "http://127.0.0.1:1"
    monkeypatch.setenv("ROBOSEARCH_S3_ENDPOINT_URL", endpoint)
    monkeypatch.setenv("ROBOSEARCH_S3_ACCESS_KEY_ID", KEY_ID)
    monkeypatch.setenv("ROBOSEARCH_S3_SECRET_ACCESS_KEY", SECRET)
    paths = _use_lake(monkeypatch, s3_bucket, tmp_path / "data")
    _s3.reset_clients()
    calls: dict[str, Callable[[], object]] = {
        "exists": lambda: su.exists(paths.ground_truth(EPISODE_ID)),
        "read": lambda: su.read_bytes(paths.mjcf(EPISODE_ID)),
        "write": lambda: su.write_bytes(paths.mjcf(EPISODE_ID), b"x"),
        "telemetry": lambda: zs.open_telemetry(paths.telemetry_zarr(EPISODE_ID)),
        "catalog": lambda: Catalog(paths).count_episodes(),
    }
    for name, call in calls.items():
        with pytest.raises((OSError, StorageError)) as caught:
            call()
        assert not isinstance(caught.value, FileNotFoundError), name  # never "just empty"
        shown = "".join(traceback.format_exception(caught.value))
        for hidden in (endpoint, "127.0.0.1:1", KEY_ID, SECRET):
            assert hidden not in shown, (name, hidden)


def test_a_missing_bucket_is_never_created(
    s3_bucket: S3Bucket, fixture_episodes: list[EpisodeRecord]
) -> None:
    ghost = f"{s3_bucket.name}-ghost"
    paths = LakePaths(root=f"s3://{ghost}/lake")
    catalog = Catalog(paths)
    with pytest.raises(StorageError, match="bucket"):
        catalog.count_episodes()
    with pytest.raises(StorageError, match="bucket"):
        catalog.append_episodes(fixture_episodes[:1])
    su.makedirs(paths.episodes_root())
    with pytest.raises(StorageError, match="bucket"):
        su.write_bytes(paths.mjcf(EPISODE_ID), b"x")
    with pytest.raises(StorageError, match="bucket"):
        zs.write_episode(paths.telemetry_zarr(EPISODE_ID), make_arrays(50), episode_id=EPISODE_ID)
    for call in (
        lambda: zs.open_telemetry(paths.telemetry_zarr(EPISODE_ID)),
        lambda: su.exists(paths.ground_truth(EPISODE_ID)),
        lambda: su.exists(paths.telemetry_zarr(EPISODE_ID)),
    ):
        with pytest.raises(StorageError, match="bucket"):
            call()
    assert not s3_bucket.client().exists(ghost)


@pytest.mark.parametrize("code", ["AccessDenied", "InternalError", "SlowDown"])
@pytest.mark.parametrize("request_name", ["head_object", "list_objects_v2"])
def test_exists_answers_no_only_when_the_server_says_not_found(
    s3_bucket: S3Bucket, monkeypatch: pytest.MonkeyPatch, request_name: str, code: str
) -> None:
    """The real ``s3fs`` lookup (HEAD, then a listing) with one of its requests failing."""
    target = f"{s3_bucket.lake_uri}/missing.json"
    assert su.exists(target) is False
    s3fs: Any = importlib.import_module("s3fs")
    errors: Any = importlib.import_module("s3fs.errors")
    client_error: Any = importlib.import_module("botocore.exceptions").ClientError
    original = s3fs.S3FileSystem._call_s3
    hit: list[str] = []

    async def call(self: Any, method: Any, *args: Any, **kwargs: Any) -> Any:
        if method == request_name and "missing.json" in str(kwargs):
            hit.append(method)
            response = {"Error": {"Code": code, "Message": "injected"}}
            raise errors.translate_boto_error(client_error(response, method))
        return await original(self, method, *args, **kwargs)

    monkeypatch.setattr(s3fs.S3FileSystem, "_call_s3", call)
    with pytest.raises(OSError, match="injected") as caught:
        su.exists(target)
    assert hit and not isinstance(caught.value, FileNotFoundError)


# --------------------------------------------------------------------- controls of the guard
def _run_guarded(code: str, log: Path, *args: str, unset: tuple[str, ...] = ()) -> list[str]:
    environment = {k: v for k, v in os.environ.items() if k not in unset}
    environment[GUARD_LOG_ENV] = str(log)
    subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        timeout=90,
        check=False,
    )
    return log.read_text(encoding="utf-8").splitlines() if log.exists() else []


def test_control_the_guard_sees_lookups_connections_and_aws_files(
    s3_bucket: S3Bucket, tmp_path: Path
) -> None:
    probes = {
        "getaddrinfo": "import socket; socket.getaddrinfo('example.invalid', 80)",
        "connect": "import socket; socket.socket().connect(('192.0.2.1', 9))",
        ".aws": "import os; open(os.path.expanduser('~/.aws/credentials')).read()",
    }
    for expected, code in probes.items():
        found = _run_guarded(code, tmp_path / f"control-{expected}.log")
        assert len(found) == 1 and expected in found[0], (expected, found)


def test_control_a_default_client_would_read_the_aws_files(
    s3_bucket: S3Bucket, tmp_path: Path
) -> None:
    """Why ``storage._s3`` isolates the session: an anonymous ``s3fs`` client with an explicit
    endpoint still opens ``~/.aws``; the lake client, in the same environment, does not."""
    plain = (
        "import sys, s3fs; s3fs.S3FileSystem(anon=True, client_kwargs="
        "{'endpoint_url': sys.argv[1]}).exists(sys.argv[2] + '/k')"
    )
    found = _run_guarded(
        plain,
        tmp_path / "plain.log",
        s3_bucket.endpoint,
        s3_bucket.name,
        unset=("FSSPEC_S3_ENDPOINT_URL",),  # a default client crashes on it before connecting
    )
    assert any(".aws" in line for line in found), found
    lake = (
        "import sys; from robosearch.storage import uri as su; "
        "su.write_bytes(sys.argv[1], b'1'); assert su.read_bytes(sys.argv[1]) == b'1'"
    )
    target = f"{s3_bucket.lake_uri}/guard.bin"
    assert _run_guarded(lake, tmp_path / "lake.log", target) == []
    assert su.read_bytes(target) == b"1"
