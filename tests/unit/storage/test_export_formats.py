"""Round trips of the three export formats: each archive is unpacked and checked against its
documented schema and against the source lake."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Final

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import uri_from_local_path
from robosearch.schemas.raw import CANONICAL_CHANNELS, CONTACT_SUMMARY_COLUMNS
from robosearch.storage import export_lerobot, zarr_store
from robosearch.storage.export import ExportFormat, ExportRequest
from robosearch.storage.video_io import read_video_window
from tests.unit.storage.export_support import (
    CAMERAS,
    FPS,
    HEIGHT,
    SECRET_DIR,
    WIDTH,
    Episode,
    exporter,
    extract_result,
    frame_level,
    plant_episode,
    read_parquet,
    segment_id,
)

pytestmark = pytest.mark.unit

ARRAYS: Final[tuple[str, ...]] = (
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "actuator_force",
    "sensordata",
    "canonical",
    "contact_summary",
)
WINDOW: Final[tuple[float, float]] = (0.5, 2.5)


@pytest.fixture
def lake(tmp_path: Path) -> tuple[Episode, Episode]:
    root = tmp_path / "lake"
    rendered = plant_episode(root, 0, steps=1500)  # 3 s, both cameras
    bare = plant_episode(root, 1, steps=1600, cameras=(), segments=((2, 0.5),))
    return rendered, bare


def manifest_of(out: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = json.loads(
        (out / "robosearch_export.json").read_text(encoding="utf-8")
    )
    listed = {f["path"]: f for f in manifest["files"]}
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert actual == {*listed, "robosearch_export.json"}
    for path, entry in listed.items():
        data = (out / path).read_bytes()
        assert len(data) == entry["bytes"]
        assert hashlib.sha256(data).hexdigest() == entry["sha256"]
    return manifest


def matrix(table: Any, name: str) -> NDArray[Any]:
    column = table.column(name).combine_chunks()
    return np.asarray(column.flatten()).reshape(table.num_rows, column.type.list_size)


def window_mask(time: NDArray[np.float64], window: tuple[float, float]) -> NDArray[np.bool_]:
    return (time >= window[0] - 1e-9) & (time < window[1] - 1e-9)


def assert_no_host_path(tmp_path: Path, text: str) -> None:
    assert str(tmp_path) not in text and SECRET_DIR not in text and "file://" not in text


def check_frame_levels(path: Path, source_frames: list[int], camera_index: int) -> None:
    """The decoded clip shows exactly the source frames, in order (grey level per frame)."""
    n = len(source_frames)
    stamps = np.arange(n, dtype=np.float64) / FPS
    decoded = read_video_window(uri_from_local_path(path), stamps, 0.0, float(stamps[-1]))
    assert decoded.frames.shape == (n, HEIGHT, WIDTH, 3)
    means = decoded.frames.mean(axis=(1, 2, 3))
    expected = np.array([frame_level(k, camera_index) for k in source_frames], dtype=np.float64)
    assert np.max(np.abs(means - expected)) < 4.0, np.abs(means - expected).max()


# ---------------------------------------------------------------------------------- parquet
def test_parquet_round_trips_whole_episodes(tmp_path: Path, lake: tuple[Episode, Episode]) -> None:
    rendered, bare = lake
    ids = (rendered.episode_id, bare.episode_id)
    result = exporter(tmp_path).export(ExportRequest(ExportFormat.parquet, episode_ids=ids))
    assert (result.n_items, result.n_episodes, result.n_steps) == (2, 2, 3100)
    assert result.cameras == tuple(sorted(CAMERAS))
    out = extract_result(tmp_path, result.export_id)
    manifest = manifest_of(out)
    assert manifest["schema"] == "robosearch-export-v1"
    assert manifest["format_schema"] == "robosearch-export-parquet-v1"
    assert manifest["video"]["codec"] == "h264"
    assert_no_host_path(tmp_path, json.dumps(manifest))

    table = read_parquet(out / "episodes.parquet").read()
    rows = table.to_pylist()
    assert [r["episode_id"] for r in rows] == list(ids)
    assert [r["kind"] for r in rows] == ["episode", "episode"]
    assert {"mjcf_sha256", "object_mass_kg", "task_success", "duration_sec"} <= set(
        table.column_names
    )
    assert "mjcf_uri" not in table.column_names
    assert rows[0]["segment_id"] is None and rows[0]["window_start_sec"] is None
    params = json.loads(rows[0]["controller_params_json"])
    assert params == {"kp": 120.5, "name": "nominal", "policy": "<redacted>"}
    assert_no_host_path(tmp_path, json.dumps(rows))
    assert rows[1]["videos"] == [] and rows[1]["frames_path"] is None

    for episode, row in zip(lake, rows, strict=True):
        telemetry = read_parquet(out / row["telemetry_path"]).read()
        assert telemetry.num_rows == episode.arrays.n_steps
        np.testing.assert_array_equal(telemetry.column("time_sec"), episode.arrays.time)
        for name in ARRAYS:
            np.testing.assert_array_equal(matrix(telemetry, name), getattr(episode.arrays, name))
        assert "act" not in telemetry.column_names  # width 0: listed in the manifest instead
        qpos_type = telemetry.schema.field("qpos").type
        assert (qpos_type.list_size, str(qpos_type.value_type)) == (9, "float")
        small = read_parquet(out / row["canonical_50hz_path"]).read()
        derived = zarr_store.block_mean_downsample(episode.arrays.canonical)
        np.testing.assert_array_equal(matrix(small, "canonical_50hz"), derived)
        np.testing.assert_array_equal(
            small.column("time_sec"), zarr_store.downsampled_time(episode.arrays.time)
        )
    assert manifest["items"][0]["empty_arrays"] == ["act"]

    # whole episodes: byte copies of the stored videos, frame table = persisted timestamps
    for video in rows[0]["videos"]:
        source = tmp_path / "lake" / "episodes" / rendered.episode_id / f"{video['camera']}.mp4"
        assert (out / video["path"]).read_bytes() == source.read_bytes()
        assert video["handling"] == "copied"
        assert video["n_frames"] == rendered.frame_steps.shape[0]
    frames = read_parquet(out / rows[0]["frames_path"]).read().to_pylist()
    wrist = [f for f in frames if f["camera"] == "wrist_cam"]
    np.testing.assert_array_equal([f["time_sec"] for f in wrist], rendered.frame_times)
    assert [f["frame_index"] for f in wrist] == list(range(len(wrist)))


def test_parquet_segments_export_their_time_window(
    tmp_path: Path, lake: tuple[Episode, Episode]
) -> None:
    rendered, bare = lake
    ids = (segment_id(0, 1), segment_id(1, 2))
    result = exporter(tmp_path).export(ExportRequest(ExportFormat.parquet, segment_ids=ids))
    assert (result.n_items, result.n_steps, result.n_frames) == (2, 2000, 120)
    out = extract_result(tmp_path, result.export_id)
    rows = read_parquet(out / "episodes.parquet").read().to_pylist()
    assert [r["segment_id"] for r in rows] == list(ids)
    assert (rows[0]["window_start_sec"], rows[0]["window_end_sec"]) == WINDOW
    assert rows[0]["auto_caption_en"] == "alpha beta gamma" and rows[0]["kind"] == "segment"
    for episode, row in zip((rendered, bare), rows, strict=True):
        mask = window_mask(episode.arrays.time, WINDOW)
        telemetry = read_parquet(out / row["telemetry_path"]).read()
        np.testing.assert_array_equal(telemetry.column("time_sec"), episode.arrays.time[mask])
        np.testing.assert_array_equal(telemetry.column("step_index"), np.flatnonzero(mask))
        np.testing.assert_array_equal(matrix(telemetry, "qpos"), episode.arrays.qpos[mask])
    frame_mask = window_mask(rendered.frame_times, WINDOW)
    source_frames = np.flatnonzero(frame_mask).tolist()
    frames = read_parquet(out / rows[0]["frames_path"]).read().to_pylist()
    wrist = [f for f in frames if f["camera"] == "wrist_cam"]
    assert [f["source_frame_index"] for f in wrist] == source_frames
    np.testing.assert_array_equal([f["time_sec"] for f in wrist], rendered.frame_times[frame_mask])
    for video in rows[0]["videos"]:
        assert video["handling"] == "re-encoded" and video["n_frames"] == len(source_frames)
        check_frame_levels(out / video["path"], source_frames, CAMERAS.index(video["camera"]))


def test_include_video_false_and_non_finite_values_are_kept(tmp_path: Path) -> None:
    from tests.unit.storage.test_zarr_store import make_arrays

    arrays = make_arrays(500, seed=3, mocap=True)
    arrays.qvel[10, 2] = np.nan
    episode = plant_episode(tmp_path / "lake", 0, arrays=arrays, segments=())
    result = exporter(tmp_path).export(
        ExportRequest(ExportFormat.parquet, episode_ids=(episode.episode_id,), include_video=False)
    )
    assert result.cameras == ()
    out = extract_result(tmp_path, result.export_id)
    assert not list(out.rglob("*.mp4"))
    telemetry = read_parquet(out / "telemetry" / "item-00000.parquet").read()
    qvel = matrix(telemetry, "qvel")
    assert np.isnan(qvel[10, 2]) and telemetry.column("qvel").null_count == 0
    assert matrix(telemetry, "mocap_pos").shape == (500, 6)
    manifest = manifest_of(out)
    assert manifest["items"][0]["nonfinite_values"] == {"qvel": 1}
    assert manifest["items"][0]["array_shapes"]["mocap_quat"] == [2, 4]


# ---------------------------------------------------------------------------------- hdf5
def test_hdf5_round_trips_episodes_and_segments(
    tmp_path: Path, lake: tuple[Episode, Episode]
) -> None:
    h5py: Any = importlib.import_module("h5py")
    rendered, bare = lake
    made = exporter(tmp_path)
    whole = made.export(
        ExportRequest(ExportFormat.hdf5, episode_ids=(rendered.episode_id, bare.episode_id))
    )
    part = made.export(ExportRequest(ExportFormat.hdf5, segment_ids=(segment_id(0, 1),)))
    out = extract_result(tmp_path, whole.export_id, "whole")
    manifest = manifest_of(out)
    assert manifest["format_schema"] == "robosearch-export-hdf5-v1"
    with h5py.File(out / "dataset.h5", "r") as handle:
        assert handle.attrs["schema"] == "robosearch-export-hdf5-v1"
        assert sorted(handle["items"]) == ["00000", "00001"]
        for name, episode in zip(("00000", "00001"), lake, strict=True):
            group = handle["items"][name]
            assert group.attrs["episode_id"] == episode.episode_id
            np.testing.assert_array_equal(group["time"][()], episode.arrays.time)
            assert group["time"].dtype == np.float64
            for array in (*ARRAYS, "act"):
                stored = group[array][()]
                assert stored.dtype == np.float32
                np.testing.assert_array_equal(stored, getattr(episode.arrays, array))
            assert group["act"].shape == (episode.arrays.n_steps, 0)
            np.testing.assert_array_equal(
                group["canonical_50hz"][()],
                zarr_store.block_mean_downsample(episode.arrays.canonical),
            )
            metadata = group.attrs["metadata_json"]
            assert json.loads(metadata)["robot_model"] == "franka_emika_panda"
            assert_no_host_path(tmp_path, metadata)
        first = handle["items"]["00000"]
        videos = json.loads(first.attrs["video_files_json"])
        assert sorted(videos) == sorted(CAMERAS)
        for camera, relative in videos.items():
            assert (out / relative).is_file()
            np.testing.assert_array_equal(
                first["frame_timestamps_sec"][camera][()], rendered.frame_times
            )
        assert "frame_timestamps_sec" not in handle["items"]["00001"]
    segment = extract_result(tmp_path, part.export_id, "part")
    mask = window_mask(rendered.arrays.time, WINDOW)
    frame_mask = window_mask(rendered.frame_times, WINDOW)
    with h5py.File(segment / "dataset.h5", "r") as handle:
        group = handle["items"]["00000"]
        np.testing.assert_array_equal(group["time"][()], rendered.arrays.time[mask])
        np.testing.assert_array_equal(group["ctrl"][()], rendered.arrays.ctrl[mask])
        np.testing.assert_array_equal(
            group["source_frame_index"]["wrist_cam"][()], np.flatnonzero(frame_mask)
        )
        assert json.loads(group.attrs["metadata_json"])["segment_id"] == segment_id(0, 1)


# ---------------------------------------------------------------------------------- lerobot
INFO_KEYS: Final[set[str]] = {
    "codebase_version",
    "fps",
    "features",
    "total_episodes",
    "total_frames",
    "total_tasks",
    "chunks_size",
    "data_files_size_in_mb",
    "video_files_size_in_mb",
    "data_path",
    "video_path",
    "robot_type",
    "splits",
}
SOURCE_OF: Final[dict[str, str]] = {
    "observation.state": "qpos",
    "action": "ctrl",
    "observation.velocity": "qvel",
    "observation.acceleration": "qacc",
    "observation.effort": "actuator_force",
    "observation.sensor": "sensordata",
    "observation.canonical": "canonical",
    "observation.contact_summary": "contact_summary",
}


def check_lerobot(
    out: Path, parts: list[tuple[Episode, NDArray[np.int64], list[int]]], handling: str
) -> dict[str, Any]:
    """The tree under ``out`` against ``docs/reference-lerobot-v3.md``. ``parts``: per exported
    episode its source, the source step of every row and the source video frames."""
    info: dict[str, Any] = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    lengths = [int(p[1].shape[0]) for p in parts]
    total = sum(lengths)
    assert set(info) == INFO_KEYS
    assert info["codebase_version"] == "v3.0" and info["fps"] == FPS
    assert (info["total_episodes"], info["total_frames"], info["total_tasks"]) == (
        len(parts),
        total,
        1,
    )
    assert (info["chunks_size"], info["data_files_size_in_mb"]) == (1000, 100)
    assert info["video_files_size_in_mb"] == 200
    assert info["data_path"] == "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    assert info["video_path"] == (
        "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    )
    assert info["splits"] == {"train": f"0:{len(parts)}"}
    assert info["robot_type"] == "franka_emika_panda"

    features: dict[str, Any] = info["features"]
    for name, dtype in (
        ("timestamp", "float32"),
        ("frame_index", "int64"),
        ("episode_index", "int64"),
        ("index", "int64"),
        ("task_index", "int64"),
    ):
        assert features[name] == {"dtype": dtype, "shape": [1], "names": None}
    video_keys = [k for k, v in features.items() if v["dtype"] == "video"]
    assert sorted(video_keys) == sorted(f"observation.images.{c}" for c in CAMERAS)
    for key in video_keys:
        entry = features[key]
        assert entry["shape"] == [HEIGHT, WIDTH, 3]
        assert entry["names"] == ["height", "width", "channel"]
        assert entry["info"] == {
            "video.height": HEIGHT,
            "video.width": WIDTH,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.fps": FPS,
            "video.channels": 3,
            "has_audio": False,
            "is_depth_map": False,
        }
    assert "observation.activation" not in features  # width 0
    assert features["observation.canonical"]["names"] == list(CANONICAL_CHANNELS)
    assert features["observation.contact_summary"]["names"] == list(CONTACT_SUMMARY_COLUMNS)

    # data parquet: every non-video feature, one row group per episode, global index
    data_file = read_parquet(out / "data" / "chunk-000" / "file-000.parquet")
    assert data_file.num_row_groups == len(parts)
    table = data_file.read()
    assert set(table.column_names) == {k for k, v in features.items() if v["dtype"] != "video"}
    assert "data/chunk_index" not in table.column_names
    np.testing.assert_array_equal(table.column("index"), np.arange(total))
    offset = 0
    for episode_index, (episode, steps, _) in enumerate(parts):
        group = data_file.read_row_group(episode_index)
        n = lengths[episode_index]
        assert group.num_rows == n
        np.testing.assert_array_equal(group.column("episode_index"), np.full(n, episode_index))
        np.testing.assert_array_equal(group.column("frame_index"), np.arange(n))
        np.testing.assert_array_equal(group.column("task_index"), np.zeros(n))
        stamps = group.column("timestamp").to_numpy()
        np.testing.assert_array_equal(stamps, (np.arange(n) / FPS).astype(np.float32))
        sim_time = group.column("observation.sim_time_sec").to_numpy()
        assert sim_time.dtype == np.float64
        np.testing.assert_array_equal(sim_time, episode.arrays.time[steps])
        for key, source in SOURCE_OF.items():
            np.testing.assert_array_equal(
                matrix(group, key), getattr(episode.arrays, source)[steps]
            )
            assert features[key]["shape"] == [getattr(episode.arrays, source).shape[1]]
            assert features[key]["dtype"] == "float32"
        offset += n
    assert offset == total

    # meta/episodes
    meta = read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").read()
    rows = meta.to_pylist()
    starts = np.cumsum([0, *lengths])
    for i, row in enumerate(rows):
        assert row["episode_index"] == i and row["length"] == lengths[i]
        assert row["tasks"] == ["pick and place"]
        assert (row["dataset_from_index"], row["dataset_to_index"]) == (starts[i], starts[i + 1])
        assert (row["data/chunk_index"], row["data/file_index"]) == (0, 0)
        assert (row["meta/episodes/chunk_index"], row["meta/episodes/file_index"]) == (0, 0)
        for key in video_keys:
            assert (row[f"videos/{key}/chunk_index"], row[f"videos/{key}/file_index"]) == (0, i)
            assert row[f"videos/{key}/from_timestamp"] == 0.0
            assert row[f"videos/{key}/to_timestamp"] == pytest.approx(lengths[i] / FPS)
            path = out / "videos" / key / "chunk-000" / f"file-{i:03d}.mp4"
            camera = key.rsplit(".", 1)[-1]
            if handling == "copied":
                source = out.parent / "lake" / "episodes" / parts[i][0].episode_id
                assert path.read_bytes() == (source / f"{camera}.mp4").read_bytes()
            check_frame_levels(path, parts[i][2], CAMERAS.index(camera))
            mean = np.array(row[f"stats/{key}/mean"])
            assert mean.shape == (3, 1, 1) and np.all((mean >= 0.0) & (mean <= 1.0))
            level = np.mean([frame_level(k, CAMERAS.index(camera)) for k in parts[i][2]]) / 255.0
            assert np.max(np.abs(mean - level)) < 0.02
            assert row[f"stats/{key}/count"] == [lengths[i]]
        canonical = parts[i][0].arrays.canonical[parts[i][1]].astype(np.float64)
        np.testing.assert_allclose(
            row["stats/observation.canonical/mean"], canonical.mean(axis=0), atol=1e-12
        )
        np.testing.assert_allclose(
            row["stats/observation.canonical/std"], canonical.std(axis=0), atol=1e-12
        )

    # meta/stats.json: dataset statistics over all rows
    stats = json.loads((out / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert set(stats) == set(features)
    qpos = np.concatenate([e.arrays.qpos[s] for e, s, _ in parts]).astype(np.float64)
    state = stats["observation.state"]
    assert set(state) == {"min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"}
    np.testing.assert_allclose(state["min"], qpos.min(axis=0))
    np.testing.assert_allclose(state["max"], qpos.max(axis=0))
    np.testing.assert_allclose(state["q50"], np.quantile(qpos, 0.5, axis=0))
    assert state["count"] == [total] and stats["timestamp"]["count"] == [total]
    image = stats[video_keys[0]]
    for stat in ("min", "max", "mean", "std", "q01", "q99"):
        assert np.array(image[stat]).shape == (3, 1, 1)
    assert np.all(np.array(image["min"]) <= np.array(image["q50"]))
    assert np.all(np.array(image["q50"]) <= np.array(image["max"]))

    # meta/tasks.parquet: task_index = row position, index named ``task``
    tasks = read_parquet(out / "meta" / "tasks.parquet").read()
    assert tasks.column_names == ["task_index", "task"]
    assert tasks.to_pylist() == [{"task_index": 0, "task": "pick and place"}]
    assert json.loads(tasks.schema.metadata[b"pandas"])["index_columns"] == ["task"]
    return info


def test_lerobot_whole_episodes_follow_the_reference(tmp_path: Path) -> None:
    root = tmp_path / "lake"
    a = plant_episode(root, 0, steps=1500)
    b = plant_episode(root, 1, steps=1000)
    result = exporter(tmp_path).export(
        ExportRequest(ExportFormat.lerobot_v3, episode_ids=(a.episode_id, b.episode_id))
    )
    out = extract_result(tmp_path, result.export_id)
    parts = [(e, e.frame_steps, list(range(e.frame_steps.shape[0]))) for e in (a, b)]
    check_lerobot(out, parts, "copied")
    manifest = manifest_of(out)
    assert manifest["format_schema"] == "lerobot-v3.0-style"
    assert manifest["codebase_version"] == "v3.0"
    assert manifest["lerobot_compatibility"] == "not verified"
    assert result.n_frames == sum(e.frame_steps.shape[0] for e in (a, b))
    assert_no_host_path(tmp_path, (out / "meta" / "info.json").read_text(encoding="utf-8"))


def test_lerobot_segments_are_episodes_of_their_window(tmp_path: Path) -> None:
    root = tmp_path / "lake"
    a = plant_episode(root, 0, steps=1500, segments=((1, 0.5), (2, 0.8)))
    ids = (segment_id(0, 2), segment_id(0, 1))  # request order is the episode order
    result = exporter(tmp_path).export(ExportRequest(ExportFormat.lerobot_v3, segment_ids=ids))
    assert (result.n_items, result.n_episodes) == (2, 1)
    out = extract_result(tmp_path, result.export_id)
    parts: list[tuple[Episode, NDArray[np.int64], list[int]]] = []
    for window in ((0.8, 2.8), (0.5, 2.5)):
        mask = window_mask(a.frame_times, window)
        parts.append((a, a.frame_steps[mask], np.flatnonzero(mask).tolist()))
    check_lerobot(out, parts, "re-encoded")
    assert manifest_of(out)["items"][0]["videos"] == dict.fromkeys(CAMERAS, "re-encoded")


def test_lerobot_without_video_uses_the_same_frame_grid(
    tmp_path: Path, lake: tuple[Episode, Episode]
) -> None:
    rendered, bare = lake
    result = exporter(tmp_path).export(
        ExportRequest(ExportFormat.lerobot_v3, episode_ids=(rendered.episode_id, bare.episode_id))
    )
    # only cameras every item has: here none, and the manifest says so
    assert result.cameras == ()
    assert any("not present in every item" in note for note in result.notes)
    out = extract_result(tmp_path, result.export_id)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info["video_path"] is None
    assert not [v for v in info["features"].values() if v["dtype"] == "video"]
    assert not (out / "videos").exists()
    table = read_parquet(out / "data" / "chunk-000" / "file-000.parquet").read()
    sim_time = table.column("observation.sim_time_sec").to_numpy()
    n = rendered.frame_steps.shape[0]
    np.testing.assert_array_equal(sim_time[:n], rendered.frame_times)
    expected = bare.arrays.time[: bare.arrays.n_steps]
    assert np.isin(sim_time[n:], expected).all()
    grid = np.arange(sim_time.shape[0] - n, dtype=np.float64) / FPS
    assert np.max(np.abs(sim_time[n:] - grid)) <= 0.001 + 1e-12


def test_tasks_parquet_reads_back_with_the_task_index_in_pandas(tmp_path: Path) -> None:
    pytest.importorskip("pandas")
    episode = plant_episode(tmp_path / "lake", 0, steps=600, cameras=())
    result = exporter(tmp_path).export(
        ExportRequest(ExportFormat.lerobot_v3, episode_ids=(episode.episode_id,))
    )
    out = extract_result(tmp_path, result.export_id)
    frame = read_parquet(out / "meta" / "tasks.parquet").read().to_pandas()
    assert frame.index.name == "task"
    assert list(frame.index) == ["pick and place"] and list(frame["task_index"]) == [0]


def test_lerobot_data_files_rotate_at_the_size_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "lake"
    episodes = [plant_episode(root, n, steps=600, cameras=(), segments=()) for n in range(3)]
    monkeypatch.setattr(export_lerobot, "DATA_FILES_SIZE_MB", 0)  # one episode per file
    result = exporter(tmp_path).export(
        ExportRequest(ExportFormat.lerobot_v3, episode_ids=tuple(e.episode_id for e in episodes))
    )
    out = extract_result(tmp_path, result.export_id)
    files = sorted(p.name for p in (out / "data" / "chunk-000").iterdir())
    assert files == ["file-000.parquet", "file-001.parquet", "file-002.parquet"]
    meta = read_parquet(out / "meta" / "episodes" / "chunk-000" / "file-000.parquet").read()
    assert meta.column("data/file_index").to_pylist() == [0, 1, 2]
    assert export_lerobot.chunk_and_file(1002) == (1, 2)
