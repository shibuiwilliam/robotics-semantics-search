"""Export refusals, caps, all-or-nothing publication, path safety and the configuration."""

from __future__ import annotations

import errno
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.schemas import uri_from_local_path
from robosearch.storage import export as export_module
from robosearch.storage import zarr_store
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.export import (
    DatasetExporter,
    ExportConfigError,
    ExportError,
    ExportErrorKind,
    ExportFormat,
    ExportRequest,
    load_export_config,
)
from robosearch.storage.export_metadata import episode_metadata
from robosearch.storage.export_source import time_grid_steps
from tests.integration.contract_support import episode_id_of
from tests.unit.storage.export_support import (
    CAMERAS,
    episode_record,
    export_config,
    exporter,
    extract_result,
    lake_paths,
    plant_episode,
    read_parquet,
    segment_id,
    write_video,
)
from tests.unit.storage.test_zarr_store import make_arrays

pytestmark = pytest.mark.unit

ALL = tuple(ExportFormat)


def refused(made: DatasetExporter, request: ExportRequest) -> ExportError:
    with pytest.raises(ExportError) as caught:
        made.export(request)
    return caught.value


def episodes(*numbers: int, fmt: ExportFormat = ExportFormat.parquet) -> ExportRequest:
    return ExportRequest(fmt, episode_ids=tuple(episode_id_of(n) for n in numbers))


def assert_nothing_published(tmp_path: Path) -> None:
    root = tmp_path / "exports"
    assert not root.exists() or list(root.iterdir()) == []


@pytest.fixture
def lake(tmp_path: Path) -> Path:
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=1500)
    plant_episode(root, 1, steps=1000, cameras=("wrist_cam",), segments=((2, 0.5),))
    return root


# ------------------------------------------------------------------------------- requests
@pytest.mark.parametrize(
    ("episode_ids", "segment_ids", "code"),
    [
        ((), (), "invalid_selection"),
        ((episode_id_of(0),), (segment_id(0, 1),), "invalid_selection"),
        ((episode_id_of(0), episode_id_of(0)), (), "duplicate_ids"),
        (("../../etc",), (), "invalid_episode_id"),
    ],
)
def test_invalid_requests_are_refused(
    episode_ids: tuple[str, ...], segment_ids: tuple[str, ...], code: str
) -> None:
    with pytest.raises(ExportError) as caught:
        ExportRequest(ExportFormat.parquet, episode_ids=episode_ids, segment_ids=segment_ids)
    assert caught.value.kind is ExportErrorKind.invalid and caught.value.code == code


@pytest.mark.parametrize(
    ("request_", "code"),
    [
        (episodes(7), "episode_not_found"),
        (ExportRequest(ExportFormat.parquet, segment_ids=("nonsense",)), "segment_not_found"),
        (
            ExportRequest(ExportFormat.parquet, segment_ids=("../../x:sliding_2s:0001",)),
            "segment_not_found",
        ),
        (
            ExportRequest(ExportFormat.parquet, segment_ids=(segment_id(0, 9),)),
            "segment_not_found",
        ),
        (
            ExportRequest(ExportFormat.parquet, segment_ids=(segment_id(7, 1),)),
            "segment_not_found",
        ),
    ],
)
def test_unknown_ids_are_not_found(
    tmp_path: Path, lake: Path, request_: ExportRequest, code: str
) -> None:
    error = refused(exporter(tmp_path), request_)
    assert (error.kind, error.code) == (ExportErrorKind.not_found, code)
    assert str(tmp_path) not in str(error)
    assert_nothing_published(tmp_path)


def test_an_episode_without_a_catalog_row_is_not_found(tmp_path: Path, lake: Path) -> None:
    (lake / "catalog" / "episodes.parquet").unlink()
    assert refused(exporter(tmp_path), episodes(0)).code == "episode_not_found"


def test_the_index_view_of_a_segment_must_match_the_lake(tmp_path: Path, lake: Path) -> None:
    made = exporter(tmp_path)
    ids = (segment_id(0, 1),)
    same = {ids[0]: (episode_id_of(0), 0.5, 2.5)}
    made.export(ExportRequest(ExportFormat.parquet, segment_ids=ids, expected_segments=same))
    for moved in ((episode_id_of(0), 1.0, 3.0), (episode_id_of(1), 0.5, 2.5)):
        error = refused(
            made,
            ExportRequest(ExportFormat.parquet, segment_ids=ids, expected_segments={ids[0]: moved}),
        )
        assert (error.kind, error.code) == (ExportErrorKind.conflict, "segment_stale")


# ------------------------------------------------------------------------------- caps
@pytest.mark.parametrize(
    ("limits", "cap"),
    [
        ({"max_items": 1}, "max_items"),
        ({"max_episodes": 1}, "max_episodes"),
        ({"max_steps": 2499}, "max_steps"),
        ({"max_frames": 149}, "max_frames"),
        ({"max_bytes": 10_000}, "max_bytes"),
    ],
)
@pytest.mark.parametrize("fmt", ALL)
def test_selection_caps_refuse_before_anything_is_written(
    tmp_path: Path, lake: Path, limits: dict[str, int], cap: str, fmt: ExportFormat
) -> None:
    made = exporter(tmp_path, config=export_config(**limits))
    error = refused(made, episodes(0, 1, fmt=fmt))
    assert (error.kind, error.code) == (ExportErrorKind.too_large, "export_too_large")
    assert cap in error.detail
    assert_nothing_published(tmp_path)


def test_the_caps_are_inclusive(tmp_path: Path, lake: Path) -> None:
    probe = exporter(tmp_path).export(episodes(0, 1))
    exact = export_config(
        max_items=2, max_episodes=2, max_steps=probe.n_steps, max_frames=probe.n_frames
    )
    exporter(tmp_path, config=exact).export(episodes(0, 1))


def test_the_written_size_is_capped_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lake: Path
) -> None:
    """The estimate passes (monkeypatched away) and the files themselves exceed the cap."""
    from robosearch.storage import export_source

    def nothing(*args: object) -> int:
        return 0

    monkeypatch.setattr(export_source, "_estimated_bytes", nothing)
    made = exporter(tmp_path, config=export_config(max_bytes=20_000))
    for fmt in ALL:
        assert refused(made, episodes(0, fmt=fmt)).code == "export_too_large"
    assert_nothing_published(tmp_path)


def test_the_storage_cap_counts_everything_kept_and_deletes_nothing(
    tmp_path: Path, lake: Path
) -> None:
    first = exporter(tmp_path).export(episodes(0))
    size = first.archive_bytes
    # room for no further archive of this size
    tight = export_config(max_bytes=size + 100_000, max_stored_bytes=size + 100_000)
    error = refused(exporter(tmp_path, config=tight), episodes(0))
    assert (error.kind, error.code) == (ExportErrorKind.storage_full, "export_storage_full")
    assert [p.name for p in (tmp_path / "exports").iterdir()] == [f"{first.export_id}.zip"]
    # already at the cap: refused before planning (an unknown episode is not even looked up)
    (tmp_path / "exports" / "other.bin").write_bytes(b"x" * 200_000)
    assert refused(exporter(tmp_path, config=tight), episodes(7)).code == "export_storage_full"
    assert (tmp_path / "exports" / f"{first.export_id}.zip").is_file()


# ------------------------------------------------------------------------------- bad data
def test_a_writer_failure_publishes_nothing(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> Any:
        raise OSError(errno.EIO, "Input/output error", str(tmp_path / "exports" / "secret"))

    monkeypatch.setattr(export_module, "write_parquet_dataset", broken)
    made = exporter(tmp_path)
    error = refused(made, episodes(0))
    assert (error.kind, error.code) == (ExportErrorKind.source, "export_failed")
    assert str(tmp_path) not in str(error)
    assert list((tmp_path / "exports").iterdir()) == []
    monkeypatch.undo()
    made.export(episodes(0))  # the lock was released


def test_a_second_export_while_one_runs_is_busy(
    tmp_path: Path, lake: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = threading.Event(), threading.Event()
    real = export_module.write_parquet_dataset

    def slow(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(export_module, "write_parquet_dataset", slow)
    made = exporter(tmp_path)
    done: list[str] = []
    thread = threading.Thread(target=lambda: done.append(made.export(episodes(0)).export_id))
    thread.start()
    try:
        assert entered.wait(30)
        error = refused(made, episodes(0))
        assert (error.kind, error.code) == (ExportErrorKind.busy, "export_busy")
    finally:
        release.set()
        thread.join(60)
    assert len(done) == 1 and made.archive(done[0]) is not None


def test_a_diverged_rollout_is_not_exported_as_training_data(tmp_path: Path) -> None:
    arrays = make_arrays(600)
    arrays.qpos[100:] = np.nan
    plant_episode(tmp_path / "lake", 0, arrays=arrays, cameras=(), segments=())
    made = exporter(tmp_path)
    error = refused(made, episodes(0, fmt=ExportFormat.lerobot_v3))
    assert (error.kind, error.code) == (ExportErrorKind.unprocessable, "non_finite_data")
    assert_nothing_published(tmp_path)
    made.export(episodes(0, fmt=ExportFormat.parquet))  # inspection formats keep it


@pytest.mark.parametrize(
    ("other", "word"),
    [({"robot": "universal_robots_ur5e"}, "one robot"), ({"nq": 7}, "shapes")],
)
def test_one_lerobot_dataset_holds_one_embodiment(
    tmp_path: Path, other: dict[str, Any], word: str
) -> None:
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=600, cameras=(), segments=())
    plant_episode(root, 1, steps=600, cameras=(), segments=(), **other)
    made = exporter(tmp_path)
    error = refused(made, episodes(0, 1, fmt=ExportFormat.lerobot_v3))
    assert (error.kind, error.code) == (ExportErrorKind.unprocessable, "incompatible_episodes")
    assert word in error.detail
    made.export(episodes(0, 1, fmt=ExportFormat.parquet))
    made.export(episodes(0, 1, fmt=ExportFormat.hdf5))


def test_lerobot_keeps_only_the_cameras_every_item_has(tmp_path: Path, lake: Path) -> None:
    result = exporter(tmp_path).export(episodes(0, 1, fmt=ExportFormat.lerobot_v3))
    assert result.cameras == ("wrist_cam",)
    assert any("third_person_cam" in note for note in result.notes)
    out = extract_result(tmp_path, result.export_id)
    info = json.loads((out / "meta" / "info.json").read_text(encoding="utf-8"))
    assert "observation.images.wrist_cam" in info["features"]
    assert "observation.images.third_person_cam" not in info["features"]


def test_an_empty_window_is_refused(tmp_path: Path) -> None:
    plant_episode(tmp_path / "lake", 0, steps=200, segments=((1, 5.0),))
    error = refused(
        exporter(tmp_path),
        ExportRequest(ExportFormat.parquet, segment_ids=(segment_id(0, 1),)),
    )
    assert error.code == "empty_window"


@pytest.mark.parametrize("fmt", ALL)
def test_a_window_shorter_than_one_50hz_block_is_exported(
    tmp_path: Path, fmt: ExportFormat
) -> None:
    """One frame, three 500 Hz steps and no 50 Hz sample: ``[0.066, 0.072)``."""
    root = tmp_path / "lake"
    plant_episode(root, 0, steps=600, segments=((1, 0.0),))
    store = AnnotationStore(lake_paths(root))
    record = store.read(episode_id_of(0))
    assert record is not None
    short = record.segments[0].model_copy(update={"start_sec": 0.065, "end_sec": 0.071})
    store.write(record.model_copy(update={"segments": (short,)}))
    result = exporter(tmp_path).export(ExportRequest(fmt, segment_ids=(short.segment_id,)))
    assert (result.n_steps, result.n_frames) == (3, 1)
    assert result.cameras == tuple(sorted(CAMERAS))


def test_a_video_shorter_than_its_timestamps_is_refused(tmp_path: Path, lake: Path) -> None:
    video = lake / "episodes" / episode_id_of(0) / "wrist_cam.mp4"
    write_video(video, 40, 0)  # 90 timestamps, 40 frames
    for fmt in ALL:
        error = refused(exporter(tmp_path), episodes(0, fmt=fmt))
        assert (error.kind, error.code) == (ExportErrorKind.source, "video_frame_mismatch")
        assert str(tmp_path) not in str(error)
    assert list((tmp_path / "exports").iterdir()) == []


def test_a_corrupt_video_is_a_source_error_without_a_path(tmp_path: Path, lake: Path) -> None:
    (lake / "episodes" / episode_id_of(0) / "wrist_cam.mp4").write_bytes(b"not a video" * 100)
    error = refused(exporter(tmp_path), episodes(0))
    assert error.kind is ExportErrorKind.source and str(tmp_path) not in str(error)


def test_frame_timestamps_of_another_rate_are_refused(tmp_path: Path, lake: Path) -> None:
    uri = lake_paths(lake).telemetry_zarr(episode_id_of(0))
    with zarr_store.open_telemetry(uri) as reader:
        time = reader.time.copy()
    for camera in CAMERAS:
        zarr_store.write_frame_timestamps(uri, camera, time[::25].copy())  # 20 fps
    error = refused(exporter(tmp_path), episodes(0))
    assert (error.kind, error.code) == (ExportErrorKind.unprocessable, "fps_mismatch")


def test_cameras_with_different_timestamps_are_refused(tmp_path: Path, lake: Path) -> None:
    uri = lake_paths(lake).telemetry_zarr(episode_id_of(0))
    with zarr_store.open_telemetry(uri) as reader:
        stamps = reader.read_frame_timestamps("wrist_cam")
    zarr_store.write_frame_timestamps(uri, "wrist_cam", stamps[:-1].copy())
    assert refused(exporter(tmp_path), episodes(0)).code == "inconsistent_cameras"


def test_an_incomplete_video_is_omitted_with_a_note(tmp_path: Path, lake: Path) -> None:
    (lake / "episodes" / episode_id_of(0) / "wrist_cam.mp4").unlink()
    result = exporter(tmp_path).export(episodes(0))
    assert result.cameras == ("third_person_cam",)
    assert any("wrist_cam" in note for note in result.notes)


# ------------------------------------------------------------------------------- paths
def test_a_second_lake_root_is_read(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    plant_episode(shared, 3, steps=400, cameras=(), segments=((1, 0.0),))
    (tmp_path / "lake" / "episodes").mkdir(parents=True)
    made = exporter(tmp_path, tmp_path / "lake", shared)
    made.export(episodes(3))
    made.export(ExportRequest(ExportFormat.hdf5, segment_ids=(segment_id(3, 1),)))


@pytest.mark.parametrize("target", ["episode", "video", "annotation"])
def test_links_that_leave_the_lake_are_treated_as_missing(
    tmp_path: Path, lake: Path, target: str
) -> None:
    directory = lake / "episodes" / episode_id_of(0)
    outside = tmp_path / "outside"
    if target == "episode":
        shutil.move(directory, outside)
        directory.symlink_to(outside, target_is_directory=True)
        assert refused(exporter(tmp_path), episodes(0)).code == "episode_not_found"
        return
    outside.mkdir()
    name = "wrist_cam.mp4" if target == "video" else "annotation.json"
    shutil.move(directory / name, outside / name)
    (directory / name).symlink_to(outside / name)
    if target == "video":
        assert exporter(tmp_path).export(episodes(0)).cameras == ("third_person_cam",)
    else:
        request = ExportRequest(ExportFormat.parquet, segment_ids=(segment_id(0, 1),))
        assert refused(exporter(tmp_path), request).code == "segment_not_found"


def test_archive_only_answers_published_ids_inside_the_export_root(
    tmp_path: Path, lake: Path
) -> None:
    made = exporter(tmp_path)
    assert made.archive("0" * 32) is None  # no export directory yet
    result = made.export(episodes(0))
    found = made.archive(result.export_id)
    assert found is not None and found[1] == result.archive_bytes
    secret = tmp_path / "secret.zip"
    secret.write_bytes(b"secret")
    (tmp_path / "exports" / ("f" * 32 + ".zip")).symlink_to(secret)
    for bad in ("f" * 32, "0" * 32, "../secret", result.export_id.upper(), result.export_id + "a"):
        assert made.archive(bad) is None, bad


def test_the_lake_is_not_modified(tmp_path: Path, lake: Path) -> None:
    def snapshot() -> dict[str, bytes]:
        return {
            p.relative_to(lake).as_posix(): p.read_bytes()
            for p in lake.rglob("*")
            if p.is_file() and not p.name.endswith(".lock")
        }

    before = snapshot()
    made = exporter(tmp_path)
    for fmt in ALL:
        made.export(
            ExportRequest(fmt, segment_ids=(segment_id(0, 1),)),
        )
    assert snapshot() == before


def test_non_file_roots_are_refused(tmp_path: Path) -> None:
    from robosearch.storage.uri import StorageError

    with pytest.raises(StorageError):
        DatasetExporter(
            ["s3://bucket/lake"],
            uri_from_local_path(tmp_path),
            export_config(),
            cameras=CAMERAS,
        )


# ------------------------------------------------------------------------------- helpers
def test_path_like_controller_params_are_redacted() -> None:
    record = episode_record(episode_id_of(0), steps=10, rendered=False)
    nested = record.model_copy(
        update={
            "controller_params": {
                "a": ["~/x/y", "s3://b/k", "see /opt/models/a.pt", "C:\\models"],
                "b": {"c": "key=/var/lib/x", "d": "1/2 ratio", "e": "pick_place"},
            }
        }
    )
    params = json.loads(str(episode_metadata(nested)["controller_params_json"]))
    assert params["a"] == ["<redacted>"] * 4
    assert params["b"] == {"c": "<redacted>", "d": "1/2 ratio", "e": "pick_place"}


def test_the_time_grid_matches_the_pass2_frame_plan() -> None:
    from robosearch.sim._pass2.frames import plan_frames

    rng = np.random.default_rng(0)
    for steps in (1, 7, 500, 2501):
        time = np.arange(steps, dtype=np.float64) * 0.002
        np.testing.assert_array_equal(
            time_grid_steps(time, 30.0, 0.002), plan_frames(time, 30.0, 0.002).step_index
        )
    jittered = np.cumsum(np.full(900, 0.002) + rng.uniform(-1e-9, 1e-9, 900)) - 0.002
    np.testing.assert_array_equal(
        time_grid_steps(jittered, 30.0, 0.002), plan_frames(jittered, 30.0, 0.002).step_index
    )


def test_the_repository_configuration_is_valid_and_bad_files_are_refused(tmp_path: Path) -> None:
    config = load_export_config()
    assert config.directory == "exports" and config.fps == 30
    assert config.limits.max_bytes <= config.limits.max_stored_bytes
    good = (Path(__file__).resolve().parents[3] / "configs" / "api" / "export.yaml").read_text(
        encoding="utf-8"
    )
    bad_files = {
        "missing": None,
        "unknown_key": good + "surprise: 1\n",
        "escaping_directory": good.replace("directory: exports", "directory: ../elsewhere"),
        "zero_cap": good.replace("max_items: 100", "max_items: 0"),
        "inconsistent": good.replace("max_stored_bytes: 5368709120", "max_stored_bytes: 1"),
        "not_yaml": "version: [",
    }
    for name, text in bad_files.items():
        path = tmp_path / f"{name}.yaml"
        if text is not None:
            path.write_text(text, encoding="utf-8")
        with pytest.raises(ExportConfigError) as caught:
            load_export_config(path)
        assert str(tmp_path) not in str(caught.value), name


def test_parquet_items_table_reads_with_nullable_columns(tmp_path: Path, lake: Path) -> None:
    """All-null columns keep their type (a whole-episode export has no segment fields)."""
    result = exporter(tmp_path).export(episodes(0))
    out = extract_result(tmp_path, result.export_id)
    schema = read_parquet(out / "episodes.parquet").schema_arrow
    assert str(schema.field("segment_id").type) == "string"
    assert str(schema.field("window_start_sec").type) == "double"
    assert str(schema.field("auto_caption_en").type) == "string"
