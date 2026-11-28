"""``LakePaths``: lake layout as validated ``StorageURI`` values."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path, validate_storage_uri
from robosearch.settings import Settings
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists
from tests.fixture_support import materialize_fixture_lake

pytestmark = pytest.mark.unit

EPISODE_A = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"


def _lake(tmp_path: Path, name: str = "lake") -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / name))


def test_every_method_returns_valid_uri_under_root(tmp_path: Path) -> None:
    lp = _lake(tmp_path)
    root = lp.root
    outputs = {
        "episodes_root": (lp.episodes_root(), "/episodes"),
        "catalog_root": (lp.catalog_root(), "/catalog"),
        "episode_dir": (lp.episode_dir(EPISODE_A), f"/episodes/{EPISODE_A}"),
        "telemetry": (lp.telemetry_zarr(EPISODE_A), f"/episodes/{EPISODE_A}/telemetry.zarr"),
        "ground_truth": (lp.ground_truth(EPISODE_A), f"/episodes/{EPISODE_A}/ground_truth.json"),
        "mjcf": (lp.mjcf(EPISODE_A), f"/episodes/{EPISODE_A}/model.xml"),
        "rgb": (lp.video(EPISODE_A, "wrist_cam", "rgb"), f"/episodes/{EPISODE_A}/wrist_cam.mp4"),
        "depth": (
            lp.video(EPISODE_A, "wrist_cam", "depth"),
            f"/episodes/{EPISODE_A}/wrist_cam_depth.zarr",
        ),
        "seg": (
            lp.video(EPISODE_A, "third_person_cam", "seg"),
            f"/episodes/{EPISODE_A}/third_person_cam_seg.zarr",
        ),
        "catalog_episodes": (lp.catalog_episodes(), "/catalog/episodes.parquet"),
        "catalog_segments": (lp.catalog_segments(), "/catalog/segments.parquet"),
    }
    for name, (uri, suffix) in outputs.items():
        assert validate_storage_uri(uri) == uri, name
        assert uri == root + suffix, name


def test_video_kind_defaults_to_rgb(tmp_path: Path) -> None:
    lp = _lake(tmp_path)
    assert lp.video(EPISODE_A, "wrist_cam") == lp.video(EPISODE_A, "wrist_cam", "rgb")


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "../x",
        "01JDK3M9Q2R7T5V8X1ZB4C6D0",  # 25 chars
        "01JDK3M9Q2R7T5V8X1ZB4C6D0AA",  # 27 chars
        "01jdk3m9q2r7t5v8x1zb4c6d0a",  # lower case
        "81JDK3M9Q2R7T5V8X1ZB4C6D0A",  # first char > 7
        "01JDK3M9Q2R7T5V8X1ZB4C6DIL",  # I/L not in Crockford
        "01JDK3M9Q2R7T5V8X1ZB4C6D0A/..",
        "01JDK3M9Q2R7T5V8X1ZB4C6D0A\n",
        "01JDK3M9Q2R7T5V8X1ZB4C6D0%41",
    ],
)
def test_episode_id_must_be_ulid(tmp_path: Path, bad: str) -> None:
    lp = _lake(tmp_path)
    for call in (
        lambda: lp.episode_dir(bad),
        lambda: lp.telemetry_zarr(bad),
        lambda: lp.ground_truth(bad),
        lambda: lp.mjcf(bad),
        lambda: lp.video(bad, "wrist_cam", "rgb"),
    ):
        with pytest.raises(ValueError, match="ULID"):
            call()


@pytest.mark.parametrize(
    "camera", ["", "..", "a/b", "Wrist", "wrist cam", "wrist.cam", "1cam", "cam\n", "c" * 65]
)
def test_camera_validation(tmp_path: Path, camera: str) -> None:
    with pytest.raises(ValueError, match="camera"):
        _lake(tmp_path).video(EPISODE_A, camera, "rgb")


def test_video_kind_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="kind"):
        _lake(tmp_path).video(EPISODE_A, "wrist_cam", "thermal")  # pyright: ignore[reportArgumentType]


def test_root_with_space_and_unicode(tmp_path: Path) -> None:
    lp = _lake(tmp_path, "my lake é#1")
    assert " " not in lp.root
    uri = lp.telemetry_zarr(EPISODE_A)
    assert local_path_from_uri(uri) == (
        tmp_path / "my lake é#1" / "episodes" / EPISODE_A / "telemetry.zarr"
    )


def test_invalid_root_rejected() -> None:
    with pytest.raises(ValueError, match="scheme"):
        LakePaths(root="/not/a/uri")


def test_from_settings(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data dir")
    lp = LakePaths.from_settings(settings)
    assert local_path_from_uri(lp.root) == settings.lake_dir
    assert local_path_from_uri(lp.episodes_root()) == settings.episodes_dir
    assert local_path_from_uri(lp.catalog_root()) == settings.catalog_dir


def test_lake_paths_is_frozen(tmp_path: Path) -> None:
    lp = _lake(tmp_path)
    with pytest.raises(ValueError, match="frozen"):
        lp.root = "file:///elsewhere"  # pyright: ignore[reportAttributeAccessIssue]


def test_fixture_lake_telemetry_resolves(tmp_path: Path) -> None:
    lake = materialize_fixture_lake(tmp_path / "fx lake")
    lp = LakePaths(root=uri_from_local_path(lake))
    zarr_uri = lp.telemetry_zarr(EPISODE_A)
    assert local_path_from_uri(zarr_uri).is_dir()
    assert exists(zarr_uri)
    assert exists(lp.ground_truth(EPISODE_A))
    # The fixtures ship JSON catalogs; the lake layout names the Parquet siblings.
    assert exists(lp.catalog_root())
    assert (lake / "catalog" / "episodes.json").is_file()
    assert lp.catalog_episodes().endswith("/catalog/episodes.parquet")
