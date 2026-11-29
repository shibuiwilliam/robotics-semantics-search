"""Builders of the export tests (no tests here): a tmp lake with telemetry, H.264 videos, frame
timestamps, catalog rows and annotation records, written through the production writers."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr.labeler import load_tier1_config
from robosearch.schemas import (
    SCHEMA_VERSION,
    CtrlMode,
    EpisodeRecord,
    FailureMode,
    uri_from_local_path,
)
from robosearch.storage import zarr_store as zs
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.export import DatasetExporter, ExportConfig, ExportLimits
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoWriter
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.storage.test_zarr_store import make_arrays

CAMERAS: Final[tuple[str, ...]] = ("wrist_cam", "third_person_cam")
FPS: Final[int] = 30
WIDTH: Final[int] = 64
HEIGHT: Final[int] = 48
SECRET_DIR: Final[str] = "/Users/somebody/private-models"
"""An absolute path planted in the catalog rows: it must never appear in an export."""
STABILITY_FLOOR: Final[float] = (
    load_tier1_config().rules.training_data_mining.corrupt_stability_below
)
"""The corrupted-rollout floor of the repository's ``labels.yaml`` (ADR-0009 D3: never copied)."""


@dataclass(frozen=True)
class Episode:
    episode_id: str
    arrays: zs.EpisodeArrays
    frame_steps: NDArray[np.int64]  # stored step of each video frame (empty when not rendered)
    cameras: tuple[str, ...]

    @property
    def frame_times(self) -> NDArray[np.float64]:
        return self.arrays.time[self.frame_steps]


def lake_paths(root: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(root))


def segment_id(episode: int, n: int) -> str:
    return f"{episode_id_of(episode)}:sliding_2s:{n:04d}"


def nearest_steps(time: NDArray[np.float64], fps: int = FPS) -> NDArray[np.int64]:
    """Brute force: the stored step nearest to ``k / fps`` while it is within half a step."""
    steps: list[int] = []
    k = 0
    while True:
        error = np.abs(time - k / fps)
        best = int(np.argmin(error))
        if error[best] > 0.001 + 1e-12:
            return np.array(steps, dtype=np.int64)
        steps.append(best)
        k += 1


def frame_level(k: int, camera_index: int) -> int:
    """The grey level of frame ``k``: distinct for neighbouring frames, so order is testable."""
    return 30 + (k % 20) * 10 + camera_index * 5


def write_video(path: Path, frames: int, camera_index: int) -> None:
    with VideoWriter(uri_from_local_path(path), WIDTH, HEIGHT, float(FPS)) as writer:
        for k in range(frames):
            writer.write(np.full((HEIGHT, WIDTH, 3), frame_level(k, camera_index), dtype=np.uint8))


def episode_record(
    episode_id: str, *, steps: int, rendered: bool, robot: str = "franka_emika_panda"
) -> EpisodeRecord:
    return EpisodeRecord(
        episode_id=episode_id,
        run_id="export-test-run",
        mjcf_sha256="a" * 64,
        asset_manifest_sha256="b" * 64,
        menagerie_commit="c" * 40,
        mjcf_uri=f"file://{SECRET_DIR}/model.xml",
        mujoco_version="3.2.7",
        platform="darwin-arm64",
        random_seed=7,
        controller_id="diffik_pick_place_v1",
        controller_params={"kp": 120.5, "policy": f"{SECRET_DIR}/policy.pt", "name": "nominal"},
        policy_checkpoint_uri=f"file://{SECRET_DIR}/ckpt",
        robot_model=robot,
        task_type="pick_and_place",
        object_mass_kg=0.8,
        surface_friction=0.45,
        gravity_mps2=9.81,
        ctrl_mode=CtrlMode.position,
        lighting_preset="default",
        disturbance_force_n=0.0,
        duration_sec=steps * 0.002,
        task_success=True,
        failure_mode=FailureMode.none,
        total_energy_j=12.0,
        physics_stability_score=0.99,
        rendered=rendered,
    )


def plant_episode(
    root: Path,
    n: int,
    *,
    steps: int = 1500,
    cameras: Sequence[str] = CAMERAS,
    segments: Sequence[tuple[int, float]] = ((1, 0.5),),
    robot: str = "franka_emika_panda",
    nq: int = 9,
    mocap: bool = False,
    arrays: zs.EpisodeArrays | None = None,
    outcome: Mapping[str, Any] | None = None,
) -> Episode:
    """Episode ``n`` in the lake ``root``; ``segments`` are ``(number, start_sec)`` of 2 s windows,
    ``cameras=()`` an unrendered episode. ``outcome`` replaces catalog columns (validated)."""
    episode_id = episode_id_of(n)
    lake = lake_paths(root)
    data = arrays or make_arrays(steps, seed=n, nq=nq, mocap=mocap)
    zs.write_episode(lake.telemetry_zarr(episode_id), data, episode_id=episode_id)
    frame_steps = np.zeros(0, dtype=np.int64)
    if cameras:
        frame_steps = nearest_steps(data.time)
        for camera in cameras:
            mp4 = root / "episodes" / episode_id / f"{camera}.mp4"
            write_video(mp4, int(frame_steps.shape[0]), CAMERAS.index(camera))
            zs.write_frame_timestamps(
                lake.telemetry_zarr(episode_id), camera, data.time[frame_steps], fps=float(FPS)
            )
    record = episode_record(episode_id, steps=data.n_steps, rendered=bool(cameras), robot=robot)
    if outcome:
        record = EpisodeRecord.model_validate({**record.model_dump(), **outcome})
    Catalog(lake).append_episodes([record])
    if segments:
        docs = [make_doc(number, episode=n, start_sec=start) for number, start in segments]
        AnnotationStore(lake).write(
            AnnotationRecord(
                layout_version=ANNOTATION_LAYOUT_VERSION,
                segment_schema_version=SCHEMA_VERSION,
                episode_id=episode_id,
                run_id="export-test-run",
                annotation_config_sha256="d" * 64,
                rendered=bool(cameras),
                duration_sec=data.n_steps * 0.002,
                pointers=EpisodePointers(),
                segments=tuple(SegmentAnnotation.from_document(d) for d in docs),
            )
        )
    return Episode(episode_id, data, frame_steps, tuple(cameras))


def export_config(**limits: int) -> ExportConfig:
    base = {
        "max_items": 20,
        "max_episodes": 10,
        "max_steps": 100_000,
        "max_frames": 5_000,
        "max_bytes": 100_000_000,
        "max_stored_bytes": 500_000_000,
    }
    return ExportConfig(
        version=1, directory="exports", fps=FPS, limits=ExportLimits(**{**base, **limits})
    )


def exporter(
    tmp_path: Path,
    *roots: Path,
    config: ExportConfig | None = None,
    corrupt_stability_below: float | None = STABILITY_FLOOR,
) -> DatasetExporter:
    return DatasetExporter(
        [uri_from_local_path(r) for r in (roots or (tmp_path / "lake",))],
        uri_from_local_path(tmp_path / "exports"),
        config or export_config(),
        cameras=CAMERAS,
        corrupt_stability_below=corrupt_stability_below,
    )


def extract(data: bytes, dest: Path) -> Path:
    """Unpack an archive into the new directory ``dest`` after checking every member name."""
    dest.mkdir(parents=True)
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        for name in bundle.namelist():
            assert not name.startswith("/") and ".." not in name.split("/"), name
        bundle.extractall(dest)  # names checked above; our own archive
    return dest


def extract_result(tmp_path: Path, export_id: str, name: str = "out") -> Path:
    return extract((tmp_path / "exports" / f"{export_id}.zip").read_bytes(), tmp_path / name)


def read_parquet(path: Path) -> Any:
    import importlib

    pq: Any = importlib.import_module("pyarrow.parquet")
    return pq.ParquetFile(str(path))
