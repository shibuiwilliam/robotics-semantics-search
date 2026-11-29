"""Shared helpers of the annotate/index tests: a tiny but physical temporary data lake.

Not a test module (it holds no tests); named ``test_annotator_support`` so it stays inside the
owned ``test_annotator*`` pattern. The lake lives in ``tmp_path`` (nothing under ``data/`` is
touched): per episode a ``telemetry.zarr`` written with the storage writers, a minimal
``model.xml``, optional RGB videos (rendered episodes) and the catalog rows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas.episode import CtrlMode, EpisodeRecord, FailureMode
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Settings
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from robosearch.storage.video_io import VideoWriter
from robosearch.storage.zarr_store import (
    EpisodeArrays,
    open_telemetry,
    write_episode,
    write_frame_timestamps,
)

F32 = NDArray[np.float32]
F64 = NDArray[np.float64]

RUN_ID: Final = "unit-run"
FPS: Final = 30.0
CROCKFORD: Final = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
MODEL_XML: Final = (
    '<mujoco model="t"><worldbody><geom name="table_top" type="plane" size="1 1 .1"/>'
    '<body name="object_box" pos="0 0 .1"><geom name="object_box_geom" type="box" '
    'size=".02 .02 .02"/></body></worldbody></mujoco>'
)


def episode_id(i: int) -> str:
    """A valid ULID (26 Crockford chars) that sorts by ``i``."""
    return "01KB3W4W" + "0" * 16 + CROCKFORD[i // 32] + CROCKFORD[i % 32]


@dataclass(frozen=True)
class TinyLake:
    settings: Settings
    lake: LakePaths
    ids: tuple[str, ...]
    rendered: frozenset[str]
    diverged: frozenset[str]


def _arrays(steps: int, seed: int, *, amplitude: float) -> EpisodeArrays:
    """A pick-like rollout: smooth EE motion, a contact pulse with a force spike and some slip."""
    rng = np.random.default_rng(seed)
    t = np.arange(steps, dtype=np.float64) * 0.002
    canonical = np.zeros((steps, 16), dtype=np.float64)
    canonical[:, 0] = 0.2 * np.sin(2.0 * np.pi * 0.4 * t)  # ee_lin_vel_x
    canonical[:, 1] = 0.1 * np.cos(2.0 * np.pi * 0.3 * t)
    canonical[:, 2] = 0.05 * np.sin(2.0 * np.pi * 0.2 * t)
    canonical[:, 0:3] += 0.002 * rng.standard_normal((steps, 3))
    pulse = (t > 1.0) & (t < 1.8)
    canonical[:, 9] = np.where(pulse, 4.0 + 3.0 * np.sin(2.0 * np.pi * 2.0 * t), 0.0)
    spike = (t > 1.3) & (t < 1.36)
    canonical[spike, 9] += amplitude  # force spike
    canonical[:, 10] = 0.3 * canonical[:, 9]
    slip = (t > 1.6) & (t < 1.9)
    canonical[:, 11] = np.where(slip, 0.15, 0.0)
    canonical[:, 12] = 0.4 + 0.1 * np.sin(2.0 * np.pi * 0.5 * t)
    canonical[:, 13] = 0.2
    canonical[:, 14] = 5.0 + 0.5 * np.abs(canonical[:, 0])
    canonical[:, 15] = 20.0 + rng.random(steps)
    contact = np.zeros((steps, 8), dtype=np.float64)
    contact[:, 0] = pulse.astype(np.float64) * 2.0
    contact[:, 1] = canonical[:, 9]
    contact[:, 2] = canonical[:, 9] * 0.6
    contact[:, 3] = canonical[:, 10]
    contact[:, 4] = canonical[:, 11]
    contact[:, 6] = pulse.astype(np.float64)  # ee_contact_flag
    zeros = np.zeros((steps, 0), dtype=np.float32)
    return EpisodeArrays(
        time=t,
        qpos=rng.standard_normal((steps, 2)).astype(np.float32),
        qvel=rng.standard_normal((steps, 2)).astype(np.float32),
        qacc=rng.standard_normal((steps, 2)).astype(np.float32),
        ctrl=rng.standard_normal((steps, 1)).astype(np.float32),
        act=zeros,
        actuator_force=rng.standard_normal((steps, 1)).astype(np.float32),
        sensordata=rng.standard_normal((steps, 3)).astype(np.float32),
        canonical=canonical.astype(np.float32),
        contact_summary=contact.astype(np.float32),
    )


def _record(
    lake: LakePaths, eid: str, i: int, *, rendered: bool, diverged: bool, duration: float
) -> EpisodeRecord:
    mode = FailureMode.divergence if diverged else (FailureMode.slip if i % 2 else FailureMode.none)
    return EpisodeRecord(
        episode_id=eid,
        run_id=RUN_ID,
        mjcf_sha256="c" * 64,
        asset_manifest_sha256="a" * 64,
        menagerie_commit="779918b2ddbc7a13109d502f1ffa1181ca69f812",
        mjcf_uri=lake.mjcf(eid),
        mujoco_version="3.2.7",
        platform="darwin-arm64",
        random_seed=i,
        controller_id="unit",
        robot_model="franka_panda",
        task_type="pick_and_place",
        object_mass_kg=0.5 + 0.1 * i,
        surface_friction=0.4 + 0.05 * i,
        gravity_mps2=9.81,
        ctrl_mode=CtrlMode.position,
        lighting_preset="default",
        disturbance_force_n=0.0,
        duration_sec=duration,
        task_success=mode is FailureMode.none,
        failure_mode=mode,
        total_energy_j=10.0 + i,
        physics_stability_score=0.2 if diverged else 0.95,
        rendered=rendered,
    )


_BOTH: Final = ("wrist_cam", "third_person_cam")


def _write_videos(lake: LakePaths, eid: str, steps: int, cameras: tuple[str, ...] = _BOTH) -> None:
    tel = str(lake.telemetry_zarr(eid))
    with open_telemetry(tel) as reader:
        time = np.array(reader.time)
    n_frames = int((steps - 1) * 0.002 * FPS)
    ts = time[np.round(np.arange(n_frames) / FPS / 0.002).astype(np.int64)]
    for camera in cameras:
        write_frame_timestamps(tel, camera, ts, fps=FPS)
        with VideoWriter(str(lake.video(eid, camera)), 64, 48, FPS) as video:
            for k in range(n_frames):
                video.write(np.full((48, 64, 3), (20 + (k * 17) % 200, 60, 90), dtype=np.uint8))


def make_lake(
    tmp_path: Path,
    n_episodes: int = 4,
    *,
    rendered: tuple[int, ...] = (0,),
    diverged: tuple[int, ...] = (),
    steps: int = 2501,
    first: int = 0,
    time_noise_sec: float = 0.0,
    video_cameras: tuple[str, ...] = _BOTH,
) -> TinyLake:
    """Write ``n_episodes`` episodes (5 s at 500 Hz) plus the catalog into ``tmp_path/data``.

    ``time_noise_sec`` shifts every sample after the first down by that much (float noise just
    below the microsecond-grid bounds); ``video_cameras`` are the cameras of a rendered episode.
    """
    settings = Settings(data_dir=tmp_path / "data")
    lake = LakePaths(root=uri_from_local_path(settings.lake_dir))
    catalog = Catalog(lake)
    ids: list[str] = []
    rows: list[EpisodeRecord] = []
    for k in range(n_episodes):
        i = first + k
        eid = episode_id(i)
        ids.append(eid)
        n = 40 if i in diverged else steps  # a diverged rollout stops early
        arrays = _arrays(n, seed=100 + i, amplitude=70.0 + 5.0 * i)
        if time_noise_sec:
            noisy = arrays.time.copy()
            noisy[1:] -= time_noise_sec
            arrays = replace(arrays, time=noisy)
        write_episode(str(lake.telemetry_zarr(eid)), arrays, episode_id=eid)
        write_bytes(str(lake.mjcf(eid)), MODEL_XML.encode("utf-8"))
        is_rendered = i in rendered
        if is_rendered:
            _write_videos(lake, eid, n, cameras=video_cameras)
        rows.append(
            _record(
                lake,
                eid,
                i,
                rendered=is_rendered,
                diverged=i in diverged,
                duration=max((n - 1) * 0.002, 0.002),
            )
        )
    catalog.append_episodes(rows)
    return TinyLake(
        settings=settings,
        lake=lake,
        ids=tuple(ids),
        rendered=frozenset(episode_id(i) for i in rendered),
        diverged=frozenset(episode_id(i) for i in diverged),
    )
