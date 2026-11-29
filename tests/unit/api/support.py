"""Shared builders of the API unit tests (no tests here): a tmp lake, a tiny real mp4, a canary."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.schemas import uri_from_local_path
from robosearch.settings import Settings
from robosearch.storage import zarr_store as zs
from robosearch.storage.uri import join
from robosearch.storage.video_io import VideoWriter
from tests.unit.storage.test_zarr_store import make_arrays

EPISODE_A = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
EPISODE_B = "01JDK3M9Q2R7T5V8X1ZB4C6D0B"
CANARY_TEXT = b"CANARY-OUTSIDE-THE-LAKE-" * 8


def lake_root(tmp_path: Path) -> Path:
    root = tmp_path / "lake"
    (root / "episodes").mkdir(parents=True)
    return root


def episode_dir(root: Path, episode_id: str) -> Path:
    path = root / "episodes" / episode_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_tiny_mp4(path: Path, frames: int = 12) -> bytes:
    """A real H.264 mp4 (64x48) written by the project's video writer; returns its bytes."""
    yy, xx = np.mgrid[0:48, 0:64]
    with VideoWriter(uri_from_local_path(path), 64, 48, 30.0) as writer:
        for k in range(frames):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[..., 0] = np.clip(20 + 5 * k + xx, 0, 255)
            frame[..., 1] = np.clip(40 + yy, 0, 255)
            frame[..., 2] = 200 - 4 * k
            writer.write(frame)
    return path.read_bytes()


def write_telemetry(
    root: Path, episode_id: str, *, steps: int = 2500, seed: int = 0
) -> zs.EpisodeArrays:
    arrays = make_arrays(steps, seed=seed)
    ep = episode_dir(root, episode_id)
    zs.write_episode(join(uri_from_local_path(ep), "telemetry.zarr"), arrays, episode_id=episode_id)
    return arrays


def media_client(
    tmp_path: Path,
    root: Path,
    *,
    config: ApiConfig | None = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    """A client over an app with NO index (degraded search) and ``root`` as the only lake."""
    settings = Settings(data_dir=tmp_path / "data")
    app: FastAPI = create_app(settings, media_roots=[root], config=config)
    return TestClient(app, raise_server_exceptions=raise_server_exceptions)


Builder = Callable[[Path], Path]
