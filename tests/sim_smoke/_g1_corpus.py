"""Shared helpers for the Phase-1 gate suite (``tests/sim_smoke/test_g1_*.py``, task P1-11).

The suite is written black-box from CLAUDE.md section 7 (Phase 1 gate) and the G1 checklist:
it only uses the public surface (``run_pass1`` / ``run_pass2``, the catalog, the telemetry reader,
the video/depth/segmentation readers, ``load_model``) and external tools (``ffprobe``).

The corpus (Pass 1 for 16 varied episodes, then Pass 2 on one episode per robot x task) is built
ONCE per pytest session in a ``tmp_path_factory`` directory: the result is cached in a module
global so the fixture can be imported by several test modules without rebuilding.

Environment hygiene: every pipeline call goes through :func:`pipeline_env`, which scopes
``settings_override`` (the spawned workers read the data dir from the exported environment) and
records any ``os.environ`` difference left behind in :data:`ENV_LEAKS`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import EpisodeRecord
from robosearch.settings import Settings, get_settings, settings_override
from robosearch.sim.pass1_physics import Pass1Config, Pass1Summary, run_pass1
from robosearch.sim.pass2_render import Pass2Summary, load_pass2_config, run_pass2
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import local_path_from_uri
from robosearch.storage.zarr_store import open_telemetry

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
ROBOTS: Final[tuple[str, ...]] = ("franka_panda", "ur5e_2f85")
TASKS: Final[tuple[str, ...]] = ("pick_and_place", "lift_and_hold_with_disturbance")
CAMERAS: Final[tuple[str, ...]] = ("wrist_cam", "third_person_cam")
FPS: Final[float] = 30.0  # CLAUDE.md 4.1: RGB 30 fps
RENDER_WIDTH: Final[int] = 320  # CLAUDE.md 4.1: default render size 320x240
RENDER_HEIGHT: Final[int] = 240
GOP_FRAMES: Final[int] = 15  # CLAUDE.md 4.1: -g 15 -keyint_min 15

# Environment as it was when the suite was collected (after ``import robosearch.sim`` ran
# ``configure_mujoco_gl``, which is allowed to export MUJOCO_GL by design).
ENV_AT_IMPORT: Final[dict[str, str]] = dict(os.environ)
# Descriptions of os.environ differences left behind by a pipeline call (must stay empty).
ENV_LEAKS: Final[list[str]] = []

F64 = NDArray[np.float64]
F32 = NDArray[np.float32]

# Names of the 500 Hz arrays of the Raw Stream (CLAUDE.md 4.1).
STEP_ARRAYS: Final[tuple[str, ...]] = (
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
    "canonical",
    "contact_summary",
)


def env_diff(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """Human-readable differences between two environment snapshots (values never printed)."""
    out: list[str] = []
    for key in sorted(set(before) | set(after)):
        if key not in after:
            out.append(f"removed {key}")
        elif key not in before:
            out.append(f"added {key}")
        elif before[key] != after[key]:
            out.append(f"changed {key}")
    return out


@contextmanager
def pipeline_env(data_dir: Path, *, workers: int = 2) -> Generator[Settings]:
    """Point the pipeline at ``data_dir`` (spawned workers inherit it) and check env hygiene."""
    before = dict(os.environ)
    with settings_override(data_dir=data_dir, workers=max(1, workers)):
        yield get_settings()
    leaked = env_diff(before, dict(os.environ))
    if leaked:
        ENV_LEAKS.append(f"{data_dir.name}: {leaked}")


def local_path(uri: str) -> Path:
    return local_path_from_uri(uri)


@dataclass(frozen=True)
class Run:
    """One Pass 1 run in its own data dir."""

    data_dir: Path
    paths: LakePaths
    run_id: str
    summary: Pass1Summary
    episodes: tuple[EpisodeRecord, ...]


def run_pass1_into(config: Pass1Config, data_dir: Path, run_id: str, *, workers: int = 2) -> Run:
    """Run Pass 1 for ``config`` into ``data_dir`` and read the catalog back."""
    with pipeline_env(data_dir, workers=workers) as st:
        summary = run_pass1(config, run_id=run_id, settings=st)
        paths = LakePaths.from_settings(st)
    episodes = tuple(Catalog(paths).query_episodes(run_id=run_id))
    return Run(data_dir, paths, run_id, summary, episodes)


@dataclass(frozen=True)
class Corpus:
    """The shared >= 10 episode corpus: Pass 1 for all, Pass 2 on a subset."""

    data_dir: Path
    paths: LakePaths
    run_id: str
    config: Pass1Config
    pass1: Pass1Summary
    pass2: Pass2Summary
    pass2_ids: tuple[str, ...]
    episodes: tuple[EpisodeRecord, ...]
    pass2_error: str | None

    @property
    def rendered_ids(self) -> tuple[str, ...]:
        return tuple(e.episode_id for e in Catalog(self.paths).query_episodes(rendered=True))


_cache: list[Corpus] = []


def main_config() -> Pass1Config:
    """16 episodes: both robots x both tasks, default domain randomization, fixed seed."""
    return Pass1Config(
        description="G1 gate corpus",
        robot_models=ROBOTS,
        task_types=TASKS,
        n_episodes=16,
        run_seed=1109,
        shard_size=2,
        workers=2,
        catalog_batch_size=8,
    )


def _pick_render_ids(episodes: tuple[EpisodeRecord, ...]) -> tuple[str, ...]:
    """One non-diverged episode of at least 8 s per (robot, task) combination, if available."""
    picked: list[str] = []
    for robot in ROBOTS:
        for task in TASKS:
            candidates = [
                e
                for e in episodes
                if e.robot_model == robot
                and e.task_type == task
                and e.failure_mode.value != "divergence"
            ]
            # Prefer a long episode (>= 8 s) so the same episode serves the Zarr window test.
            candidates.sort(key=lambda e: (e.duration_sec < 8.0, e.episode_id))
            if candidates:
                picked.append(candidates[0].episode_id)
    return tuple(picked)


def get_corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    """Build (once per session) and return the shared corpus."""
    if _cache:
        return _cache[0]
    data_dir = tmp_path_factory.mktemp("g1_main")
    config = main_config()
    run = run_pass1_into(config, data_dir, "g1main", workers=2)
    ids = _pick_render_ids(run.episodes)
    with pipeline_env(data_dir, workers=2) as st:
        pass2 = run_pass2(load_pass2_config(), run_id="g1main", settings=st, episode_ids=ids)
    error = None if not pass2.failed else "; ".join(f"{k}: {v}" for k, v in pass2.failed.items())
    corpus = Corpus(
        data_dir=data_dir,
        paths=run.paths,
        run_id="g1main",
        config=config,
        pass1=run.summary,
        pass2=pass2,
        pass2_ids=ids,
        episodes=tuple(Catalog(run.paths).query_episodes(run_id="g1main")),
        pass2_error=error,
    )
    _cache.append(corpus)
    return corpus


@pytest.fixture(scope="session")
def g1_corpus(tmp_path_factory: pytest.TempPathFactory) -> Corpus:
    return get_corpus(tmp_path_factory)


# ------------------------------------------------------------------------------ data access


def read_arrays(paths: LakePaths, episode_id: str, names: tuple[str, ...]) -> dict[str, Any]:
    """Whole arrays of an episode's ``telemetry.zarr`` through the public reader."""
    out: dict[str, Any] = {}
    with open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
        for name in names:
            out[name] = reader.read_array(name)
    return out


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_digest(root: Path) -> dict[str, tuple[int, int, str]]:
    """``relative path -> (size, mtime_ns, sha256)`` of every regular file under ``root``."""
    out: dict[str, tuple[int, int, str]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            st = path.stat()
            out[str(path.relative_to(root))] = (st.st_size, st.st_mtime_ns, sha256_file(path))
    return out


# ------------------------------------------------------------------------------ ffprobe


def ffprobe_exe() -> str:
    exe = shutil.which("ffprobe")
    if exe is None:
        pytest.skip("ffprobe not on PATH (brew install ffmpeg); video gate bullets need it")
    return exe


@dataclass(frozen=True)
class VideoProbe:
    codec_name: str
    pix_fmt: str
    width: int
    height: int
    avg_frame_rate: str
    n_packets: int
    keyframe_indices: tuple[int, ...]  # decode-order packet indices flagged as keyframes


def probe_video(path: Path) -> VideoProbe:
    exe = ffprobe_exe()
    stream = json.loads(
        subprocess.run(
            [
                exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,avg_frame_rate",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )["streams"][0]
    packets = json.loads(
        subprocess.run(
            [
                exe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=flags",
                "-of",
                "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )["packets"]
    keys = tuple(i for i, p in enumerate(packets) if "K" in str(p.get("flags", "")))
    return VideoProbe(
        codec_name=str(stream["codec_name"]),
        pix_fmt=str(stream["pix_fmt"]),
        width=int(stream["width"]),
        height=int(stream["height"]),
        avg_frame_rate=str(stream["avg_frame_rate"]),
        n_packets=len(packets),
        keyframe_indices=keys,
    )


def as_f64(a: Any) -> F64:
    return cast("F64", np.asarray(a, dtype=np.float64))
