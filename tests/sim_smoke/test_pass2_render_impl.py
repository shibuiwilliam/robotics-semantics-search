"""P1-10 implementation tests of ``sim.pass2_render`` on a REAL GL context (marker ``sim``).

Episodes are produced here (builder scene + a few hundred ``mj_step`` calls +
``zarr_store.write_episode``), deliberately independent of ``pass1_physics``. Rendering runs
under a real GL backend (glfw by default, ``MUJOCO_GL=cgl`` in the cgl test), including two
spawned worker processes: run them under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py -- \\
        uv run --no-sync pytest tests/sim_smoke/test_pass2_render_impl.py -q -p no:cacheprovider

This file is *not* the black-box Phase 1 gate suite (P1-11 writes that independently in
``test_scenes.py``).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self, cast

import numpy as np
import pytest

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim.mjcf_builder import build_scene, load_model
from robosearch.sim.pass2_render import (
    Pass2Config,
    Pass2RenderConfig,
    Pass2Summary,
    render_episode,
    run_pass2,
)
from robosearch.sim.pass2_select import load_pass2_select_config
from robosearch.storage import zarr_store as zs
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from robosearch.storage.video_io import read_depth_mm, read_seg_ids
from tests.fixture_support import load_episodes

pytestmark = pytest.mark.sim

FFPROBE = shutil.which("ffprobe")
FPS = 30.0
TIMESTEP = 0.002
STEPS = 500  # 1.0 s -> 501 stored samples (t = 0 .. 1.0) -> 31 frames
WIDTH, HEIGHT = 320, 240
CAMERAS = ("wrist_cam", "third_person_cam")
N_EPISODES = 5  # 4 for the run_pass2 tests, the last one for the in-process spy test
RUN_ID = "run-smoke"
ID_STEM = "01JDK3M9Q2R7T5V8X1ZB4C6D0"
EPISODE_IDS = tuple(ID_STEM + c for c in "ABCDE")


class Lake:
    """A temporary lake holding real tiny episodes."""

    def __init__(self, root: Path) -> None:
        self.settings = Settings(_env_file=None, data_dir=root / "data", workers=2)
        self.paths = LakePaths.from_settings(self.settings)
        self.catalog = Catalog(self.paths)


def make_real_episode(lake: Lake, episode_id: str, seed: int) -> None:
    """Roll the franka scene for ``STEPS`` steps from the home keyframe with seeded ctrl noise."""
    mj = import_mujoco()
    built = build_scene("franka_panda")
    model: Any = load_model(built)
    model.opt.timestep = TIMESTEP
    data: Any = mj.MjData(model)
    key = int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_KEY, "home"))
    mj.mj_resetDataKeyframe(model, data, key)
    base_ctrl = np.array(data.ctrl, copy=True)
    rng = np.random.default_rng(seed)
    cols: dict[str, list[Any]] = {
        n: []
        for n in ("time", "qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata")
    }

    def record() -> None:  # invariant 3: every mjData view is copied
        cols["time"].append(float(data.time))
        for name in ("qpos", "qvel", "qacc", "ctrl", "act", "actuator_force", "sensordata"):
            cols[name].append(np.array(getattr(data, name), copy=True))

    mj.mj_forward(model, data)
    record()
    for _ in range(STEPS):
        data.ctrl[:] = base_ctrl + 0.05 * rng.standard_normal(base_ctrl.shape)
        mj.mj_step(model, data)
        record()
    n = len(cols["time"])
    arrays = zs.EpisodeArrays.from_buffers(
        time=np.array(cols["time"], dtype=np.float64),
        qpos=np.stack(cols["qpos"]),
        qvel=np.stack(cols["qvel"]),
        qacc=np.stack(cols["qacc"]),
        ctrl=np.stack(cols["ctrl"]),
        act=np.zeros((n, 0), dtype=np.float32),
        actuator_force=np.stack(cols["actuator_force"]),
        sensordata=np.stack(cols["sensordata"]),
        canonical=np.zeros((n, 16), dtype=np.float32),
        contact_summary=np.zeros((n, 8), dtype=np.float32),
    )
    zs.write_episode(
        lake.paths.telemetry_zarr(episode_id), arrays, episode_id=episode_id, timestep_sec=TIMESTEP
    )
    write_bytes(lake.paths.mjcf(episode_id), built.xml_text.encode("utf-8"))
    template = load_episodes()[0]
    lake.catalog.append_episodes(
        [
            template.model_copy(
                update={
                    "episode_id": episode_id,
                    "run_id": RUN_ID,
                    "rendered": False,
                    "mjcf_sha256": built.mjcf_sha256,
                    "asset_manifest_sha256": built.asset_manifest_sha256,
                    "menagerie_commit": built.menagerie_commit,
                    "random_seed": seed,
                    "duration_sec": STEPS * TIMESTEP,
                }
            )
        ]
    )


@pytest.fixture(scope="module")
def lake(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Lake]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", "glfw")
        built = Lake(tmp_path_factory.mktemp("pass2-lake"))
        for seed, episode_id in enumerate(EPISODE_IDS):
            make_real_episode(built, episode_id, seed)
        yield built


def render_config(**over: Any) -> Pass2Config:
    base: dict[str, Any] = {
        "workers": 2,
        "shard_episodes": 2,
        "shard_deadline_base_sec": 120.0,
        "episode_deadline_sec": 60.0,
        "stall_timeout_sec": 120.0,
    }
    return Pass2Config(
        selection=load_pass2_select_config(),
        render=Pass2RenderConfig(**{**base, **over}),
    )


def ffprobe_json(path: Path, *args: str) -> dict[str, Any]:
    assert FFPROBE is not None
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-select_streams", "v:0", *args, "-of", "json", str(path)],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    return cast("dict[str, Any]", json.loads(out))


# ------------------------------------------------------------------------- real-GL spy test
class SpyRenderer:
    """Wraps a real ``mujoco.Renderer`` and logs the call order."""

    def __init__(self, spy: SpyMujoco, real: Any) -> None:
        self._spy, self._real = spy, real
        spy.renderer = self

    def __enter__(self) -> Self:
        self._real.__enter__()
        self._spy.log("renderer_open")
        return self

    def __exit__(
        self, et: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        self._real.__exit__(et, e, tb)
        self._spy.log("renderer_close")

    def update_scene(self, *args: Any, **kwargs: Any) -> None:
        self._spy.log("update_scene")
        self._real.update_scene(*args, **kwargs)

    def render(self, *args: Any, **kwargs: Any) -> Any:
        self._spy.log("render")
        return self._real.render(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class SpyMujoco:
    """Thin proxy around the real ``mujoco`` module: logs ``mj_forward`` and ``Renderer``."""

    def __init__(self) -> None:
        self._mj = import_mujoco()
        self.events: list[tuple[str, int]] = []
        self.renderer: SpyRenderer | None = None
        self.mj_forward = self._forward

    def log(self, what: str) -> None:
        self.events.append((what, threading.get_ident()))

    def _forward(self, model: Any, data: Any) -> None:
        self.log("forward")
        self._mj.mj_forward(model, data)

    def Renderer(self, *args: Any, **kwargs: Any) -> SpyRenderer:
        return SpyRenderer(self, self._mj.Renderer(*args, **kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._mj, name)


def test_real_gl_spy_forward_precedes_every_update_scene_and_render(lake: Lake) -> None:
    spy = SpyMujoco()
    result = render_episode(
        EPISODE_IDS[-1], lake.paths, CAMERAS[:1], FPS, (WIDTH, HEIGHT), mujoco_module=spy
    )
    names = [e for e, _ in spy.events]
    assert result.n_frames == 31
    assert names.count("forward") == names.count("update_scene") == result.n_frames
    assert names.count("render") == 3 * result.n_frames
    for i, name in enumerate(names):
        if name == "update_scene":
            assert names[i - 1] == "forward"
        if name == "render" and names[i - 1] == "renderer_open":
            pytest.fail("render before update_scene")
    assert names[0] == "renderer_open" or "forward" in names[:2]
    assert names.index("renderer_open") < names.index("update_scene")
    assert names[-1] == "renderer_close"
    assert {tid for _, tid in spy.events} == {threading.main_thread().ident}
    # the real Renderer was closed by its `with` block: using it afterwards must fail
    assert spy.renderer is not None
    with pytest.raises(RuntimeError, match="close"):
        spy.renderer.render()


def test_render_sweeps_temp_leftovers_and_leaves_no_mujoco_log_in_the_cwd(
    lake: Lake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A killed worker's ``.<8hex>.tmp`` entries are removed; MUJOCO_LOG.TXT never lands in cwd."""
    episode_dir = local_path_from_uri(lake.paths.episode_dir(EPISODE_IDS[-1]))
    (episode_dir / ".deadbeef.tmp").mkdir()
    (episode_dir / ".cafebabe.tmp").write_bytes(b"x")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    render_episode(EPISODE_IDS[-1], lake.paths, CAMERAS[:1], FPS, (WIDTH, HEIGHT))
    assert not any(
        e.name.endswith(".tmp") and e.name.startswith(".") for e in episode_dir.iterdir()
    )
    assert not (cwd / "MUJOCO_LOG.TXT").exists()
    assert Path.cwd() == cwd  # restored after the render


# ------------------------------------------------------------------- run_pass2, 2 real workers
def check_episode_outputs(lake: Lake, episode_id: str) -> tuple[float, int]:
    """Gate checks of one rendered episode; returns (max |ts - k/fps|, n_frames)."""
    paths = lake.paths
    worst = 0.0
    n_frames = -1
    with zs.open_telemetry(paths.telemetry_zarr(episode_id)) as reader:
        stored = reader.time
        assert reader.camera_names() == tuple(sorted(CAMERAS))
        for cam in CAMERAS:
            ts = reader.read_frame_timestamps(cam)
            n_frames = int(ts.shape[0])
            assert ts.dtype == np.float64
            assert bool(np.isin(ts, stored).all())  # exact members of the stored time array
            err = np.abs(ts - np.arange(n_frames) / FPS)
            assert bool((err <= TIMESTEP / 2.0 + 1e-12).all())
            worst = max(worst, float(err.max()))
    for cam in CAMERAS:
        mp4 = local_path_from_uri(paths.video(episode_id, cam, "rgb"))
        assert mp4.is_file() and mp4.stat().st_size > 0
        if FFPROBE is not None:
            stream = ffprobe_json(
                mp4,
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,nb_frames",
            )["streams"][0]
            assert (stream["codec_name"], stream["pix_fmt"]) == ("h264", "yuv420p")
            assert (stream["width"], stream["height"]) == (WIDTH, HEIGHT)
            frames = ffprobe_json(mp4, "-show_frames", "-show_entries", "frame=key_frame")["frames"]
            assert len(frames) == n_frames
            keys = [i for i, f in enumerate(frames) if f["key_frame"] == 1]
            assert keys == list(range(0, n_frames, 15))  # a keyframe every 15 frames
        depth = read_depth_mm(paths.video(episode_id, cam, "depth"))
        seg = read_seg_ids(paths.video(episode_id, cam, "seg"))
        assert depth.shape == (n_frames, HEIGHT, WIDTH) and depth.dtype == np.uint16
        assert seg.shape == (n_frames, HEIGHT, WIDTH) and seg.dtype == np.int32
        assert bool((depth > 0).any())  # something is in view
        assert int(depth.max()) < 65535  # background is 0, not a saturated far plane
        assert len(np.unique(seg[seg >= 0])) >= 1
        assert bool((depth[seg == -1] == 0).all())  # depth background rule (ADR-0007)
        assert int(seg.min()) >= -2  # -1 background, -2 non-geom object, else a geom id
    return worst, n_frames


def bytes_report(summary: Pass2Summary) -> str:
    per = summary.bytes_per_episode()
    return (
        f"{len(summary.rendered)} episodes, {summary.frames} camera-frames in "
        f"{summary.wall_sec:.2f} s "
        f"-> {summary.frames_per_sec:.1f} frames/s (rgb+depth+seg each), "
        f"{summary.episodes_per_sec:.2f} episodes/s; bytes/episode "
        f"mp4={per['mp4']:.0f} depth={per['depth']:.0f} seg={per['seg']:.0f}; "
        f"workers={summary.workers} shards={summary.n_shards}"
    )


def test_run_pass2_two_spawned_workers_end_to_end(
    lake: Lake, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = EPISODE_IDS[:4]
    summary = run_pass2(render_config(), run_id=RUN_ID, settings=lake.settings, episode_ids=ids)
    with capsys.disabled():
        print(f"\n[pass2 glfw, 2 workers] {bytes_report(summary)}")
    assert not summary.failed and summary.unprocessed == ()
    assert set(summary.rendered) == set(ids)
    assert summary.n_shards == 2 and summary.workers == 2
    assert all(r.status.value == "ok" and not r.killed for r in summary.shard_reports)
    assert len({r.pid for r in summary.shard_reports}) == 2  # two distinct worker processes
    worst = 0.0
    for episode_id in ids:
        err, n_frames = check_episode_outputs(lake, episode_id)
        assert n_frames == 31
        worst = max(worst, err)
    with capsys.disabled():
        print(
            f"[pass2 sync SLA] max |ts - k/fps| = {worst:.3e} s "
            f"<= timestep/2 = {TIMESTEP / 2:.1e} s"
        )
    assert worst <= TIMESTEP / 2.0 + 1e-12
    assert worst == pytest.approx(summary.max_ts_error_sec)

    rendered = lake.catalog.query_episodes(run_id=RUN_ID, rendered=True)
    assert {e.episode_id for e in rendered} == set(ids)

    again = run_pass2(render_config(), run_id=RUN_ID, settings=lake.settings, episode_ids=ids)
    assert again.rendered == () and again.skipped_rendered == 4 and again.n_shards == 0


def test_run_pass2_renders_selection_when_no_ids_given_and_resumes(lake: Lake) -> None:
    """The selection path on the real catalog: the remaining unrendered episode is picked."""
    sel = load_pass2_select_config().model_copy(
        update={"render_fraction": None, "render_count": N_EPISODES}
    )
    config = Pass2Config(selection=sel, render=render_config().render)
    summary = run_pass2(config, run_id=RUN_ID, settings=lake.settings)
    assert not summary.failed
    # EPISODE_IDS[-1] was rendered by the spy test (files exist) but never marked in the
    # catalog (render_episode does not touch it): the parent flips it exactly once here.
    assert set(summary.rendered) <= set(EPISODE_IDS)
    assert lake.catalog.count_episodes(run_id=RUN_ID, rendered=True) == N_EPISODES


def test_cgl_backend_renders_through_the_worker_path(
    lake: Lake, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if sys.platform != "darwin":
        pytest.skip("cgl is a macOS backend")
    monkeypatch.setenv("MUJOCO_GL", "cgl")  # inherited by the spawned workers
    cfg = render_config(workers=1, shard_episodes=5)
    episode_id = ID_STEM + "F"
    make_real_episode(lake, episode_id, 11)
    summary = run_pass2(cfg, run_id=RUN_ID, settings=lake.settings, episode_ids=[episode_id])
    with capsys.disabled():
        print(f"\n[pass2 cgl, 1 worker] {bytes_report(summary)}")
    assert not summary.failed and summary.rendered == (episode_id,)
    check_episode_outputs(lake, episode_id)


def test_diverged_episode_in_the_real_lake_is_skipped(lake: Lake) -> None:
    row = lake.catalog.get_episode(EPISODE_IDS[1])
    assert row is not None
    other = ID_STEM + "Z"
    lake.catalog.append_episodes(
        [
            row.model_copy(
                update={
                    "episode_id": other,
                    "task_success": False,
                    "failure_mode": FailureMode.divergence,
                    "rendered": False,
                }
            )
        ]
    )
    summary = run_pass2(render_config(), run_id=RUN_ID, settings=lake.settings, episode_ids=[other])
    assert summary.rendered == () and summary.skipped_diverged == 1 and summary.n_shards == 0


def test_stray_processes_are_not_left_behind(lake: Lake) -> None:
    pgrep = shutil.which("pgrep")
    if pgrep is None:
        pytest.skip("pgrep missing")
    out = subprocess.run([pgrep, "-f", "robosearch-shard"], capture_output=True, text=True)
    assert out.stdout.strip() == ""
