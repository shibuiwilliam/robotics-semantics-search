"""P7-S1 smoke tests of the selective keyframe renderer on a REAL GL context (marker ``sim``).

One franka episode is rolled out here, Pass-2-rendered in process (third person camera, 320 x 240)
and then re-rendered by ``render_keyframes`` in a spawned worker. Run under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/sim_smoke/test_er_keyframes.py -q -p no:cacheprovider

What is pinned (ADR-0023 D-2, spec 4.8.7): the re-rendered segmentation and depth at the same size
equal the stored ones at the same steps; persisted timestamps are exact stored ``time`` values;
publishing is atomic and the renderer is resumable; ``mj_forward`` precedes every ``update_scene``;
the projection of a body centre lands on that body in a real render (sign conventions against
OpenGL, not only against ray casting).
"""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import pytest

from robosearch.schemas.uri import local_path_from_uri
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim.camera import (
    TelemetryState,
    build_geom_entity_map,
    camera_view,
    depth_mm_to_m,
    exact_step_for_time,
    load_episode_model,
    pixel_to_index,
    read_telemetry_state,
    restore_step,
)
from robosearch.sim.er_keyframes import (
    KeyframeError,
    KeyframeRequest,
    KeyframeSet,
    read_keyframes,
    render_keyframe_set,
    render_keyframes,
    render_keyframes_batch,
)
from robosearch.sim.mjcf_builder import build_scene, load_model
from robosearch.sim.pass2_render import render_episode
from robosearch.storage import zarr_store as zs
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import write_bytes
from robosearch.storage.video_io import read_depth_mm, read_seg_ids, read_video_window

pytestmark = pytest.mark.sim

FPS = 30.0
TIMESTEP = 0.002
STEPS = 500  # 1.0 s -> 501 stored samples -> 31 frames at 30 fps
CAM = "third_person_cam"
SIZE = (320, 240)
EPISODE_ID = "01JDK3M9Q2R7T5V8X1ZB4C6D0K"


class Lake:
    def __init__(self, root: Path) -> None:
        self.settings = Settings(_env_file=None, data_dir=root / "data", workers=2)
        self.paths = LakePaths.from_settings(self.settings)


def make_episode(lake: Lake, episode_id: str, seed: int) -> None:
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


@pytest.fixture(scope="module")
def lake(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Lake]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MUJOCO_GL", os.environ.get("MUJOCO_GL") or "glfw")
        built = Lake(tmp_path_factory.mktemp("er-keyframes-lake"))
        make_episode(built, EPISODE_ID, seed=3)
        render_episode(EPISODE_ID, built.paths, (CAM,), FPS, SIZE)  # the stored Pass 2 render
        yield built


def stored_frames(lake: Lake) -> tuple[Any, Any, Any]:
    ts = zs.open_telemetry(lake.paths.telemetry_zarr(EPISODE_ID))
    with ts as reader:
        stamps = reader.read_frame_timestamps(CAM)
        time_sec = np.array(reader.time, copy=True)
    seg = read_seg_ids(lake.paths.video(EPISODE_ID, CAM, "seg"))
    depth = read_depth_mm(lake.paths.video(EPISODE_ID, CAM, "depth"))
    return stamps, (time_sec, seg), depth


def er_dir(lake: Lake, name: str) -> Path:
    return local_path_from_uri(lake.paths.episode_dir(EPISODE_ID)) / "er_frames" / name


# ------------------------------------------------------------------ equality with the stored render
def test_rerendered_segmentation_and_depth_equal_the_stored_ones(lake: Lake) -> None:
    stamps, (time_sec, seg), depth = stored_frames(lake)
    pick = [0, 9, 20]
    result = render_keyframes(EPISODE_ID, lake.paths, times_sec=[float(stamps[i]) for i in pick])
    frames: KeyframeSet = result.keyframes
    assert result.rendered and result.n_rendered == 3
    assert result.worker_pid is not None and result.worker_pid != os.getpid()  # invariant 10
    # persisted timestamps are exact stored time values, equal to the stored frame times
    assert frames.frame_timestamps_sec.dtype == np.float64
    assert bool(np.isin(frames.frame_timestamps_sec, time_sec).all())
    np.testing.assert_array_equal(frames.frame_timestamps_sec, stamps[pick])
    np.testing.assert_array_equal(
        frames.step_index, [exact_step_for_time(time_sec, float(t)) for t in stamps[pick]]
    )
    np.testing.assert_array_equal(time_sec[frames.step_index], frames.frame_timestamps_sec)
    # ADR-0023 D-2: same size, same camera, same steps -> the identical segmentation
    np.testing.assert_array_equal(frames.seg(), seg[pick])
    np.testing.assert_array_equal(frames.depth_mm(), depth[pick])
    assert frames.seg().dtype == np.int32 and frames.depth_mm().dtype == np.uint16
    # RGB: lossless PNG of the same render; the stored MP4 is lossy but must be close
    rgb0 = frames.rgb(0)
    assert rgb0.shape == (SIZE[1], SIZE[0], 3) and rgb0.dtype == np.uint8
    decoded = read_video_window(
        lake.paths.video(EPISODE_ID, CAM, "rgb"), stamps, float(stamps[0]), float(stamps[0]) + 1e-9
    )
    mean_err = float(np.abs(decoded.frames[0].astype(np.float64) - rgb0.astype(np.float64)).mean())
    assert mean_err < 12.0
    # the published set reads back identically from disk
    again = read_keyframes(er_dir(lake, f"{CAM}_{SIZE[0]}x{SIZE[1]}").as_uri())
    np.testing.assert_array_equal(again.seg(), frames.seg())
    np.testing.assert_array_equal(again.frame_timestamps_sec, frames.frame_timestamps_sec)


def test_projection_of_a_body_centre_lands_on_that_body_in_the_render(lake: Lake) -> None:
    model: Any = load_episode_model(lake.paths, EPISODE_ID)
    state = read_telemetry_state(lake.paths.telemetry_zarr(EPISODE_ID))
    mj = import_mujoco()
    data: Any = mj.MjData(model)
    emap = build_geom_entity_map(model)
    obj = next(n for n in emap.entity_names if n.startswith("object_"))
    result = render_keyframes(EPISODE_ID, lake.paths, steps=[0])
    frames = result.keyframes
    restore_step(model, data, state, int(frames.step_index[0]))
    view = camera_view(model, data, CAM, width=SIZE[0], height=SIZE[1])
    centre = np.array(data.xpos[int(model.body(obj).id)], dtype=np.float64)
    u, v, depth = view.project(centre)
    row, col = pixel_to_index(float(u), float(v), SIZE[1], SIZE[0])
    seg = frames.seg()[0]
    names = emap.entity_index_image(seg)
    assert emap.entity_names[int(names[row, col])] == obj  # signs hold against real OpenGL
    # the stored depth at that pixel is the object's surface: close to the centre depth, and the
    # lifted point lies on the object (within its size)
    surface_m = float(depth_mm_to_m(frames.depth_mm()[0])[row, col])
    assert abs(surface_m - float(depth)) < 0.08
    lifted = view.lift(float(u), float(v), surface_m)
    assert float(np.linalg.norm(lifted - centre)) < 0.08


def test_resolution_ablation_640x480_renders_a_bigger_set(lake: Lake) -> None:
    result = render_keyframes(EPISODE_ID, lake.paths, steps=[0], width=640, height=480)
    frames = result.keyframes
    assert frames.seg().shape == (1, 480, 640) and frames.rgb(0).shape == (480, 640, 3)
    assert er_dir(lake, f"{CAM}_640x480").is_dir()
    # the same scene at twice the size: the object entity is present at both sizes
    small = render_keyframes(EPISODE_ID, lake.paths, steps=[0]).keyframes
    model: Any = load_episode_model(lake.paths, EPISODE_ID)
    emap = build_geom_entity_map(model)
    obj = next(n for n in emap.entity_names if n.startswith("object_"))
    assert bool(emap.entity_mask(frames.seg()[0], obj).any())
    assert bool(emap.entity_mask(small.seg()[0], obj).any())


def test_t0_only(lake: Lake) -> None:
    _, (time_sec, _), _ = stored_frames(lake)
    result = render_keyframes(EPISODE_ID, lake.paths, times_sec=[0.0], width=160, height=120)
    frames = result.keyframes
    assert frames.step_index.tolist() == [0]
    assert frames.frame_timestamps_sec.tolist() == [float(time_sec[0])]


# -------------------------------------------------------------- atomic publish and resumability
def test_second_identical_call_is_a_noop_and_a_superset_extends_the_set(lake: Lake) -> None:
    kw: dict[str, Any] = {"width": 200, "height": 150}
    first = render_keyframes(EPISODE_ID, lake.paths, steps=[0, 100], **kw)
    assert first.rendered
    base = er_dir(lake, f"{CAM}_200x150")
    before = {p.name: p.stat().st_mtime_ns for p in base.iterdir()}
    again = render_keyframes(EPISODE_ID, lake.paths, steps=[100], **kw)
    assert not again.rendered and again.worker_pid is None  # nothing spawned: already covered
    assert {p.name: p.stat().st_mtime_ns for p in base.iterdir()} == before
    older = first.keyframes.seg()
    wider = render_keyframes(EPISODE_ID, lake.paths, steps=[50, 100], **kw)
    assert wider.rendered
    assert wider.keyframes.step_index.tolist() == [0, 50, 100]  # union, ascending
    assert wider.keyframes.seg().shape[0] == 3
    np.testing.assert_array_equal(wider.keyframes.seg()[[0, 2]], older)  # deterministic re-render
    assert not any(p.name.endswith(".tmp") for p in base.parent.iterdir())


def test_killed_worker_publishes_nothing_and_a_retry_resumes(lake: Lake) -> None:
    episode_dir = local_path_from_uri(lake.paths.episode_dir(EPISODE_ID))
    (episode_dir / "er_frames").mkdir(exist_ok=True)
    (episode_dir / "er_frames" / ".deadbeef.tmp").mkdir()
    target = er_dir(lake, f"{CAM}_96x72")
    with pytest.raises(KeyframeError, match="deadline"):
        render_keyframes(
            EPISODE_ID,
            lake.paths,
            steps=[0],
            width=96,
            height=72,
            deadline_base_sec=0.05,
            per_frame_sec=0.0,
        )
    assert not target.exists()  # nothing half-written is visible
    ok = render_keyframes(EPISODE_ID, lake.paths, steps=[0], width=96, height=72)
    assert ok.rendered and (target / "meta.json").is_file()
    assert not (episode_dir / "er_frames" / ".deadbeef.tmp").exists()  # swept


def test_a_failing_request_does_not_block_the_others(lake: Lake) -> None:
    batch = render_keyframes_batch(
        [
            KeyframeRequest(EPISODE_ID, camera="no_such_cam", steps=(0,), width=64, height=48),
            KeyframeRequest(EPISODE_ID, camera=CAM, steps=(0,), width=64, height=48),
        ],
        lake.paths,
    )
    assert len(batch.results) == 1 and batch.results[0].keyframes.camera == CAM
    assert list(batch.failures) == [f"{EPISODE_ID}/no_such_cam_64x48"]
    assert "no_such_cam" in next(iter(batch.failures.values()))
    assert not er_dir(lake, "no_such_cam_64x48").exists()


# ------------------------------------------------------------------------------- invariants 5, 10
class SpyRenderer:
    def __init__(self, spy: SpyMujoco, real: Any) -> None:
        self._spy, self._real = spy, real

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
    def __init__(self) -> None:
        self._mj = import_mujoco()
        self.events: list[tuple[str, int]] = []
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


def test_forward_precedes_every_update_scene_and_the_renderer_is_closed(lake: Lake) -> None:
    spy = SpyMujoco()
    frames = render_keyframe_set(
        EPISODE_ID,
        lake.paths,
        steps=[0, 7, 300],
        camera=CAM,
        width=80,
        height=60,
        mujoco_module=spy,
    )
    names = [e for e, _ in spy.events]
    assert frames.step_index.tolist() == [0, 7, 300]
    assert names.count("forward") == names.count("update_scene") == 3
    assert names.count("render") == 3 * 3  # rgb, depth, segmentation per frame
    for i, name in enumerate(names):
        if name == "update_scene":
            assert names[i - 1] == "forward"
    assert names[0] in {"renderer_open", "forward"} and names[-1] == "renderer_close"
    assert {tid for _, tid in spy.events} == {threading.main_thread().ident}


def test_state_restore_matches_the_stored_state(lake: Lake) -> None:
    """The keyframe worker and a plain restore agree on the replayed step (data.time = stored)."""
    model: Any = load_episode_model(lake.paths, EPISODE_ID)
    state: TelemetryState = read_telemetry_state(lake.paths.telemetry_zarr(EPISODE_ID))
    mj = import_mujoco()
    data: Any = mj.MjData(model)
    restore_step(model, data, state, 123)
    assert float(data.time) == float(state.time_sec[123])
