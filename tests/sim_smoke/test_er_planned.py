"""P7-E3 smoke tests on a REAL GL context (marker ``sim``): Pass 0, ``er_planned`` replay.

Pass 0 renders the t = 0 frame of two ``bin_place`` slots in a spawned worker, Pass 1 then runs
them with the ``er_planned`` controller next to the derived ``er_frames`` entries, and the
episodes are replayed from what the catalog row holds. Run under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/sim_smoke/test_er_planned.py -q -p no:cacheprovider

What is pinned (ADR-0023 A-22): Pass 0 writes an ``er-keyframes-v1`` set with
``frame_timestamps_sec = [0.0]`` and the scene facts, only in a worker process, deterministically
and resumably; the lifted target mask lands on the true target; the later Pass 2 ``render_t0`` of
the same episode equals the Pass 0 frame byte for byte (RGB, segmentation, depth); a plan replays
to the same ``qpos`` within 1e-6 and its digest and policy id are in the episode metadata.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.schemas.er import ERPlanExec, plan_exec_sha256
from robosearch.schemas.uri import local_path_from_uri
from robosearch.sim import import_mujoco
from robosearch.sim._pass0.facts import FACTS_FILE
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob, run_episode
from robosearch.sim.camera import CameraIntrinsics, CameraPose, depth_mm_to_m, lift
from robosearch.sim.er_keyframes import KeyframeSet, read_keyframes, render_t0
from robosearch.sim.pass0 import (
    Pass0Batch,
    pass0_slots,
    read_scene_facts,
    run_pass0,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry
from tests.unit.sim._er_plan_support import er_config, job_with_plan, lake_paths

pytestmark = pytest.mark.sim

CAMERA = "third_person_cam"
N_SLOTS = 2


@dataclass
class World:
    config: Pass1Config
    jobs: list[EpisodeJob]
    root: Path
    paths: LakePaths
    batch: Pass0Batch


def _frame_bytes(frames: KeyframeSet) -> tuple[bytes, bytes, bytes]:
    """RGB PNG bytes, segmentation bytes and depth bytes of the only frame of a set."""
    return (
        frames.rgb_png(0),
        np.ascontiguousarray(frames.seg()).tobytes(),
        np.ascontiguousarray(frames.depth_mm()).tobytes(),
    )


def _set_dir(paths: LakePaths, episode_id: str) -> Path:
    return local_path_from_uri(paths.er_frames_dir(episode_id)) / f"{CAMERA}_320x240"


def _plan_from_facts(paths: LakePaths, job: EpisodeJob, *, dx: float = 0.0) -> ERPlanExec:
    facts = read_scene_facts(paths, job.episode_id)
    assert facts is not None and facts.place.xy_m is not None
    pick = facts.target.pos_m
    return ERPlanExec(
        pick_xy_m=(pick[0] + dx, pick[1]),
        place_xy_m=facts.place.xy_m,
        via_xy_m=((0.5 * (pick[0] + facts.place.xy_m[0]), 0.5 * (pick[1] + facts.place.xy_m[1])),),
    )


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    root = tmp_path_factory.mktemp("erplanned")
    config = er_config("bin_place", N_SLOTS, max_steps=None)
    paths = lake_paths(root / "a")
    jobs = pass0_slots(config)
    batch = run_pass0(config, paths, max_workers=1)
    return World(config, jobs, root, paths, batch)


def test_pass_0_renders_in_a_worker_and_publishes_set_and_facts(world: World) -> None:
    assert world.batch.failures == {}
    assert [r.slot_index for r in world.batch.results] == [0, 1]
    for result, job in zip(world.batch.results, world.jobs, strict=True):
        assert result.rendered and result.worker_pid not in (None, os.getpid())
        frames = read_keyframes(result.keyframes_uri)
        assert (frames.episode_id, frames.camera) == (job.episode_id, CAMERA)
        assert (frames.width, frames.height, frames.n_frames) == (320, 240, 1)
        assert frames.step_index.tolist() == [0]
        assert frames.frame_timestamps_sec.tolist() == [0.0]  # the exact stored time of step 0
        rgb, seg, depth = frames.rgb(0), frames.seg(), frames.depth_mm()
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8 and rgb.std() > 1.0
        assert seg.shape == (1, 240, 320) and seg.dtype == np.int32
        assert depth.shape == (1, 240, 320) and depth.dtype == np.uint16
        facts = read_scene_facts(world.paths, job.episode_id)
        assert facts is not None and facts.camera.name == CAMERA
        present = set(np.unique(seg).tolist())
        assert present & set(facts.entity_geom_ids[facts.target.name])  # the target is visible
        assert present & set(facts.entity_geom_ids["robot"])
        assert present & set(facts.entity_geom_ids["bin"])
        assert (depth[seg >= 0] > 0).all()  # every pixel with a geom has a depth
    # the episode directory holds only the derived entry (Pass 1 has not run)
    entries = {
        p.name
        for p in local_path_from_uri(world.paths.episode_dir(world.jobs[0].episode_id)).iterdir()
    }
    assert entries == {"er_frames"}


def test_pass_0_never_opens_a_renderer_in_the_calling_process(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    mj: Any = import_mujoco()

    class _Forbidden:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("mujoco.Renderer created in the calling process")

    monkeypatch.setattr(mj, "Renderer", _Forbidden)
    batch = run_pass0(world.config, lake_paths(world.root / "spy"), indices=[0], max_workers=1)
    assert batch.failures == {} and batch.results[0].rendered
    assert batch.results[0].worker_pid != os.getpid()


def test_pass_0_is_idempotent_and_resumable(world: World) -> None:
    before = {
        j.episode_id: _frame_bytes(read_keyframes(r.keyframes_uri))
        for j, r in zip(world.jobs, world.batch.results, strict=True)
    }
    facts_before = {
        j.episode_id: read_bytes(f"{world.paths.er_frames_dir(j.episode_id)}/{FACTS_FILE}")
        for j in world.jobs
    }
    again = run_pass0(world.config, world.paths)
    assert [r.rendered for r in again.results] == [False, False]  # nothing was spawned
    assert again.reports == ()
    for j, r in zip(world.jobs, again.results, strict=True):
        assert _frame_bytes(read_keyframes(r.keyframes_uri)) == before[j.episode_id]
        assert (
            read_bytes(f"{world.paths.er_frames_dir(j.episode_id)}/{FACTS_FILE}")
            == (facts_before[j.episode_id])
        )
    # a deleted slot is rendered again, to the same bytes
    shutil.rmtree(_set_dir(world.paths, world.jobs[1].episode_id))
    redo = run_pass0(world.config, world.paths)
    assert [r.rendered for r in redo.results] == [False, True]
    frames = read_keyframes(redo.results[1].keyframes_uri)
    assert _frame_bytes(frames) == before[world.jobs[1].episode_id]


def test_pass_0_is_deterministic_across_lakes(world: World) -> None:
    other = lake_paths(world.root / "b")
    batch = run_pass0(world.config, other, max_workers=1)
    assert batch.failures == {}
    for job in world.jobs:
        a = read_keyframes(f"{world.paths.er_frames_dir(job.episode_id)}/{CAMERA}_320x240")
        b = read_keyframes(f"{other.er_frames_dir(job.episode_id)}/{CAMERA}_320x240")
        assert _frame_bytes(a) == _frame_bytes(b)
        facts_a = read_bytes(f"{world.paths.er_frames_dir(job.episode_id)}/{FACTS_FILE}")
        facts_b = read_bytes(f"{other.er_frames_dir(job.episode_id)}/{FACTS_FILE}")
        assert facts_a == facts_b


def test_the_target_mask_lifts_back_to_the_true_target(world: World) -> None:
    """Facts and frame agree: the lift of the target's pixels lands on the target (A-22 lift)."""
    for job, result in zip(world.jobs, world.batch.results, strict=True):
        facts = read_scene_facts(world.paths, job.episode_id)
        assert facts is not None
        frames = read_keyframes(result.keyframes_uri)
        seg, depth = frames.seg()[0], depth_mm_to_m(frames.depth_mm()[0])
        mask = np.isin(seg, facts.entity_geom_ids[facts.target.name])
        assert int(mask.sum()) > 10
        vs, us = np.nonzero(mask)
        pose = CameraPose(
            np.asarray(facts.camera.position_m),
            np.asarray(facts.camera.rotation_world_from_camera).reshape(3, 3),
        )
        intr = CameraIntrinsics.from_fovy(facts.camera.fovy_deg, width=320, height=240)
        pts = lift(us + 0.5, vs + 0.5, depth[vs, us], pose, intr)
        assert np.isfinite(pts).all()
        xy = pts[:, :2].mean(axis=0)
        assert np.linalg.norm(xy - np.asarray(facts.target.pos_m[:2])) < 0.03
        assert abs(float(pts[:, 2].max()) - (facts.target.pos_m[2] + 0.03)) < 0.04


def test_pass_1_runs_next_to_pass_0_and_the_replay_is_exact(world: World) -> None:
    for job in world.jobs:
        plan = _plan_from_facts(world.paths, job, dx=0.01)
        planned = job_with_plan(job, plan)
        first = run_episode(planned, world.config, world.paths, run_id="erplan")
        assert first.record.controller_id == "er_planned"
        digest = plan_exec_sha256(plan)
        truth: dict[str, Any] = json.loads(read_bytes(world.paths.ground_truth(job.episode_id)))
        stored = truth["controller"]["params"]
        assert stored["er_plan_sha256"] == digest
        assert stored["policy_id"] == f"er_planned@sha256:{digest}"
        assert first.record.controller_params["er_plan"] == stored["er_plan"]
        episode_dir = local_path_from_uri(world.paths.episode_dir(job.episode_id))
        assert {p.name for p in episode_dir.iterdir()} >= {"er_frames", "telemetry.zarr"}
        # replay from the stored controller_params in another lake, no plan record, no API
        replay_lake = lake_paths(world.root / f"replay-{job.index}")
        replay = EpisodeJob(
            job.index,
            job.episode_id,
            job.seed,
            dict(job.params),
            er_plan=stored["er_plan"],
            er_plan_sha256=stored["er_plan_sha256"],
        )
        run_episode(replay, world.config, replay_lake, run_id="erplan")
        with (
            open_telemetry(world.paths.telemetry_zarr(job.episode_id)) as a,
            open_telemetry(replay_lake.telemetry_zarr(job.episode_id)) as b,
        ):
            qa = np.asarray(a.read_array("qpos"), dtype=np.float64)
            qb = np.asarray(b.read_array("qpos"), dtype=np.float64)
        assert qa.shape == qb.shape and qa.shape[0] > 1000
        assert float(np.max(np.abs(qa - qb))) <= 1e-6


def test_the_pass_2_t0_render_equals_the_pass_0_frame_byte_for_byte(world: World) -> None:
    """A-22: the Pass 2 ``render_t0`` of an executed episode equals its Pass 0 segmentation."""
    for job, result in zip(world.jobs, world.batch.results, strict=True):
        pass0_bytes = _frame_bytes(read_keyframes(result.keyframes_uri))
        shutil.rmtree(_set_dir(world.paths, job.episode_id))  # force a real re-render
        rendered = render_t0(job.episode_id, world.paths)
        assert rendered.rendered and rendered.worker_pid != os.getpid()
        frames = rendered.keyframes
        assert frames.frame_timestamps_sec.tolist() == [0.0]
        assert _frame_bytes(frames) == pass0_bytes  # RGB, segmentation and depth
        # restore the Pass 0 outputs' state for the remaining tests: facts are untouched
        assert read_scene_facts(world.paths, job.episode_id) is not None
