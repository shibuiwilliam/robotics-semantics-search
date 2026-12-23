"""Pass 0 (ADR-0023 A-22): scene facts, slot planning and resumability, without a GL context.

The render itself runs in a spawned worker and is covered by ``tests/sim_smoke/test_er_planned.py``;
here ``prepare_slot`` (scene, initial state, ``mj_forward``, facts: no renderer) is tested, and the
parent side of ``run_pass0`` with ``run_shards`` replaced by a stub.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.sim import pass0
from robosearch.sim._pass0.facts import FACTS_FILE, SceneFacts, slot_key_sha256
from robosearch.sim._pass0.render import render_slot
from robosearch.sim._pass1.episode import EpisodeJob, plan_episode_layout, scenario_context
from robosearch.sim._pass2.keyframes import er_frames_uri
from robosearch.sim.pass0 import (
    Pass0Error,
    pass0_done,
    pass0_slots,
    prepare_slot,
    read_scene_facts,
    run_pass0,
)
from robosearch.storage.uri import join, write_bytes
from tests.unit.sim._er_plan_support import er_config, lake_paths, slot_jobs

pytestmark = pytest.mark.unit

CAMERA = "third_person_cam"


def _prepare(job: EpisodeJob, config: Any, key: str = "a" * 64) -> pass0.PreparedSlot:
    return prepare_slot(job, config, camera=CAMERA, width=320, height=240, slot_key=key)


# ---------------------------------------------------------------------------------- facts
@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack", "cluttered_pick"])
def test_facts_hold_the_true_scene_of_the_slot(task: str) -> None:
    config = er_config(task, 2)
    for job in slot_jobs(config):
        facts = _prepare(job, config).facts
        layout = plan_episode_layout(scenario_context(config).resolve(job.params), job.seed).layout
        assert (facts.episode_id, facts.slot_index, facts.seed) == (
            job.episode_id,
            job.index,
            job.seed,
        )
        assert (facts.robot_model, facts.task_type) == (
            job.params["robot_model"],
            job.params["task_type"],
        )
        assert facts.target.name == layout.target.body == f"object_{facts.target_shape}"
        assert facts.target.pos_m == pytest.approx(layout.target.pos_m, abs=1e-6)
        assert facts.place.target == layout.place_target
        if layout.place_xy_m is None:
            assert facts.place.xy_m is None
        else:
            assert facts.place.xy_m == pytest.approx(layout.place_xy_m)
            assert facts.place.height_m == pytest.approx(layout.place_height_m)
        assert {e.name for e in facts.entities} == {layout.target.body} | {
            p.name for p in layout.parts
        }
        for part in layout.parts:
            e = facts.entity(part.name)
            assert e is not None and e.kind == part.kind and e.shape == part.shape
            assert e.pos_m == pytest.approx(
                part.pos_m, abs=1e-6
            )  # statics exactly, free parts rounded
        assert facts.table_top_z_m == pytest.approx(0.4)
        # every entity has geoms (so a stored segmentation frame becomes entity masks)
        assert all(facts.entity_geom_ids[e.name] for e in facts.entities)
        assert facts.entity_geom_ids["robot"]
        ids = [i for ids in facts.entity_geom_ids.values() for i in ids]
        assert len(ids) == len(set(ids))  # a geom belongs to one entity


def test_facts_describe_the_camera_at_the_render_size() -> None:
    config = er_config("bin_place", 1)
    cam = _prepare(slot_jobs(config)[0], config).facts.camera
    assert (cam.name, cam.width, cam.height) == (CAMERA, 320, 240)
    assert cam.fovy_deg == pytest.approx(45.0)
    rot = np.asarray(cam.rotation_world_from_camera).reshape(3, 3)
    assert rot.T @ rot == pytest.approx(np.eye(3), abs=1e-9)  # a rotation
    # the camera looks along its own -z: towards the robot and down at the table
    forward = -rot[:, 2]
    assert forward[0] < 0.0 and forward[2] < 0.0


def test_facts_are_canonical_and_deterministic() -> None:
    config = er_config("shelf_place", 1)
    job = slot_jobs(config)[0]
    a, b = _prepare(job, config), _prepare(job, config)
    assert a.facts.canonical_bytes() == b.facts.canonical_bytes()
    data = a.facts.canonical_bytes()
    assert data.endswith(b"\n") and data.count(b"\n") == 1
    text = data.decode("utf-8")
    assert "/Users" not in text and "NaN" not in text
    assert SceneFacts.from_bytes(data) == a.facts
    assert json.loads(text)["schema"] == "pass0-scene-facts-v1"
    with pytest.raises(ValueError):
        SceneFacts.from_bytes(b"{not json")


def test_the_initial_state_is_the_float32_state_pass_1_stores() -> None:
    config = er_config("bin_place", 1)
    prepared = _prepare(slot_jobs(config)[0], config)
    data = prepared.data
    assert float(data.time) == 0.0
    for name in ("qpos", "qvel", "ctrl"):
        arr = np.asarray(getattr(data, name), dtype=np.float64)
        assert np.array_equal(arr, arr.astype(np.float32).astype(np.float64)), name
    assert float(np.max(np.abs(data.qvel))) == 0.0


def test_the_slot_key_follows_every_input_of_the_frame() -> None:
    def key(identity: dict[str, Any], episode_id: str, seed: int, params: dict[str, Any]) -> str:
        return slot_key_sha256(
            config_identity=identity, episode_id=episode_id, seed=seed, params=params
        )

    base = key({"a": 1}, "e", 1, {})
    assert base == key({"a": 1}, "e", 1, {})
    others = (
        key({"a": 2}, "e", 1, {}),
        key({"a": 1}, "f", 1, {}),
        key({"a": 1}, "e", 2, {}),
        key({"a": 1}, "e", 1, {"x": 1.0}),
    )
    assert base not in others and len(set(others)) == 4


def test_an_unknown_camera_is_a_value_error() -> None:
    config = er_config("bin_place", 1)
    with pytest.raises(ValueError, match="camera"):
        prepare_slot(
            slot_jobs(config)[0],
            config,
            camera="no_such_cam",
            width=320,
            height=240,
            slot_key="a" * 64,
        )


def test_rendering_is_refused_off_the_main_thread(tmp_path: Path) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    errors: list[BaseException] = []

    def target() -> None:
        try:
            render_slot(
                job,
                config,
                lake_paths(tmp_path),
                camera=CAMERA,
                width=320,
                height=240,
                slot_key="a" * 64,
            )
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert "main thread" in str(errors[0])
    assert not (tmp_path / "lake").exists()


# --------------------------------------------------------------------------------- planning
def test_pass0_slots_validates_indices() -> None:
    config = er_config("bin_place", 4)
    assert [j.index for j in pass0_slots(config)] == [0, 1, 2, 3]
    assert [j.index for j in pass0_slots(config, [3, 1])] == [1, 3]  # slot order
    with pytest.raises(Pass0Error, match="outside"):
        pass0_slots(config, [4])
    with pytest.raises(Pass0Error, match="outside"):
        pass0_slots(config, [-1])
    with pytest.raises(Pass0Error, match="duplicate"):
        pass0_slots(config, [1, 1])


def test_run_pass0_validates_its_parameters(tmp_path: Path) -> None:
    config = er_config("bin_place", 1)
    with pytest.raises(ValueError, match="max_workers"):
        run_pass0(config, lake_paths(tmp_path), max_workers=0)
    with pytest.raises(ValueError, match="deadline_base_sec"):
        run_pass0(config, lake_paths(tmp_path), deadline_base_sec=0.0)


# ------------------------------------------------------------------------- resumability
def _fabricate_outputs(tmp_path: Path, job: EpisodeJob, config: Any, *, key: str) -> None:
    """The files a finished worker leaves (without rendering): facts and a committed set."""
    paths = lake_paths(tmp_path)
    facts = _prepare(job, config, key).facts
    write_bytes(join(paths.er_frames_dir(job.episode_id), FACTS_FILE), facts.canonical_bytes())
    uri = er_frames_uri(paths, job.episode_id, CAMERA, 320, 240)
    meta = {
        "format": "er-keyframes-v1",
        "episode_id": job.episode_id,
        "camera": CAMERA,
        "width": 320,
        "height": 240,
        "n_frames": 1,
        "slot_key_sha256": key,  # published with the set (ADR-0023 A-32)
    }
    write_bytes(join(uri, "meta.json"), json.dumps(meta).encode())
    stamps = {"frame_timestamps_sec": [0.0], "step_index": [0]}
    write_bytes(join(uri, "frame_timestamps_sec.json"), json.dumps(stamps).encode())


def _key(config: Any, job: EpisodeJob) -> str:
    return slot_key_sha256(
        config_identity=config.identity(),
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
    )


def test_a_finished_fresh_slot_costs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = er_config("bin_place", 2)
    jobs = slot_jobs(config)
    paths = lake_paths(tmp_path)
    assert read_scene_facts(paths, jobs[0].episode_id) is None
    assert not pass0_done(paths, jobs[0], slot_key=_key(config, jobs[0]))
    for job in jobs:
        _fabricate_outputs(tmp_path, job, config, key=_key(config, job))
        assert pass0_done(paths, job, slot_key=_key(config, job))

    def no_spawn(*_args: object, **_kwargs: object) -> list[object]:
        raise AssertionError("a finished slot must not start a worker")

    monkeypatch.setattr(pass0, "run_shards", no_spawn)
    batch = run_pass0(config, paths)
    assert [r.slot_index for r in batch.results] == [0, 1]
    assert all(not r.rendered and r.worker_pid is None for r in batch.results)
    assert batch.failures == {} and batch.reports == ()
    assert all(
        r.keyframes_uri.endswith("er_frames/third_person_cam_320x240") for r in batch.results
    )


def test_a_stale_or_incomplete_slot_is_rendered_again(tmp_path: Path) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    _fabricate_outputs(tmp_path, job, config, key="b" * 64)  # facts of another configuration
    assert not pass0_done(paths, job, slot_key=_key(config, job))
    assert not pass0_done(paths, job, slot_key="b" * 64, width=640, height=480)  # other size
    fresh = tmp_path / "second"
    _fabricate_outputs(fresh, job, config, key=_key(config, job))
    (fresh / "lake" / "episodes" / job.episode_id / "er_frames" / FACTS_FILE).unlink()
    assert not pass0_done(lake_paths(fresh), job, slot_key=_key(config, job))  # no facts


def test_failures_are_reported_per_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = er_config("bin_place", 2)
    jobs = slot_jobs(config)

    def fake_run_shards(shards: list[Any], _target: Any, **kwargs: Any) -> list[Any]:
        on_message = kwargs["on_message"]
        for shard in shards:
            on_message(shard.shard_id, ("ok", jobs[0].episode_id))
            on_message(shard.shard_id, ("error", jobs[1].episode_id, "ValueError: boom"))
        return []

    monkeypatch.setattr(pass0, "run_shards", fake_run_shards)
    batch = run_pass0(config, lake_paths(tmp_path), max_workers=1)
    assert [r.episode_id for r in batch.results] == [jobs[0].episode_id]
    assert batch.results[0].rendered
    assert batch.failures == {jobs[1].episode_id: "ValueError: boom"}
