"""P7-E1 smoke test of the ER agent attempt runner on a REAL GL context (marker ``sim``).

One franka ``pick_and_place`` scene is attempted by ``SpawnedAttemptRunner`` (a spawned worker:
physics of the whole scripted controller, four 320 x 240 frames of ``third_person_cam``, the sealed
outcome). Run under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/sim_smoke/test_attempt.py -q -p no:cacheprovider

What is pinned (ADR-0023 A-18, A-21): the renderer only ever runs in the spawned worker (the test
process renders nothing); the frame times are stored ``time`` values of the attempt at the four
targets ``0, T/3, 2T/3, T`` (invariant 2); the sealed file holds the physics outcome and the client
result holds none of it; the same scene and knobs give identical frames and an identical sealed file
in a fresh lake (determinism); a committed attempt is reused without spawning; the reference run
(arm S) is physics only.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import JsonValue

from robosearch.schemas.er import RunAttemptArgs
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.sim._attempt.rollout import run_rollout
from robosearch.sim.attempt import (
    ATTEMPT_CAMERA,
    ATTEMPT_FRAME_COUNT,
    ATTEMPT_HEIGHT,
    ATTEMPT_WIDTH,
    AttemptResult,
    AttemptScene,
    SpawnedAttemptRunner,
    attempt_key_for,
    draw_scene,
    initial_frame_key_for,
)
from robosearch.storage.agent_store import SealedOutcomeVault
from robosearch.storage.lake_paths import LakePaths

pytestmark = pytest.mark.sim

TIMESTEP = 0.002
ARGS = RunAttemptArgs(
    grasp_strength=0.9, approach_speed_mps=0.3, lift_speed_mps=0.2, ik_gain_per_sec=6.0
)


@dataclass(frozen=True)
class Task:
    scene: dict[str, JsonValue]
    params_sha256: str


def _task() -> tuple[Task, AttemptScene]:
    rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, 0)))
    scene = draw_scene("pick_and_place", "franka_panda", rng)
    return Task(scene.to_json_object(), scene.params_sha256()), scene  # type: ignore[arg-type]


def _lake(tmp_path: Path, name: str) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / name))


def _tree_digest(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_attempt_in_a_spawned_worker(tmp_path: Path) -> None:
    task, scene = _task()
    lake = _lake(tmp_path, "lake-a")
    runner = SpawnedAttemptRunner(lake, deadline_sec=900.0)

    result = runner.run(task, ARGS, attempt_index=2)

    # --- frames: four, labelled, 320 x 240 RGB, not all the same picture
    assert not result.cached
    assert [f.label for f in result.frames] == ["A2F0", "A2F1", "A2F2", "A2F3"]
    assert len(result.frames) == ATTEMPT_FRAME_COUNT
    for frame in result.frames:
        assert frame.image.shape == (ATTEMPT_HEIGHT, ATTEMPT_WIDTH, 3)
        assert frame.image.dtype == np.uint8
        assert frame.camera == ATTEMPT_CAMERA
        assert not frame.image.flags.writeable
    assert len({f.image_sha256 for f in result.frames}) >= 3  # the scene moves
    assert not np.array_equal(result.frames[0].image, result.frames[-1].image)

    # --- times: exact stored values of the attempt's own time axis (invariant 2)
    reference = run_rollout(scene, (0.9, 0.3, 0.2, 6.0))  # physics only: no GL in this process
    axis = reference.state.time_sec
    times = np.asarray(result.frame_times_sec)
    assert bool(np.isin(times, axis).all())
    duration = float(axis[-1])
    assert times[0] == 0.0 and times[-1] == duration
    for k, t in enumerate(times):
        assert abs(t - duration * k / 3.0) <= TIMESTEP / 2 + 1e-12

    # --- the sealed file holds the outcome, the result holds none of it
    key = attempt_key_for(task, ARGS)
    assert result.attempt_key == key
    outcome = SealedOutcomeVault(lake).reveal(key)
    assert outcome == reference.outcome
    assert outcome.duration_sec == duration
    blob = (
        pickle.dumps(result)
        + json.dumps({"times": list(result.frame_times_sec), "key": result.attempt_key}).encode()
    )
    # the duration is visible by design (the last frame time is T, A-21); the verdict is not
    secrets = ["task_success", "failure_mode", "duration_sec"]
    if outcome.failure_mode.value != "none":
        secrets.append(outcome.failure_mode.value)
    for secret in secrets:
        assert secret.encode() not in blob
    attempt_dir = local_path_from_uri(lake.agent_attempt_frames(key, ATTEMPT_WIDTH, ATTEMPT_HEIGHT))
    meta = (attempt_dir / "meta.json").read_text()
    assert "failure_mode" not in meta and "task_success" not in meta

    # --- a committed attempt is reused: nothing is spawned (the seam would fail loudly)
    def forbidden(payload: Any, send: Any) -> None:
        raise AssertionError("a committed attempt must not spawn a worker")

    cached = SpawnedAttemptRunner(lake, worker_target=forbidden).run(task, ARGS, attempt_index=3)
    assert cached.cached and cached.frame_sha256s == result.frame_sha256s
    assert cached.frames[0].label == "A3F0"


def test_same_scene_and_knobs_are_deterministic_across_lakes(tmp_path: Path) -> None:
    task, _ = _task()
    results: list[AttemptResult] = []
    roots: list[Path] = []
    for name in ("lake-1", "lake-2"):
        lake = _lake(tmp_path, name)
        results.append(SpawnedAttemptRunner(lake, deadline_sec=900.0).run(task, ARGS))
        roots.append(local_path_from_uri(lake.root))
    first, second = results
    assert first.attempt_key == second.attempt_key
    assert first.frame_sha256s == second.frame_sha256s
    assert first.frame_times_sec == second.frame_times_sec
    key = first.attempt_key
    assert (
        _tree_digest(roots[0] / "agent_sealed")[f"{key}.json"]
        == (_tree_digest(roots[1] / "agent_sealed")[f"{key}.json"])
    )
    # frames and sealed outcome are byte-identical in the two lakes except the render provenance
    png = {n: b for n, b in _tree_digest(roots[0] / "agent_attempts").items() if n.endswith(".png")}
    assert png == {
        n: b for n, b in _tree_digest(roots[1] / "agent_attempts").items() if n.endswith(".png")
    }


def test_other_knobs_give_another_key_and_other_frames(tmp_path: Path) -> None:
    task, _ = _task()
    lake = _lake(tmp_path, "lake")
    runner = SpawnedAttemptRunner(lake, deadline_sec=900.0)
    slow = RunAttemptArgs(
        grasp_strength=0.9, approach_speed_mps=0.1, lift_speed_mps=0.05, ik_gain_per_sec=3.0
    )
    a = runner.run(task, ARGS)
    b = runner.run(task, slow)
    assert a.attempt_key != b.attempt_key
    assert a.frame_times_sec[-1] != b.frame_times_sec[-1] or a.frame_sha256s != b.frame_sha256s


def test_reference_run_is_physics_only(tmp_path: Path) -> None:
    task, scene = _task()
    lake = _lake(tmp_path, "lake")
    runner = SpawnedAttemptRunner(lake, deadline_sec=900.0)
    key = runner.run_reference(task)
    assert key == attempt_key_for(task, None)
    outcome = SealedOutcomeVault(lake).reveal(key)
    assert outcome == run_rollout(scene, None).outcome
    attempts = local_path_from_uri(lake.root) / "agent_attempts"
    assert not attempts.exists()  # no frames were rendered


def test_initial_frame_is_byte_identical_to_f0_of_an_attempt(tmp_path: Path) -> None:
    task, _ = _task()
    lake = _lake(tmp_path, "lake")
    runner = SpawnedAttemptRunner(lake, deadline_sec=900.0)

    initial = runner.render_initial(task)
    assert initial.label == "I0" and initial.t_sec == 0.0 and initial.camera == ATTEMPT_CAMERA
    assert initial.image.shape == (ATTEMPT_HEIGHT, ATTEMPT_WIDTH, 3)
    # no rollout, no sealed outcome, no attempt directory: only the per-scene initial store
    root = local_path_from_uri(lake.root)
    assert not (root / "agent_sealed").exists() and not (root / "agent_attempts").exists()
    key = initial_frame_key_for(task)
    assert key != attempt_key_for(task, ARGS)
    store = local_path_from_uri(lake.agent_initial_frames(key, ATTEMPT_WIDTH, ATTEMPT_HEIGHT))
    assert (store / "meta.json").is_file() and (store / "frame_0.png").is_file()
    assert not (store / "frame_1.png").exists()

    # reused: a committed initial frame spawns nothing
    def forbidden(payload: Any, send: Any) -> None:
        raise AssertionError("a committed initial frame must not spawn a worker")

    cached = SpawnedAttemptRunner(lake, worker_target=forbidden).render_initial(task)
    assert cached.image_sha256 == initial.image_sha256

    # F0 of a real attempt (and of another knob list) is the same picture, PNG bytes included
    for index, args in enumerate((ARGS, ARGS.model_copy(update={"approach_speed_mps": 0.15}))):
        result = runner.run(task, args)
        assert result.frames[0].t_sec == initial.t_sec == 0.0
        assert result.frames[0].image_sha256 == initial.image_sha256, index
        attempt_dir = local_path_from_uri(
            lake.agent_attempt_frames(result.attempt_key, ATTEMPT_WIDTH, ATTEMPT_HEIGHT)
        )
        assert (attempt_dir / "frame_0.png").read_bytes() == (store / "frame_0.png").read_bytes()
        assert np.array_equal(result.frames[0].image, initial.image)
