"""Unit tests of the ER agent attempt client ``robosearch.sim.attempt`` (ADR-0023 A-18, A-21).

No renderer: the spawn path runs fake workers (``_fake_attempt_workers``) that write what the real
worker writes, so spawn, read-back, errors, the deadline and the cache are exercised for real
processes; the physics core has its own file (``test_attempt_rollout.py``) and the real render is
in ``tests/sim_smoke/test_attempt.py``.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import JsonValue

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome, RunAttemptArgs, canonical_json_bytes
from robosearch.schemas.uri import local_path_from_uri, uri_from_local_path
from robosearch.sim._attempt.spec import (
    ATTEMPT_TASK_TYPES,
    KNOB_ORDER,
    attempt_key,
    frame_targets,
    initial_frame_key,
    rgb_sha256,
)
from robosearch.sim.attempt import (
    AttemptFrame,
    AttemptInputError,
    AttemptResult,
    AttemptRunError,
    AttemptScene,
    SpawnedAttemptRunner,
    attempt_key_for,
    draw_scene,
    initial_frame_key_for,
    load_attempt_frames,
)
from robosearch.storage.agent_store import SealedOutcomeVault
from robosearch.storage.lake_paths import LakePaths
from tests.unit.sim import _fake_attempt_workers as fake

pytestmark = pytest.mark.unit

ARGS = RunAttemptArgs(
    grasp_strength=0.9, approach_speed_mps=0.3, lift_speed_mps=0.2, ik_gain_per_sec=6.0
)


@dataclass(frozen=True)
class Task:
    scene: dict[str, JsonValue]
    params_sha256: str


def _scene(
    index: int = 0, task_type: str = "pick_and_place", robot: str = "franka_panda"
) -> AttemptScene:
    rng = np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(10, index)))
    return draw_scene(task_type, robot, rng)


def _task(scene: AttemptScene | None = None) -> Task:
    scene = scene or _scene()
    return Task(scene.to_json_object(), scene.params_sha256())  # type: ignore[arg-type]


def _lake(tmp_path: Path) -> LakePaths:
    return LakePaths(root=uri_from_local_path(tmp_path / "lake"))


# --------------------------------------------------------------------------------- the process rule
def test_the_client_never_imports_mujoco_the_vault_or_a_model_layer() -> None:
    code = (
        "import sys, robosearch.sim.attempt\n"
        "bad = [m for m in ('mujoco', 'glfw', 'robosearch.storage.agent_store', "
        "'robosearch.providers', 'robosearch.agentic', 'robosearch.sim._attempt.worker', "
        "'robosearch.sim._attempt.rollout', 'robosearch.sim._attempt.render', "
        "'robosearch.sim.scenario') if m in sys.modules]\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_spawn_target_is_a_mujoco_free_trampoline() -> None:
    code = (
        "import sys, robosearch.sim._attempt.entry\nsys.exit(1 if 'mujoco' in sys.modules else 0)\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


# ------------------------------------------------------------------------------------------ scenes
def test_draw_scene_is_a_pure_function_of_the_generator() -> None:
    assert _scene(3) == _scene(3)
    assert _scene(3).params_sha256() == _scene(3).params_sha256()
    assert _scene(3) != _scene(4)
    assert _scene(3).episode_seed != _scene(4).episode_seed


@pytest.mark.parametrize("task_type", ATTEMPT_TASK_TYPES)
def test_every_scenario_can_be_drawn_for_both_robots(task_type: str) -> None:
    for robot in ("franka_panda", "ur5e_2f85"):
        scene = _scene(1, task_type, robot)
        assert (scene.task_type, scene.robot_model) == (task_type, robot)
        assert scene.target_shape in {"box", "cylinder", "sphere", "capsule", "ellipsoid"}


def test_the_task_type_list_is_the_phase_6_scenarios_in_name_order() -> None:
    from robosearch.sim.scenario import SCENARIO_TASK_TYPES

    assert tuple(sorted(SCENARIO_TASK_TYPES)) == ATTEMPT_TASK_TYPES


def test_draw_scene_rejects_unknown_inputs() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="unknown task_type"):
        draw_scene("juggling", "franka_panda", rng)
    with pytest.raises(ValueError, match="cannot be sampled"):
        draw_scene("pick_and_place", "no_such_robot", rng)


def test_scene_digests_and_json_round_trip() -> None:
    scene = _scene(2)
    again = AttemptScene.model_validate(json.loads(scene.canonical_json()))
    assert again == scene and again.params_sha256() == scene.params_sha256()
    assert scene.to_json_object()["schema"] == "er-attempt-scene-v1"
    # the digest of the sampler row alone is what a corpus episode's sampled_params digests to
    import hashlib

    assert (
        scene.sampled_params_sha256()
        == hashlib.sha256(canonical_json_bytes(dict(scene.params))).hexdigest()
    )
    assert scene.sampled_params_sha256() != scene.params_sha256()


def test_scene_validation_is_closed() -> None:
    scene = _scene()
    body = scene.to_json_object()
    for bad in (
        {**body, "extra": 1},
        {**body, "episode_seed": -1},
        {**body, "params": {k: v for k, v in scene.params.items() if k != "target_object"}},
        {**body, "params": {**scene.params, "task_type": "juggling"}},
        {**body, "params": {**scene.params, "gravity_mps2": float("nan")}},
    ):
        with pytest.raises(ValueError):
            AttemptScene.model_validate(bad)


# --------------------------------------------------------------------------------------- the key
def test_attempt_key_is_a_function_of_scene_and_knobs_only() -> None:
    scene = _scene()
    key = attempt_key(scene.params_sha256(), ARGS)
    assert key == attempt_key(scene.params_sha256(), ARGS)
    other_knob = ARGS.model_copy(update={"lift_speed_mps": 0.21})
    assert attempt_key(scene.params_sha256(), other_knob) != key
    assert attempt_key(_scene(1).params_sha256(), ARGS) != key
    assert attempt_key(scene.params_sha256(), None) not in {key}  # the reference run
    for name in KNOB_ORDER:
        changed = ARGS.model_copy(update={name: getattr(ARGS, name) * 0.99})
        assert attempt_key(scene.params_sha256(), changed) != key


def test_attempt_key_does_not_equal_or_encode_an_outcome() -> None:
    scene = _scene()
    key = attempt_key(scene.params_sha256(), ARGS)
    import hashlib

    for success, mode in [(True, FailureMode.none)] + [
        (False, m) for m in FailureMode if m.value != "none"
    ]:
        outcome = ERAttemptOutcome(task_success=success, failure_mode=mode, duration_sec=10.0)
        body = canonical_json_bytes(outcome.model_dump(mode="json"))
        assert key not in {
            hashlib.sha256(body).hexdigest(),
            hashlib.sha256(body + b"\n").hexdigest(),
        }
    # the key function has no outcome input and reads no file: it is the same whatever is sealed
    assert attempt_key_for(_task(scene), ARGS) == key


def test_frame_targets_are_the_four_thirds() -> None:
    assert frame_targets(9.0) == (0.0, 3.0, 6.0, 9.0)
    assert len(frame_targets(10.628)) == 4 and frame_targets(0.0) == (0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        frame_targets(float("nan"))


def test_rgb_sha256_is_the_er_frame_formula() -> None:
    from robosearch.providers.base import ERFrame

    image = np.arange(8 * 6 * 3, dtype=np.uint8).reshape(8, 6, 3)
    frame = ERFrame(image=image, t_sec=0.0, camera="third_person_cam", label="A1F0")
    assert rgb_sha256(image) == frame.image_sha256
    assert AttemptFrame(image, 0.0, "third_person_cam", "A1F0").image_sha256 == frame.image_sha256


# ----------------------------------------------------------------------------------- bad inputs
def _forbidden(payload: Any, send: Any) -> None:
    raise AssertionError("no worker may be spawned for a caller mistake")


def test_out_of_bounds_knobs_are_rejected_before_anything_runs(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=_forbidden)
    for name, value in (
        ("grasp_strength", 1.5),
        ("approach_speed_mps", 0.01),
        ("lift_speed_mps", 2.0),
        ("ik_gain_per_sec", 0.5),
        ("grasp_strength", float("nan")),
    ):
        bad = ARGS.model_copy(update={name: value})  # model_copy does not validate
        with pytest.raises(AttemptInputError):
            runner.run(_task(), bad)
    with pytest.raises(AttemptInputError):
        attempt_key_for(_task(), ARGS.model_copy(update={"grasp_strength": -1.0}))


def test_a_task_whose_digest_or_scene_is_wrong_is_rejected(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=_forbidden)
    scene = _scene()
    with pytest.raises(AttemptInputError, match="params_sha256"):
        runner.run(Task(scene.to_json_object(), "0" * 64), ARGS)  # type: ignore[arg-type]
    with pytest.raises(AttemptInputError, match="invalid scene"):
        runner.run(Task({"schema": "er-attempt-scene-v1", "seed": 1}, "0" * 64), ARGS)
    with pytest.raises(AttemptInputError):
        runner.run_reference(Task({}, "0" * 64))


def test_runner_arguments_are_validated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="deadline"):
        SpawnedAttemptRunner(_lake(tmp_path), deadline_sec=0.0)
    with pytest.raises(ValueError, match="width"):
        SpawnedAttemptRunner(_lake(tmp_path), width=1)


# ------------------------------------------------------------------- the real spawn, fake worker
def test_a_spawned_worker_result_is_frames_and_a_key_only(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    runner = SpawnedAttemptRunner(lake, worker_target=fake.good)
    task = _task()
    result = runner.run(task, ARGS, attempt_index=2)

    assert isinstance(result, AttemptResult) and not result.cached
    assert result.attempt_key == attempt_key_for(task, ARGS)
    assert [f.label for f in result.frames] == ["A2F0", "A2F1", "A2F2", "A2F3"]
    assert result.frame_times_sec == fake.FRAME_TIMES
    assert all(f.image.shape == (240, 320, 3) for f in result.frames)
    assert all(not f.image.flags.writeable for f in result.frames)
    assert result.frame_sha256s == tuple(rgb_sha256(f.image) for f in result.frames)

    # the sealed file exists and holds the (fake) outcome; the result does not
    outcome = SealedOutcomeVault(lake).reveal(result.attempt_key)
    assert outcome.failure_mode is fake.FAKE_FAILURE_MODE
    _assert_no_outcome(result, outcome)


def _walk(value: object, seen: set[int] | None = None) -> list[object]:
    """Every object reachable through dataclass fields, slots, containers and ``__dict__``."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return []
    seen.add(id(value))
    found: list[object] = [value]
    children: list[object] = []
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        children = [getattr(value, f.name) for f in dataclasses.fields(value)]
    elif isinstance(value, dict):
        children = [*value.keys(), *value.values()]  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    elif isinstance(value, (list, tuple, set, frozenset)):
        children = list(value)  # pyright: ignore[reportUnknownArgumentType]
    elif hasattr(value, "__dict__"):
        children = list(vars(value).values())
    for child in children:
        found.extend(_walk(child, seen))
    return found


def _assert_no_outcome(result: AttemptResult, outcome: ERAttemptOutcome) -> None:
    # by field walk: no outcome object, no field of that name, no outcome string value
    names = {f.name for f in dataclasses.fields(result)}
    assert not {"outcome", "task_success", "failure_mode", "duration_sec"} & names
    reachable = _walk(result)
    assert not any(isinstance(o, ERAttemptOutcome | FailureMode) for o in reachable)
    strings = [o for o in reachable if isinstance(o, str)]
    assert not any(outcome.failure_mode.value in s for s in strings)
    floats = [o for o in reachable if isinstance(o, float)]
    assert outcome.duration_sec not in floats
    # by bytes: pickled and as JSON
    pickled = pickle.dumps(result)
    as_json = json.dumps(
        {
            "frames": [
                {"label": f.label, "t_sec": f.t_sec, "camera": f.camera, "sha": f.image_sha256}
                for f in result.frames
            ],
            "attempt_key": result.attempt_key,
        }
    ).encode()
    for blob in (pickled, as_json):
        for secret in (
            outcome.failure_mode.value,
            "task_success",
            "failure_mode",
            repr(outcome.duration_sec),
        ):
            assert secret.encode() not in blob, secret


def test_a_committed_attempt_is_reused_and_relabelled_without_a_worker(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    task = _task()
    first = SpawnedAttemptRunner(lake, worker_target=fake.good).run(task, ARGS, attempt_index=1)
    again = SpawnedAttemptRunner(lake, worker_target=_forbidden).run(task, ARGS, attempt_index=3)
    assert again.cached and again.attempt_key == first.attempt_key
    assert again.frame_sha256s == first.frame_sha256s
    assert [f.label for f in again.frames] == ["A3F0", "A3F1", "A3F2", "A3F3"]
    stored = load_attempt_frames(lake, first.attempt_key, attempt_index=2)
    assert stored is not None and stored[0].label == "A2F0"
    assert load_attempt_frames(lake, "f" * 64) is None
    # another knob list is another attempt: it does spawn
    with pytest.raises(AttemptRunError, match="no worker may be spawned"):  # a worker did start
        SpawnedAttemptRunner(lake, worker_target=_forbidden).run(
            task, ARGS.model_copy(update={"ik_gain_per_sec": 7.0})
        )


def test_the_reference_run_writes_only_a_sealed_outcome(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    runner = SpawnedAttemptRunner(lake, worker_target=fake.good)
    task = _task()
    key = runner.run_reference(task)
    assert key == attempt_key_for(task, None)
    assert SealedOutcomeVault(lake).reveal(key).failure_mode is fake.FAKE_FAILURE_MODE
    assert load_attempt_frames(lake, key) is None
    # reused: a second call does not spawn
    assert SpawnedAttemptRunner(lake, worker_target=_forbidden).run_reference(task) == key


def test_worker_reported_invalid_input_is_a_caller_error(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=fake.invalid)
    with pytest.raises(AttemptInputError, match="invalid knobs"):
        runner.run(_task(), ARGS)


def test_worker_crash_is_an_infrastructure_error(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=fake.crash)
    with pytest.raises(AttemptRunError, match="crashed"):
        runner.run(_task(), ARGS)


def test_error_messages_carry_no_absolute_path(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=fake.raise_with_path)
    with pytest.raises(AttemptRunError) as info:
        runner.run(_task(), ARGS)
    assert "/Users/someone" not in str(info.value) and "<path>" in str(info.value)


def test_a_worker_that_leaves_no_frames_is_an_error(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=fake.no_frames)
    with pytest.raises(AttemptRunError, match="no committed frames"):
        runner.run(_task(), ARGS)
    with pytest.raises(AttemptRunError, match="no sealed outcome"):
        runner.run_reference(_task())


def test_a_hanging_worker_is_killed_at_the_deadline(tmp_path: Path) -> None:
    import psutil

    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=fake.hang, deadline_sec=1.5)
    before = {p.pid for p in psutil.Process().children(recursive=True)}
    with pytest.raises(AttemptRunError, match="deadline"):
        runner.run(_task(), ARGS)
    leftovers = [p for p in psutil.Process().children(recursive=True) if p.pid not in before]
    assert not [p for p in leftovers if p.is_running() and p.status() != psutil.STATUS_ZOMBIE]


# ------------------------------------------------------------------------------- initial frame I0
def test_render_initial_spawns_once_stores_per_scene_and_reuses(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    task = _task()
    first = SpawnedAttemptRunner(lake, worker_target=fake.good).render_initial(task)
    assert first.label == "I0" and first.t_sec == 0.0 and first.camera == "third_person_cam"
    assert first.image.shape == (240, 320, 3) and not first.image.flags.writeable
    again = SpawnedAttemptRunner(lake, worker_target=_forbidden).render_initial(task)
    assert again.image_sha256 == first.image_sha256 and again.t_sec == 0.0
    # no rollout and no outcome: no sealed file, no attempt directory
    root = local_path_from_uri(lake.root)
    assert not (root / "agent_sealed").exists() and not (root / "agent_attempts").exists()
    assert (root / "agent_initial").is_dir()


def test_initial_frame_key_is_per_scene_and_never_an_attempt_key() -> None:
    task, other = _task(), _task(_scene(1))
    key = initial_frame_key_for(task)
    assert key == initial_frame_key(_scene().params_sha256())
    assert key != initial_frame_key_for(other)
    assert key not in {attempt_key_for(task, ARGS), attempt_key_for(task, None)}
    assert len(key) == 64


def test_render_initial_validates_the_scene_before_spawning(tmp_path: Path) -> None:
    runner = SpawnedAttemptRunner(_lake(tmp_path), worker_target=_forbidden)
    bad = Task(_task().scene, "0" * 64)
    with pytest.raises(AttemptInputError, match="params_sha256"):
        runner.render_initial(bad)


def test_render_initial_worker_failures_map_like_an_attempt(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    with pytest.raises(AttemptInputError, match="invalid knobs"):
        SpawnedAttemptRunner(lake, worker_target=fake.invalid).render_initial(_task())
    with pytest.raises(AttemptRunError, match="crashed"):
        SpawnedAttemptRunner(lake, worker_target=fake.crash).render_initial(_task())
    with pytest.raises(AttemptRunError, match="no committed initial frame"):
        SpawnedAttemptRunner(lake, worker_target=fake.no_frames).render_initial(_task())


def test_initial_frames_do_not_collide_with_attempt_frames(tmp_path: Path) -> None:
    lake = _lake(tmp_path)
    task = _task()
    key = initial_frame_key_for(task)
    SpawnedAttemptRunner(lake, worker_target=fake.good).render_initial(task)
    assert load_attempt_frames(lake, key) is None  # not an attempt
    assert lake.agent_initial_frames(key, 320, 240) != lake.agent_attempt_frames(key, 320, 240)
