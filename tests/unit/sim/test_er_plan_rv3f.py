"""Fix cycle P7-RV3f (sim side) of the ER-planned corpus: ADR-0023 A-32 and its review.

* Pass 0 freshness: the slot key is published inside the keyframe set (``meta.json``), the facts
  are written after the set, so a worker killed between the two leaves a slot that is NOT done and
  is rendered again (no renderer: a fake ``Renderer`` stands in for the GL context);
* Pass 1 binds a plan record to its slot: slot key, MJCF digest, robot, task and target shape are
  compared with the slot as it is now (``er_plan_slot_mismatch``), nothing is executed on a
  mismatch;
* the attempt frame cache compares the camera (it is in neither the attempt key nor the path);
* a DR / scenario spec may not declare the plan carrier keys as sampled parameters.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray

from robosearch.schemas.er import ERPlanRecord
from robosearch.settings import Settings
from robosearch.sim import import_mujoco, pass0
from robosearch.sim._attempt.frames_io import (
    StoredFrame,
    frames_committed,
    read_attempt_frames,
    write_attempt_frames,
)
from robosearch.sim._attempt.spec import rgb_sha256
from robosearch.sim._pass0 import render as pass0_render
from robosearch.sim._pass0.facts import FACTS_FILE, SceneFacts, slot_key_sha256
from robosearch.sim._pass1 import episode as pass1_episode
from robosearch.sim._pass1.er_plan import ERPlanError, ERPlanSlotMismatchError, resolve_job_plan
from robosearch.sim.attempt import SpawnedAttemptRunner, draw_scene, load_attempt_frames
from robosearch.sim.er_keyframes import encode_png_rgb8, er_frames_uri
from robosearch.sim.pass0 import (
    pass0_done,
    pass0_set_slot_key,
    read_pass0_keyframes,
    read_scene_facts,
    run_pass0,
)
from robosearch.sim.pass1_physics import run_pass1
from robosearch.sim.scenario import _known_dr_keys  # pyright: ignore[reportPrivateUsage]
from robosearch.storage.er_store import write_er_plan_record
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import join, write_bytes
from tests.unit.sim import _fake_attempt_workers as fake
from tests.unit.sim._er_plan_support import (
    ER_SPEC_DIR,
    er_config,
    lake_paths,
    plan_record,
    slot_binding,
    slot_jobs,
    true_plan,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
CAMERA = "third_person_cam"
KEY_A = "a" * 64
KEY_B = "b" * 64


# ------------------------------------------------------------------------ a renderer-free worker
class _FakeRenderer:
    def __init__(self, height: int, width: int) -> None:
        self.h, self.w = height, width
        self.mode = "rgb"

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, et: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None
    ) -> None:
        return None

    def update_scene(self, data: Any, camera: str) -> None:
        return None

    def enable_depth_rendering(self) -> None:
        self.mode = "depth"

    def disable_depth_rendering(self) -> None:
        self.mode = "rgb"

    def enable_segmentation_rendering(self) -> None:
        self.mode = "seg"

    def disable_segmentation_rendering(self) -> None:
        self.mode = "rgb"

    def render(self) -> NDArray[Any]:
        if self.mode == "rgb":
            return np.full((self.h, self.w, 3), 9, dtype=np.uint8)
        if self.mode == "depth":
            return np.full((self.h, self.w), 0.8, dtype=np.float32)
        return np.full((self.h, self.w, 2), -1, dtype=np.int32)


class _FakeMj:
    """The real ``mujoco`` for ``prepare_slot`` with only the ``Renderer`` replaced."""

    def __init__(self) -> None:
        self._real: Any = import_mujoco()
        self.__version__ = "fake"
        self.mjtObj = self._real.mjtObj

    def Renderer(self, model: Any, height: int, width: int) -> _FakeRenderer:
        return _FakeRenderer(height, width)


class _Killed(BaseException):
    """A SIGKILL stand-in: not an ``Exception``, nothing catches it on the way out."""


def _render(config: Any, job: Any, paths: LakePaths, key: str) -> None:
    pass0_render.render_slot(
        job,
        config,
        paths,
        camera=CAMERA,
        width=320,
        height=240,
        slot_key=key,
        mujoco_module=_FakeMj(),
    )


def _key(config: Any, job: Any) -> str:
    return slot_key_sha256(
        config_identity=config.identity(),
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
    )


# ---------------------------------------------------------------- 2. the Pass 0 SIGKILL window
def test_the_slot_key_is_published_with_the_keyframe_set(tmp_path: Path) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    key = _key(config, job)
    _render(config, job, paths, key)
    uri = er_frames_uri(paths, job.episode_id, CAMERA, 320, 240)
    assert pass0_set_slot_key(uri) == key
    facts = read_scene_facts(paths, job.episode_id)
    assert facts is not None and facts.slot_key_sha256 == key
    assert pass0_done(paths, job, slot_key=key)
    assert read_pass0_keyframes(paths, job, slot_key=key).n_frames == 1
    with pytest.raises(ValueError, match="stale"):
        read_pass0_keyframes(paths, job, slot_key=KEY_B)
    assert not pass0_done(paths, job, slot_key=KEY_B)


def test_a_kill_between_the_set_and_the_facts_leaves_the_slot_not_done_and_a_rerun_repairs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    _render(config, job, paths, KEY_A)
    assert pass0_done(paths, job, slot_key=KEY_A)

    # the slot is re-rendered for a changed scene (key B); the worker dies before the facts
    real_write = pass0_render.write_bytes

    def die_on_facts(uri: str, data: bytes) -> None:
        if uri.endswith(FACTS_FILE):
            raise _Killed
        real_write(uri, data)

    monkeypatch.setattr(pass0_render, "write_bytes", die_on_facts)
    with pytest.raises(_Killed):
        _render(config, job, paths, KEY_B)
    monkeypatch.setattr(pass0_render, "write_bytes", real_write)

    uri = er_frames_uri(paths, job.episode_id, CAMERA, 320, 240)
    assert pass0_set_slot_key(uri) == KEY_B  # the NEW set ...
    old = read_scene_facts(paths, job.episode_id)
    assert old is not None and old.slot_key_sha256 == KEY_A  # ... next to the OLD facts
    assert not pass0_done(paths, job, slot_key=KEY_B)
    assert not pass0_done(paths, job, slot_key=KEY_A)  # old facts, but the set is not theirs

    # the parent schedules the slot again ...
    scheduled: list[str] = []

    def fake_run_shards(shards: list[Any], _target: Any, **_kwargs: Any) -> list[Any]:
        scheduled.extend(j.episode_id for s in shards for j in s.payload.jobs)
        return []

    monkeypatch.setattr(pass0, "run_shards", fake_run_shards)

    def key_b(_identity: dict[str, Any], _job: Any) -> str:
        return KEY_B

    monkeypatch.setattr(pass0, "_slot_key", key_b)
    run_pass0(config, paths)
    assert scheduled == [job.episode_id]
    # ... and the worker's second run repairs it
    _render(config, job, paths, KEY_B)
    assert pass0_done(paths, job, slot_key=KEY_B)
    repaired = read_scene_facts(paths, job.episode_id)
    assert repaired is not None and repaired.slot_key_sha256 == KEY_B


def test_a_kill_during_the_first_render_leaves_a_set_without_facts_not_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)

    def die(_uri: str, _data: bytes) -> None:
        raise _Killed

    monkeypatch.setattr(pass0_render, "write_bytes", die)
    with pytest.raises(_Killed):
        _render(config, job, paths, KEY_A)
    assert read_scene_facts(paths, job.episode_id) is None
    assert not pass0_done(paths, job, slot_key=KEY_A)


def test_a_set_without_a_slot_key_is_never_fresh(tmp_path: Path) -> None:
    """A set of another writer (a ``render_t0`` of Pass 2, or one written before A-32)."""
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    _render(config, job, paths, KEY_A)
    uri = er_frames_uri(paths, job.episode_id, CAMERA, 320, 240)
    meta_uri = join(uri, "meta.json")
    from robosearch.storage.uri import read_bytes

    meta = json.loads(read_bytes(meta_uri))
    del meta["slot_key_sha256"]
    write_bytes(meta_uri, json.dumps(meta).encode())
    assert pass0_set_slot_key(uri) is None
    assert not pass0_done(paths, job, slot_key=KEY_A)
    with pytest.raises(ValueError, match="stale"):
        read_pass0_keyframes(paths, job, slot_key=KEY_A)


# ----------------------------------------------------------------- 3. the plan binds to its slot
def _record(job: Any, config: Any, **over: Any) -> ERPlanRecord:
    return plan_record(job, true_plan(job, config, dx=0.01), config=config, **over)


def test_the_helper_binds_records_to_the_digests_of_the_real_facts() -> None:
    from robosearch.sim.pass0 import prepare_slot

    config = er_config("shelf_place", 1)
    job = slot_jobs(config)[0]
    key = _key(config, job)
    facts: SceneFacts = prepare_slot(
        job, config, camera=CAMERA, width=320, height=240, slot_key=key
    ).facts
    assert slot_binding(job, config) == (facts.slot_key_sha256, facts.mjcf_sha256)
    record = plan_record(job, true_plan(job, config))  # no config argument: via true_plan
    assert (record.slot_key_sha256, record.mjcf_sha256) == (key, facts.mjcf_sha256)
    from_facts = plan_record(job, true_plan(job, config), facts=facts)
    assert from_facts == record
    assert record.target_shape == facts.target_shape


@pytest.mark.parametrize(
    "over, differs",
    [
        ({"slot_key": "e" * 64}, "slot_key_sha256"),
        ({"mjcf_sha256": "e" * 64}, "mjcf_sha256"),
    ],
)
def test_pass_1_refuses_a_record_bound_to_another_slot_state(
    tmp_path: Path, over: dict[str, str], differs: str
) -> None:
    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    write_er_plan_record(paths, _record(job, config, **over))
    with pytest.raises(ERPlanSlotMismatchError, match="er_plan_slot_mismatch") as info:
        resolve_job_plan(job, config, paths)
    assert differs in str(info.value)
    assert ERPlanSlotMismatchError.code == "er_plan_slot_mismatch"
    assert isinstance(info.value, ERPlanError)


def test_pass_1_refuses_a_record_for_another_target_shape(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    record = _record(job, config)
    other = "sphere" if record.target_shape != "sphere" else "box"
    write_er_plan_record(paths, record.model_copy(update={"target_shape": other}))
    with pytest.raises(ERPlanSlotMismatchError, match="target_shape"):
        resolve_job_plan(job, config, paths)


def test_pass_1_refuses_a_record_for_another_robot_or_task(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    robot = "ur5e_2f85" if job.params["robot_model"] == "franka_panda" else "franka_panda"
    write_er_plan_record(paths, _record(job, config, robot_model=robot))
    with pytest.raises(ERPlanSlotMismatchError, match="er_plan_slot_mismatch"):
        resolve_job_plan(job, config, paths)
    write_er_plan_record(paths, _record(job, config, task_type="stack"))  # replaces the record
    with pytest.raises(ERPlanSlotMismatchError, match="er_plan_slot_mismatch"):
        resolve_job_plan(job, config, paths)


def test_pass_1_refuses_a_record_that_disagrees_with_the_stored_facts(tmp_path: Path) -> None:
    from robosearch.sim.pass0 import prepare_slot

    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    key = _key(config, job)
    facts = prepare_slot(job, config, camera=CAMERA, width=320, height=240, slot_key=key).facts
    write_er_plan_record(paths, _record(job, config))
    stale = facts.model_copy(update={"mjcf_sha256": "f" * 64})
    write_bytes(join(paths.er_frames_dir(job.episode_id), FACTS_FILE), stale.canonical_bytes())
    with pytest.raises(ERPlanSlotMismatchError, match=r"facts\.mjcf_sha256"):
        resolve_job_plan(job, config, paths)
    write_bytes(join(paths.er_frames_dir(job.episode_id), FACTS_FILE), facts.canonical_bytes())
    resolved = resolve_job_plan(job, config, paths)  # real facts that agree: accepted
    assert resolved is not None


def test_a_record_of_the_current_slot_is_accepted_with_or_without_facts(tmp_path: Path) -> None:
    config = er_config("stack", 2, er_plan=True)
    paths = lake_paths(tmp_path)
    for job in slot_jobs(config):
        write_er_plan_record(paths, _record(job, config))
        assert resolve_job_plan(job, config, paths) is not None


def test_editing_the_scenario_spec_after_the_plan_stage_refuses_a_new_pass_1_run(
    tmp_path: Path,
) -> None:
    spec = tmp_path / "bin_place.yaml"
    shutil.copy(REPO_ROOT / ER_SPEC_DIR / "bin_place.yaml", spec)
    over: dict[str, Any] = {"scenario_mix": [{"spec": str(spec), "n_episodes": 2}]}
    config = er_config("bin_place", 2, er_plan=True, max_steps=40, **over)
    jobs = slot_jobs(config)
    settings = Settings(_env_file=None, data_dir=tmp_path / "data")  # pyright: ignore[reportCallIssue]
    paths = LakePaths.from_settings(settings)
    for job in jobs:  # the plan stage: records bound to the slots as they are now
        write_er_plan_record(paths, _record(job, config))
        assert resolve_job_plan(job, config, paths) is not None

    # the scenario spec changes (another gravity range: the sampled row and the MJCF both change)
    raw = yaml.safe_load(spec.read_text(encoding="utf-8"))
    raw["params"]["gravity_mps2"] = {"kind": "continuous", "low": 9.5, "high": 10.0}
    spec.write_text(json.dumps(raw), encoding="utf-8")  # JSON is YAML
    pass1_episode._SCENARIO_CONTEXTS.clear()  # pyright: ignore[reportPrivateUsage]
    edited = er_config("bin_place", 2, er_plan=True, max_steps=40, **over)
    new_jobs = slot_jobs(edited)
    assert [j.episode_id for j in new_jobs] == [j.episode_id for j in jobs]
    with pytest.raises(ERPlanSlotMismatchError, match="er_plan_slot_mismatch"):
        resolve_job_plan(new_jobs[0], edited, paths)

    summary = run_pass1(edited, run_id="after-edit", settings=settings)
    assert summary.episodes_done == 0 and summary.episodes_run == 0
    assert summary.failed_shards  # refused, not skipped
    episodes = Path(str(paths.root).removeprefix("file://")) / "episodes"
    assert not list(episodes.glob("*/telemetry.zarr")) if episodes.exists() else True
    assert not list(episodes.glob("*/ground_truth.json")) if episodes.exists() else True


# ---------------------------------------------------------------------------- 4. the camera
W, H = 32, 24
KEY = "fc0d2e706a0962f8f978a8d7c7f8a24f711089f381be31334197cb407c9a4fbc"


def _stored_frames() -> list[StoredFrame]:
    image = np.full((H, W, 3), 50, dtype=np.uint8)
    return [StoredFrame(encode_png_rgb8(image), 0.0, rgb_sha256(image))]


@pytest.mark.parametrize("initial", [False, True])
def test_the_attempt_frame_reader_compares_the_camera(tmp_path: Path, initial: bool) -> None:
    lake = LakePaths(root=(tmp_path / "lake").as_uri())
    write_attempt_frames(
        lake, KEY, _stored_frames(), camera="third_person_cam", width=W, height=H, initial=initial
    )
    assert frames_committed(lake, KEY, W, H, initial=initial)  # legacy call: unchanged
    assert frames_committed(lake, KEY, W, H, initial=initial, camera="third_person_cam")
    assert not frames_committed(lake, KEY, W, H, initial=initial, camera="wrist_cam")
    same = read_attempt_frames(lake, KEY, W, H, initial=initial, camera="third_person_cam")
    assert same is not None and same.camera == "third_person_cam"
    assert read_attempt_frames(lake, KEY, W, H, initial=initial, camera="wrist_cam") is None
    legacy = read_attempt_frames(lake, KEY, W, H, initial=initial)  # no camera: as before
    assert legacy is not None and legacy.camera == "third_person_cam"


def test_the_client_renders_again_for_another_camera_and_reuses_the_same_one(
    tmp_path: Path,
) -> None:
    from dataclasses import dataclass

    from pydantic import JsonValue

    from robosearch.schemas.er import RunAttemptArgs

    @dataclass(frozen=True)
    class Task:
        scene: dict[str, JsonValue]
        params_sha256: str

    scene = draw_scene(
        "pick_and_place", "franka_panda", np.random.default_rng(np.random.SeedSequence(7001))
    )
    task = Task(scene.to_json_object(), scene.params_sha256())  # type: ignore[arg-type]
    args = RunAttemptArgs(
        grasp_strength=0.9, approach_speed_mps=0.3, lift_speed_mps=0.2, ik_gain_per_sec=6.0
    )
    lake = LakePaths(root=(tmp_path / "lake").as_uri())
    # the fake worker stores whichever camera the payload names
    first = SpawnedAttemptRunner(lake, camera="third_person_cam", worker_target=fake.good)
    a = first.run(task, args)  # pyright: ignore[reportArgumentType]
    assert not a.cached and {f.camera for f in a.frames} == {"third_person_cam"}
    again = SpawnedAttemptRunner(lake, camera="third_person_cam", worker_target=_forbidden)
    assert again.run(task, args).cached  # same camera: no worker  # pyright: ignore[reportArgumentType]
    other = SpawnedAttemptRunner(lake, camera="wrist_cam", worker_target=fake.good)
    b = other.run(task, args)  # pyright: ignore[reportArgumentType]
    assert not b.cached and {f.camera for f in b.frames} == {"wrist_cam"}  # rendered again
    assert load_attempt_frames(lake, a.attempt_key, camera="third_person_cam") is None
    loaded = load_attempt_frames(lake, a.attempt_key, camera="wrist_cam")
    assert loaded is not None and len(loaded) == 4
    legacy = load_attempt_frames(lake, a.attempt_key)
    assert legacy is not None and {f.camera for f in legacy} == {"wrist_cam"}


def _forbidden(payload: Any, send: Any) -> None:
    raise RuntimeError("no worker may be spawned")


# ------------------------------------------------------------------------------ 5. DR keys
def test_a_spec_may_not_declare_the_plan_carrier_keys() -> None:
    known = _known_dr_keys()
    assert "er_plan" not in known and "er_plan_sha256" not in known
    # every other ControllerParams / scene key stays accepted: the legacy set is unchanged
    from robosearch.sim._mjcf.params import RUNTIME_PARAM_KEYS, SceneParams
    from robosearch.sim.controllers.base import ControllerParams
    from robosearch.sim.scenario import DERIVED_KEYS

    legacy = (
        (set(ControllerParams.model_fields) - {"er_plan", "er_plan_sha256"})
        | (set(SceneParams.model_fields) - {"object_shape"})
        | RUNTIME_PARAM_KEYS
        | {"ctrl_mode"}
    ) - DERIVED_KEYS
    assert known == frozenset(legacy)


@pytest.mark.parametrize("key", ["er_plan", "er_plan_sha256"])
def test_a_scenario_spec_declaring_a_plan_carrier_key_is_refused(tmp_path: Path, key: str) -> None:
    from robosearch.sim.scenario import load_scenario_library, load_scenario_spec

    raw = yaml.safe_load((REPO_ROOT / ER_SPEC_DIR / "bin_place.yaml").read_text(encoding="utf-8"))
    raw["params"][key] = {"kind": "constant", "value": 1}
    path = tmp_path / "bin_place.yaml"
    path.write_text(json.dumps(raw), encoding="utf-8")  # JSON is YAML
    with pytest.raises(ValueError, match="unknown parameter"):
        load_scenario_spec(path, load_scenario_library())
