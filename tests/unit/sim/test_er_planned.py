"""``er_planned`` (ADR-0023 A-22): ControllerParams, the controller, Pass 1 plan injection.

* the legacy ``controller_params`` dump is byte-identical (golden string), a plan is optional,
  validated as ``ERPlanExec`` and digest-checked;
* a plan in the parameters selects the ``er_planned`` controller of the four tasks and both
  robots; it rewrites the xy of the scripted program (pick, via, place) and nothing else;
* Pass 1 refuses a digest mismatch before anything is written, tolerates an episode directory that
  holds only the derived ``er`` / ``er_frames`` entries, reads plans from the lake's plan records
  (a slot without an accepted plan produces no episode), and replays a stored plan to the same
  ``qpos`` within 1e-6 with the policy id in the episode metadata.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.schemas.er import ERPlanExec, plan_exec_sha256
from robosearch.settings import Settings
from robosearch.sim import import_mujoco
from robosearch.sim._pass1.episode import (
    EpisodeJob,
    NoAcceptedPlanError,
    compile_job_scene,
    load_committed,
    run_episode,
)
from robosearch.sim._pass1.er_plan import ERPlanError, resolve_job_plan
from robosearch.sim.controllers import (
    ER_PLANNED_ID,
    ControllerParams,
    ERPlanDigestMismatchError,
    PlanRejected,
    er_planned_policy_id,
    list_controllers,
    list_er_planned_controllers,
    make_controller,
    verified_er_plan,
)
from robosearch.sim.controllers.fsm import MoveStep, ProgramController
from robosearch.sim.pass1_physics import run_pass1
from robosearch.storage.er_store import write_er_plan_record
from robosearch.storage.run_manifest import open_run
from robosearch.storage.uri import read_bytes
from robosearch.storage.zarr_store import open_telemetry
from tests.unit.sim._er_plan_support import (
    PARTITION,
    er_config,
    job_with_plan,
    lake_paths,
    plan_record,
    slot_jobs,
    true_plan,
)

pytestmark = pytest.mark.unit

mj: Any = import_mujoco()

LEGACY_DUMP = (
    '{"approach_speed_mps":0.3,"ctrl_noise_std":0.0,"disturbance_duration_sec":0.15,'
    '"disturbance_force_n":0.0,"disturbance_time_frac":0.5,"duration_sec":10.0,'
    '"grasp_strength":1.0,"ik_gain_per_sec":6.0,"lift_speed_mps":0.2,'
    '"target_object":"cylinder","waypoint_jitter_m":0.0}'
)
LEGACY_JSON = (
    '{"waypoint_jitter_m":0.0,"ctrl_noise_std":0.0,"disturbance_force_n":0.0,'
    '"duration_sec":10.0,"target_object":"cylinder","grasp_strength":1.0,'
    '"lift_speed_mps":0.2,"approach_speed_mps":0.3,"ik_gain_per_sec":6.0,'
    '"disturbance_time_frac":0.5,"disturbance_duration_sec":0.15}'
)


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _exec(**over: Any) -> ERPlanExec:
    raw: dict[str, Any] = {"pick_xy_m": (0.5, 0.0), "place_xy_m": (0.35, 0.15)}
    raw.update(over)
    return ERPlanExec(**raw)


def _params(plan: ERPlanExec, **over: Any) -> ControllerParams:
    dumped = plan.model_dump(mode="json", by_alias=True)
    return ControllerParams.model_validate(
        {"er_plan": dumped, "er_plan_sha256": plan_exec_sha256(plan), **over}
    )


# ------------------------------------------------------------------ ControllerParams (golden)
def test_legacy_controller_params_dump_is_byte_identical() -> None:
    p = ControllerParams()
    assert _canonical(p.model_dump()) == LEGACY_DUMP
    assert p.model_dump_json() == LEGACY_JSON  # field order included
    assert "er_plan" not in p.model_dump() and "er_plan_sha256" not in p.model_dump()
    assert p.er_plan is None and p.er_plan_sha256 is None


def test_a_scripted_controller_records_no_plan_keys() -> None:
    ctrl = make_controller("franka_panda", "pick_and_place", {})
    dumped = ctrl.controller_params()
    assert not {"er_plan", "er_plan_sha256", "policy_id"} & set(dumped)
    assert dumped["controller_id"] == "scripted_ik_pick_and_place_franka_panda_v1"


def test_a_plan_is_dumped_with_its_digest() -> None:
    plan = _exec()
    p = _params(plan)
    dumped = p.model_dump()
    assert dumped["er_plan"] == plan.model_dump(mode="json", by_alias=True)
    assert dumped["er_plan"]["schema"] == "er-plan-exec-v1"
    assert dumped["er_plan_sha256"] == plan_exec_sha256(plan)
    assert ControllerParams.model_validate(dumped) == p  # the dump parses back


def test_plan_and_digest_come_together_and_must_match() -> None:
    plan = _exec()
    dumped = plan.model_dump(mode="json", by_alias=True)
    with pytest.raises(ValidationError, match="come together"):
        ControllerParams.model_validate({"er_plan": dumped})
    with pytest.raises(ValidationError, match="come together"):
        ControllerParams.model_validate({"er_plan_sha256": plan_exec_sha256(plan)})
    with pytest.raises(ValidationError, match="does not equal"):
        ControllerParams.model_validate({"er_plan": dumped, "er_plan_sha256": "0" * 64})


def test_the_plan_must_validate_as_er_plan_exec() -> None:
    bad = {"schema": "er-plan-exec-v1", "pick_xy_m": [0.4, float("inf")]}
    with pytest.raises(ValidationError):
        ControllerParams.model_validate({"er_plan": bad, "er_plan_sha256": "0" * 64})
    too_many = {"pick_xy_m": [0.4, 0.0], "via_xy_m": [[0.4, 0.0]] * 5}
    with pytest.raises(ValidationError):
        ControllerParams.model_validate({"er_plan": too_many, "er_plan_sha256": "0" * 64})
    unknown = {"pick_xy_m": [0.4, 0.0], "surprise": 1}
    with pytest.raises(ValidationError):
        ControllerParams.model_validate({"er_plan": unknown, "er_plan_sha256": "0" * 64})


def test_verified_er_plan_refuses_a_mismatch_with_a_typed_error() -> None:
    plan = _exec()
    dumped = plan.model_dump(mode="json", by_alias=True)
    assert verified_er_plan(dumped, plan_exec_sha256(plan)) == plan
    with pytest.raises(ERPlanDigestMismatchError, match="er_plan_digest_mismatch"):
        verified_er_plan(dumped, "f" * 64)
    assert ERPlanDigestMismatchError.code == "er_plan_digest_mismatch"
    assert er_planned_policy_id("ab" * 32) == f"er_planned@sha256:{'ab' * 32}"


# --------------------------------------------------------------------------------- registry
def test_er_planned_is_registered_for_four_tasks_and_both_robots() -> None:
    expected = {
        (robot, task)
        for robot in ("franka_panda", "ur5e_2f85")
        for task in ("bin_place", "shelf_place", "stack", "cluttered_pick")
    }
    assert set(list_er_planned_controllers()) == expected
    assert expected <= set(list_controllers())  # the scripted entries are untouched


@pytest.mark.parametrize("robot", ["franka_panda", "ur5e_2f85"])
@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack", "cluttered_pick"])
def test_a_plan_selects_er_planned_and_no_plan_selects_the_scripted_controller(
    robot: str, task: str
) -> None:
    plan = _exec(place_xy_m=None) if task == "cluttered_pick" else _exec()
    planned = make_controller(robot, task, _params(plan))
    scripted = make_controller(robot, task, {})
    assert planned.controller_id == ER_PLANNED_ID == "er_planned"
    assert scripted.controller_id == f"scripted_ik_{task}_{robot}_v1"
    dumped = planned.controller_params()
    assert dumped["er_plan_sha256"] == plan_exec_sha256(plan)
    assert dumped["policy_id"] == er_planned_policy_id(plan_exec_sha256(plan))
    assert dumped["base_controller_id"] == scripted.controller_id
    assert dumped["task_type"] == task and dumped["robot_model"] == robot


def test_a_plan_for_a_task_without_er_planned_is_a_key_error() -> None:
    with pytest.raises(KeyError, match="er_planned controller for franka_panda/pick_and_place"):
        make_controller("franka_panda", "pick_and_place", _params(_exec()))
    with pytest.raises(KeyError, match="er_planned controller for franka_panda/push_slide"):
        make_controller("franka_panda", "push_slide", {"er_plan": {}, "er_plan_sha256": "x"})


# ----------------------------------------------------------------------------- PlanRejected
@pytest.mark.parametrize(
    ("task", "plan", "why"),
    [
        ("bin_place", _exec(pick_xy_m=(1.2, 0.0)), "pick"),  # outside the workspace box
        ("bin_place", _exec(place_xy_m=(0.5, 0.9)), "place"),
        ("bin_place", _exec(via_xy_m=((0.01, 0.0),)), "via_0"),
        ("bin_place", _exec(place_xy_m=None), "needs a place"),
        ("cluttered_pick", _exec(), "has no place"),
    ],
)
def test_a_plan_outside_the_workspace_or_without_its_points_is_rejected(
    task: str, plan: ERPlanExec, why: str
) -> None:
    with pytest.raises(PlanRejected, match=why):
        make_controller("franka_panda", task, _params(plan))


def test_a_plan_inside_the_workspace_box_is_accepted() -> None:
    make_controller("ur5e_2f85", "stack", _params(_exec(via_xy_m=((0.4, 0.1), (0.45, 0.0)))))


# --------------------------------------------------------------------------- the program
def _reset(job: EpisodeJob, config: Any, plan: ERPlanExec | None) -> ProgramController:
    scene = compile_job_scene(job, config)
    assert scene.scenario is not None
    params = dict(scene.scenario.resolved.params)
    if plan is not None:
        params.update(_params(plan).model_dump(include={"er_plan", "er_plan_sha256"}))
    ctrl = make_controller(
        str(job.params["robot_model"]),
        str(job.params["task_type"]),
        params,
        desc=scene.desc,
        scene=scene.scenario.scene_task(),
    )
    assert isinstance(ctrl, ProgramController)
    data = mj.MjData(scene.model)
    key = int(mj.mj_name2id(scene.model, mj.mjtObj.mjOBJ_KEY, scene.desc.home_keyframe))
    mj.mj_resetDataKeyframe(scene.model, data, key)
    mj.mj_forward(scene.model, data)
    ctrl.reset(scene.model, data, np.random.default_rng(job.seed))
    return ctrl


def _xy(step: MoveStep) -> tuple[float, float]:
    return step.target_m[0], step.target_m[1]


@pytest.mark.parametrize("task", ["bin_place", "shelf_place", "stack"])
def test_the_program_keeps_every_height_and_replaces_only_the_xy(task: str) -> None:
    config = er_config(task, 2)
    for job in slot_jobs(config):
        plan = true_plan(job, config, dx=0.02, dy=-0.03, via=True)
        scripted = _reset(job, config, None).program
        planned = _reset(job, config, plan).program
        transit = [s for s in planned if s.name.startswith("transit_")]
        assert [s.name for s in transit] == ["transit_1"]
        rest = tuple(s for s in planned if not s.name.startswith("transit_"))
        assert [s.name for s in rest] == [s.name for s in scripted]
        for new, old in zip(rest, scripted, strict=True):
            if isinstance(new, MoveStep):
                assert isinstance(old, MoveStep)
                assert new.target_m[2] == old.target_m[2]  # heights stay scripted
                assert new.speed_mps == old.speed_mps and new.fine == old.fine
            else:
                assert new == old
        by_name = {s.name: s for s in planned if isinstance(s, MoveStep)}
        assert _xy(by_name["approach"]) == pytest.approx(plan.pick_xy_m)  # jitter is 0
        assert _xy(by_name["descend"]) == pytest.approx(plan.pick_xy_m)
        assert _xy(by_name["lift"]) == pytest.approx(plan.pick_xy_m)
        assert plan.place_xy_m is not None
        for name in ("transport", "lower", "retreat"):
            assert _xy(by_name[name]) == pytest.approx(plan.place_xy_m)
        via = by_name["transit_1"]
        assert _xy(via) == pytest.approx(plan.via_xy_m[0])
        assert via.target_m[2] == by_name["lift"].target_m[2]
        names = [s.name for s in planned]
        assert names.index("transit_1") == names.index("lift") + 1  # between lift and transport


def test_cluttered_pick_replaces_the_pick_only_and_keeps_the_scripted_place() -> None:
    config = er_config("cluttered_pick", 2)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config, dx=0.03, dy=0.01, via=True)
    assert plan.place_xy_m is None
    scripted = _reset(job, config, None)
    planned = _reset(job, config, plan)
    old = {s.name: s for s in scripted.program if isinstance(s, MoveStep)}
    new = {s.name: s for s in planned.program if isinstance(s, MoveStep)}
    for name in ("transport", "lower", "retreat"):
        assert new[name] == old[name]
    assert _xy(new["approach"]) == pytest.approx(plan.pick_xy_m)
    assert "transit_1" in new


def test_the_success_goal_and_the_summary_keep_the_true_place_target() -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config, dx=0.04, dy=0.04)
    scripted = _reset(job, config, None)
    planned = _reset(job, config, plan)
    old, new = scripted.program_summary(), planned.program_summary()
    assert new["place_xy_m"] == old["place_xy_m"]  # the goal's centre: the scene's, not the plan's
    assert new["er_plan_place_xy_m"] != old["place_xy_m"]
    assert new["er_plan_grasp_xy_m"] == pytest.approx([plan.pick_xy_m[0], plan.pick_xy_m[1]])


def test_a_plan_at_the_true_positions_reproduces_the_scripted_episode(tmp_path: Path) -> None:
    """No via point and no offset: the rewritten program equals the scripted one, so the same
    ``rng`` draws give the same trajectory (what makes the paired comparison clean)."""
    config = er_config("bin_place", 1, max_steps=500)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config)
    scripted = run_episode(job, config, lake_paths(tmp_path / "a"), run_id="s")
    planned = run_episode(job_with_plan(job, plan), config, lake_paths(tmp_path / "b"), run_id="p")
    assert planned.record.controller_id == "er_planned"
    assert scripted.record.controller_id != "er_planned"
    assert _qpos(tmp_path / "a", job) == pytest.approx(_qpos(tmp_path / "b", job), abs=1e-6)


# -------------------------------------------------------------------------------- Pass 1
def _qpos(tmp: Path, job: EpisodeJob) -> np.ndarray:
    with open_telemetry(lake_paths(tmp).telemetry_zarr(job.episode_id)) as reader:
        return np.asarray(reader.read_array("qpos"), dtype=np.float64)


def _truth(tmp: Path, job: EpisodeJob) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(read_bytes(lake_paths(tmp).ground_truth(job.episode_id)))
    return raw


def test_pass_1_refuses_a_digest_mismatch_before_anything_is_written(tmp_path: Path) -> None:
    config = er_config("bin_place", 1)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config)
    wrong = EpisodeJob(
        index=job.index,
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
        er_plan=plan.model_dump(mode="json", by_alias=True),
        er_plan_sha256="0" * 64,
    )
    paths = lake_paths(tmp_path)
    with pytest.raises(ERPlanDigestMismatchError, match="er_plan_digest_mismatch"):
        run_episode(wrong, config, paths, run_id="x")
    assert not (tmp_path / "lake").exists()  # not even the episode directory
    half = EpisodeJob(
        job.index, job.episode_id, job.seed, dict(job.params), er_plan={}, er_plan_sha256=None
    )
    with pytest.raises(ValueError, match="come together"):
        resolve_job_plan(half, config, paths)


def test_pass_1_tolerates_an_episode_directory_with_only_er_and_er_frames(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, max_steps=40)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    episode_dir = tmp_path / "lake" / "episodes" / job.episode_id
    (episode_dir / "er").mkdir(parents=True)
    (episode_dir / "er" / "keep.json").write_text("{}", encoding="utf-8")
    (episode_dir / "er_frames" / "third_person_cam_320x240").mkdir(parents=True)
    (episode_dir / "er_frames" / "pass0_scene_facts.json").write_text("{}", encoding="utf-8")
    assert load_committed(job, paths, run_id="x") is None  # "not done", not an error
    result = run_episode(job, config, paths, run_id="x")
    assert not result.recovered
    assert {p.name for p in episode_dir.iterdir()} == {
        "er",
        "er_frames",
        "model.xml",
        "telemetry.zarr",
        "ground_truth.json",
    }
    assert (episode_dir / "er" / "keep.json").read_text(encoding="utf-8") == "{}"
    assert (episode_dir / "er_frames" / "pass0_scene_facts.json").is_file()
    assert load_committed(job, paths, run_id="x") is not None


def test_a_stored_plan_replays_to_the_same_qpos_with_policy_id_in_the_metadata(
    tmp_path: Path,
) -> None:
    config = er_config("stack", 1, max_steps=600)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config, dx=0.015, dy=-0.01, via=True)
    first = run_episode(job_with_plan(job, plan), config, lake_paths(tmp_path / "1"), run_id="r")
    digest = plan_exec_sha256(plan)
    truth = _truth(tmp_path / "1", job)
    stored = truth["controller"]["params"]
    assert truth["controller"]["controller_id"] == "er_planned"
    assert stored["er_plan_sha256"] == digest
    assert stored["policy_id"] == f"er_planned@sha256:{digest}"
    assert stored["er_plan"] == plan.model_dump(mode="json", by_alias=True)
    assert first.record.controller_params["er_plan_sha256"] == digest
    assert first.record.controller_id == "er_planned"
    # replay from what the catalog row and ground_truth.json hold: no plan record, no API
    replay_job = EpisodeJob(
        index=job.index,
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
        er_plan=stored["er_plan"],
        er_plan_sha256=stored["er_plan_sha256"],
    )
    run_episode(replay_job, config, lake_paths(tmp_path / "2"), run_id="r")
    a, b = _qpos(tmp_path / "1", job), _qpos(tmp_path / "2", job)
    assert a.shape == b.shape
    assert float(np.max(np.abs(a - b))) <= 1e-6
    assert _truth(tmp_path / "2", job)["controller"]["params"] == stored


def test_a_different_plan_gives_a_different_trajectory(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, max_steps=500)
    job = slot_jobs(config)[0]
    run_episode(
        job_with_plan(job, true_plan(job, config)), config, lake_paths(tmp_path / "1"), run_id="r"
    )
    off = true_plan(job, config, dx=0.05, dy=0.04)
    run_episode(job_with_plan(job, off), config, lake_paths(tmp_path / "2"), run_id="r")
    assert float(np.max(np.abs(_qpos(tmp_path / "1", job) - _qpos(tmp_path / "2", job)))) > 1e-3


def test_load_committed_resimulates_under_another_plan(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, max_steps=40)
    job = slot_jobs(config)[0]
    plan = true_plan(job, config)
    paths = lake_paths(tmp_path)
    run_episode(job_with_plan(job, plan), config, paths, run_id="r")
    digest = plan_exec_sha256(plan)
    assert load_committed(job, paths, run_id="r", er_plan_sha256=digest) is not None
    assert load_committed(job, paths, run_id="r", er_plan_sha256="1" * 64) is None
    assert load_committed(job, paths, run_id="r") is not None  # legacy call: unchanged


# ----------------------------------------------------------------------- the lake's records
def _settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]


def _listed(outputs: Mapping[str, Mapping[str, object]], key: str) -> list[str]:
    """The ids listed under ``key`` in the outputs of every shard."""
    found: list[str] = []
    for out in outputs.values():
        value = out.get(key, [])
        assert isinstance(value, list)
        found += [str(item) for item in cast("list[object]", value)]
    return found


def test_the_lake_route_runs_accepted_slots_only(tmp_path: Path) -> None:
    config = er_config("bin_place", 4, er_plan=True, max_steps=60, shard_size=2)
    jobs = slot_jobs(config)
    paths = lake_paths(tmp_path)
    plan = true_plan(jobs[0], config, dx=0.01)
    write_er_plan_record(paths, plan_record(jobs[0], plan))
    write_er_plan_record(paths, plan_record(jobs[1], None))  # rejected: no episode
    # jobs[2]: no record at all; jobs[3]: accepted too
    plan3 = true_plan(jobs[3], config)
    write_er_plan_record(paths, plan_record(jobs[3], plan3))
    summary = run_pass1(config, run_id="erplan", settings=_settings(tmp_path))
    assert summary.episodes_done == 2 and summary.failed_shards == []
    manifest = open_run(_settings(tmp_path).runs_dir / "erplan")
    try:
        outputs = manifest.outputs()
    finally:
        manifest.close()
    episodes = sorted(_listed(outputs, "episodes"))
    assert episodes == sorted([jobs[0].episode_id, jobs[3].episode_id])
    assert sorted(_listed(outputs, "no_plan")) == sorted([jobs[1].episode_id, jobs[2].episode_id])
    truth = _truth(tmp_path, jobs[0])
    assert truth["controller"]["controller_id"] == "er_planned"
    assert truth["controller"]["params"]["er_plan_sha256"] == plan_exec_sha256(plan)
    assert not (tmp_path / "lake" / "episodes" / jobs[1].episode_id / "telemetry.zarr").exists()
    # resumable: nothing is simulated again, no byte changes
    again = run_pass1(config, run_id="erplan", settings=_settings(tmp_path))
    assert again.episodes_done == 2 and again.episodes_run == 0


def test_run_episode_without_an_accepted_plan_is_a_typed_error(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, er_plan=True, max_steps=40)
    job = slot_jobs(config)[0]
    with pytest.raises(NoAcceptedPlanError):
        run_episode(job, config, lake_paths(tmp_path), run_id="x")


def test_the_lake_route_needs_one_partition_or_a_pinned_one(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    plan = true_plan(job, config)
    other = "gemini-robotics-er-2-preview__er-plan-v1__00000001"
    pinned = er_config("bin_place", 1, er_plan_partition=PARTITION)
    # the pinned partition is part of the config identity, hence of the slot key the records bind
    write_er_plan_record(paths, plan_record(job, plan, config=pinned))
    write_er_plan_record(paths, plan_record(job, plan, partition_id=other, config=pinned))
    with pytest.raises(ERPlanError, match="pin"):
        resolve_job_plan(job, config, paths)
    resolved = resolve_job_plan(job, pinned, paths)
    assert resolved is not None and resolved.partition_id == PARTITION
    assert resolved.er_plan_sha256 == plan_exec_sha256(plan)


def test_a_record_for_another_scene_is_refused(tmp_path: Path) -> None:
    config = er_config("bin_place", 1, er_plan=True)
    job = slot_jobs(config)[0]
    paths = lake_paths(tmp_path)
    write_er_plan_record(paths, plan_record(job, true_plan(job, config), task_type="stack"))
    with pytest.raises(ERPlanError, match="slot is"):
        resolve_job_plan(job, config, paths)


# ------------------------------------------------------------------------------ the config
def test_er_plan_needs_a_scenario_corpus_and_enters_the_identity_only_when_set() -> None:
    from robosearch.sim._pass1.config import Pass1Config

    with pytest.raises(ValueError, match="requires scenario_mix"):
        Pass1Config(n_episodes=2, er_plan={})  # pyright: ignore[reportArgumentType]
    plain = er_config("bin_place", 2).identity()
    planned = er_config("bin_place", 2, er_plan=True).identity()
    assert "er_plan" not in plain
    assert planned["er_plan"] == {"partition_id": None}
    assert {k: v for k, v in planned.items() if k != "er_plan"} == plain
