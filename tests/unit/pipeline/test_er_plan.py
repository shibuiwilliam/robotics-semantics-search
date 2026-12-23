"""ER plan stage (ADR-0023 A-22; ``pipeline/er_plan.py``, ``configs/pipeline/er/plan.yaml``).

Hermetic: no network, no GL context, no API. The Pass 0 frames of the tiny ``bench-erplan``-style
corpora are produced by the REAL Pass 0 writer (``sim._pass0.render.render_slot``: scene facts,
``er-keyframes-v1`` set) with MuJoCo's ``Renderer`` replaced by a ray caster (``mj_multiRay``), so
depth, segmentation and the camera are exact and no OpenGL is needed. The ER side is the ER mock
with injected oracles (the true target positions) or crafted answers.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.pipeline import er_plan as er_plan_module
from robosearch.pipeline._er.config import load_gt_config
from robosearch.pipeline._er.requests import load_prompt_set
from robosearch.pipeline.er_bench import EXIT_NO_PRICE, EXIT_OK, PriceQuote, RunDir
from robosearch.pipeline.er_plan import (
    DEFAULT_PLAN_CONFIG_PATH,
    Pass0Frame,
    PlanError,
    PlanPreconditionError,
    PlanRunner,
    SceneOracle,
    WordingError,
    build_plan_requests,
    decide_plan,
    dry_run_plans,
    evaluate_plans,
    load_plan_config,
    make_pass0_runner,
    pass0_slot_keys,
    plan_partition,
    read_pass0_frame,
    verify_wording,
    visit_order,
    wording_fingerprint,
)
from robosearch.providers.base import ERRequest, ProviderInfo, StructuredOutputError
from robosearch.providers.mock_er import MockEmbodiedReasoner
from robosearch.schemas.er import (
    ER_MODEL_ID,
    ERPartition,
    ERPlanRecord,
    ERPlanRejectReason,
    ERPointList,
    ERRecord,
    ERTrajectory,
    ERTrajectoryStep,
    TrustPolicy,
    TrustThresholds,
    plan_exec_sha256,
)
from robosearch.settings import Tier
from robosearch.sim import import_mujoco
from robosearch.sim._pass0.render import render_slot
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import EpisodeJob
from robosearch.sim.corpus import load_corpus_config
from robosearch.sim.er_keyframes import er_frames_uri
from robosearch.sim.pass0 import Pass0Batch, Pass0Result, pass0_slots, read_scene_facts
from robosearch.storage.er_store import (
    list_er_partitions,
    list_er_plan_partitions,
    read_er_plan_record,
    read_er_record,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists
from tests.unit.sim._er_plan_support import er_config, lake_paths

pytestmark = pytest.mark.unit

CAMERA = "third_person_cam"
TASKS = ("bin_place", "shelf_place", "stack", "cluttered_pick")
ROOT = Path(__file__).resolve().parents[3]
PRICE = PriceQuote("gemini-robotics-er-2-preview", 2.0, 10.0, digest8="abcd1234")
API_INFO = ProviderInfo(
    provider="gemini_api",
    model="gemini-robotics-er-2-preview",
    tier=Tier.API,
    task="er_agent",
)


# ========================================================================= ray-cast Pass 0 render
_REAL: Any = import_mujoco()


class _RayRenderer:
    """``mujoco.Renderer`` stand-in: exact depth, geom ids and a colourful RGB by ray casting."""

    def __init__(self, model: Any, height: int, width: int) -> None:
        self._m, self._h, self._w = model, height, width
        self._mode = "rgb"
        self._data: Any = None
        self._cam = -1

    def __enter__(self) -> _RayRenderer:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def update_scene(self, data: Any, camera: str) -> None:
        self._data = data
        self._cam = int(_REAL.mj_name2id(self._m, _REAL.mjtObj.mjOBJ_CAMERA, camera))

    def enable_depth_rendering(self) -> None:
        self._mode = "depth"

    def disable_depth_rendering(self) -> None:
        self._mode = "rgb"

    def enable_segmentation_rendering(self) -> None:
        self._mode = "seg"

    def disable_segmentation_rendering(self) -> None:
        self._mode = "rgb"

    def _cast(self) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
        m, d = self._m, self._data
        f = (self._h / 2.0) / np.tan(np.radians(float(m.cam_fovy[self._cam])) / 2.0)
        cols, rows = np.meshgrid(np.arange(self._w) + 0.5, np.arange(self._h) + 0.5)
        cam = np.stack(
            [(cols - self._w / 2.0) / f, -(rows - self._h / 2.0) / f, -np.ones_like(cols)], -1
        ).reshape(-1, 3)
        rot = np.asarray(d.cam_xmat[self._cam]).reshape(3, 3)
        pos = np.asarray(d.cam_xpos[self._cam])
        world = cam @ rot.T
        norm = np.linalg.norm(world, axis=1)
        unit = np.ascontiguousarray(world / norm[:, None])
        n = int(unit.shape[0])
        gid = np.full(n, -1, dtype=np.int32)
        dist = np.full(n, -1.0, dtype=np.float64)
        _REAL.mj_multiRay(
            m, d, pos, unit.reshape(-1), np.array([1, 1, 1, 0, 0, 0], np.uint8), True, -1,
            gid, dist, None, n, 100.0,
        )  # fmt: skip
        depth = dist / norm  # distance along the ray -> depth along the optical axis
        return gid.reshape(self._h, self._w), depth.reshape(self._h, self._w)

    def render(self) -> NDArray[Any]:
        gid, depth = self._cast()
        if self._mode == "depth":
            return np.where(gid >= 0, depth, 100.0).astype(np.float32)
        if self._mode == "seg":
            kind = np.where(gid >= 0, int(_REAL.mjtObj.mjOBJ_GEOM), -1)
            return np.stack([gid, kind], -1).astype(np.int32)
        return np.stack(
            [
                (gid % 251).astype(np.uint8),
                ((depth * 40.0) % 255.0).astype(np.uint8),
                (gid >= 0).astype(np.uint8) * 200,
            ],
            -1,
        )


class _RayMujoco:
    """The real ``mujoco`` module except for ``Renderer``."""

    Renderer = _RayRenderer

    def __getattr__(self, name: str) -> Any:
        return getattr(_REAL, name)


def render_pass0(config: Pass1Config, lake: LakePaths, indices: Sequence[int]) -> Pass0Batch:
    """The Pass 0 of the given slots through the production writer (no GL)."""
    jobs = pass0_slots(config, indices)
    keys = pass0_slot_keys(config, jobs)  # the real freshness key: the runner refuses stale facts
    results: list[Pass0Result] = []
    for job in jobs:
        uri = render_slot(
            job, config, lake, camera=CAMERA, width=320, height=240, slot_key=keys[job.episode_id],
            mujoco_module=_RayMujoco(),
        )  # fmt: skip
        results.append(Pass0Result(job.episode_id, job.index, uri, True, None))
    return Pass0Batch(results=tuple(results), failures={}, reports=())


def _dump(data: object) -> str:
    return yaml.safe_dump(data)  # pyright: ignore[reportUnknownMemberType]


# ================================================================================== the worlds
@dataclass(frozen=True)
class World:
    config: Pass1Config
    jobs: list[EpisodeJob]
    data_dir: Path
    lake: LakePaths


@pytest.fixture(scope="module")
def worlds(tmp_path_factory: pytest.TempPathFactory) -> dict[str, World]:
    """One rendered tiny corpus per task (2 slots: one per robot)."""
    out: dict[str, World] = {}
    for task in TASKS:
        root = tmp_path_factory.mktemp(f"plan-{task}")
        config = er_config(task, 2)
        lake = lake_paths(root)
        render_pass0(config, lake, [0, 1])
        out[task] = World(config, pass0_slots(config), root, lake)
    return out


@pytest.fixture(scope="module")
def six_slots(tmp_path_factory: pytest.TempPathFactory) -> World:
    """Six ``bin_place`` slots (every slot has a Pass 0 frame): stop / resume / window tests."""
    root = tmp_path_factory.mktemp("plan-six")
    config = er_config("bin_place", 6)
    lake = lake_paths(root)
    render_pass0(config, lake, list(range(6)))
    return World(config, pass0_slots(config), root, lake)


def fresh(world: World, tmp_path: Path) -> World:
    """A private copy of a rendered world (a test that writes records must not leak)."""
    target = tmp_path / "copy"
    shutil.copytree(world.data_dir, target)
    return World(world.config, world.jobs, target, lake_paths(target))


def mock(
    oracle: Callable[[ERRequest, type[BaseModel]], BaseModel] | None = None,
) -> MockEmbodiedReasoner:
    return MockEmbodiedReasoner(oracle, task="er_agent")


def runner_for(
    world: World, oracle: Any = None, **kwargs: Any
) -> tuple[PlanRunner, MockEmbodiedReasoner]:
    reasoner = mock(SceneOracle(world.lake, world.jobs) if oracle is None else oracle)
    return PlanRunner(world.lake, world.config, reasoner, **kwargs), reasoner


# ===================================================================== answers from world points
def frame_of(world: World, index: int) -> Pass0Frame:
    frame = read_pass0_frame(world.lake, world.jobs[index], load_plan_config(), slot_key=None)
    assert frame is not None
    return frame


def to_norm(frame: Pass0Frame, xyz: tuple[float, float, float]) -> tuple[int, int]:
    """World point -> ER ``(y, x)`` in 0..1000 (asserts the point is in the image)."""
    u, v, d = frame.view.project(np.asarray(xyz, dtype=np.float64))
    assert float(d) > 0 and bool(frame.view.in_image(u, v)), f"{xyz} is not in the image"
    return (
        round(float(v) / frame.height * 1000.0),
        round(float(u) / frame.width * 1000.0),
    )


def traj(frame: Pass0Frame, points: Sequence[tuple[float, float, float]]) -> ERTrajectory:
    steps: list[ERTrajectoryStep] = []
    for i, p in enumerate(points):
        y, x = to_norm(frame, p)
        steps.append(ERTrajectoryStep(step=i, y=y, x=x, action=f"step {i}"))
    return ERTrajectory(steps=tuple(steps))


def true_points(frame: Pass0Frame) -> list[tuple[float, float, float]]:
    """Pick (target centre), a transit point and the place point (when the task has one)."""
    facts = frame.facts
    t = facts.target.pos_m
    pts = [(t[0], t[1], t[2])]
    if facts.place.xy_m is not None and facts.task_type != "cluttered_pick":
        px, py = facts.place.xy_m
        pts.append((0.5 * (t[0] + px), 0.5 * (t[1] + py), facts.table_top_z_m))
        pts.append((px, py, facts.place.height_m or facts.table_top_z_m))
    else:
        pts.append((t[0], t[1], t[2]))
    return pts


def decide(
    world: World, index: int, trajectory: ERTrajectory | None, *, frame: Pass0Frame | None = None,
    point: ERPointList | None = None, **kw: Any,
) -> ERPlanRecord:  # fmt: skip
    cfg = load_plan_config()
    fr = frame if frame is not None else frame_of(world, index)
    return decide_plan(
        job=world.jobs[index],
        frame=fr,
        pass1_config=world.config,
        plan_config=cfg,
        gt=load_gt_config(),
        partition_id=PARTITION,
        trajectory=trajectory,
        point=point,
        **kw,
    )


PARTITION = plan_partition(
    ProviderInfo(provider="mock", model="mock", revision="mock", tier=Tier.MOCK, task="er_agent"),
    load_prompt_set(),
    load_plan_config(),
).partition_id


def robot_of(world: World, index: int) -> str:
    return str(world.jobs[index].params["robot_model"])


# ======================================================================================== config
def test_plan_yaml_loads_and_pins_the_reused_wording() -> None:
    cfg = load_plan_config()
    prompts = load_prompt_set()
    assert (cfg.prompt_version, cfg.task) == ("er-plan-v1", "er_agent")
    assert cfg.item_ids == ("erb-traj-v1/K0", "erb-point-named-v1/K0")
    assert (cfg.requests.trajectory.cap, cfg.requests.point.cap) == (3072, 1024)
    assert (cfg.selection.target_accepted, cfg.lift.min_steps, cfg.lift.max_via) == (300, 2, 4)
    assert cfg.frame.resolution == (320, 240) and cfg.partition.thinking_level == "low"
    assert wording_fingerprint(prompts, cfg) == cfg.wording.sha256
    verify_wording(prompts, cfg)
    assert len(cfg.digest()) == 64


def test_a_changed_wording_or_cap_is_refused_not_silently_reused() -> None:
    cfg = load_plan_config()
    prompts = load_prompt_set()
    spec = prompts.prompts["erb-traj-v1"]
    changed = prompts.model_copy(
        update={
            "prompts": {
                **prompts.prompts,
                "erb-traj-v1": spec.model_copy(update={"template": spec.template + " Hurry."}),
            }
        }
    )
    with pytest.raises(WordingError, match="new plan prompt version"):
        verify_wording(changed, cfg)
    assert wording_fingerprint(changed, cfg) != cfg.wording.sha256
    other_cap = prompts.model_copy(
        update={
            "prompts": {**prompts.prompts, "erb-traj-v1": spec.model_copy(update={"cap_low": 4000})}
        }
    )
    with pytest.raises(WordingError, match="cap"):
        verify_wording(other_cap, cfg)
    with pytest.raises(WordingError, match="prompt set"):
        verify_wording(prompts.model_copy(update={"prompt_version": "erb-v2"}), cfg)


def test_plan_yaml_rejects_unknown_keys_and_inconsistent_ids(tmp_path: Path) -> None:
    raw: dict[str, Any] = yaml.safe_load(DEFAULT_PLAN_CONFIG_PATH.read_text(encoding="utf-8"))
    bad = tmp_path / "bad.yaml"
    bad.write_text(_dump({**raw, "typo": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_plan_config(bad)
    raw["requests"]["point"]["item_id"] = "erb-point-named-v1/K1"
    bad.write_text(_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="item_id"):
        load_plan_config(bad)


def test_the_partition_is_the_plan_partition_of_the_provider_identity() -> None:
    prompts, cfg = load_prompt_set(), load_plan_config()
    part = plan_partition(API_INFO, prompts, cfg)
    assert part.partition_id.startswith("gemini-robotics-er-2-preview__er-plan-v1__")
    assert part.options["caps"] == {"erb-point-named-v1": 1024, "erb-traj-v1": 3072}
    assert part.options["keyframe_rule"] == "pass0-t0-v1" and part.options["store"] is False
    assert part.options["resolution"] == [320, 240]
    assert plan_partition(API_INFO, prompts, cfg) == part
    # a different keyframe rule is a different partition (D-5)
    other = cfg.model_copy(update={"frame": cfg.frame.model_copy(update={"keyframe_rule": "x"})})
    assert plan_partition(API_INFO, prompts, other).partition_id != part.partition_id
    assert isinstance(part, ERPartition)


# ===================================================================================== requests
def test_two_requests_per_slot_with_the_bench_wording_on_the_pass0_frame(
    worlds: dict[str, World],
) -> None:
    cfg, prompts = load_plan_config(), load_prompt_set()
    for task in TASKS:
        world = worlds[task]
        frame = frame_of(world, 0)
        requests = build_plan_requests(frame, world.jobs[0], prompts, cfg)
        assert [r.item_id for r in requests] == list(cfg.item_ids)
        traj_req, point_req = requests
        shape = frame.facts.target_shape
        goal = prompts.trajectory_goals[task]
        assert (
            traj_req.request.prompt
            == prompts.spec("erb-traj-v1")
            .template.replace("{shape}", shape)
            .replace("{goal}", goal)
            .strip()
        )
        assert (
            point_req.request.prompt
            == prompts.spec("erb-point-named-v1").template.replace("{shape}", shape).strip()
        )
        assert (traj_req.request.max_output_tokens, point_req.request.max_output_tokens) == (
            3072,
            1024,
        )
        assert traj_req.schema is ERTrajectory and point_req.schema is ERPointList
        for br in requests:
            (sent,) = br.request.frames
            assert (sent.label, sent.camera, sent.t_sec) == ("K0", CAMERA, 0.0)
            assert np.array_equal(sent.image, frame.rgb) and sent.image.shape == (240, 320, 3)
            assert br.request.thinking_level == "low" and br.request.tools == ()
            assert br.request.system_instruction == prompts.system_instruction
            (ref,) = br.frames
            assert (ref.label, ref.frame_index, ref.t_sec) == ("K0", 0, 0.0)


def test_a_wrong_camera_or_a_foreign_directory_is_not_a_pass0_frame(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    cfg = load_plan_config()
    other_cam = cfg.model_copy(
        update={"frame": cfg.frame.model_copy(update={"camera": "wrist_cam"})}
    )
    assert (
        read_pass0_frame(world.lake, world.jobs[0], other_cam, slot_key=None) is None
    )  # no such set
    # facts of another episode in this slot's directory
    foreign = read_scene_facts(world.lake, world.jobs[1].episode_id)
    assert foreign is not None
    target = tmp_path / "copy" / "lake" / "episodes" / world.jobs[0].episode_id / "er_frames"
    files = list(target.glob("pass0_scene_facts.json"))
    assert len(files) == 1
    files[0].write_bytes(foreign.canonical_bytes())
    from robosearch.pipeline.er_plan import PlanError

    with pytest.raises(PlanError, match="not the t = 0 frame"):
        read_pass0_frame(world.lake, world.jobs[0], cfg, slot_key=None)


# ========================================================================= oracle plans: accepted
@pytest.mark.parametrize("task", TASKS)
def test_oracle_plans_are_accepted_and_the_record_validates(
    worlds: dict[str, World], task: str, tmp_path: Path
) -> None:
    world = fresh(worlds[task], tmp_path)
    runner, reasoner = runner_for(world)
    report = runner.run()
    assert (report.n_accepted, report.n_rejected, report.stopped) == (2, 0, "exhausted")
    assert reasoner.call_count == 4 and report.n_called == 4  # two requests per slot
    pid = runner.partition.partition_id
    for job in world.jobs:
        plan = read_er_plan_record(world.lake, job.episode_id, pid)
        assert plan is not None and plan.status == "accepted", (task, plan)
        assert ERPlanRecord.from_canonical_bytes(plan.canonical_bytes()) == plan
        facts = read_scene_facts(world.lake, job.episode_id)
        assert facts is not None and plan.exec is not None
        target = facts.target.pos_m
        assert plan.exec.pick_xy_m == pytest.approx((target[0], target[1]), abs=0.012)
        assert plan.waypoints[0].kind == "pick"
        assert plan.diagnostics.pick_on_target is True
        assert plan.diagnostics.pick_nearest_entity == facts.target.name
        assert (
            plan.diagnostics.pick_xy_error_m is not None
            and plan.diagnostics.pick_xy_error_m < 0.012
        )
        assert all(c.passed for c in plan.checks)
        assert [c.name for c in plan.checks] == [
            "min_steps", "depth_valid", "inside_workspace", "ik_reachable", "path_clear",
        ]  # fmt: skip
        assert len(plan.exec.via_xy_m) == 1
        assert plan_exec_sha256(plan.exec) == plan_exec_sha256(
            type(plan.exec).model_validate(plan.exec.model_dump())
        )
        if task == "cluttered_pick":
            assert plan.exec.place_xy_m is None
            assert not any(w.kind == "place" for w in plan.waypoints)
        else:
            assert facts.place.xy_m is not None and plan.exec.place_xy_m is not None
            # the near wall of a bin hides part of its floor: the lift of a point aimed at the
            # floor centre lands on the wall (still the bin; a real ER faces the same occlusion)
            assert plan.exec.place_xy_m == pytest.approx(
                facts.place.xy_m, abs=0.10 if task == "bin_place" else 0.03
            )
            assert plan.waypoints[-1].kind == "place"
            assert plan.diagnostics.place_in_target_region is True
        assert plan.er_item_ids == ("erb-traj-v1/K0", "erb-point-named-v1/K0")
        record = read_er_record(world.lake, job.episode_id, pid)
        assert record is not None
        assert plan.er_request_sha256s == tuple(
            {i.item_id: i.request_sha256 for i in record.items}[n] for n in plan.er_item_ids
        )
        assert (plan.robot_model, plan.task_type, plan.image_size) == (
            job.params["robot_model"], task, (320, 240),
        )  # fmt: skip
    assert list_er_plan_partitions(world.lake, world.jobs[0].episode_id) == [pid]
    assert list_er_partitions(world.lake, world.jobs[0].episode_id) == [
        pid
    ]  # the plan file is not a partition


# ============================================================================== reject reasons
def test_no_valid_trajectory_when_the_answer_is_invalid_after_the_retries(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)

    def failing(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        if schema is ERTrajectory:
            raise StructuredOutputError("invalid", attempts=3, validation_errors=["bad"])
        return oracle(request, schema)

    runner, _ = runner_for(world, failing)
    report = runner.run()
    assert report.rejected_by_reason == {"no_valid_trajectory": 2} and report.n_accepted == 0
    plan = read_er_plan_record(world.lake, world.jobs[0].episode_id, runner.partition.partition_id)
    assert plan is not None and plan.reject_reason is ERPlanRejectReason.no_valid_trajectory
    assert plan.exec is None and plan.waypoints == () and plan.checks == ()
    record = read_er_record(world.lake, world.jobs[0].episode_id, runner.partition.partition_id)
    assert record is not None
    status = {i.item_id: (i.status, i.error_class) for i in record.items}
    assert status["erb-traj-v1/K0"][0] == "failed" and status["erb-point-named-v1/K0"][0] == "ok"
    assert plan.diagnostics.pick_on_target is True  # the point answer still gives a diagnostic


def test_too_few_steps_and_the_point_is_the_recorded_pick_source(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)

    def one_step(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        answer = oracle(request, schema)
        if isinstance(answer, ERTrajectory):
            return ERTrajectory(steps=answer.steps[:1])
        return answer

    runner, _ = runner_for(world, one_step)
    report = runner.run()
    assert report.rejected_by_reason == {"too_few_steps": 2}
    plan = read_er_plan_record(world.lake, world.jobs[0].episode_id, runner.partition.partition_id)
    assert plan is not None and plan.exec is None
    assert [c.name for c in plan.checks] == ["min_steps"] and not plan.checks[0].passed
    # direct: an empty trajectory uses the named point as the (recorded) pick
    frame = frame_of(world, 0)
    t = world.jobs[0]
    point = ERPointList.model_validate(
        [{"point": list(to_norm(frame, true_points(frame)[0])), "label": "box"}]
    )
    rec = decide(world, 0, ERTrajectory(steps=()), point=point)
    assert rec.reject_reason is ERPlanRejectReason.too_few_steps
    assert [(w.kind, w.source) for w in rec.waypoints] == [("pick", "point_named")]
    assert rec.waypoints[0].xyz_world_m is not None and rec.diagnostics.pick_on_target is True
    assert t.episode_id == rec.episode_id


def test_depth_invalid_for_no_measurement_saturation_and_outside_the_image(
    worlds: dict[str, World],
) -> None:
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    answer = traj(frame, true_points(frame))
    ok = decide(world, 0, answer)
    assert ok.status == "accepted"
    pick = ok.waypoints[0].pixel
    row, col = int(pick[1]), int(pick[0])
    for bad in (0, 65535):
        depth = frame.depth_mm.copy()
        depth[row, col] = bad
        rec = decide(world, 0, answer, frame=dataclasses.replace(frame, depth_mm=depth))
        assert rec.reject_reason is ERPlanRejectReason.depth_invalid
        assert rec.waypoints[0].depth_mm is None and rec.waypoints[0].xyz_world_m is None
        assert [c.name for c in rec.checks] == ["min_steps", "depth_valid"]
        assert rec.checks[1].value == 1.0 and rec.exec is None
    # the far image edge (x = 1000 is u == W) holds no pixel
    edge = ERTrajectory(
        steps=(
            ERTrajectoryStep(step=0, y=500, x=1000, action="grasp"),
            ERTrajectoryStep(step=1, y=500, x=500, action="place"),
        )
    )
    assert decide(world, 0, edge).reject_reason is ERPlanRejectReason.depth_invalid
    assert decide(world, 0, edge).diagnostics.pick_xy_error_m is None  # no lift, no error


@pytest.mark.parametrize(
    "xyz",
    [(0.3, 0.50, 0.40), (0.3, -0.50, 0.40), (0.15, 0.0, 0.40)],
    ids=["beyond the left edge", "beyond the right edge", "behind the near edge"],
)
def test_outside_the_workspace_box(
    worlds: dict[str, World], xyz: tuple[float, float, float]
) -> None:
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    pts = true_points(frame)
    rec = decide(world, 0, traj(frame, [pts[0], xyz, pts[2]]))
    assert rec.reject_reason is ERPlanRejectReason.outside_workspace, rec.checks
    assert [c.name for c in rec.checks][-1] == "inside_workspace" and rec.checks[-1].value == 1.0
    assert rec.exec is None and all(w.xyz_world_m is not None for w in rec.waypoints)


def test_a_point_on_the_robot_is_outside_the_surface_band(worlds: dict[str, World]) -> None:
    """z of the lifted point, not only xy: a pixel on the arm is well above every surface."""
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    robot_mask = frame.entity_mask("robot")
    assert robot_mask.any()
    rows, cols = np.nonzero(robot_mask)
    k = int(np.argmin(rows))  # the highest robot pixel in the image
    y, x = round((rows[k] + 0.5) / frame.height * 1000), round((cols[k] + 0.5) / frame.width * 1000)
    pts = true_points(frame)
    answer = ERTrajectory(
        steps=(
            ERTrajectoryStep(
                step=0, y=to_norm(frame, pts[0])[0], x=to_norm(frame, pts[0])[1], action="a"
            ),
            ERTrajectoryStep(step=1, y=y, x=x, action="b"),
            ERTrajectoryStep(
                step=2, y=to_norm(frame, pts[2])[0], x=to_norm(frame, pts[2])[1], action="c"
            ),
        )
    )
    rec = decide(world, 0, answer)
    assert rec.reject_reason is ERPlanRejectReason.outside_workspace


def test_ik_unreachable_inside_the_box(worlds: dict[str, World]) -> None:
    """The box is a coarse filter: a point at the near edge is in the box and not reachable by the
    Panda (the same point is reachable by the UR5e)."""
    world = worlds["bin_place"]
    idx = next(i for i in range(2) if robot_of(world, i) == "franka_panda")
    frame = frame_of(world, idx)
    pts = true_points(frame)
    spot = (0.22, 0.0, frame.facts.table_top_z_m)
    rec = decide(world, idx, traj(frame, [pts[0], spot, pts[2]]))
    assert rec.reject_reason is ERPlanRejectReason.ik_unreachable, rec.checks
    assert [c.name for c in rec.checks][-1] == "ik_reachable"
    assert rec.checks[-1].value is not None and rec.checks[-1].value > 0.01
    assert rec.exec is None
    # the same answer is fine for the other robot (its IK reaches the point)
    other = next(i for i in range(2) if i != idx)
    frame2 = frame_of(world, other)
    pts2 = true_points(frame2)
    assert decide(world, other, traj(frame2, [pts2[0], spot, pts2[2]])).status == "accepted"


def test_path_blocked_by_a_tall_obstacle_between_pick_and_place(worlds: dict[str, World]) -> None:
    from robosearch.sim._pass0.facts import EntityFact

    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    facts = frame.facts
    pts = true_points(frame)
    answer = traj(frame, pts)
    assert decide(world, 0, answer).status == "accepted"
    mid_x, mid_y = 0.5 * (pts[0][0] + pts[2][0]), 0.5 * (pts[0][1] + pts[2][1])
    wall = EntityFact(
        name="obstacle_9", kind="obstacle", shape="cylinder",
        pos_m=(mid_x, mid_y, facts.table_top_z_m + 0.3), size_m=(0.05, 0.3),
    )  # fmt: skip
    blocked = dataclasses.replace(
        frame, facts=facts.model_copy(update={"entities": (*facts.entities, wall)})
    )
    rec = decide(world, 0, answer, frame=blocked)
    assert rec.reject_reason is ERPlanRejectReason.path_blocked
    assert [c.name for c in rec.checks][-1] == "path_clear" and not rec.checks[-1].passed
    # a low distractor is passed over
    low = EntityFact(
        name="distractor_9", kind="distractor", shape="box",
        pos_m=(mid_x, mid_y, facts.table_top_z_m + 0.01), size_m=(0.02, 0.02, 0.01),
    )  # fmt: skip
    passable = dataclasses.replace(
        frame, facts=facts.model_copy(update={"entities": (*facts.entities, low)})
    )
    assert decide(world, 0, answer, frame=passable).status == "accepted"


def test_the_checks_run_in_the_a22_order_and_the_first_failure_wins(
    worlds: dict[str, World],
) -> None:
    """Too few steps beats everything; a depth failure hides a workspace failure."""
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    pts = true_points(frame)
    outside = (0.3, 0.50, 0.40)
    depth = frame.depth_mm.copy()
    y, x = to_norm(frame, outside)
    depth[min(239, int(y / 1000 * 240)), min(319, int(x / 1000 * 320))] = 0
    both = dataclasses.replace(frame, depth_mm=depth)
    rec = decide(world, 0, traj(frame, [pts[0], outside, pts[2]]), frame=both)
    assert rec.reject_reason is ERPlanRejectReason.depth_invalid
    # the reject reasons of the schema are exactly the six of A-22
    assert [r.value for r in ERPlanRejectReason] == [
        "no_valid_trajectory", "too_few_steps", "depth_invalid",
        "outside_workspace", "ik_unreachable", "path_blocked",
    ]  # fmt: skip


# ======================================================================== off-object diagnostics
def test_an_off_object_plan_is_recorded_as_a_diagnostic_and_still_accepted(
    worlds: dict[str, World],
) -> None:
    """ER points 6 cm beside the target: physically feasible, so it is accepted; the diagnostic says
    it is off the object (A-22: never blocking)."""
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    facts = frame.facts
    pts = true_points(frame)
    t = facts.target.pos_m
    aside = (t[0], t[1] + 0.06, facts.table_top_z_m)
    rec = decide(world, 0, traj(frame, [aside, pts[1], pts[2]]))
    assert rec.status == "accepted" and rec.exec is not None, rec.checks
    d = rec.diagnostics
    assert d.pick_on_target is False
    assert d.pick_xy_error_m is not None and 0.045 < d.pick_xy_error_m < 0.08
    assert d.pick_nearest_entity == facts.target.name  # the target is still the nearest entity
    assert rec.exec.pick_xy_m == pytest.approx((aside[0], aside[1]), abs=0.012)
    # a place point outside the bin region is flagged too (and not blocking)
    away = (pts[2][0], pts[2][1] + 0.12, facts.table_top_z_m)
    rec2 = decide(world, 0, traj(frame, [pts[0], pts[1], away]))
    assert rec2.status == "accepted" and rec2.diagnostics.place_in_target_region is False


def test_the_wrong_object_in_a_cluttered_scene_is_a_diagnostic(worlds: dict[str, World]) -> None:
    """ER points at a distractor (a pixel of its own mask): wrong object, feasible, so accepted with
    a diagnostic; the pick xy error is measured against the TRUE target."""
    world = worlds["cluttered_pick"]
    seen = accepted = 0
    for idx in range(2):
        frame = frame_of(world, idx)
        for e in frame.facts.entities:
            mask = frame.entity_mask(e.name)
            if e.kind != "distractor" or int(mask.sum()) < 5:
                continue
            rows, cols = np.nonzero(mask)
            k = int(np.argmin((rows - rows.mean()) ** 2 + (cols - cols.mean()) ** 2))
            y, x = (
                round((rows[k] + 0.5) / frame.height * 1000),
                round((cols[k] + 0.5) / frame.width * 1000),
            )
            step = ERTrajectoryStep(step=0, y=y, x=x, action="grasp")
            rec = decide(
                world, idx, ERTrajectory(steps=(step, step.model_copy(update={"step": 1})))
            )
            d = rec.diagnostics
            assert d.pick_on_target is False and d.pick_nearest_entity == e.name
            assert d.pick_xy_error_m is not None and d.pick_xy_error_m > 0.02
            seen += 1
            accepted += rec.status == "accepted"
    assert seen > 0
    assert accepted > 0  # wrong object and feasible: it is in the corpus, with its diagnostic


def test_up_to_four_via_points_are_selected_evenly(worlds: dict[str, World]) -> None:
    world = worlds["bin_place"]
    frame = frame_of(world, 0)
    pts = true_points(frame)
    t, p = pts[0], pts[2]
    # 12 intermediate transit points along the straight line at table height
    mids = [
        (
            t[0] + (p[0] - t[0]) * (i + 1) / 13,
            t[1] + (p[1] - t[1]) * (i + 1) / 13,
            frame.facts.table_top_z_m,
        )
        for i in range(12)
    ]
    rec = decide(world, 0, traj(frame, [t, *mids, p]))
    assert rec.status == "accepted" and rec.exec is not None
    vias = [w for w in rec.waypoints if w.kind == "via"]
    assert len(vias) == 4 == len(rec.exec.via_xy_m)
    assert [w.kind for w in rec.waypoints] == ["pick", "via", "via", "via", "via", "place"]
    assert [w.source for w in rec.waypoints][1] == "traj_step:1"  # first and last of the 12 kept
    assert vias[-1].source == "traj_step:12"
    assert [w.index for w in rec.waypoints] == list(range(6))


def test_cluttered_pick_has_no_place_and_the_last_step_is_transit(worlds: dict[str, World]) -> None:
    world = worlds["cluttered_pick"]
    frame = frame_of(world, 0)
    t = frame.facts.target.pos_m
    lift_pt = (t[0] - 0.04, t[1], frame.facts.table_top_z_m)
    rec = decide(world, 0, traj(frame, [(t[0], t[1], t[2]), lift_pt, (t[0] - 0.02, t[1], t[2])]))
    assert rec.exec is not None and rec.exec.place_xy_m is None
    assert [w.kind for w in rec.waypoints] == ["pick", "via", "via"]
    assert rec.diagnostics.place_in_target_region is None


# ================================================================================ runner behaviour
def test_the_stage_stops_at_target_accepted_and_touches_no_later_slot(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    runner, reasoner = runner_for(world)
    report = runner.run(target_accepted=3, run_dir=RunDir(tmp_path / "run"))
    assert (report.n_accepted, report.stopped, report.n_visited) == (3, "target_accepted", 3)
    assert reasoner.call_count == 6
    pid = runner.partition.partition_id
    for job in world.jobs[:3]:
        assert read_er_plan_record(world.lake, job.episode_id, pid) is not None
    for job in world.jobs[3:]:  # not visited: no ER record and no plan record
        assert read_er_record(world.lake, job.episode_id, pid) is None
        assert read_er_plan_record(world.lake, job.episode_id, pid) is None
    events = RunDir(tmp_path / "run").events()
    assert events[0]["event"] == "run_start" and events[-1]["stopped"] == "target_accepted"
    assert sum(1 for e in events if e["event"] == "slot_done") == 3
    assert "/" not in " ".join(
        str(v) for e in events for v in e.values() if isinstance(v, str) and v.startswith("/")
    )
    # raising the target continues from where it stopped, with no repeated call
    again = runner.run(target_accepted=5)
    assert again.n_already_planned == 3 and again.n_accepted == 5 and again.n_called == 4
    assert reasoner.call_count == 10


def test_rejections_do_not_count_towards_the_target(six_slots: World, tmp_path: Path) -> None:
    world = fresh(six_slots, tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)
    asked: list[str] = []

    def flaky(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        answer = oracle(request, schema)
        if isinstance(answer, ERTrajectory):
            asked.append(request.frames[0].image_sha256)
            if len(set(asked)) in (1, 3):  # the 1st and the 3rd slot answer with one step
                return ERTrajectory(steps=answer.steps[:1])
        return answer

    runner, _ = runner_for(world, flaky)
    report = runner.run(target_accepted=2)
    assert report.n_accepted == 2 and report.n_rejected == 2 and report.n_visited == 4
    assert report.rejected_by_reason == {"too_few_steps": 2} and report.stopped == "target_accepted"
    assert "too_few_steps: 2" not in report.render() and "too_few_steps 2" in report.render()


class _Killed(Exception):
    """A run-stopping error (an unclassified failure): the run stops, nothing is recorded."""


def test_a_killed_run_resumes_without_repeating_a_model_call(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)
    calls = {"n": 0}

    def dying(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        calls["n"] += 1
        if calls["n"] == 6:  # the second item of slot 3 never arrives
            raise _Killed("killed")
        return oracle(request, schema)

    first, _ = runner_for(world, dying)
    with pytest.raises(_Killed):
        first.run(target_accepted=4)
    pid = first.partition.partition_id
    # slots 0 and 1 finished; slot 2 has its trajectory item stored and no plan record
    assert read_er_plan_record(world.lake, world.jobs[1].episode_id, pid) is not None
    assert read_er_plan_record(world.lake, world.jobs[2].episode_id, pid) is None
    partial = read_er_record(world.lake, world.jobs[2].episode_id, pid)
    assert partial is not None and [i.item_id for i in partial.items] == ["erb-traj-v1/K0"]

    second, reasoner2 = runner_for(world)
    report = second.run(target_accepted=4)
    assert report.n_accepted == 4 and report.n_already_planned == 2
    # the missing point item of slot 2, then both items of slot 3 (the 4th accepted plan: stop)
    assert reasoner2.call_count == 3
    assert report.n_already_recorded == 1
    # a complete rerun asks nothing at all
    third, reasoner3 = runner_for(world)
    again = third.run(target_accepted=4)
    assert reasoner3.call_count == 0 and again.n_called == 0 and again.n_already_planned == 4


def test_a_complete_er_record_needs_no_model_call_to_write_the_plan(
    six_slots: World, tmp_path: Path
) -> None:
    """Killed between the ER record and the plan record: the plan is recomputed from the stored
    answers (deterministically, byte for byte), no model call."""
    world = fresh(six_slots, tmp_path)
    runner, _ = runner_for(world)
    runner.run(target_accepted=1)
    pid = runner.partition.partition_id
    eid = world.jobs[0].episode_id
    first = read_er_plan_record(world.lake, eid, pid)
    assert first is not None
    plan_file = tmp_path / "copy" / "lake" / "episodes" / eid / "er" / f"{pid}.plan.json"
    assert plan_file.is_file()
    plan_file.unlink()
    runner2, reasoner2 = runner_for(world)
    runner2.run(target_accepted=1)
    assert reasoner2.call_count == 0
    assert read_er_plan_record(world.lake, eid, pid) == first
    assert plan_file.read_bytes() == first.canonical_bytes()


def test_a_failed_item_is_not_asked_again_unless_retry_failed(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)

    def fail_once_then_ok(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        if schema is ERTrajectory and not hasattr(fail_once_then_ok, "done"):
            fail_once_then_ok.done = True  # type: ignore[attr-defined]
            raise StructuredOutputError("invalid", attempts=3, validation_errors=["bad"])
        return oracle(request, schema)

    runner, reasoner = runner_for(world, fail_once_then_ok)
    runner.run(target_accepted=1)
    eid = world.jobs[0].episode_id
    pid = runner.partition.partition_id
    plan = read_er_plan_record(world.lake, eid, pid)
    assert plan is not None and plan.reject_reason is ERPlanRejectReason.no_valid_trajectory
    n = reasoner.call_count
    runner.run(target_accepted=1)  # the plan record exists: nothing is asked
    assert reasoner.call_count == n
    # a retry needs the plan record gone as well (the decision was taken on the failed item)
    for suffix in (".plan.json",):
        (tmp_path / "copy" / "lake" / "episodes" / eid / "er" / f"{pid}{suffix}").unlink()
    runner.run(target_accepted=1, retry_failed=True)
    plan2 = read_er_plan_record(world.lake, eid, pid)
    assert plan2 is not None and plan2.status == "accepted"


def test_no_plan_record_and_no_call_for_a_slot_without_a_pass0_frame(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    # remove the Pass 0 output of slot 0
    shutil.rmtree(tmp_path / "copy" / "lake" / "episodes" / world.jobs[0].episode_id)
    runner, reasoner = runner_for(world)
    report = runner.run(target_accepted=2)
    assert report.skipped == {"no_pass0": 1} and report.n_accepted == 2 and report.n_visited == 3
    pid = runner.partition.partition_id
    assert reasoner.call_count == 4
    assert not exists(world.lake.er_plan_record(world.jobs[0].episode_id, pid))
    assert not exists(world.lake.er_record(world.jobs[0].episode_id, pid))
    assert read_er_plan_record(world.lake, world.jobs[0].episode_id, pid) is None
    # nothing at all with no frames anywhere
    empty = fresh(six_slots, tmp_path / "e")
    for job in empty.jobs:
        shutil.rmtree(tmp_path / "e" / "copy" / "lake" / "episodes" / job.episode_id)
    r2, m2 = runner_for(empty)
    rep2 = r2.run()
    assert rep2.skipped == {"no_pass0": 6} and m2.call_count == 0 and rep2.stopped == "exhausted"
    assert rep2.n_accepted == rep2.n_rejected == 0


def test_pass0_runs_lazily_in_windows_and_never_beyond_the_stop(tmp_path: Path) -> None:
    config = er_config("bin_place", 8)
    lake = lake_paths(tmp_path)
    windows: list[list[int]] = []

    rendered: list[int] = []

    def pass0(indices: Sequence[int]) -> Pass0Batch:
        windows.append(list(indices))
        todo = [
            i for i in indices if read_scene_facts(lake, pass0_slots(config)[i].episode_id) is None
        ]
        rendered.extend(todo)  # like run_pass0: a slot that is done costs nothing
        return render_pass0(config, lake, todo)

    cfg = load_plan_config()
    cfg = cfg.model_copy(
        update={"selection": cfg.selection.model_copy(update={"pass0_lookahead": 3})}
    )
    world = World(config, pass0_slots(config), tmp_path, lake)
    runner = PlanRunner(
        lake, config, mock(SceneOracle(lake, world.jobs, cfg)), plan_config=cfg, pass0_runner=pass0
    )
    report = runner.run(target_accepted=4)
    assert report.n_accepted == 4 and report.stopped == "target_accepted"
    assert windows == [
        [0, 1, 2],
        [3, 4, 5],
    ]  # window of 3 slots, the second only because slot 3 was needed
    assert report.n_pass0_rendered == 6 and rendered == [0, 1, 2, 3, 4, 5]
    for job in world.jobs[6:]:  # slots 6 and 7 are never rendered
        assert read_pass0_frame(lake, job, cfg, slot_key=None) is None
    # a resumed run offers no slot that already has a plan record and renders nothing new
    windows.clear()
    rendered.clear()
    runner.run(target_accepted=4)
    assert windows == [[4, 5]] and rendered == []


def test_pass0_failures_are_counted_and_skipped(tmp_path: Path) -> None:
    config = er_config("bin_place", 3)
    lake = lake_paths(tmp_path)
    jobs = pass0_slots(config)

    def pass0(indices: Sequence[int]) -> Pass0Batch:
        keep = [i for i in indices if i != 1]
        batch = render_pass0(config, lake, keep)
        return Pass0Batch(batch.results, {jobs[1].episode_id: "render crashed"}, ())

    runner = PlanRunner(lake, config, mock(SceneOracle(lake, jobs)), pass0_runner=pass0)
    report = runner.run()
    assert report.skipped == {"pass0_failed": 1} and report.n_accepted == 2


def test_make_pass0_runner_calls_run_pass0_with_the_plan_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import robosearch.pipeline.er_plan as module

    seen: dict[str, Any] = {}

    def fake(config: Pass1Config, lake: LakePaths, **kw: Any) -> str:
        seen.update(kw)
        return "batch"

    monkeypatch.setattr(module, "run_pass0", fake)
    runner = make_pass0_runner(er_config("bin_place", 2), lake_paths(tmp_path), max_workers=2)
    assert runner([0]) == "batch"  # type: ignore[comparison-overlap]
    assert seen == {
        "indices": [0], "camera": CAMERA, "width": 320, "height": 240, "max_workers": 2,
        "menagerie_root": None,
    }  # fmt: skip


def test_only_the_er_agent_task_is_accepted(six_slots: World, tmp_path: Path) -> None:
    for task in ("er_bench", "er_judge", "er_annotate", "er_baseline"):
        with pytest.raises(ValueError, match="er_agent"):
            PlanRunner(six_slots.lake, six_slots.config, MockEmbodiedReasoner(task=task))
        with pytest.raises(ValueError, match="er_agent"):
            dry_run_plans(
                six_slots.lake, six_slots.config,
                ProviderInfo(provider="mock", model="mock", tier=Tier.MOCK, task=task),
            )  # fmt: skip


def test_max_usd_stops_before_the_next_request(six_slots: World, tmp_path: Path) -> None:
    world = fresh(six_slots, tmp_path)
    spent = {"usd": 10.0}
    oracle = SceneOracle(world.lake, world.jobs)

    def paid(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        spent["usd"] += 0.5
        return oracle(request, schema)

    runner, reasoner = runner_for(world, paid, spend_probe=lambda: spent["usd"])
    report = runner.run(max_usd=1.0)
    assert report.stopped == "max_usd" and reasoner.call_count == 2  # 2 x $0.5 reached the limit
    assert report.n_visited == 1 and report.n_accepted == 1
    pid = runner.partition.partition_id
    # the second slot is untouched: no ER record (the stop came before its first request)
    assert read_er_record(world.lake, world.jobs[1].episode_id, pid) is None


# ================================================================================ no trust gate
class _ApiTierMock:
    """A mock reasoner that reports the api-tier identity (no network: it delegates to a mock)."""

    def __init__(self, inner: MockEmbodiedReasoner) -> None:
        self._inner = inner
        self.info = API_INFO

    def reason_json(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.reason_json(*args, **kwargs)

    def close(self) -> None:
        self._inner.close()


class _CountingApiMock(_ApiTierMock):
    """The api-tier identity that counts its calls (a refused run must make none)."""

    def __init__(self, inner: MockEmbodiedReasoner) -> None:
        super().__init__(inner)
        self.calls = 0

    def reason_json(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return super().reason_json(*args, **kwargs)


def _policy_file(path: Path, *, version: int = 1) -> Path:
    policy = TrustPolicy(
        version=version,
        model=ER_MODEL_ID,
        partitions=(),
        thresholds=TrustThresholds(),
        capabilities={},
    )
    text: str = yaml.safe_dump(policy.model_dump(mode="json"))  # pyright: ignore[reportUnknownMemberType]
    path.write_text(text, encoding="utf-8")
    return path


def _with_policy(path: Path) -> Any:
    return load_plan_config().model_copy(update={"policy_file": str(path)})


def test_the_default_policy_file_is_configured_and_does_not_exist_yet() -> None:
    cfg = load_plan_config()
    assert cfg.policy_file == "configs/pipeline/er/trust_policy.yaml"
    assert yaml.safe_load(DEFAULT_PLAN_CONFIG_PATH.read_text(encoding="utf-8"))["policy_file"] == (
        cfg.policy_file
    )


def test_an_api_tier_run_without_the_policy_file_refuses_before_any_call(
    six_slots: World, tmp_path: Path
) -> None:
    """A-22: the file-existence precondition; no model call, no Pass 0 render, no plan record."""
    world = fresh(six_slots, tmp_path)
    api = _CountingApiMock(mock(SceneOracle(world.lake, world.jobs)))
    rendered: list[Sequence[int]] = []

    def pass0(indices: Sequence[int]) -> Pass0Batch:
        rendered.append(indices)
        return Pass0Batch(results=(), failures={}, reports=())

    missing = tmp_path / "no_such_policy.yaml"
    runner = PlanRunner(
        world.lake,
        world.config,
        cast(Any, api),
        plan_config=_with_policy(missing),
        pass0_runner=pass0,
    )
    with pytest.raises(PlanPreconditionError, match="refuse to run until the P7-A9 trust policy"):
        runner.run(target_accepted=1)
    assert api.calls == 0 and rendered == []
    pid = runner.partition.partition_id
    assert all(read_er_plan_record(world.lake, j.episode_id, pid) is None for j in world.jobs)
    assert all(read_er_record(world.lake, j.episode_id, pid) is None for j in world.jobs)


def test_an_api_tier_run_with_a_valid_policy_file_runs(six_slots: World, tmp_path: Path) -> None:
    world = fresh(six_slots, tmp_path)
    policy = _policy_file(tmp_path / "trust_policy.yaml")
    api = _CountingApiMock(mock(SceneOracle(world.lake, world.jobs)))
    runner = PlanRunner(world.lake, world.config, cast(Any, api), plan_config=_with_policy(policy))
    assert runner.partition.partition_id.startswith("gemini")
    report = runner.run(target_accepted=1)
    assert report.n_accepted == 1 and api.calls >= 2


@pytest.mark.parametrize("kind", ["not_a_mapping", "bad_schema", "version_0", "bad_yaml"])
def test_an_invalid_policy_file_refuses(six_slots: World, tmp_path: Path, kind: str) -> None:
    world = fresh(six_slots, tmp_path)
    path = tmp_path / "trust_policy.yaml"
    if kind == "version_0":
        _policy_file(path, version=0)
    elif kind == "not_a_mapping":
        path.write_text("- 1\n- 2\n", encoding="utf-8")
    elif kind == "bad_yaml":
        path.write_text("a: [unclosed\n", encoding="utf-8")
    else:
        path.write_text("version: 1\nmodel: x\n", encoding="utf-8")
    api = _CountingApiMock(mock(SceneOracle(world.lake, world.jobs)))
    runner = PlanRunner(world.lake, world.config, cast(Any, api), plan_config=_with_policy(path))
    with pytest.raises(PlanPreconditionError, match=r"trust_policy\.yaml"):
        runner.run(target_accepted=1)
    assert api.calls == 0


def test_the_gate_checks_only_the_file_never_a_capability(
    six_slots: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A-24: no capability lookup; ``TrustPolicy.allows`` / ``uses_for`` are never called."""
    world = fresh(six_slots, tmp_path)
    policy = _policy_file(tmp_path / "trust_policy.yaml")

    def boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a capability lookup is not part of the E2 precondition")

    for name in ("allows", "uses_for"):
        if hasattr(TrustPolicy, name):
            monkeypatch.setattr(TrustPolicy, name, boom)
    runner = PlanRunner(
        world.lake,
        world.config,
        cast(Any, _ApiTierMock(mock(SceneOracle(world.lake, world.jobs)))),
        plan_config=_with_policy(policy),
    )
    assert runner.run(target_accepted=1).n_accepted == 1


@pytest.mark.parametrize("tier", [Tier.MOCK, Tier.LOCAL])
def test_mock_and_local_tiers_run_without_the_policy_file(
    six_slots: World, tmp_path: Path, tier: Tier
) -> None:
    world = fresh(six_slots, tmp_path)
    missing = tmp_path / "no_such_policy.yaml"
    inner = mock(SceneOracle(world.lake, world.jobs))
    reasoner: Any = inner
    if tier is Tier.LOCAL:
        reasoner = _ApiTierMock(inner)
        reasoner.info = API_INFO.model_copy(update={"provider": "local_er", "tier": Tier.LOCAL})
    runner = PlanRunner(world.lake, world.config, reasoner, plan_config=_with_policy(missing))
    assert not missing.exists()
    assert runner.run(target_accepted=1).n_accepted == 1


def test_dry_run_and_evaluate_never_read_the_policy_file(
    six_slots: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world = fresh(six_slots, tmp_path)
    missing = tmp_path / "no_such_policy.yaml"
    cfg = _with_policy(missing)

    def boom(path: object) -> None:
        raise AssertionError("offline functions never read the policy file")

    monkeypatch.setattr(er_plan_module, "require_trust_policy_file", boom)
    dry = dry_run_plans(
        world.lake, world.config, API_INFO, plan_config=cfg, price_lookup=lambda p, m: PRICE
    )
    assert dry.n_requests > 0
    pid = plan_partition(API_INFO, load_prompt_set(), cfg).partition_id
    evaluate_plans(world.lake, world.config, pid, plan_config=cfg)


def test_the_public_functions_have_no_trust_parameter() -> None:
    import inspect

    for fn in (PlanRunner.__init__, PlanRunner.run, dry_run_plans, evaluate_plans):
        names = inspect.signature(fn).parameters
        assert not [n for n in names if "trust" in n or "policy" in n], fn
    assert not hasattr(er_plan_module, "check_trust_gate")
    assert not hasattr(er_plan_module, "TrustGateError")
    assert "trust" not in yaml.safe_load(DEFAULT_PLAN_CONFIG_PATH.read_text(encoding="utf-8"))


# ==================================================================================== dry run
def test_dry_run_of_the_real_corpus_is_800_calls_and_about_4_3_dollars(tmp_path: Path) -> None:
    pass1 = load_corpus_config(ROOT / "configs" / "sim" / "bench-erplan.yaml").pass1
    lake = lake_paths(tmp_path)
    dry = dry_run_plans(lake, pass1, API_INFO, price_lookup=lambda p, m: PRICE)
    assert (dry.n_slots, dry.n_requests, dry.n_to_call, dry.n_recorded) == (400, 800, 800, 0)
    assert dict(dry.by_prompt) == {"erb-point-named-v1/K0": 400, "erb-traj-v1/K0": 400}
    assert (dry.input_tokens, dry.output_tokens_expected) == (400 * 1400, 400 * 800)
    assert dry.output_tokens_ceiling == 400 * (3072 + 1024)
    assert dry.cost_expected_usd == pytest.approx(4.32, abs=1e-9)
    assert dry.suggested_max_usd == pytest.approx(5.4, abs=1e-9)
    assert dry.cost_expected_usd is not None and dry.cost_ceiling_usd is not None
    assert dry.cost_ceiling_usd > dry.cost_expected_usd
    assert dry.n_pass0_missing == 400 and dry.target_accepted == 300
    assert dry.partition_id.startswith("gemini-robotics-er-2-preview__er-plan-v1__")
    # 800 calls are below 1,000 but the cost is above $1: confirmation is required
    assert dry.n_to_call < 1000 and dry.requires_user_confirmation and dry.exit_code == EXIT_OK
    text = dry.render()
    assert "800 to call at most" in text and "$4.3200 expected" in text and "must approve" in text
    assert "abcd1234" in text and "--max-usd $5.40" in text
    # no price entry: no cost, exit 3, no call
    nopr = dry_run_plans(lake, pass1, API_INFO, price_lookup=lambda p, m: None)
    assert nopr.exit_code == EXIT_NO_PRICE and nopr.cost_expected_usd is None
    assert nopr.requires_user_confirmation and "NO PRICE ENTRY" in nopr.render()


def test_dry_run_counts_recorded_items_planned_slots_and_small_runs_are_not_confirmed(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    cfg = world.config
    small = dry_run_plans(world.lake, cfg, API_INFO, price_lookup=lambda p, m: PRICE)
    assert small.n_to_call == 12 and small.n_pass0_missing == 0
    assert not small.requires_user_confirmation  # 6 slots: well below $1 and 1,000 calls
    assert small.cost_expected_usd == pytest.approx(6 * 0.0108)
    # after a mock run of 2 accepted slots the real-identity partition is still empty ...
    runner, _ = runner_for(world)
    runner.run(target_accepted=2)
    mock_info = runner.reasoner.info
    done = dry_run_plans(world.lake, cfg, mock_info)
    assert done.n_planned == 2 and done.n_requests == 8 and done.n_to_call == 8
    assert (
        not done.price_needed
        and done.cost_expected_usd is None
        and not done.requires_user_confirmation
    )
    assert "no price needed" in done.render() and done.exit_code == EXIT_OK
    # a stored item reduces the calls (an ER record with one item, no plan record yet)
    pid = runner.partition.partition_id
    eid = world.jobs[2].episode_id
    from robosearch.schemas.er import ERRecordItem
    from robosearch.storage.er_store import write_er_record

    part = runner.partition
    item = ERRecordItem.ok(
        item_id="erb-traj-v1/K0", request_sha256="a" * 64, response_text='{"steps":[]}',
        parsed=ERTrajectory(steps=()),
    )  # fmt: skip
    write_er_record(world.lake, ERRecord(episode_id=eid, partition=part, items=(item,)))
    part_done = dry_run_plans(world.lake, cfg, mock_info)
    assert part_done.n_recorded == 1 and part_done.n_to_call == 7 and pid == part_done.partition_id
    failed = dry_run_plans(world.lake, cfg, mock_info, indices=[2])
    assert (failed.n_slots, failed.n_requests, failed.n_to_call) == (1, 2, 1)


# =================================================================================== evaluation
def test_the_offline_report_counts_by_reason_and_scenario_and_is_byte_stable(
    six_slots: World, tmp_path: Path
) -> None:
    world = fresh(six_slots, tmp_path)
    oracle = SceneOracle(world.lake, world.jobs)

    def mixed(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        answer = oracle(request, schema)
        if isinstance(answer, ERTrajectory) and request.frames[0].image_sha256 in bad:
            return ERTrajectory(steps=answer.steps[:1])
        return answer

    bad = {ERFrameSha(world.lake, world.jobs[i]) for i in (1, 4)}
    runner, reasoner = runner_for(world, mixed)
    runner.run()
    calls_before = reasoner.call_count
    pid = runner.partition.partition_id
    evaluation = evaluate_plans(world.lake, world.config, pid, price=PRICE)
    body = evaluation.body
    assert body["n_slots"] == 6 and body["n_planned"] == 6 and body["n_unplanned"] == 0
    assert (body["n_accepted"], body["n_rejected"]) == (4, 2)
    assert body["rejected_by_reason"] == {"too_few_steps": 2}
    assert body["by_scenario"] == {
        "bin_place": {"accepted": 4, "rejected": 2, "unplanned": 0, "reasons": {"too_few_steps": 2}}
    }
    assert body["n_pass0_frames"] == 6 and body["n_er_records"] == 6
    assert body["er_items"] == {"ok": 12, "failed": 0}
    diag: Any = body["diagnostics"]
    assert diag["pick_on_target"] == {"k": 6, "n": 6, "rate": 1.0}
    assert (
        diag["pick_xy_error_m_accepted"]["n"] == 4
        and diag["pick_xy_error_m_accepted"]["max"] < 0.012
    )
    assert body["cost_usd"] is None or body["cost_usd"] == 0.0  # the mock reports no usage
    again = evaluate_plans(world.lake, world.config, pid, price=PRICE)
    assert again.to_bytes() == evaluation.to_bytes() and again.digest == evaluation.digest
    assert reasoner.call_count == calls_before  # offline: no reasoner involved at all
    assert "digest " + evaluation.digest in evaluation.render()
    assert b"/" not in b"".join(  # no absolute path and no timestamp in the document
        s.encode() for s in _strings(body) if s.startswith("/")
    )
    # one more accepted plan changes the digest
    other = fresh(six_slots, tmp_path / "other")
    r2, _ = runner_for(other)
    r2.run(target_accepted=3)
    partial = evaluate_plans(other.lake, other.config, pid)
    assert partial.body["n_planned"] == 3 and partial.body["n_unplanned"] == 3
    assert partial.digest != evaluation.digest


def ERFrameSha(lake: LakePaths, job: EpisodeJob) -> str:
    from robosearch.providers.base import ERFrame

    frame = read_pass0_frame(lake, job, load_plan_config(), slot_key=None)
    assert frame is not None
    return ERFrame(image=frame.rgb, t_sec=0.0, camera=frame.camera, label="K0").image_sha256


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in cast("dict[str, object]", value).values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in cast("Sequence[object]", value) for s in _strings(v)]
    return []


def test_the_report_of_an_untouched_lake_is_all_unplanned(six_slots: World, tmp_path: Path) -> None:
    world = fresh(six_slots, tmp_path)
    ev = evaluate_plans(world.lake, world.config, PARTITION)
    assert (ev.body["n_planned"], ev.body["n_unplanned"], ev.body["n_accepted"]) == (0, 6, 0)
    diag: Any = ev.body["diagnostics"]
    assert diag["pick_on_target"] == {"k": 0, "n": 0, "rate": None}
    assert diag["pick_xy_error_m_all"]["n"] == 0 and diag["pick_xy_error_m_all"]["mean"] is None


# ================================================================================== the oracle
def test_the_oracle_is_deterministic_and_refuses_unknown_frames_and_schemas(
    worlds: dict[str, World],
) -> None:
    world = worlds["shelf_place"]
    oracle = SceneOracle(world.lake, world.jobs)
    frame = frame_of(world, 0)
    request = build_plan_requests(frame, world.jobs[0], load_prompt_set(), load_plan_config())[
        0
    ].request
    a, b = oracle(request, ERTrajectory), oracle(request, ERTrajectory)
    assert a == b and isinstance(a, ERTrajectory) and len(a.steps) == 3
    point = oracle(request, ERPointList)
    assert isinstance(point, ERPointList) and len(point.items) == 1
    u, v = point.items[0].to_pixel(320, 240)
    hit = frame.entity_mask(frame.facts.target.name)
    assert hit[min(239, int(v)), min(319, int(u))]
    from robosearch.schemas.er import ERCount

    with pytest.raises(ValueError, match="answers ERTrajectory and ERPointList"):
        oracle(request, ERCount)
    stranger = ERRequest(
        prompt="p",
        max_output_tokens=10,
        frames=(dataclasses.replace(request.frames[0], image=np.zeros((240, 320, 3), np.uint8)),),
    )
    with pytest.raises(ValueError, match="not the Pass 0 frame"):
        oracle(stranger, ERTrajectory)
    with pytest.raises(ValueError, match="carries its Pass 0 frame"):
        oracle(ERRequest(prompt="p", max_output_tokens=10), ERTrajectory)


def test_the_stage_module_follows_the_layer_rules() -> None:
    import ast

    tree = ast.parse((ROOT / "src" / "robosearch" / "pipeline" / "er_plan.py").read_text("utf-8"))
    imported = {
        n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module is not None
    } | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(
        m.startswith(("robosearch.search", "robosearch.api", "robosearch.ltr")) for m in imported
    )
    # sim only through public modules (no underscore package)
    assert not [m for m in imported if m.startswith("robosearch.sim._")]
    assert "mujoco" not in imported and not any(m.startswith("mujoco") for m in imported)


# ============================================================================== real GL (optional)
@pytest.mark.sim
@pytest.mark.skipif(
    os.environ.get("ROBOSEARCH_PLAN_E2E") != "1",
    reason="needs a GL context: ROBOSEARCH_PLAN_E2E=1 under scripts/heavy_lock.py",
)
def test_end_to_end_with_the_real_pass0_renderer(tmp_path: Path) -> None:
    """Pass 0 in a spawned render worker (real GL), then the plan stage with the ER-mock oracle.

    Run (heavy lock)::

        ROBOSEARCH_PLAN_E2E=1 uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
            uv run --no-sync pytest tests/unit/pipeline/test_er_plan.py -q -p no:cacheprovider \\
            -k real_pass0_renderer
    """
    config = er_config("bin_place", 2)
    lake = lake_paths(tmp_path)
    jobs = pass0_slots(config)
    runner = PlanRunner(
        lake,
        config,
        mock(SceneOracle(lake, jobs)),
        pass0_runner=make_pass0_runner(config, lake, max_workers=1),
    )
    report = runner.run()
    assert report.n_pass0_rendered == 2 and report.n_accepted == 2, report
    plan = read_er_plan_record(lake, jobs[0].episode_id, runner.partition.partition_id)
    assert plan is not None and plan.exec is not None and plan.diagnostics.pick_on_target is True


# ================================================ P7-RV3f: per-kind surface band (check c)
def with_point_at(frame: Pass0Frame, xyz: tuple[float, float, float]) -> Pass0Frame:
    """``frame`` whose depth at the pixel of ``xyz`` is that point's depth, so the lift of the
    pixel ``traj`` returns for ``xyz`` lands on ``xyz`` (a crafted surface at that height)."""
    y, x = to_norm(frame, xyz)
    _, _, d = frame.view.project(np.asarray(xyz, dtype=np.float64))
    depth = frame.depth_mm.copy()
    depth[int(y / 1000.0 * frame.height), int(x / 1000.0 * frame.width)] = round(float(d) * 1000.0)
    return dataclasses.replace(frame, depth_mm=depth)


def with_entity(frame: Pass0Frame, name: str, kind: str, pos: tuple[float, float, float],
                half: float) -> Pass0Frame:  # fmt: skip
    from robosearch.sim._pass0.facts import EntityFact

    entity = EntityFact(name=name, kind=kind, shape="box", pos_m=pos, size_m=(half, half, half))
    facts = frame.facts.model_copy(update={"entities": (*frame.facts.entities, entity)})
    return dataclasses.replace(frame, facts=facts)


def check_c(rec: ERPlanRecord) -> bool:
    return next(c for c in rec.checks if c.name == "inside_workspace").passed


def test_pick_band_runs_from_the_table_to_the_target_top_not_to_the_tallest_entity(
    worlds: dict[str, World],
) -> None:
    """A pick on a tall distractor is not a table point (A-22 check c, per kind)."""
    world = worlds["cluttered_pick"]
    frame = frame_of(world, 0)
    facts = frame.facts
    pts = true_points(frame)
    tx, ty, _ = pts[0]
    tall_top = facts.table_top_z_m + 0.15  # a distractor 0.15 m tall: top above table and target
    frame = with_entity(frame, "distractor_9", "distractor", (tx, ty + 0.04, tall_top - 0.05), 0.05)
    # on the tall distractor's top: inside the OLD scene-wide interval, outside the pick band
    on_tall = (tx, ty + 0.04, tall_top)
    rec = decide(world, 0, traj(frame, [on_tall, pts[1]]), frame=with_point_at(frame, on_tall))
    assert rec.reject_reason is ERPlanRejectReason.outside_workspace, rec.checks
    assert not check_c(rec) and rec.waypoints[0].xyz_world_m is not None
    assert rec.waypoints[0].xyz_world_m[2] == pytest.approx(tall_top, abs=0.01)
    low, high = er_plan_module._pick_band_m(facts, 0.05)  # pyright: ignore[reportPrivateUsage]
    scene_low, scene_high = er_plan_module._scene_band_m(  # pyright: ignore[reportPrivateUsage]
        frame.facts, 0.05
    )
    assert (low, scene_low) == (facts.table_top_z_m - 0.05, facts.table_top_z_m - 0.05)
    assert high < tall_top < scene_high
    # the same x, y on the table, and on the target top, are pick points
    for z in (facts.table_top_z_m, pts[0][2]):
        ok = decide(world, 0, traj(frame, [(tx, ty + 0.04, z), pts[1]]),
                    frame=with_point_at(frame, (tx, ty + 0.04, z)))  # fmt: skip
        assert check_c(ok), ok.checks


def test_place_band_is_the_target_region_surface(worlds: dict[str, World]) -> None:
    """A place pixel on the shelf board passes, one on a distractor top (or the table) does not."""
    world = worlds["shelf_place"]
    frame = frame_of(world, 0)
    facts = frame.facts
    assert facts.place.xy_m is not None and facts.place.height_m is not None
    pts = true_points(frame)
    board = decide(world, 0, traj(frame, pts))
    assert board.status == "accepted" and check_c(board), board.checks
    assert board.waypoints[-1].kind == "place"
    assert board.waypoints[-1].xyz_world_m == pytest.approx(
        (facts.place.xy_m[0], facts.place.xy_m[1], facts.place.height_m), abs=0.01
    )
    px, py = facts.place.xy_m
    top = facts.table_top_z_m + 0.06  # a distractor 0.06 m tall under the shelf
    crafted = with_entity(frame, "distractor_9", "distractor", (px, py, top - 0.03), 0.03)
    on_distractor = (px, py, top)
    answer = traj(crafted, [pts[0], pts[1], on_distractor])
    rec = decide(world, 0, answer, frame=with_point_at(crafted, on_distractor))
    assert rec.reject_reason is ERPlanRejectReason.outside_workspace, rec.checks
    assert rec.waypoints[-1].kind == "place" and not check_c(rec)
    # the table itself is not the shelf board either
    on_table = (px, py, facts.table_top_z_m)
    rec = decide(world, 0, traj(frame, [pts[0], pts[1], on_table]),
                 frame=with_point_at(frame, on_table))  # fmt: skip
    assert rec.reject_reason is ERPlanRejectReason.outside_workspace
    # a transit point may be above any surface of the scene: the distractor top passes as a via
    via = decide(world, 0, traj(crafted, [pts[0], on_distractor, pts[2]]),
                 frame=with_point_at(crafted, on_distractor))  # fmt: skip
    assert check_c(via), via.checks


def test_place_band_of_a_bin_runs_from_the_floor_to_the_rim_and_of_a_stack_is_the_stack_top(
    worlds: dict[str, World],
) -> None:
    band = er_plan_module._place_band_m  # pyright: ignore[reportPrivateUsage]
    bin_facts = frame_of(worlds["bin_place"], 0).facts
    lo, hi = band(bin_facts, 0.05)
    assert lo == pytest.approx(0.406 - 0.05) and hi == pytest.approx(0.46 + 0.05)  # floor..rim
    stack_facts = frame_of(worlds["stack"], 1).facts  # two stacked bases: the TOP one counts
    lo, hi = band(stack_facts, 0.05)
    assert lo == pytest.approx(
        stack_facts.place.height_m - 0.05 if stack_facts.place.height_m else 0
    )
    assert hi == pytest.approx(0.521 + 0.05)
    table_facts = frame_of(worlds["cluttered_pick"], 0).facts
    assert band(table_facts, 0.05) == pytest.approx(
        (table_facts.table_top_z_m - 0.05, table_facts.table_top_z_m + 0.05)
    )


# ============================================ P7-RV3a: the record binds to its Pass 0 slot
def test_plan_record_binds_to_the_slot_key_and_scene_of_its_pass0_facts(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    keys = pass0_slot_keys(world.config, world.jobs)
    runner, _ = runner_for(world)
    assert runner.run().n_accepted == 2
    for job in world.jobs:
        facts = read_scene_facts(world.lake, job.episode_id)
        plan = read_er_plan_record(world.lake, job.episode_id, runner.partition.partition_id)
        assert facts is not None and plan is not None
        assert plan.plan_schema == "er-plan-v2"
        assert plan.slot_key_sha256 == facts.slot_key_sha256 == keys[job.episode_id]
        assert plan.mjcf_sha256 == facts.mjcf_sha256


def test_a_stale_pass0_frame_is_refused_not_planned(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    cfg = load_plan_config()
    keys = pass0_slot_keys(world.config, world.jobs)
    job = world.jobs[0]
    assert read_pass0_frame(world.lake, job, cfg, slot_key=keys[job.episode_id]) is not None
    with pytest.raises(PlanError, match="stale"):
        read_pass0_frame(world.lake, job, cfg, slot_key="b" * 64)
    # the facts of this slot were rendered for another config: the runner skips it, asks nothing
    facts = read_scene_facts(world.lake, job.episode_id)
    assert facts is not None
    path = tmp_path / "copy" / "lake" / "episodes" / job.episode_id / "er_frames"
    (file,) = path.glob("pass0_scene_facts.json")
    file.write_bytes(facts.model_copy(update={"slot_key_sha256": "b" * 64}).canonical_bytes())
    runner, reasoner = runner_for(world)
    report = runner.run()
    assert report.skipped == {"pass0_mismatch": 1} and report.n_accepted == 1
    assert reasoner.call_count == 2  # the two requests of the fresh slot only
    assert read_er_plan_record(world.lake, job.episode_id, runner.partition.partition_id) is None
    assert read_er_record(world.lake, job.episode_id, runner.partition.partition_id) is None


def _set_meta_key(world: World, job: EpisodeJob, key: str | None) -> None:
    """Rewrite the slot key stored in the meta.json of the Pass 0 keyframe set of ``job``."""
    cfg = load_plan_config()
    width, height = cfg.frame.resolution
    meta_file = (
        Path(
            er_frames_uri(world.lake, job.episode_id, cfg.frame.camera, width, height).removeprefix(
                "file://"
            )
        )
        / "meta.json"
    )
    meta = json.loads(meta_file.read_text())
    if key is None:
        meta.pop("slot_key_sha256", None)
    else:
        meta["slot_key_sha256"] = key
    meta_file.write_text(json.dumps(meta))


@pytest.mark.parametrize("foreign", ["b" * 64, None], ids=["foreign_key", "missing_key"])
def test_a_frame_set_whose_own_meta_key_is_foreign_or_missing_is_refused(
    worlds: dict[str, World], tmp_path: Path, foreign: str | None
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    cfg = load_plan_config()
    keys = pass0_slot_keys(world.config, world.jobs)
    job = world.jobs[0]
    assert read_pass0_frame(world.lake, job, cfg, slot_key=keys[job.episode_id]) is not None
    _set_meta_key(world, job, foreign)  # the facts still carry the right key
    facts = read_scene_facts(world.lake, job.episode_id)
    assert facts is not None and facts.slot_key_sha256 == keys[job.episode_id]
    with pytest.raises(PlanError, match="stale"):
        read_pass0_frame(world.lake, job, cfg, slot_key=keys[job.episode_id])
    # slot_key=None (diagnostics, mock oracle) skips both checks
    assert read_pass0_frame(world.lake, job, cfg, slot_key=None) is not None
    # the runner skips the slot: no model call, no record
    runner, reasoner = runner_for(world)
    report = runner.run()
    assert report.skipped == {"pass0_mismatch": 1} and report.n_accepted == 1
    assert reasoner.call_count == 2  # the two requests of the fresh slot only
    assert read_er_plan_record(world.lake, job.episode_id, runner.partition.partition_id) is None
    assert read_er_record(world.lake, job.episode_id, runner.partition.partition_id) is None


# ===================================================================== P7-RV3f: slot starvation
def erplan_slots() -> tuple[Pass1Config, list[EpisodeJob]]:
    pass1 = load_corpus_config(ROOT / "configs" / "sim" / "bench-erplan.yaml").pass1
    return pass1, pass0_slots(pass1)


def test_round_robin_interleaves_the_scenario_blocks_of_the_corpus_config() -> None:
    _, jobs = erplan_slots()
    order = visit_order(jobs, "scenario_round_robin")
    assert sorted(j.index for j in order) == list(range(400))  # a permutation, nothing lost
    assert [j.index for j in order[:9]] == [0, 100, 200, 300, 1, 101, 201, 301, 2]
    assert [str(j.params["task_type"]) for j in order[:4]] == [
        "bin_place", "shelf_place", "stack", "cluttered_pick"
    ]  # fmt: skip
    assert [j.index for j in visit_order(jobs, "slot_index")] == list(range(400))
    # uneven blocks (not hard-coded): the shortest scenario drops out of the rotation
    uneven = [j for j in jobs if j.index < 103 or j.index >= 200]  # shelf_place keeps 3 slots
    got = [j.index for j in visit_order(uneven, "scenario_round_robin")]
    assert got[:15] == [0, 100, 200, 300, 1, 101, 201, 301, 2, 102, 202, 302, 3, 203, 303]
    assert sorted(got) == sorted(j.index for j in uneven)
    assert visit_order([], "scenario_round_robin") == []


def _fake_slot(
    accept: Callable[[EpisodeJob], bool], seen: list[int], stored: dict[str, bool]
) -> Callable[..., Any]:
    def slot(self: PlanRunner, job: EpisodeJob, *_a: Any, **_k: Any) -> Any:
        from robosearch.pipeline.er_plan import PlanSlotResult

        reused = job.episode_id in stored
        if not reused:
            stored[job.episode_id] = accept(job)
        seen.append(job.index)
        return PlanSlotResult(
            job.index,
            job.episode_id,
            "accepted" if stored[job.episode_id] else "rejected",
            None if stored[job.episode_id] else "ik_unreachable",
            reused=reused,
        )

    return slot


def accept_nine_in_ten(job: EpisodeJob) -> bool:
    return (job.index * 7 + 3) % 10 != 0


def test_the_stop_at_300_accepted_leaves_about_75_of_each_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pass1, jobs = erplan_slots()
    seen: list[int] = []
    monkeypatch.setattr(PlanRunner, "_slot", _fake_slot(accept_nine_in_ten, seen, {}))
    runner = PlanRunner(lake_paths(tmp_path), pass1, mock())
    report = runner.run()
    assert (report.stopped, report.n_accepted, report.visit_order) == (
        "target_accepted", 300, "scenario_round_robin",
    )  # fmt: skip
    assert set(report.accepted_by_scenario) == set(TASKS) == set(report.rejected_by_scenario)
    assert sum(report.accepted_by_scenario.values()) == 300
    assert all(70 <= n <= 80 for n in report.accepted_by_scenario.values()), (
        report.accepted_by_scenario
    )
    assert sum(report.rejected_by_scenario.values()) == report.n_rejected
    assert (
        "cluttered_pick accepted" in report.render() and "scenario_round_robin" in report.render()
    )
    assert len(jobs) == 400 and len(seen) == report.n_visited < 400
    # plain slot order (the old behaviour): the last scenario gets 30 instead of about 75
    seen.clear()
    cfg = load_plan_config()
    plain = cfg.model_copy(
        update={"selection": cfg.selection.model_copy(update={"visit_order": "slot_index"})}
    )
    old = PlanRunner(lake_paths(tmp_path), pass1, mock(), plan_config=plain).run()
    assert old.accepted_by_scenario == {  # 90 % of 100 for each block, the last gets the rest
        "bin_place": 90, "cluttered_pick": 30, "shelf_place": 90, "stack": 90,
    }  # fmt: skip


def test_a_resumed_run_visits_the_same_order_and_stops_at_the_same_slot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pass1, _ = erplan_slots()
    stored: dict[str, bool] = {}
    seen: list[int] = []
    monkeypatch.setattr(PlanRunner, "_slot", _fake_slot(accept_nine_in_ten, seen, stored))
    first = PlanRunner(lake_paths(tmp_path), pass1, mock()).run(target_accepted=40)
    prefix = list(seen)
    seen.clear()
    resumed = PlanRunner(lake_paths(tmp_path), pass1, mock()).run(target_accepted=80)
    assert seen[: len(prefix)] == prefix and resumed.n_already_planned == len(prefix)
    assert first.n_accepted == 40 and resumed.n_accepted == 80
    # identical to one uninterrupted run to 80
    fresh_seen: list[int] = []
    monkeypatch.setattr(PlanRunner, "_slot", _fake_slot(accept_nine_in_ten, fresh_seen, {}))
    straight = PlanRunner(lake_paths(tmp_path), pass1, mock()).run(target_accepted=80)
    assert fresh_seen == seen
    assert straight.accepted_by_scenario == resumed.accepted_by_scenario
    assert all(18 <= n <= 22 for n in straight.accepted_by_scenario.values())


def test_the_pass0_lookahead_window_follows_the_visiting_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pass1, _ = erplan_slots()
    windows: list[list[int]] = []

    def pass0(indices: Sequence[int]) -> Pass0Batch:
        windows.append(list(indices))
        return Pass0Batch(results=(), failures={}, reports=())

    monkeypatch.setattr(PlanRunner, "_slot", _fake_slot(accept_nine_in_ten, [], {}))
    runner = PlanRunner(lake_paths(tmp_path), pass1, mock(), pass0_runner=pass0)
    runner.run(target_accepted=3)
    assert windows[0] == [0, 100, 200, 300, 1, 101, 201, 301, 2, 102, 202, 302, 3, 103, 203, 303,
                          4, 104, 204, 304]  # fmt: skip
    assert len(windows) == 1  # three accepted plans need only the first window


def test_evaluation_reports_the_visit_order_and_per_scenario_counts(
    worlds: dict[str, World], tmp_path: Path
) -> None:
    world = fresh(worlds["bin_place"], tmp_path)
    runner, _ = runner_for(world)
    runner.run()
    body = evaluate_plans(world.lake, world.config, runner.partition.partition_id).body
    assert body["visit_order"] == "scenario_round_robin"
    scenario = cast("dict[str, dict[str, Any]]", body["by_scenario"])
    assert scenario["bin_place"]["accepted"] == 2 and scenario["bin_place"]["rejected"] == 0
