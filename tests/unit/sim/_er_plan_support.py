"""Helpers shared by the ER-planned unit and smoke tests (ADR-0023 A-22): tiny ER-plan corpora,
plans built from the true scene, plan records."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from pydantic import JsonValue

from robosearch.schemas.er import (
    ERPlanCheck,
    ERPlanExec,
    ERPlanRecord,
    ERPlanRejectReason,
    ERPlanWaypoint,
    plan_exec_sha256,
)
from robosearch.settings import Settings
from robosearch.sim._pass0.facts import SceneFacts, slot_key_sha256
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim._pass1.episode import (
    EpisodeJob,
    compile_job_scene,
    plan_episode_layout,
    scenario_context,
)
from robosearch.sim.pass1_physics import episode_jobs
from robosearch.storage.lake_paths import LakePaths

ROBOTS = ("franka_panda", "ur5e_2f85")
PARTITION = "gemini-robotics-er-2-preview__er-plan-v1__b87df3de"
ER_SPEC_DIR = "configs/sim/er_plan/scenarios"


def er_config(
    task: str,
    n: int = 2,
    *,
    er_plan: bool = False,
    er_plan_partition: str | None = None,
    **over: Any,
) -> Pass1Config:
    """A tiny ER-plan corpus of ``n`` slots of one scenario (the bench-erplan specs)."""
    raw: dict[str, Any] = {
        "robot_models": list(ROBOTS),
        "scenario_mix": [{"spec": f"{ER_SPEC_DIR}/{task}.yaml", "n_episodes": n}],
        "n_episodes": n,
        "run_seed": 7101,
        "workers": 0,
        "max_steps": 300,
    }
    if er_plan or er_plan_partition is not None:
        raw["er_plan"] = {"partition_id": er_plan_partition}
    raw.update(over)
    return Pass1Config.model_validate(raw)


def lake_paths(tmp_path: Path) -> LakePaths:
    settings = Settings(_env_file=None, data_dir=tmp_path)  # pyright: ignore[reportCallIssue]
    return LakePaths.from_settings(settings)


_PLANNED_WITH: dict[str, Pass1Config] = {}
"""``episode_id -> config`` of the last :func:`true_plan` for that slot: the scene an accepted
record built next to it is bound to (``plan_record(job, true_plan(job, config))``)."""

DUMMY_SHA256 = "d" * 64
"""Binding digest of a record that no Pass 1 reads (a rejected plan, a schema-only test)."""


def slot_binding(job: EpisodeJob, config: Pass1Config) -> tuple[str, str]:
    """``(slot_key_sha256, mjcf_sha256)`` of the slot as it is NOW: what Pass 0 writes into the
    scene facts (same digests, computed without a renderer) and the Pass 1 binding check accepts."""
    key = slot_key_sha256(
        config_identity=cast("dict[str, Any]", config.identity()),
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
    )
    return key, compile_job_scene(job, config).built.mjcf_sha256


def true_plan(
    job: EpisodeJob, config: Pass1Config, *, dx: float = 0.0, dy: float = 0.0, via: bool = False
) -> ERPlanExec:
    """A plan at the TRUE pick (and place) positions of the slot, shifted by ``(dx, dy)``."""
    _PLANNED_WITH[job.episode_id] = config
    layout = plan_episode_layout(scenario_context(config).resolve(job.params), job.seed).layout
    tx, ty = float(layout.target.pos_m[0]), float(layout.target.pos_m[1])
    place = (
        None
        if layout.place_xy_m is None
        else (layout.place_xy_m[0] + dx, layout.place_xy_m[1] + dy)
    )
    mid = ((tx + (place[0] if place else tx)) / 2.0, (ty + (place[1] if place else ty)) / 2.0)
    return ERPlanExec(
        pick_xy_m=(tx + dx, ty + dy),
        place_xy_m=place,
        via_xy_m=(mid,) if via else (),
    )


def job_with_plan(job: EpisodeJob, plan: ERPlanExec) -> EpisodeJob:
    """``job`` carrying ``plan`` (the replay route of A-22: stored ``controller_params``)."""
    dumped: dict[str, JsonValue] = plan.model_dump(mode="json", by_alias=True)
    return EpisodeJob(
        index=job.index,
        episode_id=job.episode_id,
        seed=job.seed,
        params=dict(job.params),
        er_plan=dumped,
        er_plan_sha256=plan_exec_sha256(plan),
    )


def plan_record(
    job: EpisodeJob,
    plan: ERPlanExec | None,
    *,
    partition_id: str = PARTITION,
    reject_reason: ERPlanRejectReason = ERPlanRejectReason.ik_unreachable,
    task_type: str | None = None,
    robot_model: str | None = None,
    config: Pass1Config | None = None,
    facts: SceneFacts | None = None,
    slot_key: str | None = None,
    mjcf_sha256: str | None = None,
) -> ERPlanRecord:
    """An accepted record for ``plan`` (a rejected one when ``plan`` is ``None``).

    The two binding digests of ``er-plan-v2`` (ADR-0023 A-32) come from, in order: the explicit
    ``slot_key`` / ``mjcf_sha256``; the Pass 0 scene ``facts`` (what the plan stage copies); the
    slot's current digests under ``config`` (or the config of the :func:`true_plan` that built
    ``plan``): the same values real facts hold, so a test without Pass 0 passes the Pass 1
    binding check; otherwise :data:`DUMMY_SHA256` (only for records that Pass 1 never binds).
    """
    bound = config or _PLANNED_WITH.get(job.episode_id)
    if facts is not None:
        key, mjcf = facts.slot_key_sha256, facts.mjcf_sha256
    elif plan is not None and bound is not None:
        key, mjcf = slot_binding(job, bound)
    else:
        key = mjcf = DUMMY_SHA256
    common: dict[str, Any] = {
        "episode_id": job.episode_id,
        "slot_key_sha256": slot_key or key,
        "mjcf_sha256": mjcf_sha256 or mjcf,
        "robot_model": robot_model or str(job.params["robot_model"]),
        "task_type": task_type or str(job.params["task_type"]),
        "target_shape": str(job.params["target_object"]),
        "camera": "third_person_cam",
        "image_size": (320, 240),
        "er_partition_id": partition_id,
    }
    if plan is None:
        return ERPlanRecord(
            status="rejected",
            reject_reason=reject_reason,
            checks=(ERPlanCheck(name="ik_reachable", passed=False, value=0.2),),
            **common,
        )
    waypoints = [
        ERPlanWaypoint(
            index=0,
            kind="pick",
            source="point_named",
            pixel=(160.0, 120.0),
            depth_mm=600.0,
            xyz_world_m=(plan.pick_xy_m[0], plan.pick_xy_m[1], 0.43),
        )
    ]
    if plan.place_xy_m is not None:
        waypoints.append(
            ERPlanWaypoint(
                index=1,
                kind="place",
                source="traj_step:2",
                pixel=(100.0, 100.0),
                depth_mm=620.0,
                xyz_world_m=(plan.place_xy_m[0], plan.place_xy_m[1], 0.41),
            )
        )
    return ERPlanRecord(
        status="accepted",
        waypoints=tuple(waypoints),
        checks=(ERPlanCheck(name="depth_valid", passed=True, value=2.0),),
        exec=plan,
        **common,
    )


def slot_jobs(config: Pass1Config) -> list[EpisodeJob]:
    return episode_jobs(config)
