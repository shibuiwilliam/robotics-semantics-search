"""Plan injection of ER-planned Pass 1 episodes (ADR-0023 A-22).

L2 (``sim``): imports ``schemas``, ``storage`` and ``sim`` siblings only (never ``providers`` or
``pipeline``, C2). An ER-planned episode runs the ``er_planned`` controller with the executable
projection of its plan (:class:`~robosearch.schemas.er.ERPlanExec`) in
``controller_params["er_plan"]`` and its sha256 in ``controller_params["er_plan_sha256"]``; from
then on the catalog row and ``ground_truth.json`` hold everything needed to replay the episode
with no API, no ER record and no side file.

Two sources of a plan, both ending in :func:`verified_er_plan` (the digest is recomputed and a
mismatch refused with :class:`~robosearch.sim.controllers.ERPlanDigestMismatchError` before any
physics step):

* **the lake** (``Pass1Config.er_plan``): the accepted ``ERPlanRecord`` of the slot at
  ``episodes/<id>/er/<partition>.plan.json`` (read through ``storage.er_store``); a slot without
  an accepted record has no plan and produces no episode (:func:`resolve_job_plan` returns
  ``None`` and the shard skips it); a record that is not for the slot as it is now (slot key,
  MJCF digest, robot, task, target shape: ADR-0023 A-32) is refused with
  :class:`ERPlanSlotMismatchError` before any step;
* **the job** (``EpisodeJob.er_plan`` + ``er_plan_sha256``): a stored ``controller_params`` handed
  back for a replay (re-running a stored episode, tests); the lake is not read.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from pydantic import JsonValue

from robosearch.schemas.er import ERPlanExec, ERPlanRecord, plan_exec_sha256
from robosearch.sim._pass0.facts import FACTS_FILE, SceneFacts, slot_key_sha256
from robosearch.sim.controllers.er_planned import verified_er_plan
from robosearch.storage.er_store import list_er_plan_partitions, read_er_plan_record
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import join, read_bytes

if TYPE_CHECKING:
    from robosearch.sim._pass1.config import Pass1Config
    from robosearch.sim._pass1.episode import EpisodeJob

__all__ = [
    "ERPlanError",
    "ERPlanSlotMismatchError",
    "JobPlan",
    "SlotBinding",
    "ambiguous_partitions",
    "current_slot_binding",
    "resolve_job_plan",
]


class ERPlanError(RuntimeError):
    """The plan of a slot cannot be used: ambiguous partitions or a record for another scene."""


class ERPlanSlotMismatchError(ERPlanError):
    """A plan record was lifted for another scene than the slot Pass 1 is about to run.

    A configuration error of the run (like ``er_plan_digest_mismatch``): the record's slot key,
    MJCF digest, robot, task or target shape differ from the slot's current ones, so the plan is
    never executed (ADR-0023 A-32).
    """

    code: Final[str] = "er_plan_slot_mismatch"

    def __init__(self, detail: str) -> None:
        super().__init__(f"{self.code}: {detail}")


@dataclass(frozen=True)
class JobPlan:
    """The plan one episode runs: ``er_plan`` is ``ERPlanExec`` as a JSON object (by alias)."""

    er_plan: dict[str, JsonValue]
    er_plan_sha256: str
    partition_id: str | None  # ``None``: the plan came with the job (replay), not from the lake

    def params(self) -> dict[str, object]:
        """The two ``ControllerParams`` keys that carry the plan."""
        return {"er_plan": dict(self.er_plan), "er_plan_sha256": self.er_plan_sha256}


def _as_json(plan: ERPlanExec) -> dict[str, JsonValue]:
    return plan.model_dump(mode="json", by_alias=True)


def ambiguous_partitions(partitions: list[str]) -> ERPlanError:
    return ERPlanError(
        f"the episode has plan records in {len(partitions)} partitions {partitions}; pin "
        "Pass1Config.er_plan.partition_id (partitions never mix)"
    )


@dataclass(frozen=True)
class SlotBinding:
    """What a plan record must repeat to run on a slot (``SceneFacts`` field names)."""

    slot_key_sha256: str
    mjcf_sha256: str
    robot_model: str
    task_type: str
    target_shape: str


def current_slot_binding(job: EpisodeJob, config: Pass1Config) -> SlotBinding:
    """The binding of ``job`` as it is now: the slot key of the current config and the digest,
    robot, task and target shape of the scene Pass 1 would build (what Pass 0 writes as facts).

    Raises:
        ValueError: invalid sampled parameters.
        LayoutError: a scenario row that admits no layout.
    """
    from robosearch.sim._pass1.episode import compile_job_scene  # episode imports this module

    scene = compile_job_scene(job, config)
    identity = cast("dict[str, Any]", config.identity())
    return SlotBinding(
        slot_key_sha256=slot_key_sha256(
            config_identity=identity,
            episode_id=job.episode_id,
            seed=job.seed,
            params=dict(job.params),
        ),
        mjcf_sha256=scene.built.mjcf_sha256,
        robot_model=str(job.params["robot_model"]),
        task_type=str(job.params["task_type"]),
        target_shape=str(scene.controller_params.target_object),
    )


def _stored_facts(paths: LakePaths, episode_id: str) -> SceneFacts | None:
    try:
        data = read_bytes(join(paths.er_frames_dir(episode_id), FACTS_FILE))
    except FileNotFoundError:
        return None
    try:
        return SceneFacts.from_bytes(data)
    except ValueError as exc:  # torn or foreign facts: the plan cannot be bound to them
        raise ERPlanSlotMismatchError(
            f"the Pass 0 scene facts of episode {episode_id} are unreadable"
        ) from exc


def _differences(record: ERPlanRecord, expected: SlotBinding) -> list[str]:
    fields = ("slot_key_sha256", "mjcf_sha256", "robot_model", "task_type", "target_shape")
    return [name for name in fields if str(getattr(record, name)) != str(getattr(expected, name))]


def _from_record(
    record: ERPlanRecord, job: EpisodeJob, config: Pass1Config, paths: LakePaths
) -> JobPlan | None:
    if record.status != "accepted" or record.exec is None:
        return None
    task_type = str(job.params["task_type"])
    robot_model = str(job.params["robot_model"])
    if (record.task_type, record.robot_model) != (task_type, robot_model):
        raise ERPlanSlotMismatchError(
            f"plan record of episode {job.episode_id} is for {record.robot_model}/"
            f"{record.task_type}, the slot is {robot_model}/{task_type}"
        )
    binding = current_slot_binding(job, config)
    wrong = _differences(record, binding)
    facts = _stored_facts(paths, job.episode_id)  # the facts the plan was lifted from, if kept
    if facts is not None:
        wrong += [
            f"facts.{name}"
            for name in ("slot_key_sha256", "mjcf_sha256", "target_shape")
            if str(getattr(record, name)) != str(getattr(facts, name))
        ]
    if wrong:
        raise ERPlanSlotMismatchError(
            f"the plan record of episode {job.episode_id} was lifted for another scene than the "
            f"slot as it is now (differs: {', '.join(wrong)}); plan the slot again"
        )
    return JobPlan(_as_json(record.exec), plan_exec_sha256(record.exec), record.er_partition_id)


def resolve_job_plan(job: EpisodeJob, config: Pass1Config, paths: LakePaths) -> JobPlan | None:
    """The verified plan of ``job``, or ``None`` when it has none (a scripted episode, or an
    ER-planned slot without an accepted plan).

    Raises:
        ERPlanDigestMismatchError: a plan handed with the job whose digest does not match.
        ERPlanError: several plan partitions and none pinned.
        ERPlanSlotMismatchError: (an ``ERPlanError``, code ``er_plan_slot_mismatch``) a record
            whose slot key, MJCF digest, robot, task or target shape differ from the slot's
            current ones or from its Pass 0 facts.
        ERStoreError: the plan record is invalid or not canonical.
        ValueError: a plan that is not a valid ``er-plan-exec-v1`` object.
    """
    if job.er_plan is not None or job.er_plan_sha256 is not None:
        if job.er_plan is None or job.er_plan_sha256 is None:
            raise ValueError("EpisodeJob.er_plan and er_plan_sha256 come together")
        plan = verified_er_plan(job.er_plan, job.er_plan_sha256)  # refuses a mismatch
        return JobPlan(_as_json(plan), job.er_plan_sha256, None)
    if config.er_plan is None:
        return None
    partition = config.er_plan.partition_id
    if partition is None:
        found = list_er_plan_partitions(paths, job.episode_id)
        if not found:
            return None
        if len(found) > 1:
            raise ambiguous_partitions(found)
        partition = found[0]
    record = read_er_plan_record(paths, job.episode_id, partition)
    if record is None:
        return None
    plan = _from_record(record, job, config, paths)
    if plan is not None:  # recompute the digest from the stored exec (A-22: Pass 1 recomputes it)
        verified_er_plan(plan.er_plan, plan.er_plan_sha256)
    return plan
