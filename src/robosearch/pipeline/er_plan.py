"""ER plan stage of the ER-planned corpus ``bench-erplan`` (ADR-0023 addendum A-22, A-24, A-25).

L3 (``pipeline``), task ``er_agent`` (workstream E2, ``P7-E4``; second go ``P7-GO2``, D-080).
ER decides **where** (the xy positions of the grasp, optional transit points and the place target);
heights, grasp orientation, speeds and gains stay those of the scripted controller (A-22
"Principle"). This module is the part between Pass 0 (the t = 0 frame of a slot that has not been
simulated, ``sim.pass0``) and Pass 1 (the ``er_planned`` controller): for each candidate slot of the
corpus, in the visiting order (see below),

1. **Requests** (:func:`build_plan_requests`): two per slot on the Pass 0 frame (label ``K0``), the
   wording of ``erb-traj-v1`` and ``erb-point-named-v1`` through the bench's own
   :class:`~robosearch.pipeline._er.requests.EpisodeRequestBuilder` (reused, pinned by
   ``plan.yaml`` ``wording.sha256``, never copied), caps 3,072 and 1,024 at ``low``; answers
   validated as ``ERTrajectory`` and ``ERPointList``.
2. **ER record** (:class:`PlanRunner`): every answer is one item of the lake record
   ``episodes/<id>/er/<partition>.json`` in the partition ``<model-slug>__er-plan-v1__<hash8>``,
   written atomically after each answer; a stored item (``ok``, or ``failed`` unless
   ``retry_failed``) is never asked again, so a killed run repeats no model call (invariant 15).
3. **Lift and checks** (:func:`decide_plan`, deterministic, no model, no GL context): the first
   trajectory step is the pick, the last the place (none for ``cluttered_pick``), up to
   ``max_via`` intermediate steps are transit points; each pixel is lifted to 3D with the Pass 0
   depth, camera pose and intrinsics (D-2, ``pipeline._er.geometry.lift_pixel``). The blocking
   checks run in the A-22 order and the first failure is the reason: ``no_valid_trajectory`` (the
   answer is invalid after the guard's retries), ``too_few_steps``, ``depth_invalid``,
   ``outside_workspace`` (xy in the robot's box of ``configs/sim/er_plan/workspace.yaml`` and z
   within ``surface_band_m`` of the expected surface of the KIND of the point: pick = table up to
   the true target's top, place = the target region's surface, transit = any surface of the scene),
   ``ik_unreachable`` (``sim.reach``), ``path_blocked`` (``sim.reach``). **Only physical
   infeasibility blocks.** Whether the pick lies on the true target, the entity nearest to the
   pick, the place point in the target region and the pick's xy error against the true target are
   DIAGNOSTICS: recorded from the Pass 0 ground truth, never blocking (an ER that points at the
   wrong object is the failure E2 wants in the corpus).
4. **Plan record**: the ``ERPlanRecord`` (``<partition>.plan.json``, atomic) with status, reject
   reason, waypoints, checks, diagnostics and, for an accepted plan, the ``ERPlanExec`` that Pass 1
   copies into ``controller_params``.

The stage stops as soon as ``target_accepted`` plans are accepted (default 300) or the slots are
exhausted; Pass 0 runs lazily through an injected runner, a window of ``pass0_lookahead`` slots at
a time, so slots after the stop cost nothing beyond that window. A slot without a Pass 0 frame is
skipped: no model call, no ER record and no plan record is written for it.

Visiting order (``plan.yaml`` ``selection.visit_order``, default ``scenario_round_robin``, ADR-0023
addendum P7-RV3a): the corpus lists its scenarios in contiguous blocks (100 slots each), so plain
slot order would spend the whole target on the first three scenarios and starve the last one
(``cluttered_pick``). The round robin takes slot ``i`` of every scenario in turn (``0, 100, 200,
300, 1, 101, ...`` for four blocks of 100); the scenarios and their block sizes are read from the
slots of the corpus config, never hard-coded. The Pass 0 lookahead window follows the visiting
order, a resumed run revisits the stored slots in the same order (so it stops at the same slot),
and the report counts accepted and rejected plans per scenario.

Freshness (P7-RV3a): a plan record carries the ``slot_key_sha256`` and ``mjcf_sha256`` of the Pass 0
scene facts it was lifted from. :func:`read_pass0_frame` refuses a stored frame whose facts carry
another slot key than the current corpus config computes (:func:`pass0_slot_keys`).

Also here: :func:`dry_run_plans` (calls, tokens and USD from the nominal request sizes of
``tokens.yaml``, never calls a reasoner, needs no frame), :func:`evaluate_plans` (the offline
report from stored records: counts by reason and scenario, diagnostics, digest, byte-identical on a
re-run, no API) and :class:`SceneOracle` (the ER-mock oracle that answers with the TRUE target and
place positions, for tests and mock-tier dry runs).

Trust: A-22: precondition = policy file exists (version >= 1); A-24: no capability check. On the
api tier :meth:`PlanRunner.run` first calls :func:`require_trust_policy_file` (``plan.yaml``
``policy_file``): the file must exist and validate as a ``TrustPolicy`` with ``version >= 1``,
otherwise :class:`PlanPreconditionError` is raised before any model call or Pass 0 render. E2 is
not a D-9 consumer, so no capability is looked up (``TrustPolicy.allows`` is never called), the
mock and local tiers are never gated, and :func:`dry_run_plans` and :func:`evaluate_plans` (offline)
never read the file; a plan is gated by the checks above.

Layering: ``pipeline`` imports ``sim`` (public modules only), ``storage`` and ``providers``
downward; model access is the injected
:class:`~robosearch.providers.base.EmbodiedReasoner` of task ``er_agent`` (the API guard stays in
the provider); never ``search`` or ``api``. Randomness: none.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal, Self, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from robosearch.pipeline._er.config import GtConfig, load_gt_config
from robosearch.pipeline._er.geometry import (
    distance_to_mask,
    entity_kind,
    lift_pixel,
    pixel_to_normalized,
    point_hit,
    project_point,
    scaled_hit_dilation_px,
)
from robosearch.pipeline._er.ground_truth import LayoutPart, target_region_entities
from robosearch.pipeline._er.requests import (
    BenchRequest,
    EpisodeRequestBuilder,
    KeyframeConfig,
    PromptSet,
    RequestOptions,
    load_prompt_set,
)
from robosearch.pipeline.er_bench import (
    EXIT_NO_PRICE,
    EXIT_OK,
    PriceLookup,
    PriceQuote,
    RunDir,
    load_bench_config,
)
from robosearch.providers.base import EmbodiedReasoner, ERFrame, ERRequest, ProviderInfo
from robosearch.providers.gemini_robotics import (
    ERCallResult,
    error_class_of,
    load_token_config,
    run_must_stop,
)
from robosearch.schemas.er import (
    ER_PLAN_MAX_VIA,
    ERErrorClass,
    ERPartition,
    ERPlanCheck,
    ERPlanDiagnostics,
    ERPlanExec,
    ERPlanRecord,
    ERPlanRejectReason,
    ERPlanWaypoint,
    ERPoint,
    ERPointList,
    ERRecord,
    ERRecordItem,
    ERTrajectory,
    ERTrajectoryStep,
    ERUsage,
    ThinkingLevel,
    TrustPolicy,
    canonical_json_bytes,
    er_options,
    er_schemas_sha256,
)
from robosearch.settings import Tier
from robosearch.sim.camera import CameraIntrinsics, CameraPose, CameraView
from robosearch.sim.controllers.workspace import (
    RobotWorkspace,
    load_workspace_library,
    robot_workspace,
)
from robosearch.sim.er_keyframes import er_frames_uri, read_keyframes
from robosearch.sim.pass0 import (
    Pass0Batch,
    SceneFacts,
    pass0_set_slot_key,
    pass0_slots,
    read_scene_facts,
    run_pass0,
    slot_key_sha256,
)
from robosearch.sim.pass1_physics import EpisodeJob, Pass1Config
from robosearch.sim.reach import (
    ReachabilityReport,
    ReachWaypoint,
    check_job_reachability,
    check_path_clearance,
    obstacles_from_facts,
)
from robosearch.storage.er_store import (
    ERStoreError,
    merge_items,
    read_er_plan_record,
    read_er_record,
    write_er_plan_record,
    write_er_record,
)
from robosearch.storage.lake_paths import LakePaths

__all__ = [
    "DEFAULT_PLAN_CONFIG_PATH",
    "PLAN_TASK",
    "BlockingChecks",
    "Pass0Frame",
    "Pass0Runner",
    "PlanConfig",
    "PlanDryRun",
    "PlanError",
    "PlanEvaluation",
    "PlanPreconditionError",
    "PlanRunReport",
    "PlanRunner",
    "PlanSlotResult",
    "SceneOracle",
    "WordingError",
    "build_plan_requests",
    "decide_plan",
    "dry_run_plans",
    "evaluate_plans",
    "load_plan_config",
    "make_pass0_runner",
    "pass0_slot_keys",
    "plan_partition",
    "read_pass0_frame",
    "require_trust_policy_file",
    "verify_wording",
    "visit_order",
    "wording_fingerprint",
]

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]
U16 = NDArray[np.uint16]
I32 = NDArray[np.int32]
BoolArr = NDArray[np.bool_]

VisitOrder = Literal["scenario_round_robin", "slot_index"]
"""``plan.yaml`` ``selection.visit_order``: how the slots of the corpus are visited."""

PLAN_TASK: Final[str] = "er_agent"
"""The provider task of the plan stage: another task is refused."""

_CONFIRM_USD: Final[float] = 1.0
_CONFIRM_CALLS: Final[int] = 1000
_MAX_USD_FACTOR: Final[float] = 1.25
"""A-25: ``--max-usd`` defaults to 1.25 x the estimate."""
_HEX: Final[str] = "0123456789abcdef"
_SURFACE_FREE_KINDS: Final[frozenset[str]] = frozenset({"table_top", "floor"})


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above er_plan.py")


DEFAULT_PLAN_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "er" / "plan.yaml"
DEFAULT_POLICY_FILE: Final[str] = "configs/pipeline/er/trust_policy.yaml"
"""Default of ``plan.yaml`` ``policy_file`` (relative to the repository root)."""


# ===================================================================================== errors
class PlanError(RuntimeError):
    """The plan stage cannot run as configured (wrong task, bad wording pin, bad frame)."""


class PlanPreconditionError(PlanError):
    """The api-tier precondition failed: the trust policy file is missing or invalid (A-22)."""


class WordingError(PlanError):
    """The reused ``erb-v1`` wording no longer matches ``plan.yaml`` ``wording.sha256``."""


# ===================================================================================== config
class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FrameConfig(_Frozen):
    camera: str = Field(min_length=1)
    tag: str = Field(pattern=r"^[A-Za-z0-9]{1,8}$")
    resolution: tuple[int, int]
    keyframe_rule: str = Field(min_length=1)

    @model_validator(mode="after")
    def _positive(self) -> Self:
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError("resolution must be (width, height) with positive sizes")
        return self


class PartitionConfig(_Frozen):
    thinking_level: ThinkingLevel
    views: tuple[str, ...] = Field(min_length=1)
    tools: tuple[str, ...] = ()


class RequestSpecConfig(_Frozen):
    prompt_id: str = Field(min_length=1)
    item_id: str = Field(min_length=3)
    cap: int = Field(gt=0)


class RequestsConfig(_Frozen):
    trajectory: RequestSpecConfig
    point: RequestSpecConfig


class WordingConfig(_Frozen):
    source_prompt_version: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class SelectionConfig(_Frozen):
    target_accepted: int = Field(gt=0)
    pass0_lookahead: int = Field(gt=0)
    visit_order: VisitOrder = "scenario_round_robin"


class LiftConfig(_Frozen):
    min_steps: int = Field(ge=1)
    max_via: int = Field(ge=0, le=ER_PLAN_MAX_VIA)


class RunConfig(_Frozen):
    timeout_sec: FiniteFloat = Field(gt=0.0)
    max_retries: int = Field(ge=0)


class PlanConfig(_Frozen):
    """``configs/pipeline/er/plan.yaml`` (module docs of the file)."""

    version: Literal[1]
    description: str = ""
    prompt_version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    task: str = Field(min_length=1)
    frame: FrameConfig
    partition: PartitionConfig
    requests: RequestsConfig
    wording: WordingConfig
    selection: SelectionConfig
    lift: LiftConfig
    run: RunConfig
    policy_file: str = Field(default=DEFAULT_POLICY_FILE, min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.frame.camera not in self.partition.views:
            raise ValueError("partition.views must include frame.camera")
        for name, spec in (
            ("trajectory", self.requests.trajectory),
            ("point", self.requests.point),
        ):
            if spec.item_id != f"{spec.prompt_id}/{self.frame.tag}":
                raise ValueError(f"requests.{name}.item_id must be <prompt_id>/<frame.tag>")
        if self.requests.trajectory.item_id == self.requests.point.item_id:
            raise ValueError("the two requests need different item ids")
        return self

    def digest(self) -> str:
        """sha256 of the canonical JSON of the parsed config (independent of the YAML layout)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()

    @property
    def item_ids(self) -> tuple[str, str]:
        """``(trajectory item id, point item id)``: the order the requests are asked."""
        return (self.requests.trajectory.item_id, self.requests.point.item_id)


def load_plan_config(path: str | Path = DEFAULT_PLAN_CONFIG_PATH) -> PlanConfig:
    """Parse and validate ``plan.yaml`` (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return PlanConfig.model_validate(cast("Mapping[str, object]", raw))


_PRECONDITION_MESSAGE: Final[str] = (
    "ER-planned rollouts refuse to run until the P7-A9 trust policy exists (ADR-0023 D-9, A-22)"
)


def require_trust_policy_file(path: str | Path) -> None:
    """A-22 precondition of the api tier: the trust policy file exists and is a valid policy.

    ``path`` (relative: to the repository root) must be a YAML mapping that validates as a
    :class:`~robosearch.schemas.er.TrustPolicy` with ``version >= 1``. Nothing else is checked:
    A-24 makes E2 a non-consumer of D-9, so no capability is looked up and the returned value
    would be unused.

    Raises:
        PlanPreconditionError: the file is missing, unreadable, not a valid policy or ``version``
            is 0 (the message names the file, never its directory).
    """
    target = Path(path)
    if not target.is_absolute():
        target = _repo_root() / target
    if not target.is_file():
        raise PlanPreconditionError(f"{_PRECONDITION_MESSAGE}: {target.name} not found")
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
        if not isinstance(raw, dict):
            raise ValueError("expected a mapping at the top level")
        policy = TrustPolicy.model_validate(cast("Mapping[str, object]", raw))
    except (OSError, ValueError, yaml.YAMLError) as exc:  # ValueError: pydantic ValidationError
        raise PlanPreconditionError(
            f"{_PRECONDITION_MESSAGE}: {target.name} is invalid ({type(exc).__name__})"
        ) from exc
    if policy.version < 1:
        raise PlanPreconditionError(f"{_PRECONDITION_MESSAGE}: {target.name} has version 0")


def wording_fingerprint(prompts: PromptSet, config: PlanConfig) -> str:
    """sha256 of what ``er-plan-v1`` reuses from the prompt set (``plan.yaml`` ``wording.sha256``).

    The canonical JSON of the source prompt version, the system instruction, the templates and
    low caps of the two requests and the task end phrases (``trajectory_goals``).
    """
    traj = prompts.spec(config.requests.trajectory.prompt_id)
    point = prompts.spec(config.requests.point.prompt_id)
    payload: dict[str, JsonValue] = {
        "source_prompt_version": prompts.prompt_version,
        "system_instruction": prompts.system_instruction,
        "trajectory": {"template": traj.template, "cap_low": traj.cap_low},
        "point": {"template": point.template, "cap_low": point.cap_low},
        "trajectory_goals": dict(sorted(prompts.trajectory_goals.items())),
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def verify_wording(prompts: PromptSet, config: PlanConfig) -> None:
    """Refuse to run when the reused wording or caps differ from what ``er-plan-v1`` pinned.

    Raises:
        WordingError: another source prompt version, a cap that differs from ``cap_low`` of the
            prompt set, or a fingerprint different from ``wording.sha256`` (a changed wording is a
            NEW plan prompt version, never an edit of ``er-plan-v1``).
    """
    if prompts.prompt_version != config.wording.source_prompt_version:
        raise WordingError(
            f"plan.yaml reuses prompt set {config.wording.source_prompt_version!r}, "
            f"prompts.yaml is {prompts.prompt_version!r}"
        )
    for spec in (config.requests.trajectory, config.requests.point):
        if prompts.spec(spec.prompt_id).cap_low != spec.cap:
            raise WordingError(f"cap of {spec.prompt_id} differs from prompts.yaml cap_low")
    if wording_fingerprint(prompts, config) != config.wording.sha256:
        raise WordingError(
            "the erb-v1 wording reused by er-plan-v1 changed; create a new plan prompt version"
        )


def _is_hex_revision(value: str) -> bool:
    return 7 <= len(value) <= 64 and all(c in _HEX for c in value)


def plan_partition(info: ProviderInfo, prompts: PromptSet, config: PlanConfig) -> ERPartition:
    """The lake partition of the plan records under a provider identity (D-5).

    ``<model-slug>__er-plan-v1__<hash8>``; the hash covers the thinking level, the two caps, the
    keyframe rule, the resolution, the views, the tools and the two answer schemas. A pinned local
    model's hex ``revision`` enters the slug (the mock's does not).
    """
    options = er_options(
        thinking_level=config.partition.thinking_level,
        caps={
            config.requests.trajectory.prompt_id: config.requests.trajectory.cap,
            config.requests.point.prompt_id: config.requests.point.cap,
        },
        keyframe_rule=config.frame.keyframe_rule,
        resolution=config.frame.resolution,
        views=config.partition.views,
        tools=config.partition.tools,
        schema_sha256=er_schemas_sha256([ERTrajectory, ERPointList]),
    )
    revision = info.revision if info.revision and _is_hex_revision(info.revision) else None
    del prompts  # the wording is pinned by verify_wording, not hashed into the options
    return ERPartition.build(
        provider=info.provider,
        model=info.model,
        prompt_version=config.prompt_version,
        options=options,
        revision=revision,
    )


# =================================================================================== Pass 0 frame
@dataclass(frozen=True, eq=False)
class Pass0Frame:
    """The stored Pass 0 frame of a slot with everything the lift and the diagnostics need.

    ``rgb`` is ``(H, W, 3)`` uint8, ``depth_mm`` ``(H, W)`` uint16 (0 = no measurement, 65535 =
    saturated), ``seg`` ``(H, W)`` int32 geom ids (``-1`` background, ``-2`` non-geom object);
    ``view`` is the camera of the facts at the render size; ``t_sec`` is the stored time (0.0).
    """

    episode_id: str
    camera: str
    width: int
    height: int
    t_sec: float
    rgb: U8  # shape: (H, W, 3)
    depth_mm: U16  # shape: (H, W)
    seg: I32  # shape: (H, W)
    facts: SceneFacts
    view: CameraView

    def entity_mask(self, name: str) -> BoolArr:
        """Pixels of the entity ``name`` (empty for an unknown entity)."""
        ids = self.facts.entity_geom_ids.get(name)
        if not ids:
            return np.zeros(self.seg.shape, dtype=np.bool_)
        return np.asarray(np.isin(self.seg, np.asarray(ids, dtype=np.int32)), dtype=np.bool_)


def _camera_view(facts: SceneFacts) -> CameraView:
    cam = facts.camera
    return CameraView(
        name=cam.name,
        intrinsics=CameraIntrinsics.from_fovy(cam.fovy_deg, width=cam.width, height=cam.height),
        pose=CameraPose(
            position=np.asarray(cam.position_m, dtype=np.float64),
            rotation=np.asarray(cam.rotation_world_from_camera, dtype=np.float64).reshape(3, 3),
        ),
    )


def pass0_slot_keys(
    config: Pass1Config, jobs: Sequence[EpisodeJob] | None = None
) -> dict[str, str]:
    """``{episode_id: slot key}`` of the slots of ``config``: the freshness key the Pass 0 facts of
    a slot must carry (the same digest ``sim.pass0.run_pass0`` writes). ``config.identity()`` hashes
    files, so compute it once per run and pass the key to :func:`read_pass0_frame`."""
    identity = cast("dict[str, Any]", config.identity())
    return {
        job.episode_id: slot_key_sha256(
            config_identity=identity,
            episode_id=job.episode_id,
            seed=job.seed,
            params=dict(job.params),
        )
        for job in (pass0_slots(config) if jobs is None else jobs)
    }


def read_pass0_frame(
    lake: LakePaths, job: EpisodeJob, config: PlanConfig, *, slot_key: str | None
) -> Pass0Frame | None:
    """The Pass 0 frame and scene facts of ``job``; ``None`` when the slot has no Pass 0 output.

    ``slot_key`` is the current slot key of ``job`` (:func:`pass0_slot_keys`): facts that carry
    another one were rendered for another corpus config or scene and are refused. ``None`` skips
    both comparisons and is for offline diagnostics and the mock oracle only; the runner always
    passes the key. Both the scene facts and the keyframe set must carry ``slot_key`` (the set's own
    ``meta.json`` key is checked too, A-32 (c)); a set without a key or with another one is stale.

    Pinning the plan partition AFTER Pass 0 changes the slot key (``Pass1Config.identity()``
    includes the ``er_plan`` block), so every frame is then stale: pin before the plan stage.

    Raises:
        PlanError: a stored set that is not the one-frame set at t = 0.0 of the configured camera
            and size, facts of another episode, or facts or a frame set that are stale for the
            current config.
    """
    width, height = config.frame.resolution
    frames_uri = er_frames_uri(lake, job.episode_id, config.frame.camera, width, height)
    try:
        frames = read_keyframes(frames_uri)
        set_key = pass0_set_slot_key(frames_uri)
        facts = read_scene_facts(lake, job.episode_id)
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return None
    if facts is None:
        return None
    if slot_key is not None and (facts.slot_key_sha256 != slot_key or set_key != slot_key):
        raise PlanError(
            f"the Pass 0 frame of episode {job.episode_id} is stale for the current corpus config"
        )
    if (
        frames.n_frames != 1
        or int(frames.step_index[0]) != 0
        or float(frames.frame_timestamps_sec[0]) != 0.0
        or (frames.episode_id, frames.camera, frames.width, frames.height)
        != (job.episode_id, config.frame.camera, width, height)
        or facts.episode_id != job.episode_id
        or facts.task_type != str(job.params["task_type"])
        or (facts.camera.name, facts.camera.width, facts.camera.height)
        != (config.frame.camera, width, height)
    ):
        raise PlanError(
            f"the Pass 0 set of episode {job.episode_id} is not the t = 0 frame of its slot"
        )
    rgb = np.asarray(frames.rgb(0), dtype=np.uint8)
    depth = np.asarray(frames.depth_mm(), dtype=np.uint16)[0]
    seg = np.asarray(frames.seg(), dtype=np.int32)[0]
    return Pass0Frame(
        episode_id=job.episode_id,
        camera=config.frame.camera,
        width=width,
        height=height,
        t_sec=0.0,
        rgb=rgb,
        depth_mm=depth,
        seg=seg,
        facts=facts,
        view=_camera_view(facts),
    )


Pass0Runner = Callable[[Sequence[int]], Pass0Batch]
"""``runner(slot indices) -> Pass0Batch``: renders the t = 0 frames (heavy lock; injected)."""


def make_pass0_runner(
    config: Pass1Config,
    lake: LakePaths,
    plan_config: PlanConfig | None = None,
    *,
    max_workers: int = 1,
    menagerie_root: Path | None = None,
) -> Pass0Runner:
    """A :data:`Pass0Runner` over :func:`robosearch.sim.pass0.run_pass0` (spawned render workers).

    The caller holds the heavy lock for the whole run. A slot that is already done and fresh costs
    nothing (``run_pass0`` starts no process for it).
    """

    plan = load_plan_config() if plan_config is None else plan_config
    width, height = plan.frame.resolution

    def run(indices: Sequence[int]) -> Pass0Batch:
        return run_pass0(
            config,
            lake,
            indices=indices,
            camera=plan.frame.camera,
            width=width,
            height=height,
            max_workers=max_workers,
            menagerie_root=menagerie_root,
        )

    return run


# ======================================================================================= requests
class _Pass0Episode:
    """A one-frame :class:`~robosearch.pipeline._er.requests.BenchEpisode` over a Pass 0 frame.

    It lets the bench's request builder produce the K0 requests of an episode that has no video, no
    events and no telemetry yet: one stored frame at ``t = 0.0``.
    """

    def __init__(self, frame: Pass0Frame, task_type: str, target_shape: str) -> None:
        self._frame = frame
        self._task = task_type
        self._shape = target_shape

    @property
    def episode_id(self) -> str:
        return self._frame.episode_id

    @property
    def task_type(self) -> str:
        return self._task

    @property
    def target_shape(self) -> str:
        return self._shape

    @property
    def contact_start_sec(self) -> float | None:
        return None

    @property
    def earliest_event_sec(self) -> float | None:
        return None

    def timestamps_sec(self, camera: str) -> F64 | None:
        if camera != self._frame.camera:
            return None
        return np.asarray([self._frame.t_sec], dtype=np.float64)

    def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8:
        del size
        if camera != self._frame.camera or any(int(i) != 0 for i in indices):
            raise ValueError("a Pass 0 episode has one frame, index 0, of its own camera")
        return np.stack([self._frame.rgb for _ in indices]).astype(np.uint8)

    def visible_object_count(self, index: int) -> int:
        del index
        return 0

    def contact_in_image(self, index: int) -> bool:
        del index
        return False

    def read_video(self, camera: str) -> bytes:
        raise ValueError(f"a Pass 0 episode has no video ({camera})")

    def close(self) -> None:
        return None


def build_plan_requests(
    frame: Pass0Frame,
    job: EpisodeJob,
    prompts: PromptSet,
    config: PlanConfig,
    keyframes: KeyframeConfig | None = None,
) -> list[BenchRequest]:
    """The two plan requests of a slot, in asking order (trajectory, then named point).

    Built by the bench's :class:`EpisodeRequestBuilder` on the one-frame Pass 0 episode: the same
    wording, caps, system instruction, frame label ``K0`` and ``ERFrameRef`` (stored frame 0, time
    0.0) as the ER-Sim-Bench requests ``erb-traj-v1/K0`` and ``erb-point-named-v1/K0``. A task type
    without a trajectory end phrase in ``prompts.yaml`` yields only the point request (the stage
    skips such a slot).

    Raises:
        WordingError: the reused wording changed (:func:`verify_wording`).
    """
    verify_wording(prompts, config)
    kf = load_bench_config().keyframes if keyframes is None else keyframes
    if kf.camera != config.frame.camera:
        raise PlanError("bench.yaml keyframes.camera differs from plan.yaml frame.camera")
    if prompts.spatial_labels[0] != config.frame.tag:
        raise PlanError("plan.yaml frame.tag is not the K0 label of prompts.yaml")
    task_type = str(job.params["task_type"])
    episode = _Pass0Episode(frame, task_type, frame.facts.target_shape)
    wanted = set(config.item_ids)
    built = EpisodeRequestBuilder(
        episode,
        prompts,
        kf,
        RequestOptions(
            thinking_level=config.partition.thinking_level,
            cap_set="low",
            resolution=config.frame.resolution,
            views=config.partition.views,
            tools=config.partition.tools,
        ),
        only=lambda item_id: item_id in wanted,
    ).build()
    order = {item_id: i for i, item_id in enumerate(config.item_ids)}
    return sorted(built, key=lambda br: order[br.item_id])


# ========================================================================= lift and the checks
@dataclass(frozen=True, slots=True)
class _Lifted:
    kind: Literal["pick", "via", "place"]
    source: str
    u: float
    v: float
    depth_mm: float | None
    xyz: tuple[float, float, float] | None

    def waypoint(self, index: int) -> ERPlanWaypoint:
        return ERPlanWaypoint(
            index=index,
            kind=self.kind,
            source=self.source,
            pixel=(self.u, self.v),
            depth_mm=self.depth_mm,
            xyz_world_m=self.xyz,
        )


def _lift(
    frame: Pass0Frame, kind: Literal["pick", "via", "place"], source: str, u: float, v: float
) -> _Lifted:
    """Lift pixel ``(u, v)`` through the Pass 0 depth (0, 65535 or outside the image: None)."""
    xyz_arr = lift_pixel(frame.depth_mm, u, v, frame.view)
    if not bool(np.isfinite(xyz_arr).all()):
        return _Lifted(kind, source, u, v, None, None)
    mm = float(frame.depth_mm[math.floor(v), math.floor(u)])
    xyz = (float(xyz_arr[0]) + 0.0, float(xyz_arr[1]) + 0.0, float(xyz_arr[2]) + 0.0)
    return _Lifted(kind, source, u, v, mm, xyz)


def _step_pixel(step: ERTrajectoryStep, frame: Pass0Frame) -> tuple[float, float]:
    return (step.x / 1000.0 * frame.width, step.y / 1000.0 * frame.height)


def _select_evenly[T](items: Sequence[T], k: int) -> list[T]:
    """At most ``k`` items spread evenly (first and last kept), deterministic, order kept."""
    n = len(items)
    if k <= 0:
        return []
    if n <= k:
        return list(items)
    if k == 1:
        return [items[n // 2]]
    picks = [(2 * i * (n - 1) + (k - 1)) // (2 * (k - 1)) for i in range(k)]
    return [items[i] for i in picks]


def _half_height_m(shape: str, size: Sequence[float]) -> float:
    """Half of the vertical extent of an upright primitive (the facts' ``size_m`` conventions)."""
    if not size:
        return 0.0
    if shape in ("box", "ellipsoid"):
        return float(size[2]) if len(size) > 2 else float(size[0])
    if shape == "cylinder":
        return float(size[1]) if len(size) > 1 else float(size[0])
    if shape == "capsule":
        return float(size[0] + size[1]) if len(size) > 1 else float(size[0])
    return float(size[0])  # sphere


def _top_z_m(entity_kind_: str, shape: str, size: Sequence[float] | None, z: float) -> float:
    """World z of the top of a scene entity (bin: the rim; shelf board: its upper face)."""
    if size is None:
        return z
    if entity_kind_ == "bin":
        return z + float(size[2])  # (inner_half_x, inner_half_y, wall_height, wall, floor)
    return z + _half_height_m(shape, size)


def _entity_tops(facts: SceneFacts) -> dict[str, float]:
    return {e.name: _top_z_m(e.kind, e.shape, e.size_m, float(e.pos_m[2])) for e in facts.entities}


def _scene_band_m(facts: SceneFacts, band_m: float) -> tuple[float, float]:
    """Allowed z interval of a transit point: the table up to the highest top in the scene, each
    widened by ``surface_band_m`` (a transit point may be above any surface of the scene)."""
    tops = [float(facts.table_top_z_m), *_entity_tops(facts).values()]
    return float(facts.table_top_z_m) - band_m, max(tops) + band_m


def _pick_band_m(facts: SceneFacts, band_m: float) -> tuple[float, float]:
    """Allowed z interval of the pick point (A-22 check c, per kind): from the table top up to the
    top of the TRUE target object, widened by ``surface_band_m``. The interval (not two bands)
    keeps a pixel on the side of the target inside; a pick on a distractor that is taller than the
    target by more than the band lifts to a z that is neither table nor target and is refused."""
    table = float(facts.table_top_z_m)
    target = facts.target
    top = _top_z_m("target", target.shape, target.size_m, float(target.pos_m[2]))
    return table - band_m, max(table, top) + band_m


def _place_band_m(facts: SceneFacts, band_m: float) -> tuple[float, float]:
    """Allowed z interval of the place point: the surface of the target region (A-22 check c, per
    kind): the scene's stated place height (the bin floor, the shelf board, the stack top, else
    the table) and the top of the region entity (the bin rim, the board, the top stack base), each
    widened by ``surface_band_m``. A pixel on a distractor or on the table of a shelf scene lifts
    to another height and is refused."""
    known: list[float] = []
    if facts.place.height_m is not None:
        known.append(float(facts.place.height_m))
    parts = [
        LayoutPart(
            name=e.name,
            kind=e.kind,
            shape=e.shape,
            pos_m=(float(e.pos_m[0]), float(e.pos_m[1]), float(e.pos_m[2])),
            size_m=tuple(e.size_m or ()),
        )
        for e in facts.entities
        if e.kind != "target"
    ]
    tops = _entity_tops(facts)
    known.extend(tops[name] for name in target_region_entities(facts.task_type, parts))
    if not known:
        known = [float(facts.table_top_z_m)]
    return min(known) - band_m, max(known) + band_m


@dataclass(frozen=True, slots=True)
class BlockingChecks:
    """The tolerances of the blocking checks that are plain arithmetic (``workspace.yaml``)."""

    workspace: RobotWorkspace
    surface_band_m: float

    @classmethod
    def for_robot(cls, robot_model: str) -> BlockingChecks:
        lib = load_workspace_library()
        return cls(workspace=robot_workspace(robot_model), surface_band_m=float(lib.surface_band_m))


ReachFn = Callable[[Pass1Config, EpisodeJob, Sequence[ReachWaypoint]], ReachabilityReport]


def _diagnostics(
    frame: Pass0Frame,
    gt: GtConfig,
    pick: _Lifted | None,
    place: _Lifted | None,
) -> ERPlanDiagnostics:
    """Pick on the true target, nearest entity, place in the target region, pick xy error."""
    facts = frame.facts
    dilation = scaled_hit_dilation_px(gt.geometry, frame.width)
    on_target: bool | None = None
    nearest: str | None = None
    error: float | None = None
    if pick is not None:
        target = facts.target
        on_target = point_hit(frame.entity_mask(target.name), pick.u, pick.v, dilation)
        best: tuple[float, str] | None = None
        for name in sorted(facts.entity_geom_ids):
            if entity_kind(name) in _SURFACE_FREE_KINDS:
                continue
            d = distance_to_mask(frame.entity_mask(name), pick.u, pick.v)
            if d is not None and (best is None or d < best[0]):
                best = (d, name)
        nearest = None if best is None else best[1]
        if pick.xyz is not None:
            error = math.hypot(pick.xyz[0] - target.pos_m[0], pick.xyz[1] - target.pos_m[1])
    in_region: bool | None = None
    if place is not None:
        parts = [
            LayoutPart(
                name=e.name,
                kind=e.kind,
                shape=e.shape,
                pos_m=(float(e.pos_m[0]), float(e.pos_m[1]), float(e.pos_m[2])),
                size_m=tuple(e.size_m or ()),
            )
            for e in facts.entities
            if e.kind != "target"
        ]
        region = target_region_entities(facts.task_type, parts)
        if region:
            mask = np.zeros(frame.seg.shape, dtype=np.bool_)
            for name in region:
                mask |= frame.entity_mask(name)
            in_region = point_hit(mask, place.u, place.v, dilation)
    return ERPlanDiagnostics(
        pick_on_target=on_target,
        place_in_target_region=in_region,
        pick_nearest_entity=nearest,
        pick_xy_error_m=error,
    )


def _check(name: str, passed: bool, value: float | None = None) -> ERPlanCheck:
    ok = value is not None and math.isfinite(value)
    return ERPlanCheck(name=name, passed=passed, value=value if ok else None)


def decide_plan(
    *,
    job: EpisodeJob,
    frame: Pass0Frame,
    pass1_config: Pass1Config,
    plan_config: PlanConfig,
    gt: GtConfig,
    partition_id: str,
    trajectory: ERTrajectory | None,
    point: ERPointList | None,
    item_ids: Sequence[str] = (),
    request_sha256s: Sequence[str] = (),
    reach: ReachFn | None = None,
    checks: BlockingChecks | None = None,
) -> ERPlanRecord:
    """Lift the answers and run the blocking checks in the A-22 order (pure, no model, no GL).

    ``trajectory`` is ``None`` when its answer is invalid after the guard's retries (reason
    ``no_valid_trajectory``); ``point`` is the named-shape point, used as the pick source (and
    recorded) only when the trajectory has fewer than ``min_steps`` steps. The first failing check
    is the ``reject_reason``; nothing after it runs. Diagnostics are computed from the Pass 0
    ground truth whenever a pick pixel exists and never block.

    ``reach`` replaces the IK check (default :func:`robosearch.sim.reach.check_job_reachability`),
    ``checks`` the workspace box and surface band (default: the robot's entries of
    ``workspace.yaml``).
    """
    facts = frame.facts
    task_type = str(job.params["task_type"])
    robot = str(job.params["robot_model"])
    has_place = task_type != "cluttered_pick"
    tol = BlockingChecks.for_robot(robot) if checks is None else checks
    reach_fn: ReachFn = (
        (lambda cfg, j, wps: check_job_reachability(cfg, j, wps)) if reach is None else reach
    )

    def record(
        status: Literal["accepted", "rejected"],
        reason: ERPlanRejectReason | None,
        lifted: Sequence[_Lifted],
        done: Sequence[ERPlanCheck],
        diag: ERPlanDiagnostics,
        plan_exec: ERPlanExec | None = None,
    ) -> ERPlanRecord:
        return ERPlanRecord(
            episode_id=job.episode_id,
            slot_key_sha256=facts.slot_key_sha256,
            mjcf_sha256=facts.mjcf_sha256,
            robot_model=robot,
            task_type=cast("Any", task_type),
            target_shape=cast("Any", facts.target_shape),
            camera=frame.camera,
            image_size=(frame.width, frame.height),
            status=status,
            reject_reason=reason,
            waypoints=tuple(w.waypoint(i) for i, w in enumerate(lifted)),
            checks=tuple(done),
            diagnostics=diag,
            exec=plan_exec,
            er_partition_id=partition_id,
            er_item_ids=tuple(item_ids),
            er_request_sha256s=tuple(request_sha256s),
        )

    named: _Lifted | None = None
    if point is not None and point.items:
        u, v = point.items[0].to_pixel(frame.width, frame.height)
        named = _lift(frame, "pick", "point_named", u, v)

    # (a) the answer must exist and have enough steps
    if trajectory is None:
        return record(
            "rejected",
            ERPlanRejectReason.no_valid_trajectory,
            [],
            [],
            _diagnostics(frame, gt, named, None),
        )
    steps = sorted(trajectory.steps, key=lambda s: s.step)
    n_steps = len(steps)
    if n_steps < plan_config.lift.min_steps:
        lifted_few: list[_Lifted] = []
        if steps:
            u, v = _step_pixel(steps[0], frame)
            lifted_few.append(_lift(frame, "pick", f"traj_step:{steps[0].step}", u, v))
        elif named is not None:
            lifted_few.append(named)
        pick_few = lifted_few[0] if lifted_few else None
        return record(
            "rejected",
            ERPlanRejectReason.too_few_steps,
            lifted_few,
            [_check("min_steps", False, float(n_steps))],
            _diagnostics(frame, gt, pick_few, None),
        )
    done = [_check("min_steps", True, float(n_steps))]

    # pick = first step, place = last (not cluttered_pick), transit = up to max_via of the rest
    mid = steps[1:-1] if has_place else steps[1:]
    via_steps = _select_evenly(mid, plan_config.lift.max_via)
    lifted: list[_Lifted] = []
    first = steps[0]
    lifted.append(_lift(frame, "pick", f"traj_step:{first.step}", *_step_pixel(first, frame)))
    for s in via_steps:
        lifted.append(_lift(frame, "via", f"traj_step:{s.step}", *_step_pixel(s, frame)))
    if has_place:
        last = steps[-1]
        lifted.append(_lift(frame, "place", f"traj_step:{last.step}", *_step_pixel(last, frame)))
    pick_l = lifted[0]
    place_l = lifted[-1] if has_place else None
    diag = _diagnostics(frame, gt, pick_l, place_l)

    # (b) depth at every lifted pixel
    n_bad = sum(1 for w in lifted if w.xyz is None)
    done.append(_check("depth_valid", n_bad == 0, float(n_bad)))
    if n_bad:
        return record("rejected", ERPlanRejectReason.depth_invalid, lifted, done, diag)

    # (c) workspace box (xy) and the expected surface band (z) of the KIND of each point
    bands = {
        "pick": _pick_band_m(facts, tol.surface_band_m),
        "via": _scene_band_m(facts, tol.surface_band_m),
        "place": _place_band_m(facts, tol.surface_band_m),
    }
    n_out = 0
    for w in lifted:
        assert w.xyz is not None
        z_lo, z_hi = bands[w.kind]
        inside = tol.workspace.contains(w.xyz[0], w.xyz[1]) and z_lo <= w.xyz[2] <= z_hi
        n_out += 0 if inside else 1
    done.append(_check("inside_workspace", n_out == 0, float(n_out)))
    if n_out:
        return record("rejected", ERPlanRejectReason.outside_workspace, lifted, done, diag)

    # (d) reachability by inverse kinematics from the home configuration
    waypoints: list[ReachWaypoint] = []
    for w in lifted:
        assert w.xyz is not None
        waypoints.append(ReachWaypoint(w.kind, (w.xyz[0], w.xyz[1])))
    report = reach_fn(pass1_config, job, waypoints)
    done.append(_check("ik_reachable", report.ok, float(report.worst_error_m)))
    if not report.ok:
        return record("rejected", ERPlanRejectReason.ik_unreachable, lifted, done, diag)

    # (e) static path check of the transit polyline at transit height
    polyline = [(wp.xy_m[0], wp.xy_m[1]) for wp in waypoints]
    clearance = check_path_clearance(
        polyline, obstacles_from_facts(facts), carried_bottom_z_m=report.carried_bottom_z_m
    )
    done.append(_check("path_clear", clearance.ok, float(clearance.min_clearance_m)))
    if not clearance.ok:
        return record("rejected", ERPlanRejectReason.path_blocked, lifted, done, diag)

    plan_exec = ERPlanExec(
        pick_xy_m=waypoints[0].xy_m,
        place_xy_m=waypoints[-1].xy_m if has_place else None,
        via_xy_m=tuple(w.xy_m for w in waypoints if w.kind == "via"),
    )
    return record("accepted", None, lifted, done, diag, plan_exec)


# ====================================================================================== asking
def _logical_sha256(request: ERRequest, schema: type[BaseModel]) -> str:
    """Request identity for a reasoner without a cache key (the mock): text, frames, settings."""
    payload: dict[str, JsonValue] = {
        "schema": schema.__name__,
        "system": request.system_instruction,
        "prompt": request.prompt,
        "frames": [[f.text, f.camera, f.image_sha256] for f in request.frames],
        "max_output_tokens": request.max_output_tokens,
        "thinking_level": request.thinking_level,
        "tools": list(request.tools),
        "repeat": request.repeat,
    }
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _request_key(reasoner: EmbodiedReasoner, request: ERRequest, schema: type[BaseModel]) -> str:
    key_fn = getattr(reasoner, "cache_key", None)
    if callable(key_fn):
        return str(key_fn(request, schema))
    return _logical_sha256(request, schema)


def _ask_item(reasoner: EmbodiedReasoner, br: BenchRequest, config: PlanConfig) -> ERRecordItem:
    """One request -> one record item. A failed answer (invalid output after the retries, rate
    limit, incomplete, blocked ...) is a failed item; a run-stopping error propagates."""
    try:
        detailed = getattr(reasoner, "reason_json_detailed", None)
        if callable(detailed):
            result = detailed(
                br.request,
                br.schema,
                max_retries=config.run.max_retries,
                timeout_sec=config.run.timeout_sec,
            )
            if not isinstance(result, ERCallResult):
                raise PlanError("reason_json_detailed returned an unexpected result type")
            call = cast("ERCallResult[BaseModel]", result)
            return ERRecordItem.ok(
                item_id=br.item_id,
                request_sha256=call.request_sha256,
                response_text=call.response_text,
                parsed=call.value,
                frames=br.frames,
                usage=ERUsage(
                    input_tokens=call.input_tokens,
                    output_tokens=call.output_tokens,
                    thought_tokens=call.thought_tokens,
                ),
                served_model_version=call.served_model_version,
            )
        plain = reasoner.reason_json(
            br.request,
            br.schema,
            max_retries=config.run.max_retries,
            timeout_sec=config.run.timeout_sec,
        )
    except Exception as exc:
        error_class = error_class_of(exc)
        if error_class is None or run_must_stop(exc):
            raise
        return ERRecordItem.failed(
            item_id=br.item_id,
            error_class=error_class,
            request_sha256=_request_key(reasoner, br.request, br.schema),
            frames=br.frames,
        )
    usage = (
        None
        if plain.usage is None
        else ERUsage(input_tokens=plain.usage.input_tokens, output_tokens=plain.usage.output_tokens)
    )
    text = canonical_json_bytes(plain.value.model_dump(mode="json")).decode("utf-8")
    return ERRecordItem.ok(
        item_id=br.item_id,
        request_sha256=_request_key(reasoner, br.request, br.schema),
        response_text=text,
        parsed=plain.value,
        frames=br.frames,
        usage=usage,
    )


def _as_refused(item: ERRecordItem) -> ERRecordItem:
    return ERRecordItem.failed(
        item_id=item.item_id,
        error_class=ERErrorClass.invalid_output,
        request_sha256=item.request_sha256,
        frames=item.frames,
    )


def _store_item(
    lake: LakePaths, episode_id: str, partition: ERPartition, item: ERRecordItem
) -> ERRecordItem:
    """Merge ``item`` into the episode's record and publish it atomically; returns the stored
    item. A text the store refuses to persist (a secret-shaped label) is stored as a failed
    ``invalid_output`` item instead."""
    old = read_er_record(lake, episode_id, partition.partition_id)
    for candidate in (item, _as_refused(item)):
        fresh = ERRecord(episode_id=episode_id, partition=partition, items=(candidate,))
        record = fresh if old is None else merge_items(old, fresh)
        try:
            write_er_record(
                lake, record, partition_id=partition.partition_id, episode_id=episode_id
            )
        except ERStoreError:
            continue
        return candidate
    raise PlanError(f"could not persist the ER item of episode {episode_id}")  # pragma: no cover


def _is_done(existing: Mapping[str, ERRecordItem], item_id: str, retry_failed: bool) -> bool:
    item = existing.get(item_id)
    if item is None:
        return False
    return item.status == "ok" or not retry_failed


def _answers(
    items: Mapping[str, ERRecordItem], config: PlanConfig
) -> tuple[ERTrajectory | None, ERPointList | None]:
    """The validated answers of the stored items (``None`` for a missing or failed item)."""
    traj_item = items.get(config.requests.trajectory.item_id)
    point_item = items.get(config.requests.point.item_id)
    trajectory = (
        ERTrajectory.model_validate(traj_item.answer)
        if traj_item is not None and traj_item.status == "ok"
        else None
    )
    point = (
        ERPointList.model_validate(point_item.answer)
        if point_item is not None and point_item.status == "ok"
        else None
    )
    return trajectory, point


def visit_order(jobs: Sequence[EpisodeJob], mode: VisitOrder) -> list[EpisodeJob]:
    """The order in which the plan stage visits ``jobs`` (``plan.yaml`` ``selection.visit_order``).

    ``slot_index``: the order given (slot order). ``scenario_round_robin``: the slots are grouped by
    scenario (``task_type``, in order of first appearance; each group keeps its slot order) and
    slot ``i`` of every group is taken in turn, so a corpus of four contiguous blocks of 100 is
    visited ``0, 100, 200, 300, 1, 101, ...``. A group that runs out drops out of the rotation.
    Deterministic and a pure function of ``jobs``: scenarios and block sizes come from the corpus
    config, never from constants here.
    """
    if mode == "slot_index":
        return list(jobs)
    groups: dict[str, list[EpisodeJob]] = {}
    for job in jobs:
        groups.setdefault(str(job.params["task_type"]), []).append(job)
    longest = max((len(g) for g in groups.values()), default=0)
    return [g[i] for i in range(longest) for g in groups.values() if i < len(g)]


# ======================================================================================== runner
@dataclass(frozen=True, slots=True)
class PlanSlotResult:
    """The outcome of one slot: ``accepted``, ``rejected``, ``skipped`` or ``stopped``."""

    slot_index: int
    episode_id: str
    outcome: Literal["accepted", "rejected", "skipped", "stopped"]
    reject_reason: str | None = None
    skip_reason: str | None = None
    called: int = 0
    reused: bool = False
    """True when the slot already had a plan record before this call (no model call, no lift)."""


@dataclass(frozen=True, slots=True)
class PlanRunReport:
    """What :meth:`PlanRunner.run` did (counts and codes only; no timestamps, no paths).

    ``stopped`` is ``"target_accepted"``, ``"exhausted"`` (every slot visited) or ``"max_usd"``.
    ``n_already_planned`` counts slots that had a plan record before the run (no model call).
    ``accepted_by_scenario`` / ``rejected_by_scenario`` count the plans of this visit by scenario
    (``task_type``; a scenario without any appears with 0), ``visit_order`` is the order used.
    """

    partition_id: str
    n_slots: int
    n_visited: int
    n_accepted: int
    n_rejected: int
    rejected_by_reason: Mapping[str, int]
    n_already_planned: int
    n_called: int
    n_ok: int
    n_failed: int
    n_already_recorded: int
    n_pass0_rendered: int
    skipped: Mapping[str, int]
    stopped: str
    target_accepted: int
    accepted_by_scenario: Mapping[str, int] = field(default_factory=lambda: {})
    rejected_by_scenario: Mapping[str, int] = field(default_factory=lambda: {})
    visit_order: str = "slot_index"

    def render(self) -> str:
        lines = [
            f"ER plan run, partition {self.partition_id}",
            f"  {self.n_visited} of {self.n_slots} slot(s) visited, stopped: {self.stopped} "
            f"(target {self.target_accepted} accepted)",
            f"  accepted {self.n_accepted}, rejected {self.n_rejected}, "
            f"{self.n_already_planned} already planned before this run",
            f"  model calls {self.n_called} (ok {self.n_ok}, failed {self.n_failed}), "
            f"{self.n_already_recorded} item(s) already in the lake",
        ]
        if self.accepted_by_scenario:
            lines.append(
                f"  by scenario ({self.visit_order}): "
                + ", ".join(
                    f"{k} accepted {self.accepted_by_scenario[k]} rejected "
                    f"{self.rejected_by_scenario.get(k, 0)}"
                    for k in sorted(self.accepted_by_scenario)
                )
            )
        if self.rejected_by_reason:
            lines.append(
                "  rejected by reason: "
                + ", ".join(f"{k} {v}" for k, v in sorted(self.rejected_by_reason.items()))
            )
        if self.skipped:
            lines.append(
                "  skipped: " + ", ".join(f"{k} {v}" for k, v in sorted(self.skipped.items()))
            )
        return "\n".join(lines)


@dataclass
class _Counters:
    called: int = 0
    ok: int = 0
    failed: int = 0
    recorded: int = 0

    def note(self, item: ERRecordItem) -> None:
        self.called += 1
        if item.status == "ok":
            self.ok += 1
        else:
            self.failed += 1


class PlanRunner:
    """Runs the plan stage of a corpus against one injected reasoner and one lake (module docs).

    ``config`` is the ``pass1`` part of ``bench-erplan.yaml`` (the slots); the reasoner must be of
    task ``er_agent``. ``pass0_runner`` renders missing Pass 0 frames lazily (``None``: a slot
    without a frame is skipped). ``spend_probe`` returns the ledger total in USD (the CLI wires the
    guard's ledger); with ``max_usd`` the runner stops BEFORE a request once the spend since the
    start of the run reached the limit. ``reach`` replaces the IK check (tests).
    """

    def __init__(
        self,
        lake: LakePaths,
        config: Pass1Config,
        reasoner: EmbodiedReasoner,
        *,
        plan_config: PlanConfig | None = None,
        prompts: PromptSet | None = None,
        gt_config: GtConfig | None = None,
        spend_probe: Callable[[], float] | None = None,
        pass0_runner: Pass0Runner | None = None,
        reach: ReachFn | None = None,
    ) -> None:
        self._plan = load_plan_config() if plan_config is None else plan_config
        if reasoner.info.task != self._plan.task:
            raise ValueError(
                f"the plan stage needs a reasoner of task {self._plan.task!r}, got "
                f"{reasoner.info.task!r}"
            )
        self._lake = lake
        self._config = config
        self._reasoner = reasoner
        self._prompts = load_prompt_set() if prompts is None else prompts
        self._gt = load_gt_config() if gt_config is None else gt_config
        self._probe = spend_probe
        self._pass0 = pass0_runner
        self._reach = reach
        self._slot_keys: dict[str, str] = {}
        verify_wording(self._prompts, self._plan)
        self._partition = plan_partition(reasoner.info, self._prompts, self._plan)
        self._keyframes = load_bench_config().keyframes

    @property
    def partition(self) -> ERPartition:
        return self._partition

    @property
    def reasoner(self) -> EmbodiedReasoner:
        return self._reasoner

    @property
    def plan_config(self) -> PlanConfig:
        return self._plan

    # ---------------------------------------------------------------------------- run
    def run(
        self,
        *,
        target_accepted: int | None = None,
        max_usd: float | None = None,
        retry_failed: bool = False,
        indices: Sequence[int] | None = None,
        run_dir: RunDir | None = None,
    ) -> PlanRunReport:
        """Plan the slots in the configured visiting order (``selection.visit_order``: by default
        a round robin over the scenarios) until ``target_accepted`` plans are accepted.

        ``target_accepted`` defaults to ``plan.yaml`` ``selection.target_accepted`` (300). Slots
        that already have a plan record of this partition count (accepted or rejected) and cost
        nothing; a slot with a complete ER record only needs the deterministic lift (no model call);
        a slot with a partial record asks only the missing item. A killed run therefore repeats no
        model call. Pass 0 runs lazily (``pass0_runner``) a window of ``pass0_lookahead`` slots at
        a time. A-22/A-24: on the api tier the trust policy FILE must exist first
        (:func:`require_trust_policy_file`, ``plan.yaml`` ``policy_file``; no capability check);
        mock and local tiers are never gated. Plans are gated by the deterministic
        physical-feasibility checks of :func:`decide_plan`.

        Raises:
            PlanPreconditionError: api tier and the trust policy file is missing or invalid
                (raised before any model call or Pass 0 render).
            WordingError: the reused wording changed.
        """
        if self._reasoner.info.tier is Tier.API:
            require_trust_policy_file(self._plan.policy_file)
        target = (
            self._plan.selection.target_accepted if target_accepted is None else target_accepted
        )
        if target < 1:
            raise ValueError("target_accepted must be >= 1")
        jobs = visit_order(pass0_slots(self._config, indices), self._plan.selection.visit_order)
        self._slot_keys = pass0_slot_keys(self._config, jobs)
        pid = self._partition.partition_id
        if run_dir is not None:
            run_dir.append_event({"event": "run_start", "partition_id": pid, "target": target})
        baseline = self._probe() if self._probe is not None else None
        counters = _Counters()
        reasons: Counter[str] = Counter()
        skipped: Counter[str] = Counter()
        accepted = rejected = visited = already = rendered = 0
        acc_by: dict[str, int] = {}
        rej_by: dict[str, int] = {}
        for job in jobs:
            task = str(job.params["task_type"])
            acc_by.setdefault(task, 0)
            rej_by.setdefault(task, 0)
        stopped = "exhausted"
        pass0_failures: dict[str, str] = {}
        window_end = -1  # slot positions < window_end have been offered to the Pass 0 runner
        try:
            for pos, job in enumerate(jobs):
                if accepted >= target:
                    stopped = "target_accepted"
                    break
                if self._pass0 is not None and pos >= window_end:
                    window_end = pos + self._plan.selection.pass0_lookahead
                    rendered += self._render_window(jobs[pos:window_end], pass0_failures)
                result = self._slot(job, counters, retry_failed, baseline, max_usd, pass0_failures)
                if result.outcome == "stopped":
                    stopped = "max_usd"
                    break
                visited += 1
                already += 1 if result.reused else 0
                task = str(job.params["task_type"])
                if result.outcome == "accepted":
                    accepted += 1
                    acc_by[task] += 1
                elif result.outcome == "rejected":
                    rejected += 1
                    rej_by[task] += 1
                    reasons[str(result.reject_reason)] += 1
                else:
                    skipped[str(result.skip_reason)] += 1
                if run_dir is not None:
                    run_dir.append_event(
                        {
                            "event": "slot_done",
                            "slot_index": result.slot_index,
                            "episode_id": result.episode_id,
                            "outcome": result.outcome,
                            "reason": result.reject_reason or result.skip_reason,
                        }
                    )
            else:
                stopped = "target_accepted" if accepted >= target else "exhausted"
        except BaseException as exc:
            if run_dir is not None:
                run_dir.append_event(
                    {"event": "run_stopped", "partition_id": pid, "error": type(exc).__name__}
                )
            raise
        if run_dir is not None:
            run_dir.append_event(
                {
                    "event": "run_end",
                    "partition_id": pid,
                    "stopped": stopped,
                    "accepted": accepted,
                    "n_called": counters.called,
                }
            )
        return PlanRunReport(
            partition_id=pid,
            n_slots=len(jobs),
            n_visited=visited,
            n_accepted=accepted,
            n_rejected=rejected,
            rejected_by_reason=dict(sorted(reasons.items())),
            n_already_planned=already,
            n_called=counters.called,
            n_ok=counters.ok,
            n_failed=counters.failed,
            n_already_recorded=counters.recorded,
            n_pass0_rendered=rendered,
            skipped=dict(sorted(skipped.items())),
            stopped=stopped,
            target_accepted=target,
            accepted_by_scenario=dict(sorted(acc_by.items())),
            rejected_by_scenario=dict(sorted(rej_by.items())),
            visit_order=self._plan.selection.visit_order,
        )

    # ------------------------------------------------------------------------ helpers
    def _render_window(self, window: Sequence[EpisodeJob], failures: dict[str, str]) -> int:
        """Offer the slots of ``window`` that have no plan record yet to the Pass 0 runner."""
        pid = self._partition.partition_id
        todo = [
            j.index for j in window if read_er_plan_record(self._lake, j.episode_id, pid) is None
        ]
        if not todo or self._pass0 is None:
            return 0
        batch = self._pass0(todo)
        failures.update(batch.failures)
        return sum(1 for r in batch.results if r.rendered)

    def _slot(
        self,
        job: EpisodeJob,
        counters: _Counters,
        retry_failed: bool,
        baseline: float | None,
        max_usd: float | None,
        pass0_failures: Mapping[str, str],
    ) -> PlanSlotResult:
        eid = job.episode_id
        pid = self._partition.partition_id
        stored = read_er_plan_record(self._lake, eid, pid)
        if stored is not None:
            return PlanSlotResult(
                job.index,
                eid,
                stored.status,
                None if stored.reject_reason is None else stored.reject_reason.value,
                reused=True,
            )
        try:
            frame = read_pass0_frame(
                self._lake, job, self._plan, slot_key=self._slot_keys.get(eid, "")
            )
        except PlanError:
            return PlanSlotResult(job.index, eid, "skipped", skip_reason="pass0_mismatch")
        if frame is None:
            reason = "pass0_failed" if eid in pass0_failures else "no_pass0"
            return PlanSlotResult(job.index, eid, "skipped", skip_reason=reason)
        requests = build_plan_requests(frame, job, self._prompts, self._plan, self._keyframes)
        if len(requests) != 2:
            return PlanSlotResult(job.index, eid, "skipped", skip_reason="no_trajectory_request")
        record = read_er_record(self._lake, eid, pid)
        existing: dict[str, ERRecordItem] = (
            {} if record is None else {i.item_id: i for i in record.items}
        )
        called = 0
        for br in requests:
            if _is_done(existing, br.item_id, retry_failed):
                counters.recorded += 1
                continue
            if self._over_budget(baseline, max_usd):
                return PlanSlotResult(job.index, eid, "stopped", called=called)
            item = _store_item(
                self._lake, eid, self._partition, _ask_item(self._reasoner, br, self._plan)
            )
            counters.note(item)
            called += 1
            existing[item.item_id] = item
        trajectory, point = _answers(existing, self._plan)
        order = [i for i in self._plan.item_ids if i in existing]
        plan = decide_plan(
            job=job,
            frame=frame,
            pass1_config=self._config,
            plan_config=self._plan,
            gt=self._gt,
            partition_id=pid,
            trajectory=trajectory,
            point=point,
            item_ids=order,
            request_sha256s=[existing[i].request_sha256 for i in order],
            reach=self._reach,
        )
        write_er_plan_record(self._lake, plan)
        return PlanSlotResult(
            job.index,
            eid,
            plan.status,
            None if plan.reject_reason is None else plan.reject_reason.value,
            called=called,
        )

    def _over_budget(self, baseline: float | None, max_usd: float | None) -> bool:
        if max_usd is None or self._probe is None or baseline is None:
            return False
        return self._probe() - baseline >= max_usd


# ======================================================================================= dry run
@dataclass(frozen=True, slots=True)
class PlanDryRun:
    """What a plan run WOULD ask and cost at most; nothing was sent, reserved or written.

    The numbers are the WORST CASE (every slot visited): the stage stops at ``target_accepted``
    accepted plans, so the real run asks for fewer. Tokens are the nominal request sizes of
    ``tokens.yaml`` (``er_agent`` section; the Pass 0 frames do not exist yet when the run is
    approved); the output ceiling is the sum of the caps. ``suggested_max_usd`` is 1.25 x the
    expected cost (A-25).
    """

    partition_id: str
    provider: str
    model: str
    tier: str
    n_slots: int
    n_planned: int
    n_requests: int
    n_recorded: int
    n_to_call: int
    by_prompt: Mapping[str, int]
    n_pass0_missing: int
    target_accepted: int
    input_tokens: int
    output_tokens_expected: int
    output_tokens_ceiling: int
    price: PriceQuote | None
    price_needed: bool
    cost_expected_usd: float | None
    cost_ceiling_usd: float | None
    suggested_max_usd: float | None

    @property
    def exit_code(self) -> int:
        """:data:`EXIT_NO_PRICE` for a paid model without a price entry, else :data:`EXIT_OK`."""
        return EXIT_NO_PRICE if self.price_needed and self.price is None else EXIT_OK

    @property
    def requires_user_confirmation(self) -> bool:
        """True above $1 or 1,000 calls (CLAUDE.md 2.2 rail 4; the cost test uses the ceiling, like
        the bench); an unknown cost counts as above. 400 slots: 800 calls, still above $1."""
        if self.n_to_call > _CONFIRM_CALLS:
            return True
        if self.price_needed:
            return self.cost_ceiling_usd is None or self.cost_ceiling_usd > _CONFIRM_USD
        return False

    def render(self) -> str:
        lines = [
            f"ER plan dry run, partition {self.partition_id}",
            f"  provider {self.provider}/{self.model} (tier {self.tier})",
            f"  {self.n_slots} slot(s), {self.n_planned} already planned: {self.n_requests} "
            f"request(s), {self.n_recorded} already in the lake, {self.n_to_call} to call at most "
            f"(the run stops at {self.target_accepted} accepted plans)",
            "  by prompt: " + ", ".join(f"{k} {v}" for k, v in sorted(self.by_prompt.items())),
            f"  {self.n_pass0_missing} slot(s) have no Pass 0 frame yet (rendered lazily, heavy "
            "lock, no API)",
            f"  tokens (nominal, tokens.yaml): input {self.input_tokens}, output expected "
            f"{self.output_tokens_expected}, output ceiling {self.output_tokens_ceiling}",
        ]
        if not self.price_needed:
            lines.append("  no price needed (mock or local tier): $0")
        elif self.price is None:
            lines.append(
                f"  NO PRICE ENTRY for {self.provider}/{self.model}: add it to "
                "configs/api_prices.yaml (the user fills it). No cost can be estimated and no call "
                f"is made. Exit code {EXIT_NO_PRICE}."
            )
        else:
            lines.append(
                f"  prices: input ${self.price.input_usd_per_mtok}/Mtok, output "
                f"${self.price.output_usd_per_mtok}/Mtok, prices sha256 "
                f"{self.price.digest8 or 'n/a'}"
            )
            if (
                self.cost_expected_usd is not None
                and self.cost_ceiling_usd is not None
                and self.suggested_max_usd is not None
            ):
                lines.append(
                    f"  estimated cost: ${self.cost_expected_usd:.4f} expected, "
                    f"${self.cost_ceiling_usd:.4f} ceiling (caps), suggested --max-usd "
                    f"${self.suggested_max_usd:.2f}"
                )
        if self.requires_user_confirmation:
            lines.append("  above $1 or 1,000 calls: the user must approve before a paid run")
        return "\n".join(lines)


def dry_run_plans(
    lake: LakePaths,
    config: Pass1Config,
    info: ProviderInfo,
    *,
    plan_config: PlanConfig | None = None,
    prompts: PromptSet | None = None,
    price_lookup: PriceLookup | None = None,
    target_accepted: int | None = None,
    indices: Sequence[int] | None = None,
    retry_failed: bool = False,
) -> PlanDryRun:
    """Estimate calls, tokens and USD of :class:`PlanRunner`. Never calls a reasoner, writes nothing
    and needs no Pass 0 frame.

    Per slot without a plan record two requests are counted; those already stored in the ER record
    of this partition are ``n_recorded`` (a failed item counts again with ``retry_failed``). Tokens
    are the nominal sizes of ``tokens.yaml`` (700 + 500 trajectory, 700 + 300 point, estimates);
    400 slots give 800 calls and about $4.3 at $2 / $10 per Mtok. The price comes from
    ``price_lookup`` for an ``api`` identity only; no entry gives ``exit_code == EXIT_NO_PRICE``.

    Raises:
        ValueError: a reasoner identity of another task.
        WordingError: the reused wording changed.
    """
    cfg = load_plan_config() if plan_config is None else plan_config
    if info.task != cfg.task:
        raise ValueError(f"the plan stage needs a reasoner of task {cfg.task!r}, got {info.task!r}")
    prompt_set = load_prompt_set() if prompts is None else prompts
    verify_wording(prompt_set, cfg)
    partition = plan_partition(info, prompt_set, cfg)
    pid = partition.partition_id
    tokens = load_token_config()
    jobs = pass0_slots(config, indices)
    nominal = {
        cfg.requests.trajectory.item_id: (
            tokens.plan_trajectory_input_tokens,
            tokens.plan_trajectory_output_tokens,
            cfg.requests.trajectory.cap,
        ),
        cfg.requests.point.item_id: (
            tokens.plan_point_input_tokens,
            tokens.plan_point_output_tokens,
            cfg.requests.point.cap,
        ),
    }
    n_planned = n_requests = n_recorded = n_to_call = n_missing = 0
    input_tokens = out_expected = out_ceiling = 0
    by_prompt: dict[str, int] = {}
    width, height = cfg.frame.resolution
    for job in jobs:
        try:
            read_keyframes(er_frames_uri(lake, job.episode_id, cfg.frame.camera, width, height))
        except (FileNotFoundError, KeyError, ValueError, OSError):
            n_missing += 1
        if read_er_plan_record(lake, job.episode_id, pid) is not None:
            n_planned += 1
            continue
        record = read_er_record(lake, job.episode_id, pid)
        existing = {} if record is None else {i.item_id: i for i in record.items}
        for item_id in cfg.item_ids:
            n_requests += 1
            if _is_done(existing, item_id, retry_failed):
                n_recorded += 1
                continue
            n_to_call += 1
            by_prompt[item_id] = by_prompt.get(item_id, 0) + 1
            tin, tout, cap = nominal[item_id]
            input_tokens += tin
            out_expected += min(tout, cap)
            out_ceiling += cap
    paid = info.tier is Tier.API
    price = price_lookup(info.provider, info.model) if paid and price_lookup else None
    cost = ceiling = suggested = None
    if price is not None:
        in_usd = input_tokens * price.input_usd_per_mtok / 1e6
        cost = in_usd + out_expected * price.output_usd_per_mtok / 1e6
        ceiling = in_usd + out_ceiling * price.output_usd_per_mtok / 1e6
        suggested = cost * _MAX_USD_FACTOR
    return PlanDryRun(
        partition_id=pid,
        provider=info.provider,
        model=info.model,
        tier=info.tier.value,
        n_slots=len(jobs),
        n_planned=n_planned,
        n_requests=n_requests,
        n_recorded=n_recorded,
        n_to_call=n_to_call,
        by_prompt=dict(sorted(by_prompt.items())),
        n_pass0_missing=n_missing,
        target_accepted=cfg.selection.target_accepted
        if target_accepted is None
        else target_accepted,
        input_tokens=input_tokens,
        output_tokens_expected=out_expected,
        output_tokens_ceiling=out_ceiling,
        price=price,
        price_needed=paid,
        cost_expected_usd=cost,
        cost_ceiling_usd=ceiling,
        suggested_max_usd=suggested,
    )


# ==================================================================================== evaluation
def _rate(k: int, n: int) -> dict[str, JsonValue]:
    return {"k": k, "n": n, "rate": None if n == 0 else round(k / n, 6)}


def _distribution(values: Sequence[float]) -> dict[str, JsonValue]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p90": None, "max": None}
    arr = np.asarray(sorted(values), dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "p90": round(float(np.percentile(arr, 90.0)), 6),
        "max": round(float(arr.max()), 6),
    }


@dataclass(frozen=True, slots=True)
class PlanEvaluation:
    """The offline report of the plan stage from stored records (no API, no model, no frames).

    ``body`` is a JSON-able document with sorted, rounded numbers and no timestamp or path:
    :meth:`to_bytes` is byte-identical on a re-run over the same lake, and :attr:`digest` is the
    sha256 of those bytes. Success after execution, the paired comparison with ``bench-erplan-ref``
    and the replay belong to ``P7-E6``; the diagnostics here are what the plan stage knows.
    """

    partition_id: str
    body: Mapping[str, JsonValue]

    def to_bytes(self) -> bytes:
        return canonical_json_bytes(dict(self.body)) + b"\n"

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def render(self) -> str:
        b = cast("Mapping[str, Any]", self.body)
        lines = [
            f"ER plan evaluation, partition {self.partition_id}",
            f"  slots {b['n_slots']}: planned {b['n_planned']} (accepted {b['n_accepted']}, "
            f"rejected {b['n_rejected']}), unplanned {b['n_unplanned']}, with a Pass 0 frame "
            f"{b['n_pass0_frames']}",
        ]
        reasons = cast("Mapping[str, int]", b["rejected_by_reason"])
        if reasons:
            lines.append(
                "  rejected by reason: " + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items()))
            )
        for scenario, row in sorted(
            cast("Mapping[str, Mapping[str, Any]]", b["by_scenario"]).items()
        ):
            lines.append(
                f"  {scenario}: accepted {row['accepted']}, rejected {row['rejected']}"
                + (f" {dict(row['reasons'])}" if row["reasons"] else "")
            )
        diag = cast("Mapping[str, Any]", b["diagnostics"])
        lines.append(
            f"  pick on target {diag['pick_on_target']['k']}/{diag['pick_on_target']['n']}, "
            f"wrong object (cluttered_pick) {diag['wrong_object_cluttered']['k']}/"
            f"{diag['wrong_object_cluttered']['n']}, place in region "
            f"{diag['place_in_target_region']['k']}/{diag['place_in_target_region']['n']}"
        )
        lines.append(f"  digest {self.digest}")
        return "\n".join(lines)


def evaluate_plans(
    lake: LakePaths,
    config: Pass1Config,
    partition_id: str,
    *,
    plan_config: PlanConfig | None = None,
    indices: Sequence[int] | None = None,
    price: PriceQuote | None = None,
) -> PlanEvaluation:
    """Summarise the stored ER and plan records of ``partition_id`` over the slots of ``config``.

    Offline and deterministic: counts by reject reason, scenario (task type) and robot; the
    diagnostics (pick on the true target, wrong-object rate of ``cluttered_pick`` plans, place in
    the target region, the distribution of the pick's xy error, per status); the stored model
    calls and token usage (and USD when ``price`` is given); and one digest over the records
    (``(episode id, plan record sha256, ER record sha256)`` of every planned slot). Reads only the
    lake; never calls a reasoner.
    """
    cfg = load_plan_config() if plan_config is None else plan_config
    jobs = pass0_slots(config, indices)
    width, height = cfg.frame.resolution
    accepted = rejected = planned = frames_present = er_records = 0
    reasons: Counter[str] = Counter()
    scenarios: dict[str, dict[str, Any]] = {}
    robots: dict[str, dict[str, int]] = {}
    pick_hits: list[bool] = []
    wrong: list[bool] = []
    region: list[bool] = []
    err_all: list[float] = []
    err_accepted: list[float] = []
    n_ok = n_failed = 0
    tokens = {"input": 0, "output": 0, "thought": 0}
    lines: list[str] = []
    for job in jobs:
        task = str(job.params["task_type"])
        robot = str(job.params["robot_model"])
        row = scenarios.setdefault(
            task, {"accepted": 0, "rejected": 0, "unplanned": 0, "reasons": Counter()}
        )
        robot_row = robots.setdefault(robot, {"accepted": 0, "rejected": 0, "unplanned": 0})
        try:
            read_keyframes(er_frames_uri(lake, job.episode_id, cfg.frame.camera, width, height))
            frames_present += 1
        except (FileNotFoundError, KeyError, ValueError, OSError):
            pass
        er_rec = read_er_record(lake, job.episode_id, partition_id)
        if er_rec is not None:
            er_records += 1
            for item in er_rec.items:
                if item.status == "ok":
                    n_ok += 1
                else:
                    n_failed += 1
                if item.usage is not None:
                    tokens["input"] += item.usage.input_tokens
                    tokens["output"] += item.usage.output_tokens
                    tokens["thought"] += item.usage.thought_tokens
        plan = read_er_plan_record(lake, job.episode_id, partition_id)
        if plan is None:
            row["unplanned"] += 1
            robot_row["unplanned"] += 1
            continue
        planned += 1
        d = plan.diagnostics
        if plan.status == "accepted":
            accepted += 1
            row["accepted"] += 1
            robot_row["accepted"] += 1
        else:
            rejected += 1
            row["rejected"] += 1
            robot_row["rejected"] += 1
            reason = "none" if plan.reject_reason is None else plan.reject_reason.value
            reasons[reason] += 1
            row["reasons"][reason] += 1
        if d.pick_on_target is not None:
            pick_hits.append(d.pick_on_target)
            if task == "cluttered_pick":
                wrong.append(not d.pick_on_target)
        if d.place_in_target_region is not None:
            region.append(d.place_in_target_region)
        if d.pick_xy_error_m is not None:
            err_all.append(float(d.pick_xy_error_m))
            if plan.status == "accepted":
                err_accepted.append(float(d.pick_xy_error_m))
        er_sha = "-" if er_rec is None else er_rec.sha256()
        lines.append(f"{job.episode_id} {plan.sha256()} {er_sha}")
    cost: float | None = None
    if price is not None:
        cost = round(
            (
                tokens["input"] * price.input_usd_per_mtok
                + (tokens["output"] + tokens["thought"]) * price.output_usd_per_mtok
            )
            / 1e6,
            6,
        )
    body: dict[str, JsonValue] = {
        "schema": "er-plan-evaluation-v1",
        "partition_id": partition_id,
        "n_slots": len(jobs),
        "visit_order": cfg.selection.visit_order,
        "n_pass0_frames": frames_present,
        "n_er_records": er_records,
        "n_planned": planned,
        "n_accepted": accepted,
        "n_rejected": rejected,
        "n_unplanned": len(jobs) - planned,
        "rejected_by_reason": dict(sorted(reasons.items())),
        "by_scenario": {
            k: {
                "accepted": v["accepted"],
                "rejected": v["rejected"],
                "unplanned": v["unplanned"],
                "reasons": dict(sorted(v["reasons"].items())),
            }
            for k, v in sorted(scenarios.items())
        },
        "by_robot": {k: dict(v) for k, v in sorted(robots.items())},
        "diagnostics": {
            "pick_on_target": _rate(sum(pick_hits), len(pick_hits)),
            "wrong_object_cluttered": _rate(sum(wrong), len(wrong)),
            "place_in_target_region": _rate(sum(region), len(region)),
            "pick_xy_error_m_all": _distribution(err_all),
            "pick_xy_error_m_accepted": _distribution(err_accepted),
        },
        "er_items": {"ok": n_ok, "failed": n_failed},
        "usage_tokens": dict(tokens),
        "cost_usd": cost,
        "records_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
    }
    return PlanEvaluation(partition_id=partition_id, body=body)


# ======================================================================================== oracle
class SceneOracle:
    """The ER-mock oracle of the plan stage: answers with the TRUE target and place positions.

    ``MockEmbodiedReasoner(oracle, task="er_agent")``: for a request on the Pass 0 frame of a slot
    the trajectory is pick (the target's top centre), one transit point halfway to the place point
    (tasks with a place) and the place point (the support surface of the place target); for
    ``cluttered_pick`` the second step repeats the pick (a lift in place); the named point is the
    target's top centre. Positions are projected through the Pass 0 camera and rounded to the
    ``0..1000`` grid, so a lift of the answer returns the true positions within the grid
    resolution (a sub-millimetre to a few-millimetre error). The slot is found by the SHA-256 of
    the request's frame image among the slots of the corpus that have a Pass 0 frame (frames
    rendered lazily after construction are found on the next miss).
    """

    def __init__(
        self, lake: LakePaths, jobs: Sequence[EpisodeJob], plan_config: PlanConfig | None = None
    ) -> None:
        self.lake = lake
        self.jobs = tuple(jobs)
        self.plan_config = load_plan_config() if plan_config is None else plan_config
        self._index: dict[str, Pass0Frame] = {}
        self._scanned: set[str] = set()

    def _refresh(self) -> None:
        for job in self.jobs:
            if job.episode_id in self._scanned:
                continue
            frame = read_pass0_frame(self.lake, job, self.plan_config, slot_key=None)
            if frame is None:
                continue
            self._scanned.add(job.episode_id)
            sha = ERFrame(
                image=frame.rgb, t_sec=0.0, camera=frame.camera, label=self.plan_config.frame.tag
            ).image_sha256
            self._index[sha] = frame

    def _frame_of(self, request: ERRequest) -> Pass0Frame:
        if not request.frames:
            raise ValueError("a plan request carries its Pass 0 frame")
        sha = request.frames[0].image_sha256
        if sha not in self._index:
            self._refresh()
        if sha not in self._index:
            raise ValueError("the request frame is not the Pass 0 frame of any slot of the corpus")
        return self._index[sha]

    @staticmethod
    def _norm(frame: Pass0Frame, xyz: tuple[float, float, float]) -> tuple[int, int]:
        pixel = project_point(np.asarray(xyz, dtype=np.float64), frame.view)
        if pixel is None:
            raise ValueError("a true position does not project into the Pass 0 frame")
        y, x = pixel_to_normalized(
            min(max(pixel.u, 0.0), float(frame.width)),
            min(max(pixel.v, 0.0), float(frame.height)),
            frame.height,
            frame.width,
        )
        return min(max(round(y), 0), 1000), min(max(round(x), 0), 1000)

    def __call__(self, request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        frame = self._frame_of(request)
        facts = frame.facts
        target = facts.target
        top = _top_z_m("target", target.shape, target.size_m, float(target.pos_m[2]))
        pick_xyz = (float(target.pos_m[0]), float(target.pos_m[1]), top)
        py, px = self._norm(frame, pick_xyz)
        if schema is ERPointList:
            return ERPointList(items=(ERPoint(y=py, x=px, label=facts.target_shape),))
        if schema is not ERTrajectory:
            raise ValueError(
                f"the plan oracle answers ERTrajectory and ERPointList, not {schema!r}"
            )
        points = [(py, px, "move to the object and grasp")]
        place = facts.place
        if facts.task_type != "cluttered_pick" and place.xy_m is not None:
            z = float(place.height_m if place.height_m is not None else facts.table_top_z_m)
            mid = (
                0.5 * (pick_xyz[0] + place.xy_m[0]),
                0.5 * (pick_xyz[1] + place.xy_m[1]),
                float(facts.table_top_z_m),
            )
            points.append((*self._norm(frame, mid), "carry"))
            points.append((*self._norm(frame, (place.xy_m[0], place.xy_m[1], z)), "place"))
        else:
            points.append((py, px, "lift"))
        return ERTrajectory(
            steps=tuple(
                ERTrajectoryStep(step=i, y=y, x=x, action=action)
                for i, (y, x, action) in enumerate(points)
            )
        )
