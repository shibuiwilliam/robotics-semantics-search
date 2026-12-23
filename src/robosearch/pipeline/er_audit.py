"""Annotation audit: ER as a second opinion on the physics labels (ADR-0023 D-10, workstream C1).

L3 (``pipeline``), task ``er_annotate``. Four parts, all driven by
``configs/pipeline/er/audit.yaml`` and ``configs/pipeline/er/gt.yaml`` (nothing numeric is a
constant here):

1. **Suspect-strata selection** (:func:`select_audit_episodes`): rendered episodes of one corpus in
   the strata S1, S5, S2, S3, S4 of D-10 (assigned in that order, each episode once, per-stratum
   caps) plus a random control; at most ``max_episodes`` (300). Every draw comes from ONE explicit
   ``np.random.default_rng(SeedSequence(7001, spawn_key=(5,)))`` (D-4 tag 5, invariant 9) consumed
   in a fixed order over episodes sorted by id, so the selection depends only on the candidate set
   and the config (never on input order or a global RNG).
2. **The combined temporal request** (:func:`build_temporal_request`): the ``kf2fps-v1`` labelled
   keyframes of the third-person camera (``tau_j = start + j / rate``, the nearest STORED frame,
   ties to the lowest index) plus a task sentence; ER answers with frame labels, which map to time
   only through the persisted ``frame_timestamps_sec`` of the frames that were sent (invariant 2).
3. **Disagreement rules** (:func:`judge_episode`): (a) the ER binary outcome contradicts
   ``task_success``; (b) the ER outcome maps (gt.yaml ``outcome``) to a mode that disagrees with
   ``failure_mode`` (``unclear`` is never a disagreement); (c) an ER ``failure_frame`` time and the
   DETECTOR's event time differ by more than ``max_time_gap_sec`` (gt.yaml, 1.5 s). When the
   detector has no consistent event but the monitor has an onset the episode is a **detector-gap
   candidate**: ER is compared with the monitor onset (rule ``c`` with ``reference: monitor``), the
   row lists both times and, with ``disagreement.list_gap_candidates``, is listed whenever ER names
   a failure frame (rule ``c_gap``).
4. **The runner and the writer** (:func:`run_audit`, :func:`evaluate_audit`,
   :func:`write_audit_outputs`): one ER request per selected episode, stored as one lake record per
   (episode, partition) through ``storage.er_store`` (atomic; its existence is the commit marker,
   so a killed run resumes without repeating a finished episode); the disagreement list is
   deterministic canonical JSON lines with digests (no timestamps, no absolute paths, no secrets).

Read-only on the lake except for the ER records: ``annotation.json``, ``ground_truth.json``, the
catalog and every label are only read (labels are never changed by ER, D-10). The audit never
imports ``search``, ``ltr`` or ``api``; model access is the injected :class:`EmbodiedReasoner` (any
tier; ``mock`` in tests); the API guard stays in the provider.

Shared partition (ADR-0023 D-10): the audit sends the bench request ``erb-temporal-v1`` under the
bench options, so records of the bench and of the audit live in one partition and a repeated episode
costs nothing. Until ``P7-A2`` creates the bench configuration, ``audit.yaml`` holds those values
(see its header).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, Self, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from robosearch.pipeline._er import (
    EpisodeFacts,
    FailureTimes,
    GroundTruthError,
    GroundTruthReader,
    GtConfig,
    facts_from_ground_truth,
    failure_mode_er_outcomes,
    load_gt_config,
    outcome_mode_agrees,
)
from robosearch.pipeline._er.requests import RequestError
from robosearch.pipeline._er.requests import kf2fps_indices as _shared_kf2fps_indices
from robosearch.pipeline.vlm_captioner import KeyframeMedia
from robosearch.providers.base import EmbodiedReasoner, ERFrame, ERRequest
from robosearch.providers.gemini_robotics import ERCallResult, error_class_of, run_must_stop
from robosearch.schemas.er import (
    ER_ANSWER_MODELS,
    ERErrorClass,
    ERFrameRef,
    EROutcome,
    ERPartition,
    ERRecord,
    ERRecordItem,
    ERTemporalAnswer,
    ERUsage,
    ThinkingLevel,
    canonical_json_bytes,
    er_options,
    er_schemas_sha256,
)
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.er_store import merge_items, read_er_record, write_er_record
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes, write_bytes

__all__ = [
    "AUDIT_TASK",
    "DEFAULT_AUDIT_CONFIG_PATH",
    "AuditCandidate",
    "AuditConfig",
    "AuditEpisodeFacts",
    "AuditEpisodeSource",
    "AuditError",
    "AuditEvaluation",
    "AuditOutputs",
    "AuditRequest",
    "AuditRunReport",
    "AuditSelection",
    "AuditSourceError",
    "CandidateScan",
    "EpisodeJudgement",
    "LakeAuditSource",
    "SelectedEpisode",
    "audit_partition",
    "build_temporal_request",
    "evaluate_audit",
    "judge_episode",
    "kf2fps_indices",
    "label_time_sec",
    "load_audit_config",
    "pending_episodes",
    "read_candidates",
    "run_audit",
    "select_audit_episodes",
    "write_audit_outputs",
]

AUDIT_TASK: Final[str] = "er_annotate"
"""The provider task of the audit (``configs/providers.yaml`` row and budget)."""

_FILE_SCHEMA_SELECTION: Final[str] = "er-audit-selection-v1"
_FILE_SCHEMA_SUMMARY: Final[str] = "er-audit-summary-v1"
_SELECTION_FILE: Final[str] = "selection.json"
_DISAGREEMENTS_FILE: Final[str] = "disagreements.jsonl"
_SUMMARY_FILE: Final[str] = "summary.json"
_REVISION: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{7,64}")
_TIME_TOL_SEC: Final[float] = 1e-9

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]


class AuditError(RuntimeError):
    """The audit cannot continue with the given inputs (messages carry ids, never paths)."""


class AuditSourceError(AuditError):
    """The facts of one episode cannot be read; ``reason`` is a stable code the caller counts."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above er_audit.py")


DEFAULT_AUDIT_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "er" / "audit.yaml"


# ====================================================================================== config
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StratumSpec(_Frozen):
    """One suspect stratum: every given field must hold (an empty field does not constrain)."""

    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    name: str = Field(min_length=1)
    cap: int = Field(gt=0)
    task_types: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()
    robot_models: tuple[str, ...] = ()
    target_shapes: tuple[str, ...] = ()
    task_success: bool | None = None
    requires_tokens: tuple[PhysicsEventType, ...] = ()
    lacks_consistent_token: bool = False


class ControlSpec(_Frozen):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,32}$")
    name: str = Field(min_length=1)
    size: int = Field(ge=0)
    min_size: int = Field(ge=0)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.min_size > self.size:
            raise ValueError("control.min_size must not exceed control.size")
        return self


class SelectionConfig(_Frozen):
    seed: int = Field(ge=0)
    tag: int = Field(ge=0)
    max_episodes: int = Field(gt=0)
    consistent_tokens: Mapping[str, tuple[PhysicsEventType, ...]]
    strata: tuple[StratumSpec, ...] = Field(min_length=1)
    control: ControlSpec

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = [s.id for s in self.strata] + [self.control.id]
        if len(set(ids)) != len(ids):
            raise ValueError("stratum ids (control included) must be unique")
        if self.control.min_size > self.max_episodes:
            raise ValueError("control.min_size must not exceed max_episodes")
        return self


class RequestConfig(_Frozen):
    prompt_id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    item_id: str
    camera: str = Field(min_length=1)
    keyframe_rule: str = Field(min_length=1)
    rate_hz: FiniteFloat = Field(gt=0.0)
    max_frames: int = Field(gt=0, le=100)
    thinking_level: ThinkingLevel
    max_output_tokens: int = Field(gt=0)
    system_instruction: str = Field(min_length=1)
    prompt_template: str = Field(min_length=1)
    task_sentences: Mapping[str, str]
    default_sentence: str = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not self.item_id.startswith(f"{self.prompt_id}/"):
            raise ValueError("item_id must be '<prompt_id>/<frame tag>'")
        if "{task_sentence}" not in self.prompt_template:
            raise ValueError("prompt_template must contain {task_sentence}")
        return self


class PartitionConfig(_Frozen):
    prompt_version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    thinking_level: ThinkingLevel
    keyframe_rule: str = Field(min_length=1)
    resolution: tuple[int, int]
    views: tuple[str, ...] = Field(min_length=1)
    tools: tuple[str, ...] = ()
    caps: Mapping[str, int]
    schema_models: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError("resolution must be (width, height) with positive sizes")
        unknown = [m for m in self.schema_models if m not in ER_ANSWER_MODELS]
        if unknown:
            raise ValueError(f"schema_models names unknown answer models {unknown}")
        if ERTemporalAnswer.__name__ not in self.schema_models:
            raise ValueError("schema_models must include ERTemporalAnswer")
        return self


class DisagreementConfig(_Frozen):
    list_gap_candidates: bool
    time_decimals: int = Field(ge=0, le=9)


class AuditConfig(_Frozen):
    """``configs/pipeline/er/audit.yaml`` (module docs)."""

    version: Literal[1]
    description: str = ""
    selection: SelectionConfig
    request: RequestConfig
    partition: PartitionConfig
    disagreement: DisagreementConfig

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        req, part = self.request, self.partition
        if part.caps.get(req.prompt_id) != req.max_output_tokens:
            raise ValueError("partition.caps must give the request's prompt id its output cap")
        if part.thinking_level != req.thinking_level:
            raise ValueError("partition.thinking_level must equal request.thinking_level")
        if part.keyframe_rule != req.keyframe_rule:
            raise ValueError("partition.keyframe_rule must equal request.keyframe_rule")
        if req.camera not in part.views:
            raise ValueError("request.camera must be one of partition.views")
        return self

    def digest(self) -> str:
        """sha256 of the canonical JSON of the parsed config (independent of YAML comments)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def load_audit_config(path: str | Path = DEFAULT_AUDIT_CONFIG_PATH) -> AuditConfig:
    """Parse and validate ``audit.yaml`` (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return AuditConfig.model_validate(cast("Mapping[str, object]", raw))


# ================================================================================== candidates
@dataclass(frozen=True, slots=True)
class AuditCandidate:
    """A rendered episode the strata can be decided on (catalog row, target shape, event tokens).

    ``scenario`` is the task type (the seven scenarios of Phase 6); ``event_tokens`` is the set of
    physics event tokens of every segment of the episode's ``annotation.json``.
    """

    episode_id: str
    run_id: str
    scenario: str
    task_type: str
    robot_model: str
    target_shape: str
    task_success: bool
    failure_mode: str
    event_tokens: frozenset[str]


@dataclass(frozen=True, slots=True)
class CandidateScan:
    """:func:`read_candidates` result: usable candidates and the reasons others were left out."""

    candidates: tuple[AuditCandidate, ...]
    skipped: tuple[tuple[str, str], ...]


def _read_ground_truth_facts(lake: LakePaths, episode_id: str) -> EpisodeFacts:
    """The labels of ``ground_truth.json`` (read-only); :class:`AuditSourceError` with the reason
    ``no_ground_truth`` or ``bad_ground_truth`` when they cannot be read."""
    try:
        raw: object = json.loads(read_bytes(str(lake.ground_truth(episode_id))))
    except FileNotFoundError:
        raise AuditSourceError("no_ground_truth") from None
    except ValueError:  # malformed JSON or bytes
        raise AuditSourceError("bad_ground_truth") from None
    if not isinstance(raw, dict):
        raise AuditSourceError("bad_ground_truth")
    try:
        return facts_from_ground_truth(cast("Mapping[str, object]", raw))
    except (ValueError, KeyError, TypeError):
        raise AuditSourceError("bad_ground_truth") from None


def read_candidates(
    lake: LakePaths, run_id: str, *, catalog: Catalog | None = None
) -> CandidateScan:
    """Rendered episodes of ``run_id`` with their target shape and annotation event tokens.

    Read-only. An episode without ``ground_truth.json`` or ``annotation.json`` is not a candidate
    (it is listed in ``skipped`` with ``no_ground_truth``, ``bad_ground_truth`` or
    ``no_annotation``). Candidates are sorted by episode id.
    """
    cat = Catalog(lake) if catalog is None else catalog
    store = AnnotationStore(lake)
    found: list[AuditCandidate] = []
    skipped: list[tuple[str, str]] = []
    for episode in cat.query_episodes(run_id=run_id, rendered=True):
        eid = episode.episode_id
        try:
            shape = _read_ground_truth_facts(lake, eid).target_shape
        except AuditSourceError as exc:
            skipped.append((eid, exc.reason))
            continue
        record = store.read(eid)
        if record is None:
            skipped.append((eid, "no_annotation"))
            continue
        tokens = frozenset(
            token for seg in record.segments for token in seg.event_sequence_tokens.split()
        )
        found.append(
            AuditCandidate(
                episode_id=eid,
                run_id=episode.run_id,
                scenario=episode.task_type,
                task_type=episode.task_type,
                robot_model=episode.robot_model,
                target_shape=shape,
                task_success=episode.task_success,
                failure_mode=episode.failure_mode.value,
                event_tokens=tokens,
            )
        )
    found.sort(key=lambda c: c.episode_id)
    return CandidateScan(tuple(found), tuple(sorted(skipped)))


# =================================================================================== selection
@dataclass(frozen=True, slots=True)
class SelectedEpisode:
    episode_id: str
    stratum: str


@dataclass(frozen=True, slots=True)
class AuditSelection:
    """The episodes to audit and how they were chosen.

    ``membership``: episodes matching each stratum predicate before disjointness (the measured
    D-10 numbers); ``assigned``: after disjointness, before caps; ``selected``: after caps and the
    ``max_episodes`` trim; ``trimmed``: removed by the ``max_episodes`` rule. ``episodes`` is sorted
    by episode id.
    """

    config_sha256: str
    seed: int
    tag: int
    max_episodes: int
    n_candidates: int
    membership: Mapping[str, int]
    assigned: Mapping[str, int]
    selected: Mapping[str, int]
    trimmed: Mapping[str, int]
    episodes: tuple[SelectedEpisode, ...]

    @property
    def episode_ids(self) -> tuple[str, ...]:
        return tuple(e.episode_id for e in self.episodes)

    def stratum_of(self) -> dict[str, str]:
        return {e.episode_id: e.stratum for e in self.episodes}

    def to_json(self) -> dict[str, JsonValue]:
        return {
            "schema": _FILE_SCHEMA_SELECTION,
            "config_sha256": self.config_sha256,
            "seed": self.seed,
            "tag": self.tag,
            "max_episodes": self.max_episodes,
            "n_candidates": self.n_candidates,
            "membership_before_disjointness": dict(sorted(self.membership.items())),
            "assigned": dict(sorted(self.assigned.items())),
            "selected": dict(sorted(self.selected.items())),
            "trimmed": dict(sorted(self.trimmed.items())),
            "n_selected": len(self.episodes),
            "episodes": [{"episode_id": e.episode_id, "stratum": e.stratum} for e in self.episodes],
        }


def _matches(c: AuditCandidate, s: StratumSpec, consistent: Mapping[str, frozenset[str]]) -> bool:
    if s.task_types and c.task_type not in s.task_types:
        return False
    if s.failure_modes and c.failure_mode not in s.failure_modes:
        return False
    if s.robot_models and c.robot_model not in s.robot_models:
        return False
    if s.target_shapes and c.target_shape not in s.target_shapes:
        return False
    if s.task_success is not None and c.task_success != s.task_success:
        return False
    if any(token.value not in c.event_tokens for token in s.requires_tokens):
        return False
    if s.lacks_consistent_token:
        wanted = consistent.get(c.failure_mode)
        # A failure mode with no listed token has no consistent token to lack: not suspect.
        if not wanted or not wanted.isdisjoint(c.event_tokens):
            return False
    return True


def select_audit_episodes(
    candidates: Iterable[AuditCandidate], config: AuditConfig | None = None
) -> AuditSelection:
    """The audit sample (module docs, part 1); pure and deterministic.

    Candidates are sorted by episode id first (duplicates are an :class:`AuditError`). Strata are
    assigned in config order, each episode once. A stratum above its cap keeps ``cap`` episodes
    chosen by one seeded draw. The control is the first ``size`` of one seeded permutation of the
    episodes in no stratum. When the total exceeds ``max_episodes`` the control is trimmed first
    (the tail of its permutation, never below ``min_size``), then the largest stratum (ties: the
    earlier in config order) loses one seeded-drawn episode at a time.
    """
    cfg = load_audit_config() if config is None else config
    sel = cfg.selection
    ordered = sorted(candidates, key=lambda c: c.episode_id)
    ids = [c.episode_id for c in ordered]
    if len(set(ids)) != len(ids):
        raise AuditError("duplicate episode ids among the candidates")
    consistent = {
        mode: frozenset(t.value for t in toks) for mode, toks in sel.consistent_tokens.items()
    }
    membership = {s.id: sum(_matches(c, s, consistent) for c in ordered) for s in sel.strata}
    taken: set[str] = set()
    assigned: dict[str, list[str]] = {}
    for s in sel.strata:
        members = [
            c.episode_id
            for c in ordered
            if c.episode_id not in taken and _matches(c, s, consistent)
        ]
        assigned[s.id] = members
        taken.update(members)
    pool = [c.episode_id for c in ordered if c.episode_id not in taken]

    rng = np.random.default_rng(np.random.SeedSequence(sel.seed, spawn_key=(sel.tag,)))
    chosen: dict[str, list[str]] = {}
    for s in sel.strata:
        members = assigned[s.id]
        if len(members) > s.cap:
            picks = np.sort(rng.choice(len(members), size=s.cap, replace=False))
            members = [members[int(i)] for i in picks]
        chosen[s.id] = list(members)
    control_n = min(sel.control.size, len(pool))
    permutation = [pool[int(i)] for i in rng.permutation(len(pool))]
    control = permutation[:control_n]

    trimmed: dict[str, int] = {s.id: 0 for s in sel.strata}
    trimmed[sel.control.id] = 0
    excess = sum(len(v) for v in chosen.values()) + len(control) - sel.max_episodes
    if excess > 0:
        cut = min(excess, max(0, len(control) - sel.control.min_size))
        if cut:
            control = control[: len(control) - cut]
            trimmed[sel.control.id] = cut
            excess -= cut
    while excess > 0:
        largest = max(sel.strata, key=lambda s: (len(chosen[s.id]), -sel.strata.index(s)))
        members = chosen[largest.id]
        if not members:
            break  # only the protected part of the control is left: cannot trim further
        del members[int(rng.integers(len(members)))]
        trimmed[largest.id] += 1
        excess -= 1

    episodes = [SelectedEpisode(e, s.id) for s in sel.strata for e in chosen[s.id]]
    episodes += [SelectedEpisode(e, sel.control.id) for e in control]
    episodes.sort(key=lambda e: e.episode_id)
    selected = {s.id: len(chosen[s.id]) for s in sel.strata}
    selected[sel.control.id] = len(control)
    assigned_counts = {s.id: len(assigned[s.id]) for s in sel.strata}
    assigned_counts[sel.control.id] = len(pool)
    return AuditSelection(
        config_sha256=cfg.digest(),
        seed=sel.seed,
        tag=sel.tag,
        max_episodes=sel.max_episodes,
        n_candidates=len(ordered),
        membership=membership,
        assigned=assigned_counts,
        selected=selected,
        trimmed=trimmed,
        episodes=tuple(episodes),
    )


# ================================================================================ the request
def kf2fps_indices(
    timestamps_sec: F64, rate_hz: float, *, max_frames: int = 100
) -> tuple[int, ...]:
    """Stored frame indices of the ``kf2fps-v1`` rule (ADR-0023 D-1).

    A thin translation of :func:`robosearch.pipeline._er.requests.kf2fps_indices`, the single
    implementation shared with the bench (one rule, one partition): the audit's error type is
    :class:`AuditError`, so a ``RequestError`` (empty, non-finite or non-increasing axis, bad rate,
    more than ``max_frames`` frames) is re-raised as ``AuditError`` with the same message.
    """
    try:
        return _shared_kf2fps_indices(timestamps_sec, rate_hz, max_frames=max_frames)
    except RequestError as exc:
        raise AuditError(str(exc)) from exc


@dataclass(frozen=True, slots=True, eq=False)
class AuditRequest:
    """The ER request of one episode with the frames it carries (label, stored index and time)."""

    request: ERRequest
    frames: tuple[ERFrameRef, ...]
    item_id: str

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(f.label for f in self.frames)


def _task_sentence(cfg: RequestConfig, task_type: str, target_shape: str) -> str:
    template = cfg.task_sentences.get(task_type, cfg.default_sentence)
    shape = target_shape.replace("_", " ").strip() or "object"
    return template.replace("{shape}", shape)


def build_temporal_request(
    episode_id: str,
    task_type: str,
    target_shape: str,
    timestamps_sec: F64,
    read_frames: Callable[[Sequence[int]], U8],
    config: AuditConfig,
) -> AuditRequest:
    """The combined temporal request (outcome, completion frame, failure frame) of one episode.

    Frames are the ``kf2fps-v1`` selection of ``timestamps_sec`` (the persisted
    ``frame_timestamps_sec`` of the camera); ``read_frames(indices)`` decodes them as
    ``(n, H, W, 3)`` uint8 RGB. A frame whose size differs from ``partition.resolution`` is an
    :class:`AuditError` (a stored frame is never resized, so the options hash stays true).
    """
    req = config.request
    indices = kf2fps_indices(timestamps_sec, req.rate_hz, max_frames=req.max_frames)
    images = np.asarray(read_frames(indices), dtype=np.uint8)
    if images.ndim != 4 or images.shape[0] != len(indices) or images.shape[3] != 3:
        raise AuditError(f"{episode_id}: frame reader returned an array of shape {images.shape}")
    width, height = int(images.shape[2]), int(images.shape[1])
    if (width, height) != config.partition.resolution:
        raise AuditError(
            f"{episode_id}: stored frames are {width}x{height}, the partition is "
            f"{config.partition.resolution[0]}x{config.partition.resolution[1]}"
        )
    stamps = np.asarray(timestamps_sec, dtype=np.float64)
    frames = tuple(
        ERFrame(
            image=images[j],
            t_sec=float(stamps[i]),
            camera=req.camera,
            label=f"F{j:02d}",
        )
        for j, i in enumerate(indices)
    )
    refs = tuple(
        ERFrameRef(label=f.label, frame_index=i, t_sec=f.t_sec)
        for f, i in zip(frames, indices, strict=True)
    )
    prompt = req.prompt_template.replace(
        "{task_sentence}", _task_sentence(req, task_type, target_shape)
    ).strip()
    request = ERRequest(
        prompt=prompt,
        frames=frames,
        max_output_tokens=req.max_output_tokens,
        system_instruction=req.system_instruction,
        thinking_level=req.thinking_level,
    )
    return AuditRequest(request=request, frames=refs, item_id=req.item_id)


def label_time_sec(frames: Sequence[ERFrameRef], label: str | None) -> float | None:
    """Stored time of the frame ``label`` among the frames that were SENT (``None`` for no label).

    Frame labels map to time only through the persisted ``frame_timestamps_sec`` of the frames of
    the request (invariant 2, ADR-0023 D-2). ``AuditError`` for a label that was not sent.
    """
    if label is None:
        return None
    for ref in frames:
        if ref.label == label:
            return float(ref.t_sec)
    raise AuditError(f"label {label!r} is not one of the {len(frames)} frames that were sent")


# =============================================================================== the partition
def audit_partition(
    info_provider: str, info_model: str, info_revision: str | None, config: AuditConfig
) -> ERPartition:
    """The partition of the audit records: the bench options under the audit provider identity.

    ``revision`` enters the slug only when it is a hex commit sha (a pinned local model; the mock's
    ``"mock"`` is not one).
    """
    part = config.partition
    options = er_options(
        thinking_level=part.thinking_level,
        caps=part.caps,
        keyframe_rule=part.keyframe_rule,
        resolution=part.resolution,
        views=part.views,
        tools=part.tools,
        schema_sha256=er_schemas_sha256(ER_ANSWER_MODELS[name] for name in part.schema_models),
    )
    revision = info_revision if info_revision and _REVISION.fullmatch(info_revision) else None
    return ERPartition.build(
        provider=info_provider,
        model=info_model,
        prompt_version=part.prompt_version,
        options=options,
        revision=revision,
    )


# ============================================================================ episode sources
@dataclass(frozen=True, slots=True)
class AuditEpisodeFacts:
    """What the rules need about one episode (labels and the physics failure times)."""

    episode_id: str
    scenario: str
    task_type: str
    robot_model: str
    target_shape: str
    task_success: bool
    failure_mode: str
    failure_times: FailureTimes


class AuditEpisodeSource(Protocol):
    """Read-only access to the labels and the failure times of an episode."""

    def facts(self, episode_id: str) -> AuditEpisodeFacts:
        """Raises :class:`AuditSourceError` (a stable ``reason``) when they cannot be read."""
        ...


class _FailureTimesReader(Protocol):
    def failure_times(self) -> FailureTimes: ...

    def close(self) -> None: ...


ReaderOpener = Callable[[str], _FailureTimesReader]


class LakeAuditSource:
    """:class:`AuditEpisodeSource` over a lake (read-only; nothing is rendered or written).

    Labels come from ``ground_truth.json``; for a failed episode the failure times come from a
    ground-truth reader (monitor onset from the stored metrics, detector event time recomputed by
    the same detector call as ``annotate_episode``). A successful episode has no failure time and
    needs no reader.
    """

    def __init__(
        self,
        lake: LakePaths,
        *,
        gt_config: GtConfig | None = None,
        open_reader: ReaderOpener | None = None,
    ) -> None:
        self._lake = lake
        self._gt = load_gt_config() if gt_config is None else gt_config
        self._open: ReaderOpener = (
            open_reader
            if open_reader is not None
            else lambda ep: GroundTruthReader.open(self._lake, ep, config=self._gt)
        )

    def facts(self, episode_id: str) -> AuditEpisodeFacts:
        facts = _read_ground_truth_facts(self._lake, episode_id)
        if facts.task_success:
            times = FailureTimes(
                failure_mode=facts.failure_mode,
                monitor_sec=None,
                monitor_key=None,
                detector_sec=None,
                detector_token=None,
                detector_gap_candidate=False,
            )
        else:
            try:
                reader = self._open(episode_id)
            except GroundTruthError as exc:
                raise AuditSourceError(str(getattr(exc, "reason", "ground_truth_error"))) from None
            except (FileNotFoundError, KeyError):
                raise AuditSourceError("episode_data_missing") from None
            try:
                times = reader.failure_times()
            finally:
                reader.close()
        return AuditEpisodeFacts(
            episode_id=episode_id,
            scenario=facts.task_type,
            task_type=facts.task_type,
            robot_model=facts.robot_model,
            target_shape=facts.target_shape,
            task_success=facts.task_success,
            failure_mode=facts.failure_mode,
            failure_times=times,
        )


# ================================================================================= the runner
@dataclass(frozen=True, slots=True)
class AuditRunReport:
    """What :func:`run_audit` did (counts and skip reasons only; no timestamps, no paths)."""

    partition_id: str
    n_selected: int
    n_already_done: int
    n_called: int
    n_ok: int
    n_failed: int
    skipped: tuple[tuple[str, str], ...]


def pending_episodes(
    lake: LakePaths,
    selection: AuditSelection,
    partition_id: str,
    *,
    retry_failed: bool = False,
    config: AuditConfig | None = None,
) -> tuple[str, ...]:
    """Selected episodes that still need a request, in episode-id order (also the dry-run count).

    The audit and the bench share a partition and one record file per episode (the bench's
    ``#r2/#r3`` repeats live next to the audit item), so an episode is finished only when its
    record holds the audit item ``cfg.request.item_id`` (``erb-temporal-v1/all``): an ``ok`` item,
    or a failed one unless ``retry_failed`` asks for it again. A record holding only other items
    leaves the episode pending. A record of another partition under this name is an
    ``ERStoreError`` (partitions never mix, invariant 15).
    """
    cfg = load_audit_config() if config is None else config
    pending: list[str] = []
    for eid in selection.episode_ids:
        record = read_er_record(lake, eid, partition_id)
        item = (
            None
            if record is None
            else next((i for i in record.items if i.item_id == cfg.request.item_id), None)
        )
        if item is None or (retry_failed and item.status == "failed"):
            pending.append(eid)
    return tuple(pending)


@dataclass(frozen=True, slots=True)
class _Answered:
    value: ERTemporalAnswer
    request_sha256: str
    response_text: str
    usage: ERUsage | None
    served_model_version: str | None


def _logical_request_sha256(request: ERRequest, schema: type[BaseModel]) -> str:
    """Fallback request identity for a reasoner without a cache key (mock): sha256 of the text,
    the frames' image hashes and the generation settings."""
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


def _request_key(reasoner: EmbodiedReasoner, request: ERRequest) -> str:
    """The guard's cache key when the reasoner has one, else :func:`_logical_request_sha256`."""
    key_fn = getattr(reasoner, "cache_key", None)
    if callable(key_fn):
        return str(key_fn(request, ERTemporalAnswer))
    return _logical_request_sha256(request, ERTemporalAnswer)


def _ask(
    reasoner: EmbodiedReasoner, request: ERRequest, *, max_retries: int, timeout_sec: float | None
) -> _Answered:
    detailed = getattr(reasoner, "reason_json_detailed", None)
    if callable(detailed):
        result = detailed(
            request, ERTemporalAnswer, max_retries=max_retries, timeout_sec=timeout_sec
        )
        if not isinstance(result, ERCallResult):
            raise AuditError("reason_json_detailed returned an unexpected result type")
        call = cast("ERCallResult[ERTemporalAnswer]", result)
        return _Answered(
            value=call.value,
            request_sha256=call.request_sha256,
            response_text=call.response_text,
            usage=ERUsage(
                input_tokens=call.input_tokens,
                output_tokens=call.output_tokens,
                thought_tokens=call.thought_tokens,
            ),
            served_model_version=call.served_model_version,
        )
    plain = reasoner.reason_json(
        request, ERTemporalAnswer, max_retries=max_retries, timeout_sec=timeout_sec
    )
    usage = (
        None
        if plain.usage is None
        else ERUsage(input_tokens=plain.usage.input_tokens, output_tokens=plain.usage.output_tokens)
    )
    text = canonical_json_bytes(plain.value.model_dump(mode="json")).decode("utf-8")
    return _Answered(plain.value, _request_key(reasoner, request), text, usage, None)


def _check_labels(answer: ERTemporalAnswer, labels: Sequence[str]) -> bool:
    sent = set(labels)
    return all(
        label is None or label in sent for label in (answer.completion_frame, answer.failure_frame)
    )


def run_audit(
    lake: LakePaths,
    reasoner: EmbodiedReasoner,
    selection: AuditSelection,
    source: AuditEpisodeSource,
    media: KeyframeMedia,
    config: AuditConfig | None = None,
    *,
    retry_failed: bool = False,
    max_retries: int = 2,
    timeout_sec: float | None = None,
) -> AuditRunReport:
    """Ask ER the combined temporal question for every pending selected episode.

    One request per episode, stored as the lake record of ``audit_partition(...)`` (atomic; the
    file is the commit marker, so a killed run resumes at the first episode without a record and
    a finished episode is never asked twice). ``reasoner`` is any tier of the ``er_annotate``
    task (a different task raises ``ValueError``: it would spend another task's budget). A failed
    item (invalid output, an answer naming a label that was not sent, rate limit after the last
    attempt, ...) is recorded as a failed item and the run continues; a run-stopping error
    (authentication, budget, policy, unknown exception) propagates and leaves the episode without a
    record. An episode without a rendered camera or with frames of another size is skipped (reason
    in the report, nothing written). Labels and annotation files are never written.
    """
    cfg = load_audit_config() if config is None else config
    info = reasoner.info
    if info.task != AUDIT_TASK:
        raise ValueError(f"the audit needs a reasoner of task {AUDIT_TASK!r}, got {info.task!r}")
    partition = audit_partition(info.provider, info.model, info.revision, cfg)
    pending = pending_episodes(
        lake, selection, partition.partition_id, retry_failed=retry_failed, config=cfg
    )
    done_before = len(selection.episodes) - len(pending)
    skipped: list[tuple[str, str]] = []
    n_called = n_ok = n_failed = 0
    for eid in pending:
        try:
            facts = source.facts(eid)
        except AuditSourceError as exc:
            skipped.append((eid, f"source:{exc.reason}"))
            continue
        stream = media.open_stream(eid, cfg.request.camera)
        if stream is None:
            skipped.append((eid, "no_rendered_frames"))
            continue
        try:
            built = build_temporal_request(
                eid,
                facts.task_type,
                facts.target_shape,
                np.asarray(stream.timestamps_sec, dtype=np.float64),
                stream.read_frames,
                cfg,
            )
        except AuditError as exc:
            skipped.append((eid, f"request:{type(exc).__name__}"))
            continue
        item = _ask_item(reasoner, built, max_retries=max_retries, timeout_sec=timeout_sec)
        n_called += 1
        n_ok += item.status == "ok"
        n_failed += item.status == "failed"
        record = ERRecord(episode_id=eid, partition=partition, items=(item,))
        old = read_er_record(lake, eid, partition.partition_id)
        if old is not None:
            record = merge_items(old, record)
        write_er_record(lake, record, partition_id=partition.partition_id, episode_id=eid)
    return AuditRunReport(
        partition_id=partition.partition_id,
        n_selected=len(selection.episodes),
        n_already_done=done_before,
        n_called=n_called,
        n_ok=n_ok,
        n_failed=n_failed,
        skipped=tuple(skipped),
    )


def _ask_item(
    reasoner: EmbodiedReasoner,
    built: AuditRequest,
    *,
    max_retries: int,
    timeout_sec: float | None,
) -> ERRecordItem:
    try:
        answered = _ask(reasoner, built.request, max_retries=max_retries, timeout_sec=timeout_sec)
    except Exception as exc:
        error_class = error_class_of(exc)
        if error_class is None or run_must_stop(exc):
            raise
        return ERRecordItem.failed(
            item_id=built.item_id,
            error_class=error_class,
            request_sha256=_request_key(reasoner, built.request),
            frames=built.frames,
        )
    if not _check_labels(answered.value, built.labels):
        return ERRecordItem.failed(
            item_id=built.item_id,
            error_class=ERErrorClass.invalid_output,
            request_sha256=answered.request_sha256,
            frames=built.frames,
            response_text=answered.response_text,
            usage=answered.usage,
            served_model_version=answered.served_model_version,
        )
    return ERRecordItem.ok(
        item_id=built.item_id,
        request_sha256=answered.request_sha256,
        response_text=answered.response_text,
        parsed=answered.value,
        frames=built.frames,
        usage=answered.usage,
        served_model_version=answered.served_model_version,
    )


# ============================================================================= the rules
@dataclass(frozen=True, slots=True)
class EpisodeJudgement:
    """The verdict of the rules on one episode.

    ``rules`` is a sorted subset of ``a``, ``b``, ``c``, ``c_gap``; the episode is listed iff it is
    not empty. ``row`` is the JSON row of ``disagreements.jsonl``.
    """

    episode_id: str
    stratum: str
    rules: tuple[str, ...]
    unclear: bool
    gap_candidate: bool
    row: Mapping[str, JsonValue]

    @property
    def listed(self) -> bool:
        return bool(self.rules)


def _rounded(value: float | None, decimals: int) -> float | None:
    return None if value is None else round(float(value), decimals)


def judge_episode(
    facts: AuditEpisodeFacts,
    answer: ERTemporalAnswer,
    frames: Sequence[ERFrameRef],
    *,
    stratum: str,
    partition_id: str,
    gt: GtConfig,
    cfg: DisagreementConfig,
) -> EpisodeJudgement:
    """Apply the disagreement rules (module docs, part 3) to one ER answer.

    ``frames`` are the frames that were sent (their persisted times map the answer's labels).
    ``unclear`` is never a disagreement (rules a and b are not evaluated for it; counted by the
    caller). Rule b is skipped for a failure mode that no ER outcome corresponds to (for example
    ``divergence``). ``AuditError`` for a label that was not sent.
    """
    outcome = answer.outcome
    unclear = outcome is EROutcome.unclear
    times = facts.failure_times
    er_failure_sec = label_time_sec(frames, answer.failure_frame)
    er_completion_sec = label_time_sec(frames, answer.completion_frame)
    rules: set[str] = set()
    if not unclear and (outcome is EROutcome.success) != facts.task_success:
        rules.add("a")
    if (
        not unclear
        and failure_mode_er_outcomes(facts.failure_mode, gt.outcome)
        and outcome_mode_agrees(outcome, facts.failure_mode, gt.outcome) is False
    ):
        rules.add("b")
    reference: str | None = None
    reference_sec: float | None = None
    if times.detector_sec is not None:
        reference, reference_sec = "detector", times.detector_sec
    elif times.monitor_sec is not None:
        reference, reference_sec = "monitor", times.monitor_sec
    gap_sec = (
        None
        if er_failure_sec is None or reference_sec is None
        else abs(er_failure_sec - reference_sec)
    )
    if gap_sec is not None and gap_sec > gt.temporal.max_time_gap_sec:
        rules.add("c")
    if cfg.list_gap_candidates and times.detector_gap_candidate and er_failure_sec is not None:
        rules.add("c_gap")
    d = cfg.time_decimals
    row: dict[str, JsonValue] = {
        "episode_id": facts.episode_id,
        "stratum": stratum,
        "partition_id": partition_id,
        "scenario": facts.scenario,
        "task_type": facts.task_type,
        "robot_model": facts.robot_model,
        "target_shape": facts.target_shape,
        "task_success": facts.task_success,
        "failure_mode": facts.failure_mode,
        "er_outcome": outcome.value,
        "er_completion_frame": answer.completion_frame,
        "er_completion_time_sec": _rounded(er_completion_sec, d),
        "er_failure_frame": answer.failure_frame,
        "er_failure_time_sec": _rounded(er_failure_sec, d),
        "detector_event": None if times.detector_token is None else times.detector_token.value,
        "detector_time_sec": _rounded(times.detector_sec, d),
        "monitor_key": times.monitor_key,
        "monitor_time_sec": _rounded(times.monitor_sec, d),
        "reference": reference,
        "time_gap_sec": _rounded(gap_sec, d),
        "max_time_gap_sec": gt.temporal.max_time_gap_sec,
        "detector_gap_candidate": times.detector_gap_candidate,
        "rules": [*sorted(rules)],
    }
    return EpisodeJudgement(
        episode_id=facts.episode_id,
        stratum=stratum,
        rules=tuple(sorted(rules)),
        unclear=unclear,
        gap_candidate=times.detector_gap_candidate,
        row=row,
    )


# =========================================================================== the evaluation
@dataclass(frozen=True, slots=True)
class AuditEvaluation:
    """Verdicts of every evaluable selected episode plus the ones that could not be judged."""

    partition_id: str
    max_time_gap_sec: float
    judgements: tuple[EpisodeJudgement, ...]
    unevaluated: tuple[tuple[str, str], ...]
    strata: Mapping[str, str]

    @property
    def disagreements(self) -> tuple[EpisodeJudgement, ...]:
        return tuple(j for j in self.judgements if j.listed)


def evaluate_audit(
    lake: LakePaths,
    selection: AuditSelection,
    source: AuditEpisodeSource,
    partition_id: str,
    config: AuditConfig | None = None,
    gt_config: GtConfig | None = None,
) -> AuditEvaluation:
    """Apply the rules to the stored records of ONE partition (offline: no model, no API).

    Reads the ER records of ``partition_id`` and the labels and failure times through ``source``;
    nothing is written. An episode with no record, no ok item, or whose labels cannot be read is
    listed in ``unevaluated`` with a reason (never silently dropped).
    """
    cfg = load_audit_config() if config is None else config
    gt = load_gt_config() if gt_config is None else gt_config
    strata = selection.stratum_of()
    judgements: list[EpisodeJudgement] = []
    unevaluated: list[tuple[str, str]] = []
    for eid in selection.episode_ids:
        record = read_er_record(lake, eid, partition_id)
        if record is None:
            unevaluated.append((eid, "no_record"))
            continue
        item = next((i for i in record.items if i.item_id == cfg.request.item_id), None)
        if item is None:
            unevaluated.append((eid, "no_item"))
            continue
        if item.status != "ok":
            cls = "unknown" if item.error_class is None else item.error_class.value
            unevaluated.append((eid, f"failed_item:{cls}"))
            continue
        try:
            facts = source.facts(eid)
            answer = ERTemporalAnswer.model_validate(item.answer)
            judgements.append(
                judge_episode(
                    facts,
                    answer,
                    item.frames,
                    stratum=strata[eid],
                    partition_id=partition_id,
                    gt=gt,
                    cfg=cfg.disagreement,
                )
            )
        except AuditSourceError as exc:
            unevaluated.append((eid, f"source:{exc.reason}"))
        except AuditError:
            unevaluated.append((eid, "unknown_label"))
    return AuditEvaluation(
        partition_id=partition_id,
        max_time_gap_sec=gt.temporal.max_time_gap_sec,
        judgements=tuple(judgements),
        unevaluated=tuple(unevaluated),
        strata=strata,
    )


# ============================================================================== the writer
@dataclass(frozen=True, slots=True)
class AuditOutputs:
    """Digests of the files :func:`write_audit_outputs` wrote (sha256 of their exact bytes)."""

    n_disagreements: int
    selection_sha256: str
    disagreements_sha256: str
    summary_sha256: str


_DIRTY: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^(/|~/|\\\\|[A-Za-z]:[\\/])"),
    re.compile(r"://"),
    re.compile(r"(?i)\b(bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|AIza[0-9A-Za-z_-]{20,})"),
)


def _strings(value: object) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in cast("Mapping[object, object]", value).items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for item in cast("Sequence[object]", value):
            yield from _strings(item)


def _assert_clean(name: str, value: object) -> None:
    """Refuse output that holds an absolute path, a URI or a secret (invariant 14)."""
    for text in _strings(value):
        if any(p.search(text) is not None for p in _DIRTY):
            raise AuditError(f"{name} would hold an absolute path, a URI or a secret")


def _target_uri(out_dir: Path | str, name: str) -> str:
    base = (
        out_dir
        if isinstance(out_dir, str) and "://" in out_dir
        else uri_from_local_path(Path(out_dir))
    )
    return f"{base.rstrip('/')}/{name}"


def _put(out_dir: Path | str, name: str, data: bytes) -> str:
    write_bytes(_target_uri(out_dir, name), data)
    return hashlib.sha256(data).hexdigest()


def write_audit_outputs(
    out_dir: Path | str,
    selection: AuditSelection,
    evaluation: AuditEvaluation,
    config: AuditConfig | None = None,
) -> AuditOutputs:
    """Write ``selection.json``, ``disagreements.jsonl`` and ``summary.json`` into ``out_dir``.

    Canonical bytes (sorted keys, compact separators, no NaN, one trailing newline per file or
    line); rows sorted by episode id; no timestamps, no absolute paths, no secrets, so the same
    inputs give byte-identical files. ``summary.json`` carries the sha256 of the other two files
    and the digest of the config. Each file is published atomically. The lake is not touched.
    """
    cfg = load_audit_config() if config is None else config
    rows = [dict(j.row) for j in sorted(evaluation.disagreements, key=lambda j: j.episode_id)]
    selection_doc = selection.to_json()
    _assert_clean(_SELECTION_FILE, selection_doc)
    _assert_clean(_DISAGREEMENTS_FILE, rows)
    lines = b"".join(canonical_json_bytes(r) + b"\n" for r in rows)
    sel_sha = _put(out_dir, _SELECTION_FILE, canonical_json_bytes(selection_doc) + b"\n")
    dis_sha = _put(out_dir, _DISAGREEMENTS_FILE, lines)

    per_rule = Counter(rule for j in evaluation.judgements for rule in j.rules)
    reasons = Counter(reason for _, reason in evaluation.unevaluated)
    per_stratum: dict[str, JsonValue] = {}
    for sid, n_selected in sorted(selection.selected.items()):
        judged = [j for j in evaluation.judgements if j.stratum == sid]
        per_stratum[sid] = {
            "selected": n_selected,
            "evaluated": len(judged),
            "disagreements": sum(j.listed for j in judged),
            "unclear": sum(j.unclear for j in judged),
            "detector_gap_candidates": sum(j.gap_candidate for j in judged),
        }
    summary: dict[str, JsonValue] = {
        "schema": _FILE_SCHEMA_SUMMARY,
        "partition_id": evaluation.partition_id,
        "config_sha256": cfg.digest(),
        "max_time_gap_sec": evaluation.max_time_gap_sec,
        "n_selected": len(selection.episodes),
        "n_evaluated": len(evaluation.judgements),
        "n_unevaluated": len(evaluation.unevaluated),
        "n_disagreements": len(rows),
        "n_unclear": sum(j.unclear for j in evaluation.judgements),
        "n_detector_gap_candidates": sum(j.gap_candidate for j in evaluation.judgements),
        "by_rule": {k: per_rule[k] for k in sorted(per_rule)},
        "by_stratum": per_stratum,
        "unevaluated_by_reason": {k: reasons[k] for k in sorted(reasons)},
        "unevaluated": [{"episode_id": e, "reason": r} for e, r in evaluation.unevaluated],
        "selection_sha256": sel_sha,
        "disagreements_sha256": dis_sha,
    }
    _assert_clean(_SUMMARY_FILE, summary)
    sum_sha = _put(out_dir, _SUMMARY_FILE, canonical_json_bytes(summary) + b"\n")
    return AuditOutputs(
        n_disagreements=len(rows),
        selection_sha256=sel_sha,
        disagreements_sha256=dis_sha,
        summary_sha256=sum_sha,
    )
