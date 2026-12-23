"""Validated loader of ``configs/pipeline/er/gt.yaml`` (ER-Sim-Bench ground truth, ADR-0023 D-3).

L3 (``pipeline``): imports ``schemas`` and the standard / third-party libraries only. Every
threshold of the ground truth is data here, none is a constant in the code; unknown keys are
rejected so a typo cannot silently fall back to a default. The physics thresholds of the goal
predicates are NOT in this file: they are read from the simulator's own YAML files
(``configs/sim/controllers/<robot>.yaml`` and ``configs/sim/library/tasks.yaml``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas.er import EROutcome, ERProgress
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.segment import PhaseLabel

__all__ = [
    "DEFAULT_GT_CONFIG_PATH",
    "FamilyConfig",
    "GeometryConfig",
    "GtConfig",
    "OutcomeConfig",
    "ProgressConfig",
    "TaskConfig",
    "TemporalConfig",
    "load_gt_config",
]


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above _er/config.py")


DEFAULT_GT_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "er" / "gt.yaml"

_FAILURE_MODES: Final[frozenset[str]] = frozenset({"none", "slip", "drop", "collision", "timeout"})
_ENTITY_KINDS: Final[frozenset[str]] = frozenset(
    {
        "object",
        "distractor",
        "obstacle",
        "stack_base",
        "bin",
        "shelf_board",
        "table_top",
        "robot",
        "floor",
        "other",
    }
)


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FamilyConfig(_Frozen):
    """One label family: a name and the lower-case words that select it."""

    family: str = Field(min_length=1)
    words: tuple[str, ...] = Field(min_length=1)


class GeometryConfig(_Frozen):
    """Pixel thresholds (stated at the reference size) and entity-kind selections."""

    reference_width_px: int = Field(gt=0)
    reference_height_px: int = Field(gt=0)
    min_visible_px: int = Field(gt=0)
    hit_dilation_px: FiniteFloat = Field(ge=0.0)
    box_iou_threshold: FiniteFloat = Field(gt=0.0, le=1.0)
    trajectory_sample_px: FiniteFloat = Field(gt=0.0)
    label_families: tuple[FamilyConfig, ...] = Field(min_length=1)
    count_kinds: tuple[str, ...]
    box_truth_kinds: tuple[str, ...]
    trajectory_blocker_kinds: tuple[str, ...]

    @model_validator(mode="after")
    def _check(self) -> GeometryConfig:
        names = [f.family for f in self.label_families]
        if len(set(names)) != len(names):
            raise ValueError("label_families holds a duplicate family name")
        for field in ("count_kinds", "box_truth_kinds", "trajectory_blocker_kinds"):
            bad = [
                k for k in cast("tuple[str, ...]", getattr(self, field)) if k not in _ENTITY_KINDS
            ]
            if bad:
                raise ValueError(f"{field} names unknown entity kinds {bad}")
        return self


class TemporalConfig(_Frozen):
    camera: str = Field(min_length=1)
    hold_sec: FiniteFloat = Field(gt=0.0)
    max_time_gap_sec: FiniteFloat = Field(gt=0.0)
    time_atol_sec: FiniteFloat = Field(ge=0.0)
    window_atol_sec: FiniteFloat = Field(ge=0.0)
    max_unavailable_share: FiniteFloat = Field(ge=0.0, le=1.0)
    verify_config_hashes: bool
    failure_time_snap: bool


class TaskConfig(_Frozen):
    """Goal predicate kind and progress rule of one task type."""

    goal: Literal["place", "hold", "bin", "shelf", "stack", "push"]
    progress: Literal["phase", "push"]


class ProgressConfig(_Frozen):
    completed_bucket: ERProgress
    phase_buckets: Mapping[PhaseLabel, ERProgress]
    release_kept_bucket: ERProgress
    release_lost_bucket: ERProgress
    ambiguous_phases: tuple[PhaseLabel, ...]
    loss_events: tuple[PhysicsEventType, ...]
    push_buckets: int = Field(gt=0)

    @model_validator(mode="after")
    def _check(self) -> ProgressConfig:
        if self.push_buckets != len(list(ERProgress)):
            raise ValueError("push_buckets must equal the number of ERProgress buckets")
        covered = set(self.phase_buckets) | set(self.ambiguous_phases)
        covered.add(PhaseLabel.RELEASE)
        missing = [p for p in PhaseLabel if p not in covered]
        if missing:
            raise ValueError(f"progress table does not cover phases {[p.value for p in missing]}")
        return self


class OutcomeConfig(_Frozen):
    er_to_failure_modes: Mapping[EROutcome, tuple[str, ...]]

    @model_validator(mode="after")
    def _check(self) -> OutcomeConfig:
        missing = [o.value for o in EROutcome if o not in self.er_to_failure_modes]
        if missing:
            raise ValueError(f"er_to_failure_modes lacks {missing}")
        for outcome, modes in self.er_to_failure_modes.items():
            bad = [m for m in modes if m not in _FAILURE_MODES]
            if bad:
                raise ValueError(f"{outcome.value} maps to unknown failure modes {bad}")
        return self


class FailureTimeConfig(_Frozen):
    monitor_onsets: Mapping[str, tuple[str, ...]]
    detector_events: Mapping[str, tuple[PhysicsEventType, ...]]

    @model_validator(mode="after")
    def _check(self) -> FailureTimeConfig:
        for field in ("monitor_onsets", "detector_events"):
            bad = [
                m
                for m in cast("Mapping[str, object]", getattr(self, field))
                if m not in _FAILURE_MODES
            ]
            if bad:
                raise ValueError(f"{field} names unknown failure modes {bad}")
        return self


class GtConfig(_Frozen):
    """``configs/pipeline/er/gt.yaml`` (module docs)."""

    version: Literal[1]
    description: str = ""
    geometry: GeometryConfig
    temporal: TemporalConfig
    tasks: Mapping[str, TaskConfig]
    progress: ProgressConfig
    outcome: OutcomeConfig
    failure_time: FailureTimeConfig

    def task(self, task_type: str) -> TaskConfig:
        """The task entry; ``KeyError`` names the unknown task type."""
        try:
            return self.tasks[task_type]
        except KeyError:
            raise KeyError(f"gt.yaml has no task type {task_type!r}") from None


def load_gt_config(path: str | Path = DEFAULT_GT_CONFIG_PATH) -> GtConfig:
    """Parse and validate a ground-truth YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return GtConfig.model_validate(cast("Mapping[str, object]", raw))
