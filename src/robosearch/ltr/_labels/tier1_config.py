"""Typed, validated loader of ``configs/ltr/labels.yaml`` (Tier 1 label generator settings).

L5 (``ltr``). Everything tunable about the Tier 1 labeler lives in that file: split policy, query
counts and mix, rule thresholds, leakage-check settings. :func:`config_sha256` hashes the parsed
configuration and is recorded in every qrels manifest, so a qrels version is a pure function of
``(GENERATOR_VERSION, corpus fingerprint, seed, config)``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    field_validator,
    model_validator,
)

from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.ltr import RankingProfile

__all__ = [
    "GENERATOR_VERSION",
    "LabelConfigError",
    "Tier1Config",
    "config_sha256",
    "default_labels_config_path",
    "load_tier1_config",
]

GENERATOR_VERSION: Final[int] = 2
"""Bump when a label rule, the query generator or the qrels layout changes in a way the YAML
configuration cannot express (old qrels files stay readable but are no longer reproducible).

History: 1 = first version; 2 = task phrase pools of the query texts cover the bench corpora's
second task type (``lift_and_hold_with_disturbance``)."""

LABELS_FILE: Final[str] = "labels.yaml"

Prob = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]


class LabelConfigError(ValueError):
    """``labels.yaml`` is missing, unparsable or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SplitsConfig(_Frozen):
    n_folds: int = Field(ge=3, le=64)
    seed: int = Field(ge=0)


class SceneQueryConfig(_Frozen):
    p_robot: Prob
    p_task: Prob
    p_shape: Prob
    p_phase: Prob
    p_events: Prob
    max_event_tokens: int = Field(ge=1, le=6)
    p_param_words: Prob
    heavy_mass_kg: PosFloat
    light_mass_kg: PosFloat
    slippery_friction: PosFloat
    grippy_friction: PosFloat


class WaveformMutationConfig(_Frozen):
    time_warp_range: tuple[PosFloat, PosFloat]
    noise_rel_range: tuple[Annotated[FiniteFloat, Field(ge=0.0)], FiniteFloat]
    amp_scale_range: tuple[PosFloat, PosFloat]

    @model_validator(mode="after")
    def _ordered(self) -> WaveformMutationConfig:
        for name in ("time_warp_range", "noise_rel_range", "amp_scale_range"):
            lo, hi = getattr(self, name)
            if lo > hi:
                raise ValueError(f"{name} must be (low, high) with low <= high")
        return self


class AnomalyQueryConfig(_Frozen):
    kind_weights: dict[
        Literal["event", "waveform", "event_waveform"], Annotated[FiniteFloat, Field(ge=0.0)]
    ]
    max_signature_len: int = Field(ge=1, le=16)
    phrase_len_range: tuple[int, int]
    max_gap_choices: tuple[int, ...] = Field(min_length=1)
    waveform: WaveformMutationConfig

    @model_validator(mode="after")
    def _check(self) -> AnomalyQueryConfig:
        if set(self.kind_weights) != {"event", "waveform", "event_waveform"}:
            raise ValueError("kind_weights needs exactly event, waveform, event_waveform")
        if sum(self.kind_weights.values()) <= 0:
            raise ValueError("kind_weights must not all be zero")
        lo, hi = self.phrase_len_range
        if not 1 <= lo <= hi:
            raise ValueError("phrase_len_range must be (low, high) with 1 <= low <= high")
        if any(g < 0 for g in self.max_gap_choices):
            raise ValueError("max_gap_choices must be >= 0")
        return self


class MiningQueryConfig(_Frozen):
    p_robot: Prob
    p_task: Prob
    p_shape: Prob


class SimQueryConfig(_Frozen):
    p_mass: Prob
    p_friction: Prob
    p_ctrl_mode: Prob
    mass_sigma_log: Annotated[FiniteFloat, Field(ge=0.0)]
    friction_sigma: Annotated[FiniteFloat, Field(ge=0.0)]
    mass_bounds_kg: tuple[PosFloat, PosFloat]
    friction_bounds: tuple[Annotated[FiniteFloat, Field(ge=0.0)], PosFloat]
    p_robot_filter: Prob
    p_text: Prob

    @model_validator(mode="after")
    def _bounds(self) -> SimQueryConfig:
        if self.mass_bounds_kg[0] >= self.mass_bounds_kg[1]:
            raise ValueError("mass_bounds_kg must be (low, high) with low < high")
        if self.friction_bounds[0] >= self.friction_bounds[1]:
            raise ValueError("friction_bounds must be (low, high) with low < high")
        return self


class QueriesConfig(_Frozen):
    per_profile: dict[RankingProfile, int]
    p_ja: Prob
    scene_discovery: SceneQueryConfig
    sensor_anomaly_debug: AnomalyQueryConfig
    training_data_mining: MiningQueryConfig
    sim_config_match: SimQueryConfig

    @field_validator("per_profile")
    @classmethod
    def _all_profiles(cls, v: dict[RankingProfile, int]) -> dict[RankingProfile, int]:
        if set(v) != set(RankingProfile):
            raise ValueError("per_profile must list every ranking profile")
        if any(n < 0 for n in v.values()):
            raise ValueError("per_profile counts must be >= 0")
        return v


class AnomalyRuleConfig(_Frozen):
    grade2_min_sim: Prob
    grade3_min_sim: Prob

    @model_validator(mode="after")
    def _ordered(self) -> AnomalyRuleConfig:
        if not 0.0 < self.grade2_min_sim < self.grade3_min_sim < 1.0:
            raise ValueError("need 0 < grade2_min_sim < grade3_min_sim < 1")
        return self


class MiningRuleConfig(_Frozen):
    corrupt_stability_below: Prob
    clean_stability_at_least: Prob
    core_phases: tuple[str, ...]
    contact_phases: tuple[str, ...]

    @model_validator(mode="after")
    def _check(self) -> MiningRuleConfig:
        if self.corrupt_stability_below > self.clean_stability_at_least:
            raise ValueError("corrupt_stability_below must be <= clean_stability_at_least")
        if set(self.core_phases) & set(self.contact_phases):
            raise ValueError("core_phases and contact_phases must be disjoint")
        return self


class SimRuleConfig(_Frozen):
    mass_log_range: PosFloat
    friction_range: PosFloat
    band4: PosFloat
    band3: PosFloat
    band2: PosFloat
    band1: PosFloat

    @model_validator(mode="after")
    def _ordered(self) -> SimRuleConfig:
        if not self.band4 < self.band3 < self.band2 < self.band1:
            raise ValueError("need band4 < band3 < band2 < band1")
        return self


class RulesConfig(_Frozen):
    sensor_anomaly_debug: AnomalyRuleConfig
    training_data_mining: MiningRuleConfig
    sim_config_match: SimRuleConfig


class LeakageConfig(_Frozen):
    near_rule_abs_rho: Prob
    max_pairs_per_profile: int = Field(ge=10)


class Tier1Config(_Frozen):
    version: Literal[1]
    anomaly_tokens: tuple[str, ...] = Field(min_length=1)
    splits: SplitsConfig
    exclude_seed_episode: bool
    pool_scope: Literal["split", "corpus"]
    phase_min_overlap_frac: Prob
    queries: QueriesConfig
    rules: RulesConfig
    leakage: LeakageConfig

    @field_validator("anomaly_tokens")
    @classmethod
    def _tokens_valid(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        valid = {e.value for e in PhysicsEventType}
        bad = [t for t in v if t not in valid]
        if bad:
            raise ValueError(f"unknown event tokens: {bad}")
        if len(set(v)) != len(v):
            raise ValueError("anomaly_tokens must be unique")
        return v


def default_labels_config_path() -> Path:
    """``configs/ltr/labels.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / LABELS_FILE
        if candidate.is_file():
            return candidate
    raise LabelConfigError(f"configs/ltr/{LABELS_FILE} not found above {__file__}")


def load_tier1_config(path: Path | str | None = None) -> Tier1Config:
    """Parse and validate the label configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_labels_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise LabelConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return Tier1Config.model_validate(raw)
    except ValidationError as exc:
        raise LabelConfigError(f"{target.name} is invalid: {exc}") from exc


def config_sha256(cfg: Tier1Config) -> str:
    """sha256 of the canonical JSON of the parsed configuration."""
    payload = json.dumps(
        cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
