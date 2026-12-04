"""Typed, validated loader of ``configs/ltr/trainer.yaml`` (LightGBM LambdaMART tunables).

Nothing about training is hardcoded in code: objective, gains, thresholds, seeds, budgets and
hyper-parameters all come from here, and ``config_sha256`` (over the canonical JSON of the whole
config) is recorded in every model sidecar and MLflow run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any, Final, Literal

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

from robosearch.schemas.ltr import RankingProfile, feature_names

__all__ = [
    "MAX_SEARCH_CONFIGS",
    "LGBMParams",
    "MlflowConfig",
    "SearchConfig",
    "TrainerConfig",
    "TrainerConfigError",
    "config_payload",
    "config_sha256",
    "default_trainer_config_path",
    "load_trainer_config",
    "resolve_num_threads",
]

TRAINER_FILE: Final[str] = "trainer.yaml"
MAX_SEARCH_CONFIGS: Final[int] = 32
N_GRADES: Final[int] = 5

PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
NonNegFloat = Annotated[FiniteFloat, Field(ge=0.0)]


class TrainerConfigError(ValueError):
    """``trainer.yaml`` is missing, unparsable or inconsistent."""


class LGBMParams(BaseModel):
    """The LightGBM hyper-parameters the trainer exposes (everything else is fixed in code)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    learning_rate: PosFloat = 0.05
    num_leaves: int = Field(default=15, ge=2, le=4096)
    min_data_in_leaf: int = Field(default=20, ge=1)
    min_sum_hessian_in_leaf: NonNegFloat = 0.001
    feature_fraction: FiniteFloat = Field(default=0.9, gt=0.0, le=1.0)
    bagging_fraction: FiniteFloat = Field(default=0.9, gt=0.0, le=1.0)
    bagging_freq: int = Field(default=1, ge=0)
    lambda_l1: NonNegFloat = 0.0
    lambda_l2: NonNegFloat = 1.0
    min_gain_to_split: NonNegFloat = 0.0
    max_bin: int = Field(default=255, ge=4)
    max_depth: int = Field(default=-1, ge=-1)
    lambdarank_truncation_level: int = Field(default=30, ge=1)
    lambdarank_norm: bool = True


_PARAM_FIELDS: Final[frozenset[str]] = frozenset(LGBMParams.model_fields)


class SearchConfig(BaseModel):
    """Seeded config search on val NDCG@k (``max_configs == 1`` disables it)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_configs: int = Field(default=1, ge=1, le=MAX_SEARCH_CONFIGS)
    seed: int = 0
    space: dict[str, list[float | int | bool]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _space_is_known(self) -> SearchConfig:
        unknown = sorted(set(self.space) - _PARAM_FIELDS)
        if unknown:
            raise ValueError(f"search.space names unknown LightGBM params: {unknown}")
        empty = sorted(k for k, v in self.space.items() if not v)
        if empty:
            raise ValueError(f"search.space entries must be non-empty lists: {empty}")
        if self.max_configs > 1 and not self.space:
            raise ValueError("search.max_configs > 1 needs a non-empty search.space")
        return self


class MlflowConfig(BaseModel):
    """Local MLflow tracking (no server). Excluded from ``config_sha256`` (where, not what)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tracking_uri: str | None = None
    experiment_prefix: str = Field(default="robosearch-ltr", min_length=1)
    stage: str = Field(default="candidate", min_length=1)

    @model_validator(mode="after")
    def _no_server(self) -> MlflowConfig:
        uri = self.tracking_uri
        if uri is not None and uri.split(":", 1)[0].lower() in {"http", "https", "databricks"}:
            raise ValueError("mlflow.tracking_uri must be a local file: or sqlite: store")
        return self


class TrainerConfig(BaseModel):
    """Every knob of ``train_profile`` (see ``configs/ltr/trainer.yaml`` for the documentation)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    objective: Literal["lambdarank", "rank_xendcg"] = "lambdarank"
    eval_at: tuple[int, ...] = (5, 10)
    early_stopping_at: int = 10
    label_gain: tuple[int, ...] = (0, 1, 3, 7, 15)
    ndcg_gain: Literal["exponential", "linear"] = "exponential"
    relevance_threshold: int = Field(default=2, ge=1, le=N_GRADES - 1)
    recall_at: tuple[int, ...] = (10, 50)
    seed: int = Field(default=0, ge=0, lt=2**31)
    num_threads: int | None = Field(default=None, ge=1)
    num_boost_round: int = Field(default=300, ge=1)
    early_stopping_rounds: int = Field(default=30, ge=1)
    time_budget_sec: PosFloat | None = None
    params: LGBMParams = Field(default_factory=LGBMParams)
    search: SearchConfig = Field(default_factory=SearchConfig)
    monotone_constraints: dict[str, dict[str, Literal[-1, 1]]] = Field(default_factory=dict)
    # ADR-0019 D-7: features removed from EVERY model of a profile (full, masked twin, null
    # models). Not the leakage ablation mask. Empty entries are dropped on validation, and an
    # empty field is left out of the hash and of the sidecar (older bytes stay identical).
    feature_exclusions: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    mlflow: MlflowConfig = Field(default_factory=MlflowConfig)

    @field_validator("feature_exclusions", mode="after")
    @classmethod
    def _exclusions_are_known(cls, value: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        profiles = {p.value for p in RankingProfile}
        features = set(feature_names())
        out: dict[str, tuple[str, ...]] = {}
        for profile, names in value.items():
            if profile not in profiles:
                raise ValueError(f"feature_exclusions: unknown profile {profile!r}")
            if len(set(names)) != len(names):
                raise ValueError(f"feature_exclusions[{profile}]: duplicate names")
            unknown = sorted(set(names) - features)
            if unknown:
                raise ValueError(f"feature_exclusions[{profile}]: unknown features {unknown}")
            if len(names) >= len(features):
                raise ValueError(f"feature_exclusions[{profile}] excludes every feature")
            if names:
                out[profile] = tuple(sorted(names))
        return out

    def exclusion_for(self, profile: RankingProfile | str) -> tuple[str, ...]:
        """The sorted training exclusion of ``profile`` (``()`` when none)."""
        return self.feature_exclusions.get(RankingProfile(profile).value, ())

    @model_validator(mode="after")
    def _consistent(self) -> TrainerConfig:
        if not self.eval_at or any(k < 1 for k in self.eval_at):
            raise ValueError("eval_at must be a non-empty list of positive cut-offs")
        if len(set(self.eval_at)) != len(self.eval_at):
            raise ValueError("eval_at has duplicates")
        if self.early_stopping_at not in self.eval_at:
            raise ValueError("early_stopping_at must be one of eval_at")
        if len(self.label_gain) != N_GRADES or any(g < 0 for g in self.label_gain):
            raise ValueError(f"label_gain needs {N_GRADES} non-negative entries (grades 0..4)")
        if any(k < 1 for k in self.recall_at):
            raise ValueError("recall_at cut-offs must be positive")
        profiles = {p.value for p in RankingProfile}
        features = set(feature_names())
        for profile, constraints in self.monotone_constraints.items():
            if profile not in profiles:
                raise ValueError(f"monotone_constraints: unknown profile {profile!r}")
            unknown = sorted(set(constraints) - features)
            if unknown:
                raise ValueError(f"monotone_constraints[{profile}]: unknown features {unknown}")
        return self


def config_payload(cfg: TrainerConfig) -> dict[str, Any]:
    """The JSON-able config minus ``mlflow`` (a store path, not a training knob).

    ``feature_exclusions`` is left out while empty, so the payload, the hash and the model
    sidecar of a model without a training exclusion are byte-identical to those written before
    the field existed.
    """
    body = cfg.model_dump(mode="json", exclude={"mlflow"})
    if not cfg.feature_exclusions:
        del body["feature_exclusions"]
    return body


def config_sha256(cfg: TrainerConfig) -> str:
    """sha256 over the canonical JSON of :func:`config_payload` (sorted keys, compact)."""
    blob = json.dumps(config_payload(cfg), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def resolve_num_threads(cfg: TrainerConfig) -> int:
    """``cfg.num_threads`` or, when null, ``Settings.workers`` (``ROBOSEARCH_WORKERS``)."""
    if cfg.num_threads is not None:
        return cfg.num_threads
    from robosearch.settings import get_settings  # local: keeps the module import light

    return get_settings().workers


def default_trainer_config_path() -> Path:
    """``configs/ltr/trainer.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / TRAINER_FILE
        if candidate.is_file():
            return candidate
    raise TrainerConfigError(f"configs/ltr/{TRAINER_FILE} not found above {__file__}")


def load_trainer_config(path: Path | str | None = None) -> TrainerConfig:
    """Parse and validate the trainer configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_trainer_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise TrainerConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return TrainerConfig.model_validate(raw)
    except ValidationError as exc:
        raise TrainerConfigError(f"{target.name} is invalid: {exc}") from exc
