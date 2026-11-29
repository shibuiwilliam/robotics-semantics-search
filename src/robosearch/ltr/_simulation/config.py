"""Typed, validated loader of ``configs/ltr/simulator.yaml`` (run values of the simulator).

The click-model constants are deliberately NOT here: they are the code defaults of
``ltr._labels.tier3_clicks.ClickModel`` (ADR-0008 A1.8). :func:`config_sha256` hashes the parsed
configuration; it is part of every run descriptor and session manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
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

from robosearch.schemas import MAX_IMPRESSION_ITEMS, RankingProfile

__all__ = [
    "EtaFitConfig",
    "FeedbackStreamConfig",
    "SimulatorConfig",
    "SimulatorConfigError",
    "SwapStreamConfig",
    "config_sha256",
    "default_simulator_config_path",
    "load_simulator_config",
    "with_overrides",
]

SIMULATOR_FILE: Final[str] = "simulator.yaml"

_PosInt = Annotated[int, Field(ge=1)]
_PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
_Eta = Annotated[FiniteFloat, Field(ge=0.0, le=3.0)]


class SimulatorConfigError(ValueError):
    """``simulator.yaml`` is missing, unparsable or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _unique_profiles(value: tuple[RankingProfile, ...]) -> tuple[RankingProfile, ...]:
    if len(set(value)) != len(value):
        raise ValueError("profiles has duplicates")
    return value


class FeedbackStreamConfig(_Frozen):
    """Sessions that post play / bookmark / export events."""

    profiles: tuple[RankingProfile, ...] = Field(min_length=1)
    sessions_per_profile: _PosInt
    long_play_max_sec: Annotated[FiniteFloat, Field(gt=0.0, le=3600.0)]

    @field_validator("profiles")
    @classmethod
    def _unique(cls, v: tuple[RankingProfile, ...]) -> tuple[RankingProfile, ...]:
        return _unique_profiles(v)


class SwapStreamConfig(_Frozen):
    """Randomised top-k swap sessions (ADR-0008 D-9); they post no event."""

    profiles: tuple[RankingProfile, ...] = Field(min_length=1)
    impressions: _PosInt
    max_rank: Annotated[int, Field(ge=2, le=MAX_IMPRESSION_ITEMS)]
    require_full_depth: bool
    max_attempts_factor: Annotated[FiniteFloat, Field(ge=1.0)]

    @field_validator("profiles")
    @classmethod
    def _unique(cls, v: tuple[RankingProfile, ...]) -> tuple[RankingProfile, ...]:
        return _unique_profiles(v)


class EtaFitConfig(_Frozen):
    """Minimum sample, bounds, bootstrap and acceptance of the eta fit (ADR-0008 D-9)."""

    min_impressions: _PosInt
    min_per_rank: _PosInt
    eta_min: _Eta
    eta_max: _Eta
    bootstrap: Annotated[int, Field(ge=2, le=100_000)]
    tolerance: _PosFloat
    acceptance_eta_true: tuple[_Eta, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _bounds(self) -> EtaFitConfig:
        if self.eta_min >= self.eta_max:
            raise ValueError("need eta_min < eta_max")
        if any(not self.eta_min <= e <= self.eta_max for e in self.acceptance_eta_true):
            raise ValueError("acceptance_eta_true must lie within [eta_min, eta_max]")
        return self


class SimulatorConfig(_Frozen):
    version: Literal[1]
    adr: Literal["0008"]
    corpus: str = Field(min_length=1)
    index_name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    seed: int = Field(ge=0)
    query_seed: int = Field(ge=0)
    queries_per_profile: _PosInt
    top_k: Annotated[int, Field(ge=1, le=MAX_IMPRESSION_ITEMS)]
    max_failed_share: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    verify_timeout_sec: Annotated[FiniteFloat, Field(ge=0.0)]
    output_root: str = Field(min_length=1)
    eta_report_root: str = Field(min_length=1)
    feedback: FeedbackStreamConfig
    swap: SwapStreamConfig
    eta: EtaFitConfig

    @field_validator("output_root", "eta_report_root")
    @classmethod
    def _relative(cls, v: str) -> str:
        path = PurePosixPath(v)
        if path.is_absolute() or ".." in path.parts or "://" in v:
            raise ValueError("roots are relative to the data directory")
        return v

    @model_validator(mode="after")
    def _depth(self) -> SimulatorConfig:
        if self.swap.max_rank > self.top_k:
            raise ValueError("swap.max_rank must not exceed top_k")
        return self


def default_simulator_config_path() -> Path:
    """``configs/ltr/simulator.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / SIMULATOR_FILE
        if candidate.is_file():
            return candidate
    raise SimulatorConfigError(f"configs/ltr/{SIMULATOR_FILE} not found above {__file__}")


def load_simulator_config(path: Path | str | None = None) -> SimulatorConfig:
    """Parse and validate the simulator configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_simulator_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise SimulatorConfigError(f"cannot read {target.name}: {type(exc).__name__}") from exc
    try:
        return SimulatorConfig.model_validate(raw)
    except ValidationError as exc:
        raise SimulatorConfigError(f"{target.name} is invalid: {exc}") from exc


def with_overrides(
    cfg: SimulatorConfig,
    *,
    corpus: str | None = None,
    index_name: str | None = None,
    seed: int | None = None,
    feedback_sessions: int | None = None,
    swap_impressions: int | None = None,
) -> SimulatorConfig:
    """``cfg`` with command-line run values, validated again (they change ``config_sha256``)."""
    raw = cfg.model_dump(mode="json")
    if corpus is not None:
        raw["corpus"] = corpus
    if index_name is not None:
        raw["index_name"] = index_name
    if seed is not None:
        raw["seed"] = seed
    if feedback_sessions is not None:
        raw["feedback"]["sessions_per_profile"] = feedback_sessions
    if swap_impressions is not None:
        raw["swap"]["impressions"] = swap_impressions
    try:
        return SimulatorConfig.model_validate(raw)
    except ValidationError as exc:
        raise SimulatorConfigError(f"invalid override: {exc}") from exc


def config_sha256(cfg: SimulatorConfig) -> str:
    """sha256 of the canonical JSON of the parsed configuration."""
    payload = json.dumps(
        cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
