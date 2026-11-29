"""Typed, validated loader of ``configs/ltr/tier3.yaml`` (Tier 3 labels, IPW, mixing; ADR-0008).

:func:`config_sha256` hashes the parsed configuration; it is part of every Tier 3 build report and
of the candidate lineage (ADR-0013 D-6).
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
    model_validator,
)

__all__ = [
    "SCHEMES",
    "GradeMapConfig",
    "MixingConfig",
    "PropensityConfig",
    "Scheme",
    "Tier3Config",
    "Tier3ConfigError",
    "Tier3SplitsConfig",
    "WeightingConfig",
    "config_sha256",
    "default_tier3_config_path",
    "load_tier3_config",
]

TIER3_FILE: Final[str] = "tier3.yaml"

Scheme = Literal["S0", "S1", "S2", "S3"]
SCHEMES: Final[tuple[Scheme, ...]] = ("S0", "S1", "S2", "S3")
"""ADR-0008 D-6: none / per positive row / per query / one group per positive."""

_Grade = Annotated[int, Field(ge=0, le=4)]
_PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
_NonNegFloat = Annotated[FiniteFloat, Field(ge=0.0)]


class Tier3ConfigError(ValueError):
    """``tier3.yaml`` is missing, unparsable or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GradeMapConfig(_Frozen):
    """ADR-0008 D-3. ``no_action`` is 0; the action grades increase play < bookmark < export."""

    no_action: Literal[0]
    play: _Grade
    bookmark: _Grade
    export: _Grade

    @model_validator(mode="after")
    def _ordered(self) -> GradeMapConfig:
        if not 0 < self.play < self.bookmark < self.export:
            raise ValueError("grades must satisfy 0 < play < bookmark < export")
        return self


class PropensityConfig(_Frozen):
    """ADR-0008 D-1: ``theta_r = r^-eta``, ``w(r) = 1 / max(theta_r, floor)``."""

    floor: Annotated[FiniteFloat, Field(gt=0.0, le=1.0)]
    eta_default: _NonNegFloat
    eta_min: _NonNegFloat
    eta_max: _NonNegFloat

    @model_validator(mode="after")
    def _bounds(self) -> PropensityConfig:
        if not self.eta_min <= self.eta_default <= self.eta_max:
            raise ValueError("need eta_min <= eta_default <= eta_max")
        return self


class WeightingConfig(_Frozen):
    scheme: Scheme


class MixingConfig(_Frozen):
    """ADR-0008 D-8: the grid of the Tier 3 / Tier 1 mass ratio ``alpha``."""

    alphas: tuple[_PosFloat, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _increasing(self) -> MixingConfig:
        if any(a >= b for a, b in zip(self.alphas, self.alphas[1:], strict=False)):
            raise ValueError("mixing.alphas must be strictly increasing")
        return self


class Tier3SplitsConfig(_Frozen):
    """Episode split of the Tier 1 labeler (``episode_split``); Tier 3 uses the train fold only."""

    n_folds: int = Field(ge=3, le=64)
    seed: int = Field(ge=0)


class Tier3Config(_Frozen):
    version: Literal[1]
    adr: Literal["0008"]
    grades: GradeMapConfig
    min_play_sec: _NonNegFloat
    propensity: PropensityConfig
    weighting: WeightingConfig
    mixing: MixingConfig
    min_queries: int = Field(ge=1)
    splits: Tier3SplitsConfig


def default_tier3_config_path() -> Path:
    """``configs/ltr/tier3.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / TIER3_FILE
        if candidate.is_file():
            return candidate
    raise Tier3ConfigError(f"configs/ltr/{TIER3_FILE} not found above {__file__}")


def load_tier3_config(path: Path | str | None = None) -> Tier3Config:
    """Parse and validate the Tier 3 configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_tier3_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise Tier3ConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return Tier3Config.model_validate(raw)
    except ValidationError as exc:
        raise Tier3ConfigError(f"{target.name} is invalid: {exc}") from exc


def config_sha256(cfg: Tier3Config) -> str:
    """sha256 of the canonical JSON of the parsed configuration."""
    payload = json.dumps(
        cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
