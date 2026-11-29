"""Typed loader of ``configs/ltr/gate_data.yaml`` (the data of a fresh gate set, P4-10).

The file chooses WHAT is built (corpus, Tier 1 seed and query counts, Tier 2 file) and the size
of the runtime smoke test (``smoke``; never on the gate corpus or index). It cannot
loosen a rule of ADR-0013: the Tier 1 seed rule and the Tier 2 minima come from
``promotion.yaml`` and are checked by the commands, and the required counts are bounded below by
the minimum of condition P.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from robosearch.ltr._promotion.errors import PromotionConfigError
from robosearch.schemas import RankingProfile

__all__ = [
    "GATE_DATA_FILE",
    "GateDataConfig",
    "GateSmokeConfig",
    "GateTier1Config",
    "GateTier2Config",
    "default_gate_data_config_path",
    "load_gate_data_config",
]

GATE_DATA_FILE: Final[str] = "gate_data.yaml"
_MIN_REQUIRED: Final[int] = 50  # condition P of ADR-0013 D-8
_NAME: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GateTier1Config(_Frozen):
    seed: int = Field(ge=0)
    queries_per_profile: dict[RankingProfile, int]
    required_with_positive: dict[RankingProfile, int]

    @model_validator(mode="after")
    def _counts(self) -> GateTier1Config:
        for name, counts in (
            ("queries_per_profile", self.queries_per_profile),
            ("required_with_positive", self.required_with_positive),
        ):
            if set(counts) != set(RankingProfile):
                raise ValueError(f"{name} must list every ranking profile")
        for profile, required in self.required_with_positive.items():
            if required < _MIN_REQUIRED:
                raise ValueError(f"required_with_positive must be at least {_MIN_REQUIRED}")
            if self.queries_per_profile[profile] < required:
                raise ValueError(
                    f"{profile.value}: queries_per_profile is below required_with_positive"
                )
        return self


class GateTier2Config(_Frozen):
    queries: str = Field(min_length=1)

    @model_validator(mode="after")
    def _relative(self) -> GateTier2Config:
        path = Path(self.queries)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("tier2.queries must be a path relative to the data directory")
        return self


class GateSmokeConfig(_Frozen):
    """``smoke-runtime``: a small run of the gate's native stack on data that is NOT of a gate set
    (a burned corpus and the v1 Tier 2 queries of ``promotion.yaml``, checked at run time)."""

    corpus: str = Field(pattern=_NAME)
    index_name: str = Field(pattern=_NAME)
    tier1_queries_per_profile: int = Field(ge=0, le=10)
    tier2_queries_per_profile: int = Field(ge=1, le=10)
    judge_pairs: int = Field(ge=1, le=10)


class GateDataConfig(_Frozen):
    """The validated content of ``gate_data.yaml``."""

    version: Literal[1]
    adr: Literal["0013"]
    corpus: str = Field(pattern=_NAME)
    index_name: str = Field(pattern=_NAME)
    tier1: GateTier1Config
    tier2: GateTier2Config
    smoke: GateSmokeConfig

    @model_validator(mode="after")
    def _smoke_is_not_the_gate(self) -> GateDataConfig:
        if self.smoke.corpus == self.corpus or self.smoke.index_name == self.index_name:
            raise ValueError("smoke must use neither the gate corpus nor the gate index")
        return self


def default_gate_data_config_path() -> Path:
    """``configs/ltr/gate_data.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / GATE_DATA_FILE
        if candidate.is_file():
            return candidate
    raise PromotionConfigError(f"configs/ltr/{GATE_DATA_FILE} not found above this module")


def load_gate_data_config(path: Path | str | None = None) -> GateDataConfig:
    """Parse and validate the gate data config (default: the repository's)."""
    target = Path(path) if path is not None else default_gate_data_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise PromotionConfigError(f"cannot read {target.name}: {type(exc).__name__}") from None
    try:
        return GateDataConfig.model_validate(raw)
    except ValidationError as exc:
        fields = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'config'}: {e['msg']}"
            for e in exc.errors(include_url=False, include_input=False, include_context=False)
        )
        raise PromotionConfigError(f"{target.name} is invalid: {fields}") from None
