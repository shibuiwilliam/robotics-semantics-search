"""Typed loader of ``configs/ltr/promotion.yaml`` (thresholds of ADR-0013).

Every field is bounded so that a value LOOSER than the ADR is rejected: the file can only make the
gate stricter (and the pin test then needs the new value, with an ADR addendum).
:func:`promotion_config_sha256` is part of the rule-config hash of every look (D-9).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, model_validator

from robosearch.ltr._promotion.errors import PromotionConfigError

__all__ = [
    "PROMOTION_FILE",
    "AbConfig",
    "AbsoluteConfig",
    "EligibilityConfig",
    "GateBootstrapConfig",
    "GateSetConfig",
    "LooksConfig",
    "NegativeControlConfig",
    "NonRegressionConfig",
    "NullModelsConfig",
    "PromotionConfig",
    "default_promotion_config_path",
    "load_promotion_config",
    "promotion_config_sha256",
]

PROMOTION_FILE: Final[str] = "promotion.yaml"
BURNED_CORPORA: Final[tuple[str, ...]] = ("bench-medium", "bench-gate")
"""Corpora that can never be a gate set again (ADR-0013 D-9, ADR-0019 D-10)."""
_Sha = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EligibilityConfig(_Frozen):
    """Condition P of D-8 and the ``not_evaluable`` rows of D-13.3."""

    min_tier1_defined_ndcg: int = Field(ge=50)
    min_tier2_evaluable: int = Field(ge=30)
    max_empty_pool_share: Annotated[FiniteFloat, Field(ge=0.0, le=0.15)]
    min_tier2_top10_coverage: Annotated[FiniteFloat, Field(ge=0.95, le=1.0)]


class AbsoluteConfig(_Frozen):
    """Condition A and the served verdict (ADR-0012 D-2; the margin is exactly zero)."""

    rule: Literal["adr-0012-rev1"]
    t2_no_harm_ci_upper_min: Annotated[FiniteFloat, Field(ge=0.0, le=0.0)]


class NonRegressionConfig(_Frozen):
    """N1 to N5 of D-8 (a higher bound is stricter, except ``n5_max_corrupted``)."""

    n1_tier1_ndcg_mean_gt: Annotated[FiniteFloat, Field(ge=0.0)]
    n1_tier1_ndcg_ci_lo_gt: Annotated[FiniteFloat, Field(ge=0.0)]
    n2_tier1_mrr_mean_ge: Annotated[FiniteFloat, Field(ge=-0.01)]
    n2_tier1_mrr_ci_hi_ge: Annotated[FiniteFloat, Field(ge=0.0)]
    n3_tier2_mean_ge: Annotated[FiniteFloat, Field(ge=-0.02)]
    n3_tier2_ci_hi_ge: Annotated[FiniteFloat, Field(ge=0.0)]
    n5_max_corrupted: int = Field(ge=0, le=0)


class GateBootstrapConfig(_Frozen):
    """D-8: ``default_rng([seed_prefix, tier, profile_idx, metric_idx])``."""

    B: int = Field(ge=10_000)
    ci: Annotated[FiniteFloat, Field(ge=0.95, le=0.95)]
    seed_prefix_rrf: int = Field(ge=0, le=0)
    seed_prefix_incumbent: int = Field(ge=1, le=1)


class LooksConfig(_Frozen):
    """One counted look per set and profile (ADR-0019 D-3 lowers the ADR-0013 bound of 3 to 1)."""

    max_per_set_and_profile: int = Field(ge=1, le=1)


class GateSetConfig(_Frozen):
    """D-9 rules 1 to 4."""

    min_episodes: int = Field(ge=400)
    min_tier2_queries_per_profile: int = Field(ge=40)
    min_tier2_twin_pairs_per_profile: int = Field(ge=20)
    burned_corpora: tuple[str, ...] = Field(min_length=1)
    training_run_seeds: tuple[int, ...] = Field(min_length=1)
    collection_seed: int = Field(ge=42, le=42)
    judge_partition_id: str = Field(min_length=1)
    tier2_v1_queries: str = Field(min_length=1)
    tier2_v1_queries_sha256: _Sha

    @model_validator(mode="after")
    def _burned(self) -> GateSetConfig:
        for corpus in BURNED_CORPORA:
            if corpus not in self.burned_corpora:
                raise ValueError(
                    f"{corpus} is burned and cannot be removed from burned_corpora (ADR-0019 D-10)"
                )
        if 1003 not in self.training_run_seeds:
            raise ValueError("the bench-medium run seed 1003 cannot be removed")
        return self


class NullModelsConfig(_Frozen):
    """Condition Z of ADR-0019 D-3: sizes and seeds of the two null families and the interval
    bound. The sizes may only grow, the seeds and the bootstrap prefix are literal, the bound may
    only rise (stricter)."""

    n_shuffled: int = Field(ge=99)
    shuffled_seed_base: int = Field(ge=20000, le=20000)
    n_random: int = Field(ge=99)
    random_seed_base: int = Field(ge=30000, le=30000)
    ci_lower_bound_gt: Annotated[FiniteFloat, Field(ge=0.0)]
    bootstrap_seed_prefix: int = Field(ge=2, le=2)


class AbConfig(_Frozen):
    default_share_bp: int = Field(ge=10_000, le=10_000)


class NegativeControlConfig(_Frozen):
    shuffle_seed: int = Field(ge=0)


class PromotionConfig(_Frozen):
    """The validated content of ``promotion.yaml``."""

    version: Literal[1]
    adr: Literal["0013"]
    eligibility: EligibilityConfig
    absolute: AbsoluteConfig
    non_regression: NonRegressionConfig
    bootstrap: GateBootstrapConfig
    looks: LooksConfig
    null_models: NullModelsConfig
    gate_set: GateSetConfig
    ab: AbConfig
    negative_control: NegativeControlConfig
    lock_timeout_sec: Annotated[FiniteFloat, Field(ge=0.0, le=3600.0)]


def default_promotion_config_path() -> Path:
    """``configs/ltr/promotion.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / PROMOTION_FILE
        if candidate.is_file():
            return candidate
    raise PromotionConfigError(f"configs/ltr/{PROMOTION_FILE} not found above this module")


def load_promotion_config(path: Path | str | None = None) -> PromotionConfig:
    """Parse and validate the promotion config (default: the repository's)."""
    target = Path(path) if path is not None else default_promotion_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise PromotionConfigError(f"cannot read {target.name}: {type(exc).__name__}") from None
    try:
        return PromotionConfig.model_validate(raw)
    except ValidationError as exc:
        fields = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'config'}: {e['msg']}"
            for e in exc.errors(include_url=False, include_input=False, include_context=False)
        )
        raise PromotionConfigError(f"{target.name} is invalid: {fields}") from None


def promotion_config_sha256(cfg: PromotionConfig) -> str:
    """sha256 of the canonical JSON of the parsed configuration (formatting-independent)."""
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
