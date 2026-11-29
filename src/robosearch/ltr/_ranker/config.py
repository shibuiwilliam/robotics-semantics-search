"""Typed, validated loader of ``configs/ltr/ranker.yaml`` (LTR reranker tunables)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

__all__ = [
    "RankerConfig",
    "RankerConfigError",
    "default_ranker_config_path",
    "load_ranker_config",
]

RANKER_FILE: Final[str] = "ranker.yaml"

PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
NonNegFloat = Annotated[FiniteFloat, Field(ge=0.0)]


class RankerConfigError(ValueError):
    """``ranker.yaml`` is invalid, or a model does not fit the running ``FEATURE_SPEC``."""


class RankerConfig(BaseModel):
    """Every size / timing / policy knob of ``LTRReranker`` (see ``configs/ltr/ranker.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    pending_max_queries: int = Field(default=256, ge=1, le=1_000_000)
    pending_ttl_sec: PosFloat = 120.0
    reaper_interval_sec: NonNegFloat = 5.0
    log_only: bool = False
    on_missing_model: Literal["rrf", "raise"] = "rrf"
    on_model_error: Literal["raise", "rrf"] = "raise"
    predict_num_threads: int | None = Field(default=None, ge=1)


def default_ranker_config_path() -> Path:
    """``configs/ltr/ranker.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / RANKER_FILE
        if candidate.is_file():
            return candidate
    raise RankerConfigError(f"configs/ltr/{RANKER_FILE} not found above {__file__}")


def load_ranker_config(path: Path | str | None = None) -> RankerConfig:
    """Parse and validate the reranker configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_ranker_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise RankerConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return RankerConfig.model_validate(raw)
    except ValidationError as exc:
        raise RankerConfigError(f"{target.name} is invalid: {exc}") from exc
