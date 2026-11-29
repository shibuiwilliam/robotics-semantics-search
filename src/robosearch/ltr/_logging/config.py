"""Typed, validated loader of ``configs/ltr/logger.yaml`` (feature-logger tunables)."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, field_validator

__all__ = [
    "FeatureLoggerConfig",
    "LoggerConfigError",
    "default_logger_config_path",
    "load_logger_config",
]

LOGGER_FILE: Final[str] = "logger.yaml"

PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]
NonNegFloat = Annotated[FiniteFloat, Field(ge=0.0)]


class LoggerConfigError(ValueError):
    """``logger.yaml`` is missing, unparsable or inconsistent."""


class FeatureLoggerConfig(BaseModel):
    """Every size / timing knob of the feature logger (nothing is hardcoded in the writer)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    log_root: str = "logs/search"
    queue_max_items: int = Field(default=1024, ge=1, le=1_000_000)
    full_policy: Literal["block", "drop"] = "block"
    block_timeout_sec: NonNegFloat = 0.05
    max_rows_per_partition: int = Field(default=50_000, ge=1)
    max_bytes_per_partition: int = Field(default=64 * 1024 * 1024, ge=1024)
    flush_interval_sec: PosFloat = 5.0
    compression: Literal["zstd", "snappy", "none"] = "zstd"
    close_timeout_sec: PosFloat = 30.0
    stale_temp_after_sec: PosFloat = 3600.0

    @field_validator("log_root")
    @classmethod
    def _relative(cls, v: str) -> str:
        path = PurePosixPath(v)
        if not v or path.is_absolute() or ".." in path.parts or "\\" in v or ":" in v:
            raise ValueError(
                "log_root must be a non-empty relative path under the data dir (no '..', "
                "no drive letters)"
            )
        return v


def default_logger_config_path() -> Path:
    """``configs/ltr/logger.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / LOGGER_FILE
        if candidate.is_file():
            return candidate
    raise LoggerConfigError(f"configs/ltr/{LOGGER_FILE} not found above {__file__}")


def load_logger_config(path: Path | str | None = None) -> FeatureLoggerConfig:
    """Parse and validate the logger configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_logger_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise LoggerConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return FeatureLoggerConfig.model_validate(raw)
    except ValidationError as exc:
        raise LoggerConfigError(f"{target.name} is invalid: {exc}") from exc
