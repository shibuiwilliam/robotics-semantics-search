"""``configs/orchestration/*.yaml``: what one orchestrated pipeline run does (ADR-0017).

Everything here ends up in the Dagster run config, which Dagster persists, so no value may be an
absolute path (invariant 14); the data directory and the worker count come from ``Settings`` of
the process that runs the job.
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Final, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

__all__ = [
    "DEFAULT_CONFIG_PATH",
    "REPO_ROOT",
    "IndexStageConfig",
    "OrchestrationConfig",
    "OrchestrationConfigError",
    "Pass1StageConfig",
    "Pass2StageConfig",
    "ScheduleConfig",
    "load_orchestration_config",
]

REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH: Final[Path] = REPO_ROOT / "configs" / "orchestration" / "smoke.yaml"

# `robosearch corpus fingerprint <run_id>` accepts exactly this shape.
_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_INDEX_NAME_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
_RESERVED: Final[frozenset[str]] = frozenset({"latest"})
# ids the stages themselves derive: a run named like one would share its ledger directory
_STAGE_PREFIXES: Final[tuple[str, ...]] = ("pass2-", "annotate-", "index-")


class OrchestrationConfigError(ValueError):
    """The orchestration config is missing or invalid (the message holds no absolute path)."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Pass1StageConfig(_Strict):
    config: str = Field(min_length=1)
    """Pass 1 config, relative to the working directory or the repository root."""
    episodes: int = Field(ge=1, le=10_000_000)
    seed: int = Field(ge=0, le=2**63 - 1)

    @field_validator("config")
    @classmethod
    def _relative(cls, value: str) -> str:
        if value.startswith(("/", "~", "-", "\\")) or ":" in value or "\n" in value:
            raise ValueError("pass1.config must be a relative file path")
        if PurePosixPath(value).is_absolute():
            raise ValueError("pass1.config must be a relative file path")
        return value


class Pass2StageConfig(_Strict):
    max_render: int = Field(ge=1)


class IndexStageConfig(_Strict):
    index_name: str

    @field_validator("index_name")
    @classmethod
    def _safe_name(cls, value: str) -> str:
        if not _INDEX_NAME_RE.fullmatch(value) or value.lower() in _RESERVED:
            raise ValueError("index_name must be [A-Za-z0-9._-], at most 100 characters")
        return value


class ScheduleConfig(_Strict):
    cron: str = Field(min_length=1)
    timezone: str = Field(min_length=1)


class OrchestrationConfig(_Strict):
    run_id: str
    pass1: Pass1StageConfig
    pass2: Pass2StageConfig
    index: IndexStageConfig
    schedule: ScheduleConfig
    heavy_lock_timeout_sec: float = Field(ge=0.0, allow_inf_nan=False)
    """How long a run waits for the machine-wide heavy-job lock before it fails."""

    @field_validator("run_id")
    @classmethod
    def _safe_run_id(cls, value: str) -> str:
        if (
            not _RUN_ID_RE.fullmatch(value)
            or value in _RESERVED
            or value.startswith(_STAGE_PREFIXES)
        ):
            raise ValueError(
                "run_id must be lower-case [a-z0-9_-], at most 64 characters, not 'latest' and "
                f"not start with {', '.join(_STAGE_PREFIXES)}"
            )
        return value

    @classmethod
    def from_mapping(cls, data: object) -> Self:
        """Validate ``data``; :class:`OrchestrationConfigError` naming the fields otherwise."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
                for err in exc.errors()
            )
            raise OrchestrationConfigError(f"invalid orchestration config: {details}") from None


def load_orchestration_config(path: Path | None) -> OrchestrationConfig:
    """``path`` as given, else under the repository root; ``None`` is the smoke config."""
    wanted = DEFAULT_CONFIG_PATH if path is None else path
    candidates = [wanted] if wanted.is_absolute() else [wanted, REPO_ROOT / wanted]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None:
        raise OrchestrationConfigError(f"orchestration config not found: {wanted.name}")
    try:
        data: object = yaml.safe_load(found.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise OrchestrationConfigError(
            f"cannot read orchestration config {found.name}: {type(exc).__name__}"
        ) from None
    if not isinstance(data, dict):
        raise OrchestrationConfigError(f"{found.name}: top level must be a mapping")
    return OrchestrationConfig.from_mapping(data)  # pyright: ignore[reportUnknownArgumentType]
