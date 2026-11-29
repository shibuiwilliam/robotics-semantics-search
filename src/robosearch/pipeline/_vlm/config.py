"""Typed ``configs/pipeline/vlm_captioner.yaml`` (model id and decode cap: providers.yaml)."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from string import Formatter
from typing import Final, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator

__all__ = [
    "DEFAULT_VLM_CONFIG_PATH",
    "PROMPT_FIELDS",
    "CheckConfig",
    "PromptConfig",
    "VlmCaptionerConfig",
    "default_vlm_config",
    "load_vlm_config",
]

PROMPT_FIELDS: Final[frozenset[str]] = frozenset(
    {"n_frames", "times", "max_words", "robot", "entities", "events", "peak_force", "success"}
)
"""Placeholders of ``prompt.template`` (all required)."""


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above vlm config")


DEFAULT_VLM_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "vlm_captioner.yaml"


class PromptConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_words: StrictInt = Field(default=60, ge=10, le=200)
    template: str

    @model_validator(mode="after")
    def _check_template(self) -> PromptConfig:
        names: set[str] = set()
        for _, field_name, spec, conv in Formatter().parse(self.template):
            if field_name is None:
                continue
            if field_name not in PROMPT_FIELDS:
                raise ValueError(f"prompt.template uses unknown placeholder {field_name!r}")
            if spec or conv:
                raise ValueError(f"prompt.template placeholder {{{field_name}}}: no format spec")
            names.add(field_name)
        missing = PROMPT_FIELDS - names
        if missing:
            raise ValueError(f"prompt.template is missing placeholders {sorted(missing)}")
        return self


class CheckConfig(BaseModel):
    """Thresholds of the rule-based post-check (rules R1-R9, Q1-Q5 of ADR-0004)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_words: StrictInt = Field(default=66, ge=1)
    repeat_shingle_words: StrictInt = Field(default=6, ge=2)
    loop_shingle_words: StrictInt = Field(default=3, ge=2)
    loop_shingle_min_count: StrictInt = Field(default=4, ge=2)
    max_word_run: StrictInt = Field(default=3, ge=2)
    max_non_ascii_ratio: FiniteFloat = Field(default=0.05, ge=0.0, le=1.0)
    force_tol_n: FiniteFloat = Field(default=0.06, ge=0.0)
    force_tol_int_n: FiniteFloat = Field(default=0.5, ge=0.0)
    time_tol_sec: FiniteFloat = Field(default=0.051, ge=0.0)
    unitless_tol: FiniteFloat = Field(default=0.011, ge=0.0)
    slip_stat_support_mps: FiniteFloat = Field(default=0.005, ge=0.0)
    contact_force_n: FiniteFloat = Field(default=1.0, ge=0.0)
    use_slip_stat: bool = False


class VlmCaptionerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    event_phase_only: bool = True
    camera: str = Field(default="third_person_cam", min_length=1)
    fps: FiniteFloat = Field(default=30.0, gt=0.0)
    keyframes: StrictInt = Field(default=6, ge=4, le=8)
    event_frames: StrictInt = Field(default=4, ge=0, le=8)
    min_frames: StrictInt = Field(default=2, ge=1)
    timeout_sec: FiniteFloat = Field(default=30.0, gt=0.0)
    max_new_tokens: StrictInt = Field(default=96, ge=1)
    prompt: PromptConfig
    check: CheckConfig = CheckConfig()

    @model_validator(mode="after")
    def _consistent(self) -> VlmCaptionerConfig:
        if self.event_frames > self.keyframes:
            raise ValueError("event_frames must not exceed keyframes")
        if self.min_frames > self.keyframes:
            raise ValueError("min_frames must not exceed keyframes")
        return self


def load_vlm_config(path: str | Path = DEFAULT_VLM_CONFIG_PATH) -> VlmCaptionerConfig:
    """Parse and validate a VLM-captioner YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return VlmCaptionerConfig.model_validate(cast("Mapping[str, object]", raw))


@lru_cache(maxsize=1)
def default_vlm_config() -> VlmCaptionerConfig:
    """The shipped ``configs/pipeline/vlm_captioner.yaml`` (parsed once)."""
    return load_vlm_config(DEFAULT_VLM_CONFIG_PATH)
