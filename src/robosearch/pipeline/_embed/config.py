"""Typed ``configs/pipeline/embedders.yaml`` (model ids and dims live in providers.yaml)."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from pathlib import Path
from string import Formatter
from typing import Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StrictInt, model_validator

__all__ = [
    "DEFAULT_EMBEDDERS_CONFIG_PATH",
    "TEXT_TEMPLATE_FIELDS",
    "DecodeConfig",
    "EmbeddersConfig",
    "MotionConfig",
    "RobotEmbeddingConfig",
    "TextConfig",
    "VideoConfig",
    "load_embedders_config",
]

TEXT_TEMPLATE_FIELDS: Final[frozenset[str]] = frozenset(
    {"task_type", "robot_model", "auto_caption_en", "phase_label", "segment_type"}
)
"""Placeholders a ``text.template`` may use (all are plain strings of the segment)."""

_VIDEO_FIELDS: Final[frozenset[str]] = frozenset({"video_emb_wrist", "video_emb_third_person"})


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above embedders config")


DEFAULT_EMBEDDERS_CONFIG_PATH: Final[Path] = (
    _repo_root() / "configs" / "pipeline" / "embedders.yaml"
)


class TextConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_size: StrictInt = Field(default=32, ge=1)
    template: str = "task: {task_type}; robot: {robot_model}; {auto_caption_en}"

    @model_validator(mode="after")
    def _check_template(self) -> TextConfig:
        names: set[str] = set()
        for _, field_name, spec, conv in Formatter().parse(self.template):
            if field_name is None:
                continue
            if field_name not in TEXT_TEMPLATE_FIELDS:
                raise ValueError(
                    f"text.template uses unknown placeholder {field_name!r}; "
                    f"allowed: {sorted(TEXT_TEMPLATE_FIELDS)}"
                )
            if spec or conv:
                raise ValueError("text.template placeholders take no format spec or conversion")
            names.add(field_name)
        if "auto_caption_en" not in names:
            raise ValueError("text.template must contain {auto_caption_en}")
        return self


class DecodeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_run_frames: StrictInt = Field(default=64, ge=1)
    merge_gap_frames: StrictInt = Field(default=15, ge=1)


class VideoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    batch_size: StrictInt = Field(default=16, ge=1)
    pooling: Literal["centre", "mean4"] = "centre"
    fractions: Mapping[str, tuple[FiniteFloat, ...]] = Field(
        default_factory=lambda: {
            "centre": (0.5,),
            "mean4": (0.125, 0.375, 0.625, 0.875),
        }
    )
    fps: FiniteFloat = Field(default=30.0, gt=0.0)
    cameras: Mapping[str, str] = Field(
        default_factory=lambda: {
            "video_emb_wrist": "wrist_cam",
            "video_emb_third_person": "third_person_cam",
        }
    )
    decode: DecodeConfig = DecodeConfig()

    @model_validator(mode="after")
    def _check(self) -> VideoConfig:
        for mode in ("centre", "mean4"):
            fr = self.fractions.get(mode)
            if not fr:
                raise ValueError(f"video.fractions needs a non-empty list for {mode!r}")
            if not all(0.0 < f < 1.0 for f in fr) or any(b <= a for a, b in itertools.pairwise(fr)):
                raise ValueError(f"video.fractions[{mode!r}] must be strictly increasing in (0, 1)")
        unknown = set(self.cameras) - _VIDEO_FIELDS
        if unknown:
            raise ValueError(f"video.cameras has unknown vector fields: {sorted(unknown)}")
        if len(set(self.cameras.values())) != len(self.cameras):
            raise ValueError("video.cameras must map each vector field to a distinct camera")
        return self

    @property
    def active_fractions(self) -> tuple[float, ...]:
        """Window fractions of the selected pooling mode."""
        return tuple(self.fractions[self.pooling])


class RobotEmbeddingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    robot_models: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> RobotEmbeddingConfig:
        if self.enabled and not self.robot_models:
            raise ValueError("motion.robot_embedding.enabled needs a non-empty robot_models list")
        return self


class MotionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_size: StrictInt = Field(default=64, ge=1)
    long_window: Literal["strided_mean", "centre_crop"] = "strided_mean"
    length_tolerance_samples: StrictInt = Field(default=2, ge=0)
    robot_embedding: RobotEmbeddingConfig = RobotEmbeddingConfig()


class EmbeddersConfig(BaseModel):
    """``configs/pipeline/embedders.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: TextConfig = TextConfig()
    video: VideoConfig = VideoConfig()
    motion: MotionConfig = MotionConfig()


def load_embedders_config(path: str | Path = DEFAULT_EMBEDDERS_CONFIG_PATH) -> EmbeddersConfig:
    """Parse and validate the embedder stage YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return EmbeddersConfig.model_validate(cast("Mapping[str, object]", raw))
