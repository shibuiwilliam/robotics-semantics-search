"""Typed ``configs/pipeline/annotator.yaml`` (stage options only; NO model ids, NO thresholds
of the finished stages, which keep their own YAML files).

The annotation identity (:func:`annotation_identity`) hashes every input that changes the
annotation bytes: this file, the windowing, physics-event, SAX and caption-template
configurations, the optional VLM switch (plus the captioner ``model@revision`` when it is on) and
the layout/schema versions. A record written under another identity is re-annotated.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StrictInt,
    field_validator,
    model_validator,
)

from robosearch.pipeline._vlm.config import VlmCaptionerConfig
from robosearch.pipeline.captioner_template import CaptionTemplateConfig
from robosearch.pipeline.physics_events import PhysicsEventConfig
from robosearch.pipeline.sax_encoder import SaxConfig
from robosearch.pipeline.segmenter import WindowingConfig
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.index import SCHEMA_VERSION
from robosearch.schemas.segment import SegmentType
from robosearch.storage.annotation_store import ANNOTATION_LAYOUT_VERSION
from robosearch.storage.run_manifest import config_sha256

__all__ = [
    "DEFAULT_ANNOTATOR_CONFIG_PATH",
    "DEFAULT_ENVIRONMENT_BODY_PATTERNS",
    "STATS_VERSION",
    "AnnotatorConfig",
    "MjcfConfig",
    "PointerConfig",
    "StatsConfig",
    "VlmStageConfig",
    "annotation_identity",
    "load_annotator_config",
]

STATS_VERSION: Final[int] = 1
"""Bump when the formula of any sensor statistic or the mjcf-entity rule changes."""


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above annotator config")


DEFAULT_ANNOTATOR_CONFIG_PATH: Final[Path] = (
    _repo_root() / "configs" / "pipeline" / "annotator.yaml"
)


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StatsConfig(_Cfg):
    """Parameters of the two statistics that need a convention (``sensor_snr_db``,
    ``anomaly_score``); see ``pipeline/_annotate/stats.py`` for the formulas."""

    snr_smooth_window_sec: FiniteFloat = Field(default=0.05, gt=0.0)
    snr_min_db: FiniteFloat = -20.0
    snr_max_db: FiniteFloat = 60.0
    snr_default_db: FiniteFloat = 0.0
    anomaly_z_clip: FiniteFloat = Field(default=50.0, gt=0.0)
    anomaly_min_sigma: FiniteFloat = Field(default=1.0e-6, gt=0.0)

    @model_validator(mode="after")
    def _check(self) -> StatsConfig:
        if self.snr_min_db >= self.snr_max_db:
            raise ValueError("snr_min_db must be below snr_max_db")
        if not self.snr_min_db <= self.snr_default_db <= self.snr_max_db:
            raise ValueError("snr_default_db must lie within [snr_min_db, snr_max_db]")
        return self


class VlmStageConfig(_Cfg):
    """Pass-through of the optional VLM caption pass (``vlm_captioner.yaml`` keeps the rest)."""

    enabled: bool = False


DEFAULT_ENVIRONMENT_BODY_PATTERNS: Final[tuple[str, ...]] = (
    "bin",
    "shelf_board",
    "obstacle_[0-9]+",
    "distractor_[0-9]+",
    "stack_base_[0-9]+",
)
"""Body names of the Phase 6 scenario environment parts (ADR-0021 D-3, D-11)."""


class MjcfConfig(_Cfg):
    """How ``mjcf_entities`` are read from the stored ``model.xml`` (the P2-S3 rule: the
    manipulated object bodies, then the table; ADR-0021 D-11 appends the scenario environment
    bodies).

    ``environment_body_patterns`` are full-match regexes over ``<body name=...>``; matching
    bodies are appended after the surfaces in document order. An empty tuple is exactly the
    pre-Phase-6 rule; the default mirrors the shipped ``annotator.yaml``. No legacy scene has a
    body matching the default patterns, so legacy entities are unchanged either way.
    """

    object_body_prefix: str = Field(default="object_", min_length=1)
    surface_names: tuple[str, ...] = ("table_top",)
    environment_body_patterns: tuple[str, ...] = DEFAULT_ENVIRONMENT_BODY_PATTERNS

    @field_validator("environment_body_patterns")
    @classmethod
    def _compiles(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        for pattern in v:
            if not pattern:
                raise ValueError("environment_body_patterns must not contain an empty pattern")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid environment body pattern {pattern!r}: {exc}") from exc
        if len(set(v)) != len(v):
            raise ValueError("environment_body_patterns must not contain duplicates")
        return v


class PointerConfig(_Cfg):
    """Cameras behind the segment pointers of a rendered episode."""

    wrist_camera: str = "wrist_cam"
    third_person_camera: str = "third_person_cam"
    depth_camera: str = "third_person_cam"


class AnnotatorConfig(_Cfg):
    """``configs/pipeline/annotator.yaml``."""

    segment_types: tuple[SegmentType, ...] = (
        SegmentType.sliding_2s,
        SegmentType.sliding_6s,
        SegmentType.event_phase,
    )
    skip_failure_modes: tuple[FailureMode, ...] = (FailureMode.divergence,)
    stats: StatsConfig = StatsConfig()
    vlm: VlmStageConfig = VlmStageConfig()
    mjcf: MjcfConfig = MjcfConfig()
    pointers: PointerConfig = PointerConfig()
    claim_ttl_sec: FiniteFloat = Field(default=600.0, gt=0.0)
    max_attempts: StrictInt = Field(default=3, ge=1)

    @field_validator("segment_types")
    @classmethod
    def _unique(cls, v: tuple[SegmentType, ...]) -> tuple[SegmentType, ...]:
        if not v or len(set(v)) != len(v):
            raise ValueError("segment_types must be a non-empty list without duplicates")
        return v


def load_annotator_config(path: str | Path = DEFAULT_ANNOTATOR_CONFIG_PATH) -> AnnotatorConfig:
    """Parse and validate an annotator YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return AnnotatorConfig.model_validate(cast("Mapping[str, object]", raw))


def annotation_identity(
    *,
    config: AnnotatorConfig,
    windowing: WindowingConfig,
    events: PhysicsEventConfig,
    sax: SaxConfig,
    templates: CaptionTemplateConfig,
    vlm: VlmCaptionerConfig,
    captioner_identity: tuple[str, str, str | None] | None,
) -> dict[str, JsonValue]:
    """Everything that determines the annotation bytes, as a JSON mapping (hash it with
    :func:`robosearch.storage.run_manifest.config_sha256`).

    The VLM configuration and the captioner ``model@revision`` are included only when the VLM
    pass is enabled, so an unrelated provider change does not invalidate template-only records.
    """
    ident: dict[str, JsonValue] = {
        "layout_version": ANNOTATION_LAYOUT_VERSION,
        "segment_schema_version": SCHEMA_VERSION,
        "stats_version": STATS_VERSION,
        "annotator": cast("JsonValue", config.model_dump(mode="json", exclude={"vlm"})),
        "windowing": cast("JsonValue", windowing.model_dump(mode="json")),
        "events": cast("JsonValue", events.model_dump(mode="json")),
        "sax": cast("JsonValue", sax.model_dump(mode="json")),
        "templates": cast("JsonValue", templates.model_dump(mode="json")),
        "vlm_enabled": config.vlm.enabled,
    }
    if config.vlm.enabled:
        ident["vlm"] = cast("JsonValue", vlm.model_dump(mode="json"))
        ident["captioner"] = None if captioner_identity is None else [x for x in captioner_identity]
    return ident


def identity_sha256(identity: Mapping[str, JsonValue]) -> str:
    return config_sha256(identity)
