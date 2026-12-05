"""Typed loader of ``configs/search/profiles.yaml`` (per-profile recall plan)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from robosearch.schemas.channels import QueryVectorKey, RecallChannel
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.search import LIST_FILTERABLE_FIELDS, RangeFilter
from robosearch.search._router.embed_text import has_cjk

__all__ = [
    "ExampleConfig",
    "ExecutorConfig",
    "ProfileSettings",
    "ProfilesConfig",
    "ProfilesConfigError",
    "SimilarConfig",
    "VideoLegsConfig",
    "default_profiles_path",
    "load_profiles_config",
]

PROFILES_FILE: Final[str] = "profiles.yaml"


class ProfilesConfigError(ValueError):
    """``profiles.yaml`` is missing, unparsable or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProfileSettings(_Frozen):
    """The fully resolved recall plan of one ranking profile (CLAUDE.md 3.2 steps 2-5)."""

    channels: tuple[RecallChannel, ...] = Field(min_length=1)
    recall_k: int = Field(ge=1)
    fuse_top_n: int = Field(ge=1)
    rrf_constant: FiniteFloat = Field(gt=0.0)
    rrf_weights: Mapping[RecallChannel, Annotated[FiniteFloat, Field(gt=0.0)]] = Field(
        default_factory=lambda: {}
    )
    cjk_rrf_weights: Mapping[RecallChannel, Annotated[FiniteFloat, Field(gt=0.0)]] = Field(
        default_factory=lambda: {}
    )
    """Per-channel RRF multipliers applied ONLY to queries whose text contains Japanese (the
    router's CJK pattern, ``search/_router/embed_text.has_cjk``); they replace ``rrf_weights``
    for the channels they name. Empty by default: no change (ADR-0019 D-5, candidate J3 is
    ``{ann_text: 0.5}`` for every profile). Queries without text, with blank text or with
    non-CJK text never see them."""
    nms_iou_threshold: FiniteFloat = Field(ge=0.0, lt=1.0)  # 1.0 would disable NMS (IoU <= 1)
    nms_interval: Literal["segment", "matched"] = "segment"
    mmr_lambda: FiniteFloat = Field(ge=0.0, le=1.0)
    top_k: int = Field(ge=1, le=1000)
    dtw_top_n: int = Field(ge=1)
    event_gate: bool = False
    default_filters: tuple[RangeFilter, ...] = ()
    """Hard filters merged into EVERY query of the profile (``orchestrator._run``): the profile's
    guarantee that a ranking model cannot give (e.g. no corrupted rollout for
    ``training_data_mining``). A filter the query (or the use-case preset) already has on the
    same scalar field wins; list-field filters are ANDed (``_orchestrator/defaults.py``)."""

    @field_validator("channels")
    @classmethod
    def _unique_channels(cls, v: tuple[RecallChannel, ...]) -> tuple[RecallChannel, ...]:
        if len(set(v)) != len(v):
            raise ValueError("channels must be unique")
        return v

    @field_validator("default_filters")
    @classmethod
    def _unique_default_filter_fields(cls, v: tuple[RangeFilter, ...]) -> tuple[RangeFilter, ...]:
        # one filter per SCALAR field; list-field filters (mjcf_entities) may repeat and are ANDed
        fields = [f.field for f in v if f.field not in LIST_FILTERABLE_FIELDS]
        dup = sorted({f for f in fields if fields.count(f) > 1})
        if dup:
            raise ValueError(f"default_filters has more than one filter on {dup}")
        return v

    def weight_of(self, channel: RecallChannel) -> float:
        """RRF weight of ``channel`` (1.0 unless configured)."""
        return float(self.rrf_weights.get(channel, 1.0))

    def weights_for_text(self, text: str | None) -> dict[RecallChannel, float]:
        """The per-channel RRF weights of a query with natural-language ``text``.

        ``rrf_weights``, overridden channel by channel with ``cjk_rrf_weights`` when ``text``
        contains Japanese; otherwise exactly ``rrf_weights``.
        """
        weights = dict(self.rrf_weights)
        if text is not None and self.cjk_rrf_weights and has_cjk(text):
            weights.update(self.cjk_rrf_weights)
        return weights


class ExecutorConfig(_Frozen):
    max_workers: int = Field(ge=1)


class SimilarConfig(_Frozen):
    """Soft boosts built from an example segment's own parameters (``similar_to_segment``)."""

    default_profile: RankingProfile
    robot_weight: FiniteFloat = Field(gt=0.0)
    task_weight: FiniteFloat = Field(gt=0.0)
    ctrl_weight: FiniteFloat = Field(gt=0.0)
    mass_weight: FiniteFloat = Field(gt=0.0)
    friction_weight: FiniteFloat = Field(gt=0.0)
    mass_rel_tol: FiniteFloat = Field(gt=0.0, le=1.0)
    friction_rel_tol: FiniteFloat = Field(gt=0.0, le=1.0)
    abs_floor: FiniteFloat = Field(ge=0.0)


class ExampleConfig(_Frozen):
    """Query-by-example defaults and bounds (``query_by_example`` in ``profiles.yaml``).

    ``rrf_weights`` override the profile's per-channel RRF weights for example queries only (the
    example's own parameters make ``param_only`` a tie-heavy leg: thousands of segments share the
    top score and the ``k`` cut falls in ``segment_id`` order, so at full weight it can outvote the
    exact self-match of the two vector legs; measured on bench-medium, see ``profiles.yaml``).
    Waveform length limits are NOT here: they are the ``query`` limits of ``dtw.yaml`` (the exact
    reranker is what consumes the waveform).
    """

    default_profile: RankingProfile = RankingProfile.sensor_anomaly_debug
    visual_profile: RankingProfile = RankingProfile.scene_discovery
    include_example: bool = True
    max_frames: int = Field(default=32, ge=1, le=512)
    max_clip_mb: FiniteFloat = Field(default=64.0, gt=0.0)
    rrf_weights: Mapping[RecallChannel, Annotated[FiniteFloat, Field(gt=0.0)]] = Field(
        default_factory=lambda: {RecallChannel.param_only: 0.25}
    )


_VIDEO_LEG_KEYS: Final[frozenset[QueryVectorKey]] = frozenset(
    {QueryVectorKey.text_to_video_wrist, QueryVectorKey.text_to_video_third}
)


class VideoLegsConfig(_Frozen):
    """Text-to-video query legs added to text queries of some profiles (``video_legs`` section).

    The router emits ``text_to_video_*`` only for queries with a visual cue; ``scene_discovery``
    ranks by text-video cosine, so the orchestrator adds both vectors to every request with
    natural-language text (routed or with a caller-supplied plan) whose FINAL profile is listed
    (``search/_orchestrator/video_legs.py``). The LTR collection helper ``with_video_legs``
    follows the same rule, which keeps training frames and serving identical (invariant 6,
    backlog B-30). ``max_embed_chars`` equals ``limits.max_embed_chars`` of ``router.yaml``.
    """

    enabled: bool = True
    profiles: tuple[RankingProfile, ...] = (RankingProfile.scene_discovery,)
    keys: tuple[QueryVectorKey, ...] = (
        QueryVectorKey.text_to_video_wrist,
        QueryVectorKey.text_to_video_third,
    )
    max_embed_chars: int = Field(default=300, ge=1, le=4000)

    @field_validator("keys")
    @classmethod
    def _video_keys(cls, v: tuple[QueryVectorKey, ...]) -> tuple[QueryVectorKey, ...]:
        if any(k not in _VIDEO_LEG_KEYS for k in v):
            raise ValueError("keys must be text_to_video_wrist and / or text_to_video_third")
        if len(set(v)) != len(v):
            raise ValueError("keys has duplicates")
        return v

    @field_validator("profiles")
    @classmethod
    def _unique_profiles(cls, v: tuple[RankingProfile, ...]) -> tuple[RankingProfile, ...]:
        if len(set(v)) != len(v):
            raise ValueError("profiles has duplicates")
        return v

    def applies(self, profile: RankingProfile) -> bool:
        """True when the switch is on, a key is configured and ``profile`` is listed."""
        return self.enabled and bool(self.keys) and profile in self.profiles


class ProfilesConfig(_Frozen):
    """``profiles.yaml`` after merging ``defaults`` into every profile."""

    version: int
    executor: ExecutorConfig
    similar: SimilarConfig
    example: ExampleConfig = Field(default_factory=ExampleConfig)
    video_legs: VideoLegsConfig = Field(default_factory=VideoLegsConfig)
    profiles: Mapping[RankingProfile, ProfileSettings]

    @model_validator(mode="after")
    def _all_profiles(self) -> ProfilesConfig:
        missing = sorted(p.value for p in RankingProfile if p not in self.profiles)
        if missing:
            raise ValueError(f"profiles lacks {missing}")
        return self

    def get(self, profile: RankingProfile | str) -> ProfileSettings:
        """The settings of ``profile`` (accepts the enum or its string value)."""
        return self.profiles[RankingProfile(profile)]


def default_profiles_path() -> Path:
    """``configs/search/profiles.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "search" / PROFILES_FILE
        if candidate.is_file():
            return candidate
    raise ProfilesConfigError(f"configs/search/{PROFILES_FILE} not found above {__file__}")


def _as_mapping(value: object, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ProfilesConfigError(f"{what} must be a mapping")
    return {str(k): v for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]


def parse_profiles_config(raw: object) -> ProfilesConfig:
    """Validate an already parsed YAML document (used by the loader and by tests)."""
    doc = _as_mapping(raw, "profiles.yaml")
    unknown = sorted(
        set(doc)
        - {
            "version",
            "executor",
            "defaults",
            "profiles",
            "similar_to_segment",
            "query_by_example",
            "video_legs",
        }
    )
    if unknown:
        raise ProfilesConfigError(f"unknown top-level keys {unknown}")
    for key in ("version", "executor", "defaults", "profiles", "similar_to_segment"):
        if key not in doc:
            raise ProfilesConfigError(f"missing top-level key {key!r}")
    defaults = _as_mapping(doc["defaults"], "defaults")
    overrides = _as_mapping(doc["profiles"], "profiles")
    try:
        merged: dict[RankingProfile, ProfileSettings] = {}
        for name, partial in overrides.items():
            profile = RankingProfile(name)
            patch = {} if partial is None else _as_mapping(partial, f"profiles.{name}")
            merged[profile] = ProfileSettings.model_validate({**defaults, **patch})
        return ProfilesConfig(
            version=doc["version"],
            executor=ExecutorConfig.model_validate(doc["executor"]),
            similar=SimilarConfig.model_validate(doc["similar_to_segment"]),
            example=ExampleConfig.model_validate(
                _as_mapping(doc.get("query_by_example", {}), "query_by_example")
            ),
            video_legs=VideoLegsConfig.model_validate(
                _as_mapping(doc.get("video_legs", {}), "video_legs")
            ),
            profiles=merged,
        )
    except ValueError as exc:
        raise ProfilesConfigError(f"invalid {PROFILES_FILE}: {exc}") from exc


def load_profiles_config(path: Path | str | None = None) -> ProfilesConfig:
    """Parse and validate ``profiles.yaml`` (default: the repository's ``configs/search``)."""
    target = Path(path) if path is not None else default_profiles_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise ProfilesConfigError(f"cannot read {target.name}: {exc}") from exc
    return parse_profiles_config(raw)
