"""Text-to-video query legs for profiles that rank by text-video cosine (backlog B-30).

The router emits ``text_to_video_wrist`` / ``text_to_video_third`` query vectors only for queries
with a visual cue, so the video ANN legs of a plain Tier 1 scene query never ran and
``cos_text_video_*`` were 0.0 in every collected row. :func:`with_video_legs` adds the two vectors
to the plan of a text query whose ranking profile is listed in ``configs/ltr/video_legs.yaml``,
with the recipe the router itself uses for a visual cue (``embed_text = lexical_query or the
stripped query text``, at most ``max_embed_chars``).

* Pure and idempotent: a key the plan already has is never replaced or duplicated, so the function
  becomes a no-op once the router / orchestrator add the legs on their own (serving parity,
  invariant 6: collection, evaluation and serving must run the same legs; see the YAML header).
* The embedded text is cleaned by the orchestrator's own ``clean_embed_text`` (L5 may import L4),
  so collection and serving embed the same string for any query text.
* Features are not touched: ``ltr/features.py`` still computes ``cos_text_video_*`` from the stored
  document vectors and the logged query vector.
* The configuration enters the collection identity (resume check, frames version) only when it is
  active, so runs without video legs keep their identities.
"""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from robosearch.schemas import ParsedSearchPlan, QueryVectorKey, RankingProfile, VectorQuery
from robosearch.search.orchestrator import clean_embed_text

__all__ = [
    "VIDEO_KEYS",
    "VideoLegsConfig",
    "VideoLegsConfigError",
    "default_video_legs",
    "default_video_legs_path",
    "load_video_legs_config",
    "video_legs_applies",
    "video_legs_sha256",
    "with_video_legs",
]

VIDEO_LEGS_FILE: Final[str] = "video_legs.yaml"
VIDEO_KEYS: Final[frozenset[QueryVectorKey]] = frozenset(
    {QueryVectorKey.text_to_video_wrist, QueryVectorKey.text_to_video_third}
)


class VideoLegsConfigError(ValueError):
    """``video_legs.yaml`` is invalid (messages carry no filesystem paths)."""


class VideoLegsConfig(BaseModel):
    """Which profiles get which text-to-video query vectors (``configs/ltr/video_legs.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(default=1, ge=1, le=1)
    enabled: bool
    profiles: tuple[RankingProfile, ...]
    keys: tuple[QueryVectorKey, ...]
    max_embed_chars: int = Field(gt=0, le=4000)

    @field_validator("keys")
    @classmethod
    def _video_keys(cls, v: tuple[QueryVectorKey, ...]) -> tuple[QueryVectorKey, ...]:
        if any(k not in VIDEO_KEYS for k in v):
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

    @property
    def active(self) -> bool:
        """True when at least one profile and one key are configured and the switch is on."""
        return self.enabled and bool(self.profiles) and bool(self.keys)


def default_video_legs_path() -> Path:
    """``configs/ltr/video_legs.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / VIDEO_LEGS_FILE
        if candidate.is_file():
            return candidate
    raise VideoLegsConfigError(f"configs/ltr/{VIDEO_LEGS_FILE} not found above this module")


def load_video_legs_config(path: Path | str | None = None) -> VideoLegsConfig:
    """Parse and validate the video-legs configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_video_legs_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise VideoLegsConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return VideoLegsConfig.model_validate(raw)
    except ValidationError as exc:
        raise VideoLegsConfigError(f"{target.name} is invalid: {exc}") from exc


@cache
def default_video_legs() -> VideoLegsConfig:
    """The repository's configuration, parsed once per process."""
    return load_video_legs_config()


def video_legs_sha256(cfg: VideoLegsConfig) -> str:
    """sha256 of the canonical JSON of the configuration."""
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def video_legs_applies(cfg: VideoLegsConfig | None, profile: RankingProfile) -> bool:
    """Whether a text query of ``profile`` gets the video legs under ``cfg``."""
    return cfg is not None and cfg.active and profile in cfg.profiles


def with_video_legs(
    plan: ParsedSearchPlan, text: str | None, cfg: VideoLegsConfig | None
) -> ParsedSearchPlan:
    """``plan`` plus the configured ``text_to_video_*`` vectors (the plan itself when none apply).

    Applies when ``cfg`` is active, ``plan.ranking_profile`` is configured and there is something
    to embed (``plan.lexical_query`` or ``text``). The embedded text is ``lexical_query`` when the
    plan has one, else ``text``, in both cases cleaned and cut to ``max_embed_chars`` by the
    orchestrator's ``clean_embed_text`` (control / format characters dropped, whitespace
    collapsed). Keys the plan already carries are kept as they are.
    """
    if cfg is None or not video_legs_applies(cfg, plan.ranking_profile):
        return plan
    embed = clean_embed_text(plan.lexical_query or text or "", cfg.max_embed_chars)
    if not embed:
        return plan
    have = {vq.key for vq in plan.vector_queries}
    added = tuple(VectorQuery(key=k, embed_text=embed) for k in cfg.keys if k not in have)
    if not added:
        return plan
    return plan.model_copy(update={"vector_queries": (*plan.vector_queries, *added)})
