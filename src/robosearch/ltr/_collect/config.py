"""Typed, validated loader of ``configs/ltr/collect.yaml`` (training-frame collection)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

__all__ = [
    "CollectConfig",
    "CollectConfigError",
    "ReplayConfig",
    "config_sha256",
    "default_collect_config_path",
    "identity_sha256",
    "load_collect_config",
]

COLLECT_FILE: Final[str] = "collect.yaml"
PosFloat = Annotated[FiniteFloat, Field(gt=0.0)]


class CollectConfigError(ValueError):
    """``collect.yaml`` is invalid (messages carry no filesystem paths)."""


class ReplayConfig(BaseModel):
    """The training-serving parity sample of ``verify_frames``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sample_rows: int = Field(ge=1)
    sample_queries: int = Field(ge=1)
    seed: int = Field(ge=0)
    tolerance: PosFloat


class CollectConfig(BaseModel):
    """Every knob of the collection run (see ``configs/ltr/collect.yaml``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    corpus: str = Field(min_length=1)
    index_name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    queries_per_profile: int = Field(ge=1)
    checkpoint_every: int = Field(ge=1)
    flush_timeout_sec: PosFloat
    log_root: str = Field(min_length=1)
    labels_root: str = Field(min_length=1)
    frames_root: str = Field(min_length=1)
    max_excluded_share: Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
    dtw_prewarm: bool
    replay: ReplayConfig


def default_collect_config_path() -> Path:
    """``configs/ltr/collect.yaml`` of the repository containing this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "ltr" / COLLECT_FILE
        if candidate.is_file():
            return candidate
    raise CollectConfigError(f"configs/ltr/{COLLECT_FILE} not found above this module")


def load_collect_config(path: Path | str | None = None) -> CollectConfig:
    """Parse and validate the collection configuration (default: the repository's)."""
    target = Path(path) if path is not None else default_collect_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise CollectConfigError(f"cannot read {target.name}: {exc}") from exc
    try:
        return CollectConfig.model_validate(raw)
    except ValidationError as exc:
        raise CollectConfigError(f"{target.name} is invalid: {exc}") from exc


def config_sha256(cfg: CollectConfig) -> str:
    """sha256 of the canonical JSON of the configuration."""
    blob = json.dumps(cfg.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def identity_sha256(cfg: CollectConfig, video_legs_sha: str | None = None) -> str:
    """sha256 of the fields that define WHICH queries a run collects (resume compatibility).

    Durability / verification knobs (``checkpoint_every``, ``replay``, ...) may change between a run
    and its resume; the corpus, the index, the Tier 1 seed and the query count may not.
    ``video_legs_sha`` (the sha256 of an ACTIVE ``video_legs.yaml``, B-30) is part of the identity
    because it changes which legs ran and so the logged features; ``None`` (legs off) leaves the
    identity of earlier runs unchanged.
    """
    ident: dict[str, object] = {
        "version": cfg.version,
        "corpus": cfg.corpus,
        "index_name": cfg.index_name,
        "seed": cfg.seed,
        "queries_per_profile": cfg.queries_per_profile,
    }
    if video_legs_sha is not None:
        ident["video_legs"] = video_legs_sha
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()
