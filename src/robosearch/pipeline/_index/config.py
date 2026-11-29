"""Typed ``configs/pipeline/indexer.yaml`` (stage options only; NO model ids, NO dims).

Embedding behaviour (pooling mode, text template, window rules) is ``configs/pipeline/
embedders.yaml``; the model@revision/dims of the vector spaces come from ``configs/providers.yaml``.
Both are part of the index build identity (see :func:`index_identity`): changing them against an
existing index is refused (embedding spaces are never mixed, invariant 12).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
)

from robosearch.pipeline._embed.config import EmbeddersConfig
from robosearch.schemas.index import VectorFieldManifest
from robosearch.schemas.segment import SegmentType

__all__ = [
    "DEFAULT_INDEXER_CONFIG_PATH",
    "IndexerConfig",
    "index_identity",
    "load_indexer_config",
]


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above indexer config")


DEFAULT_INDEXER_CONFIG_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "indexer.yaml"


class IndexerConfig(BaseModel):
    """``configs/pipeline/indexer.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_types: tuple[SegmentType, ...] = (
        SegmentType.sliding_2s,
        SegmentType.sliding_6s,
        SegmentType.event_phase,
    )
    """Segment families fed to the index (a subset of what the annotate stage produced)."""
    episodes_per_batch: StrictInt = Field(default=8, ge=1)
    """Episodes embedded and fed together; the ledger still advances per episode. The local
    backend has a ~0.1 s per-feed floor (ADR-0002), so a batch amortises it."""
    claim_ttl_sec: FiniteFloat = Field(default=1800.0, gt=0.0)
    max_attempts: StrictInt = Field(default=3, ge=1)
    max_reported_errors: StrictInt = Field(default=20, ge=0)

    @field_validator("segment_types")
    @classmethod
    def _unique(cls, v: tuple[SegmentType, ...]) -> tuple[SegmentType, ...]:
        if not v or len(set(v)) != len(v):
            raise ValueError("segment_types must be a non-empty list without duplicates")
        return v


def load_indexer_config(path: str | Path = DEFAULT_INDEXER_CONFIG_PATH) -> IndexerConfig:
    """Parse and validate an indexer YAML (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return IndexerConfig.model_validate(cast("Mapping[str, object]", raw))


def index_identity(
    *,
    index_name: str,
    schema_version: int,
    feature_spec_hash: str,
    vector_fields: Sequence[VectorFieldManifest],
    embedders: EmbeddersConfig,
    annotation_config_sha256: str,
    config: IndexerConfig,
    embedding_options_sha256: str,
) -> dict[str, JsonValue]:
    """Everything that decides what an index holds, as a JSON mapping.

    The ledger of an index (``index-<name>`` stage manifest) is keyed by it: opening an existing
    ledger with another identity is refused. ``episodes_per_batch`` and the claim/retry knobs are
    performance options and deliberately NOT part of it. ``embedding_options_sha256`` is the
    digest of the whitelisted embedding-affecting provider options (prefixes, pooling, max
    length; see ``_embed.integrity.embedding_options_digest``): they change the vectors without
    changing ``model@revision``/dims, so a change makes the ledger stale (full re-embed).
    """
    return {
        "index_name": index_name,
        "schema_version": schema_version,
        "feature_spec_hash": feature_spec_hash,
        "vector_fields": cast("JsonValue", [v.model_dump(mode="json") for v in vector_fields]),
        "embedders": cast("JsonValue", embedders.model_dump(mode="json")),
        "annotation_config_sha256": annotation_config_sha256,
        "embedding_options_sha256": embedding_options_sha256,
        "segment_types": [t.value for t in config.segment_types],
    }
