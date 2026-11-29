"""`LocalBackendConfig`: tunables of the local backend (defaults per ADR-0002)."""

from __future__ import annotations

import math
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from robosearch.schemas import BM25F_COMPONENTS

DEFAULT_FIELD_BOOSTS: dict[str, float] = {
    "task": 3.0,
    "events": 2.0,
    "caption": 1.0,
    "entities": 1.0,
}
"""BM25F field boosts (CLAUDE.md 4.5: task > events > caption); ``caption`` covers both the
English and the (pre-tokenized) Japanese caption field."""


class LocalBackendConfig(BaseModel):
    """Configuration of :class:`~robosearch.index.local_backend.LocalIndexBackend`.

    Field boosts are configuration, not constants (ADR-0002 decision 2). The remaining knobs trade
    memory against speed and never change results.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_boosts: Mapping[str, float] = Field(default_factory=lambda: dict(DEFAULT_FIELD_BOOSTS))
    vector_chunk_rows: int = Field(default=32_768, ge=64)
    """Rows per float32 matmul chunk of the exact vector scan."""
    max_unordered_event_tokens: int = Field(default=8, ge=1, le=12)
    """``EventQuery(ordered=False)`` runs a 2^m subset DP; longer queries raise ``ValueError``."""
    tantivy_heap_bytes: int = Field(default=64_000_000, ge=15_000_000)
    compact_dead_fraction: float = Field(default=0.5, gt=0.0, le=1.0)
    compact_min_dead_rows: int = Field(default=10_000, ge=1)
    """At open the index is compacted (ordinals renumbered, tantivy rebuilt) when the dead rows
    left by upserts and deletes exceed both thresholds."""
    exact_stats_max_docs: int = Field(default=5_000, ge=0)
    stats_rebuild_dead_fraction: float = Field(default=0.05, gt=0.0, le=1.0)
    """BM25 statistics (document frequencies, field-length averages) keep soft-deleted and replaced
    documents until tantivy merges them away, which tantivy does not do for deletes alone. After a
    write that deleted or replaced documents the lexical index is therefore rebuilt from DuckDB
    (exact statistics, equal to a fresh build) when at most ``exact_stats_max_docs`` documents are
    alive, or when the documents retired since the last rebuild reach
    ``stats_rebuild_dead_fraction`` of the alive ones; in between, bm25f / sax_ngram scores
    drift by a bounded amount (see the module docstring of ``local_backend``). Set
    ``exact_stats_max_docs=0`` and the fraction to 1.0 to never rebuild at write time (membership
    stays exact)."""
    duckdb_threads: int = Field(default=2, ge=1)
    duckdb_memory_limit: str = Field(
        default="128MB", pattern=r"^\d+(\.\d+)?\s*(KB|MB|GB|KiB|MiB|GiB)$"
    )
    """DuckDB buffer pool cap: table blocks scanned at open are evicted instead of staying
    resident next to the in-memory copy (measured at 200k x 256d: 1.4 GB -> 0.9 GB open)."""
    large_tie_group: int = Field(default=2_000, ge=1)
    """Tie groups at the top-k boundary larger than this use the cached segment-id rank."""

    @field_validator("field_boosts")
    @classmethod
    def _boosts_cover_components(cls, v: Mapping[str, float]) -> Mapping[str, float]:
        if set(v) != set(BM25F_COMPONENTS):
            raise ValueError(f"field_boosts keys must be exactly {sorted(BM25F_COMPONENTS)}")
        for name, boost in v.items():
            if not math.isfinite(boost) or boost <= 0.0:
                raise ValueError(f"field_boosts[{name!r}] must be a positive finite number")
        return dict(v)
