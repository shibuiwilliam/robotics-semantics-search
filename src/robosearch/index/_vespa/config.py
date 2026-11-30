"""`VespaBackendConfig`: tunables of the Vespa backend (ADR-0014)."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from robosearch.index._local.config import DEFAULT_FIELD_BOOSTS
from robosearch.schemas import BM25F_COMPONENTS

from .layout import MAX_HITS

__all__ = ["MAX_WRITE_CHUNK", "VespaBackendConfig"]

MAX_WRITE_CHUNK = 64
"""Most documents written while recalls and fetches are held back."""


class VespaBackendConfig(BaseModel):
    """Configuration of :class:`~robosearch.index.vespa_backend.VespaIndexBackend`.

    Only ``field_boosts`` changes scores; the endpoints come from ``Settings``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field_boosts: Mapping[str, float] = Field(default_factory=lambda: dict(DEFAULT_FIELD_BOOSTS))
    """BM25F field boosts, the same defaults as the local backend."""
    max_unordered_event_tokens: int = Field(default=8, ge=1, le=12)
    """``EventQuery(ordered=False)`` runs a 2^m subset DP; longer queries raise ``ValueError``."""
    max_event_candidates: int = Field(default=200_000, ge=1, le=MAX_HITS)
    """``event_phrase`` transfers every candidate; more than this raises (never truncated)."""
    max_ann_candidates: int = Field(default=200_000, ge=1, le=MAX_HITS)
    """An ANN recall rescores every document whose server score is within the error margin of the
    k-th best; when such a plateau needs more than this many candidates the recall raises."""
    query_timeout_sec: float = Field(default=60.0, gt=0.0, le=600.0)
    """Server-side timeout of one query; a query that exceeds it fails as a whole."""
    io_threads: int = Field(default=8, ge=1, le=64)
    """Concurrent requests of one backend (puts, gets, deletes, count queries)."""
    write_chunk_docs: int = Field(default=MAX_WRITE_CHUNK, ge=1, le=MAX_WRITE_CHUNK)
    connection_retries: int = Field(default=3, ge=0, le=10)
    """Retries of a request on a connection error or a 429 answer."""

    @field_validator("field_boosts")
    @classmethod
    def _boosts_cover_components(cls, v: Mapping[str, float]) -> Mapping[str, float]:
        if set(v) != set(BM25F_COMPONENTS):
            raise ValueError(f"field_boosts keys must be exactly {sorted(BM25F_COMPONENTS)}")
        for name, boost in v.items():
            # the server corrupts a subnormal query value
            if not math.isfinite(boost) or boost < sys.float_info.min:
                raise ValueError(
                    f"field_boosts[{name!r}] must be a positive, finite, normal number"
                )
        return dict(v)
