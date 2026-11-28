"""Replayable serving logs: `QueryLogRecord` + `FeatureLog` (CLAUDE.md 3.2 step 4, 4.6).

Training reads exactly these records: the query side is logged once per query, the candidate
side once per (query, candidate). Dense features are recomputed from the logged query vectors
(``query_vectors_ref``), never re-encoded.
"""

from __future__ import annotations

import hashlib
import math
import unicodedata
from collections.abc import Mapping
from typing import Final

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictStr,
    model_validator,
)

from .candidates import CandidateInputs
from .channels import QueryVectorKey
from .episode import NonEmptyStr, Sha256Hex
from .ltr import PARAM_TARGET_FEATURES, FeatureMap, RankingProfile
from .search import FILTER_ENUM_VALUES, FILTERABLE_FIELDS, FilterKind, ParsedSearchPlan
from .uri import StorageURI

INT32_MAX: Final[int] = 2**31 - 1


def normalize_query_text(text: str) -> str:
    """Canonical form of a query text: NFKC, case-folded, whitespace collapsed and stripped."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def query_hash_of(text: str) -> str:
    """sha256 hex of the normalised text; judge labels key on ``(query_hash, segment_id)``."""
    return hashlib.sha256(normalize_query_text(text).encode("utf-8")).hexdigest()


class QueryLogRecord(BaseModel):
    """Everything about a query needed to replay feature computation offline.

    ``param_targets`` keys come from ``PARAM_TARGET_FEATURES`` and values are typed by the kind
    of the mapped filterable field (finite number, str, or an enum member value).
    ``query_vectors_ref`` is required whenever ``vector_keys`` is non-empty.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: NonEmptyStr
    timestamp: AwareDatetime
    ranking_profile: RankingProfile
    plan: ParsedSearchPlan
    vector_keys: tuple[QueryVectorKey, ...] = ()
    query_vectors_ref: StorageURI | None = None
    param_targets: Mapping[str, StrictFloat | StrictStr] = Field(default_factory=lambda: {})
    example_segment_id: NonEmptyStr | None = None
    query_text: NonEmptyStr | None = None
    query_hash: Sha256Hex | None = None
    manifest_feature_spec_hash: Sha256Hex
    model_version: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _replayable(self) -> QueryLogRecord:
        if self.ranking_profile != self.plan.ranking_profile:
            raise ValueError("ranking_profile must equal plan.ranking_profile")
        if len(set(self.vector_keys)) != len(self.vector_keys):
            raise ValueError("vector_keys must be unique")
        if self.vector_keys and self.query_vectors_ref is None:
            raise ValueError("query_vectors_ref is required when vector_keys is non-empty")
        if (
            self.query_text is not None
            and self.query_hash is not None
            and self.query_hash != query_hash_of(self.query_text)
        ):
            raise ValueError("query_hash does not match sha256 of the normalised query_text")
        for key, value in self.param_targets.items():
            path = PARAM_TARGET_FEATURES.get(key)
            if path is None:
                raise ValueError(
                    f"unknown param target {key!r}; allowed {sorted(PARAM_TARGET_FEATURES)}"
                )
            kind = FILTERABLE_FIELDS[path]
            if kind is FilterKind.numeric:
                if isinstance(value, str) or not math.isfinite(value):
                    raise ValueError(f"param target {key!r} needs a finite number, got {value!r}")
            elif not isinstance(value, str):
                raise ValueError(f"param target {key!r} needs a string, got {value!r}")
            elif kind is FilterKind.enum and value not in FILTER_ENUM_VALUES[path]:
                allowed = sorted(FILTER_ENUM_VALUES[path])
                raise ValueError(f"param target {key!r}: {value!r} is not one of {allowed}")
        return self


class FeatureLog(BaseModel):
    """One logged candidate impression.

    ``rank_pre_postprocess`` is the 1-based rank after scoring, before NMS/MMR;
    ``rank_displayed`` is the rank after NMS/MMR (``None`` if the candidate was removed).
    Inverse-propensity weights (IPW) use ``rank_displayed``. ``features`` is validated against
    ``FEATURE_SPEC`` and cross-checked with ``candidate``: ``has_dtw`` is 1.0 iff a ``ts_match``
    is present, ``channel_hit_count`` equals the number of DISTINCT channels in
    ``candidate.channel_ranks`` and ``rrf_rank_score`` equals ``candidate.rrf_score``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_id: NonEmptyStr
    ranking_profile: RankingProfile
    candidate_id: NonEmptyStr
    features: FeatureMap
    rank_pre_postprocess: int = Field(ge=1, le=INT32_MAX)
    rank_displayed: int | None = Field(default=None, ge=1, le=INT32_MAX)
    candidate: CandidateInputs
    model_version: NonEmptyStr | None = None
    timestamp: AwareDatetime

    @model_validator(mode="after")
    def _candidate_matches(self) -> FeatureLog:
        if self.candidate.segment_id != self.candidate_id:
            raise ValueError("candidate.segment_id must equal candidate_id")
        has_dtw = self.candidate.ts_match is not None
        if (self.features["has_dtw"] == 1.0) != has_dtw:
            raise ValueError("features['has_dtw'] disagrees with candidate.ts_match")
        if self.features["channel_hit_count"] != float(self.candidate.channel_hit_count):
            raise ValueError("features['channel_hit_count'] != distinct channels in candidate")
        if self.features["rrf_rank_score"] != self.candidate.rrf_score:
            raise ValueError("features['rrf_rank_score'] != candidate.rrf_score")
        return self
