"""Recall/rerank value types: `ScoredId`, `TsMatch`, `CandidatePayload`, `CandidateInputs`.

Moved to L1 so that the feature log (``schemas/feature_log.py``) can persist exactly what the
reranker saw (CLAUDE.md 3.2 step 4, invariant 6).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, field_validator, model_validator

from .channels import LegId, parse_leg_id
from .episode import NonEmptyStr
from .raw import CANONICAL_CHANNELS, DERIVED_CHANNELS, SaxField
from .segment import SegmentDocument

Rank = Annotated[int, Field(ge=1)]

_MEASURED_CHANNELS = frozenset(CANONICAL_CHANNELS) | frozenset(DERIVED_CHANNELS)

BM25F_COMPONENTS: Final[tuple[str, ...]] = ("task", "events", "caption", "entities")
"""Per-field BM25F scores a backend may report (field boosts task > events > caption,
CLAUDE.md 4.5); ``entities`` is ``mjcf_entities``."""

SAX_COMPONENT_KEY: Final[dict[SaxField, str]] = {
    SaxField.force: "sax_force",
    SaxField.slip: "sax_slip",
    SaxField.torque: "sax_torque",
    SaxField.ee_vel: "sax_ee_vel",
}
"""Component key a ``sax_ngram`` leg reports for each SAX field."""

COMPONENT_KEYS: Final[frozenset[str]] = frozenset(BM25F_COMPONENTS) | frozenset(
    SAX_COMPONENT_KEY.values()
)
"""The closed vocabulary of score-component keys (typos are rejected)."""


def _check_component_keys(keys: Iterable[str], where: str) -> None:
    unknown = sorted(set(keys) - COMPONENT_KEYS)
    if unknown:
        raise ValueError(
            f"{where}: unknown component keys {unknown}; allowed {sorted(COMPONENT_KEYS)}"
        )


class ScoredId(BaseModel):
    """One recall hit: a segment id and the channel-specific score (higher is better).

    ``components`` documents raw per-field scores behind ``score``; keys must come from the
    closed vocabulary ``BM25F_COMPONENTS`` plus ``SAX_COMPONENT_KEY`` values; values are finite.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: NonEmptyStr
    score: FiniteFloat
    components: Mapping[str, FiniteFloat] = Field(default_factory=lambda: {})

    @field_validator("components")
    @classmethod
    def _known_components(cls, v: Mapping[str, float]) -> Mapping[str, float]:
        _check_component_keys(v, "components")
        return v


class TsMatch(BaseModel):
    """Result of exact Subsequence DTW on one candidate (CLAUDE.md section 4.6, layer C).

    ``match_start_sec`` / ``match_end_sec`` are seconds FROM EPISODE START. ``channel_distances``
    and ``xcorr_peak`` are raw per-channel measurements keyed by canonical channel name (see
    ``raw.CANONICAL_CHANNELS`` / ``raw.DERIVED_CHANNELS``); only ``ltr/features.py`` maps
    measurements to feature values (invariant 6).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    distance: FiniteFloat = Field(ge=0.0)  # normalized DTW distance, lower is better
    match_start_sec: FiniteFloat = Field(ge=0.0)
    match_end_sec: FiniteFloat
    channel_distances: Mapping[str, FiniteFloat] = Field(default_factory=lambda: {})
    xcorr_peak: Mapping[str, FiniteFloat] = Field(default_factory=lambda: {})

    @field_validator("channel_distances", "xcorr_peak")
    @classmethod
    def _known_channels(cls, v: Mapping[str, float]) -> Mapping[str, float]:
        unknown = sorted(set(v) - _MEASURED_CHANNELS)
        if unknown:
            raise ValueError(f"unknown canonical channel names: {unknown}")
        return v

    @model_validator(mode="after")
    def _ordered(self) -> TsMatch:
        if self.match_end_sec <= self.match_start_sec:
            raise ValueError("match_end_sec must be greater than match_start_sec")
        return self


def _check_legs(
    scores: Mapping[str, float],
    ranks: Mapping[str, int],
    components: Mapping[str, Mapping[str, float]],
) -> None:
    if set(scores) != set(ranks):
        raise ValueError("channel_scores and channel_ranks must have the same channels")
    stray = sorted(set(components) - set(scores))
    if stray:
        raise ValueError(f"channel_components keys must be a subset of channel_scores: {stray}")
    for leg, comps in components.items():
        _check_component_keys(comps, f"channel_components[{leg}]")


def _distinct_channels(ranks: Mapping[str, int]) -> int:
    return len({parse_leg_id(leg)[0] for leg in ranks})


class CandidateInputs(BaseModel):
    """The document-independent inputs a reranker saw for one candidate (what gets logged).

    ``channel_scores`` / ``channel_ranks`` are keyed by recall-leg id (``RecallRequest.leg_id``,
    grammar ``channel`` or ``channel:QueryVectorKey``) and must have the same keys.
    ``channel_components`` carries ``ScoredId.components`` per leg (keys a subset of
    ``channel_scores``; component vocabulary ``BM25F_COMPONENTS`` / ``SAX_COMPONENT_KEY``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: NonEmptyStr
    channel_scores: dict[LegId, FiniteFloat] = Field(default_factory=lambda: {})
    channel_ranks: dict[LegId, Rank] = Field(default_factory=lambda: {})
    channel_components: dict[LegId, dict[str, FiniteFloat]] = Field(default_factory=lambda: {})
    rrf_score: FiniteFloat = 0.0
    ts_match: TsMatch | None = None

    @model_validator(mode="after")
    def _same_channels(self) -> CandidateInputs:
        _check_legs(self.channel_scores, self.channel_ranks, self.channel_components)
        return self

    @property
    def channel_hit_count(self) -> int:
        """Number of DISTINCT recall channels (not legs) that returned this document."""
        return _distinct_channels(self.channel_ranks)


class CandidatePayload(BaseModel):
    """A hydrated candidate handed to the reranker (CLAUDE.md section 3.2 step 4).

    Built by the L4 orchestrator: ``channel_scores`` / ``channel_ranks`` come from the recall
    legs that returned the document (1-based ranks, keyed by leg id string), ``channel_components``
    from ``ScoredId.components`` of those legs, ``rrf_score`` from
    fusion, and ``ts_match`` from the DTW reranker when a query waveform exists. The two channel
    dicts must have the same keys. The ``has_*`` / ``channel_hit_count`` properties are derived
    from the data, so they cannot drift from it; they feed the presence-flag features of the LTR
    (PLAN D-004).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment: SegmentDocument
    channel_scores: dict[LegId, FiniteFloat] = Field(default_factory=lambda: {})
    channel_ranks: dict[LegId, Rank] = Field(default_factory=lambda: {})
    channel_components: dict[LegId, dict[str, FiniteFloat]] = Field(default_factory=lambda: {})
    rrf_score: FiniteFloat = 0.0
    ts_match: TsMatch | None = None

    @model_validator(mode="after")
    def _same_channels(self) -> CandidatePayload:
        _check_legs(self.channel_scores, self.channel_ranks, self.channel_components)
        return self

    @property
    def segment_id(self) -> str:
        return self.segment.segment_id

    @property
    def channel_hit_count(self) -> int:
        """Number of DISTINCT recall channels that returned this document (legs of the same
        channel, e.g. text and example-text ANN queries, count once)."""
        return _distinct_channels(self.channel_ranks)

    @property
    def has_video_emb(self) -> bool:
        """True if the segment has a wrist OR a third-person video embedding.

        A single-camera segment therefore has the flag set while the other camera's cosine
        feature is legitimately 0.0.
        """
        vectors = self.segment.vectors
        return vectors.video_emb_wrist is not None or vectors.video_emb_third_person is not None

    @property
    def has_robot_emb(self) -> bool:
        """True if the segment has a robot-specific motion embedding."""
        return self.segment.vectors.motion_sensor_emb_robot is not None

    @property
    def has_dtw(self) -> bool:
        """True if a DTW result was computed for this candidate."""
        return self.ts_match is not None

    def inputs(self) -> CandidateInputs:
        """The loggable subset (no document body)."""
        return CandidateInputs(
            segment_id=self.segment_id,
            channel_scores=dict(self.channel_scores),
            channel_ranks=dict(self.channel_ranks),
            channel_components={k: dict(v) for k, v in self.channel_components.items()},
            rrf_score=self.rrf_score,
            ts_match=self.ts_match,
        )


class FeedReport(BaseModel):
    """Outcome of one ``IndexBackend.feed`` call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_docs: int = Field(ge=0)  # documents successfully written
    n_failed: int = Field(default=0, ge=0)
    errors: tuple[str, ...] = ()  # one human-readable message per failed document
