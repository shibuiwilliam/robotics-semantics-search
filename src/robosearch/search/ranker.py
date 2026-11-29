"""`Reranker` Protocol (L4) and the identity default (CLAUDE.md sections 3.1, 3.2 step 4; ADR-0001).

L4 defines this Protocol; L5 (``ltr/ranker.py``) implements it; L6 (``api/``) injects the
implementation into the orchestrator. L4 therefore never imports L5 (PLAN D-001, invariant 8).

Imports only ``robosearch.schemas``, ``robosearch.index.base`` and the standard library / numpy /
pydantic. It MUST NOT import ``robosearch.ltr``, ``robosearch.api`` or ``robosearch.pipeline``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from robosearch.index.base import CandidatePayload
from robosearch.schemas import (
    C_CANON,
    FILTER_ENUM_VALUES,
    FILTERABLE_FIELDS,
    PARAM_TARGET_FEATURES,
    FilterKind,
    ParsedSearchPlan,
    QueryLogRecord,
    QueryVectorKey,
    StorageURI,
    query_hash_of,
)

__all__ = ["IdentityReranker", "QueryContext", "RerankedCandidate", "Reranker"]


def _readonly_f32(array: NDArray[np.floating], *, ndim: int, what: str) -> NDArray[np.float32]:
    """Private, C-contiguous, read-only float32 copy; rejects wrong rank, empty and non-finite."""
    if array.ndim != ndim or array.size == 0:
        raise ValueError(f"{what} must be {ndim}-D and non-empty, got shape {array.shape}")
    out = np.array(array, dtype=np.float32, order="C", copy=True)
    if not bool(np.isfinite(out).all()):
        raise ValueError(f"{what} must be finite")
    out.setflags(write=False)
    return out


def _check_param_target(key: str, value: float | str) -> float | str:
    path = PARAM_TARGET_FEATURES.get(key)
    if path is None:
        raise ValueError(f"unknown param target {key!r}; allowed {sorted(PARAM_TARGET_FEATURES)}")
    kind = FILTERABLE_FIELDS[path]
    if kind is FilterKind.numeric:
        if isinstance(value, (str, bool)) or not math.isfinite(value):
            raise ValueError(f"param target {key!r} needs a finite number, got {value!r}")
        return float(value)
    if not isinstance(value, str):
        raise ValueError(f"param target {key!r} needs a string, got {value!r}")
    if kind is FilterKind.enum and value not in FILTER_ENUM_VALUES[path]:
        raise ValueError(
            f"param target {key!r}: {value!r} is not one of {FILTER_ENUM_VALUES[path]}"
        )
    return value


@dataclass(frozen=True, slots=True, eq=False)
class QueryContext:
    """Per-query inputs of a reranker besides the candidates. Immutable after construction.

    * ``query_vectors`` maps each :class:`QueryVectorKey` to the EXACT query vector used for
      recall. On construction every array is copied into a C-contiguous, READ-ONLY float32 array
      (1-D, non-empty, finite) and the mapping into a plain ``dict``; later changes to the
      caller's arrays or dict do not affect the context, and writing to a stored array raises.
      The L5 implementation logs them (``query_vectors_ref``) so dense features are recomputed
      from them, never from a re-encoded query (CLAUDE.md section 4.6).
    * ``ts_query_waveform`` (read-only property) is derived from ``plan.ts_query_waveform``, the
      single source: a ``(T, C_CANON)`` float32 read-only array of 50 Hz canonical rows, or
      ``None`` when the plan has no waveform.
    * ``param_targets`` are the targets of the ``delta_*`` / ``*_exact`` features. Keys must be
      in ``PARAM_TARGET_FEATURES``; values are typed by the mapped field (finite number, string
      or enum member). Filled by the router/orchestrator: the single value of an ``eq`` filter,
      the midpoint of a closed ``[gte, lte]`` range, or, for query-by-example, the example
      segment's own parameter value (then ``example_segment_id`` is set).

    * ``query_text`` is the natural-language text the query was built from (None for example and
      parameter-only queries); the reranker logs it so judge labels can join on ``query_hash``.

    ``eq=False``: identity comparison and hash (arrays make field-wise equality ambiguous).
    """

    query_id: str
    plan: ParsedSearchPlan
    query_vectors: Mapping[QueryVectorKey, NDArray[np.float32]]
    param_targets: Mapping[str, float | str] = field(default_factory=lambda: {})
    example_segment_id: str | None = None
    query_text: str | None = None
    _waveform: NDArray[np.float32] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.query_id:
            raise ValueError("query_id must be non-empty")
        keys: list[object] = list(self.query_vectors)
        for key in keys:
            if not isinstance(key, QueryVectorKey):
                raise TypeError(f"query_vectors keys must be QueryVectorKey, got {key!r}")
        vectors = {
            key: _readonly_f32(vec, ndim=1, what=f"query vector {key}")
            for key, vec in self.query_vectors.items()
        }
        object.__setattr__(self, "query_vectors", vectors)
        targets = {k: _check_param_target(k, v) for k, v in self.param_targets.items()}
        object.__setattr__(self, "param_targets", targets)
        raw = self.plan.ts_query_waveform
        if raw is not None:
            wave = _readonly_f32(np.asarray(raw), ndim=2, what="ts_query_waveform")
            if wave.shape[1] != C_CANON:
                raise ValueError(
                    f"ts_query_waveform must have {C_CANON} channels, got {wave.shape}"
                )
            object.__setattr__(self, "_waveform", wave)

    @property
    def ts_query_waveform(self) -> NDArray[np.float32] | None:
        """Read-only ``(T, C_CANON)`` float32 view of ``plan.ts_query_waveform`` (or None)."""
        return self._waveform

    def to_log_record(
        self,
        *,
        timestamp: datetime,
        manifest_feature_spec_hash: str,
        model_version: str | None,
        query_vectors_ref: StorageURI | None,
        query_text: str | None = None,
    ) -> QueryLogRecord:
        """Build the replayable per-query log record (written once per query by L5).

        ``query_vectors_ref`` is required when ``query_vectors`` is non-empty (the vectors must
        be persisted for replay). ``ranking_profile`` is taken from the plan; ``query_hash`` is
        derived from ``query_text`` when given.
        """
        if self.query_vectors and query_vectors_ref is None:
            raise ValueError("query_vectors_ref is required when query_vectors is non-empty")
        if query_text is None:
            query_text = self.query_text
        return QueryLogRecord(
            query_id=self.query_id,
            timestamp=timestamp,
            ranking_profile=self.plan.ranking_profile,
            plan=self.plan,
            vector_keys=tuple(self.query_vectors),
            query_vectors_ref=query_vectors_ref,
            param_targets={
                k: v if isinstance(v, str) else float(v) for k, v in self.param_targets.items()
            },
            example_segment_id=self.example_segment_id,
            query_text=query_text,
            query_hash=None if query_text is None else query_hash_of(query_text),
            manifest_feature_spec_hash=manifest_feature_spec_hash,
            model_version=model_version,
        )


@dataclass(frozen=True, slots=True)
class RerankedCandidate:
    """A scored candidate; ``score`` is finite. ``features`` is None for rerankers with none."""

    candidate_id: str  # the segment_id
    score: float
    features: dict[str, float] | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("candidate_id must be non-empty")
        if not math.isfinite(self.score):
            raise ValueError(f"score must be finite, got {self.score}")


@runtime_checkable
class Reranker(Protocol):
    """Scores the fused candidate set (CLAUDE.md section 3.2 step 4)."""

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        """Score ALL ``candidates`` and return them sorted by descending score.

        Every input candidate appears exactly once in the output (none dropped, none added);
        duplicate candidate ids in the input are an error (``ValueError``). Ties are broken by
        RRF position (``rrf_score`` descending, as in ADR-0009 D1.5), then by ascending
        ``candidate_id`` so output is deterministic. The implementation owns feature
        computation (``ltr/features.py`` is the only mapper from raw measurements to feature
        values) and feature logging. DTW results are already attached to the candidates
        (``ts_match``) by the L4 orchestrator. The position of a candidate in this output is the
        logged ``rank_pre_postprocess`` (1-based). Per-episode Temporal IoU NMS and MMR happen
        AFTER reranking in ``search/postprocess.py``.

        One ``model_version`` per call (ADR-0013 D-11): every returned candidate carries the
        SAME ``model_version``, the version that scored this query (``None``: not model-scored,
        e.g. the RRF order). Mixed values are a contract error of the implementation; the L4
        orchestrator reports the common value as the query's ``model_version``. The same value
        goes into the query's logs, so it may differ between queries (A/B) but not within one.
        """
        ...

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        """Receive the final displayed order after NMS/MMR (top-K, best first).

        Called once per query by the orchestrator so the implementation can complete its feature
        log with ``rank_displayed`` (IPW uses the displayed rank); candidates absent from
        ``displayed_ids`` were removed by NMS/MMR or cut off, and get ``rank_displayed = None``.

        ``finalize`` may never be called (a crash, a cancelled request): implementations MUST
        tolerate that, keeping any per-query pending state bounded (a size cap and a TTL) and
        flushing or dropping it on expiry.

        An implementation that dispatches between several rankers (the A/B wrapper) MUST send
        ``finalize`` to the one whose ``rerank`` served the query, derived as a pure function of
        ``ctx`` (``query_id``, ``plan.ranking_profile``), without per-query routing state.
        """
        ...


class IdentityReranker:
    """Keeps the RRF order: ``rrf_score`` descending, ties by ``segment_id``. Phase-2 default."""

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        ids = [c.segment.segment_id for c in candidates]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate candidate ids: {dupes}")
        ordered = sorted(candidates, key=lambda c: (-c.rrf_score, c.segment.segment_id))
        return [RerankedCandidate(c.segment.segment_id, c.rrf_score) for c in ordered]

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        return None
