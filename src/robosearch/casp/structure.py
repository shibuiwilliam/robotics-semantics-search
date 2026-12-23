"""The structure reader of CaSP (ADR-0024 D-4): the segment documents of ONE episode, by start time.

The catalog's segment table is empty in every lake (the pipeline never calls ``append_segments``),
so the documents come from the index: **one** ``param_only`` recall whose only filter is
``episode_id == <id>`` (an exact hard filter applied before top-k) with ``k`` = the per-episode
cap (default 512), then a ``fetch`` of the hits. This is the precedent of
``agentic/wiring.py:IndexBackedCatalog.segments_of``.

This is the ONLY ``.recall(`` call site in ``casp/`` (an ``ast`` test enforces it): it returns
documents ordered by ``(start_sec, segment_id)``, never scores or a ranking, so invariant 7 (NMS
before any top-K on a segment ranking) is not engaged. Segment rankings come from the orchestrator
only. The backend is injected and typed by the minimal :class:`StructureBackend` Protocol
(``recall`` and ``fetch``), which every ``IndexBackend`` satisfies; nothing here feeds, deletes or
opens an index.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Protocol

from robosearch.schemas import (
    ParsedSearchPlan,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    ScoredId,
    SegmentDocument,
)

__all__ = ["MAX_SEGMENTS_PER_EPISODE", "IndexStructureReader", "StructureBackend"]

MAX_SEGMENTS_PER_EPISODE: Final[int] = 512
"""Upper bound of the segments read for one episode (an episode has tens of segments)."""


class StructureBackend(Protocol):
    """The two read methods of an ``IndexBackend`` that the structure reader uses."""

    def recall(self, request: RecallRequest) -> Sequence[ScoredId]: ...

    def fetch(self, segment_ids: Sequence[str]) -> Sequence[SegmentDocument]: ...


class IndexStructureReader:
    """``casp.base.StructureReader`` over an index backend (read-only).

    ``truncated_episodes`` lists the episodes for which the recall returned the full cap (their
    structure may be incomplete); it is information for the host, not an error.
    """

    def __init__(
        self, backend: StructureBackend, *, max_segments: int = MAX_SEGMENTS_PER_EPISODE
    ) -> None:
        if max_segments < 1:
            raise ValueError("max_segments must be >= 1")
        self._backend = backend
        self._max = max_segments
        self.truncated_episodes: set[str] = set()

    def segments_of(self, episode_id: str) -> tuple[SegmentDocument, ...]:
        """The segment documents of ``episode_id`` ordered by ``(start_sec, segment_id)``; an
        unknown episode gives an empty tuple."""
        plan = ParsedSearchPlan(hard_filters=(RangeFilter(field="episode_id", eq=episode_id),))
        hits = self._backend.recall(
            RecallRequest(channel=RecallChannel.param_only, k=self._max, plan=plan)
        )
        if len(hits) >= self._max:
            self.truncated_episodes.add(episode_id)
        docs = self._backend.fetch([h.segment_id for h in hits])
        mine = [d for d in docs if d.episode_id == episode_id]
        return tuple(sorted(mine, key=lambda d: (d.start_sec, d.segment_id)))
