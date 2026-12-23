"""Protocols of Code as Search Policies (ADR-0024 D-3, D-4, D-5; lite iteration D-13).

Sibling of ``api`` and ``agentic`` in the layer line ``api | agentic | casp``. This module imports
only ``robosearch.schemas`` and the standard library (contracts C14 and C15; ``settings`` and
``providers.base`` are allowed but not needed here: the generator Protocol ``PolicyGenerator``
lives in ``robosearch.providers.base``). It implements nothing: the SDK, the runtime and the
interpreter (dev-api), the facade of ``casp/host.py`` and the CLI wiring meet at these Protocols.

* :class:`CatalogReader` is the READ side of the catalog (episode rows). A write-capable
  ``Catalog`` is never handed to the SDK; ``cli_casp`` hands over a read-only facade.
* :class:`StructureReader` reads the segment documents of ONE episode (the catalog's segment table
  is empty in every lake): one ``param_only`` recall filtered by ``episode_id`` plus a fetch. It
  is the only ``.recall(`` call site in ``casp/`` and returns documents, never a ranking.
* :class:`SearchPrimitiveHost` reaches the orchestrator (``ctx.search``, ``ctx.similar``): segment
  rankings come only through it, so Temporal IoU NMS has already run (invariant 7). The injected
  reranker has no feature logger (nothing is logged by a CaSP search).
* :class:`TraceSink` is the append-only, fsynced trace journal of a run.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

from robosearch.schemas import (
    CandidatePayload,
    EpisodeRecord,
    EventQuery,
    EvidencePins,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    TraceEvent,
    VariationRequest,
)

__all__ = [
    "CatalogReader",
    "HostSearchResult",
    "SearchPrimitiveHost",
    "StructureReader",
    "TraceSink",
    "WithinMode",
]

WithinMode = Literal["none", "hard_filter", "post_filter"]
"""How a ``within`` set was applied: ``none`` (not given), ``hard_filter`` (an exact
``episode_id``/``segment_id`` ``in`` filter before top-k), ``post_filter`` (``candidate_filter``
on the fused top 300: may return fewer hits than asked, even none; ADR-0024 D-4)."""


@runtime_checkable
class CatalogReader(Protocol):
    """Read-only episode access, pinned to one corpus ``run_id`` by the caller.

    Mirrors the read methods of ``storage.catalog.Catalog`` (which satisfies it structurally);
    no append, delete or segment-table method is part of the Protocol. ``query_episodes`` filters
    on ``episode_id`` and ``params.*`` only; facets that live in ``controller_params`` are filtered
    client-side on the snapshot the SDK loads once per run.
    """

    def get_episode(self, episode_id: str) -> EpisodeRecord | None: ...

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> Sequence[EpisodeRecord]:
        """Episodes matching all ``filters``, ordered by ``episode_id``."""
        ...

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int: ...


@runtime_checkable
class StructureReader(Protocol):
    """Segment documents of one episode (phases, ordered event tokens, stored intervals).

    Returns the documents ordered by ``start_sec`` (at most the host's per-episode cap, default
    512); an unknown episode returns an empty sequence. Read-only; no scores, no ranking.
    """

    def segments_of(self, episode_id: str) -> Sequence[SegmentDocument]: ...


@dataclass(frozen=True, slots=True)
class HostSearchResult:
    """One search of the orchestrator as the SDK needs it (a ``SegmentSet`` carries the payloads).

    ``candidates`` and ``scores`` are the displayed list, best first, AFTER Temporal IoU NMS,
    result shaping and the top-K cut (so the set is ``nms_clean``); ``n_fused`` counts the fused
    hits that entered hydration and ``n_fused_before_filter`` the fused top-N before a
    ``post_filter`` (equal otherwise). ``within_mode`` says how ``within`` was applied.
    """

    query_id: str
    candidates: tuple[CandidatePayload, ...]
    scores: tuple[float, ...]
    n_fused: int
    n_fused_before_filter: int
    within_mode: WithinMode = "none"

    def __post_init__(self) -> None:
        if len(self.candidates) != len(self.scores):
            raise ValueError("candidates and scores must have the same length")


@runtime_checkable
class SearchPrimitiveHost(Protocol):
    """The data plane behind ``ctx.search`` and ``ctx.similar`` (and the corpus identity).

    Implemented by ``casp/host.py`` over the injected ``SearchOrchestrator`` (built by
    ``cli_casp`` with the serving reranker and ``logger=None``). Both searches are non-exhaustive
    (200 per leg, 300 fused) and ``top_k`` is at most ``CASP_SEARCH_MAX_TOP_K``. At most one of
    ``within_episode_ids`` and ``within_segment_ids`` is given. No ``recall``, ``feed`` or other
    write or raw-ranking method is part of this Protocol.
    """

    @property
    def index_name(self) -> str:
        """Name of the open index (the key of the registry's per-index availability)."""
        ...

    @property
    def embedders_available(self) -> bool:
        """False for a ``--no-embedders`` run: the vector legs are then ``unavailable``."""
        ...

    def pins(self) -> EvidencePins:
        """Index manifest hash, catalog run id and corpus fingerprint of this corpus."""
        ...

    def search(
        self,
        *,
        text: str | None = None,
        filters: Sequence[RangeFilter] = (),
        event: EventQuery | None = None,
        profile: RankingProfile | None = None,
        usecase: str | None = None,
        top_k: int = 20,
        max_per_episode: int | None = None,
        within_episode_ids: Sequence[str] | None = None,
        within_segment_ids: Sequence[str] | None = None,
    ) -> HostSearchResult: ...

    def similar(
        self,
        segment_id: str,
        *,
        top_k: int = 20,
        filters: Sequence[RangeFilter] = (),
        variation: VariationRequest | None = None,
        usecase: str | None = None,
        max_per_episode: int | None = None,
    ) -> HostSearchResult: ...


@runtime_checkable
class TraceSink(Protocol):
    """Append-only trace journal of one task run (``traces/<task_id>.jsonl``).

    ``emit`` must make the event durable (written and fsynced) before it returns; events are
    never rewritten or removed. A failure to write raises ``OSError`` (the runtime then ends the
    run with ``error``). Records hold no absolute paths and no secrets.
    """

    def emit(self, event: TraceEvent) -> None: ...

    def close(self) -> None:
        """Flush and release the journal. Idempotent."""
        ...
