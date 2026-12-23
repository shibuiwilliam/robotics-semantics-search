"""The search host of CaSP: ``ctx.search`` and ``ctx.similar`` over the injected orchestrator.

:class:`SearchHost` implements :class:`~robosearch.casp.base.SearchPrimitiveHost` (ADR-0024 D-3,
D-4, D-13). It is built by ``casp/session.py`` (which ``cli_casp`` calls) from an orchestrator that
already carries the serving reranker with ``logger=None`` (nothing is logged by a CaSP search) and
the Temporal IoU NMS of invariant 7 inside its pipeline. The host adds only what a policy needs:

* **The plan is built here, never taken from a policy.** The SDK hands over text, closed-vocabulary
  filters and an event phrase; the host assembles the ``ParsedSearchPlan`` itself (hard filters, one
  lexical query, one event query, one ranking profile). A policy cannot reach soft boosts, vector
  queries, a waveform, ``candidate_filter`` or a result-shaping object: those do not exist in the
  Protocol, and an argument outside it is refused (:class:`HostRefusedError`).
* **``within``** (D-4): up to ``WITHIN_HARD_FILTER_MAX_IDS`` ids it is an exact ``episode_id`` /
  ``segment_id`` ``in`` hard filter BEFORE top-k, merged (intersected) with a filter on the same
  field the policy already gave; above the cap it is the orchestrator's ``candidate_filter``
  post-filter of the fused top 300 (it can return fewer hits than asked, even none). The mode used
  is reported in :class:`~robosearch.casp.base.HostSearchResult`.
* **Honest counts.** ``n_fused`` and ``n_fused_before_filter`` are the orchestrator's.

Imports: ``search`` (the orchestrator types, presets) and ``schemas`` only: no ``ltr``, no index
implementation, no model. This module never calls ``recall``: segment rankings come from the
orchestrator and nowhere else.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final, Protocol

from robosearch.casp.base import HostSearchResult, WithinMode
from robosearch.casp.sdk.retrieval import within_mode_for
from robosearch.schemas import (
    CASP_SEARCH_MAX_TOP_K,
    EventQuery,
    EvidencePins,
    ParsedSearchPlan,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    UseCasePreset,
    VariationRequest,
)

if TYPE_CHECKING:
    from robosearch.search.orchestrator import SearchResponse
    from robosearch.search.usecases import UseCaseRegistry

__all__ = [
    "HostRefusedError",
    "OrchestratorLike",
    "SearchHost",
]

_DEFAULT_PROFILE: Final[RankingProfile] = RankingProfile.scene_discovery
_EPISODE_FIELD: Final[str] = "episode_id"
_SEGMENT_FIELD: Final[str] = "segment_id"


class HostRefusedError(ValueError):
    """The host refused a call (a bad argument, a bypass attempt). A ``ValueError``: the SDK turns
    it into a scrubbed ``SearchRefused`` for the policy."""


class OrchestratorLike(Protocol):
    """The three members of ``SearchOrchestrator`` the host uses (the real class satisfies it)."""

    @property
    def usecases(self) -> UseCaseRegistry: ...

    def search(
        self,
        text: str | None = None,
        *,
        plan: ParsedSearchPlan | None = None,
        top_k: int | None = None,
        profile: RankingProfile | str | None = None,
        candidate_filter: Callable[[str], bool] | None = None,
        shaping: ResultShaping | None = None,
        usecase: UseCasePreset | None = None,
    ) -> SearchResponse: ...

    def similar_request(
        self,
        segment_id: str,
        *,
        usecase: str | None = None,
        keep: Sequence[str] | None = None,
        vary: Sequence[str] | None = None,
        outcome: str | None = None,
        top_k: int | None = None,
        profile: RankingProfile | str | None = None,
        max_per_episode: int | None = None,
        exclude_same_episode: bool | None = None,
        filters: Sequence[RangeFilter] = (),
    ) -> SearchResponse: ...


def _distinct(ids: Sequence[str], what: str) -> tuple[str, ...]:
    if isinstance(ids, str):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise HostRefusedError(f"{what} must be a sequence of ids, not one string")
    out: dict[str, None] = {}
    for item in ids:
        if not isinstance(item, str) or not item:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise HostRefusedError(f"{what} must hold non-empty strings")
        out[item] = None
    return tuple(sorted(out))


def _merge_within(
    filters: Sequence[RangeFilter], field: str, ids: tuple[str, ...]
) -> tuple[tuple[RangeFilter, ...], bool]:
    """``filters`` with an exact ``field in ids`` filter merged in; the flag says "now empty".

    A filter the policy already gave on ``field`` (``eq`` or ``in``) is intersected with ``ids`` and
    replaced by the one merged filter; a range filter on an id field cannot exist (the schema
    refuses it) and anything else is refused. An empty intersection means no segment can match.
    """
    keep: list[RangeFilter] = []
    allowed = set(ids)
    for flt in filters:
        if flt.field != field:
            keep.append(flt)
            continue
        if flt.eq is not None:
            allowed &= {str(flt.eq)}
        elif flt.in_ is not None:
            allowed &= {str(v) for v in flt.in_}
        else:
            raise HostRefusedError(f"a {field} filter must be eq or in to combine with within")
    if not allowed:
        return tuple(keep), True
    keep.append(RangeFilter.model_validate({"field": field, "in": sorted(allowed)}))
    return tuple(keep), False


def _check_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise HostRefusedError("top_k must be an integer")
    if not 1 <= top_k <= CASP_SEARCH_MAX_TOP_K:
        raise HostRefusedError(f"top_k must be in [1, {CASP_SEARCH_MAX_TOP_K}], got {top_k}")


def _check_cap(max_per_episode: int | None) -> None:
    if max_per_episode is None:
        return
    if isinstance(max_per_episode, bool) or not isinstance(max_per_episode, int):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise HostRefusedError("max_per_episode must be an integer")
    if not 1 <= max_per_episode <= 1000:
        raise HostRefusedError("max_per_episode must be in [1, 1000]")


class SearchHost:
    """``casp.base.SearchPrimitiveHost`` over an injected orchestrator.

    ``pins`` is the corpus identity of the run (index manifest hash, catalog run id, corpus
    fingerprint); ``embedders_available`` is whether the orchestrator was built with embedders.
    The host owns nothing: closing the orchestrator and the index is the session's job.
    """

    def __init__(
        self,
        orchestrator: OrchestratorLike,
        *,
        index_name: str,
        pins: EvidencePins,
        embedders_available: bool,
    ) -> None:
        self._orchestrator = orchestrator
        self._index_name = index_name
        self._pins = pins
        self._embedders = embedders_available
        self.calls: int = 0
        """Searches issued through this host (``search`` and ``similar``), for the run report."""

    # ------------------------------------------------------------------ identity
    @property
    def index_name(self) -> str:
        return self._index_name

    @property
    def embedders_available(self) -> bool:
        return self._embedders

    def pins(self) -> EvidencePins:
        return self._pins

    # ------------------------------------------------------------------ search
    def _preset(self, usecase: str | None) -> UseCasePreset | None:
        if usecase is None:
            return None
        return self._orchestrator.usecases.get(usecase)  # UnknownUseCaseError is a ValueError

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
    ) -> HostSearchResult:
        _check_top_k(top_k)
        _check_cap(max_per_episode)
        if within_episode_ids is not None and within_segment_ids is not None:
            raise HostRefusedError("give at most one of within_episode_ids and within_segment_ids")
        preset = self._preset(usecase)
        ranking = profile
        if ranking is None:
            ranking = preset.ranking_profile if preset is not None else None
        hard = tuple(filters)
        n_within: int | None = None
        mode: WithinMode = "none"
        candidate_filter: Callable[[str], bool] | None = None
        if within_episode_ids is not None or within_segment_ids is not None:
            field = _EPISODE_FIELD if within_episode_ids is not None else _SEGMENT_FIELD
            ids = _distinct(
                within_episode_ids if within_episode_ids is not None else within_segment_ids or (),
                "within",
            )
            n_within = len(ids)
            mode = within_mode_for(n_within)
            if mode == "hard_filter":
                hard, empty = _merge_within(hard, field, ids)
                if empty:  # the policy's own filter and `within` share no id
                    return HostSearchResult(
                        query_id="casp-empty-within",
                        candidates=(),
                        scores=(),
                        n_fused=0,
                        n_fused_before_filter=0,
                        within_mode="hard_filter",
                    )
            else:
                allowed = frozenset(ids)
                if field == _EPISODE_FIELD:
                    candidate_filter = _episode_filter(allowed)
                else:
                    candidate_filter = allowed.__contains__
        plan = ParsedSearchPlan(
            hard_filters=hard,
            lexical_query=text,
            event_query=event,
            ranking_profile=ranking if ranking is not None else _DEFAULT_PROFILE,
        )
        shaping = ResultShaping(
            max_per_episode=max_per_episode
            if max_per_episode is not None
            else (preset.max_per_episode if preset is not None else None),
            exclude_same_episode=bool(preset.exclude_same_episode) if preset is not None else False,
        )
        self.calls += 1
        response = self._orchestrator.search(
            text,
            plan=plan,
            top_k=top_k,
            profile=ranking,
            candidate_filter=candidate_filter,
            shaping=shaping,
            usecase=preset,
        )
        return HostSearchResult(
            query_id=response.query_id,
            candidates=response.candidates,
            scores=response.scores,
            n_fused=response.n_fused,
            n_fused_before_filter=response.n_fused_before_filter,
            within_mode=mode,
        )

    # ------------------------------------------------------------------ similar
    def similar(
        self,
        segment_id: str,
        *,
        top_k: int = 20,
        filters: Sequence[RangeFilter] = (),
        variation: VariationRequest | None = None,
        usecase: str | None = None,
        max_per_episode: int | None = None,
    ) -> HostSearchResult:
        _check_top_k(top_k)
        _check_cap(max_per_episode)
        if not isinstance(segment_id, str) or not segment_id:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise HostRefusedError("segment_id must be a non-empty string")
        keep = None if variation is None else tuple(a.value for a in variation.keep)
        vary = None if variation is None else tuple(a.value for a in variation.vary)
        outcome = None if variation is None else variation.outcome.value
        self.calls += 1
        response = self._orchestrator.similar_request(
            segment_id,
            usecase=usecase,
            keep=keep,
            vary=vary,
            outcome=outcome,
            top_k=top_k,
            max_per_episode=max_per_episode,
            filters=tuple(filters),
        )
        return HostSearchResult(
            query_id=response.query_id,
            candidates=response.candidates,
            scores=response.scores,
            n_fused=response.n_fused,
            n_fused_before_filter=response.n_fused_before_filter,
            within_mode="none",
        )


def _episode_filter(episode_ids: frozenset[str]) -> Callable[[str], bool]:
    """A ``candidate_filter`` over segment ids that keeps the segments of ``episode_ids``.

    Segment ids are ``<episode_id>:<segment_type>:<ordinal>`` (the episode id is a ULID without a
    colon), so the prefix before the first colon is the episode id.
    """

    def keep(segment_id: str) -> bool:
        return segment_id.split(":", 1)[0] in episode_ids

    return keep
