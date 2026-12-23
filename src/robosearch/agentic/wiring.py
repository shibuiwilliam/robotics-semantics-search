"""The real corpus side of an E1 run: the scene digests, an index-backed catalog and the toolbox.

* :func:`corpus_scene_digests` reads the ``sampled_params`` of every episode's ``ground_truth.json``
  and hashes them like ``AttemptScene.sampled_params_sha256`` (leakage guard 1: a fresh scene must
  not collide with a corpus episode).
* :class:`IndexBackedCatalog` is what ``RoboSearchToolbox`` reads (``tools.CatalogReader``): the
  episode rows come from the catalog, and ``segments_of`` from the **index** (the catalog's segment
  table is not filled by the pipeline, the segment documents live in the index): one ``param_only``
  recall with the exact filter ``episode_id == <id>`` and a fetch of the hits. Read-only.
* :func:`open_corpus_tools` opens the local index of the corpus the run names (it never feeds or
  deletes), builds a ``SearchOrchestrator`` WITHOUT embedders and WITHOUT a reranker (RRF only,
  A-21: the tools send a plan built from facets and free text, never text to embed), and returns a
  :class:`CorpusTools` whose :meth:`CorpusTools.toolbox_for` is the harness's ``ToolboxFactory``.

The local index takes an exclusive writer lock while it is open: another process that opens the
same index (an API server, ``robosearch index``) must be stopped first.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, cast

from pydantic import JsonValue

from robosearch.agentic.base import AgentTask, AgentToolbox
from robosearch.agentic.config import AgentConfig
from robosearch.agentic.tools import EmptyToolbox, ExclusionSet, RoboSearchToolbox, ToolLimits
from robosearch.index.base import IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    ParsedSearchPlan,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SegmentDocument,
    feature_spec_hash,
    uri_from_local_path,
)
from robosearch.schemas.episode import EpisodeRecord
from robosearch.schemas.er import AgentArm, canonical_json_bytes
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import read_bytes

__all__ = [
    "INDEX_MANIFEST_FILE",
    "MAX_SEGMENTS_PER_EPISODE",
    "CorpusDigests",
    "CorpusTools",
    "IndexBackedCatalog",
    "corpus_info",
    "corpus_scene_digests",
    "open_corpus_tools",
]

INDEX_MANIFEST_FILE: Final[str] = "index_manifest.json"
MAX_SEGMENTS_PER_EPISODE: Final[int] = 512
"""Upper bound of the segments read for one episode (an episode has tens of segments)."""


class _EpisodeCatalog(Protocol):
    def get_episode(self, episode_id: str) -> EpisodeRecord | None: ...

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]: ...


# --------------------------------------------------------------------------- scene digests
@dataclass(frozen=True, slots=True)
class CorpusDigests:
    """Scene digests of the episodes of a catalog (the fresh-scene check of A-21 guard 1)."""

    digests: frozenset[str]
    n_episodes: int
    n_unreadable: int

    @property
    def set_sha256(self) -> str:
        """sha256 of the sorted digests: pins the set a run drew its scenes against."""
        return hashlib.sha256("\n".join(sorted(self.digests)).encode("ascii")).hexdigest()


def corpus_scene_digests(
    lake: LakePaths, catalog: _EpisodeCatalog, *, run_ids: Sequence[str] | None = None
) -> CorpusDigests:
    """Digest of ``sampled_params`` of every catalog episode (all runs, or only ``run_ids``).

    An episode whose ground truth cannot be read or has no ``sampled_params`` is counted in
    ``n_unreadable`` (the caller prints it; it is never silently dropped).
    """
    episodes: list[EpisodeRecord] = []
    if run_ids is None:
        episodes = catalog.query_episodes()
    else:
        for run_id in run_ids:
            episodes.extend(catalog.query_episodes(run_id=run_id))
    digests: set[str] = set()
    unreadable = 0
    for episode in episodes:
        try:
            raw = read_bytes(lake.ground_truth(episode.episode_id))
            truth = cast("dict[str, object]", json.loads(raw))
            sampled = truth.get("sampled_params")
        except (OSError, ValueError):
            unreadable += 1
            continue
        if not isinstance(sampled, dict):
            unreadable += 1
            continue
        digests.add(
            hashlib.sha256(canonical_json_bytes(cast("dict[str, object]", sampled))).hexdigest()
        )
    return CorpusDigests(frozenset(digests), len(episodes), unreadable)


# --------------------------------------------------------------------------- the catalog
class IndexBackedCatalog:
    """``tools.CatalogReader`` over a catalog (episode rows) and an index (segments).

    ``segments_of`` never reads the catalog's segment table: it asks the index for the documents
    whose ``episode_id`` equals the id (exact, applied before top-k) and hydrates them.
    """

    def __init__(
        self,
        catalog: _EpisodeCatalog,
        backend: IndexBackend,
        *,
        max_segments: int = MAX_SEGMENTS_PER_EPISODE,
    ) -> None:
        if max_segments < 1:
            raise ValueError("max_segments must be >= 1")
        self._catalog = catalog
        self._backend = backend
        self._max = max_segments

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        return self._catalog.get_episode(episode_id)

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]:
        return self._catalog.query_episodes(filters, run_id=run_id, rendered=rendered, limit=limit)

    def segments_of(self, episode_id: str) -> list[SegmentDocument]:
        plan = ParsedSearchPlan(hard_filters=(RangeFilter(field="episode_id", eq=episode_id),))
        hits = self._backend.recall(
            RecallRequest(channel=RecallChannel.param_only, k=self._max, plan=plan)
        )
        return self._backend.fetch([h.segment_id for h in hits])


# --------------------------------------------------------------------------- the toolbox
@dataclass
class CorpusTools:
    """The open corpus of a run: one orchestrator and one catalog, shared by every episode.

    ``toolbox_for`` is the harness's ``ToolboxFactory``: arm ``n`` gets the empty toolbox, arm
    ``t`` the four tools with an exclusion set holding the instance's own scene digest. ``close``
    releases the orchestrator and the index (idempotent).
    """

    config: AgentConfig
    orchestrator: SearchOrchestrator
    catalog: IndexBackedCatalog
    _closers: list[Callable[[], None]]

    def toolbox_for(self, task: AgentTask, arm: AgentArm) -> AgentToolbox:
        if arm == "n":
            return EmptyToolbox()
        tools = self.config.tools
        return RoboSearchToolbox(
            searcher=self.orchestrator,
            catalog=self.catalog,
            declarations=self.config.search_declarations(),
            limits=ToolLimits(
                result_max_tokens=tools.result_max_tokens,
                min_group_n=tools.min_group_n,
                caption_max_words=tools.caption_max_words,
                max_top_k=tools.max_top_k,
                corpus_run_id=tools.corpus_run_id,
            ),
            exclusion=ExclusionSet(params_sha256s=frozenset({task.params_sha256})),
        )

    def close(self) -> None:
        closers, self._closers = self._closers, []
        for closer in reversed(closers):
            closer()


def open_corpus_tools(
    *,
    lake: LakePaths,
    index_path: Path,
    config: AgentConfig,
    catalog: _EpisodeCatalog | None = None,
) -> CorpusTools:
    """Open ``index_path`` (a local index) and wire the tools of ``config`` over it.

    Raises:
        FileNotFoundError: no index at ``index_path``.
        ManifestMismatchError: the index was written by other code (invariant 12).
    """
    manifest_file = index_path / INDEX_MANIFEST_FILE
    if not manifest_file.is_file():
        raise FileNotFoundError(f"no index named {index_path.name!r}")
    stored = IndexManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    expected = stored.model_copy(
        update={"schema_version": SCHEMA_VERSION, "feature_spec_hash": feature_spec_hash()}
    )
    backend = LocalIndexBackendFactory()(uri_from_local_path(index_path), expected)
    closers: list[Callable[[], None]] = [backend.close]
    try:
        orchestrator = SearchOrchestrator(backend)  # no embedders, no router, RRF only
        closers.append(orchestrator.close)
    except BaseException:
        backend.close()
        raise
    return CorpusTools(
        config=config,
        orchestrator=orchestrator,
        catalog=IndexBackedCatalog(catalog if catalog is not None else Catalog(lake), backend),
        _closers=closers,
    )


def corpus_info(
    config: AgentConfig, found: CorpusDigests, *, index_name: str
) -> dict[str, JsonValue]:
    """The manifest block that records what the run drew its scenes against."""
    return {
        "run_id": config.tools.corpus_run_id,
        "index_name": index_name,
        "episodes": found.n_episodes,
        "unreadable": found.n_unreadable,
        "scene_digests": len(found.digests),
        "scene_digests_sha256": found.set_sha256,
    }
