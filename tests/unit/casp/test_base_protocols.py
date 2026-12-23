"""Protocols of ``casp/base.py`` (ADR-0024 D-3, D-4, D-5): read-only shape, imports, fakes."""

from __future__ import annotations

import ast
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import robosearch.casp.base as base_module
from robosearch.casp.base import (
    CatalogReader,
    HostSearchResult,
    SearchPrimitiveHost,
    StructureReader,
    TraceSink,
)
from robosearch.schemas import (
    EpisodeRecord,
    EventQuery,
    EvidencePins,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    TraceEvent,
    VariationRequest,
)
from robosearch.storage.catalog import Catalog

pytestmark = pytest.mark.unit

SHA = "a" * 64
WRITE_NAMES = {
    "append_episodes",
    "append_segments",
    "delete_episode",
    "feed",
    "delete",
    "recall",
    "fetch",
    "query_segments",
    "count_segments",
    "get_segment",
}


def _members(protocol: type) -> set[str]:
    return {n for n in dir(protocol) if not n.startswith("_")}


def test_protocols_expose_no_write_or_raw_ranking_method() -> None:
    for protocol in (CatalogReader, StructureReader, SearchPrimitiveHost, TraceSink):
        assert not _members(protocol) & WRITE_NAMES, protocol.__name__
    assert _members(CatalogReader) == {"get_episode", "query_episodes", "count_episodes"}
    assert _members(StructureReader) == {"segments_of"}
    assert _members(SearchPrimitiveHost) == {
        "embedders_available",
        "index_name",
        "pins",
        "search",
        "similar",
    }
    assert _members(TraceSink) == {"close", "emit"}


def test_catalog_satisfies_the_reader_protocol_structurally() -> None:
    """Static check: pyright verifies the assignment; the runtime check sees the three methods."""

    def as_reader(catalog: Catalog) -> CatalogReader:
        return catalog

    assert callable(as_reader)
    for name in ("get_episode", "query_episodes", "count_episodes"):
        assert callable(getattr(Catalog, name))


def test_base_imports_only_schemas_and_the_standard_library() -> None:
    tree = ast.parse(Path(base_module.__file__).read_text(encoding="utf-8"))
    allowed = {"__future__", "collections.abc", "dataclasses", "typing", "robosearch.schemas"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.level == 0
            imported.add(node.module)
    assert imported <= allowed, sorted(imported - allowed)


class _FakeCatalog:
    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        return None

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> Sequence[EpisodeRecord]:
        return []

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int:
        return 0


class _FakeStructure:
    def segments_of(self, episode_id: str) -> Sequence[SegmentDocument]:
        return []


class _FakeHost:
    index_name = "bench-tiny"
    embedders_available = False

    def pins(self) -> EvidencePins:
        return EvidencePins(
            index_manifest_hash=SHA, catalog_run_id="bench-tiny", corpus_fingerprint="fp"
        )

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
        return HostSearchResult("q1", (), (), 0, 0)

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
        return HostSearchResult("q2", (), (), 0, 0, within_mode="hard_filter")


class _FakeSink:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []

    def emit(self, event: TraceEvent) -> None:
        self.events.append(event)

    def close(self) -> None:
        return None


def test_fakes_satisfy_the_protocols() -> None:
    catalog: CatalogReader = _FakeCatalog()
    structure: StructureReader = _FakeStructure()
    host: SearchPrimitiveHost = _FakeHost()
    sink: TraceSink = _FakeSink()
    assert isinstance(catalog, CatalogReader)
    assert isinstance(structure, StructureReader)
    assert isinstance(host, SearchPrimitiveHost)
    assert isinstance(sink, TraceSink)
    assert catalog.count_episodes() == 0
    assert host.search(text="x").within_mode == "none"
    assert host.similar("s").within_mode == "hard_filter"
    assert host.pins().catalog_run_id == "bench-tiny"
    event = TraceEvent(seq=0, event="objective", trace_id="t", t_sec=0.0)
    sink.emit(event)
    assert sink.events == [event]  # pyright: ignore[reportAttributeAccessIssue]
    sink.close()


def test_incomplete_objects_do_not_satisfy_the_protocols() -> None:
    class Partial:
        def get_episode(self, episode_id: str) -> None:
            return None

    assert not isinstance(Partial(), CatalogReader)
    assert not isinstance(object(), SearchPrimitiveHost)


def test_host_search_result_is_frozen_and_checks_lengths() -> None:
    result = HostSearchResult("q", (), (), 0, 0)
    with pytest.raises(AttributeError):
        result.query_id = "other"  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]
    raw: dict[str, Any] = {"query_id": "q", "n_fused": 0, "n_fused_before_filter": 0}
    with pytest.raises(ValueError, match="same length"):
        HostSearchResult(candidates=(), scores=(0.1,), **raw)
    assert json.dumps(result.within_mode) == '"none"'
