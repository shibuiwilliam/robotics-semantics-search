"""The index stage feeding a real Vespa server from a tiny lake with mock providers.

The mock dims (16 / 8 / 8) are covered by the test layout (16, 8, 8, 8, 8).

Run: ``pytest tests/integration/test_vespa_indexer.py -m vespa`` (under the heavy lock).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.index.vespa_backend import VespaIndexBackendFactory
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import IndexInUseError, IndexReport, index_run
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import (
    IndexManifest,
    ParsedSearchPlan,
    RecallChannel,
    RecallRequest,
    uri_from_local_path,
)
from robosearch.storage.annotation_store import AnnotationStore
from tests.integration.conftest import require_vespa
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = [pytest.mark.integration, pytest.mark.vespa]

NAME = "vespa-index"


def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(16),
        "ts_embed": MockTSEmbedder(8),
        "video_embed": MockImageTextEmbedder(8),
    }


def _index(tiny: TinyLake, name: str = NAME, **kw: Any) -> IndexReport:
    return index_run(RUN_ID, index_name=name, settings=tiny.settings, providers=_providers(), **kw)


@pytest.fixture
def lake(tmp_path: Path) -> Iterator[TinyLake]:
    require_vespa()
    tiny = make_lake(tmp_path, 3, rendered=(0,))
    annotate_run(RUN_ID, settings=tiny.settings)
    yield tiny
    VespaIndexBackendFactory().reset(uri_from_local_path(tiny.settings.index_dir / NAME))


def _documents(tiny: TinyLake, factory: Any, name: str) -> list[dict[str, Any]]:
    store = AnnotationStore(tiny.lake)
    ids = sorted(
        s.segment_id
        for eid in tiny.ids
        if (rec := store.read(eid)) is not None
        for s in rec.segments
    )
    path = tiny.settings.index_dir / name
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    backend = factory(uri_from_local_path(path), manifest, create=False)
    try:
        assert backend.count() == len(ids)
        plan = ParsedSearchPlan(lexical_query="pick_and_place")
        assert backend.recall(RecallRequest(channel=RecallChannel.bm25f, k=100, plan=plan))
        return [d.model_dump(mode="json") for d in backend.fetch(ids)]
    finally:
        backend.close()


def test_index_stage_builds_resumes_and_rebuilds_a_vespa_index(lake: TinyLake) -> None:
    factory = VespaIndexBackendFactory()
    first = _index(lake, backend_factory=factory)
    assert first.ok and first.indexed == 3 and first.docs_in_index > 0
    again = _index(lake, backend_factory=factory)
    assert again.ok and again.skipped_done == 3 and again.segments_fed == 0
    rebuilt = _index(lake, backend_factory=factory, rebuild=True)
    assert rebuilt.ok and rebuilt.indexed == 3 and rebuilt.docs_in_index == first.docs_in_index
    # the same lake builds the same documents on both backends
    assert _index(lake, "local-index").ok
    assert _documents(lake, factory, NAME) == _documents(
        lake, LocalIndexBackendFactory(), "local-index"
    )


def test_each_backend_refuses_the_others_index_and_keeps_it(lake: TinyLake) -> None:
    factory = VespaIndexBackendFactory()
    first = _index(lake, backend_factory=factory)
    ledger = lake.settings.runs_dir / f"index-{NAME}"
    for rebuild in (True, False):
        with pytest.raises(ValueError, match="Vespa index"):
            _index(lake, rebuild=rebuild)  # the default local factory
    assert ledger.is_dir()
    assert _index(lake, backend_factory=factory).skipped_done == first.indexed
    assert _index(lake, "local-index").ok
    for rebuild in (True, False):
        with pytest.raises(ValueError, match="local index"):
            _index(lake, "local-index", backend_factory=factory, rebuild=rebuild)
    assert _index(lake, "local-index").skipped_done == 3


def test_a_live_vespa_writer_blocks_the_rebuild(lake: TinyLake) -> None:
    factory = VespaIndexBackendFactory()
    first = _index(lake, backend_factory=factory)
    path = lake.settings.index_dir / NAME
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    holder = factory(uri_from_local_path(path), manifest, create=False)
    try:
        with pytest.raises(IndexInUseError, match="nothing was wiped"):
            _index(lake, backend_factory=factory, rebuild=True)
        assert holder.count() == first.docs_in_index
    finally:
        holder.close()
