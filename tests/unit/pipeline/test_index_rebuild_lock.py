"""``index_run(rebuild=True)`` wipes through the backend's locked reset (RV-2 A-M2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import IndexBuildError, IndexInUseError, IndexReport, index_run
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.uri import uri_from_local_path
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = pytest.mark.unit

NAME = "locked"


def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }


def _index(tiny: TinyLake, **kw: Any) -> IndexReport:
    return index_run(RUN_ID, index_name=NAME, settings=tiny.settings, providers=_providers(), **kw)


def _open(tiny: TinyLake) -> Any:
    path = tiny.settings.index_dir / NAME
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    return LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)


def _dump(tiny: TinyLake) -> list[dict[str, Any]]:
    backend = _open(tiny)
    try:
        ids = sorted(
            s.segment_id
            for s in _all_segments(tiny)  # every annotated segment id
        )
        return [d.model_dump(mode="json") for d in backend.fetch(ids)]
    finally:
        backend.close()


def _all_segments(tiny: TinyLake) -> list[Any]:
    from robosearch.storage.annotation_store import AnnotationStore

    store = AnnotationStore(tiny.lake)
    return [s for e in tiny.ids if (rec := store.read(e)) is not None for s in rec.segments]


@pytest.fixture
def annotated(tmp_path: Path) -> TinyLake:
    tiny = make_lake(tmp_path, 3, rendered=(0,))
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


def test_rebuild_with_a_live_holder_is_refused_and_wipes_nothing(annotated: TinyLake) -> None:
    first = _index(annotated)
    assert first.ok
    before = _dump(annotated)
    index_dir = annotated.settings.index_dir / NAME
    ledger = annotated.settings.runs_dir / f"index-{NAME}"
    holder = _open(annotated)  # a live writer (a running server, another build)
    try:
        with pytest.raises(IndexInUseError, match="nothing was wiped"):
            _index(annotated, rebuild=True)
        assert isinstance(IndexInUseError("x"), IndexBuildError)  # a clean indexer error
        assert (index_dir / "index_manifest.json").is_file() and ledger.is_dir()
        assert holder.count() == first.docs_in_index  # the live index is intact
    finally:
        holder.close()
    assert _dump(annotated) == before
    again = _index(annotated)  # resumes: ledger untouched, nothing re-fed
    assert again.ok and again.skipped_done == 3 and again.indexed == 0


def test_rebuild_on_an_idle_index_wipes_and_reindexes_identically(annotated: TinyLake) -> None:
    first = _index(annotated)
    before = _dump(annotated)
    rebuilt = _index(annotated, rebuild=True)
    assert rebuilt.ok and rebuilt.rebuilt
    assert rebuilt.indexed == first.indexed == 3 and rebuilt.skipped_done == 0
    assert rebuilt.docs_in_index == first.docs_in_index
    assert _dump(annotated) == before


def test_rebuild_keeps_unrelated_files_in_the_index_directory(annotated: TinyLake) -> None:
    _index(annotated)
    index_dir = annotated.settings.index_dir / NAME
    keep = index_dir / "operator-notes.txt"
    keep.write_text("do not delete", encoding="utf-8")
    assert _index(annotated, rebuild=True).ok
    assert keep.read_text(encoding="utf-8") == "do not delete"


def test_rebuild_of_a_missing_index_just_builds_it(annotated: TinyLake) -> None:
    report = _index(annotated, rebuild=True)
    assert report.ok and report.indexed == 3
