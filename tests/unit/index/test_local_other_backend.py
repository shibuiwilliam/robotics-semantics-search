"""The local backend next to the Vespa backend (ADR-0014): refusal, reset, scorer id."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.index.base import (
    VESPA_POINTER_FILE,
    ResettableIndexBackendFactory,
    ScorerIdentity,
    backend_scorer_id,
)
from robosearch.index.local_backend import (
    IndexLockedError,
    LocalIndexBackendFactory,
    make_local_backend,
    reset_local_index,
)
from robosearch.schemas import LEXICAL_SCORER_TANTIVY, uri_from_local_path
from tests.integration.contract_support import base_manifest
from tests.unit.index.support import docs_n, open_index

pytestmark = pytest.mark.unit


def vespa_directory(path: Path, *, manifest: bool = True) -> list[str]:
    path.mkdir(parents=True)
    (path / VESPA_POINTER_FILE).write_text("{}")
    if manifest:
        (path / "index_manifest.json").write_text(base_manifest().model_dump_json())
    return sorted(p.name for p in path.iterdir())


def test_scorer_identity(tmp_path: Path) -> None:
    with open_index(tmp_path / "idx") as backend:
        assert isinstance(backend, ScorerIdentity)
        assert backend_scorer_id(backend) == LEXICAL_SCORER_TANTIVY


def test_factory_is_resettable(tmp_path: Path) -> None:
    factory = LocalIndexBackendFactory()
    assert isinstance(factory, ResettableIndexBackendFactory)
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(3))
        with pytest.raises(IndexLockedError):
            factory.reset(uri_from_local_path(index))
    (index / "notes.txt").write_text("keep")
    factory.reset(uri_from_local_path(index))
    assert sorted(p.name for p in index.iterdir()) == ["notes.txt", "writer.lock"]
    factory.reset(uri_from_local_path(tmp_path / "nowhere"))
    assert not (tmp_path / "nowhere").exists()


@pytest.mark.parametrize("manifest", [True, False])
@pytest.mark.parametrize("create", [True, False])
def test_a_vespa_index_directory_is_never_opened(
    tmp_path: Path, create: bool, manifest: bool
) -> None:
    path = tmp_path / "idx"
    before = vespa_directory(path, manifest=manifest)
    with pytest.raises(ValueError, match="Vespa index"):
        LocalIndexBackendFactory()(uri_from_local_path(path), base_manifest(), create=create)
    with pytest.raises(ValueError, match="Vespa index"):
        make_local_backend(uri_from_local_path(path), base_manifest(), create=create)
    assert sorted(p.name for p in path.iterdir() if p.name != "writer.lock") == before


@pytest.mark.parametrize("manifest", [True, False])
def test_a_vespa_index_directory_is_never_reset(tmp_path: Path, manifest: bool) -> None:
    path = tmp_path / "idx"
    before = vespa_directory(path, manifest=manifest)
    (path / "docs.duckdb").write_text("must survive")
    for reset in (reset_local_index, LocalIndexBackendFactory().reset):
        with pytest.raises(ValueError, match="Vespa index"):
            reset(uri_from_local_path(path))
    assert sorted(p.name for p in path.iterdir() if p.name != "writer.lock") == sorted(
        [*before, "docs.duckdb"]
    )
