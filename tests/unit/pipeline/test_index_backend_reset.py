"""The indexer wipes through the injected backend's reset and never another backend's index
(ADR-0014)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from robosearch.index.base import VESPA_POINTER_FILE, IndexBackend
from robosearch.index.local_backend import LocalIndexBackendFactory, make_local_backend
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import IndexInUseError, IndexReport, index_run
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import IndexManifest, StorageURI, local_path_from_uri
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, make_lake

pytestmark = pytest.mark.unit

NAME = "reset"


def _providers() -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(48),
        "ts_embed": MockTSEmbedder(32),
        "video_embed": MockImageTextEmbedder(64),
    }


def _index(tiny: TinyLake, **kw: Any) -> IndexReport:
    return index_run(RUN_ID, index_name=NAME, settings=tiny.settings, providers=_providers(), **kw)


class Recording:
    """A resettable factory over the local backend that records its calls."""

    def __init__(self, *, refuse: bool = False) -> None:
        self.calls: list[str] = []
        self.refuse = refuse
        self.local = LocalIndexBackendFactory()

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> IndexBackend:
        self.calls.append("open")
        if self.refuse:
            raise ValueError("this directory holds an index of another backend")
        return self.local(location, manifest, create=create)

    def reset(self, location: StorageURI) -> None:
        self.calls.append("reset")
        if self.refuse:
            raise ValueError("this directory holds an index of another backend")
        assert local_path_from_uri(location).name == NAME
        self.local.reset(location)


@pytest.fixture
def annotated(tmp_path: Path) -> TinyLake:
    tiny = make_lake(tmp_path, 3, rendered=(0,))
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


def _ledger(tiny: TinyLake) -> Path:
    return tiny.settings.runs_dir / f"index-{NAME}"


def _snapshot(*roots: Path) -> dict[str, bytes]:
    return {
        str(p): p.read_bytes()
        for r in roots
        for p in sorted(r.rglob("*"))
        if p.is_file() and p.name != "writer.lock" and not p.name.endswith(".lock")
    }


def test_rebuild_uses_the_reset_of_the_injected_factory(annotated: TinyLake) -> None:
    factory = Recording()
    assert _index(annotated, backend_factory=factory).ok
    assert factory.calls == ["open"]
    again = _index(annotated, backend_factory=factory, rebuild=True)
    assert again.ok and again.indexed == 3 and again.skipped_done == 0
    assert factory.calls == ["open", "reset", "open"]


def test_a_factory_without_reset_still_rebuilds_a_local_index(annotated: TinyLake) -> None:
    assert _index(annotated, backend_factory=make_local_backend).ok
    again = _index(annotated, backend_factory=make_local_backend, rebuild=True)
    assert again.ok and again.indexed == 3


@pytest.mark.parametrize("rebuild", [True, False])
@pytest.mark.parametrize("manifest", [True, False])
def test_another_backends_index_and_its_ledger_survive(
    annotated: TinyLake, rebuild: bool, manifest: bool
) -> None:
    """A Vespa index (complete, or half reset) met by the local backend: nothing is removed."""
    assert _index(annotated).ok
    index_dir = annotated.settings.index_dir / NAME
    stored = (index_dir / "index_manifest.json").read_bytes()
    LocalIndexBackendFactory().reset(index_dir.as_uri())
    (index_dir / VESPA_POINTER_FILE).write_text("{}", encoding="utf-8")
    if manifest:
        (index_dir / "index_manifest.json").write_bytes(stored)
    before = _snapshot(index_dir, _ledger(annotated))
    assert before and _ledger(annotated).is_dir()
    with pytest.raises(ValueError, match="Vespa index"):
        _index(annotated, rebuild=rebuild)
    assert _snapshot(index_dir, _ledger(annotated)) == before


@pytest.mark.parametrize("rebuild", [True, False])
def test_a_refusing_factory_removes_nothing(annotated: TinyLake, rebuild: bool) -> None:
    assert _index(annotated).ok
    index_dir = annotated.settings.index_dir / NAME
    (index_dir / "index_manifest.json").unlink()  # the orphan-ledger path of a plain build
    before = _snapshot(index_dir, _ledger(annotated))
    with pytest.raises(ValueError, match="another backend"):
        _index(annotated, backend_factory=Recording(refuse=True), rebuild=rebuild)
    assert _snapshot(index_dir, _ledger(annotated)) == before


def test_a_ledger_without_its_index_is_still_dropped(annotated: TinyLake) -> None:
    first = _index(annotated)
    LocalIndexBackendFactory().reset((annotated.settings.index_dir / NAME).as_uri())
    assert _ledger(annotated).is_dir()
    again = _index(annotated)
    assert again.ok and again.indexed == first.indexed == 3 and again.skipped_done == 0


def test_a_locked_index_is_reported_in_use_through_the_injected_reset(
    annotated: TinyLake,
) -> None:
    factory = Recording()
    assert _index(annotated, backend_factory=factory).ok
    path = annotated.settings.index_dir / NAME
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    holder = LocalIndexBackendFactory()(path.as_uri(), manifest, create=False)
    try:
        with pytest.raises(IndexInUseError, match="nothing was wiped"):
            _index(annotated, backend_factory=factory, rebuild=True)
        assert _ledger(annotated).is_dir() and (path / "index_manifest.json").is_file()
    finally:
        holder.close()
