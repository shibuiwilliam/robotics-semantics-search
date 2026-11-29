"""Backend-factory fixtures for the backend contract suite.

EXPECTED ENTRY POINTS (the contract between this suite and the backend implementers):

* ``robosearch.index.local_backend`` (task P2-10) must expose EITHER
  ``LocalIndexBackendFactory`` OR ``make_local_backend``, any object satisfying
  ``robosearch.index.base.IndexBackendFactory``, i.e. callable as
  ``factory(location: StorageURI, manifest: IndexManifest, *, create: bool = False)
  -> IndexBackend``. ``LocalIndexBackendFactory`` may be a plain function, an instance, or a
  class whose zero-argument constructor yields a callable instance. The location handed in is
  always a ``file://`` URI of a fresh temporary directory.
* ``robosearch.index.vespa_backend`` (Phase 5, optional) exposes ``VespaIndexBackendFactory``
  or ``make_vespa_backend`` with the same signature; it only runs with ``-m vespa``.

Discovery is lazy and honest: a MISSING module skips that backend's tests (reported as skipped);
a module that exists but cannot be imported, or exposes neither name, FAILS collection of its
parameter (it must never silently drop out of the suite).

APPROXIMATE BACKENDS: ``exact_ann`` and ``ann_recall_floor`` live in :class:`BackendSpec`.
Exact backends (reference, local) must reach tolerant recall@k == 1.0; an approximate backend
(e.g. Vespa HNSW) sets ``exact_ann=False`` and a floor (default 0.95).
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from robosearch.index.base import IndexBackend, IndexBackendFactory
from robosearch.schemas import IndexManifest, SegmentDocument, uri_from_local_path
from tests.integration.contract_support import base_manifest, standard_corpus
from tests.integration.reference_backend import ReferenceBackendFactory

LOCAL_FACTORY_NAMES: Final[tuple[str, ...]] = ("LocalIndexBackendFactory", "make_local_backend")
VESPA_FACTORY_NAMES: Final[tuple[str, ...]] = ("VespaIndexBackendFactory", "make_vespa_backend")
DEFAULT_APPROX_RECALL_FLOOR: Final[float] = 0.95

OpenBackend = Callable[..., IndexBackend]


@dataclass(frozen=True)
class BackendSpec:
    name: str
    factory: IndexBackendFactory
    exact_ann: bool = True
    ann_recall_floor: float = 1.0


def _resolve_factory(module_name: str, names: tuple[str, ...]) -> IndexBackendFactory:
    module = importlib.import_module(module_name)
    for name in names:
        obj: object = getattr(module, name, None)
        if obj is None:
            continue
        if inspect.isclass(obj):
            obj = obj()
        if not callable(obj):
            raise TypeError(f"{module_name}.{name} is not callable")
        factory: IndexBackendFactory = obj  # type: ignore[assignment]
        return factory
    raise AttributeError(
        f"{module_name} must define one of {names} (see tests/integration/README.md)"
    )


def _discover(module_name: str, names: tuple[str, ...], *, exact_ann: bool, label: str) -> object:
    """A ``pytest.param`` for an optional backend (skipped if its module does not exist)."""
    try:
        spec = BackendSpec(label, _resolve_factory(module_name, names), exact_ann=exact_ann)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        marks = [pytest.mark.skip(reason=f"{module_name} not implemented yet")]
        if label == "vespa":
            marks.append(pytest.mark.vespa)
        return pytest.param(None, id=label, marks=marks)
    marks_ok = [pytest.mark.vespa] if label == "vespa" else []
    return pytest.param(spec, id=label, marks=marks_ok)


def _backend_params() -> list[object]:
    reference = BackendSpec("reference", ReferenceBackendFactory())
    return [
        pytest.param(reference, id="reference"),
        _discover(
            "robosearch.index.local_backend", LOCAL_FACTORY_NAMES, exact_ann=True, label="local"
        ),
        _discover(
            "robosearch.index.vespa_backend", VESPA_FACTORY_NAMES, exact_ann=False, label="vespa"
        ),
    ]


@pytest.fixture(params=_backend_params(), scope="module")
def backend_spec(request: pytest.FixtureRequest) -> BackendSpec:
    spec: BackendSpec | None = request.param
    assert spec is not None
    if not spec.exact_ann and spec.ann_recall_floor == 1.0:
        return BackendSpec(spec.name, spec.factory, False, DEFAULT_APPROX_RECALL_FLOOR)
    return spec


@pytest.fixture
def manifest() -> IndexManifest:
    return base_manifest()


@pytest.fixture
def open_backend(
    backend_spec: BackendSpec, tmp_path: Path, manifest: IndexManifest
) -> Iterator[OpenBackend]:
    """``open_backend(manifest=None, *, name="idx", create=True)`` -> backend (closed at exit)."""
    opened: list[IndexBackend] = []

    def _open(
        mf: IndexManifest | None = None, *, name: str = "idx", create: bool = True
    ) -> IndexBackend:
        location = uri_from_local_path(tmp_path / name)
        backend = backend_spec.factory(location, mf or manifest, create=create)
        opened.append(backend)
        return backend

    yield _open
    for b in opened:
        b.close()


@pytest.fixture
def empty_backend(open_backend: OpenBackend) -> IndexBackend:
    return open_backend()


@pytest.fixture
def loaded_backend(open_backend: OpenBackend) -> IndexBackend:
    """Fresh backend holding the 320-document standard corpus (safe to mutate)."""
    backend = open_backend()
    report = backend.feed(standard_corpus())
    assert report.n_failed == 0 and report.n_docs == len(standard_corpus())
    return backend


@pytest.fixture(scope="module")
def shared_backend(
    backend_spec: BackendSpec, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[IndexBackend]:
    """READ-ONLY backend with the standard corpus, shared by the whole module (never mutate)."""
    path = tmp_path_factory.mktemp("shared_index")
    backend = backend_spec.factory(uri_from_local_path(path / "idx"), base_manifest(), create=True)
    backend.feed(standard_corpus())
    yield backend
    backend.close()


@pytest.fixture(scope="module")
def corpus() -> tuple[SegmentDocument, ...]:
    return standard_corpus()
