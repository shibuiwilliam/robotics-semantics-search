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
  or ``make_vespa_backend`` with the same signature; it only runs with ``-m vespa``. A selected
  Vespa test FAILS (it is never skipped) when the server cannot be reached. Every index opened
  through ``backend_spec.factory`` (the contract and scenario modules alike) is closed and reset
  when the module is done, so that no document stays on the server.

Discovery is lazy and honest: a MISSING module skips that backend's tests (reported as skipped);
a module that exists but cannot be imported, or exposes neither name, FAILS collection of its
parameter (it must never silently drop out of the suite).

APPROXIMATE BACKENDS: ``exact_ann`` and ``ann_recall_floor`` live in :class:`BackendSpec`.
Exact backends (reference, local, and Vespa, whose ANN is a brute-force rank expression,
ADR-0014) must reach tolerant recall@k == 1.0; an approximate backend (e.g. HNSW) sets
``exact_ann=False`` and a floor (default 0.95).
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from robosearch.index.base import (
    IndexBackend,
    IndexBackendFactory,
    ResettableIndexBackendFactory,
)
from robosearch.schemas import (
    IndexManifest,
    IndexUnavailableError,
    SegmentDocument,
    StorageURI,
    uri_from_local_path,
)
from robosearch.settings import get_settings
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
            "robosearch.index.vespa_backend", VESPA_FACTORY_NAMES, exact_ann=True, label="vespa"
        ),
    ]


def require_vespa() -> None:
    """FAIL (never skip) a selected Vespa test when the server cannot be reached."""
    from robosearch.index._vespa.deploy import deployed_schemas, http_request

    settings = get_settings()
    try:
        deployed_schemas(config_url=settings.vespa_config_url, timeout_sec=10.0)
        code, _ = http_request("GET", f"{settings.vespa_url}/ApplicationStatus", timeout=10.0)
    except IndexUnavailableError as exc:
        pytest.fail(f"Vespa tests were selected but the server is not usable: {exc}")
    if code != 200:
        pytest.fail(f"Vespa tests were selected but the query endpoint answers HTTP {code}")


class CleaningVespaFactory:
    """The Vespa factory of the suite: remembers every index it is asked to open, so that all of
    them can be removed from the server, also those of tests that never reset their own."""

    def __init__(self, inner: IndexBackendFactory) -> None:
        assert isinstance(inner, ResettableIndexBackendFactory)
        self._inner = inner
        self._opened: list[IndexBackend] = []
        self._locations: set[StorageURI] = set()

    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> IndexBackend:
        self._locations.add(location)  # also when the creation fails half way
        backend = self._inner(location, manifest, create=create)
        self._opened.append(backend)
        return backend

    def reset(self, location: StorageURI) -> None:
        self._inner.reset(location)

    def clean_up(self) -> None:
        for backend in self._opened:
            backend.close()
        failures: list[str] = []
        for location in sorted(self._locations):
            try:
                self._inner.reset(location)
            except (IndexUnavailableError, RuntimeError, ValueError) as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
        assert not failures, f"test indexes were left on the Vespa server: {failures}"


@pytest.fixture(params=_backend_params(), scope="module")
def backend_spec(request: pytest.FixtureRequest) -> Iterator[BackendSpec]:
    spec: BackendSpec | None = request.param
    assert spec is not None
    if spec.name == "vespa":
        require_vespa()
        cleaning = CleaningVespaFactory(spec.factory)
        yield BackendSpec(spec.name, cleaning, spec.exact_ann, spec.ann_recall_floor)
        cleaning.clean_up()  # after every fixture and test that used it
    elif not spec.exact_ann and spec.ann_recall_floor == 1.0:
        yield BackendSpec(spec.name, spec.factory, False, DEFAULT_APPROX_RECALL_FLOOR)
    else:
        yield spec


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
