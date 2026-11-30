"""Phase 5 Protocols: fakes satisfy them, the safe default holds, the modules stay thin."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Collection, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import numpy as np
import pytest
from numpy.typing import NDArray

import robosearch
from robosearch.index.base import (
    LEXICAL_SCORER_TANTIVY,
    LEXICAL_SCORER_VESPA,
    VESPA_POINTER_FILE,
    IndexBackend,
    IndexBackendFactory,
    NativeModelScorer,
    ResettableIndexBackendFactory,
    ScorerIdentity,
    backend_scorer_id,
)
from robosearch.ltr.base import LogSink, PartitionListener, PartitionShipper, ShipperStats
from robosearch.schemas import (
    IndexManifest,
    LogEntry,
    LogKind,
    PhysicsBackend,
    PhysicsProvenance,
    StorageURI,
    model_may_score,
)
from robosearch.sim.base import (
    CONSUMED_VIEW_FIELDS,
    ENGINE_INPUT_FIELDS,
    EpisodeEngine,
    PhysicsEngine,
    UnsupportedFeature,
)

pytestmark = pytest.mark.unit

PKG = Path(robosearch.__file__).parent


# ------------------------------------------------------------------ index
class _Declared:
    @property
    def lexical_scorer_id(self) -> str:
        return LEXICAL_SCORER_VESPA


class _Scorer:
    def score_features(
        self, model_key: str, segment_ids: Sequence[str], features: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.zeros(len(segment_ids), dtype=np.float64)


class _Factory:
    def __call__(
        self, location: StorageURI, manifest: IndexManifest, *, create: bool = False
    ) -> IndexBackend:
        raise FileNotFoundError(location)


class _ResettableFactory(_Factory):
    def reset(self, location: StorageURI) -> None:
        return None


def test_backend_scorer_id_is_none_unless_declared() -> None:
    assert isinstance(_Declared(), ScorerIdentity)
    assert backend_scorer_id(_Declared()) == LEXICAL_SCORER_VESPA
    assert backend_scorer_id(object()) is None
    # the safe default: an undeclared backend never lets a model score
    assert not model_may_score(model_scorer_id=None, backend_scorer_id=backend_scorer_id(object()))
    assert LEXICAL_SCORER_TANTIVY != LEXICAL_SCORER_VESPA


def test_factory_and_scorer_protocols() -> None:
    assert isinstance(_Scorer(), NativeModelScorer)
    assert not isinstance(object(), NativeModelScorer)
    assert isinstance(_Factory(), IndexBackendFactory)
    assert not isinstance(_Factory(), ResettableIndexBackendFactory)
    assert isinstance(_ResettableFactory(), ResettableIndexBackendFactory)
    assert VESPA_POINTER_FILE == "vespa_index.json"


# ------------------------------------------------------------------ sim
class _Episode:
    view: object = None

    def reset(self, keyframe_id: int | None) -> None: ...

    def step(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...


class _Engine:
    @property
    def backend(self) -> PhysicsBackend:
        return PhysicsBackend.mujoco

    def provenance(self) -> PhysicsProvenance | None:
        return None

    def unsupported(self, model: Any) -> Sequence[UnsupportedFeature]:
        return ()

    def open_episode(self, model: Any) -> EpisodeEngine:
        return _Episode()


def test_engine_protocols() -> None:
    assert isinstance(_Engine(), PhysicsEngine)
    assert isinstance(_Episode(), EpisodeEngine)
    assert not isinstance(object(), PhysicsEngine)
    assert str(UnsupportedFeature("sensor", "x")) == "sensor: x"


def test_view_field_lists() -> None:
    assert len(set(CONSUMED_VIEW_FIELDS)) == len(CONSUMED_VIEW_FIELDS)
    assert set(ENGINE_INPUT_FIELDS) <= set(CONSUMED_VIEW_FIELDS)


_SHARED_PASS1 = ("controllers", "_pass1", "canonical.py", "_collision.py")


def _data_attributes(source: str) -> set[str]:
    """Attributes read from a variable called ``data`` (or ``self._data``)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Attribute):
            continue
        owner = node.value
        if (isinstance(owner, ast.Name) and owner.id == "data") or (
            isinstance(owner, ast.Attribute) and owner.attr == "_data"
        ):
            found.add(node.attr)
    return found


def test_consumed_view_fields_cover_the_shared_pass1_code() -> None:
    """A new ``data.<field>`` read in the shared code must be added to the contract."""
    roots = {f.split(".")[0] for f in CONSUMED_VIEW_FIELDS}
    paths: list[Path] = []
    for name in _SHARED_PASS1:
        entry = PKG / "sim" / name
        paths += sorted(entry.rglob("*.py")) if entry.is_dir() else [entry]
    used: set[str] = set()
    for path in paths:
        used |= _data_attributes(path.read_text(encoding="utf-8"))
    assert {"qpos", "contact", "efc_force", "time"} <= used, "the scan saw nothing"
    assert used - roots == set()


# ------------------------------------------------------------------ ltr
class _Sink:
    def ensure_schema(self) -> None: ...

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        return len(entries)

    def read(self, kind: LogKind, *, query_ids: Collection[str] | None = None) -> list[LogEntry]:
        return []

    def count(self, kind: LogKind) -> int:
        return 0

    def close(self) -> None: ...


class _Shipper:
    def submit(self, kind: LogKind, partition: Path) -> bool:
        return False

    def stats(self) -> ShipperStats:
        return ShipperStats(0, 0, 0, 1, 0, 0)

    def flush(self, timeout_sec: float) -> bool:
        return True

    def close(self, timeout_sec: float = 5.0) -> None: ...


def test_log_protocols() -> None:
    assert isinstance(_Sink(), LogSink)
    assert isinstance(_Shipper(), PartitionShipper)
    assert not isinstance(_Sink(), PartitionShipper)
    listener: PartitionListener = _Shipper().submit
    assert listener(LogKind.queries, Path("part")) is False


# ------------------------------------------------------------------ weight
@pytest.mark.parametrize(
    "module", ["robosearch.sim.base", "robosearch.ltr.base", "robosearch.index.base"]
)
def test_protocol_modules_load_no_engine_or_service_client(module: str) -> None:
    banned = ("mujoco", "jax", "vespa", "clickhouse_connect", "s3fs", "dagster", "lightgbm")
    code = (
        f"import sys, {module}\n"
        f"bad = [m for m in {banned!r} if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
