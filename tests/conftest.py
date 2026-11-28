"""Shared pytest configuration. Tests are hermetic: no network, no model downloads, no secrets."""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from robosearch.schemas import (
    CandidatePayload,
    EpisodeRecord,
    FeatureLog,
    IndexManifest,
    ParsedSearchPlan,
    QueryLogRecord,
    SegmentDocument,
)
from tests.fixture_support import (
    isolate_environment,
    load_episodes,
    load_feature_logs,
    load_index_manifest,
    load_payloads,
    load_plans,
    load_query_log,
    load_segments,
    materialize_fixture_lake,
)

# Invariant 13: offline, forced (not setdefault) so a developer's shell cannot leak network
# access into collection-time imports either; the autouse fixture below re-asserts it per test.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


@pytest.fixture(autouse=True)
def _hermetic_environment(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[None]:
    """Per-test isolation: strip secrets/``ROBOSEARCH_*``, force offline, data dir -> tmp_path, and
    disable the ``.env`` file (``ROBOSEARCH_ENV_FILE=""``)."""
    from robosearch.settings import clear_settings_cache

    clear_settings_cache()
    isolate_environment(monkeypatch, tmp_path / "data")
    try:
        yield
    finally:
        clear_settings_cache()


_LOOPBACK_NAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost"})


def _is_local_address(family: int, address: object) -> bool:
    """AF_UNIX, or an AF_INET/AF_INET6 address whose host is loopback (``localhost`` included)."""
    if family == socket.AF_UNIX:
        return True
    if not isinstance(address, tuple) or not address:
        return False
    host = str(address[0])  # pyright: ignore[reportUnknownArgumentType]
    if host.lower() in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def _block_real_network(  # pyright: ignore[reportUnusedFunction]
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invariant 13: ``socket.connect``/``connect_ex`` to anything but AF_UNIX or loopback fails.

    Raises ``AssertionError`` (not ``OSError``) so library retry/fallback code cannot swallow
    it. Tests with their own stricter fixtures (``test_api_guard.no_network``) patch on top of
    this and are restored first.
    """
    original_connect = socket.socket.connect
    original_connect_ex = socket.socket.connect_ex

    def _guarded_connect(self: socket.socket, address: object, /) -> None:
        if not _is_local_address(self.family, address):
            raise AssertionError(f"real network access blocked in tests: connect({address!r})")
        original_connect(self, address)  # pyright: ignore[reportArgumentType]

    def _guarded_connect_ex(self: socket.socket, address: object, /) -> int:
        if not _is_local_address(self.family, address):
            raise AssertionError(f"real network access blocked in tests: connect_ex({address!r})")
        return original_connect_ex(self, address)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)


@pytest.fixture
def fixture_lake(tmp_path: Path) -> Path:
    """Writable copy of ``tests/fixtures`` whose ``file://`` URIs point into the copy."""
    return materialize_fixture_lake(tmp_path / "fixture_lake")


@pytest.fixture
def fixture_episodes(fixture_lake: Path) -> list[EpisodeRecord]:
    """The 3 fixture ``EpisodeRecord`` with URIs rebased onto ``fixture_lake``."""
    return load_episodes(fixture_lake)


@pytest.fixture
def fixture_segments(fixture_lake: Path) -> list[SegmentDocument]:
    """The 30 fixture ``SegmentDocument`` with URIs rebased onto ``fixture_lake``."""
    return load_segments(fixture_lake)


@pytest.fixture
def fixture_plans() -> dict[str, ParsedSearchPlan]:
    """Example plans keyed by file stem (no URIs inside, read from the committed tree)."""
    return load_plans()


@pytest.fixture
def fixture_manifest() -> IndexManifest:
    """``IndexManifest`` matching the fixture vector dims (provider ``mock``)."""
    return load_index_manifest()


@pytest.fixture
def fixture_query_log(fixture_lake: Path) -> QueryLogRecord:
    """The logged hybrid query; ``query_vectors_ref`` points at a real file in ``fixture_lake``."""
    return load_query_log(fixture_lake)


@pytest.fixture
def fixture_feature_logs() -> list[FeatureLog]:
    """Three ``FeatureLog`` rows (one with a DTW match, one wrist-only video, one not displayed)."""
    return load_feature_logs()


@pytest.fixture
def fixture_payloads(fixture_lake: Path) -> list[CandidatePayload]:
    """Three ``CandidatePayload`` (same candidates as ``fixture_feature_logs``)."""
    return load_payloads(fixture_lake)
