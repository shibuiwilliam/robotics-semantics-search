"""A scripted in-memory stand-in for the Vespa server (data plane), for hermetic unit tests."""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from robosearch.index._vespa import deploy
from robosearch.index._vespa.client import VespaTransport
from robosearch.index._vespa.config import VespaBackendConfig
from robosearch.index._vespa.layout import META_SCHEMA, VectorLayout
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.schemas import IndexManifest, IndexUnavailableError, uri_from_local_path
from robosearch.settings import Settings
from tests.integration.contract_support import base_manifest

TEST_LAYOUT = VectorLayout(16, 8, 8, 8, 8)
_INDEX = re.compile(r'index_id contains "([0-9a-f]+)"')
_IDS = re.compile(r"c_segment_id in \(([^)]*)\)")

Responder = Callable[[Mapping[str, object]], "dict[str, Any] | None"]


def root(total: int, hits: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"fields": {"totalCount": total}, "coverage": {"full": True}, "children": hits or []}


def hit(segment_id: str, score: float = 0.0, **fields: object) -> dict[str, Any]:
    return {"relevance": score, "fields": {"c_segment_id": segment_id, **fields}}


class FakeServer:
    """Documents keyed by ``(namespace, schema, id)``; queries list the documents of an index
    (optionally restricted by a ``c_segment_id in`` list) unless a ``responder`` answers."""

    def __init__(self) -> None:
        self.docs: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.queries: list[Mapping[str, object]] = []
        self.puts: list[str] = []
        self.opened = 0
        self.closed = 0
        self.responder: Responder | None = None
        self.put_error: Callable[[str], str | None] | None = None
        self.delete_error: Exception | None = None
        self.schemas: set[str] = {META_SCHEMA, TEST_LAYOUT.schema_name}
        self.models: tuple[str, ...] = ()
        self.stale: tuple[str, ...] = ()
        """Deployed files that differ from this code's rendering."""
        self.before_query: Callable[[Mapping[str, object]], None] | None = None
        self.before_get: Callable[[str], None] | None = None
        self.before_delete: Callable[[str], None] | None = None
        self.deletes: list[str] = []
        self.gets: list[str] = []
        self._lock = threading.Lock()

    # -- VespaTransport
    def query(self, body: Mapping[str, object]) -> dict[str, Any]:
        self.queries.append(body)
        if self.before_query is not None:
            self.before_query(body)
        if self.responder is not None:
            answer = self.responder(body)
            if answer is not None:
                return answer
        yql = str(body["yql"])
        found = _INDEX.search(yql)
        assert found is not None, yql
        schema = yql.split(" from ", 1)[1].split()[0]
        wanted = _IDS.search(yql)
        ids = None if wanted is None else set(re.findall(r'"([^"]*)"', wanted[1]))
        with self._lock:
            matching = sorted(
                str(f["c_segment_id"])
                for (ns, s, _), f in self.docs.items()
                if ns == found[1] and s == schema
            )
        if ids is not None:
            matching = [i for i in matching if i in ids]
        asked = int(str(body["hits"]))
        return root(len(matching), [hit(i) for i in matching[:asked]])

    def put(
        self, namespace: str, schema: str, doc_id: str, fields: Mapping[str, object]
    ) -> str | None:
        self.puts.append(doc_id)
        if self.put_error is not None:
            reason = self.put_error(doc_id)
            if reason is not None:
                return reason
        with self._lock:
            self.docs[(namespace, schema, doc_id)] = dict(fields)
        return None

    def get(
        self, namespace: str, schema: str, doc_id: str, field_set: str | None = None
    ) -> dict[str, Any] | None:
        self.gets.append(doc_id)
        if self.before_get is not None:
            self.before_get(doc_id)
        with self._lock:
            return self.docs.get((namespace, schema, doc_id))

    def delete(self, namespace: str, schema: str, doc_id: str) -> None:
        self.deletes.append(doc_id)
        if self.before_delete is not None:
            self.before_delete(doc_id)
        if self.delete_error is not None:
            raise self.delete_error
        with self._lock:
            self.docs.pop((namespace, schema, doc_id), None)

    def close(self) -> None:
        self.closed += 1

    # -- wiring
    def transport(self, url: str, config: VespaBackendConfig) -> VespaTransport:
        self.opened += 1
        return self

    def deployed_schemas(self, *, config_url: str, timeout_sec: float = 0.0) -> frozenset[str]:
        return frozenset(self.schemas)

    def deployed_model_keys(self, *, config_url: str, timeout_sec: float = 0.0) -> tuple[str, ...]:
        return self.models

    def stale_files(
        self, layout: VectorLayout, *, config_url: str, timeout_sec: float = 0.0
    ) -> tuple[str, ...]:
        return self.stale

    def meta(self) -> dict[str, dict[str, Any]]:
        """``index id -> meta document fields``."""
        with self._lock:
            return {k[2]: v for k, v in self.docs.items() if k[1] == META_SCHEMA}

    def segments(self) -> dict[str, int]:
        """``index id -> number of segment documents``."""
        with self._lock:
            return Counter(k[0] for k in self.docs if k[1] != META_SCHEMA)

    def factory(
        self, monkeypatch: pytest.MonkeyPatch, config: VespaBackendConfig | None = None
    ) -> VespaIndexBackendFactory:
        monkeypatch.setattr(deploy, "deployed_schemas", self.deployed_schemas)
        monkeypatch.setattr(deploy, "deployed_model_keys", self.deployed_model_keys)
        monkeypatch.setattr(deploy, "stale_files", self.stale_files, raising=False)
        return VespaIndexBackendFactory(
            config, settings=Settings(_env_file=None), transport_factory=self.transport
        )


class Unreachable:
    """Fails the test when anything tries to contact a server."""

    def __call__(self, *args: object, **kwargs: object) -> Any:
        raise AssertionError("the server was contacted")


def no_server_factory(monkeypatch: pytest.MonkeyPatch) -> VespaIndexBackendFactory:
    monkeypatch.setattr(deploy, "http_request", Unreachable())
    return VespaIndexBackendFactory(
        settings=Settings(_env_file=None), transport_factory=Unreachable()
    )


def open_fake(
    factory: VespaIndexBackendFactory,
    path: Path,
    manifest: IndexManifest | None = None,
    *,
    create: bool = True,
) -> VespaIndexBackend:
    return factory(uri_from_local_path(path), manifest or base_manifest(), create=create)


def unavailable(message: str = "down") -> IndexUnavailableError:
    return IndexUnavailableError(message)
