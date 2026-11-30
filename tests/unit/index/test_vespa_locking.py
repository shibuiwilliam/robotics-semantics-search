"""The readers-writer discipline, statistics invalidation and multi-batch purges of the Vespa
backend, against the scripted server (P5-A review findings 2, 7, 8)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from robosearch.index._vespa.config import VespaBackendConfig
from robosearch.index._vespa.encoding import enc
from robosearch.index._vespa.layout import META_SCHEMA
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.schemas import IndexUnavailableError, uri_from_local_path
from tests.integration.contract_support import make_doc, make_plan, make_request
from tests.unit.index.vespa_fake import FakeServer, open_fake, root, unavailable

pytestmark = pytest.mark.unit

WAIT = 5.0
BLOCKED_FOR = 0.15
"""How long a blocked call is watched; an unblocked one finishes in about a millisecond."""


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def factory(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> VespaIndexBackendFactory:
    return server.factory(monkeypatch, VespaBackendConfig(io_threads=4))


@pytest.fixture
def backend(factory: VespaIndexBackendFactory, tmp_path: Path) -> Iterator[VespaIndexBackend]:
    with open_fake(factory, tmp_path / "idx") as opened:
        opened.feed([make_doc(i) for i in range(6)])
        yield opened


class Gate:
    """Holds the first matching server call until released."""

    def __init__(self, matches: Callable[[Any], bool] = lambda _: True) -> None:
        self.matches = matches
        self.entered = threading.Event()
        self.release = threading.Event()
        self._lock = threading.Lock()
        self._taken = False

    def __call__(self, argument: Any) -> None:
        with self._lock:
            if self._taken or not self.matches(argument):
                return
            self._taken = True
        self.entered.set()
        assert self.release.wait(WAIT), "the test never released the gate"


class Run:
    """A call on its own thread."""

    def __init__(self, call: Callable[[], object]) -> None:
        self.result: object = None
        self.error: BaseException | None = None

        def target() -> None:
            try:
                self.result = call()
            except BaseException as exc:
                self.error = exc

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def blocked(self) -> bool:
        self.thread.join(BLOCKED_FOR)
        return self.thread.is_alive()

    def done(self) -> object:
        self.thread.join(WAIT)
        assert not self.thread.is_alive()
        assert self.error is None, self.error
        return self.result


def new_id() -> str:
    return make_doc(0).segment_id


@pytest.mark.parametrize("write", ["feed", "delete", "delete_episode"])
def test_recall_and_fetch_wait_for_a_write_in_progress(
    backend: VespaIndexBackend, server: FakeServer, write: str
) -> None:
    gate = Gate()
    if write == "feed":
        server.put_error = lambda doc_id: gate(doc_id)  # returns None: accepted
        writing = Run(lambda: backend.feed([make_doc(1)]))
    elif write == "delete":
        server.before_delete = gate
        writing = Run(lambda: backend.delete([new_id()]))
    else:
        server.before_delete = gate
        writing = Run(lambda: backend.delete_episode(make_doc(0).episode_id))
    assert gate.entered.wait(WAIT)
    server.queries.clear()
    server.gets.clear()
    recall = Run(lambda: backend.recall(make_request("param_only")))
    fetch = Run(lambda: backend.fetch([make_doc(2).segment_id]))
    count = Run(backend.count)
    try:
        assert recall.blocked() and fetch.blocked() and count.blocked()
        assert server.queries == [] and server.gets == [], "nothing was sent to the server"
    finally:
        gate.release.set()
    for run in (writing, recall, fetch, count):
        run.done()  # all finish once the write is through


@pytest.mark.parametrize("write", ["feed", "delete", "delete_episode"])
@pytest.mark.parametrize("reader", ["recall", "fetch"])
def test_a_write_waits_for_a_held_reader(
    backend: VespaIndexBackend, server: FakeServer, write: str, reader: str
) -> None:
    if reader == "recall":
        gate = Gate(lambda body: body["ranking.profile"] == "rs_unranked" and body["hits"] == 7)
        server.before_query = gate
        reading = Run(lambda: backend.recall(make_request("param_only", k=7)))
    else:
        gate = Gate(lambda doc_id: doc_id == enc(make_doc(2).segment_id))
        server.before_get = gate
        reading = Run(lambda: backend.fetch([make_doc(2).segment_id]))
    assert gate.entered.wait(WAIT)
    server.puts.clear()
    server.deletes.clear()
    calls: dict[str, Callable[[], object]] = {
        "feed": lambda: backend.feed([make_doc(1)]),
        "delete": lambda: backend.delete([new_id()]),
        "delete_episode": lambda: backend.delete_episode(make_doc(0).episode_id),
    }
    writing = Run(calls[write])
    try:
        assert writing.blocked()
        assert server.puts == [] and server.deletes == []
    finally:
        gate.release.set()
    reading.done()
    writing.done()
    assert server.puts or server.deletes


def test_close_waits_for_a_held_reader(backend: VespaIndexBackend, server: FakeServer) -> None:
    """A recall queries on its own thread, so only the lock keeps close from cutting it off."""
    gate = Gate()
    server.before_query = gate
    reading = Run(lambda: backend.recall(make_request("param_only")))
    assert gate.entered.wait(WAIT)
    closing = Run(backend.close)
    try:
        assert closing.blocked() and server.closed == 0
    finally:
        gate.release.set()
    assert reading.done()
    closing.done()
    assert server.closed == 1


# ------------------------------------------------------------------------------ statistics
def statistics_queries(server: FakeServer) -> int:
    return sum("all(output(" in str(q["yql"]) for q in server.queries)


def bm25_answer(body: Mapping[str, object]) -> dict[str, Any] | None:
    """Grouping and count queries of the lexical statistics, and no ranked hits."""
    yql = str(body["yql"])
    if "all(output(" in yql:
        sums = {
            f"sum(attribute(len_{f}))": 6.0
            for f in yql.split("all(output(")[1].replace("sum(attribute(len_", "").split("))")
            for f in [f.strip(", ")]
            if f
        }
        answer = root(6)
        answer["children"] = [{"id": "group:root:0", "fields": sums}]
        return answer
    if "lex_" in yql and body["hits"] == 0:
        return root(2)
    if body["ranking.profile"] == "rs_bm25f":
        return root(0)
    return None


def lexical(backend: VespaIndexBackend) -> None:
    backend.recall(make_request("bm25f", plan=make_plan(lexical_query="alpha")))


@pytest.mark.parametrize("write", ["feed", "delete", "failed_feed", "failed_delete"])
def test_every_write_invalidates_the_statistics_also_a_failed_one(
    backend: VespaIndexBackend, server: FakeServer, write: str
) -> None:
    server.responder = bm25_answer
    lexical(backend)
    lexical(backend)
    assert statistics_queries(server) == 1, "cached between writes"
    if write == "feed":
        backend.feed([make_doc(1)])
    elif write == "delete":
        server.responder = None
        assert backend.delete([new_id()]) == 1
        server.responder = bm25_answer
    elif write == "failed_feed":

        def fail(_: str) -> str | None:
            raise unavailable("feed is blocked")

        server.put_error = fail
        with pytest.raises(IndexUnavailableError):
            backend.feed([make_doc(1)])
    else:
        server.responder = None
        server.delete_error = unavailable("delete failed")
        with pytest.raises(IndexUnavailableError):
            backend.delete([new_id()])
        server.responder = bm25_answer
    server.queries.clear()
    lexical(backend)
    assert statistics_queries(server) == 1, "the statistics are read again after the write"
    assert any("lex_" in str(q["yql"]) and q["hits"] == 0 for q in server.queries)


# ------------------------------------------------------------------------------ batches
def bulk(server: FakeServer, index_id: str, schema: str, n: int) -> None:
    for i in range(n):
        sid = f"seg{i:06d}"
        server.docs[(index_id, schema, enc(sid))] = {"c_segment_id": sid}


@pytest.mark.parametrize("through", ["reset", "create"])
def test_a_purge_removes_more_than_one_batch_of_ids(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path, through: str
) -> None:
    path = tmp_path / "idx"
    open_fake(factory, path).close()
    ((index_id, meta),) = server.meta().items()
    bulk(server, index_id, meta["schema_name"], 2_300)
    if through == "reset":
        factory.reset(uri_from_local_path(path))
    else:
        (path / "index_manifest.json").unlink()
        open_fake(factory, path).close()
    assert server.segments().get(index_id, 0) == 0
    assert index_id not in server.meta()
    assert [k for k in server.docs if k[1] == META_SCHEMA and k[2] == index_id] == []


def test_delete_looks_ids_up_in_batches(backend: VespaIndexBackend, server: FakeServer) -> None:
    schema, index_id = next((k[1], k[0]) for k in server.docs if k[1] != META_SCHEMA)
    bulk(server, index_id, schema, 2_300)
    wanted = [f"seg{i:06d}" for i in range(2_300)]
    assert backend.delete(wanted) == 2_300
    assert backend.count() == 6


def test_writes_are_visible_as_soon_as_they_return(backend: VespaIndexBackend) -> None:
    backend.feed([make_doc(100)])
    start = time.monotonic()
    assert backend.count() == 7 and time.monotonic() - start < WAIT
