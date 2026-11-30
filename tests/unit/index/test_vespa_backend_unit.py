"""`VespaIndexBackend` against a scripted server: location files, error handling, refusals.

The retrieval behaviour itself is proved by the contract suite against a real server
(``tests/integration/test_backend_contract.py -m vespa``).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.index._local.errors import IndexClosedError, IndexCorruptedError
from robosearch.index._vespa import deploy
from robosearch.index._vespa.config import VespaBackendConfig
from robosearch.index._vespa.encoding import enc
from robosearch.index._vespa.layout import (
    LEXICAL_FIELD_NAMES,
    META_NAMESPACE,
    META_SCHEMA,
    VectorLayout,
)
from robosearch.index.base import (
    VESPA_POINTER_FILE,
    IndexBackend,
    NativeModelScorer,
    ResettableIndexBackendFactory,
    ScorerIdentity,
    backend_scorer_id,
)
from robosearch.index.local_backend import IndexLockedError
from robosearch.index.vespa_backend import VespaIndexBackend, VespaIndexBackendFactory
from robosearch.schemas import (
    LEXICAL_SCORER_VESPA,
    EventQuery,
    IndexManifest,
    IndexUnavailableError,
    ManifestMismatchError,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    RangeFilter,
    RecallChannel,
    RecallRequest,
    SoftBoost,
    feature_names,
    native_model_key,
    uri_from_local_path,
)
from tests.integration.contract_support import (
    ALL_LEGS,
    base_manifest,
    drop_vector_field,
    make_doc,
    make_plan,
    make_request,
    replace_vector_field,
)
from tests.unit.index.vespa_fake import (
    TEST_LAYOUT,
    FakeServer,
    hit,
    no_server_factory,
    open_fake,
    root,
    unavailable,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
KEY = native_model_key("unit model")
N_FEATURES = len(feature_names())


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def factory(server: FakeServer, monkeypatch: pytest.MonkeyPatch) -> VespaIndexBackendFactory:
    return server.factory(monkeypatch)


@pytest.fixture
def backend(factory: VespaIndexBackendFactory, tmp_path: Path) -> Any:
    opened = open_fake(factory, tmp_path / "idx")
    yield opened
    opened.close()


def pointer_of(path: Path) -> dict[str, Any]:
    return json.loads((path / VESPA_POINTER_FILE).read_text(encoding="utf-8"))


def segment_docs(server: FakeServer) -> list[tuple[str, str, str]]:
    return [k for k in server.docs if k[1] != META_SCHEMA]


# ------------------------------------------------------------------------------ protocols
def test_protocols_and_scorer_identity(
    backend: VespaIndexBackend, factory: VespaIndexBackendFactory
) -> None:
    assert isinstance(backend, IndexBackend)
    assert isinstance(backend, ScorerIdentity) and isinstance(backend, NativeModelScorer)
    assert backend_scorer_id(backend) == LEXICAL_SCORER_VESPA
    assert isinstance(factory, ResettableIndexBackendFactory)
    assert isinstance(VespaIndexBackendFactory(), ResettableIndexBackendFactory)


def test_import_needs_no_server_and_no_vespa_extra() -> None:
    code = (
        "import socket, sys\n"
        "def refuse(*a, **k): raise AssertionError('network used')\n"
        "socket.socket.connect = refuse\n"
        "socket.create_connection = refuse\n"
        "for name in ('vespa', 'httpr'):\n"
        "    sys.modules[name] = None\n"
        "import robosearch.index.vespa_backend as m\n"
        "m.VespaIndexBackendFactory()\n"
        "import robosearch.index._vespa.deploy, robosearch.index._vespa.client\n"
        "print('ok')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=ROOT
    )
    assert done.returncode == 0 and done.stdout.strip() == "ok", done.stderr


# ------------------------------------------------------------------------------ location
def test_missing_index_without_create_contacts_nothing_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    factory = no_server_factory(monkeypatch)
    with pytest.raises(FileNotFoundError):
        open_fake(factory, tmp_path / "nowhere", create=False)
    assert not (tmp_path / "nowhere").exists()
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        open_fake(factory, tmp_path / "empty", create=False)


@pytest.mark.parametrize("name", ["docs.duckdb", "tantivy"])
def test_a_local_index_directory_is_refused_and_untouched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    factory = no_server_factory(monkeypatch)
    path = tmp_path / "idx"
    path.mkdir()
    (path / name).write_text("local")
    (path / "index_manifest.json").write_text(base_manifest().model_dump_json())
    before = sorted(p.name for p in path.iterdir())
    for create in (True, False):
        with pytest.raises(ValueError, match="local index"):
            open_fake(factory, path, create=create)
    with pytest.raises(ValueError, match="local index"):
        factory.reset(uri_from_local_path(path))
    assert sorted(p.name for p in path.iterdir() if p.name != "writer.lock") == before


def test_create_writes_pointer_meta_document_and_manifest(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    with open_fake(factory, path) as backend:
        assert backend.count() == 0
    pointer = pointer_of(path)
    assert set(pointer) == {"layout_version", "index_id", "schema"}
    assert pointer["schema"] == TEST_LAYOUT.schema_name and len(pointer["index_id"]) == 32
    meta = server.docs[(META_NAMESPACE, META_SCHEMA, pointer["index_id"])]
    stored = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    assert IndexManifest.model_validate_json(meta["manifest"]) == stored == base_manifest()
    assert meta["schema_name"] == pointer["schema"]
    for text in [p.read_text() for p in path.glob("*.json")] + [json.dumps(meta)]:
        assert "127.0.0.1" not in text and "http" not in text
    assert server.closed == server.opened == 1


def test_layout_choice_prefers_the_exact_then_the_smallest_covering_one(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    manifest = drop_vector_field(base_manifest(), "motion_sensor_emb_robot")
    big = VectorLayout(16, 8, 8, 8, 64)
    server.schemas |= {big.schema_name}
    open_fake(factory, tmp_path / "a", manifest).close()
    assert pointer_of(tmp_path / "a")["schema"] == TEST_LAYOUT.schema_name
    exact = VectorLayout(16, 8, 8, 8, 0)
    server.schemas |= {exact.schema_name}
    open_fake(factory, tmp_path / "b", manifest).close()
    assert pointer_of(tmp_path / "b")["schema"] == exact.schema_name


def test_create_without_a_covering_layout_names_the_deploy_command(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    manifest = replace_vector_field(base_manifest(), "text_emb", dims=48)
    with pytest.raises(IndexUnavailableError, match=r"deploy --layout 48,8,8,8,8"):
        open_fake(factory, tmp_path / "idx", manifest)
    assert not (tmp_path / "idx" / "index_manifest.json").exists()
    assert server.docs == {}
    open_fake(factory, tmp_path / "idx").close()  # the lock was released


def test_float32_manifest_is_refused(factory: VespaIndexBackendFactory, tmp_path: Path) -> None:
    from robosearch.schemas import VectorDType

    manifest = replace_vector_field(base_manifest(), "text_emb", dtype=VectorDType.float32)
    with pytest.raises(ValueError, match="float16"):
        open_fake(factory, tmp_path / "idx", manifest)


def test_manifest_file_is_written_last(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    server.put_error = lambda _: "no thanks"
    with pytest.raises(IndexUnavailableError, match="no thanks"):
        open_fake(factory, path)
    assert not (path / "index_manifest.json").exists()
    with pytest.raises(FileNotFoundError):
        open_fake(factory, path, create=False)
    server.put_error = None
    open_fake(factory, path).close()  # create=True completes the interrupted creation
    assert (path / "index_manifest.json").exists()


@pytest.mark.parametrize("create", [True, False])
def test_manifest_mismatch_is_refused_before_the_server_is_contacted(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path, create: bool
) -> None:
    open_fake(factory, tmp_path / "idx").close()
    opened = server.opened
    other = replace_vector_field(base_manifest(), "text_emb", revision="other")
    server.schemas = set()  # a server problem must not hide the mismatch
    with pytest.raises(ManifestMismatchError):
        open_fake(factory, tmp_path / "idx", other, create=create)
    assert server.opened == opened


def test_a_wiped_server_is_unavailable_never_an_empty_index(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    open_fake(factory, path).close()
    saved = dict(server.docs)
    server.docs.clear()
    for create in (True, False):
        with pytest.raises(IndexUnavailableError, match="rebuild"):
            open_fake(factory, path, create=create)
    assert server.docs == {}, "nothing is silently re-created"
    server.docs.update(saved)
    open_fake(factory, path, create=False).close()


def test_a_missing_schema_names_the_deploy_command(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    open_fake(factory, tmp_path / "idx").close()
    server.schemas = {META_SCHEMA}
    with pytest.raises(IndexUnavailableError, match=r"deploy --layout 16,8,8,8,8"):
        open_fake(factory, tmp_path / "idx", create=False)


def test_a_meta_document_with_another_manifest_is_refused(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    open_fake(factory, path).close()
    key = (META_NAMESPACE, META_SCHEMA, pointer_of(path)["index_id"])
    other = replace_vector_field(base_manifest(), "text_emb", revision="other")
    server.docs[key] = {**server.docs[key], "manifest": other.model_dump_json()}
    with pytest.raises(ManifestMismatchError):
        open_fake(factory, path, create=False)


def test_a_manifest_without_pointer_is_corrupt_and_never_reset(
    factory: VespaIndexBackendFactory, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    path.mkdir()
    (path / "index_manifest.json").write_text(base_manifest().model_dump_json())
    with pytest.raises(IndexCorruptedError):
        open_fake(factory, path, create=False)
    with pytest.raises(ValueError, match="not a Vespa index"):
        factory.reset(uri_from_local_path(path))
    assert (path / "index_manifest.json").exists()


def test_one_open_per_location(factory: VespaIndexBackendFactory, tmp_path: Path) -> None:
    path = tmp_path / "idx"
    first = open_fake(factory, path)
    with pytest.raises(IndexLockedError):
        open_fake(factory, path)
    with pytest.raises(IndexLockedError):
        factory.reset(uri_from_local_path(path))
    assert (path / "index_manifest.json").exists() and first.count() == 0
    first.close()
    first.close()
    open_fake(factory, path, create=False).close()


# ------------------------------------------------------------------------------ reset
def test_reset_removes_documents_meta_and_owned_files_only(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path, other = tmp_path / "idx", tmp_path / "other"
    with open_fake(factory, path) as backend:
        backend.feed([make_doc(i) for i in range(5)])
    with open_fake(factory, other) as backend:
        backend.feed([make_doc(i) for i in range(3)])
    (path / "notes.txt").write_text("keep")
    factory.reset(uri_from_local_path(path))
    assert sorted(p.name for p in path.iterdir()) == ["notes.txt", "writer.lock"]
    other_id = pointer_of(other)["index_id"]
    assert {k[0] for k in segment_docs(server)} == {other_id} and len(segment_docs(server)) == 3
    assert [k for k in server.docs if k[1] == META_SCHEMA] == [
        (META_NAMESPACE, META_SCHEMA, other_id)
    ]
    factory.reset(uri_from_local_path(path))  # idempotent
    assert server.closed == server.opened


def test_reset_of_a_missing_or_empty_directory_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    factory = no_server_factory(monkeypatch)
    factory.reset(uri_from_local_path(tmp_path / "nowhere" / "idx"))
    assert not (tmp_path / "nowhere").exists()
    (tmp_path / "empty").mkdir()
    factory.reset(uri_from_local_path(tmp_path / "empty"))


def test_interrupted_reset_leaves_no_index_and_is_completed_later(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    with open_fake(factory, path) as backend:
        backend.feed([make_doc(i) for i in range(4)])
    server.delete_error = unavailable("gone mid-reset")
    with pytest.raises(IndexUnavailableError, match="gone mid-reset"):
        factory.reset(uri_from_local_path(path))
    assert not (path / "index_manifest.json").exists() and (path / VESPA_POINTER_FILE).exists()
    with pytest.raises(FileNotFoundError):
        open_fake(factory, path, create=False)
    server.delete_error = None
    old = pointer_of(path)["index_id"]
    with open_fake(factory, path) as fresh:  # create=True completes the reset
        assert fresh.count() == 0
    assert pointer_of(path)["index_id"] != old
    assert segment_docs(server) == []
    assert (META_NAMESPACE, META_SCHEMA, old) not in server.docs


def test_reset_with_an_unreachable_config_server_removes_nothing(
    factory: VespaIndexBackendFactory,
    server: FakeServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "idx"
    open_fake(factory, path).close()

    def down(**_: object) -> frozenset[str]:
        raise unavailable()

    monkeypatch.setattr(deploy, "deployed_schemas", down)
    with pytest.raises(IndexUnavailableError):
        factory.reset(uri_from_local_path(path))
    assert (path / "index_manifest.json").exists() and (path / VESPA_POINTER_FILE).exists()


# ------------------------------------------------------------------------------ feed
def test_server_rejections_are_counted_and_the_rest_is_written(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    bad = make_doc(1)
    server.put_error = lambda d: "field too odd" if d == enc(bad.segment_id) else None
    report = backend.feed([make_doc(0), bad, make_doc(2)])
    assert (report.n_docs, report.n_failed, len(report.errors)) == (2, 1, 1)
    assert bad.segment_id in report.errors[0] and "field too odd" in report.errors[0]
    assert len(segment_docs(server)) == 2


def test_a_server_failure_raises_after_every_put_of_the_chunk_ended(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    docs = [make_doc(i) for i in range(20)]
    in_flight = [0]
    lock = threading.Lock()

    def slow(doc_id: str) -> str | None:
        if doc_id == enc(docs[0].segment_id):
            raise unavailable("feed is blocked")
        with lock:
            in_flight[0] += 1
        time.sleep(0.005)
        with lock:
            in_flight[0] -= 1
        return None

    server.put_error = slow
    with pytest.raises(IndexUnavailableError, match="feed is blocked"):
        backend.feed(docs)
    assert in_flight[0] == 0, "no put may still run after feed returned"


def test_duplicates_the_last_wins_and_rejected_versions_do_not_replace(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    one = make_doc(1, overrides={"auto_caption_en": "first"})
    two = make_doc(1, overrides={"auto_caption_en": "second"})
    broken = make_doc(1, overrides={"vectors.text_emb": [0.5] * 17})
    report = backend.feed([one, two, broken])
    assert (report.n_docs, report.n_failed) == (1, 1) and len(server.puts) == 2  # meta + one
    (stored,) = backend.fetch([one.segment_id])
    assert stored.auto_caption_en == "second"


def test_writes_hold_the_exclusive_lock_in_chunks(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    factory = server.factory(monkeypatch, VespaBackendConfig(write_chunk_docs=4, io_threads=2))
    with open_fake(factory, tmp_path / "idx") as backend:
        first_chunk_done = threading.Event()
        release = threading.Event()
        seen: list[int] = []
        docs = [make_doc(i) for i in range(12)]
        blocker = enc(docs[4].segment_id)

        def gate(doc_id: str) -> str | None:
            if doc_id == blocker:
                first_chunk_done.set()
                assert release.wait(5)
            return None

        server.put_error = gate
        writer = threading.Thread(target=lambda: backend.feed(docs))
        writer.start()
        assert first_chunk_done.wait(5)
        reader = threading.Thread(target=lambda: seen.append(backend.count()))
        reader.start()
        time.sleep(0.05)
        assert seen == [], "a reader waits while a chunk is being written"
        release.set()
        writer.join(10)
        reader.join(10)
        assert seen and seen[0] >= 8, "the reader goes before the next chunk"
        assert backend.count() == 12


def test_delete_and_delete_episode_return_what_they_removed(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    docs = [make_doc(i) for i in range(6)]
    backend.feed(docs)
    ids = [d.segment_id for d in docs]
    assert backend.delete([ids[0], ids[0], "unknown", "", "x\x00"]) == 1
    assert backend.delete([]) == 0 and backend.delete(["unknown"]) == 0
    assert backend.count() == 5
    assert backend.delete_episode("") == 0 and backend.delete_episode("e\x00") == 0


# ------------------------------------------------------------------------------ recall
def request_of(leg: str, **kw: Any) -> RecallRequest:
    return make_request(leg, **kw)


def test_invalid_requests_raise_before_anything_is_sent(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    manifest = drop_vector_field(base_manifest(), "motion_sensor_emb_robot")
    with open_fake(factory, tmp_path / "idx", manifest) as backend:
        server.queries.clear()
        bad_filter = RangeFilter.model_construct(field="params.nope", gte=1.0)
        bad_plan = ParsedSearchPlan.model_construct(
            hard_filters=(bad_filter,),
            soft_boosts=(),
            lexical_query="omega",
            event_query=None,
        )
        requests = [
            request_of("bm25f", plan=bad_plan),
            request_of("param_only", plan=bad_plan),
            request_of("ann_text:text_to_text_emb", vector=[1.0] * 15),
            request_of("ann_motion_robot:motion_to_robot"),  # undeclared by this manifest
            RecallRequest.model_construct(
                channel=RecallChannel.ann_text,
                k=5,
                plan=make_plan(),
                vector_key=QueryVectorKey.text_to_text_emb,
                vector=None,
                sax_tokens={},
            ),
            RecallRequest.model_construct(
                channel=RecallChannel.ann_text,
                k=5,
                plan=make_plan(),
                vector_key=QueryVectorKey.text_to_text_emb,
                vector=(0.0,) * 16,
                sax_tokens={},
            ),
            RecallRequest.model_construct(
                channel=RecallChannel.ann_text,
                k=5,
                plan=make_plan(),
                vector_key=QueryVectorKey.text_to_text_emb,
                vector=(float("nan"),) * 16,
                sax_tokens={},
            ),
            RecallRequest.model_construct(
                channel=RecallChannel.sax_ngram, k=5, plan=make_plan(), sax_tokens={}
            ),
            RecallRequest.model_construct(
                channel=RecallChannel.bm25f, k=5, plan=make_plan(), sax_tokens={}
            ),
            RecallRequest.model_construct(
                channel=RecallChannel.event_phrase, k=5, plan=make_plan(), sax_tokens={}
            ),
            request_of(
                "param_only",
                soft_boosts=[SoftBoost(filter=RangeFilter(field="start_sec", gte=1.0))] * 17,
            ),
            request_of(
                "param_only",
                plan=ParsedSearchPlan.model_construct(
                    hard_filters=(),
                    soft_boosts=(SoftBoost.model_construct(filter=bad_filter, weight=1.0),),
                ),
            ),
            request_of(
                "event_phrase",
                plan=make_plan(
                    event_query=EventQuery(
                        tokens=(PhysicsEventType.CONTACT_START,) * 9, ordered=False
                    )
                ),
            ),
        ]
        for request in requests:
            with pytest.raises(ValueError):
                backend.recall(request)
        assert server.queries == []


def test_a_filter_nothing_can_match_sends_no_query(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    server.queries.clear()
    nothing = [RangeFilter(field="params.robot_model", eq="")]
    for leg in ALL_LEGS:
        assert backend.recall(make_request(leg, hard_filters=nothing)) == []
    assert server.queries == []


def test_every_query_is_scoped_complete_and_sorted(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    server.queries.clear()
    for leg in ALL_LEGS:
        backend.recall(make_request(leg))
    assert server.queries
    for body in server.queries:
        assert body["ranking.softtimeout.enable"] is False
        assert str(body["timeout"]).endswith("ms")
        assert body["sorting"] == "-[rank] +raw(c_segment_id)"
        assert 'index_id contains "' in str(body["yql"])


@pytest.mark.parametrize(
    "answer",
    [
        root(3, [hit("a")]),  # fewer hits than match
        root(1, [{"relevance": 1.0, "fields": {}}]),  # a hit without its id
        root(1, [{"relevance": "NaN", "fields": {"c_segment_id": "a"}}]),
        root(2, [hit("a"), hit("a")]),
        {"coverage": {"full": True}},
    ],
)
def test_a_partial_answer_is_an_error(
    backend: VespaIndexBackend, server: FakeServer, answer: dict[str, Any]
) -> None:
    server.responder = lambda _: answer
    with pytest.raises(IndexUnavailableError):
        backend.recall(make_request("param_only", k=10))


def test_event_candidates_above_the_limit_raise_instead_of_truncating(
    server: FakeServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    factory = server.factory(monkeypatch, VespaBackendConfig(max_event_candidates=2))
    with open_fake(factory, tmp_path / "idx") as backend:
        server.responder = lambda _: root(3)
        with pytest.raises(IndexUnavailableError, match="3 candidates"):
            backend.recall(make_request("event_phrase", k=1))


def test_a_candidate_without_its_events_is_an_error(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    def answer(body: Mapping[str, object]) -> dict[str, Any]:
        return root(1) if body["hits"] == 0 else root(1, [hit("a")])

    server.responder = answer
    with pytest.raises(IndexUnavailableError, match="events"):
        backend.recall(make_request("event_phrase"))


def test_fetch_refuses_a_damaged_or_foreign_stored_document(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    a, b = make_doc(1), make_doc(2)
    backend.feed([a, b])
    keys = {k[2]: k for k in segment_docs(server)}
    key_a = keys[enc(a.segment_id)]
    server.docs[key_a] = {"doc": server.docs[keys[enc(b.segment_id)]]["doc"]}
    with pytest.raises(IndexCorruptedError):
        backend.fetch([a.segment_id])
    server.docs[key_a] = {"doc": "{"}
    with pytest.raises(IndexCorruptedError):
        backend.fetch([a.segment_id])
    server.docs[key_a] = {}
    with pytest.raises(IndexCorruptedError):
        backend.fetch([a.segment_id])


def test_a_closed_backend_refuses_every_call(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    backend = open_fake(factory, tmp_path / "idx")
    backend.close()
    calls = [
        backend.count,
        backend.manifest,
        lambda: backend.fetch(["a"]),
        lambda: backend.fetch([]),
        lambda: backend.feed([make_doc(1)]),
        lambda: backend.delete(["a"]),
        lambda: backend.delete_episode("e"),
        lambda: backend.recall(make_request("param_only")),
        lambda: backend.score_features(KEY, ["a"], np.zeros((1, N_FEATURES))),
    ]
    for call in calls:
        with pytest.raises(IndexClosedError):
            call()
    assert server.closed == 1


# ------------------------------------------------------------------------------ native scoring
@pytest.fixture
def scorer(backend: VespaIndexBackend, server: FakeServer) -> tuple[VespaIndexBackend, list[str]]:
    docs = [make_doc(i) for i in range(3)]
    backend.feed(docs)
    server.models = (KEY,)
    return backend, [d.segment_id for d in docs]


def echo(ids: list[str], x: np.ndarray[Any, Any], *, damage: float = 0.0) -> Any:
    def answer(body: Mapping[str, object]) -> dict[str, Any]:
        hits = [
            hit(
                s,
                float(i),
                matchfeatures={
                    f"ltr_{f}": float(x[i, j]) + (damage if (i, j) == (1, 2) else 0.0)
                    for j, f in enumerate(feature_names())
                },
            )
            for i, s in enumerate(ids)
        ]
        return root(len(ids), hits[::-1])

    return answer


def test_scores_are_aligned_with_the_ids(
    scorer: tuple[VespaIndexBackend, list[str]], server: FakeServer
) -> None:
    backend, ids = scorer
    x = np.arange(3 * N_FEATURES, dtype=np.float64).reshape(3, N_FEATURES)
    server.responder = echo(ids, x)
    assert backend.score_features(KEY, ids, x).tolist() == [0.0, 1.0, 2.0]
    body = server.queries[-1]
    assert body["ranking.profile"] == f"native_{KEY}"
    cells: Any = body[f"input.query(x_{feature_names()[1]})"]
    assert [c["value"] for c in cells["cells"]] == [x[i, 1] for i in range(3)]


def test_a_feature_that_did_not_arrive_is_an_error(
    scorer: tuple[VespaIndexBackend, list[str]], server: FakeServer
) -> None:
    backend, ids = scorer
    x = np.ones((3, N_FEATURES))
    server.responder = echo(ids, x, damage=-1.0)
    with pytest.raises(IndexUnavailableError, match=feature_names()[2]):
        backend.score_features(KEY, ids, x)


def test_scoring_refusals_send_nothing(
    scorer: tuple[VespaIndexBackend, list[str]], server: FakeServer
) -> None:
    backend, ids = scorer
    x = np.zeros((3, N_FEATURES))
    nan = x.copy()
    nan[0, 0] = np.nan
    inf = x.copy()
    inf[2, 1] = np.inf
    server.queries.clear()
    cases: list[tuple[str, list[str], Any]] = [
        (KEY, [], np.zeros((0, N_FEATURES))),
        (KEY, [ids[0], ids[0], ids[1]], x),
        (KEY, ids, x[:2]),
        (KEY, ids, x[:, :-1]),
        (KEY, ids, x.ravel()),
        (KEY, ids, nan),
        (KEY, ids, inf),
        ("model", ids, x),
        (native_model_key("not deployed"), ids, x),
        (KEY, [ids[0], "a\x00", ids[2]], x),
    ]
    for key, wanted, features in cases:
        with pytest.raises(ValueError):
            backend.score_features(key, wanted, features)
    assert server.queries == []
    with pytest.raises(ValueError, match="not in this index"):
        backend.score_features(KEY, [ids[0], ids[1], "unknown"], x)


# ------------------------------------------------------------------ guards (review finding 9)
def test_a_subnormal_boost_weight_is_refused_before_anything_is_sent(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    """The server corrupts a subnormal query weight (measured: 5e-324 arrived as 1.75e+177)."""
    smallest = 2.2250738585072014e-308
    boost = RangeFilter(field="start_sec", gte=0.0)
    for weight in (5e-324, 1e-310, math.nextafter(smallest, 0.0)):
        server.queries.clear()
        request = make_request("param_only", soft_boosts=[SoftBoost(filter=boost, weight=weight)])
        with pytest.raises(ValueError, match="weight"):
            backend.recall(request)
        assert server.queries == []
    for weight in (smallest, 1e-300, 1.0):
        backend.recall(
            make_request("param_only", soft_boosts=[SoftBoost(filter=boost, weight=weight)])
        )


def test_a_subnormal_field_boost_is_refused() -> None:
    boosts = {"task": 3.0, "events": 2.0, "caption": 5e-324, "entities": 1.0}
    with pytest.raises(ValueError, match="caption"):
        VespaBackendConfig(field_boosts=boosts)


def test_more_matches_than_one_answer_holds_is_an_error_not_a_prefix(
    backend: VespaIndexBackend, server: FakeServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.index._vespa import search

    monkeypatch.setattr(search, "MAX_HITS", 5)
    server.responder = lambda body: root(8, [hit(f"s{i}") for i in range(int(str(body["hits"])))])
    with pytest.raises(IndexUnavailableError, match="at most 5"):
        backend.recall(make_request("param_only", k=10))
    assert len(backend.recall(make_request("param_only", k=5))) == 5


def test_another_schema_name_on_the_server_is_corrupt(
    factory: VespaIndexBackendFactory, server: FakeServer, tmp_path: Path
) -> None:
    path = tmp_path / "idx"
    open_fake(factory, path).close()
    key = (META_NAMESPACE, META_SCHEMA, pointer_of(path)["index_id"])
    server.docs[key] = {**server.docs[key], "schema_name": "segment_t1_w1_p1_c1_r1"}
    with pytest.raises(IndexCorruptedError, match="another schema"):
        open_fake(factory, path, create=False)


def test_a_zero_score_is_not_a_lexical_match(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    zero = {f"comp_{c}": 0.0 for c in ("task", "events", "caption", "entities")}

    def answer(body: Mapping[str, object]) -> dict[str, Any] | None:
        yql = str(body["yql"])
        if body["ranking.profile"] == "rs_bm25f":
            return root(2, [hit("a", 0.5, matchfeatures=zero), hit("b", 0.0, matchfeatures=zero)])
        if "all(output(" in yql:
            found = root(2)
            sums = {f"sum(attribute(len_{f}))": 2.0 for f in LEXICAL_FIELD_NAMES}
            found["children"] = [{"id": "group:root:0", "fields": sums}]
            return found
        return root(1) if "lex_" in yql else None

    server.responder = answer
    got = backend.recall(make_request("bm25f", plan=make_plan(lexical_query="alpha")))
    assert [h.segment_id for h in got] == ["a"]


def test_event_hits_are_ordered_by_score_then_id_whatever_the_server_order(
    backend: VespaIndexBackend, server: FakeServer
) -> None:
    events = "FORCE_SPIKE_Z TANGENTIAL_SLIP"
    spaced = "FORCE_SPIKE_Z CONTACT_END TANGENTIAL_SLIP"
    found = [
        hit("d", events=events),
        hit("b", events=spaced),
        hit("c", events=events),
        hit("a", events=spaced),
    ]
    server.responder = lambda body: root(4) if body["hits"] == 0 else root(4, found)
    got = backend.recall(make_request("event_phrase"))
    assert [(h.segment_id, h.score) for h in got] == [
        ("c", 1.0),
        ("d", 1.0),
        ("a", 0.5),
        ("b", 0.5),
    ]


def test_scoring_more_documents_than_asked_is_an_error(
    scorer: tuple[VespaIndexBackend, list[str]], server: FakeServer
) -> None:
    backend, ids = scorer
    zeros = {f"ltr_{f}": 0.0 for f in feature_names()}
    # four documents match three ids: the three returned hits look right
    server.responder = lambda _: root(4, [hit(s, matchfeatures=zeros) for s in ids])
    with pytest.raises(IndexUnavailableError, match="not asked for"):
        backend.score_features(KEY, ids, np.zeros((3, N_FEATURES)))
