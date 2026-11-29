"""Server-side impressions of the three search routes (ADR-0013 D-3).

The default wiring over a tiny real index with an injected in-memory sink.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.index.base import CandidatePayload
from robosearch.ltr.ranker import model_version_of
from robosearch.schemas import (
    EntryPoint,
    FeedbackSink,
    ImpressionRecord,
    RankingProfile,
)
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.feedback_support import (
    LOCAL_URL,
    MemorySink,
    serving,
    submission,
)
from tests.unit.api.phase3_support import SCENE, SENSOR, make_settings, promote, trained_model
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    AlignedTS,
    doc,
    hits,
    make_backend,
)

pytestmark = pytest.mark.unit

FILTERS = {"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10}
NOTHING = {"filters": [{"field": "params.object_mass_kg", "gte": 1.0e6}], "top_k": 10}
SID0 = make_doc(0, episode=0).segment_id


@pytest.fixture
def sink() -> MemorySink:
    return MemorySink()


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: MemorySink
) -> Iterator[TestClient]:
    settings = make_settings(tmp_path)
    promote(settings, SENSOR)
    with serving(tmp_path, monkeypatch, sink=sink, settings=settings) as opened:
        yield opened


Call = Callable[[TestClient], Any]
ENTRY_POINTS: list[tuple[EntryPoint, Call]] = [
    (EntryPoint.search, lambda c: c.post("/v1/search", json=FILTERS)),
    (EntryPoint.example, lambda c: c.post("/v1/search/example", json={"segment_id": SID0})),
    (EntryPoint.similar, lambda c: c.get(f"/v1/similar/{SID0}")),
]


def shown(body: dict[str, Any]) -> list[tuple[str, str, int]]:
    return [(h["segment_id"], h["episode_id"], h["rank"]) for h in body["hits"]]


def recorded(record: ImpressionRecord) -> list[tuple[str, str, int]]:
    return [(i.segment_id, i.episode_id, i.rank) for i in record.items]


def impression_errors(client: TestClient) -> int:
    block = client.get("/v1/health").json()["serving"]["feedback"]
    return int(block["impression_errors"])


# --------------------------------------------------------------------------------- recorded
@pytest.mark.parametrize(("entry_point", "call"), ENTRY_POINTS, ids=lambda v: str(v)[:12])
def test_every_search_entry_point_records_what_it_displayed(
    client: TestClient, sink: MemorySink, entry_point: EntryPoint, call: Call
) -> None:
    before = datetime.now(UTC)
    r = call(client)
    after = datetime.now(UTC)
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["hits"]) >= 2
    [(record, assignment)] = sink.impression_calls  # exactly one per search
    assert assignment is None  # no experiment is served
    assert record.query_id == body["query_id"]
    assert record.entry_point is entry_point
    assert record.ranking_profile.value == body["ranking_profile"]
    assert record.model_version == body["model_version"]
    corpus = client.get("/v1/health").json()["index"]["corpus_name"]
    assert record.corpus_name == corpus
    assert recorded(record) == shown(body)
    assert [i.rank for i in record.items] == list(range(1, len(body["hits"]) + 1))
    assert before <= record.timestamp <= after


def test_the_impression_carries_the_version_that_scored_the_query(
    client: TestClient, sink: MemorySink
) -> None:
    version = model_version_of(trained_model(SENSOR))
    client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
    client.post("/v1/search", json={**FILTERS, "profile": SCENE.value})
    model, rrf = (record for record, _ in sink.impression_calls)
    assert (model.ranking_profile, model.model_version) == (SENSOR, version)
    assert (rrf.ranking_profile, rrf.model_version) == (SCENE, None)


class _Alternating(IdentityReranker):
    """A different model version on every call (what an A/B wrapper does per query)."""

    def __init__(self) -> None:
        self.calls = 0

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        self.calls += 1
        version = f"model-{self.calls % 2}"
        return [
            RerankedCandidate(r.candidate_id, r.score, model_version=version)
            for r in super().rerank(ctx, candidates)
        ]


def test_the_version_is_per_query_not_per_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: MemorySink
) -> None:
    with serving(tmp_path, monkeypatch, sink=sink, reranker=_Alternating()) as c:
        bodies = [c.post("/v1/search", json=FILTERS).json() for _ in range(3)]
    versions = [b["model_version"] for b in bodies]
    assert versions == ["model-1", "model-0", "model-1"]
    assert [r.model_version for r, _ in sink.impression_calls] == versions


def test_only_the_displayed_hits_are_recorded(client: TestClient, sink: MemorySink) -> None:
    body = client.post("/v1/search", json={**FILTERS, "top_k": 2}).json()
    [(record, _)] = sink.impression_calls
    assert len(record.items) == 2 and recorded(record) == shown(body)


def test_a_search_without_hits_records_no_impression(client: TestClient, sink: MemorySink) -> None:
    body = client.post("/v1/search", json=NOTHING).json()
    assert body["hits"] == [] and body["model_version"] is None
    assert sink.impression_calls == [] and impression_errors(client) == 0


def test_refused_searches_record_no_impression(client: TestClient, sink: MemorySink) -> None:
    assert client.post("/v1/search", json={}).status_code == 422
    assert client.post("/v1/search/example", json={}).status_code == 422
    assert client.get("/v1/similar/nope").status_code == 404
    assert client.post("/v1/search/example", json={"segment_id": "nope"}).status_code == 404
    assert client.get(f"/v1/segments/{SID0}").status_code == 200  # not a search
    assert sink.impression_calls == []


def test_a_client_cannot_supply_ranks_versions_or_arms(
    client: TestClient, sink: MemorySink
) -> None:
    forbidden: list[dict[str, object]] = [
        {"model_version": "x"},
        {"rank": 1},
        {"items": []},
        {"query_id": "mine"},
    ]
    for extra in forbidden:
        assert client.post("/v1/search", json={**FILTERS, **extra}).status_code == 422
    headers = {"x-robosearch-variant": "treatment"}
    body = client.post("/v1/search", json=FILTERS, headers=headers).json()
    [(record, assignment)] = sink.impression_calls
    assert assignment is None and record.model_version == body["model_version"]


def test_feedback_on_a_displayed_hit_is_accepted_at_once(
    client: TestClient, sink: MemorySink
) -> None:
    body = client.post("/v1/search", json={**FILTERS, "top_k": 2}).json()
    first, second = (h["segment_id"] for h in body["hits"])
    unshown = next(
        s for s in (make_doc(i, episode=i).segment_id for i in range(4)) if s not in {first, second}
    )
    qid = body["query_id"]
    r = client.post(
        "/v1/feedback",
        json={
            "events": [
                submission(1, qid, second, "play", watched_sec=4.0),
                submission(2, qid, first, "export"),
                submission(3, qid, unshown),
            ]
        },
    )
    assert r.status_code == 200, r.text
    statuses = [o["status"] for o in r.json()["outcomes"]]
    assert statuses == ["accepted", "accepted", "not_displayed"]


# ------------------------------------------------------------------------ never fails a search
def comparable(body: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in body.items() if k not in ("query_id", "timings_ms", "diagnostics")}
    return out


@pytest.mark.parametrize(("entry_point", "call"), ENTRY_POINTS, ids=lambda v: str(v)[:12])
def test_a_raising_sink_does_not_change_the_search(
    client: TestClient,
    sink: MemorySink,
    entry_point: EntryPoint,
    call: Call,
    caplog: pytest.LogCaptureFixture,
) -> None:
    del entry_point
    healthy = call(client).json()
    sink.impression_error = OSError("cannot write /Users/someone/data/logs/feedback/x.parquet")
    caplog.clear()
    r = call(client)
    assert r.status_code == 200, r.text
    assert comparable(r.json()) == comparable(healthy)
    assert impression_errors(client) == 1
    assert "impression was not recorded" in caplog.text
    assert "someone" not in caplog.text and "/Users" not in caplog.text


def test_a_dropped_impression_is_the_sinks_count_not_an_api_error(
    client: TestClient, sink: MemorySink
) -> None:
    sink.accept = False
    r = client.post("/v1/search", json=FILTERS)
    assert r.status_code == 200 and r.json()["hits"]
    assert len(sink.impression_calls) == 1 and impression_errors(client) == 0


def test_a_record_that_cannot_be_built_does_not_fail_the_search(
    client: TestClient, sink: MemorySink, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(**_: object) -> ImpressionRecord:
        raise ValueError("no record today")

    monkeypatch.setattr("robosearch.api.routes_search.ImpressionRecord", broken)
    r = client.post("/v1/search", json=FILTERS)
    assert r.status_code == 200 and r.json()["hits"]
    assert sink.impression_calls == [] and impression_errors(client) == 1


def test_an_invalid_query_id_drops_the_impression_only(tmp_path: Path, sink: MemorySink) -> None:
    """Explicit wiring (orchestrator + backend) with an injected sink: the contract's id pattern
    rejects the record, the search still answers."""
    docs = [doc(1, episode=1), doc(2, episode=2)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(docs, script={"param_only": hits(*ids)})
    orchestrator = SearchOrchestrator(
        backend,
        text_embedder=AlignedText(),
        image_embedder=AlignedImageText(),
        ts_embedder=AlignedTS(),
        query_id_factory=lambda: "not a valid id",
    )
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        orchestrator=orchestrator,
        backend=backend,
        media_roots=[],
        feedback_sink=sink,
    )
    try:
        with TestClient(app, base_url=LOCAL_URL) as c:
            r = c.post("/v1/search", json=FILTERS)
            assert r.status_code == 200, r.text
            assert r.json()["query_id"] == "not a valid id" and r.json()["hits"]
            assert sink.impression_calls == [] and impression_errors(c) == 1
    finally:
        orchestrator.close()


def test_explicit_wiring_records_the_impression_in_the_injected_sink(
    tmp_path: Path, sink: FeedbackSink
) -> None:
    docs = [doc(1, episode=1), doc(2, episode=2)]
    backend = make_backend(docs, script={"param_only": hits(*[d.segment_id for d in docs])})
    orchestrator = SearchOrchestrator(
        backend,
        text_embedder=AlignedText(),
        image_embedder=AlignedImageText(),
        ts_embedder=AlignedTS(),
    )
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        orchestrator=orchestrator,
        backend=backend,
        media_roots=[],
        feedback_sink=sink,
    )
    try:
        with TestClient(app, base_url=LOCAL_URL) as c:
            body = c.post("/v1/search", json=FILTERS).json()
    finally:
        orchestrator.close()
    assert isinstance(sink, MemorySink)
    [(record, _)] = sink.impression_calls
    assert record.query_id == body["query_id"] and recorded(record) == shown(body)
    assert record.ranking_profile is RankingProfile(body["ranking_profile"])
    assert record.corpus_name == backend.manifest().corpus_name
    assert sink.closed == 0  # the caller owns it
