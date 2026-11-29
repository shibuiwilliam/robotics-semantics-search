"""Search routes over a scripted backend: wire shapes, typed errors, lifespan, wiring, limits."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.api.models import SearchResponseBody
from robosearch.api.state import AppState, Services
from robosearch.schemas import RankingProfile, ScoredId
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate
from robosearch.settings import Settings
from tests.integration.contract_support import replace_vector_field
from tests.unit.api.support import EPISODE_A, lake_root, write_telemetry
from tests.unit.search.test_orchestrator_support import (
    AlignedText,
    FakeBackend,
    contract_manifest,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

pytestmark = pytest.mark.unit

N_DOCS = 6
BM25 = "bm25f"
EXAMPLE_LEG = "ann_text:example_text_to_text_emb"


def sid(n: int) -> str:
    return doc(n, episode=n).segment_id


def corpus() -> FakeBackend:
    docs = [doc(i, episode=i) for i in range(N_DOCS)]
    return make_backend(
        docs,
        script={
            BM25: hits(sid(2), sid(0), sid(1)),
            EXAMPLE_LEG: hits(sid(3), sid(0), sid(4)),
        },
    )


@pytest.fixture
def backend() -> FakeBackend:
    return corpus()


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[Callable[..., TestClient]]:
    """``make_client(backend=..., orchestrator=..., config=..., raise_server_exceptions=...)``."""
    opened: list[TestClient] = []

    def build(
        backend: FakeBackend | None = None,
        *,
        orchestrator: SearchOrchestrator | None = None,
        config: ApiConfig | None = None,
        raise_server_exceptions: bool = True,
    ) -> TestClient:
        be = backend or corpus()
        orch = orchestrator or make_orchestrator(be, text_embedder=AlignedText())
        app = create_app(
            Settings(data_dir=tmp_path / "data"),
            orchestrator=orch,
            backend=be,
            media_roots=[tmp_path / "lake"],
            config=config,
        )
        client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
        client.__enter__()
        opened.append(client)
        return client

    yield build
    for client in opened:
        client.__exit__(None, None, None)


PLAN: dict[str, Any] = {"plan": {"lexical_query": "box drop"}, "top_k": 10}


# ------------------------------------------------------------------------------ POST /v1/search
def test_search_with_a_plan_returns_hits_diagnostics_and_timings(
    make_client: Callable[..., TestClient],
) -> None:
    r = make_client().post("/v1/search", json=PLAN)
    assert r.status_code == 200, r.text
    body = SearchResponseBody.model_validate(r.json())
    assert [h.segment_id for h in body.hits] == [sid(2), sid(0), sid(1)]
    assert [h.rank for h in body.hits] == [1, 2, 3]
    assert body.hits[0].explain["rank_pre_postprocess"] == 1
    assert body.hits[0].channel_ranks == {BM25: 1}
    assert body.query_id and body.ranking_profile is not None
    assert body.plan is not None and body.plan.lexical_query == "box drop"
    legs = {leg.leg_id: leg for leg in body.diagnostics.legs}
    assert legs[BM25].status == "ok" and legs[BM25].n_hits == 3
    assert body.diagnostics.n_fused == 3 and body.diagnostics.suppressed is None
    assert set(body.timings_ms) >= {"recall", "rerank", "postprocess", "total"}
    assert body.timings_ms["total"] > 0


def test_search_with_text_runs_the_router_and_reports_it(
    make_client: Callable[..., TestClient],
) -> None:
    r = make_client().post(
        "/v1/search", json={"query": "  box drop with force above 40 N ", "top_k": 5}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["diagnostics"]["router"] is not None
    assert isinstance(body["diagnostics"]["router"]["notes"], list)
    assert body["plan"] is not None
    assert len(body["hits"]) <= 5


def test_top_k_caps_the_hits(make_client: Callable[..., TestClient]) -> None:
    r = make_client().post("/v1/search", json={**PLAN, "top_k": 2})
    assert [h["rank"] for h in r.json()["hits"]] == [1, 2]


def test_plan_echo_leaves_out_the_waveform_unless_debug(
    make_client: Callable[..., TestClient],
) -> None:
    wave = [[0.0] * 16 for _ in range(4)]
    plan = {"lexical_query": "slip", "ts_query_waveform": wave}
    client = make_client()
    light = client.post("/v1/search", json={"plan": plan}).json()
    assert light["plan"]["ts_query_waveform"] is None and light["plan"]["lexical_query"] == "slip"
    full = client.post("/v1/search", json={"plan": plan, "debug": True}).json()
    assert full["plan"]["ts_query_waveform"] == wave
    assert isinstance(full["diagnostics"]["suppressed"], list)


def test_profile_override_is_applied(make_client: Callable[..., TestClient]) -> None:
    r = make_client().post("/v1/search", json={**PLAN, "profile": "sim_config_match"})
    assert r.status_code == 200 and r.json()["ranking_profile"] == "sim_config_match"


def test_filters_only_search_runs_the_param_leg(make_client: Callable[..., TestClient]) -> None:
    be = make_backend(
        [doc(i, episode=i) for i in range(3)], script={"param_only": hits(sid(1), sid(0))}
    )
    client = make_client(be)
    r = client.post("/v1/search", json={"filters": [{"field": "params.task_success", "eq": True}]})
    assert r.status_code == 200, r.text
    assert [h["segment_id"] for h in r.json()["hits"]] == [sid(1), sid(0)]
    sent = [req for req in be.requests if req.leg_id == "param_only"]
    assert sent and sent[0].plan.hard_filters  # hard filters travel on every leg


# ------------------------------------------------------------------------------ validation
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": "   "},
        {"query": ""},
        {"top_k": 5},
        {**PLAN, "top_k": 0},
        {**PLAN, "top_k": 201},
        {**PLAN, "top_k": -3},
        {**PLAN, "top_k": "ten"},
        {**PLAN, "surprise": 1},
        {**PLAN, "profile": "no_such_profile"},
        {"example_segment_id": "x", "example_waveform": [[0.0] * 16]},
        {"example_segment_id": "../../etc/passwd"},
        {"example_segment_id": "a b"},
        {"example_waveform": [[0.0] * 3]},
        {"example_waveform": []},
        {"filters": [{"field": "no.such.field", "eq": 1}]},
        {"filters": [{"field": "params.object_mass_kg", "gte": 5, "lte": 1}]},
        {"plan": {"lexical_query": 12}},
        {"plan": {"hard_filters": "x"}},
        {"query": ["a"]},
    ],
)
def test_invalid_bodies_are_422_typed_problems_without_echoing_input(
    make_client: Callable[..., TestClient], payload: dict[str, Any]
) -> None:
    r = make_client().post("/v1/search", json=payload)
    assert r.status_code == 422, (payload, r.text)
    assert r.headers["content-type"].startswith("application/problem+json")
    body = r.json()
    assert body["code"] == "invalid_request" and body["status"] == 422
    assert body["errors"] and all({"loc", "msg", "type"} <= set(e) for e in body["errors"])
    assert all("input" not in e and "ctx" not in e for e in body["errors"])


@pytest.mark.parametrize(
    "field", ["/etc/passwd", "/Users/me/data/lake/x", "file:///Users/me/lake/x", "~/data/lake/x"]
)
def test_validation_messages_are_scrubbed_of_paths(
    make_client: Callable[..., TestClient], field: str
) -> None:
    """A path that a validator quotes back never leaves the API (invariant 14)."""
    r = make_client().post("/v1/search", json={"filters": [{"field": field, "eq": 1}]})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    assert "unknown filter field" in r.text  # the message is informative ...
    for leak in ("/etc/passwd", "/Users", "~/data", "file://", "me/lake"):
        assert leak not in r.text, leak  # ... without the path
    assert "<path>" in r.text


def test_malformed_json_and_wrong_types(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    r = client.post(
        "/v1/search", content=b"{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"
    r = client.post("/v1/search", content=b"[1,2]", headers={"Content-Type": "application/json"})
    assert r.status_code == 422 and r.json()["code"] == "invalid_request"


def test_configured_limits(make_client: Callable[..., TestClient]) -> None:
    config = ApiConfig(max_top_k=5, max_query_chars=20, max_filters=1, max_waveform_rows=3)
    client = make_client(config=config)
    r = client.post("/v1/search", json={**PLAN, "top_k": 6})
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"
    assert client.post("/v1/search", json={**PLAN, "top_k": 5}).status_code == 200
    r = client.post("/v1/search", json={"query": "x" * 21, "top_k": 1})
    assert r.status_code == 422 and r.json()["code"] == "query_too_long"
    assert client.post("/v1/search", json={"query": "x" * 20, "top_k": 1}).status_code == 200
    flt = {"field": "params.task_success", "eq": True}
    r = client.post("/v1/search", json={"filters": [flt, flt], "top_k": 1})
    assert r.status_code == 422 and r.json()["code"] == "too_many_filters"
    wave = [[0.0] * 16 for _ in range(4)]
    r = client.post("/v1/search", json={"example_waveform": wave, "top_k": 1})
    assert r.status_code == 422 and r.json()["code"] == "waveform_too_long"
    r = client.post("/v1/search", json={"plan": {"ts_query_waveform": wave}, "top_k": 1})
    assert r.status_code == 422 and r.json()["code"] == "waveform_too_long"


# ------------------------------------------------------------------------------ plan limits
MASS = "params.object_mass_kg"
PLAN_LIMITS = ApiConfig(
    max_filters=2,
    max_soft_boosts=2,
    max_event_tokens=2,
    max_event_gap=3,
    max_filter_values=2,
    max_vector_dims=4,
    max_query_chars=10,
)


def _plan_status(client: TestClient, plan: dict[str, Any]) -> tuple[int, str | None]:
    r = client.post("/v1/search", json={"plan": plan, "top_k": 3})
    return r.status_code, None if r.status_code == 200 else r.json()["code"]


def _flt(n: int = 1) -> list[dict[str, Any]]:
    return [{"field": MASS, "gte": float(i)} for i in range(n)]


@pytest.mark.parametrize(
    ("plan", "code"),
    [
        ({"lexical_query": "x" * 11}, "query_too_long"),
        (
            {"vector_queries": [{"key": "text_to_text_emb", "embed_text": "x" * 11}]},
            "query_too_long",
        ),
        ({"hard_filters": _flt(3)}, "too_many_filters"),
        ({"soft_boosts": [{"filter": f} for f in _flt(3)]}, "too_many_boosts"),
        ({"event_query": {"tokens": ["CONTACT_START"] * 3}}, "event_query_too_large"),
        ({"event_query": {"tokens": ["CONTACT_START"], "max_gap": 4}}, "event_query_too_large"),
        ({"hard_filters": [{"field": MASS, "in": [1, 2, 3]}]}, "filter_too_large"),
        (
            {"soft_boosts": [{"filter": {"field": MASS, "in": [1, 2, 3]}}]},
            "filter_too_large",
        ),
        (
            {"hard_filters": [{"field": "params.robot_model", "eq": "r" * 11}]},
            "filter_too_large",
        ),
        (
            {"vector_queries": [{"key": "motion_to_canonical", "vector": [0.1] * 5}]},
            "vector_too_large",
        ),
    ],
)  # fmt: skip
def test_plan_fields_over_the_caps_are_typed_422s(
    make_client: Callable[..., TestClient], plan: dict[str, Any], code: str
) -> None:
    status, got = _plan_status(make_client(config=PLAN_LIMITS), plan)
    assert (status, got) == (422, code), plan


@pytest.mark.parametrize(
    "plan",
    [
        {"lexical_query": "x" * 10},
        {"vector_queries": [{"key": "text_to_text_emb", "embed_text": "x" * 10}]},
        {"hard_filters": _flt(2)},
        {"soft_boosts": [{"filter": f} for f in _flt(2)]},
        {"event_query": {"tokens": ["CONTACT_START", "CONTACT_END"], "max_gap": 3}},
        {"hard_filters": [{"field": MASS, "in": [1, 2]}]},
        {"hard_filters": [{"field": "params.robot_model", "eq": "r" * 10}]},
    ],
)
def test_plan_fields_at_the_caps_are_served(
    make_client: Callable[..., TestClient], plan: dict[str, Any]
) -> None:
    status, got = _plan_status(make_client(config=PLAN_LIMITS), plan)
    assert status in (200, 503) and got in (None, "recall_failed"), (plan, status, got)


def test_plan_hard_filters_and_body_filters_share_one_budget(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(config=PLAN_LIMITS)
    r = client.post(
        "/v1/search", json={"plan": {"hard_filters": _flt(2)}, "filters": _flt(1), "top_k": 3}
    )
    assert r.status_code == 422 and r.json()["code"] == "too_many_filters"


def test_a_plan_vector_of_the_wrong_dims_skips_its_leg_and_is_never_a_500(
    make_client: Callable[..., TestClient],
) -> None:
    plan = {
        "lexical_query": "box",
        "vector_queries": [{"key": "text_to_text_emb", "vector": [0.1]}],
    }
    r = make_client(raise_server_exceptions=False).post("/v1/search", json={"plan": plan})
    assert r.status_code == 200, r.text
    legs = {leg["leg_id"]: leg for leg in r.json()["diagnostics"]["legs"]}
    assert legs["ann_text:text_to_text_emb"]["status"] == "skipped"
    assert "dims" in legs["ann_text:text_to_text_emb"]["reason"] or "shape" in str(
        legs["ann_text:text_to_text_emb"]["reason"]
    )
    assert legs[BM25]["status"] == "ok"  # the other legs still answer


MALFORMED_PLANS: list[dict[str, Any]] = [
    {"ranking_profile": "nope"},
    {"event_query": {"tokens": ["NOT_AN_EVENT"]}},
    {"event_query": {"tokens": []}},
    {"event_query": {"tokens": ["CONTACT_START"], "max_gap": -1}},
    {"soft_boosts": [{"filter": {"field": MASS, "gte": 1.0}, "weight": 0}]},
    {"soft_boosts": [{"filter": {"field": MASS, "gte": 1.0}, "weight": -2.0}]},
    {"soft_boosts": [{"filter": {"field": MASS, "gte": 1.0}, "weight": "inf"}]},
    {"hard_filters": [{"field": MASS, "gte": "NaN"}]},
    {"hard_filters": [{"field": MASS, "in": []}]},
    {"hard_filters": [{"field": MASS}]},
    {"vector_queries": [{"key": "text_to_text_emb"}]},
    {"vector_queries": [{"key": "motion_to_canonical", "embed_text": "x"}]},
    {"vector_queries": [{"key": "motion_to_canonical", "vector": []}]},
    {"ts_query_waveform": [[0.0] * 3]},
    {"ts_query_waveform": []},
]


@pytest.mark.parametrize("plan", MALFORMED_PLANS)
def test_malformed_plan_fields_are_422_never_500(
    make_client: Callable[..., TestClient], plan: dict[str, Any]
) -> None:
    client = make_client(raise_server_exceptions=False)
    r = client.post("/v1/search", json={"plan": plan}, headers={"Content-Type": "application/json"})
    assert r.status_code == 422, (plan, r.status_code, r.text)
    assert r.json()["code"] in {"invalid_request", "invalid_search"}


def test_limits_are_inclusive_at_the_boundary(make_client: Callable[..., TestClient]) -> None:
    client = make_client(config=ApiConfig(max_filters=1, max_waveform_rows=3, max_query_chars=5))
    flt = {"field": "params.task_success", "eq": True}
    assert client.post("/v1/search", json={"filters": [flt]}).status_code == 200  # == max_filters
    wave = [[0.0] * 16 for _ in range(3)]
    assert client.post("/v1/search", json={"example_waveform": wave}).status_code == 200
    plan_wave = {"plan": {"ts_query_waveform": wave}}
    assert client.post("/v1/search", json=plan_wave).status_code == 200
    plan = {"plan": {"lexical_query": "x" * 5}}
    assert client.post("/v1/search", json=plan).status_code == 200


def test_the_default_query_cap_is_the_routers(make_client: Callable[..., TestClient]) -> None:
    from robosearch.search.query_router import default_router

    cap = default_router().config.limits.max_chars
    client = make_client()
    assert client.post("/v1/search", json={"query": "a" * cap}).status_code == 200
    r = client.post("/v1/search", json={"query": "a" * (cap + 1)})
    assert r.status_code == 422 and r.json()["code"] == "query_too_long"


def test_orchestrator_value_errors_are_422(make_client: Callable[..., TestClient]) -> None:
    wave = [[0.0] * 16]
    r = make_client().post(
        "/v1/search", json={"plan": {"ts_query_waveform": wave}, "example_waveform": wave}
    )
    assert r.status_code == 422 and r.json()["code"] == "invalid_search"


def test_body_size_limit_for_declared_and_chunked_bodies(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client(config=ApiConfig(max_body_bytes=300))
    big = json.dumps({"query": "x" * 1000}).encode()
    r = client.post("/v1/search", content=big, headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"

    def chunks() -> Iterator[bytes]:
        yield b'{"query": "'
        for _ in range(10):
            yield b"x" * 100  # no Content-Length: httpx sends the body chunked
        yield b'"}'

    r = client.post("/v1/search", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"
    ok = client.post("/v1/search", json={"query": "short"})
    assert ok.status_code == 200


def test_body_size_limit_is_inclusive_for_declared_and_chunked_bodies(
    make_client: Callable[..., TestClient],
) -> None:
    limit = 300
    client = make_client(config=ApiConfig(max_body_bytes=limit, max_query_chars=5))
    headers = {"Content-Type": "application/json"}

    def body_of(total: int) -> bytes:
        prefix, suffix = b'{"query": "', b'"}'
        return prefix + b"x" * (total - len(prefix) - len(suffix)) + suffix

    at, over = body_of(limit), body_of(limit + 1)
    assert len(at) == limit and len(over) == limit + 1
    r = client.post("/v1/search", content=at, headers=headers)  # declared length == limit
    assert r.status_code == 422 and r.json()["code"] == "query_too_long"  # past the size guard
    r = client.post("/v1/search", content=over, headers=headers)
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"

    def chunked(data: bytes) -> Iterator[bytes]:
        for i in range(0, len(data), 100):  # no Content-Length: counted while streaming
            yield data[i : i + 100]

    r = client.post("/v1/search", content=chunked(at), headers=headers)
    assert r.status_code == 422 and r.json()["code"] == "query_too_long"
    r = client.post("/v1/search", content=chunked(over), headers=headers)
    assert r.status_code == 413 and r.json()["code"] == "body_too_large"


# ------------------------------------------------------------------------------ typed errors
def test_unknown_example_segment_is_404(make_client: Callable[..., TestClient]) -> None:
    r = make_client().post("/v1/search", json={"example_segment_id": "nope:sliding_2s:0"})
    assert r.status_code == 404 and r.json()["code"] == "segment_not_found"


def test_manifest_mismatch_at_query_time_is_503_and_refuses_to_search(
    make_client: Callable[..., TestClient], backend: FakeBackend
) -> None:
    client = make_client(backend)
    assert client.post("/v1/search", json=PLAN).status_code == 200
    backend.manifest_value = replace_vector_field(contract_manifest(), "text_emb", dims=99)
    r = client.post("/v1/search", json=PLAN)
    assert r.status_code == 503 and r.json()["code"] == "manifest_mismatch"
    assert "dims" in r.json()["detail"]


def test_every_leg_failing_is_503_and_the_error_text_is_not_echoed(
    make_client: Callable[..., TestClient],
) -> None:
    be = make_backend(
        [doc(0)], errors={BM25: RuntimeError("disk exploded at /private/secret/index/part-0")}
    )
    r = make_client(be).post("/v1/search", json=PLAN)
    assert r.status_code == 503 and r.json()["code"] == "recall_failed"
    assert "secret" not in r.text and "exploded" not in r.text


def test_a_failing_leg_is_reported_scrubbed_when_others_succeed(
    make_client: Callable[..., TestClient],
) -> None:
    be = make_backend(
        [doc(i, episode=i) for i in range(4)],
        script={"param_only": hits(sid(1))},
        errors={BM25: RuntimeError("open /private/secret/idx/seg.tantivy failed")},
    )
    plan = {
        "lexical_query": "x",
        "soft_boosts": [{"filter": {"field": "params.task_success", "eq": True}, "weight": 1.0}],
    }
    r = make_client(be).post("/v1/search", json={"plan": plan})
    assert r.status_code == 200, r.text
    legs = {leg["leg_id"]: leg for leg in r.json()["diagnostics"]["legs"]}
    assert legs[BM25]["status"] == "failed"
    assert "/private/secret" not in r.text and "<path>" in (legs[BM25]["reason"] or "")


class _Dropping:
    def rerank(
        self, ctx: QueryContext, candidates: object
    ) -> list[RerankedCandidate]:  # violates the Protocol
        del ctx, candidates
        return []

    def finalize(self, ctx: QueryContext, displayed: object) -> None:
        del ctx, displayed


def test_a_reranker_contract_violation_is_a_500_search_failed(
    make_client: Callable[..., TestClient], backend: FakeBackend
) -> None:
    orch = make_orchestrator(backend, reranker=_Dropping())  # type: ignore[arg-type]
    r = make_client(backend, orchestrator=orch).post("/v1/search", json=PLAN)
    assert r.status_code == 500 and r.json()["code"] == "search_failed"


class _Exploding(IdentityReranker):
    def rerank(self, ctx: QueryContext, candidates: Any) -> list[RerankedCandidate]:
        raise RuntimeError("secret internal detail at /Users/someone/private/file.py")


def test_an_unexpected_exception_is_a_generic_500_that_leaks_nothing(
    make_client: Callable[..., TestClient], backend: FakeBackend
) -> None:
    orch = make_orchestrator(backend, reranker=_Exploding())
    client = make_client(backend, orchestrator=orch, raise_server_exceptions=False)
    r = client.post("/v1/search", json=PLAN)
    assert r.status_code == 500 and r.json()["code"] == "internal_error"
    assert "secret" not in r.text and "/Users" not in r.text


# ------------------------------------------------------------------------------ similar
def test_similar_returns_neighbours_without_the_example(
    make_client: Callable[..., TestClient],
) -> None:
    r = make_client().get(f"/v1/similar/{sid(3)}", params={"top_k": 5})
    assert r.status_code == 200, r.text
    body = SearchResponseBody.model_validate(r.json())
    ids = [h.segment_id for h in body.hits]
    assert sid(3) not in ids and ids == [sid(0), sid(4)]
    legs = {leg.leg_id: leg.status for leg in body.diagnostics.legs}
    assert legs[EXAMPLE_LEG] == "ok"


def test_similar_passes_the_profile_to_the_orchestrator(
    make_client: Callable[..., TestClient],
) -> None:
    seen: list[dict[str, Any]] = []

    class _Spy(SearchOrchestrator):
        def similar_to_segment(self, segment_id: str, **kwargs: Any) -> Any:  # pyright: ignore[reportIncompatibleMethodOverride]
            seen.append({"segment_id": segment_id, **kwargs})
            return super().similar_to_segment(segment_id, **kwargs)

    be = corpus()
    orch = _Spy(be, text_embedder=AlignedText())
    client = make_client(be, orchestrator=orch)
    r = client.get(f"/v1/similar/{sid(3)}", params={"top_k": 5, "profile": "sim_config_match"})
    assert r.status_code == 200, r.text
    assert r.json()["ranking_profile"] == "sim_config_match"
    assert seen[-1]["profile"] == RankingProfile.sim_config_match and seen[-1]["top_k"] == 5
    default = client.get(f"/v1/similar/{sid(3)}")
    assert default.status_code == 200 and seen[-1]["profile"] is None


def test_similar_errors(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    r = client.get("/v1/similar/nope:sliding_2s:0")
    assert r.status_code == 404 and r.json()["code"] == "segment_not_found"
    for params in ({"top_k": 0}, {"top_k": 201}, {"top_k": "x"}, {"profile": "nope"}):
        r = client.get(f"/v1/similar/{sid(3)}", params=params)
        assert r.status_code == 422 and r.json()["code"] == "invalid_request", params
    assert client.get("/v1/similar/bad id").status_code in (404, 422)
    assert client.get("/v1/similar/a%2F..%2Fb").status_code in (404, 422)
    client2 = make_client(config=ApiConfig(max_top_k=3))
    r = client2.get(f"/v1/similar/{sid(3)}", params={"top_k": 4})
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"


# ------------------------------------------------------------------------------ segments
def test_segment_document_without_vectors_by_default(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    r = client.get(f"/v1/segments/{sid(2)}")
    assert r.status_code == 200
    body = r.json()
    assert body["segment_id"] == sid(2) and "vectors" not in body
    assert body["params"]["robot_model"] and body["auto_caption_en"]
    full = client.get(f"/v1/segments/{sid(2)}", params={"vectors": "true"}).json()
    assert len(full["vectors"]["text_emb"]) == 16
    assert full["segment_id"] == sid(2)


def test_segment_document_never_returns_an_absolute_local_path(
    make_client: Callable[..., TestClient],
) -> None:
    """Invariant 14: stored ``file://`` pointers leave the API lake-relative (media by id)."""
    client = make_client()
    d = doc(2, episode=2)
    for params in ({}, {"vectors": "true"}):
        r = client.get(f"/v1/segments/{sid(2)}", params=params)
        assert r.status_code == 200
        uris = r.json()["uris"]
        assert uris["zarr_uri"] == f"episodes/{d.episode_id}/telemetry.zarr"
        assert uris["video_wrist_uri"] is None
        for forbidden in ("file:", "/lake", "://"):
            assert forbidden not in json.dumps(uris), forbidden


@pytest.mark.parametrize(
    ("stored", "public"),
    [
        ("file:///home/me/episodes/lake/episodes/01JDK3M9Q2R7T5V8X1ZB4C6D0A/a.mp4",
         "episodes/01JDK3M9Q2R7T5V8X1ZB4C6D0A/a.mp4"),
        ("file:///x/episodes/01JDK3M9Q2R7T5V8X1ZB4C6D0A/telemetry.zarr",
         "episodes/01JDK3M9Q2R7T5V8X1ZB4C6D0A/telemetry.zarr"),
        ("file:///somewhere/else/clip.mp4", "clip.mp4"),
        ("file:///only/dir/", "dir"),
        ("file://", "<local>"),
        ("s3://bucket/lake/episodes/01JDK3M9Q2R7T5V8X1ZB4C6D0A/a.mp4", None),
    ],
)  # fmt: skip
def test_public_uri_relativises_file_pointers(stored: str, public: str | None) -> None:
    from robosearch.api.routes_search import public_uri

    assert public_uri(stored) == (stored if public is None else public)


def test_segment_errors(make_client: Callable[..., TestClient]) -> None:
    client = make_client()
    r = client.get("/v1/segments/nope:sliding_2s:0")
    assert r.status_code == 404 and r.json()["code"] == "segment_not_found"
    assert client.get(f"/v1/segments/{sid(2)}", params={"vectors": "maybe"}).status_code == 422
    assert client.get("/v1/segments/a b").status_code == 422
    assert client.get("/v1/segments/" + "a" * 129).status_code == 422


# ------------------------------------------------------------------------------ health
def test_health_summarises_the_manifest_without_paths(
    make_client: Callable[..., TestClient], tmp_path: Path
) -> None:
    r = make_client().get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["error_code"] is None
    index = body["index"]
    assert index["segment_count"] == N_DOCS
    manifest = contract_manifest()
    assert index["schema_version"] == manifest.schema_version
    assert index["feature_spec_hash"] == manifest.feature_spec_hash
    by_field = {v["field"]: v for v in index["vector_fields"]}
    assert by_field["text_emb"]["dims"] == 16 and by_field["text_emb"]["revision"]
    assert by_field["text_emb"]["model"] and by_field["text_emb"]["provider"] == "mock"
    assert body["reranker"] == "IdentityReranker"
    for forbidden in (str(tmp_path), "/Users", "/tmp", "file:", "\\\\", "key", "secret"):
        assert forbidden not in r.text, forbidden


# ------------------------------------------------------------------------------ app wiring
class _Spy(SearchOrchestrator):
    closed = 0

    def close(self) -> None:
        type(self).closed += 1
        super().close()


def test_a_factory_built_bundle_is_created_once_shared_and_closed_at_shutdown(
    tmp_path: Path,
) -> None:
    be = corpus()
    calls: list[int] = []
    closers: list[str] = []
    _Spy.closed = 0

    def factory() -> Services:
        calls.append(1)
        orch = _Spy(be, text_embedder=AlignedText())
        return Services(
            orch, be, closers=[lambda: closers.append("a"), lambda: closers.append("b")]
        )

    app = create_app(Settings(data_dir=tmp_path), orchestrator_factory=factory, media_roots=[])
    assert calls == []  # nothing is built at import / creation time
    with TestClient(app) as client:
        assert calls == [1]
        for _ in range(5):
            assert client.post("/v1/search", json=PLAN).status_code == 200
        state = app.state.robosearch
        assert isinstance(state, AppState) and state.services is not None
        first = state.services.orchestrator
        client.get("/v1/health")
        assert state.services.orchestrator is first and calls == [1]
        assert _Spy.closed == 0
    assert calls == [1] and _Spy.closed == 1
    assert closers == ["b", "a"]  # reverse order, after the orchestrator


def test_an_injected_orchestrator_belongs_to_the_caller(tmp_path: Path) -> None:
    be = corpus()
    _Spy.closed = 0
    orch = _Spy(be, text_embedder=AlignedText())
    app = create_app(Settings(data_dir=tmp_path), orchestrator=orch, backend=be, media_roots=[])
    with TestClient(app) as client:
        assert client.get("/v1/health").status_code == 200
    assert _Spy.closed == 0
    orch.close()


def test_a_failing_factory_degrades_the_app_instead_of_crashing_it(tmp_path: Path) -> None:
    lake = lake_root(tmp_path)
    write_telemetry(lake, EPISODE_A, steps=100)

    def factory() -> Services:
        raise RuntimeError("cannot open /var/private/index/default: boom")

    app = create_app(
        Settings(data_dir=tmp_path / "d"), orchestrator_factory=factory, media_roots=[lake]
    )
    with TestClient(app) as client:
        health = client.get("/v1/health")
        assert health.status_code == 503
        assert health.json()["status"] == "degraded" and health.json()["index"] is None
        assert health.json()["error_code"] == "index_unavailable"
        assert "/var/private" not in health.text and "<path>" in health.text
        r = client.post("/v1/search", json=PLAN)
        assert r.status_code == 503 and r.json()["code"] == "index_unavailable"
        assert client.get("/v1/similar/x").status_code == 503
        assert client.get("/v1/segments/x").status_code == 503
        media = client.get(
            f"/v1/media/episodes/{EPISODE_A}/telemetry", params={"start_sec": 0, "end_sec": 0.1}
        )
        assert media.status_code == 200  # inspection keeps working without an index


def test_without_an_index_the_default_wiring_is_degraded_not_broken(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "empty"), media_roots=[])
    with TestClient(app) as client:
        r = client.get("/v1/health")
        assert r.status_code == 503 and r.json()["error_code"] == "index_unavailable"
        assert str(tmp_path) not in r.text


def test_create_app_argument_combinations(tmp_path: Path) -> None:
    be = corpus()
    orch = make_orchestrator(be)
    settings = Settings(data_dir=tmp_path)
    with pytest.raises(ValueError, match="together"):
        create_app(settings, orchestrator=orch)
    with pytest.raises(ValueError, match="together"):
        create_app(settings, backend=be)
    with pytest.raises(ValueError, match="not both"):
        create_app(
            settings, orchestrator=orch, backend=be, orchestrator_factory=lambda: Services(orch, be)
        )
    with pytest.raises(ValueError, match="reranker"):
        create_app(settings, orchestrator=orch, backend=be, reranker=IdentityReranker())
    orch.close()


# ------------------------------------------------------------------------------ plumbing
def test_unknown_routes_and_methods_are_typed_problems(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    r = client.get("/v1/nothing")
    assert r.status_code == 404 and r.json()["code"] == "not_found"
    assert r.headers["content-type"].startswith("application/problem+json")
    r = client.get("/v1/search")
    assert r.status_code == 405 and r.json()["code"] == "method_not_allowed"
    r = client.delete(f"/v1/segments/{sid(0)}")
    assert r.status_code == 405


def test_cors_is_off_by_default_and_opt_in_with_explicit_origins(
    make_client: Callable[..., TestClient],
) -> None:
    origin = {"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"}
    off = make_client().options("/v1/health", headers=origin)
    assert "access-control-allow-origin" not in off.headers
    plain = make_client().get("/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in plain.headers
    on = make_client(config=ApiConfig(cors_allow_origins=("http://localhost:5173",)))
    ok = on.options(
        "/v1/health",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers["access-control-allow-origin"] == "http://localhost:5173"
    bad = on.options("/v1/health", headers=origin)
    assert "access-control-allow-origin" not in bad.headers
    with pytest.raises(ValueError, match="explicit"):
        ApiConfig(cors_allow_origins=("*",))


def test_api_config_validation() -> None:
    for kwargs in (
        {"max_top_k": 0},
        {"max_top_k": 201},
        {"max_body_bytes": 0},
        {"stream_chunk_bytes": 0},
        {"telemetry_max_rows": 0},
        {"max_query_chars": 0},
        {"cameras": ()},
    ):
        with pytest.raises(ValueError):
            ApiConfig(**kwargs)  # type: ignore[arg-type]


def test_openapi_schema_builds(make_client: Callable[..., TestClient]) -> None:
    r = make_client().get("/v1/openapi.json")
    assert r.status_code == 200
    paths = set(r.json()["paths"])
    assert {
        "/v1/search",
        "/v1/similar/{segment_id}",
        "/v1/segments/{segment_id}",
        "/v1/health",
        "/v1/media/episodes/{episode_id}/video/{camera}",
        "/v1/media/episodes/{episode_id}/telemetry",
    } <= paths


def test_app_object_is_a_fastapi_instance(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path), media_roots=[])
    assert isinstance(app, FastAPI)


def test_search_is_deterministic_across_repeated_calls(
    make_client: Callable[..., TestClient],
) -> None:
    client = make_client()
    runs = {
        tuple(h["segment_id"] for h in client.post("/v1/search", json=PLAN).json()["hits"])
        for _ in range(10)
    }
    assert len(runs) == 1


def test_scored_id_import_is_the_schema_type() -> None:
    assert ScoredId(segment_id="a", score=1.0).segment_id == "a"
