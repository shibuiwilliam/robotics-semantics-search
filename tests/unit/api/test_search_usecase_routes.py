"""Use-case presets and result shaping on ``POST /v1/search``, ``POST /v1/search/example`` and
``GET /v1/usecases`` (ADR-0021 D-9, D-10, D-12 G6-3 / G6-5; PLAN P6-D1).

The app runs over the brute-force reference backend fed with the Phase 6 fixture corpus
(``tests/p6_fixtures.py``) and the repository presets. Covered: the preset listing; a plain
request is served exactly as before (identical hits to the direct orchestrator call); the
precedence request > preset > default, with ``model_fields_set`` deciding what is given (an
explicit ``null`` is given); shaping on the displayed list; the impression is still recorded
from the displayed hits; every new field validated (422 cases) and the error mapping.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.api.models import MAX_PER_EPISODE, ExampleBody, SearchBody
from robosearch.schemas import (
    EntryPoint,
    RangeFilter,
    RankingProfile,
    ResultShaping,
    SearchRequest,
    UseCaseExample,
    UseCasePreset,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse
from robosearch.search.query_by_example import ExampleQuery
from robosearch.search.usecases import (
    UseCaseConfigError,
    UseCaseRegistry,
    default_usecases,
)
from robosearch.settings import Settings
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.p6_fixtures import p6_corpus
from tests.unit.api.feedback_support import MemorySink
from tests.unit.search.test_orchestrator_support import contract_manifest

pytestmark = pytest.mark.unit

FAILED: dict[str, Any] = {"field": "params.task_success", "eq": False}
SUCCESS: dict[str, Any] = {"field": "params.task_success", "eq": True}
_EXAMPLES = (UseCaseExample(en="a", ja="あ"), UseCaseExample(en="b", ja="い"))


def reference_backend() -> ReferenceIndexBackend:
    backend = ReferenceIndexBackend(None, contract_manifest())
    report = backend.feed(p6_corpus())
    assert report.n_failed == 0
    return backend


class Spy(SearchOrchestrator):
    """Records the keyword arguments the routes pass down (then runs the real search)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.search_calls: list[dict[str, Any]] = []
        self.example_calls: list[tuple[ExampleQuery, dict[str, Any]]] = []
        self.request_calls: list[SearchRequest] = []

    def search(self, text: str | None = None, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.search_calls.append({"text": text, **kwargs})
        return super().search(text, **kwargs)

    def search_request(self, request: SearchRequest, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.request_calls.append(request)
        return super().search_request(request, **kwargs)

    def search_by_example(self, query: ExampleQuery, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.example_calls.append((query, kwargs))
        return super().search_by_example(query, **kwargs)


ClientFactory = Callable[..., tuple[TestClient, Spy]]


@pytest.fixture
def make_client(tmp_path: Path) -> Iterator[ClientFactory]:
    """``make_client(usecases=None, sink=None, config=None) -> (client, spy orchestrator)``."""
    opened: list[tuple[TestClient, Spy]] = []

    def build(
        usecases: UseCaseRegistry | None = None,
        sink: MemorySink | None = None,
        config: ApiConfig | None = None,
    ) -> tuple[TestClient, Spy]:
        backend = reference_backend()
        orch = Spy(backend, usecases=usecases, query_id_factory=lambda: "q-usecase")
        app = create_app(
            Settings(data_dir=tmp_path / "data"),
            orchestrator=orch,
            backend=backend,
            media_roots=[],
            config=config,
            feedback_sink=sink or MemorySink(),
        )
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        client.__enter__()
        opened.append((client, orch))
        return client, orch

    yield build
    for client, orch in opened:
        client.__exit__(None, None, None)
        orch.close()


def hit_ids(body: dict[str, Any]) -> list[str]:
    return [h["segment_id"] for h in body["hits"]]


def episodes(body: dict[str, Any]) -> Counter[str]:
    return Counter(h["episode_id"] for h in body["hits"])


def wire_hits(response: SearchResponse) -> list[dict[str, Any]]:
    return [h.model_dump(mode="json") for h in response.hits()]


# ------------------------------------------------------------------------------ GET /v1/usecases
def test_usecases_lists_the_repository_presets_in_name_order(
    make_client: ClientFactory,
) -> None:
    client, _ = make_client()
    r = client.get("/v1/usecases")
    assert r.status_code == 200, r.text
    listed = r.json()["usecases"]
    registry = default_usecases()
    assert [p["name"] for p in listed] == sorted(registry.names) == list(registry.names)
    assert listed == [p.model_dump(mode="json") for p in registry]
    assert {p["name"] for p in listed} >= {"qa_failure_triage", "device_recall"}
    assert "/v1/usecases" in client.get("/v1/openapi.json").json()["paths"]


def test_usecases_lists_an_injected_registry(make_client: ClientFactory) -> None:
    only = UseCasePreset(name="zz_only", description="one", example_queries=_EXAMPLES)
    client, _ = make_client(usecases=UseCaseRegistry.of([only]))
    assert client.get("/v1/usecases").json() == {"usecases": [only.model_dump(mode="json")]}


class _BrokenUseCases(SearchOrchestrator):
    @property
    def usecases(self) -> UseCaseRegistry:
        raise UseCaseConfigError("bad.yaml: invalid preset under /Users/someone/configs")


def test_an_invalid_preset_directory_is_a_server_error_without_paths(tmp_path: Path) -> None:
    backend = reference_backend()
    orch = _BrokenUseCases(backend)
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        orchestrator=orch,
        backend=backend,
        media_roots=[],
        feedback_sink=MemorySink(),
    )
    with TestClient(app) as client:
        for r in (
            client.get("/v1/usecases"),
            client.post("/v1/search", json={"query": "box", "usecase": "qa_failure_triage"}),
        ):
            assert r.status_code == 500 and r.json()["code"] == "usecase_config_invalid"
            assert "/Users" not in r.text
        # a request without a preset never touches the registry
        assert client.post("/v1/search", json={"filters": [SUCCESS]}).status_code == 200
    orch.close()


# ------------------------------------------------------------------- backward compatibility
@pytest.mark.parametrize(
    "body",
    [
        {"filters": [SUCCESS], "top_k": 10},
        {"query": "pick up a box"},
        {"query": "push the box", "profile": "sim_config_match", "top_k": 5},
        {"plan": {"lexical_query": "box"}, "top_k": 7},
    ],
    ids=["filters", "text", "text_profile", "plan"],
)
def test_a_plain_search_is_served_exactly_as_before(
    make_client: ClientFactory, body: dict[str, Any]
) -> None:
    client, orch = make_client()
    r = client.post("/v1/search", json=body)
    assert r.status_code == 200, r.text
    parsed = SearchBody.model_validate(body)
    direct = orch.search(  # the call the route made before P6-D1
        parsed.query,
        plan=parsed.plan,
        top_k=parsed.top_k,
        profile=parsed.profile,
        filters=parsed.filters,
    )
    got = r.json()
    assert got["hits"] == wire_hits(direct) and got["hits"]
    assert got["ranking_profile"] == direct.ranking_profile.value
    assert not any(n.startswith(("usecase", "result shaping")) for n in got["diagnostics"]["notes"])
    if parsed.plan is None:
        [request] = orch.request_calls
        assert request.model_fields_set <= {"text", "example_segment_id", "example_waveform",
                                            "filters", "ranking_profile", "top_k"}  # fmt: skip
    call = orch.search_calls[0]
    assert call["shaping"] == ResultShaping() and call["usecase"] is None
    assert call["top_k"] == parsed.top_k


def test_a_plain_search_defaults_to_top_k_20(make_client: ClientFactory) -> None:
    client, orch = make_client()
    r = client.post("/v1/search", json={"filters": [SUCCESS]})
    assert r.status_code == 200 and 1 <= len(r.json()["hits"]) <= 20
    assert orch.search_calls[-1]["top_k"] == 20
    assert "top_k" not in orch.request_calls[-1].model_fields_set


# ------------------------------------------------------------------------- presets on /search
def test_a_preset_applies_its_profile_top_k_filters_and_shaping(
    make_client: ClientFactory,
) -> None:
    client, orch = make_client()
    r = client.post("/v1/search", json={"query": "box", "usecase": "qa_failure_triage"})
    assert r.status_code == 200, r.text
    body = r.json()
    call = orch.search_calls[-1]
    preset = default_usecases().get("qa_failure_triage")
    assert call["usecase"] == preset and call["top_k"] == 20
    assert call["shaping"] == ResultShaping(max_per_episode=1, exclude_same_episode=True)
    assert "usecase applied: qa_failure_triage" in body["diagnostics"]["notes"]
    assert {"field": "params.task_success", "eq": False} in [
        {k: v for k, v in f.items() if v is not None} for f in body["plan"]["hard_filters"]
    ]
    assert body["hits"] and max(episodes(body).values()) == 1  # G6-3: one hit per episode
    for sid in hit_ids(body):
        doc = client.get(f"/v1/segments/{sid}").json()
        assert doc["params"]["task_success"] is False


def test_given_fields_beat_the_preset_and_explicit_nulls_are_given(
    make_client: ClientFactory,
) -> None:
    client, orch = make_client()
    base = {"query": "box", "usecase": "dataset_curation"}
    assert client.post("/v1/search", json=base).status_code == 200
    call = orch.search_calls[-1]
    assert call["top_k"] == 50 and call["profile"] == RankingProfile.training_data_mining
    assert call["shaping"] == ResultShaping(max_per_episode=1, exclude_same_episode=True)

    given = {**base, "top_k": 7, "profile": "sim_config_match", "max_per_episode": 3,
             "exclude_same_episode": False}  # fmt: skip
    assert client.post("/v1/search", json=given).status_code == 200
    call = orch.search_calls[-1]
    assert call["top_k"] == 7 and call["profile"] == RankingProfile.sim_config_match
    assert call["shaping"] == ResultShaping(max_per_episode=3, exclude_same_episode=False)

    nulls = {**base, "ranking_profile": None, "max_per_episode": None, "exclude_same_episode": None}
    r = client.post("/v1/search", json=nulls)
    assert r.status_code == 200, r.text
    call = orch.search_calls[-1]
    assert call["profile"] is None  # the router's choice
    assert call["shaping"] == ResultShaping()  # an explicit null switches the preset's off
    assert call["top_k"] == 50


def test_shaping_without_a_preset(make_client: ClientFactory) -> None:
    client, orch = make_client()
    r = client.post("/v1/search", json={"filters": [SUCCESS], "top_k": 30, "max_per_episode": 2})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["hits"] and max(episodes(body).values()) <= 2
    assert orch.search_calls[-1]["shaping"] == ResultShaping(max_per_episode=2)
    assert any(n.startswith("result shaping") for n in body["diagnostics"]["notes"])


def test_exclude_same_episode_hides_the_example_episode(make_client: ClientFactory) -> None:
    client, _ = make_client()
    seed = p6_corpus()[0]
    body = {"example_segment_id": seed.segment_id, "top_k": 30}
    plain = client.post("/v1/search", json=body).json()
    assert seed.episode_id in episodes(plain)
    shaped = client.post("/v1/search", json={**body, "exclude_same_episode": True}).json()
    assert shaped["hits"] and seed.episode_id not in episodes(shaped)


def test_a_plan_body_resolves_the_same_precedence(make_client: ClientFactory) -> None:
    client, orch = make_client()
    plan = {"lexical_query": "box", "ranking_profile": "scene_discovery"}
    r = client.post("/v1/search", json={"plan": plan, "usecase": "controller_debug"})
    assert r.status_code == 200, r.text
    call = orch.search_calls[-1]
    assert call["usecase"] == default_usecases().get("controller_debug")
    assert call["profile"] == RankingProfile.sensor_anomaly_debug and call["top_k"] == 20
    assert call["shaping"] == ResultShaping(max_per_episode=2, exclude_same_episode=True)
    assert call["plan"] is not None and call["plan"].lexical_query == "box"
    assert r.json()["ranking_profile"] == "sensor_anomaly_debug"
    assert max(episodes(r.json()).values()) <= 2
    r = client.post("/v1/search", json={"plan": plan, "usecase": "controller_debug", "top_k": 4,
                                        "profile": None})  # fmt: skip
    call = orch.search_calls[-1]
    assert call["top_k"] == 4 and call["profile"] is None
    assert r.json()["ranking_profile"] == "scene_discovery"  # the plan's own profile


def test_a_preset_search_records_the_displayed_hits_as_before(tmp_path: Path) -> None:
    sink = MemorySink()
    backend = reference_backend()
    orch = SearchOrchestrator(backend)
    app = create_app(
        Settings(data_dir=tmp_path / "data"),
        orchestrator=orch,
        backend=backend,
        media_roots=[],
        feedback_sink=sink,
    )
    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        r = client.post("/v1/search", json={"query": "box", "usecase": "qa_failure_triage"})
    orch.close()
    assert r.status_code == 200
    body = r.json()
    [(record, assignment)] = sink.impression_calls
    assert assignment is None and record.entry_point is EntryPoint.search
    assert record.query_id == body["query_id"]
    assert [(i.segment_id, i.rank) for i in record.items] == [
        (h["segment_id"], h["rank"]) for h in body["hits"]
    ]


# ------------------------------------------------------------------------ /v1/search/example
def test_the_example_route_takes_the_preset_and_shaping(make_client: ClientFactory) -> None:
    client, orch = make_client()
    seed = p6_corpus()[0]
    r = client.post("/v1/search/example", json={"segment_id": seed.segment_id})
    assert r.status_code == 200, r.text
    query, kwargs = orch.example_calls[-1]
    assert query.profile is None and query.top_k is None  # today's defaults
    assert kwargs == {"shaping": ResultShaping(), "usecase": None}

    r = client.post(
        "/v1/search/example", json={"segment_id": seed.segment_id, "usecase": "controller_debug"}
    )
    assert r.status_code == 200, r.text
    query, kwargs = orch.example_calls[-1]
    assert query.profile == RankingProfile.sensor_anomaly_debug and query.top_k == 20
    assert kwargs["shaping"] == ResultShaping(max_per_episode=2, exclude_same_episode=True)
    assert kwargs["usecase"] == default_usecases().get("controller_debug")
    assert seed.episode_id not in episodes(r.json())

    r = client.post(
        "/v1/search/example",
        json={"segment_id": seed.segment_id, "usecase": "device_recall", "top_k": None,
              "exclude_same_episode": False, "max_per_episode": 3},
    )  # fmt: skip
    assert r.status_code == 200, r.text
    query, kwargs = orch.example_calls[-1]
    assert query.top_k is None and query.profile == RankingProfile.sim_config_match
    assert kwargs["shaping"] == ResultShaping(max_per_episode=3)
    notes = r.json()["diagnostics"]["notes"]
    assert any(n.startswith("usecase keep/vary/outcome ignored") for n in notes)


# ---------------------------------------------------------------------------------- 422 cases
@pytest.mark.parametrize("route", ["/v1/search", "/v1/search/example"])
def test_an_unknown_preset_is_422_unknown_usecase_listing_the_known_ones(
    make_client: ClientFactory, route: str
) -> None:
    client, _ = make_client()
    body: dict[str, Any] = {"usecase": "no_such_preset"}
    body |= {"query": "box"} if route == "/v1/search" else {"segment_id": p6_corpus()[0].segment_id}
    r = client.post(route, json=body)
    assert r.status_code == 422
    problem = r.json()
    assert problem["code"] == "unknown_usecase"
    for name in default_usecases().names:
        assert name in problem["detail"]


@pytest.mark.parametrize(
    "extra",
    [
        {"usecase": "Bad-Name"},
        {"usecase": ""},
        {"usecase": "x" * 65},
        {"usecase": 3},
        {"max_per_episode": 0},
        {"max_per_episode": MAX_PER_EPISODE + 1},
        {"max_per_episode": "two"},
        {"max_per_episode": 1.5},
        {"exclude_same_episode": "maybe"},
        {"keep": ["robot_model"]},  # variation is /v1/similar only (D-9)
        {"vary": ["object"]},
        {"outcome": "same"},
    ],
)
@pytest.mark.parametrize("route", ["/v1/search", "/v1/search/example"])
def test_invalid_new_fields_are_422_invalid_request(
    make_client: ClientFactory, extra: dict[str, Any], route: str
) -> None:
    client, orch = make_client()
    body: dict[str, Any] = {"query": "box"} if route == "/v1/search" else {
        "segment_id": p6_corpus()[0].segment_id
    }  # fmt: skip
    r = client.post(route, json={**body, **extra})
    assert r.status_code == 422, (extra, r.text)
    assert r.json()["code"] == "invalid_request"
    assert not orch.search_calls and not orch.example_calls


def test_the_shaping_bound_is_the_contract_bound() -> None:
    for model in (SearchBody, ExampleBody):
        assert model.model_fields["max_per_episode"].metadata  # bounded at all
    ok = SearchRequest(
        filters=(RangeFilter.model_validate(SUCCESS),), max_per_episode=MAX_PER_EPISODE
    )
    assert ok.max_per_episode == MAX_PER_EPISODE
    with pytest.raises(ValueError, match="less than or equal"):
        SearchRequest(filters=ok.filters, max_per_episode=MAX_PER_EPISODE + 1)
    assert SearchBody(filters=ok.filters, max_per_episode=MAX_PER_EPISODE).max_per_episode
    with pytest.raises(ValueError, match="less than or equal"):
        SearchBody(filters=ok.filters, max_per_episode=MAX_PER_EPISODE + 1)


def test_preset_examples_return_hits_and_hold_the_cap(make_client: ClientFactory) -> None:
    """G6-3 / G6-5 shape on the fixture corpus: every repository preset answers its own example
    queries (EN and JA) with 200, and its per-episode cap holds on the displayed list."""
    client, _ = make_client()
    for preset in default_usecases():
        for example in preset.example_queries:
            for text in (example.en, example.ja):
                r = client.post("/v1/search", json={"query": text, "usecase": preset.name})
                assert r.status_code == 200, (preset.name, text, r.text)
                body = r.json()
                assert len(body["hits"]) <= (preset.top_k or 20)
                if body["hits"] and preset.max_per_episode is not None:
                    assert max(episodes(body).values()) <= preset.max_per_episode


# ------------------------------------------------------- the server cap on the effective top_k
def _search_body(route: str, form: str) -> dict[str, Any]:
    if route == "/v1/search/example":
        return {"segment_id": p6_corpus()[0].segment_id}
    return {"plan": {"lexical_query": "box"}} if form == "plan" else {"query": "box"}


@pytest.mark.parametrize(
    ("route", "form"),
    [("/v1/search", "body"), ("/v1/search", "plan"), ("/v1/search/example", "body")],
    ids=["search", "search_plan", "example"],
)
def test_a_preset_top_k_above_the_server_cap_is_422_top_k_out_of_range(
    make_client: ClientFactory, route: str, form: str
) -> None:
    """``max_top_k`` bounds the EFFECTIVE top_k: ``dataset_curation`` (top_k 50) under a cap of
    49 is the same 422 as a sent ``top_k: 50``; nothing reaches the orchestrator."""
    assert default_usecases().get("dataset_curation").top_k == 50
    client, orch = make_client(config=ApiConfig(max_top_k=49))
    body = {**_search_body(route, form), "usecase": "dataset_curation"}
    for sent in (body, {**_search_body(route, form), "top_k": 50}):
        r = client.post(route, json=sent)
        assert r.status_code == 422, r.text
        assert r.json()["code"] == "top_k_out_of_range" and "[1, 49]" in r.json()["detail"]
    assert not orch.search_calls and not orch.example_calls and not orch.request_calls
    # a sent top_k within the cap beats the preset's
    r = client.post(route, json={**body, "top_k": 49})
    assert r.status_code == 200, r.text
    # at the cap the preset's value is served
    client2, orch2 = make_client(config=ApiConfig(max_top_k=50))
    assert client2.post(route, json=body).status_code == 200
    if route == "/v1/search":
        assert orch2.search_calls[-1]["top_k"] == 50
    else:
        assert orch2.example_calls[-1][0].top_k == 50


def test_a_small_preset_top_k_is_capped_too(make_client: ClientFactory) -> None:
    """``device_recall`` (top_k 10) under a cap of 9 on both POST routes; under a cap of 15 it
    is served although the body default (20) is above the cap: only the effective value counts."""
    client, _ = make_client(config=ApiConfig(max_top_k=9))
    for route in ("/v1/search", "/v1/search/example"):
        r = client.post(route, json={**_search_body(route, "body"), "usecase": "device_recall"})
        assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range", (route, r.text)
    client, orch = make_client(config=ApiConfig(max_top_k=15))
    r = client.post("/v1/search", json={"query": "box", "usecase": "device_recall"})
    assert r.status_code == 200, r.text
    assert orch.search_calls[-1]["top_k"] == 10
    r = client.post("/v1/search", json={"query": "box"})  # the body default 20: 422 as before
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"


def test_an_unknown_preset_is_still_unknown_usecase_under_a_cap(
    make_client: ClientFactory,
) -> None:
    client, _ = make_client(config=ApiConfig(max_top_k=3))
    for route in ("/v1/search", "/v1/search/example"):
        r = client.post(route, json={**_search_body(route, "body"), "usecase": "no_such_preset"})
        assert r.status_code == 422 and r.json()["code"] == "unknown_usecase", route


def test_the_plain_example_default_is_unchecked_as_before(make_client: ClientFactory) -> None:
    """``/v1/search/example`` without ``top_k`` and without a preset ``top_k`` shows the
    profile's default; that default was never checked against the cap (pre-Phase-6)."""
    client, orch = make_client(config=ApiConfig(max_top_k=3))
    r = client.post("/v1/search/example", json=_search_body("/v1/search/example", "body"))
    assert r.status_code == 200, r.text
    assert orch.example_calls[-1][0].top_k is None
