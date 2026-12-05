"""Variation search on ``GET /v1/similar/{segment_id}`` (ADR-0021 D-9, D-12 G6-4; PLAN P6-D1).

Over the brute-force reference backend fed with the Phase 6 fixture corpus: a plain call is
served exactly as before (``top_k`` absent = the profile's 20); ``keep`` / ``vary`` accept
comma-separated and repeated values (``keep=`` is given and empty); every hit obeys the keep /
vary / outcome relation and never is the seed; the ``device_recall`` preset and the per-field
precedence; the impression is recorded from the displayed hits; every parameter validated and
the error codes (``invalid_variation``, ``seed_has_no_object``, ``unknown_usecase``,
``variation_conflicts_filter``).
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
from robosearch.api.routes_search import _translate  # pyright: ignore[reportPrivateUsage]
from robosearch.schemas import (
    EntryPoint,
    OutcomeRelation,
    RankingProfile,
    ResultShaping,
    SegmentDocument,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.orchestrator import (
    SearchOrchestrator,
    SearchResponse,
    SeedHasNoObjectError,
    VariationConflictsFilterError,
)
from robosearch.search.usecases import UseCaseRegistry, default_usecases
from robosearch.search.variation import axis_value
from robosearch.settings import Settings
from tests.integration.reference_backend import ReferenceIndexBackend
from tests.p6_fixtures import P6Episode, make_p6_segment, p6_corpus, p6_episodes
from tests.unit.api.feedback_support import MemorySink
from tests.unit.search.test_orchestrator_support import contract_manifest

pytestmark = pytest.mark.unit

K = VariationAxis
NO_OBJECT = make_p6_segment(P6Episode(number=70, entities_override=("table_top",), n_segments=1), 0)


def seed_of(number: int) -> SegmentDocument:
    return make_p6_segment(next(e for e in p6_episodes() if e.number == number), 0)


class Spy(SearchOrchestrator):
    """Records what the route passes to ``similar_request`` and what reaches
    ``similar_to_segment`` (then runs the real search)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.requests: list[dict[str, Any]] = []
        self.similar: list[dict[str, Any]] = []

    def similar_request(self, segment_id: str, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.requests.append(kwargs)
        return super().similar_request(segment_id, **kwargs)

    def similar_to_segment(self, segment_id: str, **kwargs: Any) -> SearchResponse:  # pyright: ignore[reportIncompatibleMethodOverride]
        self.similar.append(kwargs)
        return super().similar_to_segment(segment_id, **kwargs)


class Served:
    def __init__(self, client: TestClient, orch: Spy, backend: ReferenceIndexBackend) -> None:
        self.client = client
        self.orch = orch
        self.backend = backend
        self.sink = MemorySink()

    def get(self, seed: str, **params: Any) -> Any:
        return self.client.get(f"/v1/similar/{seed}", params=params)

    def docs(self, body: dict[str, Any]) -> list[SegmentDocument]:
        return self.backend.fetch([h["segment_id"] for h in body["hits"]])


@pytest.fixture
def make_served(tmp_path: Path) -> Iterator[Callable[..., Served]]:
    opened: list[tuple[TestClient, Spy]] = []

    def build(
        config: ApiConfig | None = None,
        sink: MemorySink | None = None,
        usecases: UseCaseRegistry | None = None,
    ) -> Served:
        backend = ReferenceIndexBackend(None, contract_manifest())
        assert backend.feed((*p6_corpus(), NO_OBJECT)).n_failed == 0
        orch = Spy(backend, usecases=usecases, query_id_factory=lambda: "q-similar")
        sink = sink or MemorySink()
        app = create_app(
            Settings(data_dir=tmp_path / "data"),
            orchestrator=orch,
            backend=backend,
            media_roots=[],
            config=config,
            feedback_sink=sink,
        )
        client = TestClient(app, base_url="http://127.0.0.1:8000")
        client.__enter__()
        opened.append((client, orch))
        served = Served(client, orch, backend)
        served.sink = sink
        return served

    yield build
    for client, orch in opened:
        client.__exit__(None, None, None)
        orch.close()


@pytest.fixture
def served(make_served: Callable[..., Served]) -> Served:
    return make_served()


def wire(response: SearchResponse) -> list[dict[str, Any]]:
    return [h.model_dump(mode="json") for h in response.hits()]


# ------------------------------------------------------------------- backward compatibility
def test_a_plain_call_is_served_exactly_as_before(served: Served) -> None:
    seed = seed_of(40)
    r = served.get(seed.segment_id)
    assert r.status_code == 200, r.text
    before = served.orch.similar_to_segment(seed.segment_id, top_k=20)  # the old route's call
    body = r.json()
    assert body["hits"] == wire(before)
    assert len(body["hits"]) == 20  # the corpus has more: the effective default is still 20
    assert body["ranking_profile"] == "scene_discovery"
    assert served.orch.requests[0] == {
        "usecase": None, "keep": None, "vary": None, "outcome": None, "top_k": None,
        "profile": None, "max_per_episode": None, "exclude_same_episode": None,
    }  # fmt: skip
    first = served.orch.similar[0]
    assert first["top_k"] is None and first["profile"] is None and first["usecase"] is None
    assert first["shaping"] == ResultShaping() and first["variation"] == VariationRequest()
    notes = body["diagnostics"]["notes"]
    assert not any(n.startswith(("variation", "usecase", "result shaping")) for n in notes)


def test_explicit_top_k_and_profile_pass_through(served: Served) -> None:
    seed = seed_of(40)
    r = served.get(seed.segment_id, top_k=5, profile="sim_config_match")
    assert r.status_code == 200 and len(r.json()["hits"]) == 5
    assert r.json()["ranking_profile"] == "sim_config_match"
    assert served.orch.similar[-1]["top_k"] == 5
    assert served.orch.similar[-1]["profile"] == RankingProfile.sim_config_match


# --------------------------------------------------------------------------------- variation
def check(served: Served, body: dict[str, Any], seed: SegmentDocument, v: VariationRequest) -> None:
    docs = served.docs(body)
    assert docs, "no hit"
    for doc in docs:
        assert doc.segment_id != seed.segment_id
        for axis in v.keep:
            assert axis_value(doc, axis) == axis_value(seed, axis), (axis, doc.segment_id)
        for axis in v.vary:
            assert axis_value(doc, axis) is not None
            assert axis_value(doc, axis) != axis_value(seed, axis), (axis, doc.segment_id)
        if v.outcome is OutcomeRelation.opposite:
            assert doc.params.task_success != seed.params.task_success


def test_keep_and_vary_accept_commas_and_repeats(served: Served) -> None:
    seed = seed_of(20)  # twin: franka / ur5e, pick_and_place, sphere
    comma = served.get(seed.segment_id, keep="task_type,object", vary="robot_model")
    repeated = served.client.get(
        f"/v1/similar/{seed.segment_id}?keep=task_type&keep=object&vary=robot_model"
    )
    spaced = served.get(seed.segment_id, keep=" task_type , object ,", vary="robot_model")
    assert comma.status_code == repeated.status_code == spaced.status_code == 200, comma.text
    assert comma.json()["hits"] == repeated.json()["hits"] == spaced.json()["hits"]
    variation = VariationRequest(keep=(K.task_type, K.object_entity), vary=(K.robot_model,))
    check(served, comma.json(), seed, variation)
    assert served.orch.requests[-1]["keep"] == (K.task_type, K.object_entity)
    assert served.orch.similar[-1]["variation"] == variation
    assert any(n.startswith("variation: ") for n in comma.json()["diagnostics"]["notes"])


@pytest.mark.parametrize(
    ("number", "params", "variation"),
    [
        (30, {"keep": "robot_model,task_type,object", "vary": "friction_bin"},
         VariationRequest(keep=(K.robot_model, K.task_type, K.object_entity),
                          vary=(K.friction_bin,))),
        (40, {"keep": "robot_model,task_type", "vary": "object"},
         VariationRequest(keep=(K.robot_model, K.task_type), vary=(K.object_entity,))),
        (30, {"keep": "robot_model,task_type,object", "outcome": "opposite"},
         VariationRequest(keep=(K.robot_model, K.task_type, K.object_entity),
                          outcome=OutcomeRelation.opposite)),
    ],
    ids=["friction", "shape", "opposite"],
)  # fmt: skip
def test_family_probes_through_the_route(
    served: Served, number: int, params: dict[str, str], variation: VariationRequest
) -> None:
    seed = seed_of(number)
    r = served.get(seed.segment_id, exclude_same_episode="true", **params)
    assert r.status_code == 200, r.text
    check(served, r.json(), seed, variation)
    assert seed.episode_id not in {h["episode_id"] for h in r.json()["hits"]}
    again = served.get(seed.segment_id, exclude_same_episode="true", **params)
    assert again.json()["hits"] == r.json()["hits"]  # G6-4: identical calls, identical lists


def test_the_device_recall_preset(served: Served) -> None:
    seed = seed_of(40)
    r = served.get(seed.segment_id, usecase="device_recall")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ranking_profile"] == "sim_config_match"
    assert 1 <= len(body["hits"]) <= 10
    check(served, body, seed, VariationRequest(keep=(K.robot_model, K.task_type)))
    counts = Counter(h["episode_id"] for h in body["hits"])
    assert max(counts.values()) == 1 and seed.episode_id not in counts
    last = served.orch.similar[-1]
    assert last["top_k"] == 10 and last["usecase"] == default_usecases().get("device_recall")
    assert last["shaping"] == ResultShaping(max_per_episode=1, exclude_same_episode=True)
    assert "usecase applied: device_recall" in body["diagnostics"]["notes"]


def test_given_parameters_beat_the_preset(served: Served) -> None:
    seed = seed_of(40)
    r = served.get(
        seed.segment_id,
        usecase="device_recall",
        keep="",  # given and empty: no keep axis, overriding the preset's
        vary="object",
        top_k=3,
        max_per_episode=2,
        exclude_same_episode="false",
        profile="scene_discovery",
    )
    assert r.status_code == 200, r.text
    req = served.orch.requests[-1]
    assert req["keep"] == () and req["vary"] == (K.object_entity,)
    last = served.orch.similar[-1]
    assert last["variation"] == VariationRequest(vary=(K.object_entity,))
    assert last["top_k"] == 3 and last["profile"] == RankingProfile.scene_discovery
    assert last["shaping"] == ResultShaping(max_per_episode=2, exclude_same_episode=False)
    assert len(r.json()["hits"]) <= 3


def test_a_varied_call_records_the_displayed_hits(make_served: Callable[..., Served]) -> None:
    served = make_served()
    seed = seed_of(20)
    r = served.get(seed.segment_id, keep="task_type", vary="robot_model")
    assert r.status_code == 200 and r.json()["hits"]
    [(record, assignment)] = served.sink.impression_calls
    assert assignment is None and record.entry_point is EntryPoint.similar
    assert [(i.segment_id, i.rank) for i in record.items] == [
        (h["segment_id"], h["rank"]) for h in r.json()["hits"]
    ]


# ---------------------------------------------------------------------------------- 422 cases
@pytest.mark.parametrize(
    "params",
    [
        {"keep": "robot_model,bogus"},
        {"vary": "OBJECT"},
        {"keep": "<script>"},
    ],
)
def test_an_unknown_axis_is_invalid_variation_without_echo(
    served: Served, params: dict[str, str]
) -> None:
    r = served.get(seed_of(40).segment_id, **params)
    assert r.status_code == 422 and r.json()["code"] == "invalid_variation"
    assert "bogus" not in r.text and "<script>" not in r.text and "OBJECT" not in r.text
    assert "robot_model" in r.json()["detail"]  # the known axes are listed
    assert not served.orch.requests


@pytest.mark.parametrize(
    "params",
    [
        {"keep": "robot_model", "vary": "robot_model"},
        {"keep": "robot_model,robot_model"},
        {"keep": "task_success", "outcome": "opposite"},
        {"usecase": "device_recall", "vary": "robot_model"},  # overlaps the preset's keep
    ],
)
def test_invalid_combinations_are_invalid_variation(served: Served, params: dict[str, str]) -> None:
    r = served.get(seed_of(40).segment_id, **params)
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "invalid_variation"


def test_object_on_a_seed_without_an_object_is_seed_has_no_object(served: Served) -> None:
    for params in ({"keep": "object"}, {"vary": "object"}):
        r = served.get(NO_OBJECT.segment_id, **params)
        assert r.status_code == 422 and r.json()["code"] == "seed_has_no_object", r.text
    assert served.get(NO_OBJECT.segment_id, keep="robot_model").status_code == 200


def test_unknown_preset_and_unknown_seed(served: Served) -> None:
    r = served.get(seed_of(40).segment_id, usecase="no_such_preset")
    assert r.status_code == 422 and r.json()["code"] == "unknown_usecase"
    assert all(name in r.json()["detail"] for name in default_usecases().names)
    r = served.get("01JF6P6Z000000000000009999:sliding_2s:0000", keep="robot_model")
    assert r.status_code == 404 and r.json()["code"] == "segment_not_found"


@pytest.mark.parametrize(
    "params",
    [
        {"outcome": "sideways"},
        {"usecase": "Bad-Name"},
        {"usecase": "x" * 65},
        {"max_per_episode": 0},
        {"max_per_episode": 1001},
        {"max_per_episode": "two"},
        {"exclude_same_episode": "maybe"},
        {"top_k": 0},
        {"top_k": 201},
        {"top_k": "x"},
        {"profile": "nope"},
    ],
)
def test_invalid_parameters_are_invalid_request(served: Served, params: dict[str, Any]) -> None:
    r = served.get(seed_of(40).segment_id, **params)
    assert r.status_code == 422 and r.json()["code"] == "invalid_request", params
    assert not served.orch.requests


def test_the_server_top_k_cap_still_applies_to_a_given_top_k(
    make_served: Callable[..., Served],
) -> None:
    served = make_served(config=ApiConfig(max_top_k=3))
    r = served.get(seed_of(40).segment_id, top_k=4)
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"
    assert served.get(seed_of(40).segment_id, top_k=3).status_code == 200


def test_the_server_top_k_cap_applies_to_the_effective_top_k(
    make_served: Callable[..., Served],
) -> None:
    """A plain call shows the profile's ``top_k`` (20): under ``max_top_k=3`` it is 422
    ``top_k_out_of_range`` as before Phase 6; a preset's ``top_k`` is checked the same way; a
    sent ``top_k`` within the cap still wins. Nothing reaches the orchestrator on a 422."""
    seed = seed_of(40).segment_id
    served = make_served(config=ApiConfig(max_top_k=3))
    for params in ({}, {"usecase": "device_recall"}, {"profile": "sim_config_match"}):
        r = served.get(seed, **params)
        assert r.status_code == 422, (params, r.text)
        assert r.json()["code"] == "top_k_out_of_range" and "[1, 3]" in r.json()["detail"]
    assert not served.orch.requests
    r = served.get(seed, usecase="device_recall", top_k=3)
    assert r.status_code == 200 and len(r.json()["hits"]) <= 3
    assert served.orch.requests[-1]["top_k"] == 3

    assert default_usecases().get("device_recall").top_k == 10
    capped = make_served(config=ApiConfig(max_top_k=9))
    r = capped.get(seed, usecase="device_recall")
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"
    assert not capped.orch.requests
    at_cap = make_served(config=ApiConfig(max_top_k=10))
    r = at_cap.get(seed, usecase="device_recall")
    assert r.status_code == 200 and 1 <= len(r.json()["hits"]) <= 10
    assert at_cap.orch.similar[-1]["top_k"] == 10
    default = make_served(config=ApiConfig(max_top_k=20))
    assert default.get(seed).status_code == 200  # the profile's 20 fits exactly


def test_a_preset_without_top_k_is_capped_by_the_resolved_profile(
    make_served: Callable[..., Served],
) -> None:
    """A preset that sets no ``top_k`` falls back to its profile's ``top_k`` (the orchestrator's
    precedence), which the cap bounds as well; an unknown preset stays ``unknown_usecase``."""
    preset = default_usecases().get("device_recall").model_copy(update={"top_k": None})
    registry = UseCaseRegistry.of([preset])
    served = make_served(config=ApiConfig(max_top_k=19), usecases=registry)
    seed = seed_of(40).segment_id
    r = served.get(seed, usecase="device_recall")
    assert r.status_code == 422 and r.json()["code"] == "top_k_out_of_range"
    r = served.get(seed, usecase="no_such_preset")
    assert r.status_code == 422 and r.json()["code"] == "unknown_usecase"
    ok = make_served(config=ApiConfig(max_top_k=20), usecases=registry)
    assert ok.get(seed, usecase="device_recall").status_code == 200
    assert ok.orch.similar[-1]["top_k"] is None  # the profile's 20, resolved downstream


def test_the_variation_errors_map_to_their_codes() -> None:
    for exc, code in (
        (SeedHasNoObjectError("s"), "seed_has_no_object"),
        (VariationConflictsFilterError(["params.robot_model"]), "variation_conflicts_filter"),
    ):
        err = _translate(exc)
        assert err.status_code == 422 and err.code == code
    plain = _translate(ValueError("nope"))
    assert plain.status_code == 422 and plain.code == "invalid_search"
