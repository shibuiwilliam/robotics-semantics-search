"""Phase 3 API behaviour over the planted corpus: a real LTR reranker, DTW hook and example route.

Same corpus and query doubles as ``test_api_scenarios.py`` (imported, not copied); the orchestrator
gets a real ``LTRReranker`` (tiny LightGBM for ONE profile, no feature log) and a recording DTW
fake, and every query goes through HTTP.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr.ranker import LTRReranker, model_version_of
from robosearch.schemas import IndexManifest, RankingProfile, uri_from_local_path
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import Settings
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.corpus import PlantedCorpus
from tests.integration.scenarios.planted import build_planted_corpus
from tests.integration.test_orchestrator_scenarios import (
    PlantedImageText,
    PlantedText,
    planted_query_texts,
    query,
)
from tests.unit.api.phase3_support import SCENE, SENSOR, FakeDtw, trained_model
from tests.unit.search.test_orchestrator_support import AlignedTS, unify_models

pytestmark = pytest.mark.integration

TOP_K = 50
VERSION = model_version_of(trained_model(SENSOR))


@dataclass
class Stack:
    client: TestClient
    orchestrator: SearchOrchestrator
    dtw: FakeDtw
    reranker: LTRReranker
    planted: PlantedCorpus


@pytest.fixture(scope="module")
def planted() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


@pytest.fixture(scope="module")
def manifest(planted: PlantedCorpus) -> IndexManifest:
    return unify_models(planted.manifest)


@pytest.fixture(scope="module")
def stack(
    planted: PlantedCorpus, manifest: IndexManifest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[Stack]:
    root = tmp_path_factory.mktemp("api_phase3")
    backend = LocalIndexBackendFactory()(uri_from_local_path(root / "idx"), manifest, create=True)
    report = backend.feed(planted.docs)
    assert report.n_failed == 0, report.errors
    text, wrist = planted_query_texts(planted)
    dtw = FakeDtw()
    reranker = LTRReranker(models={SENSOR: trained_model(SENSOR)})  # no logger: nothing written
    orchestrator = SearchOrchestrator(
        backend,
        text_embedder=PlantedText(manifest, text),
        image_embedder=PlantedImageText(manifest, wrist),
        ts_embedder=AlignedTS(manifest),
        reranker=reranker,
        dtw=dtw,
    )
    app = create_app(
        Settings(data_dir=root / "data"),
        orchestrator=orchestrator,
        backend=backend,
        media_roots=[],
    )
    with TestClient(app) as client:
        yield Stack(client, orchestrator, dtw, reranker, planted)
    orchestrator.close()
    reranker.close()
    backend.close()


def test_health_reports_the_reranker_mode_of_an_injected_orchestrator(stack: Stack) -> None:
    body = stack.client.get("/v1/health").json()
    assert body["reranker"] == "LTRReranker" and body["serving"]["reranker"]["kind"] == "ltr"
    found = {
        m["profile"]: (m["mode"], m["model_version"])
        for m in body["serving"]["reranker"]["profiles"]
    }
    assert found[SENSOR.value] == ("model", VERSION)
    assert found[SCENE.value] == ("rrf", None)
    assert body["serving"]["dtw"]["enabled"] is False  # the caller injected its own orchestrator
    assert body["serving"]["logger"]["enabled"] is False


def test_a_model_profile_and_an_rrf_profile_over_the_same_query(stack: Stack) -> None:
    text = query("s1_heavy_box_drop", "en")
    rrf = stack.client.post(
        "/v1/search", json={"query": text, "top_k": TOP_K, "profile": SCENE.value}
    ).json()
    model = stack.client.post(
        "/v1/search", json={"query": text, "top_k": TOP_K, "profile": SENSOR.value}
    ).json()
    assert rrf["ranking_profile"] == SCENE.value and rrf["model_version"] is None
    assert model["ranking_profile"] == SENSOR.value and model["model_version"] == VERSION
    direct = stack.orchestrator.search(text, top_k=TOP_K, profile=RankingProfile.scene_discovery)
    assert [h["segment_id"] for h in rrf["hits"]] == list(direct.displayed_ids)  # RRF == identity
    assert model["hits"]  # the model-backed profile also answers
    stats = stack.client.get("/v1/health").json()["serving"]["reranker"]["stats"]
    assert stats["model_queries"] >= 1 and stats["rrf_queries"] >= 1


def test_example_by_segment_finds_itself_and_is_deterministic(stack: Stack) -> None:
    target = stack.planted.docs[0].segment_id
    r = stack.client.post("/v1/search/example", json={"segment_id": target, "top_k": 10})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ranking_profile"] == SENSOR.value and body["model_version"] == VERSION
    assert body["hits"]  # (the tiny random model decides the order: nothing to assert about it)
    again = stack.client.post("/v1/search/example", json={"segment_id": target, "top_k": 10}).json()
    assert [h["segment_id"] for h in again["hits"]] == [h["segment_id"] for h in body["hits"]]
    rrf = stack.client.post(
        "/v1/search/example", json={"segment_id": target, "profile": SCENE.value, "top_k": 10}
    ).json()
    assert (
        rrf["model_version"] is None and rrf["hits"][0]["segment_id"] == target
    )  # RRF: self first
    excluded = stack.client.post(
        "/v1/search/example", json={"segment_id": target, "include_example": False, "top_k": 10}
    ).json()
    assert target not in [h["segment_id"] for h in excluded["hits"]]


def test_example_by_waveform_goes_through_the_dtw_hook(stack: Stack) -> None:
    before = stack.dtw.attach_calls
    wave = [[0.0] * 9 + [float(i % 5) * 8.0] + [0.0] * 6 for i in range(60)]
    r = stack.client.post("/v1/search/example", json={"waveform": wave, "top_k": 10})
    assert r.status_code == 200, r.text
    assert stack.dtw.attach_calls == before + 1
    assert r.json()["ranking_profile"] == SENSOR.value


def test_similar_never_returns_the_segment_itself_and_reports_the_version(stack: Stack) -> None:
    target = stack.planted.docs[0].segment_id
    r = stack.client.get(
        f"/v1/similar/{target}", params={"profile": SENSOR.value, "top_k": 20}
    ).json()
    assert target not in [h["segment_id"] for h in r["hits"]]
    assert r["model_version"] == VERSION and r["ranking_profile"] == SENSOR.value
