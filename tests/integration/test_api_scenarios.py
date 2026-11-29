"""The planted scenarios THROUGH the HTTP API (P2-16): real ``LocalIndexBackend`` + mock embedders.

Same corpus, query doubles and expectations as ``test_orchestrator_scenarios.py`` (imported, not
copied), but every query goes through ``POST /v1/search`` / ``GET /v1/similar`` of an app built by
``create_app``; the results must equal what the orchestrator returns directly.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.models import SearchResponseBody
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import IndexManifest, uri_from_local_path
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import Settings
from tests.integration.contract_support import dims_of
from tests.integration.scenarios.corpus import PlantedCorpus
from tests.integration.scenarios.planted import build_planted_corpus
from tests.integration.scenarios.specs import LANGS, Lang
from tests.integration.test_orchestrator_scenarios import (
    PlantedImageText,
    PlantedText,
    planted_query_texts,
    query,
)
from tests.unit.search.test_orchestrator_support import unify_models

pytestmark = pytest.mark.integration

TOP_K = 100


@pytest.fixture(scope="module")
def planted() -> PlantedCorpus:
    return build_planted_corpus(dims_of())


@pytest.fixture(scope="module")
def index_manifest(planted: PlantedCorpus) -> IndexManifest:
    return unify_models(planted.manifest)


@pytest.fixture(scope="module")
def stack(
    planted: PlantedCorpus, index_manifest: IndexManifest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[TestClient, SearchOrchestrator]]:
    root = tmp_path_factory.mktemp("api_index")
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(root / "idx"), index_manifest, create=True
    )
    report = backend.feed(planted.docs)
    assert report.n_failed == 0 and report.n_docs == len(planted.docs), report.errors
    text, wrist = planted_query_texts(planted)
    orchestrator = SearchOrchestrator(
        backend,
        text_embedder=PlantedText(index_manifest, text),
        image_embedder=PlantedImageText(index_manifest, wrist),
    )
    app = create_app(
        Settings(data_dir=root / "data"),
        orchestrator=orchestrator,
        backend=backend,
        media_roots=[root / "lake"],
    )
    with TestClient(app) as client:
        yield client, orchestrator
    orchestrator.close()
    backend.close()


def refs(planted: PlantedCorpus, body: SearchResponseBody) -> list[str]:
    return [planted.ref_of_id[h.segment_id] for h in body.hits]


def search(client: TestClient, text: str, **extra: object) -> SearchResponseBody:
    r = client.post("/v1/search", json={"query": text, "top_k": TOP_K, **extra})
    assert r.status_code == 200, r.text
    return SearchResponseBody.model_validate(r.json())


@pytest.mark.parametrize("lang", LANGS)
def test_s1_japanese_and_english_queries_return_the_planted_hit(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus, lang: Lang
) -> None:
    client, orchestrator = stack
    text = query("s1_heavy_box_drop", lang)
    body = search(client, text)
    shown = refs(planted, body)
    assert shown[0] == "S01E01:002", shown
    assert not [r for r in shown if r.split(":")[0] in {"S01E02", "S01E03", "S01E04", "S01E05"}]
    # scene_discovery text queries also run the two text-video legs (B-30 video_legs rule)
    assert {leg.leg_id for leg in body.diagnostics.legs if leg.status == "ok"} == {
        "bm25f",
        "event_phrase",
        "ann_text:text_to_text_emb",
        "ann_video_wrist:text_to_video_wrist",
        "ann_video_third:text_to_video_third",
    }
    top = body.hits[0]
    assert {"bm25f", "event_phrase", "ann_text:text_to_text_emb"} <= set(top.channel_ranks)
    assert body.plan is not None and body.plan.hard_filters  # the routed plan is echoed
    # the API is a thin wire over the orchestrator: same ids, same order, same scores
    direct = orchestrator.search(text, top_k=TOP_K)
    assert [h.segment_id for h in body.hits] == list(direct.displayed_ids)
    assert [h.score for h in body.hits] == list(direct.scores)
    assert body.query_id and body.diagnostics.router is not None


@pytest.mark.parametrize("lang", LANGS)
def test_s2_gated_event_order_through_the_api(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus, lang: Lang
) -> None:
    client, _ = stack
    body = search(client, query("s2_force_spike_then_slip", lang))
    shown = refs(planted, body)
    assert set(shown) == {"S02E01:002", "S02E02:002", "S02E03:002", "S02E07:002"}, shown
    for twin in ("S02E05:002", "S02E04:002", "S02E06:002"):  # reversed, slop+1, wrong axis
        assert twin not in shown


def test_s3_filters_are_exact_through_the_api(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus
) -> None:
    client, _ = stack
    body = search(client, query("s3_param_band", "en"))
    in_band = {
        d.segment_id
        for d in planted.docs
        if 1.0 <= d.params.object_mass_kg <= 3.0 and 0.2 <= d.params.surface_friction <= 0.6
    }
    assert body.hits and {h.segment_id for h in body.hits} <= in_band


def test_similar_to_segment_through_the_api(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus
) -> None:
    client, orchestrator = stack
    for ref, has_video in (("S07E02:000", True), ("S07E01:000", False)):
        example = planted.id_of_ref[ref]
        r = client.get(f"/v1/similar/{example}", params={"top_k": TOP_K})
        assert r.status_code == 200, r.text
        body = SearchResponseBody.model_validate(r.json())
        assert body.hits and example not in {h.segment_id for h in body.hits}
        status = {leg.leg_id: leg.status for leg in body.diagnostics.legs}
        assert status["ann_text:example_text_to_text_emb"] == "ok"
        assert status["ann_video_wrist:example_video_to_video_wrist"] == (
            "ok" if has_video else "skipped"
        )
        direct = orchestrator.similar_to_segment(example, top_k=TOP_K)
        assert [h.segment_id for h in body.hits] == list(direct.displayed_ids)


def test_example_search_and_unknown_example(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus
) -> None:
    client, _ = stack
    example = planted.id_of_ref["S07E02:000"]
    r = client.post("/v1/search", json={"example_segment_id": example, "top_k": 20})
    assert r.status_code == 200 and example not in {h["segment_id"] for h in r.json()["hits"]}
    gone = client.post("/v1/search", json={"example_segment_id": "nope:sliding_2s:0"})
    assert gone.status_code == 404 and gone.json()["code"] == "segment_not_found"


def test_segment_documents_round_trip_through_the_api(
    stack: tuple[TestClient, SearchOrchestrator], planted: PlantedCorpus
) -> None:
    client, _ = stack
    sid = planted.id_of_ref["S01E01:002"]
    expected = planted.by_id[sid]
    r = client.get(f"/v1/segments/{sid}")
    assert r.status_code == 200
    dumped = expected.model_dump(mode="json", exclude={"vectors"})
    served = r.json()
    # Invariant 14: the stored file:// pointers leave the API lake-relative, nothing else changes.
    assert served["uris"]["zarr_uri"] == f"episodes/{expected.episode_id}/telemetry.zarr"
    assert "file:" not in r.text
    assert {k: v for k, v in served.items() if k != "uris"} == {
        k: v for k, v in dumped.items() if k != "uris"
    }
    full = client.get(f"/v1/segments/{sid}", params={"vectors": "true"}).json()
    assert full["vectors"]["text_emb"] == pytest.approx(expected.vectors.text_emb, abs=1e-3)


def test_health_reports_the_real_index(
    stack: tuple[TestClient, SearchOrchestrator],
    planted: PlantedCorpus,
    index_manifest: IndexManifest,
) -> None:
    client, _ = stack
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["index"]["segment_count"] == len(planted.docs)
    fields = {v["field"]: v for v in body["index"]["vector_fields"]}
    for vf in index_manifest.vector_fields:
        assert fields[vf.field]["model"] == vf.model and fields[vf.field]["dims"] == vf.dims
        assert fields[vf.field]["revision"] == vf.revision
    for needle in ("/private", "/var/folders", "/Users", "file:"):
        assert needle not in r.text
