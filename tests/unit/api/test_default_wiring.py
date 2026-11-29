"""The DEFAULT wiring (``create_app(settings)``): real ``LocalIndexBackend`` + mock-tier embedders.

Asserts the L6 injection point of ADR-0001: the reranker given to ``create_app`` is the one the
orchestrator uses (a forgotten wiring would silently fall back to the identity default).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.state import AppState, build_default_services
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline._embed.integrity import embedding_options_digest
from robosearch.pipeline._index.sidecar import SIDECAR_FILE_NAME, write_sidecar
from robosearch.schemas import (
    SCHEMA_VERSION,
    IndexManifest,
    ManifestMismatchError,
    uri_from_local_path,
)
from robosearch.search.ranker import IdentityReranker
from robosearch.settings import Settings, load_providers_config
from tests.integration.contract_support import base_manifest, make_doc, replace_vector_field

pytestmark = pytest.mark.unit

PROVIDERS_YAML = """\
text_embed: {tier: mock, provider: mock, dims: 16}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""


class TaggedReranker(IdentityReranker):
    """Identity order, distinguishable type (the wiring test asserts it)."""


def _mock_manifest() -> IndexManifest:
    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    return manifest


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    data = tmp_path / "data"
    index = data / "index" / "default"
    backend = LocalIndexBackendFactory()(uri_from_local_path(index), _mock_manifest(), create=True)
    report = backend.feed([make_doc(i, episode=i) for i in range(4)])
    assert report.n_failed == 0, report.errors
    backend.close()  # the index is single-writer locked: release it for the app
    return Settings(data_dir=data, providers_config_path=providers)


def test_default_wiring_opens_the_index_and_injects_the_given_reranker(settings: Settings) -> None:
    reranker = TaggedReranker()
    app = create_app(settings, media_roots=[], reranker=reranker)
    with TestClient(app) as client:
        state = app.state.robosearch
        assert isinstance(state, AppState) and state.services is not None
        assert state.services.orchestrator.reranker is reranker
        health = client.get("/v1/health")
        assert health.status_code == 200, health.text
        assert health.json()["reranker"] == "TaggedReranker"
        assert health.json()["index"]["segment_count"] == 4
        assert str(settings.data_dir) not in health.text

        r = client.post(
            "/v1/search",
            json={"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10},
        )
        assert r.status_code == 200, r.text
        ids = [h["segment_id"] for h in r.json()["hits"]]
        assert ids == sorted(ids) and len(ids) == 4  # param_only: ties by segment_id
        seg = client.get(f"/v1/segments/{ids[0]}")
        assert seg.status_code == 200 and seg.json()["segment_id"] == ids[0]
    assert app.state.robosearch.services is None  # closed with the lifespan


def test_default_reranker_is_the_identity_one(settings: Settings) -> None:
    app = create_app(settings, media_roots=[])
    with TestClient(app) as client:
        assert client.get("/v1/health").json()["reranker"] == "IdentityReranker"
        assert type(app.state.robosearch.services.orchestrator.reranker) is IdentityReranker


def test_embedders_that_disagree_with_the_index_refuse_to_serve(
    settings: Settings, tmp_path: Path
) -> None:
    other = tmp_path / "other.yaml"
    other.write_text(PROVIDERS_YAML.replace("dims: 16", "dims: 12"), encoding="utf-8")
    bad = Settings(data_dir=settings.data_dir, providers_config_path=other)
    app = create_app(bad, media_roots=[])
    with TestClient(app) as client:
        health = client.get("/v1/health")
        assert health.status_code == 503 and health.json()["error_code"] == "manifest_mismatch"
        assert "dims" in health.json()["error_detail"]
        r = client.post("/v1/search", json={"query": "box"})
        assert r.status_code == 503 and r.json()["code"] == "manifest_mismatch"
    # the backend lock was released: the index can be opened again
    app2 = create_app(settings, media_roots=[])
    with TestClient(app2) as client2:
        assert client2.get("/v1/health").status_code == 200


# ---------------------------------------------------------------- manifest identity (A-M1, A-M3)
def _settings_for(
    tmp_path: Path, manifest: IndexManifest, *, providers_yaml: str = PROVIDERS_YAML
) -> Settings:
    providers = tmp_path / "providers.yaml"
    providers.write_text(providers_yaml, encoding="utf-8")
    data = tmp_path / "data"
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(data / "index" / "default"), manifest, create=True
    )
    assert backend.feed([make_doc(i, episode=i) for i in range(2)]).n_failed == 0
    backend.close()
    return Settings(data_dir=data, providers_config_path=providers)


def _degraded_health(settings: Settings) -> tuple[int, dict[str, object], int, dict[str, object]]:
    app = create_app(settings, media_roots=[])
    with TestClient(app) as client:
        health = client.get("/v1/health")
        search = client.post("/v1/search", json={"query": "box"})
        return health.status_code, health.json(), search.status_code, search.json()


@pytest.mark.parametrize(
    ("update", "needle"),
    [
        ({"schema_version": SCHEMA_VERSION + 1}, "schema_version"),
        ({"feature_spec_hash": "0" * 64}, "feature_spec_hash"),
    ],
)
def test_an_index_from_other_code_is_refused_by_health_and_search(
    tmp_path: Path, update: dict[str, object], needle: str
) -> None:
    """The STORED manifest must not be the expected one: version and hash come from the code."""
    settings = _settings_for(tmp_path, _mock_manifest().model_copy(update=update))
    h_status, health, s_status, search = _degraded_health(settings)
    assert h_status == 503 and health["error_code"] == "manifest_mismatch"
    assert needle in str(health["error_detail"])
    assert s_status == 503 and search["code"] == "manifest_mismatch"
    assert needle in str(search["detail"])
    assert str(tmp_path) not in json.dumps(health) + json.dumps(search)


def test_build_default_services_raises_manifest_mismatch_for_an_old_hash(tmp_path: Path) -> None:
    stale = _mock_manifest().model_copy(update={"feature_spec_hash": "1" * 64})
    settings = _settings_for(tmp_path, stale)
    with pytest.raises(ManifestMismatchError, match="feature_spec_hash"):
        build_default_services(settings)
    # the backend lock was released by the refusal: a correct index opens at once
    (tmp_path / "fresh").mkdir()
    fresh = _settings_for(tmp_path / "fresh", _mock_manifest())
    build_default_services(fresh).close()


def _digest(yaml_text: str, tmp_path: Path) -> str:
    path = tmp_path / "digest_providers.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return embedding_options_digest(load_providers_config(path))


def test_matching_embedding_options_digest_is_accepted_without_a_warning(
    tmp_path: Path,
) -> None:
    settings = _settings_for(tmp_path, _mock_manifest())
    write_sidecar(settings.index_dir / "default", _digest(PROVIDERS_YAML, tmp_path))
    app = create_app(settings, media_roots=[])
    with TestClient(app) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200, health.text
        assert health.json()["warnings"] == []


def test_mismatching_embedding_options_digest_is_refused_with_the_rebuild_hint(
    tmp_path: Path,
) -> None:
    settings = _settings_for(tmp_path, _mock_manifest())
    write_sidecar(settings.index_dir / "default", "0" * 64)  # built with other options
    h_status, health, s_status, search = _degraded_health(settings)
    assert h_status == 503 and health["error_code"] == "manifest_mismatch"
    assert "robosearch index --rebuild" in str(health["error_detail"])
    assert "embedding" in str(health["error_detail"])
    assert s_status == 503 and search["code"] == "manifest_mismatch"
    assert str(tmp_path) not in json.dumps(health)


def test_changed_query_prefix_changes_the_digest_and_is_refused(tmp_path: Path) -> None:
    other = PROVIDERS_YAML.replace(
        "text_embed: {tier: mock, provider: mock, dims: 16}",
        "text_embed: {tier: mock, provider: mock, dims: 16, extra: {query_prefix: 'query: '}}",
    )
    settings = _settings_for(tmp_path, _mock_manifest())
    write_sidecar(settings.index_dir / "default", _digest(other, tmp_path))
    status, health, _, _ = _degraded_health(settings)  # the app runs with PROVIDERS_YAML
    assert status == 503 and health["error_code"] == "manifest_mismatch"


def test_absent_sidecar_is_accepted_with_a_logged_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _settings_for(tmp_path, _mock_manifest())
    assert not (settings.index_dir / "default" / SIDECAR_FILE_NAME).exists()
    app = create_app(settings, media_roots=[])
    with caplog.at_level("WARNING"), TestClient(app) as client:
        health = client.get("/v1/health")
        assert health.status_code == 200, health.text
        warnings = health.json()["warnings"]
    assert len(warnings) == 1 and "index_build.json" in warnings[0]
    assert any("index_build.json" in r.getMessage() for r in caplog.records)
    assert str(tmp_path) not in json.dumps(health.json())
