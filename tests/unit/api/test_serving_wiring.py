"""L6 wiring of the Phase 3 components (P3-10): LTR reranker per profile, DTW + prewarm, health.

Real ``LocalIndexBackend`` (mock embedders), REAL exported LightGBM models behind REAL promoted
pointers and the production exporter / resolver / reranker / feature logger; only the DTW object is
a recording fake (no Zarr). The A/B split and the promotion status are in
``test_serving_promotion.py``.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, DtwServingConfig, ExampleApiConfig, LtrServingConfig
from robosearch.api.serving import PrewarmHandle, episode_uris, omp_conflict_message
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr.exporter import ModelManifest, load_manifest
from robosearch.ltr.feature_logger import FeatureLogger
from robosearch.ltr.promotion import RRF_ONLY_REASON
from robosearch.ltr.ranker import (
    LTRReranker,
    RankerConfigError,
    load_ranker_config,
    model_version_of,
)
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile, uri_from_local_path
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.search.ranker import IdentityReranker
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.feedback_support import LOCAL_URL
from tests.unit.api.phase3_support import (
    N_DOCS,
    SCENE,
    SENSOR,
    T0,
    TRAINING,
    FakeDtw,
    export,
    gate_evidence,
    install_dtw,
    make_settings,
    mock_manifest,
    model_block,
    point,
    promote,
    second_model,
    trained_model,
)
from tests.unit.search.test_orchestrator_support import FakeBackend, doc, hits, make_backend

pytestmark = pytest.mark.unit

FILTERS = {"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10}
SIM = RankingProfile.sim_config_match
DEFAULT_SKIPS = {SCENE.value: "rrf_fallback", SIM.value: "rrf_fallback"}
"""The repository ship config's two fallback profiles, which no test below promotes by default."""
MINING_SKIP = {TRAINING.value: "rrf_only"}
"""ADR-0019 D-2: the shipped mining profile serves RRF whatever its pointer says."""


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def fake_dtw(monkeypatch: pytest.MonkeyPatch) -> FakeDtw:
    """The default wiring's ``make_dtw_attach`` returns this recording fake."""
    fake = FakeDtw()
    install_dtw(monkeypatch, fake)
    return fake


def serve(
    settings: Settings, config: ApiConfig | None = None, **kwargs: Any
) -> tuple[Any, TestClient]:
    app = create_app(settings, media_roots=[], config=config, **kwargs)
    return app, TestClient(app, base_url=LOCAL_URL)  # a loopback Host: searches are recorded


def health(client: TestClient) -> dict[str, Any]:
    r = client.get("/v1/health")
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def modes(body: dict[str, Any]) -> dict[str, tuple[str, str | None]]:
    return {
        m["profile"]: (m["mode"], m["model_version"])
        for m in body["serving"]["reranker"]["profiles"]
    }


def orchestrator_of(app: Any) -> SearchOrchestrator:
    orch = app.state.robosearch.services.orchestrator
    assert isinstance(orch, SearchOrchestrator)
    return orch


# ------------------------------------------------------------------------- reranker per profile
def test_the_injected_reranker_is_model_backed_for_profiles_with_a_model_and_rrf_otherwise(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SENSOR)
    app, client = serve(settings)
    with client:
        reranker = orchestrator_of(app).reranker
        assert type(reranker) is LTRReranker  # a forgotten wiring would leave the identity default
        body = health(client)
        assert body["reranker"] == "LTRReranker"
        assert body["serving"]["reranker"]["kind"] == "ltr"
        found = modes(body)
        version = model_version_of(trained_model(SENSOR))
        assert found[SENSOR.value] == ("model", version)
        assert reranker.model_version(SENSOR) == version
        assert version.startswith("robosearch-ltr-sensor_anomaly_debug:")
        for profile in RankingProfile:
            if profile is not SENSOR:
                assert found[profile.value] == ("rrf", None)
                assert reranker.model_version(profile) is None
        # every profile on the RRF order is reported with the resolver's code, none silently
        assert _skips(body) == {**MINING_SKIP, **DEFAULT_SKIPS}
        skipped = {m["profile"]: m for m in body["serving"]["reranker"]["skipped_models"]}
        assert skipped[TRAINING.value]["reason"] == RRF_ONLY_REASON  # no `promote init` hint
        assert {m["arm"] for m in skipped.values()} == {"served"}


def test_without_any_exported_model_the_default_is_the_identity_reranker(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    app, client = serve(settings)
    with client:
        assert type(orchestrator_of(app).reranker) is IdentityReranker
        body = health(client)
        assert body["serving"]["reranker"]["kind"] == "identity"
        assert {m for m, _ in modes(body).values()} == {"rrf"}
        assert body["serving"]["logger"]["enabled"] is False
        assert "no exported model" in body["serving"]["reranker"]["note"]
        assert _skips(body) == {SENSOR.value: "not_promoted", **MINING_SKIP, **DEFAULT_SKIPS}
        skipped = {m["profile"]: m for m in body["serving"]["reranker"]["skipped_models"]}
        assert "robosearch promote init" in skipped[SENSOR.value]["reason"]  # shipped: the hint
        # the status is still reported, so a `promote init` made now is visible before a restart
        assert {p["pointer"] for p in body["serving"]["promotion"]} == {"absent"}
        promote(settings, SENSOR)
        after = {p["profile"]: p for p in health(client)["serving"]["promotion"]}
        assert after[SENSOR.value]["restart_required"] is True
        assert after[SENSOR.value]["served"]["model_version"] is None  # nothing changed


def test_exports_without_a_pointer_are_not_served_but_the_features_are_logged(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    """ADR-0013 D-7: `train` exports; only a promoted pointer is served."""
    export(settings, SENSOR)
    export(settings, TRAINING)
    app, client = serve(settings)
    with client:
        reranker = orchestrator_of(app).reranker
        assert type(reranker) is LTRReranker
        r = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        assert r.status_code == 200 and r.json()["model_version"] is None
        body = health(client)
        assert {m for m, _ in modes(body).values()} == {"rrf"}
        assert _skips(body)[SENSOR.value] == "not_promoted"
        assert body["serving"]["logger"]["enqueued"] >= 1


def test_ltr_enabled_without_models_collects_the_log_in_rrf_mode(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    app, client = serve(settings, ApiConfig(ltr=LtrServingConfig(enabled=True)))
    with client:
        assert type(orchestrator_of(app).reranker) is LTRReranker
        r = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        assert r.status_code == 200, r.text
        assert r.json()["model_version"] is None
        body = health(client)
        assert {m for m, _ in modes(body).values()} == {"rrf"}
        assert body["serving"]["reranker"]["stats"]["queries"] == 1
        assert body["serving"]["reranker"]["stats"]["rrf_queries"] == 1
        assert body["serving"]["logger"]["enabled"] is True
        assert body["serving"]["logger"]["enqueued"] >= 1  # the query record, at rerank time
    assert (settings.data_dir / "logs" / "search").is_dir()


def test_ltr_can_be_disabled_even_when_models_exist(settings: Settings, fake_dtw: FakeDtw) -> None:
    promote(settings, SENSOR)
    app, client = serve(settings, ApiConfig(ltr=LtrServingConfig(enabled=False)))
    with client:
        assert type(orchestrator_of(app).reranker) is IdentityReranker
        body = health(client)
        assert body["serving"]["logger"]["enabled"] is False
        assert {m for m, _ in modes(body).values()} == {"rrf"}
        assert "disabled" in body["serving"]["reranker"]["note"]
        assert body["serving"]["promotion"] is None
        r = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        assert r.json()["model_version"] is None


def test_the_feature_log_can_be_switched_off_while_the_models_serve(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SENSOR)
    app, client = serve(settings, ApiConfig(ltr=LtrServingConfig(log=False)))
    with client:
        assert type(orchestrator_of(app).reranker) is LTRReranker
        r = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        assert r.status_code == 200 and r.json()["model_version"] is not None
        body = health(client)
        assert body["serving"]["logger"] == {
            "enabled": False,
            "enqueued": 0,
            "written": 0,
            "dropped": 0,
            "errors": 0,
            "partitions": 0,
        }
        assert body["serving"]["reranker"]["stats"]["model_queries"] == 1
    assert not (settings.data_dir / "logs" / "search").exists()


def test_only_the_pointed_version_is_served_never_the_latest_export(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SENSOR, when=T0)
    newer = second_model(SENSOR)
    export(settings, SENSOR, when=T0.replace(second=30), model=newer)
    assert model_version_of(newer) != model_version_of(trained_model(SENSOR))
    _app, client = serve(settings)
    with client:
        assert modes(health(client))[SENSOR.value][1] == model_version_of(trained_model(SENSOR))
    # pointing at the newer one is what changes it
    promote(settings, SENSOR, when=T0.replace(second=45), model=newer)
    _app2, client2 = serve(settings)
    with client2:
        assert modes(health(client2))[SENSOR.value][1] == model_version_of(newer)


def test_a_models_dir_override_is_read(
    settings: Settings, fake_dtw: FakeDtw, tmp_path: Path
) -> None:
    other = Settings(
        data_dir=tmp_path / "other", providers_config_path=settings.providers_config_path
    )
    promote(other, SENSOR)
    promote(settings, TRAINING)  # read from the default models dir, it would not count anyway
    config = ApiConfig(ltr=LtrServingConfig(models_dir=other.models_dir))
    _app, client = serve(settings, config)
    with client:
        found = modes(health(client))
        assert found[SENSOR.value][0] == "model" and found[TRAINING.value][0] == "rrf"


# ------------------------------------------------------------------ ship config (ADR-0012 D-8)
FALLBACK_REASON = "Tier 1 MRR delta +0.047 [-0.037, +0.128] (CI includes 0, not T1_strict)"


def _ship_yaml(path: Path, *, shipped: list[str], fallback: dict[str, str]) -> Path:
    lines = [
        "version: 1",
        'adr: "0012"',
        "g3_rule: adr-0012-rev1",
        "decided_on: 2026-11-29",
        "evidence_run: test-run",
        "shipped_model_profiles:",
        *[f"  - {name}" for name in shipped],
        "rrf_fallback_profiles:",
    ]
    for name, reason in fallback.items():
        lines += [f"  {name}:", f'    reason: "{reason}"']
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class AllShipped:
    """A ``ShipLike`` that ships every profile (a test override of the repository config)."""

    shipped = frozenset(p.value for p in RankingProfile)
    fallback: frozenset[str] = frozenset()

    def is_fallback(self, profile: str) -> bool:
        return False

    def fallback_reason(self, profile: str) -> str | None:
        return None


class Shipping:
    """A ``ShipLike`` that ships the given profiles; every other one is a fallback."""

    def __init__(self, *profiles: RankingProfile) -> None:
        self.shipped = frozenset(p.value for p in profiles)
        self.fallback = frozenset(p.value for p in RankingProfile) - self.shipped

    def is_fallback(self, profile: str) -> bool:
        return profile in self.fallback

    def fallback_reason(self, profile: str) -> str | None:
        return "a test fallback" if profile in self.fallback else None


def test_the_repository_ship_config_serves_shipped_models_and_skips_fallback_models(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    for profile in (SENSOR, TRAINING, SCENE):
        promote(settings, profile)  # bootstrap evidence, which never qualifies a fallback profile
    app, client = serve(settings)
    with client:
        reranker = orchestrator_of(app).reranker
        assert type(reranker) is LTRReranker
        body = health(client)
        found = modes(body)
        # shipped: still loaded
        assert found[SENSOR.value] == ("model", model_version_of(trained_model(SENSOR)))
        # shipped but RRF only (ADR-0019 D-2): its bootstrap pointer is not served
        assert found[TRAINING.value] == ("rrf", None)
        assert reranker.model_version(TRAINING) is None
        assert found[SCENE.value] == ("rrf", None)  # fallback: model files exist, not served
        assert reranker.model_version(SCENE) is None
        assert _skips(body) == {**MINING_SKIP, **DEFAULT_SKIPS}
        skipped = {m["profile"]: m for m in body["serving"]["reranker"]["skipped_models"]}
        # the reason of configs/ltr/ship.yaml
        assert "Tier 1 MRR delta" in skipped[SCENE.value]["reason"]
        served = client.post("/v1/search", json={**FILTERS, "profile": SCENE.value})
        assert served.status_code == 200 and served.json()["model_version"] is None


def test_a_fallback_profile_with_fresh_gate_evidence_serves_its_model(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SCENE, evidence=gate_evidence())
    _app, client = serve(settings)
    with client:
        body = health(client)
        version = model_version_of(trained_model(SCENE))
        assert modes(body)[SCENE.value] == ("model", version)
        ship = body["serving"]["reranker"]["ship"]
        assert ship["promoted_fallback"] == [SCENE.value] and ship["demoted"] == []
        assert SCENE.value not in _skips(body)
        r = client.post("/v1/search", json={**FILTERS, "profile": SCENE.value})
        assert r.json()["model_version"] == version


def test_health_lists_shipped_and_fallback_profiles_with_reasons(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    export(settings, SENSOR)
    _app, client = serve(settings)
    with client:
        ship = health(client)["serving"]["reranker"]["ship"]
    assert ship["status"] == "ok" and ship["error"] is None
    assert ship["shipped"] == ["sensor_anomaly_debug", "training_data_mining"]
    reasons = {f["profile"]: f["reason"] for f in ship["rrf_fallback"]}
    assert set(reasons) == {"scene_discovery", "sim_config_match"}
    assert all(reasons.values())


def test_a_fallback_profile_still_logs_features_in_rrf_order(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SENSOR)
    promote(settings, SCENE)
    _app, client = serve(settings)
    with client:
        r = client.post("/v1/search", json={**FILTERS, "profile": SCENE.value})
        assert r.status_code == 200, r.text
        assert r.json()["model_version"] is None
        body = health(client)
        assert body["serving"]["reranker"]["stats"]["rrf_queries"] == 1
        assert body["serving"]["reranker"]["stats"]["model_queries"] == 0
        assert body["serving"]["logger"]["enabled"] is True
        assert body["serving"]["logger"]["enqueued"] >= 1
    assert (settings.data_dir / "logs" / "search").is_dir()


def test_a_ship_config_override_decides_which_profiles_serve(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    promote(settings, SCENE)
    config = ApiConfig(ltr=LtrServingConfig(ship_config=AllShipped()))
    _app, client = serve(settings, config)
    with client:
        body = health(client)
        assert modes(body)[SCENE.value][0] == "model"
        skipped = body["serving"]["reranker"]["skipped_models"]
        assert {m["profile"]: m["code"] for m in skipped} == {  # shipped here, never promoted
            p.value: "rrf_only" if p is TRAINING else "not_promoted"
            for p in RankingProfile
            if p is not SCENE
        }
        assert body["serving"]["reranker"]["ship"]["rrf_fallback"] == []
        assert body["serving"]["reranker"]["ship"]["serving_model"] == [SCENE.value]


def test_a_ship_file_override_is_read_and_its_reasons_are_reported(
    settings: Settings, fake_dtw: FakeDtw, tmp_path: Path
) -> None:
    ship = _ship_yaml(
        tmp_path / "ship.yaml",
        shipped=["scene_discovery", "sim_config_match"],
        fallback={
            "sensor_anomaly_debug": FALLBACK_REASON,
            "training_data_mining": "not now",
        },
    )
    promote(settings, SENSOR)
    promote(settings, SCENE)
    config = ApiConfig(ltr=LtrServingConfig(ship_config_path=ship))
    _app, client = serve(settings, config)
    with client:
        body = health(client)
        found = modes(body)
        assert found[SENSOR.value] == ("rrf", None) and found[SCENE.value][0] == "model"
        skipped = {
            m["profile"]: (m["code"], m["reason"])
            for m in body["serving"]["reranker"]["skipped_models"]
        }
        assert skipped[SENSOR.value] == ("rrf_fallback", FALLBACK_REASON)
        assert skipped[TRAINING.value] == ("rrf_only", RRF_ONLY_REASON)  # scope before the file
        assert skipped[SIM.value][0] == "not_promoted"


def _bad_ship_missing(tmp_path: Path) -> Path:
    return tmp_path / "does-not-exist.yaml"


def _bad_ship_unparseable(tmp_path: Path) -> Path:
    path = tmp_path / "ship.yaml"
    path.write_text("version: [unclosed\n  - : :", encoding="utf-8")
    return path


def _bad_ship_invalid(tmp_path: Path) -> Path:
    # a valid YAML file that breaks the contract: no profile is shipped, one is not covered
    return _ship_yaml(
        tmp_path / "ship.yaml", shipped=[], fallback={"scene_discovery": FALLBACK_REASON}
    )


def _bad_ship_unknown_key(tmp_path: Path) -> Path:
    path = _ship_yaml(
        tmp_path / "ship.yaml",
        shipped=["sensor_anomaly_debug", "training_data_mining"],
        fallback={"scene_discovery": "x", "sim_config_match": "y"},
    )
    path.write_text(path.read_text(encoding="utf-8") + "surprise: 1\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "make_bad",
    [_bad_ship_missing, _bad_ship_unparseable, _bad_ship_invalid, _bad_ship_unknown_key],
)
def test_a_bad_ship_config_serves_no_model_for_any_profile_and_never_stops_startup(
    settings: Settings,
    fake_dtw: FakeDtw,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    make_bad: Callable[[Path], Path],
) -> None:
    for profile in (SENSOR, TRAINING):
        promote(settings, profile)
    config = ApiConfig(ltr=LtrServingConfig(ship_config_path=make_bad(tmp_path)))
    app, client = serve(settings, config)
    with caplog.at_level("WARNING"), client:
        assert type(orchestrator_of(app).reranker) is LTRReranker  # still logs, serves RRF
        body = health(client)
        assert {m for m, _ in modes(body).values()} == {"rrf"}
        reranker = body["serving"]["reranker"]
        assert {m["profile"]: m["code"] for m in reranker["skipped_models"]} == {
            p.value: "rrf_only" if p is TRAINING else "ship_config" for p in RankingProfile
        }
        assert reranker["ship"]["status"] == "unavailable" and reranker["ship"]["error"]
        assert reranker["ship"]["shipped"] == [] and reranker["ship"]["rrf_fallback"] == []
        assert "no model is served" in reranker["note"]
        assert any("ship config unavailable" in w for w in body["warnings"])
        assert str(tmp_path) not in json.dumps(body)  # no absolute path leaks
        r = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        assert r.status_code == 200 and r.json()["model_version"] is None
    assert any(
        "ship config unavailable" in rec.getMessage() and rec.levelname == "WARNING"
        for rec in caplog.records
    )


def test_a_bad_ship_config_without_models_keeps_the_identity_reranker_and_reports_it(
    settings: Settings, fake_dtw: FakeDtw, tmp_path: Path
) -> None:
    config = ApiConfig(ltr=LtrServingConfig(ship_config_path=_bad_ship_missing(tmp_path)))
    app, client = serve(settings, config)
    with client:
        assert type(orchestrator_of(app).reranker) is IdentityReranker
        ship = health(client)["serving"]["reranker"]["ship"]
        assert ship["status"] == "unavailable"


# ------------------------------------------------------- the loaded state of the shipped profiles
def _ship_state(body: dict[str, Any]) -> tuple[list[str], dict[str, str]]:
    ship = body["serving"]["reranker"]["ship"]
    return ship["serving_model"], {f["profile"]: f["reason"] for f in ship["shipped_rrf"]}


def _skips(body: dict[str, Any]) -> dict[str, str]:
    return {m["profile"]: m["code"] for m in body["serving"]["reranker"]["skipped_models"]}


@pytest.mark.parametrize("enabled", [None, True])
def test_shipped_profiles_without_any_model_are_reported_as_rrf(
    settings: Settings,
    fake_dtw: FakeDtw,
    caplog: pytest.LogCaptureFixture,
    enabled: bool | None,
) -> None:
    config = ApiConfig(ltr=LtrServingConfig(enabled=enabled))
    _app, client = serve(settings, config)
    with caplog.at_level("WARNING"), client:
        body = health(client)
    served, unserved = _ship_state(body)
    assert served == [] and set(unserved) == {SENSOR.value, TRAINING.value}
    assert "no promoted pointer" in unserved[SENSOR.value]
    assert unserved[TRAINING.value] == RRF_ONLY_REASON
    assert _skips(body) == {SENSOR.value: "not_promoted", **MINING_SKIP, **DEFAULT_SKIPS}
    messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    for profile in (SENSOR, TRAINING):
        assert any(f"shipped profile {profile.value} serves the RRF" in m for m in messages)


def test_the_loaded_state_separates_served_failed_and_fallback_profiles(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    _corrupt(promote(settings, SENSOR))
    promote(settings, TRAINING)
    promote(settings, SIM)
    promote(settings, SCENE)
    config = ApiConfig(ltr=LtrServingConfig(ship_config=Shipping(SENSOR, TRAINING, SIM)))
    _app, client = serve(settings, config)
    with client:
        body = health(client)
    served, unserved = _ship_state(body)
    assert served == [SIM.value] and list(unserved) == [SENSOR.value, TRAINING.value]
    assert unserved[TRAINING.value] == RRF_ONLY_REASON
    assert _skips(body) == {
        SCENE.value: "rrf_fallback",
        SENSOR.value: "pointer_invalid",
        **MINING_SKIP,
    }


def test_a_broken_reranker_config_reports_every_shipped_profile_as_rrf(
    settings: Settings, fake_dtw: FakeDtw, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote(settings, SENSOR)

    def broken() -> None:
        raise RankerConfigError("unknown key in '/Users/John Doe/My Repo/configs/ltr/ranker.yaml'")

    monkeypatch.setattr("robosearch.api.serving.load_ranker_config", broken)
    _app, client = serve(settings)
    with client:
        r = client.get("/v1/health")
    body = r.json()
    served, unserved = _ship_state(body)
    assert served == [] and set(unserved) == {SENSOR.value, TRAINING.value}
    # mining stays rrf_only whatever happened to the wiring (ADR-0019 D-2)
    assert _skips(body) == {SENSOR.value: "ltr_unavailable", **MINING_SKIP}
    # the promotion block reports what is really loaded: nothing
    status = {p["profile"]: p for p in body["serving"]["promotion"]}[SENSOR.value]
    assert status["served"]["model_version"] is None
    assert status["served"]["skip_code"] == "ltr_unavailable"
    assert status["served"]["fresh_status"] is None
    for leak in ("/Users", "Doe", "My Repo", "ranker.yaml"):
        assert leak not in r.text, leak


def test_a_log_only_reranker_is_not_reported_as_serving_its_models(
    settings: Settings, fake_dtw: FakeDtw, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote(settings, SENSOR)
    promote(settings, TRAINING)
    log_only = load_ranker_config().model_copy(update={"log_only": True})
    monkeypatch.setattr("robosearch.api.serving.load_ranker_config", lambda: log_only)
    _app, client = serve(settings)
    with client:
        body = health(client)
    served, unserved = _ship_state(body)
    assert served == [] and set(unserved) == {SENSOR.value, TRAINING.value}
    assert "log_only" in unserved[SENSOR.value]
    assert unserved[TRAINING.value] == RRF_ONLY_REASON  # never loaded (ADR-0019 D-2)
    # the sensor model IS loaded; it just does not order results
    assert _skips(body) == {**MINING_SKIP, **DEFAULT_SKIPS}
    assert {m for m, _ in modes(body).values()} == {"rrf"}
    status = {p["profile"]: p for p in body["serving"]["promotion"]}[SENSOR.value]
    assert status["served"]["model_version"] is None and status["served"]["skip_code"] is None
    assert "log_only" in status["served"]["reason"]


@pytest.mark.parametrize("quote", ["'", ""], ids=["quoted", "unquoted"])
def test_a_ship_config_error_naming_a_path_with_spaces_never_leaks_into_health(
    settings: Settings,
    fake_dtw: FakeDtw,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quote: str,
) -> None:
    promote(settings, SENSOR)
    target = tmp_path / "John Doe" / "My Repo" / "configs" / "ltr" / "ship.yaml"

    def broken(path: object = None) -> None:
        del path
        raise OSError(f"cannot read {quote}{target}{quote}")

    monkeypatch.setattr("robosearch.api.serving.load_ship_config", broken)
    _app, client = serve(settings)
    with client:
        r = client.get("/v1/health")
    assert r.status_code == 200
    assert r.json()["serving"]["reranker"]["ship"]["error"] == (
        f"OSError: cannot read {quote}<path>{quote}"
    )
    for leak in (str(tmp_path), "John", "Doe", "My Repo", "configs/ltr"):
        assert leak not in r.text, leak


def test_no_ltr_reports_no_ship_block(settings: Settings, fake_dtw: FakeDtw) -> None:
    promote(settings, SENSOR)
    _app, client = serve(settings, ApiConfig(ltr=LtrServingConfig(enabled=False)))
    with client:
        assert health(client)["serving"]["reranker"]["ship"] is None


# --------------------------------------------------------------- stale / corrupt / rejected models
def _stale(directory: Path) -> None:
    """Rewrite a model dir as an INTACT artifact of another FEATURE_SPEC (everything resealed)."""
    manifest = load_manifest(directory)
    sidecar = json.loads((directory / "model.json").read_text(encoding="utf-8"))
    sidecar["feature_spec_hash"] = "f" * 64
    sidecar_bytes = (json.dumps(sidecar, sort_keys=True, indent=2) + "\n").encode("utf-8")
    fields = manifest.model_dump(mode="json")
    fields.pop("manifest_sha256")
    fields["feature_spec_hash"] = "f" * 64
    fields["sidecar_sha256"] = hashlib.sha256(sidecar_bytes).hexdigest()
    (directory / "model.json").write_bytes(sidecar_bytes)
    (directory / "manifest.json").write_text(
        ModelManifest.sealed(**fields).to_json(), encoding="utf-8"
    )


def _corrupt(directory: Path) -> None:
    text = (directory / "model.txt").read_text(encoding="utf-8")
    (directory / "model.txt").write_text(text + "\n# tampered\n", encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "detail"),
    [(_stale, "StaleModelError"), (_corrupt, "integrity check")],
    ids=["stale", "corrupt"],
)
def test_a_stale_or_corrupt_model_is_skipped_reported_and_never_stops_startup(
    settings: Settings,
    fake_dtw: FakeDtw,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    damage: Callable[[Path], None],
    detail: str,
) -> None:
    directory = export(settings, SENSOR)
    if damage is _stale:  # an intact artifact of another FEATURE_SPEC, named by the pointer
        damage(directory)
        point(settings, SENSOR, model_block(directory))
    else:  # altered after the pointer was written
        point(settings, SENSOR, model_block(directory))
        damage(directory)
    promote(settings, SCENE, evidence=gate_evidence())  # a fallback profile under a fresh PASS
    app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        reranker = orchestrator_of(app).reranker
        assert type(reranker) is LTRReranker
        body = health(client)
        found = modes(body)
        assert found[SENSOR.value] == ("rrf", None)  # the bad model is not served
        assert found[SCENE.value][0] == "model"  # the good one still is
        assert _skips(body) == {
            SENSOR.value: "pointer_invalid",
            **MINING_SKIP,
            SIM.value: "rrf_fallback",
        }
        [skipped] = [
            m for m in body["serving"]["reranker"]["skipped_models"] if m["profile"] == SENSOR.value
        ]
        assert detail in skipped["reason"] and str(tmp_path) not in json.dumps(body)
        assert any(
            SENSOR.value in r.getMessage() and "skipping" in r.getMessage() for r in caplog.records
        )
        # the profile of the bad model still answers (RRF order), the good one reports its version
        bad = client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        good = client.post("/v1/search", json={**FILTERS, "profile": SCENE.value})
        assert bad.status_code == 200 and bad.json()["model_version"] is None
        assert good.status_code == 200 and good.json()["model_version"] == found[SCENE.value][1]


def test_the_reason_of_a_skipped_model_never_carries_an_absolute_path(
    settings: Settings, fake_dtw: FakeDtw, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote(settings, SENSOR)

    def boom(directory: Path) -> None:
        raise OSError(f"cannot open {directory}/model.txt (file:///Users/someone/data/models)")

    monkeypatch.setattr("robosearch.ltr._promotion.resolve.load_model_dir", boom)
    _app, client = serve(settings)
    with client:
        body = health(client)
        assert _skips(body)[SENSOR.value] == "pointer_invalid"
        for leak in (str(settings.data_dir), "/Users", "file:"):
            assert leak not in json.dumps(body)


def test_a_model_the_reranker_rejects_is_skipped_too(
    settings: Settings, fake_dtw: FakeDtw, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Picky(LTRReranker):
        def __init__(self, models: dict[RankingProfile, TrainedModel], **kwargs: Any) -> None:
            if SCENE in models:
                raise RankerConfigError(f"refusing the model under {tmp_path}/models")
            super().__init__(models=models, **kwargs)

    monkeypatch.setattr("robosearch.api.serving.LTRReranker", Picky)
    promote(settings, SENSOR)
    promote(settings, SCENE, evidence=gate_evidence())
    _app, client = serve(settings)
    with client:
        body = health(client)
        found = modes(body)
        assert found[SENSOR.value][0] == "model" and found[SCENE.value] == ("rrf", None)
        assert _skips(body) == {SCENE.value: "rejected", **MINING_SKIP, SIM.value: "rrf_fallback"}
        status = {p["profile"]: p for p in body["serving"]["promotion"]}[SCENE.value]
        assert status["served"]["model_version"] is None
        assert status["served"]["skip_code"] == "rejected"
        assert str(tmp_path) not in json.dumps(body)


def test_a_broken_reranker_config_disables_ltr_without_stopping_the_app(
    settings: Settings,
    fake_dtw: FakeDtw,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    promote(settings, SENSOR)

    def broken() -> None:
        raise RankerConfigError("unknown key in /Users/someone/configs/ltr/ranker.yaml")

    monkeypatch.setattr("robosearch.api.serving.load_ranker_config", broken)
    closed: list[str] = []
    real_close = FeatureLogger.close

    def spy_close(self: FeatureLogger) -> None:
        closed.append("logger")
        real_close(self)

    monkeypatch.setattr(FeatureLogger, "close", spy_close)
    app, client = serve(settings)
    with client:
        assert type(orchestrator_of(app).reranker) is IdentityReranker
        body = health(client)
        assert "unavailable" in body["serving"]["reranker"]["note"]
        assert "/Users" not in json.dumps(body)
        assert client.post("/v1/search", json=FILTERS).status_code == 200
    assert closed == ["logger"]  # the half-built logger was released, not leaked


def test_an_explicit_reranker_is_the_callers_and_skips_the_ltr_wiring(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    class Tagged(IdentityReranker):
        pass

    promote(settings, SENSOR)
    tagged = Tagged()
    app, client = serve(settings, reranker=tagged)
    with client:
        assert orchestrator_of(app).reranker is tagged
        body = health(client)
        assert body["reranker"] == "Tagged" and body["serving"]["reranker"]["kind"] == "custom"
        assert {m for m, _ in modes(body).values()} == {"custom"}
        assert body["serving"]["reranker"]["skipped_models"] == []
        assert body["serving"]["promotion"] is None
        assert body["serving"]["logger"]["enabled"] is False
        assert fake_dtw.workers_asked  # DTW is wired either way


# ------------------------------------------------------------------------------------------- DTW
def test_dtw_is_built_with_the_settings_workers_and_prewarmed_with_the_index_uris(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    expected = {str(make_doc(i, episode=i).uris.zarr_uri) for i in range(N_DOCS)}
    _app, client = serve(settings)
    with client:
        assert fake_dtw.workers_asked == [settings.workers]
        assert fake_dtw.prewarmed == expected
        dtw = health(client)["serving"]["dtw"]
        assert dtw["enabled"] is True and dtw["cache_entries"] == N_DOCS
        assert dtw["prewarm"]["status"] == "done"
        assert (dtw["prewarm"]["episodes"], dtw["prewarm"]["cached"]) == (N_DOCS, N_DOCS)


def test_a_failing_prewarm_is_logged_reported_and_never_fatal(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeDtw(fail=True)
    install_dtw(monkeypatch, fake)
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        body = health(client)  # the app is up
        prewarm = body["serving"]["dtw"]["prewarm"]
        assert prewarm["status"] == "failed" and "OSError" in prewarm["reason"]
        assert "/Users" not in json.dumps(body)
        assert client.post("/v1/search", json=FILTERS).status_code == 200
    assert any("prewarm failed" in r.getMessage() for r in caplog.records)


def test_a_slow_prewarm_never_blocks_readiness_for_longer_than_the_configured_wait(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    fake = FakeDtw(block=release)
    install_dtw(monkeypatch, fake)
    config = ApiConfig(dtw=DtwServingConfig(prewarm_wait_sec=0.2))
    app, client = serve(settings, config)
    started = time.perf_counter()
    try:
        with client:
            assert time.perf_counter() - started < 10.0  # not the 30 s the prewarm would take
            assert health(client)["serving"]["dtw"]["prewarm"]["status"] == "running"
            assert client.post("/v1/search", json=FILTERS).status_code == 200
            release.set()  # let the thread finish so the lifespan exit joins it at once
    finally:
        release.set()
    assert app.state.robosearch.services is None


def test_the_prewarm_can_be_switched_off_and_dtw_can_be_disabled(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    _app, client = serve(settings, ApiConfig(dtw=DtwServingConfig(prewarm=False)))
    with client:
        assert fake_dtw.prewarm_calls == []
        dtw = health(client)["serving"]["dtw"]
        assert dtw["enabled"] is True and dtw["prewarm"] == {
            "status": "off",
            "episodes": 0,
            "cached": 0,
            "seconds": 0.0,
            "reason": None,
        }
    _app2, client2 = serve(settings, ApiConfig(dtw=DtwServingConfig(enabled=False)))
    with client2:
        dtw2 = health(client2)["serving"]["dtw"]
        assert dtw2 == {"enabled": False, "cache_entries": 0, "prewarm": None}
        assert len(fake_dtw.workers_asked) == 1  # the second app built no DTW


def test_the_dtw_hook_reaches_the_orchestrator(settings: Settings, fake_dtw: FakeDtw) -> None:
    wave = [[0.0] * 9 + [float(i % 7) * 10.0] + [0.0] * 6 for i in range(40)]
    _app, client = serve(settings)
    with client:
        r = client.post("/v1/search", json={"example_waveform": wave, "top_k": 5})
        assert r.status_code == 200, r.text
    assert fake_dtw.attach_calls == 1


def test_prewarm_is_cancelled_between_chunks_when_the_app_shuts_down(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    fake = FakeDtw(block=release)
    install_dtw(monkeypatch, fake)
    monkeypatch.setattr("robosearch.api.serving._PREWARM_CHUNK", 1)  # one episode per chunk
    config = ApiConfig(dtw=DtwServingConfig(prewarm_wait_sec=0.1))
    _app, client = serve(settings, config)
    with client:
        assert (
            health(client)["serving"]["dtw"]["prewarm"]["status"] == "running"
        )  # stuck in chunk 1
        threading.Timer(0.5, release.set).start()  # frees chunk 1 after the shutdown began
    # shutdown set the cancel flag first: chunks 2..N never start (without it all N would run)
    assert len(fake.prewarm_calls) == 1
    assert fake.clears == 1


# ----------------------------------------------------------------------------- shutdown order
def test_shutdown_closes_orchestrator_then_reranker_then_logger_then_dtw(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote(settings, SENSOR)
    events: list[str] = []

    class SpyDtw(FakeDtw):
        def clear_cache(self) -> None:
            events.append("dtw")
            super().clear_cache()

    spy = SpyDtw()
    install_dtw(monkeypatch, spy)

    real_orchestrator = SearchOrchestrator.close
    real_reranker = LTRReranker.close
    real_logger = FeatureLogger.close

    def close_orchestrator(self: SearchOrchestrator) -> None:
        events.append("orchestrator")
        real_orchestrator(self)

    def close_reranker(self: LTRReranker) -> None:
        events.append("reranker")
        real_reranker(self)

    def close_logger(self: FeatureLogger) -> None:
        events.append("logger")
        real_logger(self)

    monkeypatch.setattr(SearchOrchestrator, "close", close_orchestrator)
    monkeypatch.setattr(LTRReranker, "close", close_reranker)
    monkeypatch.setattr(FeatureLogger, "close", close_logger)
    _app, client = serve(settings)
    with client:
        assert client.post("/v1/search", json=FILTERS).status_code == 200
        assert events == []
    assert [e for e in events if e in {"orchestrator", "reranker", "logger", "dtw"}] == [
        "orchestrator",
        "reranker",
        "logger",
        "dtw",
    ]
    assert events.count("reranker") == 1 and events.count("logger") == 1


def test_the_reranker_flushes_its_pending_log_before_the_logger_closes(
    settings: Settings, fake_dtw: FakeDtw
) -> None:
    """Closing in the right order means the log of a finalized query is on disk after shutdown."""
    promote(settings, SENSOR)
    _app, client = serve(settings)
    with client:
        assert (
            client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value}).status_code == 200
        )
    parts = sorted((settings.data_dir / "logs" / "search").rglob("*.parquet"))
    kinds = {p.parent.parent.name for p in parts}
    assert {"queries", "features"} <= kinds


# --------------------------------------------------------------------------------------- health
def test_health_block_reports_counters_without_any_path(
    settings: Settings, fake_dtw: FakeDtw, tmp_path: Path
) -> None:
    promote(settings, SENSOR)
    _app, client = serve(settings)
    with client:
        client.post("/v1/search", json={**FILTERS, "profile": SENSOR.value})
        r = client.get("/v1/health")
        body = r.json()
        serving = body["serving"]
        assert set(serving) == {
            "reranker",
            "dtw",
            "logger",
            "feedback",
            "log_mirror",
            "promotion",
        }
        assert serving["log_mirror"]["configured"] is False
        assert serving["feedback"]["enabled"] is True
        assert serving["feedback"]["usable_for_training"] is True
        assert set(serving["logger"]) == {
            "enabled",
            "enqueued",
            "written",
            "dropped",
            "errors",
            "partitions",
        }
        assert serving["reranker"]["stats"]["model_queries"] == 1
        assert serving["dtw"]["cache_entries"] == N_DOCS
        for forbidden in (str(tmp_path), "/Users", "/tmp", "file:"):
            assert forbidden not in r.text, forbidden


def test_a_degraded_app_has_no_serving_block(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path / "empty"), media_roots=[])
    with TestClient(app) as client:
        r = client.get("/v1/health")
        assert r.status_code == 503 and r.json()["serving"] is None


# ------------------------------------------------------------------------------ helpers / config
def test_episode_uris_fetches_one_segment_per_episode_and_honours_the_cap() -> None:
    docs = [doc(i, episode=i // 2) for i in range(6)]  # 3 episodes x 2 segments
    ids = [d.segment_id for d in docs]
    backend: FakeBackend = make_backend(docs, script={"param_only": hits(*ids)})
    found = episode_uris(backend, max_episodes=10)
    assert len(found) == 3 and found == sorted(found)
    assert sum(len(batch) for batch in backend.fetched) == 3  # not 6
    assert len(episode_uris(backend, max_episodes=2)) == 2
    assert episode_uris(make_backend([]), max_episodes=5) == []


def test_prewarm_handle_reports_done_and_is_idempotent_to_stop(settings: Settings) -> None:
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(settings.index_dir / "default"),
        mock_manifest(),
    )
    try:
        dtw = FakeDtw()
        handle = PrewarmHandle(dtw, backend, DtwServingConfig(prewarm_max_episodes=2)).start()
        assert handle.wait(10.0)
        report = handle.report()
        assert (report.status, report.episodes, report.cached) == ("done", 2, 2)
        handle.stop()
        handle.stop()
    finally:
        backend.close()


def test_serving_config_validation() -> None:
    with pytest.raises(ValueError, match="prewarm_wait_sec"):
        DtwServingConfig(prewarm_wait_sec=-1.0)
    with pytest.raises(ValueError, match="prewarm_wait_sec"):
        DtwServingConfig(prewarm_wait_sec=float("nan"))
    with pytest.raises(ValueError, match="prewarm_max_episodes"):
        DtwServingConfig(prewarm_max_episodes=0)
    with pytest.raises(ValueError, match="workers"):
        DtwServingConfig(workers=0)
    with pytest.raises(ValueError, match="max_clip_bytes"):
        ExampleApiConfig(max_clip_bytes=0)
    default = ApiConfig()
    assert default.ltr.enabled is None and default.ltr.log is True
    assert default.dtw.prewarm is True and default.dtw.enabled is True


# --------------------------------------------------------------- OpenMP (torch + LightGBM) check
def _fake_find_spec(name: str) -> object:
    return object()  # "torch is installed", without importing it


@pytest.mark.parametrize(
    ("env", "modules", "torch_installed", "expect_message"),
    [
        ({}, {"lightgbm": 1}, True, True),  # unset: unsafe
        ({"OMP_NUM_THREADS": "8"}, {"lightgbm": 1}, True, True),
        ({"OMP_NUM_THREADS": "1"}, {"lightgbm": 1}, True, False),
        ({"OMP_NUM_THREADS": " 1 "}, {"lightgbm": 1}, True, False),
        ({}, {"lightgbm": 1, "torch": 1}, False, True),  # torch already loaded
        ({}, {"lightgbm": 1}, False, False),  # no torch in this environment
        ({}, {}, True, False),  # LightGBM not loaded
    ],
)
def test_omp_conflict_message_only_when_both_libraries_meet_without_one_thread(
    env: dict[str, str], modules: dict[str, int], torch_installed: bool, expect_message: bool
) -> None:
    message = omp_conflict_message(env, modules, torch_installed=torch_installed)
    assert (message is not None) is expect_message
    if message is not None:
        assert "\n" not in message and "OMP_NUM_THREADS=1" in message


def test_wire_ltr_logs_a_clear_error_instead_of_crashing_when_omp_is_not_pinned(
    settings: Settings,
    fake_dtw: FakeDtw,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    promote(settings, SENSOR)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr("robosearch.api.serving.find_spec", _fake_find_spec)
    app, client = serve(settings)
    with caplog.at_level("ERROR"), client:
        assert type(orchestrator_of(app).reranker) is LTRReranker  # still serves
        note = health(client)["serving"]["reranker"]["note"]
    assert "OMP_NUM_THREADS=4" in note
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("OMP_NUM_THREADS=4" in m and "OMP Error" in m for m in errors)


def test_wire_ltr_is_silent_when_omp_is_pinned(
    settings: Settings,
    fake_dtw: FakeDtw,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    promote(settings, SENSOR)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr("robosearch.api.serving.find_spec", _fake_find_spec)
    _app, client = serve(settings)
    with caplog.at_level("ERROR"), client:
        assert health(client)["serving"]["reranker"]["note"] is None
    assert not [r for r in caplog.records if "OMP" in r.getMessage()]
