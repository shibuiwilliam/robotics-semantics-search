"""Serving scope of ADR-0019 D-2: ``training_data_mining`` serves the default quality filter plus
RRF whatever its ship config and pointer say (skip code ``rrf_only``).

Real pointers (the production writer), real exported models, the real resolver, rerankers and
feature log over a tiny mock-tier index in a tmp data directory; only the DTW object is a fake.
The served profile settings are read through the real ``configs/search/profiles.yaml``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, LtrServingConfig
from robosearch.api.models import ModelSkipCode
from robosearch.ltr._promotion.pointer import Override, RestoredModel
from robosearch.ltr.feature_logger import load_logger_config, read_feature_logs, read_query_log
from robosearch.ltr.promotion import RRF_ONLY_REASON
from robosearch.ltr.ranker import LTRReranker, RankerConfigError
from robosearch.schemas import RRF_ONLY_PROFILES, RangeFilter, RankingProfile
from robosearch.search.orchestrator import SearchOrchestrator
from robosearch.settings import Settings
from tests.integration.contract_support import make_doc
from tests.unit.api.feedback_support import LOCAL_URL
from tests.unit.api.phase3_support import (
    EVAL_SET,
    RUN_ID,
    SENSOR,
    TRAINING,
    FakeDtw,
    demotion,
    export,
    install_dtw,
    make_settings,
    model_block,
    point,
    previous_of,
    promote,
)

pytestmark = pytest.mark.unit

MINING_FILTERS = (
    RangeFilter(field="params.task_success", eq=True),
    RangeFilter(field="params.physics_stability_score", gte=0.8),
)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    install_dtw(monkeypatch, FakeDtw())
    return make_settings(tmp_path)


def serve(settings: Settings, config: ApiConfig | None = None) -> tuple[Any, TestClient]:
    app = create_app(settings, media_roots=[], config=config)
    return app, TestClient(app, base_url=LOCAL_URL)  # a loopback Host: searches are recorded


def health(client: TestClient) -> dict[str, Any]:
    r = client.get("/v1/health")
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    return body


def skipped(body: dict[str, Any]) -> dict[str, tuple[str, str]]:
    return {
        m["profile"]: (m["code"], m["reason"])
        for m in body["serving"]["reranker"]["skipped_models"]
        if m["arm"] == "served"
    }


def status_of(body: dict[str, Any], profile: RankingProfile) -> dict[str, Any]:
    return next(e for e in body["serving"]["promotion"] if e["profile"] == profile.value)


def mining_search(client: TestClient) -> dict[str, Any]:
    r = client.post("/v1/search", json={"query": "grasp", "profile": TRAINING.value, "top_k": 10})
    assert r.status_code == 200, r.text
    out: dict[str, Any] = r.json()
    return out


def orchestrator_of(app: Any) -> SearchOrchestrator:
    orch = app.state.robosearch.services.orchestrator
    assert isinstance(orch, SearchOrchestrator)
    return orch


def test_the_scope_is_the_adr_0019_constant_and_a_health_skip_code() -> None:
    assert frozenset({TRAINING}) == RRF_ONLY_PROFILES
    assert "rrf_only" in ModelSkipCode.__args__
    assert RRF_ONLY_REASON == "ADR-0019: default quality filter plus RRF"


# ---------------------------------------------------------------------- mining serves RRF (D-2)
def _bootstrap(settings: Settings) -> None:
    promote(settings, TRAINING)  # a shipped profile with a valid bootstrap pointer


def _restored(settings: Settings) -> None:
    """What `rollback --restore-demoted` would have left: the demoted model served again."""
    block = model_block(export(settings, TRAINING))
    restored = RestoredModel(
        model_sha256=block.model_sha256, rrf_verdict="FAIL", eval_set_id=EVAL_SET, run_id=RUN_ID
    )
    point(
        settings,
        TRAINING,
        block,
        override=Override(kind="restored_failed_model", restored=(restored,)),
    )


@pytest.mark.parametrize("make_pointer", [_bootstrap, _restored], ids=["bootstrap", "restored"])
def test_mining_serves_rrf_with_a_model_pointer(
    settings: Settings,
    make_pointer: Callable[[Settings], None],
    caplog: pytest.LogCaptureFixture,
) -> None:
    make_pointer(settings)
    promote(settings, SENSOR)  # the other shipped profile still serves its model
    app, client = serve(settings)
    with caplog.at_level(logging.INFO, logger="robosearch.api.serving"), client:
        reranker = orchestrator_of(app).reranker
        assert isinstance(reranker, LTRReranker)
        assert reranker.model_version(TRAINING) is None
        assert reranker.model_version(SENSOR) is not None
        assert mining_search(client)["model_version"] is None
        body = health(client)
    modes = {m["profile"]: m["mode"] for m in body["serving"]["reranker"]["profiles"]}
    assert modes[TRAINING.value] == "rrf" and modes[SENSOR.value] == "model"
    assert skipped(body)[TRAINING.value] == ("rrf_only", RRF_ONLY_REASON)
    entry = status_of(body, TRAINING)
    assert entry["served"]["skip_code"] == "rrf_only"
    assert entry["served"]["reason"] == RRF_ONLY_REASON
    assert entry["served"]["model_version"] is None and entry["served"]["fresh_status"] is None
    assert entry["pointer"] == "ok"
    ship = body["serving"]["reranker"]["ship"]
    assert TRAINING.value in ship["shipped"]  # ship.yaml stays the G3 record
    assert TRAINING.value not in ship["serving_model"]
    assert {f["profile"]: f["reason"] for f in ship["shipped_rrf"]} == {
        TRAINING.value: RRF_ONLY_REASON
    }
    # the startup log carries the code and the reason
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        TRAINING.value in m and "rrf_only" in m and RRF_ONLY_REASON in m for m in messages
    ), messages
    assert any(
        f"shipped profile {TRAINING.value} serves the RRF order: {RRF_ONLY_REASON}" in m
        for m in messages
    )


def _ship_missing(tmp_path: Path) -> Path:
    return tmp_path / "does-not-exist.yaml"


def _ship_unparseable(tmp_path: Path) -> Path:
    path = tmp_path / "ship.yaml"
    path.write_text("version: [unclosed\n  - : :", encoding="utf-8")
    return path


@pytest.mark.parametrize("make_bad", [_ship_missing, _ship_unparseable], ids=["missing", "garbage"])
def test_mining_serves_rrf_only_with_an_unreadable_ship_config(
    settings: Settings, tmp_path: Path, make_bad: Callable[[Path], Path]
) -> None:
    promote(settings, TRAINING)
    promote(settings, SENSOR)
    config = ApiConfig(ltr=LtrServingConfig(ship_config_path=make_bad(tmp_path)))
    _app, client = serve(settings, config)
    with client:
        assert mining_search(client)["model_version"] is None
        body = health(client)
    codes = {p: code for p, (code, _) in skipped(body).items()}
    assert codes == {
        p.value: ("rrf_only" if p is TRAINING else "ship_config") for p in RankingProfile
    }
    assert status_of(body, TRAINING)["served"]["skip_code"] == "rrf_only"
    assert body["serving"]["reranker"]["ship"]["status"] == "unavailable"


def test_a_broken_ltr_wiring_still_reports_mining_as_rrf_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    promote(settings, SENSOR)
    promote(settings, TRAINING)

    def broken() -> None:
        raise RankerConfigError("unknown key")

    monkeypatch.setattr("robosearch.api.serving.load_ranker_config", broken)
    _app, client = serve(settings)
    with client:
        body = health(client)
    codes = {p: code for p, (code, _) in skipped(body).items()}
    assert codes[TRAINING.value] == "rrf_only"
    assert codes[SENSOR.value] == "ltr_unavailable"
    assert status_of(body, TRAINING)["served"]["skip_code"] == "rrf_only"


def test_health_and_the_startup_log_still_show_the_recorded_mining_demotion(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    block = model_block(export(settings, TRAINING))
    point(settings, TRAINING, None, demotions=(demotion(block),), previous=previous_of(block))
    _app, client = serve(settings)
    with caplog.at_level("WARNING"), client:
        body = health(client)
    entry = status_of(body, TRAINING)
    assert entry["served"]["skip_code"] == "rrf_only"  # scope first: not "demoted"
    assert entry["demoted"] is True
    assert entry["demotion"] == {
        "role": "served",
        "version": block.version,
        "verdict": "FAIL",
        "eval_set_id": EVAL_SET,
        "run_id": RUN_ID,
    }
    assert any(w.startswith(f"{TRAINING.value}: demoted to RRF") for w in entry["warnings"])
    assert body["serving"]["reranker"]["ship"]["demoted"] == [TRAINING.value]
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(f"{TRAINING.value}: demoted to RRF" in m and RUN_ID in m for m in warned)


def test_feature_logging_continues_for_mining(settings: Settings) -> None:
    promote(settings, TRAINING)
    _app, client = serve(settings)
    with client:
        found = mining_search(client)
        assert found["hits"], found
        assert health(client)["serving"]["logger"]["enabled"] is True
    root = settings.data_dir / load_logger_config().log_root
    [record] = read_query_log(root, query_ids=[found["query_id"]])
    assert record.model_version is None
    rows = read_feature_logs(root, query_ids=[found["query_id"]])
    assert {row.candidate_id for row in rows} >= {h["segment_id"] for h in found["hits"]}
    assert {row.ranking_profile for row in rows} == {TRAINING}
    assert {row.model_version for row in rows} == {None}
    assert all(row.features for row in rows)


# ------------------------------------------------ the served mining settings are unchanged (D-2)
def test_mining_keeps_its_default_filters_and_mmr_lambda_as_served(
    settings: Settings, tmp_path: Path
) -> None:
    """Pin: ``task_success = true``, ``physics_stability_score >= 0.8`` and ``mmr_lambda`` 0.2,
    read from the orchestrator the default wiring builds over ``configs/search/profiles.yaml``."""
    del settings
    corpus = make_settings(tmp_path / "corpus", n_docs=0)
    from robosearch.index.local_backend import LocalIndexBackendFactory
    from robosearch.schemas import uri_from_local_path
    from tests.unit.api.phase3_support import mock_manifest

    docs = [
        make_doc(0, episode=0),  # clean: success, stability 0.9
        make_doc(1, episode=1, overrides={"params.task_success": False}),
        make_doc(2, episode=2, overrides={"params.physics_stability_score": 0.5}),
        make_doc(3, episode=3, overrides={"params.physics_stability_score": 0.8}),
    ]
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(corpus.index_dir / "default"), mock_manifest(), create=False
    )
    assert backend.feed(docs).n_failed == 0
    backend.close()
    app, client = serve(corpus)
    with client:
        served = orchestrator_of(app).profiles.get(TRAINING)
        assert served.default_filters == MINING_FILTERS
        assert served.mmr_lambda == pytest.approx(0.2)
        hits = mining_search(client)["hits"]
    assert {h["segment_id"] for h in hits} == {docs[0].segment_id, docs[3].segment_id}
