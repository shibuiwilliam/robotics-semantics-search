"""Default wiring of the feedback sink (ADR-0013 D-3, D-5): build, close order, health, real log."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robosearch.api.config import ApiConfig, FeedbackServingConfig, LtrServingConfig
from robosearch.api.state import AppState, build_default_services
from robosearch.ltr.feature_logger import FeatureLogger, load_logger_config, read_feature_logs
from robosearch.ltr.feedback_log import FeedbackLogSink, join_feedback
from robosearch.ltr.ranker import LTRReranker
from robosearch.schemas import FeedbackSink
from robosearch.search.ranker import IdentityReranker
from robosearch.settings import Settings
from tests.unit.api.feedback_support import MemorySink, serving, submission
from tests.unit.api.phase3_support import SENSOR, FakeDtw, install_dtw, make_settings, promote

pytestmark = pytest.mark.unit

FILTERS = {"filters": [{"field": "params.task_success", "eq": True}], "top_k": 10}
SINK_MODULE = "robosearch.ltr.feedback_log"


def install_sink_class(monkeypatch: pytest.MonkeyPatch, factory: object) -> None:
    """Make the default wiring's ``FeedbackLogSink`` import return ``factory``."""
    module = types.ModuleType(SINK_MODULE)
    module.__dict__["FeedbackLogSink"] = factory
    monkeypatch.setitem(sys.modules, SINK_MODULE, module)


def feedback_block(client: TestClient) -> dict[str, Any]:
    r = client.get("/v1/health")
    assert r.status_code == 200, r.text
    block: dict[str, Any] = r.json()["serving"]["feedback"]
    return block


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def wired_sink(client: TestClient) -> FeedbackSink | None:
    app = client.app
    assert isinstance(app, FastAPI)
    state = app.state.robosearch
    assert isinstance(state, AppState) and state.services is not None
    return state.services.feedback


# ------------------------------------------------------------------------------------ build
def test_the_default_wiring_builds_the_sink_over_the_feedback_log_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    built: list[tuple[Path, MemorySink]] = []

    def factory(root: Path, *, on_partition: object = None) -> MemorySink:
        assert on_partition is None  # no log mirror by default (ADR-0016)
        sink = MemorySink()
        built.append((root, sink))
        return sink

    install_sink_class(monkeypatch, factory)
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        [(root, sink)] = built
        assert root == settings.feedback_logs_dir
        assert client.post("/v1/search", json=FILTERS).status_code == 200
        assert len(sink.impression_calls) == 1
        assert sink.closed == 0
        assert feedback_block(client)["stats"] == {"impressions": 1, "events": 0}
    assert sink.closed == 1  # the app owns the sink it built


def test_close_order_is_reranker_then_feature_log_then_feedback_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    promote(settings, SENSOR)
    order: list[str] = []

    class Recording(MemorySink):
        def close(self) -> None:
            order.append("feedback")
            super().close()

    reranker_close = LTRReranker.close
    logger_close = FeatureLogger.close

    def close_reranker(self: LTRReranker) -> None:
        order.append("reranker")
        reranker_close(self)

    def close_logger(self: FeatureLogger, *args: Any, **kwargs: Any) -> None:
        order.append("logger")
        logger_close(self, *args, **kwargs)

    monkeypatch.setattr(LTRReranker, "close", close_reranker)
    monkeypatch.setattr(FeatureLogger, "close", close_logger)

    def recording_sink(root: Path, *, on_partition: object = None) -> MemorySink:
        del root, on_partition
        return Recording()

    install_sink_class(monkeypatch, recording_sink)
    with serving(tmp_path, monkeypatch, sink=None, settings=settings):
        assert order == []
    assert order == ["reranker", "logger", "feedback"]


def test_an_injected_sink_replaces_the_default_one_and_stays_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    built: list[Path] = []
    install_sink_class(monkeypatch, built.append)
    sink = MemorySink()
    with serving(tmp_path, monkeypatch, sink=sink, settings=settings) as client:
        client.post("/v1/search", json=FILTERS)
    assert built == [] and len(sink.impression_calls) == 1 and sink.closed == 0
    assert not settings.feedback_logs_dir.exists()


def test_disabled_feedback_builds_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    built: list[Path] = []
    install_sink_class(monkeypatch, built.append)
    config = ApiConfig(feedback=FeedbackServingConfig(enabled=False))
    with serving(tmp_path, monkeypatch, sink=None, settings=settings, config=config) as client:
        assert client.post("/v1/search", json=FILTERS).status_code == 200
        block = feedback_block(client)
    assert built == [] and not settings.feedback_logs_dir.exists()
    assert block == {
        "enabled": False,
        "usable_for_training": False,
        "note": "feedback is disabled by configuration",
        "stats": None,
        "impression_errors": 0,
        "unrecorded_searches": 0,
    }


@pytest.mark.parametrize("how", ["constructor", "import"])
def test_a_sink_that_cannot_be_built_switches_feedback_off_without_stopping_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings, how: str
) -> None:
    def broken(root: Path, *, on_partition: object = None) -> MemorySink:
        raise OSError(f"unreadable partition {root}/events/part-000001.parquet")

    if how == "constructor":
        install_sink_class(monkeypatch, broken)
    else:
        monkeypatch.setitem(sys.modules, SINK_MODULE, None)  # the import raises ImportError
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        found = client.post("/v1/search", json=FILTERS)
        assert found.status_code == 200 and found.json()["hits"]
        r = client.post("/v1/feedback", json={"events": [submission(1)]})
        assert r.status_code == 503 and r.json()["code"] == "feedback_unavailable"
        block = feedback_block(client)
        assert block["enabled"] is False and block["usable_for_training"] is False
        assert block["note"].startswith("feedback is unavailable")
        assert str(settings.data_dir) not in client.get("/v1/health").text


def test_the_one_shot_wiring_without_a_config_has_no_sink(
    monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    built: list[Path] = []
    install_sink_class(monkeypatch, built.append)
    services = build_default_services(settings)
    try:
        assert services.feedback is None
    finally:
        services.close()
    assert built == []


# ----------------------------------------------------------------------------------- health
@pytest.mark.parametrize(
    ("models", "ltr", "usable"),
    [
        (True, LtrServingConfig(), True),
        (False, LtrServingConfig(enabled=True), True),  # data collection in RRF mode
        (True, LtrServingConfig(log=False), False),
        (True, LtrServingConfig(enabled=False), False),
        (False, LtrServingConfig(), False),  # identity reranker: nothing is logged
    ],
)
def test_health_says_whether_the_feedback_can_be_used_for_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    caplog: pytest.LogCaptureFixture,
    models: bool,
    ltr: LtrServingConfig,
    usable: bool,
) -> None:
    if models:
        promote(settings, SENSOR)
    config = ApiConfig(ltr=ltr)
    with serving(tmp_path, monkeypatch, sink=None, settings=settings, config=config) as client:
        block = feedback_block(client)
    assert block["enabled"] is True  # recorded either way (ADR-0013 D-3)
    assert block["usable_for_training"] is usable
    warned = "cannot be used for training" in caplog.text
    assert warned is not usable
    if usable:
        assert block["note"] is None
    else:
        assert "cannot be used for training" in block["note"]


def test_an_injected_reranker_writes_no_known_feature_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    with serving(
        tmp_path, monkeypatch, sink=None, settings=settings, reranker=IdentityReranker()
    ) as client:
        block = feedback_block(client)
    assert block["enabled"] is True and block["usable_for_training"] is False


def test_health_answers_when_the_sink_counters_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    sink = MemorySink()
    sink.stats_error = RuntimeError("/Users/someone/broken")
    with serving(tmp_path, monkeypatch, sink=sink, settings=settings) as client:
        block = feedback_block(client)
        assert "someone" not in client.get("/v1/health").text
    assert block["enabled"] is True and block["stats"] is None
    assert "counters are unavailable" in block["note"]


# ----------------------------------------------------------------------------- the real log
def test_search_and_feedback_through_the_real_log_survive_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings: Settings
) -> None:
    promote(settings, SENSOR)
    body: dict[str, Any] = {**FILTERS, "profile": SENSOR.value, "top_k": 2}

    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        assert isinstance(wired_sink(client), FeedbackLogSink)
        found = client.post("/v1/search", json=body).json()
        qid = found["query_id"]
        first = submission(1, qid, found["hits"][1]["segment_id"], "play", watched_sec=3.0)
        r = client.post("/v1/feedback", json={"events": [first]})
        assert r.status_code == 200, r.text
        assert [o["status"] for o in r.json()["outcomes"]] == ["accepted"]
        again = client.post("/v1/feedback", json={"events": [first]}).json()
        assert [o["status"] for o in again["outcomes"]] == ["duplicate"]
        assert feedback_block(client)["usable_for_training"] is True

    # a new process on the same data directory: ids and impressions are reloaded
    install_dtw(monkeypatch, FakeDtw())
    with serving(tmp_path, monkeypatch, sink=None, settings=settings) as client:
        second = submission(2, qid, found["hits"][0]["segment_id"])
        r = client.post("/v1/feedback", json={"events": [first, second]})
        assert [o["status"] for o in r.json()["outcomes"]] == ["duplicate", "accepted"]

    search_root = settings.data_dir / load_logger_config().log_root
    joined = join_feedback(settings.feedback_logs_dir, search_root)
    [query] = joined.queries
    assert not joined.excluded and not joined.orphan_events
    assert query.impression.model_version == found["model_version"] is not None
    assert query.query.model_version == found["model_version"]
    assert len(query.events) == 2
    # ADR-0013 D-3: the impression's ranks agree with FeatureLog.rank_displayed
    logged = {
        row.candidate_id: row.rank_displayed
        for row in read_feature_logs(search_root, query_ids=[qid])
        if row.rank_displayed is not None
    }
    assert logged == {item.segment_id: item.rank for item in query.impression.items}
    assert len(logged) == 2
