"""Phase 5 server wiring: the log mirror (ADR-0016), the lexical-scorer binding of the models
(ADR-0014) and the refusal of a remote lake (ADR-0015). The mirror sink is a fake: no server is
contacted. Index, models, pointers, loggers and the shipper are real."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, DtwServingConfig, LtrServingConfig
from robosearch.api.serving import build_serving, wire_mirror
from robosearch.api.state import RemoteLakeError, build_default_services, default_media_roots
from robosearch.index.local_backend import LocalIndexBackend
from robosearch.ltr.ranker import LTRReranker, RankerConfigError
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import (
    LEXICAL_SCORER_TANTIVY,
    LEXICAL_SCORER_VESPA,
    LogEntry,
    LogKind,
    RankingProfile,
    uri_from_local_path,
)
from robosearch.schemas.errors import LogSinkError
from robosearch.settings import LogSinkKind, ServiceConfigError, Settings
from tests.unit.api.feedback_support import LOCAL_URL, MemorySink
from tests.unit.api.phase3_support import (
    SENSOR,
    FakeDtw,
    install_dtw,
    make_settings,
    promote,
)

pytestmark = pytest.mark.unit

QUERY: dict[str, Any] = {
    "filters": [{"field": "params.task_success", "eq": True}],
    "top_k": 10,
    "profile": SENSOR.value,
}


@pytest.fixture(autouse=True)
def fake_dtw(monkeypatch: pytest.MonkeyPatch) -> FakeDtw:
    fake = FakeDtw()
    install_dtw(monkeypatch, fake)
    return fake


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


def mirrored(settings: Settings) -> Settings:
    return settings.model_copy(update={"log_sink": LogSinkKind.CLICKHOUSE})


class RecordingSink:
    """A ``LogSink`` stand-in recording the order of every call."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.entries: list[LogEntry] = []
        self.schema_threads: list[threading.Thread] = []
        self.schema_gate: threading.Event | None = None
        self.schema_error: Exception | None = None
        self.write_error: Exception | None = None
        self.lock = threading.Lock()

    def ensure_schema(self) -> None:
        self.schema_threads.append(threading.current_thread())
        if self.schema_gate is not None:
            self.schema_gate.wait(30.0)
        if self.schema_error is not None:
            raise self.schema_error
        self.events.append("ensure_schema")

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        if self.write_error is not None:
            raise self.write_error
        with self.lock:
            self.events.append(f"write:{kind.value}")
            self.entries.extend(entries)
        return len(entries)

    def close(self) -> None:
        self.events.append("sink.close")

    def kinds(self) -> set[str]:
        return {e.kind.value for e in self.entries}


@pytest.fixture
def sink(monkeypatch: pytest.MonkeyPatch) -> RecordingSink:
    recording = RecordingSink()

    def from_settings(settings: Settings, *, table_prefix: str = "rs_") -> RecordingSink:
        return recording

    monkeypatch.setattr(
        "robosearch.ltr.clickhouse_sink.ClickHouseLogSink.from_settings", from_settings
    )
    return recording


def serve_one_search(settings: Settings, **kwargs: Any) -> dict[str, Any]:
    """Start the app, run one search, shut down; returns the health body taken while up."""
    app = create_app(settings, media_roots=[], **kwargs)
    with TestClient(app, base_url=LOCAL_URL) as client:
        response = client.post("/v1/search", json=QUERY)
        assert response.status_code == 200, response.text
        assert response.json()["hits"]
        health = client.get("/v1/health")
        assert health.status_code == 200, health.text
        body: dict[str, Any] = health.json()
    return body


CONFIG = ApiConfig(ltr=LtrServingConfig(enabled=True), dtw=DtwServingConfig(prewarm=False))


# --------------------------------------------------------------------------- log mirror
def test_without_the_setting_nothing_of_the_mirror_is_built(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the mirror must not be built")

    monkeypatch.setattr("robosearch.ltr.clickhouse_sink.ClickHouseLogSink.from_settings", refuse)
    wiring = wire_mirror(settings)
    assert wiring.shipper is None and wiring.on_partition is None and wiring.closers == ()
    body = serve_one_search(settings, config=CONFIG)
    assert "listener_errors" not in body["serving"]["feedback"].get("stats", {})


def test_served_queries_features_and_impressions_reach_the_mirror(
    settings: Settings, sink: RecordingSink
) -> None:
    serve_one_search(mirrored(settings), config=CONFIG)
    assert {"queries", "features", "impressions"} <= sink.kinds(), sink.events
    assert "ensure_schema" in sink.events
    # the writers close first, then the shipper (which delivers what they submitted), then the sink
    assert sink.events[-1] == "sink.close"
    assert sink.events.count("sink.close") == 1
    # the local logs are complete: they are the source of truth
    assert list((settings.data_dir / "logs").rglob("*.parquet"))


def test_closers_run_writers_then_shipper_then_sink(
    settings: Settings, sink: RecordingSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr.feature_logger import FeatureLogger
    from robosearch.ltr.feedback_log import FeedbackLogSink
    from robosearch.ltr.log_sink import LogShipper

    order: list[str] = []

    def recording(name: str, original: Any) -> Any:
        def close(self: object, *args: object, **kwargs: object) -> None:
            order.append(name)
            original(self, *args, **kwargs)

        return close

    for cls, name in (
        (LTRReranker, "reranker"),
        (FeatureLogger, "logger"),
        (FeedbackLogSink, "feedback"),
        (LogShipper, "shipper"),
    ):
        monkeypatch.setattr(cls, "close", recording(name, cls.close))
    monkeypatch.setattr(sink, "close", lambda: order.append("sink"))
    services = build_default_services(mirrored(settings), config=CONFIG)
    services.close()
    assert order == ["reranker", "logger", "feedback", "shipper", "sink"]


def test_an_injected_feedback_sink_is_left_alone(settings: Settings, sink: RecordingSink) -> None:
    injected = MemorySink()
    serve_one_search(mirrored(settings), config=CONFIG, feedback_sink=injected)
    assert injected.impressions  # the caller's sink was used as before
    assert "impressions" not in sink.kinds()  # and is not mirrored
    assert "queries" in sink.kinds()


def test_startup_does_not_wait_for_the_tables(settings: Settings, sink: RecordingSink) -> None:
    sink.schema_gate = threading.Event()
    try:
        started = time.monotonic()
        services = build_default_services(mirrored(settings), config=CONFIG)
        assert time.monotonic() - started < 10.0
        deadline = time.monotonic() + 5.0
        while not sink.schema_threads and time.monotonic() < deadline:
            time.sleep(0.01)
        thread = sink.schema_threads[0]
        assert thread is not threading.main_thread() and thread.daemon and thread.is_alive()
        services.close()
    finally:
        sink.schema_gate.set()


def test_a_failing_server_never_breaks_serving(
    settings: Settings, sink: RecordingSink, caplog: pytest.LogCaptureFixture
) -> None:
    sink.schema_error = LogSinkError("ensure_schema failed on rs_search_queries: OperationalError")
    sink.write_error = LogSinkError("write failed: OperationalError")
    with caplog.at_level(logging.WARNING):
        serve_one_search(mirrored(settings), config=CONFIG)
    warnings = [r.getMessage() for r in caplog.records if "mirror tables" in r.getMessage()]
    assert len(warnings) == 1 and "logs sync" in warnings[0]
    assert list((settings.data_dir / "logs").rglob("*.parquet"))


@pytest.mark.parametrize(
    "error",
    [
        ServiceConfigError("set ROBOSEARCH_CLICKHOUSE_USER to use ClickHouse"),
        LogSinkError("the ClickHouse driver is not installed; install the clickhouse extra"),
        RuntimeError("cannot open /Users/someone/secret with password=hunter2hunter2"),
    ],
)
def test_a_sink_that_cannot_be_built_is_one_scrubbed_warning(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr("robosearch.ltr.clickhouse_sink.ClickHouseLogSink.from_settings", broken)
    with caplog.at_level(logging.WARNING):
        serve_one_search(mirrored(settings), config=CONFIG)
    warnings = [r.getMessage() for r in caplog.records if "log mirror is off" in r.getMessage()]
    assert len(warnings) == 1
    assert type(error).__name__ in warnings[0]
    assert "/Users/someone" not in caplog.text and "hunter2" not in caplog.text


def test_a_real_sink_without_a_user_starts_without_the_mirror(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        serve_one_search(mirrored(settings), config=CONFIG)
    assert "ROBOSEARCH_CLICKHOUSE_USER" in caplog.text


def test_importing_the_server_wiring_loads_no_mirror_client() -> None:
    code = (
        "import sys, robosearch.api.serving, robosearch.api.app\n"
        "bad = [m for m in ('clickhouse_connect', 'vespa', 's3fs', 'dagster', 'jax')\n"
        "       if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr


def test_a_background_table_failure_after_shutdown_is_silent(
    settings: Settings, sink: RecordingSink, caplog: pytest.LogCaptureFixture
) -> None:
    sink.schema_gate = threading.Event()
    sink.schema_error = LogSinkError("the ClickHouse log sink is closed")
    with caplog.at_level(logging.WARNING):
        services = build_default_services(mirrored(settings), config=CONFIG)
        deadline = time.monotonic() + 5.0
        while not sink.schema_threads and time.monotonic() < deadline:
            time.sleep(0.01)
        services.close()
        sink.schema_gate.set()
        sink.schema_threads[0].join(5.0)
    assert not [r for r in caplog.records if "mirror tables" in r.getMessage()]


# --------------------------------------------------------------------------- mirror health
COUNTERS = {"accepted", "shipped", "failed", "dropped", "pending", "rows_shipped"}


def _search_and_bookmark(client: TestClient) -> None:
    """One search and one event: the event partition is published before the call returns."""
    found = client.post("/v1/search", json=QUERY).json()
    event = {
        "event_id": "0" * 31 + "1",
        "query_id": found["query_id"],
        "segment_id": found["hits"][0]["segment_id"],
        "action": "bookmark",
    }
    assert client.post("/v1/feedback", json={"events": [event]}).status_code == 200


def _mirror_block(client: TestClient, until: Callable[[dict[str, Any]], bool]) -> dict[str, Any]:
    deadline = time.monotonic() + 10.0
    while True:
        response = client.get("/v1/health")
        assert response.status_code == 200, response.text
        block: dict[str, Any] = response.json()["serving"]["log_mirror"]
        if until(block) or time.monotonic() >= deadline:
            return block
        time.sleep(0.02)


def test_health_says_that_no_mirror_is_configured(settings: Settings) -> None:
    body = serve_one_search(settings, config=CONFIG)
    assert body["serving"]["log_mirror"] == {
        "configured": False,
        "active": False,
        "note": None,
        "stats": None,
    }


@pytest.mark.parametrize("broken", [False, True])
def test_health_shows_the_shipper_counters(
    settings: Settings, sink: RecordingSink, broken: bool
) -> None:
    if broken:
        sink.write_error = LogSinkError("write failed: OperationalError")
    app = create_app(mirrored(settings), media_roots=[], config=CONFIG)
    outcome = "failed" if broken else "shipped"
    with TestClient(app, base_url=LOCAL_URL) as client:
        _search_and_bookmark(client)
        block = _mirror_block(client, lambda b: bool(b["stats"] and b["stats"][outcome]))
    assert (block["configured"], block["active"], block["note"]) == (True, True, None)
    assert set(block["stats"]) >= COUNTERS
    assert block["stats"][outcome] >= 1, block
    assert block["stats"]["dropped"] == 0


def test_health_says_why_a_configured_mirror_is_off_without_secrets(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cannot open /Users/someone/secret with password=hunter2hunter2")

    monkeypatch.setattr("robosearch.ltr.clickhouse_sink.ClickHouseLogSink.from_settings", broken)
    body = serve_one_search(mirrored(settings), config=CONFIG)
    block = body["serving"]["log_mirror"]
    assert (block["configured"], block["active"], block["stats"]) == (True, False, None)
    assert block["note"] == "the log mirror is off: RuntimeError"
    assert "hunter2" not in str(body) and "/Users/someone" not in str(body)


def test_health_answers_when_the_counters_cannot_be_read(
    settings: Settings, sink: RecordingSink, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr.log_sink import LogShipper

    def stats(self: LogShipper) -> object:
        raise RuntimeError("boom")

    app = create_app(mirrored(settings), media_roots=[], config=CONFIG)
    with TestClient(app, base_url=LOCAL_URL) as client:
        monkeypatch.setattr(LogShipper, "stats", stats)
        response = client.get("/v1/health")
        monkeypatch.undo()
    assert response.status_code == 200, response.text
    block = response.json()["serving"]["log_mirror"]
    assert block["active"] is True and block["stats"] is None


# --------------------------------------------------------------------------- lexical scorer
def _serving_modes(body: dict[str, Any]) -> dict[str, str]:
    return {m["profile"]: m["mode"] for m in body["serving"]["reranker"]["profiles"]}


def test_the_local_backend_serves_the_promoted_model(settings: Settings) -> None:
    promote(settings, SENSOR)
    body = serve_one_search(settings, config=CONFIG)
    assert _serving_modes(body)[SENSOR.value] == "model"


@pytest.mark.parametrize("declared", [LEXICAL_SCORER_VESPA, "something-else"])
def test_a_model_of_another_lexical_scorer_is_not_served_and_says_why(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, declared: str
) -> None:
    promote(settings, SENSOR)
    monkeypatch.setattr(LocalIndexBackend, "lexical_scorer_id", property(lambda self: declared))
    body = serve_one_search(settings, config=CONFIG)
    assert _serving_modes(body)[SENSOR.value] == "rrf"
    skipped = {m["profile"]: m for m in body["serving"]["reranker"]["skipped_models"]}
    assert skipped[SENSOR.value]["code"] == "rejected"
    assert "lexical scorer" in skipped[SENSOR.value]["reason"]
    assert declared in skipped[SENSOR.value]["reason"]
    unserved = {
        p["profile"]: p["reason"] for p in body["serving"]["reranker"]["ship"]["shipped_rrf"]
    }
    assert "lexical scorer" in unserved[SENSOR.value]


def test_a_backend_declaring_no_scorer_gets_no_model(settings: Settings) -> None:
    from tests.unit.search.test_orchestrator_support import doc, make_backend

    promote(settings, SENSOR)
    backend = make_backend([doc(0)])
    wired = build_serving(settings, backend, CONFIG)
    try:
        reranker = wired.reranker
        assert isinstance(reranker, LTRReranker)
        assert reranker.model_version(SENSOR) is None
        assert SENSOR in reranker.refused_models
    finally:
        for close in reversed(wired.closers):
            close()


def test_both_arms_of_an_experiment_get_the_backend_scorer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tests.unit.api.phase3_support import start_experiment

    start_experiment(settings, SENSOR, share_bp=5000)
    monkeypatch.setattr(
        LocalIndexBackend, "lexical_scorer_id", property(lambda self: LEXICAL_SCORER_VESPA)
    )
    body = serve_one_search(settings, config=CONFIG)
    refused = {
        (m["profile"], m["arm"])
        for m in body["serving"]["reranker"]["skipped_models"]
        if "lexical scorer" in m["reason"]
    }
    assert {(SENSOR.value, "served"), (SENSOR.value, "control")} <= refused


def test_every_reranker_construction_the_probe_included_gets_the_backend_scorer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rejected treatment model forces the per-model probe; an experiment forces both arms."""
    from robosearch.ltr import ranker as ranker_module
    from tests.unit.api.phase3_support import SCENE, gate_evidence, start_experiment

    start_experiment(settings, SENSOR, share_bp=5000)
    promote(settings, SCENE, evidence=gate_evidence())  # served: a fallback under a fresh PASS
    declared: list[object] = []
    original_init = LTRReranker.__init__
    original_verify = ranker_module._verify_model  # pyright: ignore[reportPrivateUsage]

    def spy(self: LTRReranker, *args: Any, **kwargs: Any) -> None:
        declared.append(kwargs.get("backend_scorer_id", "not passed"))
        original_init(self, *args, **kwargs)

    def verify(profile: RankingProfile, model: TrainedModel) -> None:
        if profile is SCENE:
            raise RankerConfigError("rejected for the test")
        original_verify(profile, model)

    monkeypatch.setattr(LTRReranker, "__init__", spy)
    monkeypatch.setattr(ranker_module, "_verify_model", verify)
    monkeypatch.setattr(
        LocalIndexBackend, "lexical_scorer_id", property(lambda self: LEXICAL_SCORER_TANTIVY)
    )
    body = serve_one_search(settings, config=CONFIG)
    skipped = {(m["profile"], m["arm"]): m for m in body["serving"]["reranker"]["skipped_models"]}
    assert skipped[(SCENE.value, "served")]["reason"] == "rejected for the test"
    assert _serving_modes(body)[SENSOR.value] == "model"
    # treatment (failed attempt, probes of both its models, rebuild) and control
    assert len(declared) >= 5
    assert set(declared) == {LEXICAL_SCORER_TANTIVY}, declared


def test_a_refused_model_serves_rrf_even_with_on_missing_model_raise(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.ltr.ranker import load_ranker_config

    promote(settings, SENSOR)
    strict = load_ranker_config().model_copy(update={"on_missing_model": "raise"})
    monkeypatch.setattr("robosearch.api.serving.load_ranker_config", lambda: strict)
    monkeypatch.setattr(
        LocalIndexBackend, "lexical_scorer_id", property(lambda self: LEXICAL_SCORER_VESPA)
    )
    app = create_app(settings, media_roots=[], config=CONFIG)
    with TestClient(app, base_url=LOCAL_URL) as client:
        response = client.post("/v1/search", json=QUERY)
        assert response.status_code == 200, response.text
        assert response.json()["hits"]
        body = client.get("/v1/health").json()
    assert _serving_modes(body)[SENSOR.value] == "rrf"
    reasons = [
        m["reason"]
        for m in body["serving"]["reranker"]["skipped_models"]
        if m["profile"] == SENSOR.value
    ]
    assert len(reasons) == 1 and "lexical scorer" in reasons[0]
    ship = body["serving"]["reranker"]["ship"]
    unserved = {p["profile"]: p["reason"] for p in ship["shipped_rrf"]}
    assert "lexical scorer" in unserved[SENSOR.value]  # never the log_only reason
    assert "log_only" not in str(ship)
    assert body["serving"]["reranker"]["stats"]["models_refused"] == 1


# --------------------------------------------------------------------------- the lake
def test_media_roots_follow_the_active_lake(tmp_path: Path) -> None:
    default = Settings(data_dir=tmp_path / "data", shared_data_dir=tmp_path / "shared")
    assert default_media_roots(default) == [default.lake_dir, tmp_path.resolve() / "shared/lake"]
    other = Settings(
        data_dir=tmp_path / "data", lake_uri=uri_from_local_path(tmp_path / "other lake")
    )
    assert default_media_roots(other) == [tmp_path.resolve() / "other lake"]


def test_a_remote_lake_is_refused_never_replaced_by_the_local_one(tmp_path: Path) -> None:
    remote = Settings(
        data_dir=tmp_path / "data",
        shared_data_dir=tmp_path / "shared",
        lake_uri="s3://secret-bucket/prefix",
        s3_endpoint_url="http://127.0.0.1:8333",
    )
    for call in (lambda: default_media_roots(remote), lambda: create_app(remote)):
        with pytest.raises(RemoteLakeError, match="ADR-0015") as refused:
            call()
        assert "secret-bucket" not in str(refused.value)
        assert str(tmp_path) not in str(refused.value)
