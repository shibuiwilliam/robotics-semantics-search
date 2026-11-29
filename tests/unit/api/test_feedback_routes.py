"""``POST /v1/feedback``: envelopes, statuses, replay, write failure (ADR-0013 D-4).

The default wiring over a tiny real index with an injected in-memory sink.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from robosearch.api.config import ApiConfig, FeedbackServingConfig
from robosearch.api.models import FeedbackResponseBody
from robosearch.schemas import (
    MAX_FEEDBACK_BATCH,
    FeedbackWriteError,
    ImpressionRecord,
)
from tests.unit.api.feedback_support import (
    LOCAL_URL,
    SEG_A,
    SEG_B,
    MemorySink,
    event_id,
    serving,
    submission,
)

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "phase4"
API = Path(__file__).resolve().parents[3] / "src" / "robosearch" / "api"
FOREIGN = "01JDK3M9Q2R7T5V8X1ZB4C6D0C:sliding_6s:0000"


def _jsonl(name: str) -> list[dict[str, Any]]:
    lines = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def impression(query_id: str = "q1", *segments: str) -> ImpressionRecord:
    shown = segments or (SEG_A, SEG_B)
    return ImpressionRecord.model_validate(
        {
            "query_id": query_id,
            "timestamp": datetime(2026, 11, 29, 9, 0, tzinfo=UTC),
            "entry_point": "search",
            "ranking_profile": "sensor_anomaly_debug",
            "model_version": None,
            "corpus_name": "fixture",
            "items": [
                {"segment_id": s, "episode_id": s.split(":", 1)[0], "rank": r}
                for r, s in enumerate(shown, 1)
            ],
        }
    )


@pytest.fixture
def sink() -> MemorySink:
    out = MemorySink()
    out.record_impression(impression())
    return out


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sink: MemorySink) -> Iterator[Any]:
    with serving(tmp_path, monkeypatch, sink=sink) as opened:
        yield opened


def post(client: TestClient, *events: dict[str, Any]) -> Any:
    return client.post("/v1/feedback", json={"events": list(events)})


def statuses(response: Any) -> list[str]:
    assert response.status_code == 200, response.text
    return [o["status"] for o in response.json()["outcomes"]]


# ------------------------------------------------------------------------------------- valid
def test_all_three_actions_are_accepted_in_request_order(
    client: TestClient, sink: MemorySink
) -> None:
    before = datetime.now(UTC)
    r = post(
        client,
        submission(3, action="export", segment_id=SEG_B),
        submission(1, action="play", watched_sec=3.5, client_timestamp="2026-11-29T18:00:00+09:00"),
        submission(2, action="bookmark"),
    )
    after = datetime.now(UTC)
    assert statuses(r) == ["accepted"] * 3
    body = FeedbackResponseBody.model_validate(r.json())
    assert [o.event_id for o in body.outcomes] == [event_id(3), event_id(1), event_id(2)]
    assert set(r.json()) == {"outcomes"}
    [batch] = sink.batches  # one request, one batch
    assert [e.event_id for e in batch] == [event_id(3), event_id(1), event_id(2)]
    assert len({e.received_at for e in batch}) == 1  # ONE server stamp per request
    assert before <= batch[0].received_at <= after
    assert {e.schema_version for e in batch} == {1}
    assert batch[1].watched_sec == 3.5 and batch[0].watched_sec is None
    assert batch[1].client_timestamp is not None  # informational, kept as sent


def test_each_request_has_its_own_server_stamp(client: TestClient, sink: MemorySink) -> None:
    post(client, submission(1))
    post(client, submission(2))
    first, second = sink.batches
    assert first[0].received_at <= second[0].received_at
    assert first[0].client_timestamp is None


def test_the_largest_batch_is_accepted(client: TestClient, sink: MemorySink) -> None:
    events = [submission(n) for n in range(MAX_FEEDBACK_BATCH)]
    assert statuses(post(client, *events)) == ["accepted"] * MAX_FEEDBACK_BATCH
    assert len(sink.batches[0]) == MAX_FEEDBACK_BATCH


def test_watched_sec_bounds_are_inclusive_and_integers_are_durations(client: TestClient) -> None:
    r = post(
        client,
        submission(1, action="play", watched_sec=0),
        submission(2, action="play", watched_sec=3600),
    )
    assert statuses(r) == ["accepted", "accepted"]


# ------------------------------------------------------------------------- replay and joins
def test_a_replayed_event_is_a_duplicate_and_a_changed_one_a_conflict(
    client: TestClient, sink: MemorySink
) -> None:
    event = submission(1, action="play", watched_sec=2.5)
    assert statuses(post(client, event)) == ["accepted"]
    assert statuses(post(client, event)) == ["duplicate"]  # received_at is not compared
    assert statuses(post(client, {**event, "watched_sec": 9.0})) == ["conflict"]
    assert statuses(post(client, submission(2), submission(2))) == ["accepted", "duplicate"]
    assert set(sink.accepted) == {event_id(1), event_id(2)}
    assert sink.accepted[event_id(1)].watched_sec == 2.5  # first write wins


def test_a_segment_that_was_not_displayed_and_an_unknown_query_are_reported(
    client: TestClient, sink: MemorySink
) -> None:
    r = post(
        client,
        submission(1, segment_id=FOREIGN),
        submission(2, query_id="never-served"),
        submission(3),
    )
    assert statuses(r) == ["not_displayed", "unknown_query", "accepted"]
    assert set(sink.accepted) == {event_id(3)}
    # a rejected event id is not used up
    assert statuses(post(client, submission(1))) == ["accepted"]


def test_the_contract_fixture_batches_round_trip_through_the_route(
    client: TestClient, sink: MemorySink
) -> None:
    for record in _jsonl("impressions.jsonl"):
        sink.record_impression(ImpressionRecord.model_validate(record))
    batches = json.loads((FIXTURES / "feedback_batches.json").read_text(encoding="utf-8"))
    for batch in batches:
        assert statuses(post(client, *batch["events"])) == batch["expected_statuses"]


# --------------------------------------------------------------------------------- malformed
BAD_EVENTS: list[tuple[str, dict[str, Any]]] = [
    ("play without watched_sec", submission(9, action="play")),
    ("bookmark with watched_sec", submission(9, watched_sec=1.0)),
    ("unknown action", submission(9, action="like")),
    ("negative duration", submission(9, action="play", watched_sec=-0.1)),
    ("too long", submission(9, action="play", watched_sec=3600.5)),
    ("string duration", submission(9, action="play", watched_sec="2")),
    ("bool duration", submission(9, action="play", watched_sec=True)),
    ("naive client time", submission(9, client_timestamp="2026-11-29T18:00:00")),
    ("short event id", {**submission(9), "event_id": "ab"}),
    ("upper-case event id", {**submission(9), "event_id": "A" * 32}),
    ("path as segment id", submission(9, segment_id="../etc/passwd")),
    ("path as query id", submission(9, query_id="a/b")),
    ("client received_at", submission(9, received_at="2026-11-29T09:00:00Z")),
    ("client rank", submission(9, rank=1)),
    ("client model version", submission(9, model_version="m")),
    ("missing segment", {k: v for k, v in submission(9).items() if k != "segment_id"}),
]


@pytest.mark.parametrize("bad", [b for _, b in BAD_EVENTS], ids=[n for n, _ in BAD_EVENTS])
def test_one_invalid_event_rejects_the_whole_batch_and_nothing_is_written(
    client: TestClient, sink: MemorySink, bad: dict[str, Any]
) -> None:
    r = post(client, submission(1), bad)
    assert r.status_code == 422, r.text
    assert r.json()["code"] == "invalid_request" and r.json()["errors"]
    assert sink.batches == [] and sink.accepted == {}


@pytest.mark.parametrize(
    "case", _jsonl("invalid_submissions.jsonl"), ids=lambda c: str(c["reason"])
)
def test_the_invalid_fixture_submissions_are_422(
    client: TestClient, sink: MemorySink, case: dict[str, Any]
) -> None:
    r = post(client, case["record"])
    assert r.status_code == 422, (case["reason"], r.text)
    assert sink.batches == []


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"not json",
        b"[]",
        b"null",
        b"{}",
        b'{"events": []}',
        b'{"events": null}',
        b'{"events": {}}',
        json.dumps([submission(1)]).encode(),
        json.dumps({"events": [submission(1)], "query_id": "q1"}).encode(),
        json.dumps({"events": [submission(n) for n in range(MAX_FEEDBACK_BATCH + 1)]}).encode(),
        b'{"events": [{"event_id": "' + b"0" * 32 + b'", "query_id": "q1", "segment_id": "s", '
        b'"action": "play", "watched_sec": NaN}]}',
        b'{"\\ud800": 1}',
        b'{"events": [{"\\ud800": 1}]}',
        b"\xff\xfe\x00",  # not UTF-8
        b'{"events":' + b"[" * 100_000,  # too deep for the JSON parser
        b'{"events": [{"event_id": ' + b"9" * 5000 + b"}]}",  # too many digits
    ],
    ids=lambda p: repr(p[:40]),
)
def test_an_invalid_body_is_422(client: TestClient, sink: MemorySink, payload: bytes) -> None:
    r = client.post("/v1/feedback", content=payload, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    assert r.headers["content-type"].startswith("application/problem+json")
    assert sink.batches == []


def test_the_body_limit_applies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sink = MemorySink()
    with serving(tmp_path, monkeypatch, sink=sink, config=ApiConfig(max_body_bytes=200)) as c:
        r = post(c, submission(1), submission(2))
        assert r.status_code == 413 and r.json()["code"] == "body_too_large"
    assert sink.batches == []


def test_the_route_module_imports_only_the_contract_and_the_api() -> None:
    """ADR-0013 D-5: the writer is behind the L1 Protocol; no lower layer is reached from here."""
    for name in ("routes_feedback.py", "guards.py"):
        tree = ast.parse((API / name).read_text(encoding="utf-8"))
        internal = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
            if node.module.startswith("robosearch")
        }
        assert all(m == "robosearch.schemas" or m.startswith("robosearch.api.") for m in internal)
        plain = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not [m for m in plain if m.startswith("robosearch")]


def test_only_post_is_served_and_no_route_writes_an_impression(client: TestClient) -> None:
    assert client.get("/v1/feedback").status_code == 405
    paths = set(client.get("/v1/openapi.json").json()["paths"])
    assert "/v1/feedback" in paths
    assert not [p for p in paths if "impression" in p]


# ----------------------------------------------------------------------------------- failures
def test_a_failed_durable_write_is_503_and_the_batch_can_be_sent_again(
    client: TestClient, sink: MemorySink, caplog: pytest.LogCaptureFixture
) -> None:
    sink.write_error = FeedbackWriteError("cannot write /Users/someone/data/logs/feedback/x")
    r = post(client, submission(1))
    assert r.status_code == 503 and r.json()["code"] == "feedback_write_failed"
    assert "outcomes" not in r.json()
    assert "/Users" not in r.text and "someone" not in r.text
    assert "/Users" not in caplog.text and "someone" not in caplog.text
    sink.write_error = None
    assert statuses(post(client, submission(1))) == ["accepted"]


def test_an_unexpected_sink_error_is_a_500_without_details(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sink = MemorySink()
    sink.write_error = RuntimeError("/Users/someone/secret")
    install = serving(tmp_path, monkeypatch, sink=sink)
    with install as opened:
        quiet = TestClient(opened.app, base_url=LOCAL_URL, raise_server_exceptions=False)
        r = post(quiet, submission(1))
        assert r.status_code == 500 and r.json()["code"] == "internal_error"
        assert "someone" not in r.text and "outcomes" not in r.json()


@pytest.mark.parametrize("injected", [True, False])
def test_disabled_feedback_is_503_and_the_injected_sink_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, injected: bool
) -> None:
    sink = MemorySink()
    config = ApiConfig(feedback=FeedbackServingConfig(enabled=False))
    with serving(tmp_path, monkeypatch, sink=sink if injected else None, config=config) as c:
        r = post(c, submission(1))
        assert r.status_code == 503 and r.json()["code"] == "feedback_unavailable"
        # validation still comes first: an invalid body is a 422
        assert c.post("/v1/feedback", json={"events": []}).status_code == 422
    assert sink.batches == [] and sink.impression_calls == []


def test_a_degraded_app_without_a_sink_is_503(tmp_path: Path) -> None:
    from robosearch.api.app import create_app
    from robosearch.settings import Settings

    app = create_app(Settings(data_dir=tmp_path / "data"), media_roots=[])
    with TestClient(app, base_url=LOCAL_URL) as c:
        r = post(c, submission(1))
        assert r.status_code == 503 and r.json()["code"] == "feedback_unavailable"
