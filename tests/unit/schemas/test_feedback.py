"""Feedback contract (ADR-0013 D-1 to D-5, D-7 pointer examples) and the Phase 4 fixtures.

Fixtures (``tests/fixtures/phase4/``; hand-curated, NOT produced by ``make_fixtures.py``):

* ``impressions.jsonl``, ``assignments.jsonl``: valid records (the ``record_json`` content). The
  first impression joins ``logs/query_log.json`` / ``logs/feature_logs.json``.
* ``feedback_batches.json``: client requests in order with the expected status of every event,
  against a sink that already holds the impressions above and no events.
* ``events.jsonl``: stored events, i.e. the accepted ones of those batches, then one re-accepted
  ``event_id`` (a second server process) and one orphan.
* ``invalid_*.jsonl``: ``{"reason", "record"}`` rows, each failing for exactly one reason.
* ``pointer_promoted.json`` (promotion with an A/B experiment), ``pointer_demoted.json``:
  ``PROMOTED.json`` shape. Their model hashes name no real files: a resolver test must write
  model directories, substitute their names and hashes, and re-seal ``pointer_sha256``.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from robosearch.schemas import (
    AB_BUCKETS,
    EVENT_ID_PATTERN,
    EXPERIMENT_ID_PATTERN,
    FEEDBACK_SCHEMA_VERSION,
    MAX_EVENTS_PER_QUERY,
    MAX_FEEDBACK_BATCH,
    MAX_IMPRESSION_ITEMS,
    MAX_WATCHED_SEC,
    QUERY_ID_PATTERN,
    SEGMENT_ID_PATTERN,
    AssignmentArm,
    AssignmentRecord,
    EntryPoint,
    FeedbackAction,
    FeedbackEvent,
    FeedbackOutcome,
    FeedbackSink,
    FeedbackStatus,
    FeedbackSubmission,
    FeedbackWriteError,
    ImpressionItem,
    ImpressionRecord,
    RankingProfile,
    assignment_bucket,
    experiment_id_of,
)
from tests import fixture_support as fs

pytestmark = pytest.mark.unit

PHASE4 = fs.FIXTURE_ROOT / "phase4"
NOW = datetime(2026, 11, 29, 9, 0, tzinfo=UTC)
EVENT_ID = "0123456789abcdef0123456789abcdef"
ULID = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"


def _jsonl(name: str) -> list[dict[str, Any]]:
    lines = (PHASE4 / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _json(name: str) -> Any:
    return json.loads((PHASE4 / name).read_text(encoding="utf-8"))


def _impressions() -> list[ImpressionRecord]:
    return [ImpressionRecord.model_validate(d) for d in _jsonl("impressions.jsonl")]


def _assignments() -> list[AssignmentRecord]:
    return [AssignmentRecord.model_validate(d) for d in _jsonl("assignments.jsonl")]


def _events() -> list[FeedbackEvent]:
    return [FeedbackEvent.model_validate(d) for d in _jsonl("events.jsonl")]


def _submission(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "event_id": EVENT_ID,
        "query_id": "q-1",
        "segment_id": f"{ULID}:sliding_2s:0000",
        "action": "bookmark",
    }
    return {**base, **changes}


def _impression(n: int = 2, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "query_id": "q-1",
        "timestamp": NOW,
        "entry_point": "search",
        "ranking_profile": "scene_discovery",
        "model_version": None,
        "corpus_name": "fixture",
        "items": [{"segment_id": f"s-{i}", "episode_id": ULID, "rank": i + 1} for i in range(n)],
    }
    return {**base, **changes}


# ----------------------------------------------------------------------------- constants, helpers
def test_constants_are_pinned() -> None:
    assert FEEDBACK_SCHEMA_VERSION == 1
    assert MAX_IMPRESSION_ITEMS == 200
    assert MAX_FEEDBACK_BATCH == 100
    assert MAX_EVENTS_PER_QUERY == 1000
    assert MAX_WATCHED_SEC == 3600.0
    assert AB_BUCKETS == 10_000
    assert SEGMENT_ID_PATTERN == r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
    assert QUERY_ID_PATTERN == SEGMENT_ID_PATTERN
    assert EVENT_ID_PATTERN == r"^[0-9a-f]{32}$"
    assert EXPERIMENT_ID_PATTERN == r"^[0-9a-f]{12}$"


def test_enum_values() -> None:
    assert [a.value for a in FeedbackAction] == ["play", "bookmark", "export"]
    assert [e.value for e in EntryPoint] == ["search", "example", "similar"]
    assert [a.value for a in AssignmentArm] == ["control", "treatment"]
    assert [s.value for s in FeedbackStatus] == [
        "accepted",
        "duplicate",
        "conflict",
        "unknown_query",
        "not_displayed",
        "query_limit",
    ]


@pytest.mark.parametrize(
    ("experiment_id", "query_id"),
    [("0123456789ab", "q-1"), ("ffffffffffff", "760f6e682144fb8dacd8112c2a2c45d0")],
)
def test_assignment_bucket_is_the_adr_formula(experiment_id: str, query_id: str) -> None:
    digest = hashlib.sha256((experiment_id + "|" + query_id).encode("utf-8")).digest()
    expected = int.from_bytes(digest[:8], "big") % 10_000
    assert assignment_bucket(experiment_id, query_id) == expected
    assert 0 <= expected < AB_BUCKETS


def test_assignment_bucket_golden_values() -> None:
    # a change here silently re-randomises every running experiment
    assert assignment_bucket("0123456789ab", "q-1") == 292
    assert experiment_id_of(RankingProfile.scene_discovery, None, "v2", 500) == "3d85448887c4"


def test_assignment_buckets_spread_over_the_range() -> None:
    share = sum(assignment_bucket("0123456789ab", f"q{i}") < 5000 for i in range(4000)) / 4000
    assert math.isclose(share, 0.5, abs_tol=0.03)


def test_experiment_id_is_the_adr_formula() -> None:
    p = RankingProfile.sensor_anomaly_debug
    text = "sensor_anomaly_debug|rrf|v2|500"
    assert experiment_id_of(p, None, "v2", 500) == hashlib.sha256(text.encode()).hexdigest()[:12]
    base = experiment_id_of(p, "v1", "v2", 500)
    others = {
        experiment_id_of(p, "v2", "v1", 500),
        experiment_id_of(p, "v1", None, 500),
        experiment_id_of(p, "v1", "v2", 501),
        experiment_id_of(RankingProfile.scene_discovery, "v1", "v2", 500),
    }
    assert base not in others and len(others) == 4


# ----------------------------------------------------------------------------- submissions, events
def test_play_requires_watched_sec_and_others_forbid_it() -> None:
    play = FeedbackSubmission.model_validate(_submission(action="play", watched_sec=0))
    assert play.watched_sec == 0.0 and isinstance(play.watched_sec, float)
    with pytest.raises(ValidationError, match="required"):
        FeedbackSubmission.model_validate(_submission(action="play"))
    for action in ("bookmark", "export"):
        assert FeedbackSubmission.model_validate(_submission(action=action)).watched_sec is None
        with pytest.raises(ValidationError, match="must be null"):
            FeedbackSubmission.model_validate(_submission(action=action, watched_sec=0.0))


@pytest.mark.parametrize("value", [0.0, 2.0, MAX_WATCHED_SEC])
def test_watched_sec_bounds_inclusive(value: float) -> None:
    sub = FeedbackSubmission.model_validate(_submission(action="play", watched_sec=value))
    assert sub.watched_sec == value


@pytest.mark.parametrize(
    "value", [-1e-9, MAX_WATCHED_SEC + 1e-6, math.nan, math.inf, -math.inf, True, "2.0"]
)
def test_watched_sec_rejects(value: object) -> None:
    with pytest.raises(ValidationError):
        FeedbackSubmission.model_validate(_submission(action="play", watched_sec=value))


@pytest.mark.parametrize("field", ["query_id", "segment_id"])
@pytest.mark.parametrize(
    "value", ["", "-a", ".a", "a b", "a/b", "a\\b", "a\n", "a\x00", "q" * 129, "é"]
)
def test_id_patterns_reject(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        FeedbackSubmission.model_validate(_submission(**{field: value}))


def test_id_patterns_accept_the_longest_and_real_shapes() -> None:
    sub = FeedbackSubmission.model_validate(
        _submission(query_id="q" * 128, segment_id=f"{ULID}:event_phase:0003")
    )
    assert len(sub.query_id) == 128
    for segment in fs.load_segments():
        FeedbackSubmission.model_validate(_submission(segment_id=segment.segment_id))


@pytest.mark.parametrize("value", ["", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "a" * 32 + "\n"])
def test_event_id_rejects(value: str) -> None:
    with pytest.raises(ValidationError):
        FeedbackSubmission.model_validate(_submission(event_id=value))
    with pytest.raises(ValidationError):
        FeedbackOutcome.model_validate({"event_id": value, "status": "accepted"})


def test_submission_forbids_extra_and_naive_timestamps_and_is_frozen() -> None:
    with pytest.raises(ValidationError):
        FeedbackSubmission.model_validate(_submission(received_at=NOW))
    with pytest.raises(ValidationError):
        FeedbackSubmission.model_validate(_submission(client_timestamp="2026-11-29T09:00:00"))
    sub = FeedbackSubmission.model_validate(
        _submission(client_timestamp="2026-11-29T18:00:00+09:00")
    )
    assert sub.client_timestamp == NOW
    with pytest.raises(ValidationError):
        sub.segment_id = "x"


def test_event_extends_submission() -> None:
    sub = FeedbackSubmission.model_validate(_submission(action="play", watched_sec=3.0))
    event = FeedbackEvent(**sub.model_dump(), received_at=NOW)
    assert isinstance(event, FeedbackSubmission) and event.schema_version == 1
    assert {k: getattr(event, k) for k in FeedbackSubmission.model_fields} == sub.model_dump()
    assert set(FeedbackEvent.model_fields) - set(FeedbackSubmission.model_fields) == {
        "schema_version",
        "received_at",
    }
    assert FeedbackEvent.model_validate_json(event.model_dump_json()) == event
    with pytest.raises(ValidationError):
        FeedbackEvent.model_validate(sub.model_dump())  # received_at is required
    with pytest.raises(ValidationError):
        FeedbackEvent.model_validate({**sub.model_dump(), "received_at": "2026-11-29T09:00:00"})
    with pytest.raises(ValidationError):  # the submission rules apply to stored records too
        FeedbackEvent.model_validate(_submission(action="play", received_at=NOW))


# ----------------------------------------------------------------------------- impressions
def test_impression_limits_and_round_trip() -> None:
    full = ImpressionRecord.model_validate(_impression(MAX_IMPRESSION_ITEMS))
    assert ImpressionRecord.model_validate_json(full.model_dump_json()) == full
    for n in (0, MAX_IMPRESSION_ITEMS + 1):
        with pytest.raises(ValidationError):
            ImpressionRecord.model_validate(_impression(n))


@pytest.mark.parametrize("ranks", [[0, 1], [2, 1], [1, 1], [1, 3], [2, 3]])
def test_impression_ranks_must_be_one_to_n_in_order(ranks: list[int]) -> None:
    items = [{"segment_id": f"s-{i}", "episode_id": ULID, "rank": r} for i, r in enumerate(ranks)]
    with pytest.raises(ValidationError):
        ImpressionRecord.model_validate(_impression(items=items))


def test_impression_segments_unique_and_version_explicit() -> None:
    items = [{"segment_id": "s", "episode_id": ULID, "rank": r} for r in (1, 2)]
    with pytest.raises(ValidationError, match="unique"):
        ImpressionRecord.model_validate(_impression(items=items))
    missing = _impression()
    del missing["model_version"]
    with pytest.raises(ValidationError):
        ImpressionRecord.model_validate(missing)
    for bad in ({"model_version": ""}, {"corpus_name": ""}, {"schema_version": 2}):
        with pytest.raises(ValidationError):
            ImpressionRecord.model_validate(_impression() | bad)
    with pytest.raises(ValidationError):
        ImpressionItem(segment_id="s", episode_id=ULID, rank=MAX_IMPRESSION_ITEMS + 1)


# ----------------------------------------------------------------------------- assignments
def _assignment(share: int, arm: str, **changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "query_id": "q-1",
        "timestamp": NOW,
        "ranking_profile": "scene_discovery",
        "experiment_id": "0123456789ab",
        "treatment_share_bp": share,
        "bucket": assignment_bucket("0123456789ab", "q-1"),
        "arm": arm,
        "control_model_version": None,
        "treatment_model_version": "model-t",
    }
    return {**base, **changes}


def test_arm_boundary_and_model_version_property() -> None:
    bucket = assignment_bucket("0123456789ab", "q-1")  # 292
    control = AssignmentRecord.model_validate(_assignment(bucket, "control"))
    assert control.model_version is None  # the RRF arm
    treated = AssignmentRecord.model_validate(_assignment(bucket + 1, "treatment"))
    assert treated.model_version == "model-t"
    for share, wrong in ((bucket, "treatment"), (bucket + 1, "control")):
        with pytest.raises(ValidationError, match="iff"):
            AssignmentRecord.model_validate(_assignment(share, wrong))
    assert "model_version" not in treated.model_dump()
    assert AssignmentRecord.model_validate_json(treated.model_dump_json()) == treated


@pytest.mark.parametrize(
    "changes",
    [
        {"bucket": 293},
        {"query_id": "q-2"},  # the bucket belongs to another query
        {"experiment_id": "0123456789AB"},
        {"treatment_share_bp": 0},
        {"treatment_share_bp": AB_BUCKETS},
        {"bucket": AB_BUCKETS},
        {"control_model_version": ""},
    ],
)
def test_assignment_rejects(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AssignmentRecord.model_validate(_assignment(5000, "treatment", **changes))


# ----------------------------------------------------------------------------- sink, error
class _Sink:
    def record_impression(
        self, impression: ImpressionRecord, assignment: AssignmentRecord | None = None
    ) -> bool:
        return True

    def record_events(self, events: Sequence[FeedbackEvent]) -> tuple[FeedbackOutcome, ...]:
        return ()

    def stats(self) -> Mapping[str, int]:
        return {}

    def flush(self, timeout_sec: float = 30.0) -> bool:
        return True

    def close(self) -> None:
        return None


def test_sink_protocol_is_runtime_checkable() -> None:
    sink: FeedbackSink = _Sink()
    assert isinstance(sink, FeedbackSink)

    class NoClose:
        record_impression = _Sink.record_impression
        record_events = _Sink.record_events
        stats = _Sink.stats
        flush = _Sink.flush

    assert not isinstance(NoClose(), FeedbackSink)


def test_write_error_is_a_picklable_runtime_error() -> None:
    err = pickle.loads(pickle.dumps(FeedbackWriteError("disk full")))
    assert isinstance(err, FeedbackWriteError) and isinstance(err, RuntimeError)
    assert str(err) == "disk full"


# ----------------------------------------------------------------------------- fixtures
@pytest.mark.parametrize(
    ("name", "model", "count"),
    [
        ("invalid_submissions.jsonl", FeedbackSubmission, 21),
        ("invalid_impressions.jsonl", ImpressionRecord, 13),
        ("invalid_assignments.jsonl", AssignmentRecord, 8),
    ],
)
def test_invalid_fixtures_fail_for_exactly_one_reason(
    name: str, model: type[BaseModel], count: int
) -> None:
    rows = _jsonl(name)
    assert len(rows) == count and len({r["reason"] for r in rows}) == count
    for row in rows:
        # JSON mode is what a request body goes through
        with pytest.raises(ValidationError) as caught:
            model.model_validate_json(json.dumps(row["record"]))
        assert caught.value.error_count() == 1, (row["reason"], caught.value.errors())
        with pytest.raises(ValidationError):
            model.model_validate(row["record"])


def test_valid_fixtures_round_trip() -> None:
    for name, loaded in (
        ("impressions.jsonl", _impressions()),
        ("assignments.jsonl", _assignments()),
        ("events.jsonl", _events()),
    ):
        raw = _jsonl(name)
        assert [m.model_dump(mode="json") for m in loaded] == raw, name
        for model in loaded:
            assert type(model).model_validate_json(model.model_dump_json()) == model


def test_logged_query_impression_joins_the_feature_log() -> None:
    log = fs.load_query_log()
    impression = next(i for i in _impressions() if i.query_id == log.query_id)
    assert impression.ranking_profile == log.ranking_profile
    assert impression.model_version == log.model_version
    displayed = sorted(
        (f.rank_displayed, f.candidate_id)
        for f in fs.load_feature_logs()
        if f.rank_displayed is not None
    )
    assert [(i.rank, i.segment_id) for i in impression.items] == displayed


def test_fixture_items_name_fixture_segments() -> None:
    episodes = {s.segment_id: s.episode_id for s in fs.load_segments()}
    corpus = fs.load_index_manifest().corpus_name
    for impression in _impressions():
        assert impression.corpus_name == corpus
        for item in impression.items:
            assert episodes[item.segment_id] == item.episode_id


def test_assignments_join_impressions() -> None:
    impressions = {i.query_id: i for i in _impressions()}
    assignments = _assignments()
    for assignment in assignments:
        impression = impressions[assignment.query_id]
        assert assignment.ranking_profile == impression.ranking_profile
        assert assignment.model_version == impression.model_version
    assert {a.arm for a in assignments} == set(AssignmentArm)
    assert any(a.model_version is None for a in assignments)
    assert {i.entry_point for i in impressions.values()} == set(EntryPoint)


def _expected_statuses(batches: list[dict[str, Any]]) -> list[list[str]]:
    """The precedence written in ``FeedbackSink.record_events`` (without the query limit)."""
    shown = {i.query_id: {item.segment_id for item in i.items} for i in _impressions()}
    known: dict[str, FeedbackSubmission] = {}
    out: list[list[str]] = []
    for batch in batches:
        statuses: list[str] = []
        for raw in batch["events"]:
            sub = FeedbackSubmission.model_validate(raw)
            if sub.event_id in known:
                statuses.append("duplicate" if known[sub.event_id] == sub else "conflict")
            elif sub.query_id not in shown:
                statuses.append("unknown_query")
            elif sub.segment_id not in shown[sub.query_id]:
                statuses.append("not_displayed")
            else:
                known[sub.event_id] = sub
                statuses.append("accepted")
        out.append(statuses)
    return out


def test_batch_scenario_and_stored_events() -> None:
    batches: list[dict[str, Any]] = _json("feedback_batches.json")
    expected = [b["expected_statuses"] for b in batches]
    assert expected == _expected_statuses(batches)
    seen = {s for statuses in expected for s in statuses}
    assert seen == {s.value for s in FeedbackStatus} - {"query_limit"}
    assert all(1 <= len(b["events"]) <= MAX_FEEDBACK_BATCH for b in batches)

    accepted = [
        FeedbackEvent.model_validate({**raw, "received_at": batch["received_at"]})
        for batch in batches
        for raw, status in zip(batch["events"], batch["expected_statuses"], strict=True)
        if status == "accepted"
    ]
    stored = _events()
    assert stored[: len(accepted)] == accepted
    first: dict[str, FeedbackEvent] = {}
    for event in sorted(stored, key=lambda e: e.received_at):
        first.setdefault(event.event_id, event)
    assert len(first) == len(stored) - 1  # one re-accepted event_id
    shown = {i.query_id for i in _impressions()}
    orphans = [e for e in first.values() if e.query_id not in shown]
    assert len(orphans) == 1
    assert [e for e in first.values() if e.query_id in shown] == accepted


# ----------------------------------------------------------------------------- pointer examples
_BLOCK = {"version", "model_sha256", "manifest_sha256", "masked_model_sha256"}
_EVIDENCE = {"kind", "run_id", "report_sha256", "eval_set_id", "look_no", "fresh", "rrf_verdict"}
_TOP = _BLOCK | {
    "schema",
    "profile",
    "action",
    "evidence",
    "experiment",
    "demotions",
    "override",
    "previous",
    "written_at",
    "pointer_sha256",
}
_EXPERIMENT = {
    "experiment_id",
    "control_version",
    "control_model_sha256",
    "control_manifest_sha256",
    "control_masked_model_sha256",
    "control_evidence",
    "treatment_share_bp",
}


@pytest.mark.parametrize("name", ["pointer_promoted.json", "pointer_demoted.json"])
def test_pointer_examples_have_the_d7_shape_and_hash(name: str) -> None:
    pointer: dict[str, Any] = _json(name)
    assert set(pointer) == _TOP
    assert pointer["schema"] == "robosearch-promoted-v1"
    RankingProfile(pointer["profile"])
    body = {k: v for k, v in pointer.items() if k != "pointer_sha256"}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert pointer["pointer_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    datetime.strptime(pointer["written_at"], "%Y-%m-%dT%H:%M:%S.%fZ")
    assert set(pointer["previous"]) == _BLOCK | {"evidence", "experiment"}
    if pointer["version"] is None:
        assert all(pointer[k] is None for k in _BLOCK | {"evidence"})
    else:
        assert set(pointer["evidence"]) == _EVIDENCE


def test_promoted_pointer_agrees_with_the_assignments() -> None:
    pointer: dict[str, Any] = _json("pointer_promoted.json")
    experiment = pointer["experiment"]
    assert set(experiment) == _EXPERIMENT
    profile = RankingProfile(pointer["profile"])
    assert experiment["experiment_id"] == experiment_id_of(
        profile,
        experiment["control_version"],
        pointer["version"],
        experiment["treatment_share_bp"],
    )
    own = [a for a in _assignments() if a.ranking_profile is profile]
    assert own
    for assignment in own:
        assert assignment.experiment_id == experiment["experiment_id"]
        assert assignment.treatment_share_bp == experiment["treatment_share_bp"]
        for arm_version, sha in (
            (assignment.treatment_model_version, pointer["model_sha256"]),
            (assignment.control_model_version, experiment["control_model_sha256"]),
        ):
            assert arm_version == f"robosearch-ltr-{profile.value}:{sha[:12]}"


def test_demoted_pointer_names_the_demoted_model() -> None:
    pointer: dict[str, Any] = _json("pointer_demoted.json")
    assert pointer["action"] == "demotion" and pointer["version"] is None
    (demotion,) = pointer["demotions"]
    assert set(demotion) == {
        "role",
        "version",
        "model_sha256",
        "rrf_verdict",
        "reasons",
        "eval_set_id",
        "run_id",
        "report_sha256",
        "look_no",
    }
    assert demotion["role"] == "served"
    assert demotion["version"] == pointer["previous"]["version"]
