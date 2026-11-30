"""Phase 5 L1 contracts: physics provenance, scorer compatibility, log-mirror entries, errors."""

from __future__ import annotations

import pickle
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch.schemas import (
    LEXICAL_SCORER_TANTIVY,
    LEXICAL_SCORER_VESPA,
    LOG_DUPLICATE_RULES,
    LOG_NATURAL_KEYS,
    LOG_RECORD_TYPES,
    MJX_EPISODE_EPOCH_OFFSET_MS,
    NATIVE_MODEL_KEY_PATTERN,
    PHYSICS_BACKEND_KEY,
    DuplicateRule,
    FeatureLog,
    FeedbackEvent,
    IndexUnavailableError,
    LogEntry,
    LogKind,
    LogPosition,
    LogSinkError,
    PhysicsBackend,
    PhysicsProvenance,
    QueryLogRecord,
    UnsupportedPhysicsError,
    model_may_score,
    native_model_key,
    physics_backend_of,
    physics_provenance_of,
)

from ._builders import all_model_instances

pytestmark = pytest.mark.unit

FILE = f"part-000001-{'0' * 32}.parquet"


def _provenance(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "backend": "mjx",
        "engine_version": "mujoco-mjx 4.0.1",
        "device": "cpu",
        "precision": "float32",
        "host_computed": ["time", "sensor:wrist_range"],
    }
    return base | over


# ------------------------------------------------------------------ physics
def test_absent_provenance_means_the_reference_backend() -> None:
    params = {"duration_sec": 8.0}
    assert physics_provenance_of(params) is None
    assert physics_backend_of(params) is PhysicsBackend.mujoco


def test_provenance_roundtrips_through_controller_params() -> None:
    made = PhysicsProvenance.model_validate(_provenance())
    params = {PHYSICS_BACKEND_KEY: made.to_json()}
    assert physics_provenance_of(params) == made
    assert physics_backend_of(params) is PhysicsBackend.mjx


@pytest.mark.parametrize(
    "bad",
    [
        _provenance(backend="mujoco"),
        _provenance(device="mps"),
        _provenance(precision="float16"),
        _provenance(host_computed=["time", "time"]),
        _provenance(extra=1),
        None,
        "mjx",
    ],
)
def test_malformed_provenance_is_never_read_as_reference(bad: Any) -> None:
    with pytest.raises(ValidationError):
        physics_backend_of({PHYSICS_BACKEND_KEY: bad})


def test_mjx_id_offset_keeps_ulid_timestamps_apart_and_in_range() -> None:
    default_epoch_ms = 1_764_288_000_000  # sim.episode_ids.DEFAULT_EPISODE_EPOCH_MS
    assert default_epoch_ms < MJX_EPISODE_EPOCH_OFFSET_MS
    assert default_epoch_ms + MJX_EPISODE_EPOCH_OFFSET_MS + 10_000_000 < 1 << 48


# ------------------------------------------------------------------ scoring
@pytest.mark.parametrize(
    ("model", "backend", "expected"),
    [
        (None, LEXICAL_SCORER_TANTIVY, True),  # pre-Phase-5 models are local-backend models
        (None, LEXICAL_SCORER_VESPA, False),
        (None, None, False),
        (LEXICAL_SCORER_TANTIVY, LEXICAL_SCORER_TANTIVY, True),
        (LEXICAL_SCORER_TANTIVY, LEXICAL_SCORER_VESPA, False),
        (LEXICAL_SCORER_VESPA, LEXICAL_SCORER_VESPA, True),
        (LEXICAL_SCORER_VESPA, LEXICAL_SCORER_TANTIVY, False),
        (LEXICAL_SCORER_VESPA, None, False),
        ("undeclared", LEXICAL_SCORER_TANTIVY, False),
    ],
)
def test_model_may_score_defaults_to_refusal(
    model: str | None, backend: str | None, expected: bool
) -> None:
    assert model_may_score(model_scorer_id=model, backend_scorer_id=backend) is expected


def test_native_model_key_is_stable_and_matches_the_pattern() -> None:
    import re

    key = native_model_key("tree\nversion=v4\n")
    assert key == native_model_key("tree\nversion=v4\n")
    assert key != native_model_key("tree\nversion=v4\n ")
    assert re.fullmatch(NATIVE_MODEL_KEY_PATTERN, key)
    with pytest.raises(ValueError, match="non-empty"):
        native_model_key("")


# ------------------------------------------------------------------ log mirror
def _records() -> dict[LogKind, Any]:
    instances = all_model_instances()
    return {kind: instances[model] for kind, model in LOG_RECORD_TYPES.items()}


def test_tables_cover_every_kind() -> None:
    kinds = set(LogKind)
    assert set(LOG_RECORD_TYPES) == set(LOG_NATURAL_KEYS) == set(LOG_DUPLICATE_RULES) == kinds
    # the local readers: events keep the first row, everything else the last
    assert {k for k, r in LOG_DUPLICATE_RULES.items() if r is DuplicateRule.first} == {
        LogKind.events
    }
    for kind, names in LOG_NATURAL_KEYS.items():
        assert set(names) <= set(LOG_RECORD_TYPES[kind].model_fields), kind


@pytest.mark.parametrize("kind", list(LogKind))
def test_log_entry_keys_and_order(kind: LogKind) -> None:
    record = _records()[kind]
    entry = LogEntry(kind, LogPosition(dt="2026-11-27", file=FILE, row=3), record)
    assert entry.natural_key == tuple(getattr(record, n) for n in LOG_NATURAL_KEYS[kind])
    stamp = record.received_at if isinstance(record, FeedbackEvent) else record.timestamp
    assert entry.timestamp_us == round(stamp.timestamp() * 1_000_000)
    assert entry.order_key == (entry.timestamp_us, "2026-11-27", FILE, 3)
    later = LogEntry(kind, LogPosition(dt="2026-11-27", file=FILE, row=4), record)
    assert entry.order_key < later.order_key
    assert pickle.loads(pickle.dumps(entry)) == entry


def test_log_entry_refuses_a_record_of_another_table() -> None:
    records = _records()
    position = LogPosition(dt="2026-11-27", file=FILE, row=0)
    with pytest.raises(ValueError, match="QueryLogRecord"):
        LogEntry(LogKind.queries, position, records[LogKind.features])
    assert isinstance(records[LogKind.queries], QueryLogRecord)
    assert isinstance(records[LogKind.features], FeatureLog)


@pytest.mark.parametrize(
    "bad",
    [
        {"dt": "2026-1-27"},
        {"file": ".part-000001.parquet.1.abcdef01.logtmp"},
        {"file": "../part-000001-" + "0" * 32 + ".parquet"},
        {"row": -1},
        {"row": 2**32},
    ],
)
def test_log_position_accepts_only_final_partition_rows(bad: dict[str, Any]) -> None:
    good: dict[str, Any] = {"dt": "2026-11-27", "file": FILE, "row": 0}
    LogPosition.model_validate(good)
    with pytest.raises(ValidationError):
        LogPosition.model_validate(good | bad)


# ------------------------------------------------------------------ errors
def test_errors_pickle_and_format() -> None:
    err = UnsupportedPhysicsError("refused", ["collision: a-b", "sensor: x"])
    clone = pickle.loads(pickle.dumps(err))
    assert isinstance(clone, UnsupportedPhysicsError) and isinstance(clone, ValueError)
    assert clone.unsupported == ("collision: a-b", "sensor: x")
    assert str(clone) == "refused: collision: a-b; sensor: x"
    assert str(UnsupportedPhysicsError("refused")) == "refused"
    for cls in (IndexUnavailableError, LogSinkError):
        assert issubclass(cls, RuntimeError)
        assert str(pickle.loads(pickle.dumps(cls("x")))) == "x"
