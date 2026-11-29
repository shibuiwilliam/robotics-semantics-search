"""Shared builders for the feedback-log tests (no tests live here)."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from robosearch.ltr._feedback import storage
from robosearch.ltr._logging.rows import dt_of_us, to_us
from robosearch.ltr.feedback_log import FeedbackLogSink
from robosearch.schemas import (
    AssignmentArm,
    AssignmentRecord,
    EntryPoint,
    FeedbackAction,
    FeedbackEvent,
    ImpressionItem,
    ImpressionRecord,
    RankingProfile,
    assignment_bucket,
)
from tests import fixture_support as fs

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info

PHASE4: Final[Path] = fs.FIXTURE_ROOT / "phase4"
T0: Final[datetime] = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)
ULID: Final[str] = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
PROFILE: Final[RankingProfile] = RankingProfile.sensor_anomaly_debug
EXPERIMENT: Final[str] = "0123456789ab"
FINAL_NAME: Final[re.Pattern[str]] = re.compile(r"part-\d{6}-[0-9a-f]{32}\.parquet")


def event_id(n: int) -> str:
    return f"{n:032x}"


def make_impression(
    query_id: str = "Q-1",
    segments: Sequence[str] = ("SEG-0", "SEG-1"),
    *,
    timestamp: datetime = T0,
    profile: RankingProfile = PROFILE,
    model_version: str | None = "model-v1",
) -> ImpressionRecord:
    return ImpressionRecord(
        query_id=query_id,
        timestamp=timestamp,
        entry_point=EntryPoint.search,
        ranking_profile=profile,
        model_version=model_version,
        corpus_name="fixture",
        items=tuple(
            ImpressionItem(segment_id=s, episode_id=ULID, rank=i + 1)
            for i, s in enumerate(segments)
        ),
    )


def make_assignment(
    query_id: str = "Q-1",
    *,
    share_bp: int = 5000,
    timestamp: datetime = T0,
    profile: RankingProfile = PROFILE,
) -> AssignmentRecord:
    bucket = assignment_bucket(EXPERIMENT, query_id)
    return AssignmentRecord(
        query_id=query_id,
        timestamp=timestamp,
        ranking_profile=profile,
        experiment_id=EXPERIMENT,
        treatment_share_bp=share_bp,
        bucket=bucket,
        arm=AssignmentArm.treatment if bucket < share_bp else AssignmentArm.control,
        control_model_version="model-c",
        treatment_model_version="model-t",
    )


def make_event(
    n: int,
    query_id: str = "Q-1",
    segment_id: str = "SEG-0",
    *,
    action: FeedbackAction = FeedbackAction.bookmark,
    watched_sec: float | None = None,
    received_at: datetime = T0,
    client_timestamp: datetime | None = None,
) -> FeedbackEvent:
    return FeedbackEvent(
        event_id=event_id(n),
        query_id=query_id,
        segment_id=segment_id,
        action=action,
        watched_sec=watched_sec,
        client_timestamp=client_timestamp,
        received_at=received_at,
    )


def quiet_sink(root: Path, **kwargs: Any) -> FeedbackLogSink:
    """A sink whose writer only writes on flush / close (deterministic partitions)."""
    kwargs.setdefault("flush_interval_sec", 3600.0)
    return FeedbackLogSink(root, **kwargs)


# ------------------------------------------------------------------------------ disk
def visible(root: Path, kind: str | None = None) -> list[Path]:
    base = root if kind is None else root / kind
    return sorted(p for p in base.rglob("*.parquet") if FINAL_NAME.fullmatch(p.name))


def temps(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.name.endswith(".logtmp")]


def stored_rows(root: Path, kind: str) -> list[dict[str, Any]]:
    """Every row of ``kind`` in (dt, file name, row) order, read with plain pyarrow."""
    out: list[dict[str, Any]] = []
    for path in sorted(visible(root, kind), key=lambda p: (p.parent.name, p.name)):
        out.extend(pq.ParquetFile(path).read().to_pylist())
    return out


def stored_events(root: Path) -> list[FeedbackEvent]:
    return [
        FeedbackEvent.model_validate_json(r["record_json"]) for r in stored_rows(root, "events")
    ]


def write_raw(
    root: Path,
    *,
    impressions: Sequence[ImpressionRecord] = (),
    assignments: Sequence[AssignmentRecord] = (),
    events: Sequence[FeedbackEvent] = (),
) -> None:
    """Write rows past the sink's checks (a second process, a lost write, a foreign record)."""
    writer = storage.PartitionWriter(root)
    for imp in impressions:
        row = storage.impression_row(imp, imp.model_dump_json())
        writer.write(storage.IMPRESSIONS, dt_of_us(to_us(imp.timestamp)), [row])
    for asg in assignments:
        row = storage.assignment_row(asg, asg.model_dump_json())
        writer.write(storage.ASSIGNMENTS, dt_of_us(to_us(asg.timestamp)), [row])
    for event in events:
        row = storage.event_row(event, event.model_dump_json())
        writer.write(storage.EVENTS, dt_of_us(to_us(event.received_at)), [row])


# ------------------------------------------------------------------------------ fixtures
def _jsonl(name: str) -> list[str]:
    return (PHASE4 / name).read_text(encoding="utf-8").splitlines()


def fixture_impressions() -> list[ImpressionRecord]:
    return [ImpressionRecord.model_validate_json(x) for x in _jsonl("impressions.jsonl")]


def fixture_assignments() -> list[AssignmentRecord]:
    return [AssignmentRecord.model_validate_json(x) for x in _jsonl("assignments.jsonl")]


def fixture_events() -> list[FeedbackEvent]:
    return [FeedbackEvent.model_validate_json(x) for x in _jsonl("events.jsonl")]


@dataclass(frozen=True)
class Batch:
    events: tuple[FeedbackEvent, ...]
    expected: tuple[str, ...]


def fixture_batches() -> list[Batch]:
    raw: list[dict[str, Any]] = json.loads(
        (PHASE4 / "feedback_batches.json").read_text(encoding="utf-8")
    )
    return [
        Batch(
            tuple(
                FeedbackEvent.model_validate_json(
                    json.dumps({**e, "received_at": b["received_at"]})
                )
                for e in b["events"]
            ),
            tuple(b["expected_statuses"]),
        )
        for b in raw
    ]


def record_fixture_impressions(sink: FeedbackLogSink) -> None:
    assignments = {a.query_id: a for a in fixture_assignments()}
    for impression in fixture_impressions():
        assert sink.record_impression(impression, assignments.get(impression.query_id))
