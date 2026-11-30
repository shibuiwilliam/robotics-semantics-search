"""Records mirrored from the local serving logs to an optional log store (ADR-0016).

The local Parquet logs are the source of truth (CLAUDE.md invariant 1). A mirror holds copies of
their rows, identified by :class:`LogPosition`, so that sending a partition again is a no-op,
and it resolves duplicates exactly like the local readers: per natural key, order the rows by
:attr:`LogEntry.order_key` and keep the first or the last (:data:`LOG_DUPLICATE_RULES`).
Query vectors are not mirrored.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .feature_log import FeatureLog, QueryLogRecord
from .feedback import AssignmentRecord, FeedbackEvent, ImpressionRecord

LOG_PARTITION_DATE_PATTERN: Final[str] = r"^\d{4}-\d{2}-\d{2}$"
LOG_PARTITION_FILE_PATTERN: Final[str] = r"^part-\d{6,}-[0-9a-f]{32}\.parquet$"
"""Names of final (visible) partitions of the search log and of the feedback log."""

_EPOCH: Final[datetime] = datetime.fromisoformat("1970-01-01T00:00:00+00:00")


class LogKind(StrEnum):
    """One mirrored table. The value is also the local directory name of its partitions."""

    queries = "queries"
    features = "features"
    impressions = "impressions"
    assignments = "assignments"
    events = "events"


class DuplicateRule(StrEnum):
    first = "first"
    last = "last"


type LogRecord = QueryLogRecord | FeatureLog | ImpressionRecord | AssignmentRecord | FeedbackEvent

LOG_RECORD_TYPES: Final[Mapping[LogKind, type[BaseModel]]] = MappingProxyType(
    {
        LogKind.queries: QueryLogRecord,
        LogKind.features: FeatureLog,
        LogKind.impressions: ImpressionRecord,
        LogKind.assignments: AssignmentRecord,
        LogKind.events: FeedbackEvent,
    }
)

LOG_NATURAL_KEYS: Final[Mapping[LogKind, tuple[str, ...]]] = MappingProxyType(
    {
        LogKind.queries: ("query_id",),
        LogKind.features: ("query_id", "candidate_id"),
        LogKind.impressions: ("query_id",),
        LogKind.assignments: ("query_id",),
        LogKind.events: ("event_id",),
    }
)

LOG_DUPLICATE_RULES: Final[Mapping[LogKind, DuplicateRule]] = MappingProxyType(
    {
        LogKind.queries: DuplicateRule.last,
        LogKind.features: DuplicateRule.last,
        LogKind.impressions: DuplicateRule.last,
        LogKind.assignments: DuplicateRule.last,
        LogKind.events: DuplicateRule.first,
    }
)


class LogPosition(BaseModel):
    """Where a row lives in the local log: partition date, partition file name, 0-based row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dt: Annotated[str, StringConstraints(pattern=LOG_PARTITION_DATE_PATTERN)]
    file: Annotated[str, StringConstraints(pattern=LOG_PARTITION_FILE_PATTERN)]
    row: int = Field(ge=0, le=2**32 - 1)


@dataclass(frozen=True, slots=True)
class LogEntry:
    """One local log row: its table, its position and the validated record."""

    kind: LogKind
    position: LogPosition
    record: LogRecord

    def __post_init__(self) -> None:
        expected = LOG_RECORD_TYPES[self.kind]
        if type(self.record) is not expected:
            raise ValueError(
                f"a {self.kind.value} entry holds a {expected.__name__}, "
                f"got {type(self.record).__name__}"
            )

    @property
    def natural_key(self) -> tuple[str, ...]:
        return tuple(str(getattr(self.record, name)) for name in LOG_NATURAL_KEYS[self.kind])

    @property
    def timestamp_us(self) -> int:
        """Microseconds since the epoch: ``received_at`` for events, else ``timestamp``."""
        if isinstance(self.record, FeedbackEvent):
            stamp = self.record.received_at
        else:
            stamp = self.record.timestamp
        return (stamp - _EPOCH) // timedelta(microseconds=1)

    @property
    def order_key(self) -> tuple[int, str, str, int]:
        """Total order among rows of one natural key: (timestamp, dt, file, row)."""
        return (self.timestamp_us, self.position.dt, self.position.file, self.position.row)
