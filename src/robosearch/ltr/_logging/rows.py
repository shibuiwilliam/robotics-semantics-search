"""Row objects of the two search-log tables (pure Python; Arrow lives in ``arrow_io.py``).

``queries``  : ids + the full ``QueryLogRecord`` as a JSON column (the schema is the contract).
``features`` : ids, ranks, ``model_version``, timestamp, the ``CandidateInputs`` JSON and one
float64 column ``f_<name>`` per ``FEATURE_SPEC`` feature (exact values; Parquet stores float64
losslessly, so a replay can compare at 1e-6 and in fact at 0).

Each features partition records the feature names and ``feature_spec_hash`` in its Parquet
key-value metadata so a reader refuses partitions written under a different ``FEATURE_SPEC``
instead of silently mis-aligning columns.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from robosearch.schemas import FeatureLog, QueryLogRecord, feature_names

__all__ = [
    "FEATURE_COLUMN_PREFIX",
    "FeatureRow",
    "QueryRow",
    "dt_of_us",
    "feature_columns",
    "feature_log_from_row",
    "feature_row",
    "from_us",
    "query_row",
    "to_us",
]

FEATURE_COLUMN_PREFIX: Final[str] = "f_"
_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)
_ONE_US: Final[timedelta] = timedelta(microseconds=1)

META_SPEC_HASH: Final[bytes] = b"robosearch.feature_spec_hash"
META_FEATURE_NAMES: Final[bytes] = b"robosearch.feature_names"
META_VERSION: Final[bytes] = b"robosearch.log_version"
LOG_VERSION: Final[str] = "1"

_NAMES: Final[tuple[str, ...]] = feature_names()


def feature_columns() -> tuple[str, ...]:
    """Feature column names in ``FEATURE_SPEC`` order."""
    return tuple(FEATURE_COLUMN_PREFIX + n for n in _NAMES)


def to_us(ts: datetime) -> int:
    """Microseconds since the epoch of an aware datetime (exact integer arithmetic)."""
    return (ts - _EPOCH) // _ONE_US


def from_us(us: int) -> datetime:
    return _EPOCH + timedelta(microseconds=us)


def dt_of_us(us: int) -> str:
    """UTC calendar date ``YYYY-MM-DD`` of a microsecond timestamp (the partition key)."""
    return from_us(us).date().isoformat()


@dataclass(frozen=True, slots=True)
class QueryRow:
    query_id: str
    ts_us: int
    ranking_profile: str
    model_version: str | None
    spec_hash: str
    ref: str | None
    record_json: str

    @property
    def size(self) -> int:
        return len(self.record_json) + 200


@dataclass(frozen=True, slots=True)
class FeatureRow:
    query_id: str
    candidate_id: str
    ranking_profile: str
    ts_us: int
    model_version: str | None
    rank_pre: int
    rank_displayed: int | None
    candidate_json: str
    values: tuple[float, ...]

    @property
    def size(self) -> int:
        return len(self.candidate_json) + 8 * len(self.values) + 200


def query_row(record: QueryLogRecord) -> QueryRow:
    return QueryRow(
        query_id=record.query_id,
        ts_us=to_us(record.timestamp),
        ranking_profile=str(record.ranking_profile.value),
        model_version=record.model_version,
        spec_hash=record.manifest_feature_spec_hash,
        ref=record.query_vectors_ref,
        record_json=record.model_dump_json(),
    )


def feature_row(log: FeatureLog) -> FeatureRow:
    return FeatureRow(
        query_id=log.query_id,
        candidate_id=log.candidate_id,
        ranking_profile=str(log.ranking_profile.value),
        ts_us=to_us(log.timestamp),
        model_version=log.model_version,
        rank_pre=log.rank_pre_postprocess,
        rank_displayed=log.rank_displayed,
        candidate_json=log.candidate.model_dump_json(),
        values=tuple(float(log.features[n]) for n in _NAMES),
    )


def feature_log_from_row(row: dict[str, Any]) -> FeatureLog:
    """Rebuild (and re-validate) a ``FeatureLog`` from one row dict (``timestamp`` in us)."""
    return FeatureLog.model_validate(
        {
            "query_id": row["query_id"],
            "ranking_profile": row["ranking_profile"],
            "candidate_id": row["candidate_id"],
            "features": {n: row[FEATURE_COLUMN_PREFIX + n] for n in _NAMES},
            "rank_pre_postprocess": row["rank_pre_postprocess"],
            "rank_displayed": row["rank_displayed"],
            "candidate": json.loads(row["candidate_json"]),
            "model_version": row["model_version"],
            "timestamp": from_us(row["timestamp"]),
        }
    )
