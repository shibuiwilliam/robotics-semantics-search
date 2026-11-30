"""On-disk side of the feedback log: rows, atomic partition writes, ordered reads, temp sweep.

Layout, columns and the total order of duplicates are frozen in ``robosearch.schemas.feedback``.
The atomic write, partition name patterns and temp-file names are those of the search log
(``ltr/_logging/layout.py``); partitions are read with ``ltr/_logging/arrow_io.py``.

Nothing here writes outside the log root. Error messages name only root-relative partition paths
and exception types (an exception text may hold an absolute path or a record value).
"""

from __future__ import annotations

import importlib
import io
import logging
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel

from robosearch.ltr._logging import arrow_io, layout, rows
from robosearch.ltr._logging.layout import FeatureLogError
from robosearch.schemas import AssignmentRecord, FeedbackEvent, ImpressionRecord

__all__ = [
    "ASSIGNMENTS",
    "EVENTS",
    "IMPRESSIONS",
    "KINDS",
    "Compression",
    "FeedbackLogError",
    "LoggedRow",
    "PartitionWriter",
    "RateLimitedWarner",
    "Row",
    "assignment_row",
    "describe_error",
    "event_row",
    "impression_row",
    "parse_record",
    "scan_partition",
    "sweep_stale_temps",
]

IMPRESSIONS: Final[str] = "impressions"
ASSIGNMENTS: Final[str] = "assignments"
EVENTS: Final[str] = "events"
KINDS: Final[tuple[str, ...]] = (IMPRESSIONS, ASSIGNMENTS, EVENTS)

Compression = Literal["zstd", "snappy", "none"]
Row = Mapping[str, str | int | None]
"""One record as ``column -> value``; ``timestamp`` is int64 microseconds since the epoch, UTC."""

_QUERY_COLUMNS: Final[tuple[str, ...]] = (
    "query_id",
    "timestamp",
    "ranking_profile",
    "model_version",
    "record_json",
)
_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    IMPRESSIONS: _QUERY_COLUMNS,
    ASSIGNMENTS: _QUERY_COLUMNS,
    EVENTS: ("event_id", "query_id", "segment_id", "timestamp", "record_json"),
}
_NULLABLE: Final[frozenset[str]] = frozenset({"model_version"})
_META_VERSION: Final[bytes] = b"robosearch.feedback_log_version"
_WARN_EVERY_SEC: Final[float] = 10.0

_pa: Any = importlib.import_module("pyarrow")
_pq: Any = importlib.import_module("pyarrow.parquet")


class FeedbackLogError(FeatureLogError):
    """The feedback log is malformed or unreadable."""


def describe_error(exc: BaseException) -> str:
    """Exception type (plus the errno text): never the message, which may hold paths or values."""
    if isinstance(exc, OSError) and exc.errno is not None:
        return f"{type(exc).__name__}: {os.strerror(exc.errno)}"
    return type(exc).__name__


class RateLimitedWarner:
    """Thread-safe warning that repeats at most every ten seconds (scrubbed)."""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger
        self._lock = threading.Lock()
        self._last: float | None = None
        self._suppressed = 0

    def __call__(self, message: str) -> None:
        with self._lock:
            now = time.monotonic()
            if self._last is not None and now - self._last < _WARN_EVERY_SEC:
                self._suppressed += 1
                return
            suffix = (
                f" ({self._suppressed} similar warnings suppressed)" if self._suppressed else ""
            )
            self._last = now
            self._suppressed = 0
        self._logger.warning("%s%s", layout.scrub_message(message), suffix)


# ------------------------------------------------------------------------------ rows
def impression_row(record: ImpressionRecord, record_json: str) -> Row:
    return {
        "query_id": record.query_id,
        "timestamp": rows.to_us(record.timestamp),
        "ranking_profile": record.ranking_profile.value,
        "model_version": record.model_version,
        "record_json": record_json,
    }


def assignment_row(record: AssignmentRecord, record_json: str) -> Row:
    return {
        "query_id": record.query_id,
        "timestamp": rows.to_us(record.timestamp),
        "ranking_profile": record.ranking_profile.value,
        "model_version": record.model_version,  # the assigned arm's
        "record_json": record_json,
    }


def event_row(event: FeedbackEvent, record_json: str) -> Row:
    return {
        "event_id": event.event_id,
        "query_id": event.query_id,
        "segment_id": event.segment_id,
        "timestamp": rows.to_us(event.received_at),
        "record_json": record_json,
    }


# ------------------------------------------------------------------------------ writing
def _table(kind: str, chunk: Sequence[Row]) -> Any:
    pa = _pa
    columns = _COLUMNS[kind]
    types: dict[str, Any] = {c: pa.int64() if c == "timestamp" else pa.string() for c in columns}
    schema = pa.schema(
        [pa.field(c, types[c], nullable=c in _NULLABLE) for c in columns],
        metadata={_META_VERSION: b"1"},
    )
    return pa.table(
        {c: pa.array([row[c] for row in chunk], types[c]) for c in columns}, schema=schema
    )


class PartitionWriter:
    """Atomic writes of partitions under one root; the name counter continues across restarts."""

    def __init__(self, root: Path, compression: Compression = "zstd") -> None:
        self._root = root
        self._codec: str = compression
        self._lock = threading.Lock()
        self._written = 0
        # pyarrow imports pandas lazily on its first array build, which raises during interpreter
        # shutdown: run the whole write path once now so the flush at exit works.
        _pq.write_table(_table(EVENTS, []), io.BytesIO(), compression=self._codec)
        self._seq = max(
            (
                int(path.name.split("-")[1])
                for kind in KINDS
                for path in layout.partition_files(root, kind)
            ),
            default=0,
        )

    @property
    def partitions_written(self) -> int:
        with self._lock:
            return self._written

    def write(self, kind: str, day: str, chunk: Sequence[Row]) -> Path:
        """One durable, atomically published partition ``<kind>/dt=<day>/part-...``; its path.

        All rows must carry a ``timestamp`` of the UTC date ``day``. Raises on failure; then no
        partition is visible.
        """
        table = _table(kind, chunk)
        with self._lock:
            self._seq += 1
            seq = self._seq
        directory = self._root / kind / f"dt={day}"
        if not directory.is_dir():
            directory.mkdir(parents=True, exist_ok=True)
            # make the new directory entries durable too (atomic_write syncs only `directory`)
            for parent in (directory.parent, self._root, self._root.parent):
                layout.fsync_dir(parent)
        target = directory / f"part-{seq:06d}-{layout.new_uuid_hex()}.parquet"
        layout.atomic_write(
            target, lambda handle: _pq.write_table(table, handle, compression=self._codec)
        )
        with self._lock:
            self._written += 1
        return target


# ------------------------------------------------------------------------------ reading
@dataclass(frozen=True, slots=True)
class LoggedRow:
    """One stored row, as far as readers need it."""

    key: str
    """``query_id`` (impressions, assignments) or ``event_id`` (events)."""
    ts_us: int
    record_json: str
    where: str
    """Root-relative partition path, for error messages."""


def scan_partition(path: Path, kind: str) -> list[LoggedRow]:
    """Rows of one partition in file order (``partition_files`` order is ``(dt, file name)``)."""
    where = f"{kind}/{path.parent.name}/{path.name}"
    key_column = "event_id" if kind == EVENTS else "query_id"
    try:
        data = arrow_io.read_partition(path, [key_column, "timestamp", "record_json"])
    except (FeatureLogError, ValueError, TypeError) as exc:
        cause = exc.__cause__ if exc.__cause__ is not None else exc
        raise FeedbackLogError(
            f"unreadable feedback partition {where}: {describe_error(cause)}"
        ) from None
    out: list[LoggedRow] = []
    for key, ts, blob in zip(data[key_column], data["timestamp"], data["record_json"], strict=True):
        if not isinstance(key, str) or not isinstance(ts, int) or not isinstance(blob, str):
            raise FeedbackLogError(f"feedback partition {where} has a null or mistyped column")
        out.append(LoggedRow(key, ts, blob, where))
    return out


def parse_record[M: BaseModel](model: type[M], row: LoggedRow) -> M:
    """``record_json`` is authoritative: validate it through its L1 model."""
    try:
        return model.model_validate_json(row.record_json)
    except ValueError:
        raise FeedbackLogError(f"invalid {model.__name__} in {row.where}") from None


# ------------------------------------------------------------------------------ sweep
def sweep_stale_temps(root: Path, *, stale_after_sec: float) -> int:
    """Remove stale temp files of the feedback partitions (rule of the search-log sweep).

    A temp file is stale when its owning process is gone or it is older than ``stale_after_sec``.
    Files with any other name are never touched.
    """
    removed = 0
    now = time.time()
    for kind in KINDS:
        for _, directory in layout.partition_dirs(root, kind):
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                match = layout.TEMP_NAME_RE.fullmatch(entry.name)
                if match is None:
                    continue
                try:
                    pid = int(match.group(1))
                    alive = layout.pid_alive(pid)
                    if alive and now - entry.stat().st_mtime < stale_after_sec:
                        continue
                    entry.unlink()
                    removed += 1
                except OSError:
                    continue
    return removed
