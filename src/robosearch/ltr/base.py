"""Log-mirror Protocols of the LTR layer (CLAUDE.md 3.3, invariant 1; ADR-0016).

L5 (``ltr``). Imports only ``robosearch.schemas``.

The serving logs are written to local Parquet exactly as before; that is the source of truth. A
mirror receives COPIES of already published partitions, either live (a :data:`PartitionListener`
hands the path to a :class:`PartitionShipper`) or by backfill from the local directories. Nothing
on the serving or logging path waits for a mirror or sees its errors.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from robosearch.schemas import LogEntry, LogKind

__all__ = ["LogSink", "PartitionListener", "PartitionShipper", "ShipperStats"]

type PartitionListener = Callable[[LogKind, Path], object]
"""Called by a local log writer AFTER a partition of that kind became visible and durable, with
its path. It must return immediately; the writer discards its result and swallows (and counts)
anything it raises."""


@runtime_checkable
class LogSink(Protocol):
    """A queryable mirror of the local logs. Calls may block on the network; thread-safe.

    Every operation raises :class:`~robosearch.schemas.errors.LogSinkError` on failure (never a
    driver exception), with no credential and no record content in the message.
    """

    def ensure_schema(self) -> None:
        """Create the tables if absent; idempotent. Never alters or drops existing data. An
        existing table of an incompatible shape is an error."""
        ...

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        """Store rows of one table; returns the number sent. Durable on return.

        Idempotent: sending an entry with the same natural key and ``order_key`` again does not
        change what :meth:`read` or :meth:`count` return. Entries of another kind raise
        ``ValueError`` before anything is sent. After a ``LogSinkError`` any subset may have
        been stored, and sending the whole batch again is correct.
        """
        ...

    def read(self, kind: LogKind, *, query_ids: Collection[str] | None = None) -> list[LogEntry]:
        """The surviving row per natural key (``schemas.LOG_DUPLICATE_RULES`` over
        ``order_key``), as validated records equal to the ones written (floats bit-exact),
        sorted by natural key."""
        ...

    def count(self, kind: LogKind) -> int:
        """Number of distinct natural keys stored."""
        ...

    def close(self) -> None:
        """Release the connection; idempotent."""
        ...


@dataclass(frozen=True, slots=True)
class ShipperStats:
    """Counters of a :class:`PartitionShipper`, in partitions unless stated.

    ``accepted == shipped + failed + pending``; ``dropped`` were never accepted. A dropped or
    failed partition is still on disk and is delivered by a later backfill.
    """

    accepted: int
    shipped: int
    failed: int
    dropped: int
    pending: int
    rows_shipped: int


@runtime_checkable
class PartitionShipper(Protocol):
    """Bounded, asynchronous delivery of published partitions to a :class:`LogSink`."""

    def submit(self, kind: LogKind, partition: Path) -> bool:
        """Queue one partition. Never blocks, never raises, does no I/O; ``False`` when the
        bounded queue is full or the shipper is closed. Usable as a
        :data:`PartitionListener`."""
        ...

    def stats(self) -> ShipperStats: ...

    def flush(self, timeout_sec: float) -> bool:
        """Wait until nothing is pending; ``False`` on timeout. ``True`` does not imply that
        every partition was delivered (see ``stats().failed``)."""
        ...

    def close(self, timeout_sec: float = 5.0) -> None:
        """Stop within about ``timeout_sec``; idempotent; never raises. A hung sink cannot keep
        the process alive (the worker is a daemon thread)."""
        ...
