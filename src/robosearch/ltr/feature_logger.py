"""Asynchronous, crash-safe serving log of the LTR layer (CLAUDE.md 3.2 step 4, 4.6, invariant 6).

``FeatureLogger.log_query`` / ``log_candidates`` only enqueue (a few microseconds) onto a BOUNDED
queue drained by ONE background writer thread that serialises, buffers and rotates Parquet
partitions under the log root (layout, vectors and atomic-write details: ``_logging/layout.py``)::

    <root>/queries/dt=YYYY-MM-DD/part-<seq>-<uuid>.parquet     QueryLogRecord (JSON column)
    <root>/features/dt=YYYY-MM-DD/part-<seq>-<uuid>.parquet    one row per FeatureLog
    <root>/vectors/<xx>/<sha256(query_id)>.npz                 exact float32 query vectors

Contract with the caller (the ``Reranker`` in ``ltr/ranker.py``):

* Build the record with ``query_vectors_ref=logger.ref_for(query_id)`` and pass the same vectors to
  :meth:`FeatureLogger.log_query`; the logger refuses (drops, never raises) a query whose
  record/vector keys/ref disagree, because such a row could not be replayed.
* ``log_query`` returning True means ACCEPTED, not written: if the writer later fails the query
  item (counted in ``errors``), candidate rows of that query that were accepted and written
  become ORPHANS (feature rows with no query record). They cannot be replayed:
  ``read_feature_logs`` / ``iter_training_frames`` count them in ``ReadStats.orphans`` and
  ``read_feature_logs(..., skip_orphans=True)`` leaves them out.
* ``rank_displayed`` is known only after NMS/MMR: log the candidates once with it (or ``None`` when
  ``Reranker.finalize`` never ran). Writing a second row for the same (query, candidate) with a
  LATER timestamp is also fine: readers keep the last row by timestamp.

Failure policy: nothing here raises into the search path. A full queue blocks the producer for at
most ``block_timeout_sec`` (policy ``block``) or not at all (``drop``) and then DROPS THE NEW record
(counted in ``dropped``, rate-limited warning); queued records are never discarded to make room.
Counters (in records, one per ``QueryLogRecord`` / ``FeatureLog``): ``enqueued`` (accepted),
``written`` (inside a visible partition), ``dropped`` (never accepted: full, closed, writer dead or
invalid input), ``errors`` (accepted but lost by a failed write). After ``close()``:
``enqueued == written + errors`` and ``offered == enqueued + dropped``.

Crash safety: every partition is written under a hidden temp name in the same directory, fsynced
and ``os.replace``d, so a visible partition is always complete; a startup sweep removes this
logger's own stale temp files. A query row only becomes visible after its vector file is durable.
The Arrow write path runs once at construction, so the flush done by the ``atexit`` handler also
works in a process that never wrote a partition before.
In-flight loss on SIGKILL / power loss: at most the queue contents plus the unflushed partition
buffers (bounded by ``queue_max_items``, ``max_rows_per_partition``, ``max_bytes_per_partition``
and ``flush_interval_sec``). ``close()`` (also run at interpreter exit) flushes everything.

Mirror hook (ADR-0016): ``on_partition`` is called with every ``queries`` / ``features``
partition after it became visible and durable, outside the logger's locks, from the writer thread
(``flush`` returns after the calls of its partitions) or, for what ``close`` writes itself, from the
closing thread. It must return immediately (``LogShipper.submit``); its result is discarded and
anything it raises is swallowed and counted (``listener_errors``). Without it nothing changes.

Numerics: features are stored as float64 and the query vectors as exact float32, so
:func:`replay_features` reproduces the logged features bit for bit.
"""

from __future__ import annotations

import atexit
import logging
import queue
import threading
import time
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._logging import arrow_io, layout, rows
from robosearch.ltr._logging.config import (
    FeatureLoggerConfig,
    LoggerConfigError,
    default_logger_config_path,
    load_logger_config,
)
from robosearch.ltr._logging.layout import (
    FeatureLogError,
    query_vectors_ref_for,
    scrub_message,
)
from robosearch.ltr._logging.notify import PartitionNotifier, register_mirrored
from robosearch.ltr._logging.reader import (
    NOT_DISPLAYED,
    FeatureSpecMismatch,
    ReadStats,
    TrainingFrame,
    iter_training_frames,
    load_query_vectors,
    read_feature_logs,
    read_query_log,
    replay_features,
)
from robosearch.ltr.base import PartitionListener
from robosearch.schemas import FeatureLog, LogKind, QueryLogRecord, QueryVectorKey

__all__ = [
    "NOT_DISPLAYED",
    "FeatureLogError",
    "FeatureLogger",
    "FeatureLoggerConfig",
    "FeatureSpecMismatch",
    "LoggerConfigError",
    "LoggerStats",
    "ReadStats",
    "TrainingFrame",
    "default_logger_config_path",
    "iter_training_frames",
    "load_logger_config",
    "load_query_vectors",
    "query_vectors_ref_for",
    "read_feature_logs",
    "read_query_log",
    "replay_features",
]

_LOG: Final[logging.Logger] = logging.getLogger("robosearch.ltr.feature_logger")
_WARN_EVERY_SEC: Final[float] = 10.0
_YIELD_EVERY_ROWS: Final[int] = 8


@dataclass(frozen=True, slots=True)
class LoggerStats:
    """Snapshot of the logger counters (records, see the module docstring)."""

    enqueued: int
    written: int
    dropped: int
    errors: int
    partitions: int


@dataclass(frozen=True, slots=True)
class _QueryItem:
    record: QueryLogRecord
    vectors: dict[str, NDArray[np.float32]] | None


@dataclass(frozen=True, slots=True)
class _CandItem:
    logs: tuple[FeatureLog, ...]


@dataclass(frozen=True, slots=True)
class _FlushItem:
    done: threading.Event


class _Stop:
    pass


_STOP: Final[_Stop] = _Stop()
_Item = _QueryItem | _CandItem | _FlushItem | _Stop


@dataclass(slots=True)
class _Buffered[R]:
    arrival: float
    row: R


class FeatureLogger:
    """Thread-safe asynchronous writer of the search log (see the module docstring)."""

    def __init__(
        self,
        root: Path | str,
        config: FeatureLoggerConfig | None = None,
        *,
        on_partition: PartitionListener | None = None,
    ) -> None:
        self._root = Path(root)
        self._config = config if config is not None else load_logger_config()
        self._queue: queue.Queue[_Item] = queue.Queue(maxsize=self._config.queue_max_items)
        self._cond = threading.Condition()
        self._close_lock = threading.Lock()
        self._closed = False
        self._finished = False
        self._inflight = 0
        self._enqueued = 0
        self._written = 0
        self._dropped = 0
        self._errors = 0
        self._partitions = 0
        self._seq = 0
        self._last_warn = 0.0
        self._suppressed = 0
        self._notifier = PartitionNotifier(on_partition, self._warn)
        self._q_buf: list[_Buffered[rows.QueryRow]] = []
        self._f_buf: list[_Buffered[rows.FeatureRow]] = []
        self._root.mkdir(parents=True, exist_ok=True)
        self.swept = layout.sweep_stale_temps(
            self._root, stale_after_sec=self._config.stale_temp_after_sec
        )
        self._warm_up()  # so that the flush at interpreter exit can write
        self._thread = threading.Thread(target=self._run, name="feature-logger", daemon=True)
        self._thread.start()
        _LIVE.add(self)
        if self._notifier.enabled:
            register_mirrored(self)

    # ------------------------------------------------------------------ construction helpers
    def _warm_up(self) -> None:
        """``arrow_io.warm_up``; a failure never stops construction (the writes report it)."""
        try:
            arrow_io.warm_up(self._codec())
        except Exception as exc:
            self._warn(f"the write path could not be warmed up: {exc}")

    @classmethod
    def from_settings(
        cls,
        config: FeatureLoggerConfig | None = None,
        *,
        on_partition: PartitionListener | None = None,
    ) -> FeatureLogger:
        """Logger rooted at ``<settings.data_dir>/<config.log_root>`` (default data/logs/search)."""
        from robosearch.settings import get_settings

        cfg = config if config is not None else load_logger_config()
        return cls(get_settings().data_dir / cfg.log_root, cfg, on_partition=on_partition)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def config(self) -> FeatureLoggerConfig:
        return self._config

    @staticmethod
    def ref_for(query_id: str) -> str:
        """The ``query_vectors_ref`` the record of ``query_id`` must carry (log-root anchored)."""
        return query_vectors_ref_for(query_id)

    @property
    def stats(self) -> LoggerStats:
        with self._cond:
            return LoggerStats(
                self._enqueued, self._written, self._dropped, self._errors, self._partitions
            )

    @property
    def listener_errors(self) -> int:
        """``on_partition`` calls that raised (swallowed; the local log is unaffected)."""
        return self._notifier.errors

    def __enter__(self) -> FeatureLogger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    # ------------------------------------------------------------------ producer API
    def log_query(
        self,
        record: QueryLogRecord,
        query_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None = None,
    ) -> bool:
        """Persist ``record`` and its query vectors. Returns False if it was dropped; never raises.

        The vectors are copied here (the caller may reuse its arrays) and must match
        ``record.vector_keys``; ``record.query_vectors_ref`` must equal ``ref_for(query_id)``.
        """
        try:
            vectors = self._checked_vectors(record, query_vectors)
        except ValueError as exc:
            self._drop(1, f"invalid query log input rejected: {exc}")
            return False
        return self._offer(_QueryItem(record, vectors), 1)

    def log_candidates(self, logs: Sequence[FeatureLog]) -> bool:
        """Persist candidate feature rows. Returns False if they were dropped; never raises."""
        items = tuple(logs)
        if not items:
            return True
        return self._offer(_CandItem(items), len(items))

    def flush(self, timeout: float | None = 30.0) -> bool:
        """Block until everything accepted so far is in a visible partition (False on timeout)."""
        done = threading.Event()
        with self._cond:
            if self._closed or not self._thread.is_alive():
                return False
            self._inflight += 1
        try:
            try:
                self._queue.put(_FlushItem(done), timeout=timeout)
            except queue.Full:
                return False
        finally:
            with self._cond:
                self._inflight -= 1
                self._cond.notify_all()
        return done.wait(timeout)

    def close(self) -> None:
        """Flush and stop. Idempotent, thread-safe, bounded by ``close_timeout_sec``."""
        try:
            self._close()
        finally:
            self._notifier.deliver()  # what close wrote itself: reported outside its lock

    def _close(self) -> None:
        with self._close_lock:
            if self._finished:
                return
            with self._cond:
                self._closed = True
                self._cond.wait_for(
                    lambda: self._inflight == 0, timeout=self._config.block_timeout_sec + 5.0
                )
            deadline = time.monotonic() + self._config.close_timeout_sec
            while self._thread.is_alive() and time.monotonic() < deadline:
                try:
                    self._queue.put(_STOP, timeout=0.1)
                    break
                except queue.Full:
                    continue
            self._thread.join(max(0.0, deadline - time.monotonic()))
            if self._thread.is_alive():
                self._warn("feature logger writer did not finish within close_timeout_sec")
            else:
                self._recover_inline()
            self._finished = True

    # ------------------------------------------------------------------ producer internals
    def _checked_vectors(
        self,
        record: QueryLogRecord,
        query_vectors: Mapping[QueryVectorKey, NDArray[np.float32]] | None,
    ) -> dict[str, NDArray[np.float32]] | None:
        if not query_vectors:
            if record.vector_keys:
                raise ValueError(f"query {record.query_id!r} lists vector_keys but no vectors")
            return None
        if set(query_vectors) != set(record.vector_keys):
            raise ValueError("query_vectors keys differ from record.vector_keys")
        if record.query_vectors_ref != query_vectors_ref_for(record.query_id):
            raise ValueError("record.query_vectors_ref must equal ref_for(query_id)")
        out: dict[str, NDArray[np.float32]] = {}
        for key in record.vector_keys:  # record order = QueryContext order
            vec = np.array(query_vectors[key], dtype=np.float32, order="C", copy=True)
            if vec.ndim != 1 or vec.size == 0 or not bool(np.isfinite(vec).all()):
                raise ValueError(f"query vector {key.value} must be 1-D, non-empty and finite")
            out[key.value] = vec
        return out

    def _offer(self, item: _QueryItem | _CandItem, n_records: int) -> bool:
        with self._cond:
            if self._closed:
                self._dropped += n_records
                return False
            if not self._thread.is_alive():
                self._dropped += n_records
                self._warn_locked("feature logger writer is not running; record dropped")
                return False
            self._inflight += 1
        accepted = False
        try:
            try:
                if self._config.full_policy == "block" and self._config.block_timeout_sec > 0:
                    self._queue.put(item, timeout=self._config.block_timeout_sec)
                else:
                    self._queue.put_nowait(item)
                accepted = True
            except queue.Full:
                pass
        finally:
            with self._cond:
                self._inflight -= 1
                if accepted:
                    self._enqueued += n_records
                else:
                    self._dropped += n_records
                    self._warn_locked(
                        f"feature log queue full ({self._config.queue_max_items} items); "
                        "dropping new records"
                    )
                self._cond.notify_all()
        return accepted

    def _drop(self, n_records: int, message: str) -> None:
        with self._cond:
            self._dropped += n_records
            self._warn_locked(message)

    def _warn(self, message: str) -> None:
        with self._cond:
            self._warn_locked(message)

    def _warn_locked(self, message: str) -> None:
        """Rate-limited, path/secret-scrubbed warning (caller holds ``_cond``)."""
        now = time.monotonic()
        if now - self._last_warn < _WARN_EVERY_SEC and self._last_warn != 0.0:
            self._suppressed += 1
            return
        suffix = f" ({self._suppressed} similar warnings suppressed)" if self._suppressed else ""
        self._suppressed = 0
        self._last_warn = now
        _LOG.warning("%s%s", scrub_message(message), suffix)

    # ------------------------------------------------------------------ writer thread
    def _run(self) -> None:
        try:
            while True:
                try:
                    item = self._queue.get(timeout=self._next_wait())
                except queue.Empty:
                    self._flush_due(force=False)
                    continue
                if isinstance(item, _Stop):
                    break
                self._process(item)
                self._flush_due(force=False)
            self._flush_due(force=True)
        except BaseException as exc:
            _LOG.error("feature logger writer died: %s", scrub_message(repr(exc)))

    def _next_wait(self) -> float:
        oldest = [b[0].arrival for b in (self._q_buf, self._f_buf) if b]
        if not oldest:
            return self._config.flush_interval_sec
        due = min(oldest) + self._config.flush_interval_sec - time.monotonic()
        return max(0.001, min(due, self._config.flush_interval_sec))

    def _process(self, item: _Item) -> None:
        if isinstance(item, _FlushItem):
            try:
                self._flush_due(force=True)
            finally:
                item.done.set()
            return
        if isinstance(item, _Stop):
            return
        n = 1 if isinstance(item, _QueryItem) else len(item.logs)
        try:
            self._handle(item)
        except Exception as exc:
            self._count_errors(n, f"could not log a record: {exc}")

    def _handle(self, item: _QueryItem | _CandItem) -> None:
        """Serialise one queue item into the partition buffers (writer thread only)."""
        now = time.monotonic()
        if isinstance(item, _QueryItem):
            if item.vectors is not None:  # durable BEFORE the row can become visible
                layout.write_vectors_file(self._root, item.record.query_id, item.vectors)
            self._q_buf.append(_Buffered(now, rows.query_row(item.record)))
            return
        for i, log in enumerate(item.logs):
            self._f_buf.append(_Buffered(now, rows.feature_row(log)))
            if i % _YIELD_EVERY_ROWS == _YIELD_EVERY_ROWS - 1:
                time.sleep(0)  # let search threads take the GIL (pydantic holds it)

    # ------------------------------------------------------------------ flushing
    def _flush_due(self, *, force: bool) -> None:
        self._flush_kind(self._q_buf, force, "queries")
        self._flush_kind(self._f_buf, force, "features")

    def _flush_kind(
        self,
        buffer: list[_Buffered[Any]],
        force: bool,
        kind: str,
    ) -> None:
        """Write full / aged / forced chunks; each chunk is ONE partition (one UTC date)."""
        cfg = self._config
        while buffer:
            size = sum(b.row.size for b in buffer)
            aged = time.monotonic() - buffer[0].arrival >= cfg.flush_interval_sec
            if not (
                force
                or aged
                or len(buffer) >= cfg.max_rows_per_partition
                or size >= cfg.max_bytes_per_partition
            ):
                return
            day = rows.dt_of_us(buffer[0].row.ts_us)
            take, taken_bytes = 0, 0
            for b in buffer:
                if (
                    take >= cfg.max_rows_per_partition
                    or (take > 0 and taken_bytes + b.row.size > cfg.max_bytes_per_partition)
                    or rows.dt_of_us(b.row.ts_us) != day
                ):
                    break
                take += 1
                taken_bytes += b.row.size
            try:
                target = self._write_partition(kind, day, [c.row for c in buffer[:take]])
            except Exception as exc:
                del buffer[:take]
                self._count_errors(take, f"partition write failed: {exc}")
                continue
            # A BaseException (a dying writer) propagates with the chunk still buffered, so
            # close() can retry it inline.
            del buffer[:take]
            with self._cond:
                self._written += take
                self._partitions += 1
            self._notifier.add(LogKind(kind), target)
            if threading.current_thread() is self._thread:  # holds no lock here
                self._notifier.deliver()

    def _write_partition(self, kind: str, day: str, chunk: list[Any]) -> Path:
        self._seq += 1
        name = f"part-{self._seq:06d}-{layout.new_uuid_hex()}.parquet"
        target = self._root / kind / f"dt={day}" / name
        codec = self._codec()
        write = arrow_io.write_queries if kind == "queries" else arrow_io.write_features
        layout.atomic_write(target, lambda handle: write(handle, chunk, codec))
        return target

    def _codec(self) -> str | None:
        return None if self._config.compression == "none" else self._config.compression

    def _count_errors(self, n: int, message: str) -> None:
        with self._cond:
            self._errors += n
            self._warn_locked(message)

    def _recover_inline(self) -> None:
        """After the writer is gone: drain what is left and flush it from the closing thread."""
        try:
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                if isinstance(item, _Stop):
                    continue
                self._process(item)
            self._flush_due(force=True)
        except Exception as exc:
            n = len(self._q_buf) + len(self._f_buf)
            self._q_buf.clear()
            self._f_buf.clear()
            self._count_errors(n, f"inline flush failed: {exc}")
        leftover = len(self._q_buf) + len(self._f_buf)
        if leftover:  # a BaseException interrupted the final flush
            self._q_buf.clear()
            self._f_buf.clear()
            self._count_errors(leftover, "records lost: writer interrupted during close")


_LIVE: weakref.WeakSet[FeatureLogger] = weakref.WeakSet()


def _close_all_loggers() -> None:
    for lg in list(_LIVE):
        lg.close()


atexit.register(_close_all_loggers)
