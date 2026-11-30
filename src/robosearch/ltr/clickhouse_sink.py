"""ClickHouse implementation of the log mirror (ADR-0016). The only importer of
``clickhouse_connect`` (import contract C9); the driver is loaded when a sink is constructed, so
the default install never needs it.

Tables (``<prefix>search_queries``, ``search_features``, ``search_impressions``,
``search_assignments``, ``feedback_events``) are ``ReplacingMergeTree`` without a version column,
ordered by ``(<natural key>, ts, src_dt, src_file, src_row)``: only a re-sent local row collapses
and every distinct local row is kept. Reads use ``FINAL`` and then keep the first or last row per
natural key over that order (``schemas.LOG_DUPLICATE_RULES``) with ``ORDER BY ... LIMIT 1 BY``
(which, unlike a bare ``argMax``, keeps a NULL ``rank_displayed``). ``record_json`` is
authoritative; a ``FeatureLog`` is rebuilt from its columns and validated again.

Nothing is inserted into unchecked tables: before its first insert, and again after any failed
operation (the tables may be gone, or the server replaced), :meth:`ClickHouseLogSink.write` runs
the ``ensure_schema`` check itself, which creates missing tables. While any existing table has an
incompatible shape every write fails and no row is sent to any table. A table replaced from
outside while no operation fails is only noticed at the next check.

Connection rules: the host must be loopback unless ``allow_remote``; an HTTP proxy of the
environment is never used for a loopback host and redirects are not followed there; the connection
is made on first use. Every failure is a :class:`~robosearch.schemas.errors.LogSinkError` that
names the operation, the table, the driver's exception type and the server's numeric error code,
never the server's text (it may quote a record) and never a credential.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import ipaddress
import re
import threading
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final, Self, cast

from robosearch.ltr._logging.rows import FEATURE_COLUMN_PREFIX, feature_log_from_row
from robosearch.schemas import (
    LOG_DUPLICATE_RULES,
    LOG_NATURAL_KEYS,
    LOG_RECORD_TYPES,
    DuplicateRule,
    FeatureLog,
    FeedbackEvent,
    LogEntry,
    LogKind,
    LogPosition,
    LogRecord,
    QueryLogRecord,
    feature_spec_hash,
)
from robosearch.schemas.errors import LogSinkError
from robosearch.settings import Settings

__all__ = ["ClickHouseLogSink"]

_OPTION_KEYS: Final[frozenset[str]] = frozenset(
    {"host", "port", "secure", "database", "username", "password"}
)
"""The keys of ``Settings.clickhouse_client_options``. Anything else (a proxy, a DSN, ...) could
send the logs somewhere the loopback check does not see, so it is refused."""
_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_]{0,63})?")
_CODE_RE: Final[re.Pattern[str]] = re.compile(r"\bCode: (\d{1,6})\b|\bcode (\d{1,6})\b")
_ID_CHUNK: Final[int] = 1_000
"""``query_ids`` per request."""

_TABLE_SUFFIX: Final[Mapping[LogKind, str]] = {
    LogKind.queries: "search_queries",
    LogKind.features: "search_features",
    LogKind.impressions: "search_impressions",
    LogKind.assignments: "search_assignments",
    LogKind.events: "feedback_events",
}

Column = tuple[str, str]
_QUERY_ID: Final[Column] = ("query_id", "String")
_PROFILE: Final[Column] = ("ranking_profile", "String")
_VERSION: Final[Column] = ("model_version", "Nullable(String)")
_RECORD: Final[Column] = ("record_json", "String")
_BY_QUERY: Final[tuple[Column, ...]] = (_QUERY_ID, _PROFILE, _VERSION, _RECORD)
_DATA_COLUMNS: Final[Mapping[LogKind, tuple[Column, ...]]] = {
    LogKind.queries: (
        _QUERY_ID,
        _PROFILE,
        _VERSION,
        ("feature_spec_hash", "String"),
        ("query_vectors_ref", "Nullable(String)"),
        _RECORD,
    ),
    LogKind.features: (
        _QUERY_ID,
        ("candidate_id", "String"),
        _PROFILE,
        _VERSION,
        ("rank_pre_postprocess", "UInt32"),
        ("rank_displayed", "Nullable(UInt32)"),
        ("feature_spec_hash", "String"),
        ("features", "Map(String, Float64)"),
        ("candidate_json", "String"),
    ),
    LogKind.impressions: _BY_QUERY,
    LogKind.assignments: _BY_QUERY,
    LogKind.events: (("event_id", "String"), _QUERY_ID, ("segment_id", "String"), _RECORD),
}
_POSITION_COLUMNS: Final[tuple[Column, ...]] = (
    ("ts", "DateTime64(6, 'UTC')"),
    ("src_dt", "Date"),
    ("src_file", "String"),
    ("src_row", "UInt32"),
)
_ORDER_COLUMNS: Final[tuple[str, ...]] = tuple(name for name, _ in _POSITION_COLUMNS)

# What the column types above can hold exactly (the server would clamp, not refuse).
_DATE_MIN: Final[date] = date(1970, 1, 1)
_DATE_MAX: Final[date] = date(2149, 6, 6)
_TS_MIN_US: Final[int] = -2_208_988_800_000_000  # 1900-01-01
_TS_MAX_US: Final[int] = 10_413_791_999_999_999  # 2299-12-31T23:59:59.999999


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _failure(operation: str, table: str, exc: Exception) -> LogSinkError:
    """The scrubbed error: type and numeric server code only."""
    code = getattr(exc, "code", None)
    if not isinstance(code, int):
        found = _CODE_RE.search(str(exc))
        code = None if found is None else int(found.group(1) or found.group(2))
    detail = type(exc).__name__ + ("" if code is None else f", server code {code}")
    return LogSinkError(f"ClickHouse {operation} failed on {table} ({detail})")


def _row(entry: LogEntry) -> list[Any]:
    """One insert row: the data columns of the table, then the position columns."""
    day = date.fromisoformat(entry.position.dt)
    stamp = entry.timestamp_us
    if not (_DATE_MIN <= day <= _DATE_MAX and _TS_MIN_US <= stamp <= _TS_MAX_US):
        raise ValueError("date outside the storable range")
    record = entry.record
    data: list[Any]
    if isinstance(record, QueryLogRecord):
        data = [
            record.query_id,
            record.ranking_profile.value,
            record.model_version,
            record.manifest_feature_spec_hash,
            record.query_vectors_ref,
            record.model_dump_json(),
        ]
    elif isinstance(record, FeatureLog):
        data = [
            record.query_id,
            record.candidate_id,
            record.ranking_profile.value,
            record.model_version,
            record.rank_pre_postprocess,
            record.rank_displayed,
            feature_spec_hash(),  # a FeatureLog instance is validated against the current spec
            dict(record.features),
            record.candidate.model_dump_json(),
        ]
    elif isinstance(record, FeedbackEvent):
        data = [record.event_id, record.query_id, record.segment_id, record.model_dump_json()]
    else:  # ImpressionRecord, AssignmentRecord (the assigned arm's version)
        data = [
            record.query_id,
            record.ranking_profile.value,
            record.model_version,
            record.model_dump_json(),
        ]
    return [*data, stamp, day, entry.position.file, entry.position.row]


def _record(kind: LogKind, row: Mapping[str, Any]) -> LogRecord:
    if kind is LogKind.features:
        features: Mapping[str, float] = row["features"]
        flat: dict[str, Any] = {FEATURE_COLUMN_PREFIX + k: v for k, v in features.items()}
        flat.update(row)
        flat["timestamp"] = row["ts_us"]
        return feature_log_from_row(flat)
    return cast("LogRecord", LOG_RECORD_TYPES[kind].model_validate_json(row["record_json"]))


@dataclass(frozen=True, slots=True)
class _Timeouts:
    connect_sec: int
    send_receive_sec: int


class ClickHouseLogSink:
    """A ``LogSink`` on one ClickHouse database. Thread-safe; calls block on the network, each
    request for at most the connect plus the send/receive timeout."""

    def __init__(
        self,
        settings_options: Mapping[str, object],
        *,
        table_prefix: str = "rs_",
        allow_remote: bool = False,
        connect_timeout_sec: int = 2,
        send_receive_timeout_sec: int = 30,
        insert_batch_rows: int = 10_000,
    ) -> None:
        """``settings_options``: ``Settings.clickhouse_client_options()`` (CONTAINS SECRETS).
        Does not connect. Raises ``LogSinkError`` for unusable options or a missing driver."""
        for name, value in (
            ("connect_timeout_sec", connect_timeout_sec),
            ("send_receive_timeout_sec", send_receive_timeout_sec),
            ("insert_batch_rows", insert_batch_rows),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1")
        if _PREFIX_RE.fullmatch(table_prefix) is None:
            raise ValueError("table_prefix must be empty or a plain identifier of up to 64 chars")
        unknown = sorted(set(settings_options) - _OPTION_KEYS)
        if unknown:
            raise LogSinkError(f"unsupported ClickHouse client option(s): {', '.join(unknown)}")
        host = settings_options.get("host")
        if not isinstance(host, str):
            raise LogSinkError("the ClickHouse client options need a host")
        self._loopback = _is_loopback(host)
        if not (self._loopback or allow_remote):
            raise LogSinkError(
                "the ClickHouse host is not a loopback address; allow remote services explicitly"
            )
        try:
            self._driver: Any = importlib.import_module("clickhouse_connect")
            self._httputil: Any = importlib.import_module("clickhouse_connect.driver.httputil")
        except ImportError:
            raise LogSinkError(
                "the ClickHouse driver is not installed; install the clickhouse extra"
            ) from None
        self._options: dict[str, object] = dict(settings_options)
        self._prefix = table_prefix
        self._timeouts = _Timeouts(connect_timeout_sec, send_receive_timeout_sec)
        self._batch = insert_batch_rows
        self._state = threading.Lock()  # client and closed flag; never held during I/O
        self._connecting = threading.Lock()  # one connection attempt at a time
        self._client: Any = None
        self._pool: Any = None  # loopback only; one per sink, reused by every attempt
        self._closed = False
        self._checking = threading.Lock()  # one schema check at a time; close() never takes it
        self._schema_ok = False  # (under _state) the tables passed a check after the last failure
        self._failures = 0  # (under _state) failed operations

    @classmethod
    def from_settings(cls, settings: Settings, *, table_prefix: str = "rs_") -> Self:
        """From the typed settings. Raises ``ServiceConfigError`` without a ClickHouse user."""
        return cls(
            settings.clickhouse_client_options(),
            table_prefix=table_prefix,
            allow_remote=settings.allow_remote_services,
        )

    def table_name(self, kind: LogKind) -> str:
        return self._prefix + _TABLE_SUFFIX[kind]

    # ------------------------------------------------------------------ connection
    def _usable_client(self) -> Any:
        """The connected client or ``None``; refuses a closed sink."""
        with self._state:
            if self._closed:
                raise LogSinkError("the ClickHouse log sink is closed")
            return self._client

    def _connected(self) -> Any:
        client = self._usable_client()
        if client is not None:
            return client
        with self._connecting:
            client = self._usable_client()
            if client is not None:
                return client
            extra: dict[str, Any] = {}
            if self._loopback:
                extra["pool_mgr"] = self._loopback_pool()
            client = self._driver.get_client(
                **self._options,
                **extra,
                connect_timeout=self._timeouts.connect_sec,
                send_receive_timeout=self._timeouts.send_receive_sec,
                autogenerate_session_id=False,  # a session would forbid concurrent calls
                client_name="robosearch",
            )
            with self._state:
                if not self._closed:
                    self._client = client
                    return client
            _close_client(client)
            raise LogSinkError("the ClickHouse log sink is closed")

    def _loopback_pool(self) -> Any:
        with self._state:
            if self._closed:
                raise LogSinkError("the ClickHouse log sink is closed")
            if self._pool is None:
                self._pool = _direct_pool(self._httputil)
            return self._pool

    def close(self) -> None:
        """Release the connections; idempotent; does not wait for a call in progress."""
        with self._state:
            self._closed = True
            client, pool = self._client, self._pool
            self._client = self._pool = None
        _close_client(client)
        if pool is not None:
            with contextlib.suppress(Exception):
                pool.clear()
            with contextlib.suppress(Exception):
                self._httputil.all_managers.pop(pool, None)  # the driver's registry

    def _guarded[T](self, operation: str, kind: LogKind, action: Callable[[Any, str], T]) -> T:
        """``action(client, table)``; every failure becomes a scrubbed ``LogSinkError``."""
        table = self.table_name(kind)
        try:
            return action(self._connected(), table)
        except LogSinkError:
            self._distrust_schema()
            raise
        except Exception as exc:
            self._distrust_schema()
            error = _failure(operation, table, exc)
        raise error  # outside the handler: no chained driver exception

    # ------------------------------------------------------------------ schema state
    def _distrust_schema(self) -> None:
        with self._state:
            self._failures += 1
            self._schema_ok = False

    def _schema_checked(self) -> bool:
        with self._state:
            return self._schema_ok

    def _check_schema(self) -> None:
        """Create and verify every table (the caller holds ``_checking``)."""
        with self._state:
            failures = self._failures
        for kind in LogKind:
            self._guarded("ensure_schema", kind, lambda c, t, k=kind: _ensure_table(c, t, k))
        with self._state:  # a check overtaken by a failure does not count for later writes
            self._schema_ok = self._failures == failures

    def _require_schema(self) -> None:
        if self._schema_checked():
            return
        with self._checking:
            if not self._schema_checked():  # another thread may just have checked
                self._check_schema()

    # ------------------------------------------------------------------ operations
    def ensure_schema(self) -> None:
        """Create the tables if absent and verify their shape (always, whatever was checked
        before)."""
        with self._checking:
            self._check_schema()

    def write(self, kind: LogKind, entries: Sequence[LogEntry]) -> int:
        if any(entry.kind is not kind for entry in entries):
            raise ValueError(f"every entry of a {kind.value} write must be of that kind")
        if not entries:
            return 0
        try:
            rows = [_row(entry) for entry in entries]
        except (ValueError, TypeError, OverflowError):
            rows = None
        if rows is None:
            raise LogSinkError(f"a {kind.value} row cannot be stored exactly (date out of range)")
        columns = [*_DATA_COLUMNS[kind], *_POSITION_COLUMNS]
        self._require_schema()

        def insert(client: Any, table: str) -> int:
            for start in range(0, len(rows), self._batch):
                client.insert(
                    table,
                    rows[start : start + self._batch],
                    column_names=[name for name, _ in columns],
                    column_type_names=[type_name for _, type_name in columns],
                    settings={"async_insert": 0},  # stored when the call returns
                )
            return len(rows)

        return self._guarded("write", kind, insert)

    def read(self, kind: LogKind, *, query_ids: Collection[str] | None = None) -> list[LogEntry]:
        ids = None if query_ids is None else sorted(set(query_ids))
        if ids is not None and not ids:
            return []

        def select(client: Any, table: str) -> list[LogEntry]:
            if ids is None:
                found = _select(client, table, kind, None)
            else:
                found = [
                    entry
                    for start in range(0, len(ids), _ID_CHUNK)
                    for entry in _select(client, table, kind, ids[start : start + _ID_CHUNK])
                ]
            return sorted(found, key=lambda e: e.natural_key)

        return self._guarded("read", kind, select)

    def count(self, kind: LogKind) -> int:
        keys = ", ".join(LOG_NATURAL_KEYS[kind])

        def query(client: Any, table: str) -> int:
            result = client.query(f"SELECT uniqExact({keys}) FROM {table} FINAL")
            return int(result.result_rows[0][0])

        return self._guarded("count", kind, query)


def _direct_pool(httputil: Any) -> Any:
    """A connection pool for a loopback server: it ignores the proxy variables of the
    environment (an explicit pool does) and never follows a redirect, so neither the credential
    nor a record can be sent on to another host."""
    pool = httputil.get_pool_manager()
    pool.urlopen = functools.partial(pool.urlopen, redirect=False)
    return pool


def _close_client(client: Any) -> None:
    if client is not None:
        with contextlib.suppress(Exception):
            client.close()


# ------------------------------------------------------------------------------ SQL
def _sorting_key(kind: LogKind) -> str:
    return ", ".join((*LOG_NATURAL_KEYS[kind], *_ORDER_COLUMNS))


def _ensure_table(client: Any, table: str, kind: LogKind) -> None:
    """Create ``table`` if absent, then check its shape (nothing is ever altered or dropped)."""
    columns = (*_DATA_COLUMNS[kind], *_POSITION_COLUMNS)
    declared = ", ".join(f"{name} {type_name}" for name, type_name in columns)
    client.command(
        f"CREATE TABLE IF NOT EXISTS {table} ({declared}) "
        f"ENGINE = ReplacingMergeTree ORDER BY ({_sorting_key(kind)})"
    )
    parameters = {"t": table}
    found = client.query(
        "SELECT name, type FROM system.columns "
        "WHERE database = currentDatabase() AND table = {t:String}",
        parameters=parameters,
    ).result_rows
    meta = client.query(
        "SELECT engine, sorting_key FROM system.tables "
        "WHERE database = currentDatabase() AND name = {t:String}",
        parameters=parameters,
    ).result_rows
    if (
        {str(name): str(type_name) for name, type_name in found} != dict(columns)
        or len(meta) != 1
        or not str(meta[0][0]).endswith("ReplacingMergeTree")
        or str(meta[0][1]) != _sorting_key(kind)
    ):
        raise LogSinkError(
            f"table {table} exists with an incompatible shape; it was left unchanged"
        )


def _select(client: Any, table: str, kind: LogKind, ids: list[str] | None) -> list[LogEntry]:
    """The surviving row per natural key, restricted to ``ids``."""
    keys = LOG_NATURAL_KEYS[kind]
    direction = "DESC" if LOG_DUPLICATE_RULES[kind] is DuplicateRule.last else "ASC"
    names = [name for name, _ in _DATA_COLUMNS[kind]]
    selected = [*names, "toUnixTimestamp64Micro(ts)", "toString(src_dt)", "src_file", "src_row"]
    order = [*keys, *(f"{name} {direction}" for name in _ORDER_COLUMNS)]
    where, parameters = "", None
    if ids is not None:
        parameters = {"ids": ids}
        if "query_id" in keys:  # selects whole duplicate groups
            where = "WHERE query_id IN {ids:Array(String)}"
        else:  # a group may span queries: take it whole, filter the survivor below
            key = keys[0]
            where = (
                f"WHERE {key} IN (SELECT {key} FROM {table} "
                "WHERE query_id IN {ids:Array(String)})"
            )
    sql = (
        f"SELECT {', '.join(selected)} FROM {table} FINAL {where} "
        f"ORDER BY {', '.join(order)} LIMIT 1 BY {', '.join(keys)}"
    )
    result = client.query(sql, parameters=parameters).result_rows
    wanted = None if ids is None else set(ids)
    out: list[LogEntry] = []
    stale = 0
    invalid = False
    for values in result:
        row = dict(zip([*names, "ts_us", "src_dt", "src_file", "src_row"], values, strict=True))
        if wanted is not None and row["query_id"] not in wanted:
            continue
        if kind is LogKind.features and row["feature_spec_hash"] != feature_spec_hash():
            stale += 1
            continue
        try:
            position = LogPosition(dt=row["src_dt"], file=row["src_file"], row=row["src_row"])
            out.append(LogEntry(kind, position, _record(kind, row)))
        except (ValueError, TypeError, KeyError):  # JSON and validation errors are ValueErrors
            invalid = True
            break
    if invalid:
        raise LogSinkError(f"a stored row of {table} is not a valid {kind.value} record")
    if stale:  # like the local readers: refuse rather than silently return less
        raise LogSinkError(
            f"{stale} rows of {table} were stored under another FEATURE_SPEC; restrict query_ids"
        )
    return out
