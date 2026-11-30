"""Parquet + DuckDB catalog of Tier-1 ``Episode`` and Tier-2 ``Segment`` rows (CLAUDE.md 4.1).

L2: imports ``schemas``, ``settings``, ``storage.lake_paths``, ``storage.uri`` and third-party
``duckdb`` / ``filelock``. Pyarrow is deliberately not used: DuckDB reads and writes Parquet
natively.

Files (URIs from :class:`~robosearch.storage.lake_paths.LakePaths`)::

    catalog/episodes.parquet   one row per EpisodeRecord  (EpisodeRecord.to_catalog_row())
    catalog/segments.parquet   one row per SegmentDocument (filter columns + document_json)

Segment rows hold one typed column per filterable field (the dotted names of
``schemas.search.FILTERABLE_FIELDS``, e.g. ``"params.object_mass_kg"``) plus ``document_json``,
the complete validated ``SegmentDocument`` (vectors included), so a segment round-trips
losslessly and the index can always be rebuilt from the lake (invariant 1).

Semantics:

* **Validated append** -- ``append_*`` accepts model instances or mappings and re-validates
  every row against the pydantic contract (so ``model_construct`` cannot smuggle a bad row in).
  Any invalid row raises ``pydantic.ValidationError`` before anything is written.
* **Upsert** -- re-appending an id replaces its row (last write wins, also within one batch);
  appending the same rows twice leaves the catalog unchanged. ``append_*`` returns the number
  of distinct rows written.
* **Exact filters** -- :class:`~robosearch.schemas.search.RangeFilter` objects are ANDed.
  Segment queries accept every ``FILTERABLE_FIELDS`` path. Episode queries accept
  ``episode_id`` and ``params.<field>`` (mapped onto the flat episode column of the same name);
  anything else raises ``ValueError``. Comparisons run on DOUBLE / BOOLEAN / VARCHAR columns, so
  range bounds are exact (``gte``/``lte`` inclusive). Field names are validated against the
  whitelist and quoted; values are always bound parameters.
* **Deterministic order** -- rows are written and returned sorted by id.
* **Atomic + locked** -- a write holds a cross-process ``filelock`` on ``.<file>.lock``, merges
  the new rows with the current file inside DuckDB (streaming, spilling), writes a temp file in
  the same directory, fsyncs and ``os.replace``\\ s it. Readers take no lock: they see the old or
  the new complete file. Concurrent writers cannot lose rows. ``delete_episode`` removes the
  segments before the episode row (a crash in between leaves an episode without segments, which
  re-running the delete finishes) and locks episodes then segments (fixed order).
* Cost: a write rewrites its Parquet file, so batch appends (hundreds of rows per call), do not
  call once per row in a hot loop. Pass 1 workers return rows to ONE orchestrator process.

``s3://`` lakes (ADR-0015). DuckDB only ever sees local files, with extension auto-install and
auto-load disabled: every operation downloads the Parquet object to a temporary file ("no such
object" means an empty table; any other failure aborts, so a table is never rebuilt from a
failed read), a write merges locally and uploads the result as ONE object (all or nothing). The
upload is conditional on the version that was downloaded (``If-Match``, or ``If-None-Match`` for
a new table): when another writer got there first, from whatever data directory or machine, the
merge is redone on the new table (up to ``MAX_WRITE_ATTEMPTS``, then ``CatalogError``), so no
row is lost. A server that ignores conditional writes is refused. The local writer lock (a file
in ``Settings.locks_dir`` named from the sha256 of the object URI) only spares writers of one
data directory those retries. ``delete_episode`` is two conditional writes: a concurrent writer
may add segments of that episode between them. Remote operations cost a full download (and
upload) of the file. Other schemes raise ``StorageError``.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import secrets
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import duckdb
from filelock import FileLock
from pydantic import BaseModel

from robosearch.schemas.episode import ULID_PATTERN, EpisodeRecord
from robosearch.schemas.search import FILTERABLE_FIELDS, FilterKind, RangeFilter
from robosearch.schemas.segment import SegmentDocument, SegmentParams
from robosearch.schemas.uri import validate_storage_uri
from robosearch.settings import get_settings
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import local_store_path, put_if, read_versioned

__all__ = [
    "EPISODE_COLUMNS",
    "MAX_WRITE_ATTEMPTS",
    "SEGMENT_COLUMNS",
    "Catalog",
    "CatalogError",
]

DEFAULT_THREADS: Final[int] = 2
DEFAULT_LOCK_TIMEOUT_SEC: Final[float] = 120.0
MAX_WRITE_ATTEMPTS: Final[int] = 20
"""Conditional uploads of a remote table before a write gives up (another writer each time)."""
_BACKOFF_SEC: Final[float] = 0.02
_MAX_BACKOFF_SEC: Final[float] = 1.0

_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_SQL_TYPE_OF_KIND: Final[dict[FilterKind, str]] = {
    FilterKind.numeric: "DOUBLE",
    FilterKind.boolean: "BOOLEAN",
    FilterKind.enum: "VARCHAR",
    FilterKind.string: "VARCHAR",
}

_EPISODE_TYPES: Final[dict[str, str]] = {
    "episode_id": "VARCHAR",
    "run_id": "VARCHAR",
    "mjcf_sha256": "VARCHAR",
    "asset_manifest_sha256": "VARCHAR",
    "menagerie_commit": "VARCHAR",
    "mjcf_uri": "VARCHAR",
    "mujoco_version": "VARCHAR",
    "platform": "VARCHAR",
    "random_seed": "BIGINT",
    "controller_id": "VARCHAR",
    "controller_params_json": "VARCHAR",
    "policy_checkpoint_uri": "VARCHAR",
    "robot_model": "VARCHAR",
    "task_type": "VARCHAR",
    "object_mass_kg": "DOUBLE",
    "surface_friction": "DOUBLE",
    "gravity_mps2": "DOUBLE",
    "ctrl_mode": "VARCHAR",
    "lighting_preset": "VARCHAR",
    "disturbance_force_n": "DOUBLE",
    "duration_sec": "DOUBLE",
    "task_success": "BOOLEAN",
    "failure_mode": "VARCHAR",
    "total_energy_j": "DOUBLE",
    "physics_stability_score": "DOUBLE",
    "rendered": "BOOLEAN",
}
EPISODE_COLUMNS: Final[tuple[str, ...]] = tuple(_EPISODE_TYPES)
"""Episode catalog columns in file order (equal to the keys of ``EpisodeRecord.to_catalog_row``;
a drift of the contract raises ``CatalogError`` on the next append)."""

_SEGMENT_TYPES: Final[dict[str, str]] = {
    **{path: _SQL_TYPE_OF_KIND[kind] for path, kind in FILTERABLE_FIELDS.items()},
    "document_json": "VARCHAR",
}
SEGMENT_COLUMNS: Final[tuple[str, ...]] = tuple(_SEGMENT_TYPES)
"""Segment catalog columns in file order: every filterable field, then ``document_json``."""

_EPISODE_PARAM_FIELDS: Final[frozenset[str]] = frozenset(SegmentParams.model_fields) & frozenset(
    EPISODE_COLUMNS
)


class CatalogError(RuntimeError):
    """The catalog file is unreadable, corrupt or does not match the current contract."""


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


# ----------------------------------------------------------------------------- row encoding
def _validated[M: BaseModel](model: type[M], item: M | Mapping[str, Any]) -> M:
    """Re-validate ``item`` against the contract (instances are dumped and rebuilt)."""
    if isinstance(item, model):
        data: Mapping[str, Any] = item.model_dump()
    elif isinstance(item, Mapping):  # pyright: ignore[reportUnnecessaryIsInstance]
        data = item
    else:
        raise TypeError(f"expected {model.__name__} or a mapping, got {type(item).__name__}")
    return model.model_validate(data)


def _episode_tuple(episode: EpisodeRecord) -> tuple[Any, ...]:
    row = episode.to_catalog_row()
    if set(row) != set(EPISODE_COLUMNS):
        raise CatalogError(
            "EpisodeRecord.to_catalog_row() columns drifted from the catalog schema: "
            f"missing {sorted(set(EPISODE_COLUMNS) - set(row))}, "
            f"unexpected {sorted(set(row) - set(EPISODE_COLUMNS))}"
        )
    return tuple(row[c] for c in EPISODE_COLUMNS)


def _segment_tuple(doc: SegmentDocument) -> tuple[Any, ...]:
    values: list[Any] = []
    for path in FILTERABLE_FIELDS:
        node: Any = doc
        for part in path.split("."):
            node = getattr(node, part)
        values.append(node.value if isinstance(node, StrEnum) else node)
    values.append(doc.model_dump_json())
    return tuple(values)


# ---------------------------------------------------------------------------------- filters
def _compile_filters(
    filters: Sequence[RangeFilter], column_of: Callable[[str], str]
) -> tuple[str, list[Any]]:
    """``(" WHERE ...", params)`` for ANDed filters; unknown fields raise ``ValueError``."""
    clauses: list[str] = []
    params: list[Any] = []
    for flt in filters:
        if flt.field not in FILTERABLE_FIELDS:
            raise ValueError(f"unknown filter field {flt.field!r}")
        col = _quote(column_of(flt.field))
        if flt.gte is not None:
            clauses.append(f"{col} >= ?")
            params.append(flt.gte)
        if flt.lte is not None:
            clauses.append(f"{col} <= ?")
            params.append(flt.lte)
        if flt.eq is not None:
            clauses.append(f"{col} = ?")
            params.append(flt.eq)
        if flt.in_ is not None:
            clauses.append(f"{col} IN ({', '.join('?' for _ in flt.in_)})")
            params.extend(flt.in_)
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def _segment_column(field: str) -> str:
    return field


def _episode_column(field: str) -> str:
    if field == "episode_id":
        return field
    prefix = "params."
    if field.startswith(prefix) and field[len(prefix) :] in _EPISODE_PARAM_FIELDS:
        return field[len(prefix) :]
    raise ValueError(
        f"filter field {field!r} is not available on episodes; use 'episode_id' or 'params.*'"
    )


# ------------------------------------------------------------------------------------ table
class _Table:
    """One Parquet file: a typed schema, an id column and the read / merge / replace machinery."""

    def __init__(
        self,
        uri: str,
        types: Mapping[str, str],
        id_column: str,
        *,
        threads: int,
        lock_timeout_sec: float,
    ) -> None:
        validate_storage_uri(uri)
        self.uri = uri
        self.types = dict(types)
        self.columns = tuple(types)
        self.id_column = id_column
        self._threads = threads
        self._lock_timeout_sec = lock_timeout_sec

    # -- paths
    @property
    def _name(self) -> str:
        return self.uri.rsplit("/", 1)[-1]

    @contextlib.contextmanager
    def _current(self) -> Generator[tuple[Path | None, str | None]]:
        """``(file, version)``: a local file holding the table as it is now (``None`` when it does
        not exist yet) and, for a remote table, the version of exactly those bytes.

        Remote: a private download, removed on exit. A missing *bucket* is an error, never an
        empty table.
        """
        local = local_store_path(self.uri)
        if local is not None:
            yield (local if local.exists() else None), None
            return
        found = read_versioned(self.uri)
        if found is None:
            yield None, None
            return
        with tempfile.TemporaryDirectory(prefix="robosearch-catalog-") as scratch:
            copy = Path(scratch) / self._name
            copy.write_bytes(found[0])
            yield copy, found[1]

    # -- duckdb plumbing
    @contextlib.contextmanager
    def _connect(self) -> Generator[duckdb.DuckDBPyConnection]:
        con = duckdb.connect(
            ":memory:",
            config={  # offline: built-in Parquet support only (invariant 13)
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
            },
        )
        try:
            con.execute(f"SET threads TO {int(self._threads)}")
            yield con
        finally:
            con.close()

    @staticmethod
    def _scrub(exc: duckdb.Error, path: Path) -> str:
        return str(exc).replace(str(path.parent), "<catalog>").splitlines()[0]

    def _check_schema(self, con: duckdb.DuckDBPyConnection, path: Path) -> None:
        """The existing file must have exactly our columns (else it is not our catalog)."""
        try:
            described = con.execute(
                "SELECT column_name FROM (DESCRIBE SELECT * FROM read_parquet(?))",
                [str(path)],
            ).fetchall()
        except duckdb.Error as exc:
            raise CatalogError(f"cannot read {self._name}: {self._scrub(exc, path)}") from exc
        found = [str(r[0]) for r in described]
        if set(found) != set(self.columns):
            missing = sorted(set(self.columns) - set(found))
            extra = sorted(set(found) - set(self.columns))
            raise CatalogError(
                f"{self._name} has unexpected columns: missing {missing}, extra {extra}"
            )

    # -- reads (lock-free: the file is replaced atomically)
    def select(
        self,
        columns: Sequence[str],
        where: str,
        params: Sequence[Any],
        *,
        limit: int | None = None,
    ) -> list[tuple[Any, ...]]:
        if limit is not None and (isinstance(limit, bool) or limit < 1):
            raise ValueError(f"limit must be a positive int, got {limit!r}")
        cols = ", ".join(_quote(c) for c in columns)
        sql = f"SELECT {cols} FROM read_parquet(?){where} ORDER BY {_quote(self.id_column)}" + (
            f" LIMIT {int(limit)}" if limit is not None else ""
        )
        with self._current() as (path, _):
            if path is None:
                return []
            with self._connect() as con:
                self._check_schema(con, path)
                try:
                    return [tuple(r) for r in con.execute(sql, [str(path), *params]).fetchall()]
                except duckdb.Error as exc:
                    raise CatalogError(
                        f"cannot read {self._name}: {self._scrub(exc, path)}"
                    ) from exc

    def count(self, where: str, params: Sequence[Any]) -> int:
        with self._current() as (path, _):
            if path is None:
                return 0
            with self._connect() as con:
                self._check_schema(con, path)
                try:
                    row = con.execute(
                        f"SELECT count(*) FROM read_parquet(?){where}", [str(path), *params]
                    ).fetchone()
                except duckdb.Error as exc:
                    raise CatalogError(
                        f"cannot read {self._name}: {self._scrub(exc, path)}"
                    ) from exc
        return int(row[0]) if row else 0

    # -- writes
    @contextlib.contextmanager
    def locked(self) -> Generator[None]:
        path = local_store_path(self.uri)
        if path is None:
            digest = hashlib.sha256(self.uri.encode()).hexdigest()
            lock_path = get_settings().locks_dir / f"catalog-{digest}.lock"
        else:
            lock_path = path.parent / f".{path.name}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(lock_path), timeout=self._lock_timeout_sec):
            yield

    def _publish(
        self,
        con: duckdb.DuckDBPyConnection,
        select_sql: str,
        params: Sequence[Any],
        version: str | None,
    ) -> bool:
        """Write ``select_sql`` (already sorted) to a temp Parquet file and publish it: renamed
        over the local file, or uploaded as one object if the remote table is still at
        ``version`` (``False``: it is not, nothing was written). DuckDB never writes to the
        destination."""
        path = local_store_path(self.uri)
        if path is None:
            with tempfile.TemporaryDirectory(prefix="robosearch-catalog-") as scratch:
                staged = Path(scratch) / self._name
                self._copy_to(con, select_sql, params, staged)
                return put_if(self.uri, staged.read_bytes(), version)
        tmp = path.parent / f".{secrets.token_hex(4)}.tmp"
        try:
            self._copy_to(con, select_sql, params, tmp)
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return True

    @staticmethod
    def _pause(attempt: int) -> None:
        """Back off before retry ``attempt`` (> 0); the pid term keeps processes out of step."""
        if attempt:
            delay = min(_BACKOFF_SEC * 2.0 ** (attempt - 1), _MAX_BACKOFF_SEC)
            time.sleep(delay + (os.getpid() % 50) / 1000.0)

    def _contended(self) -> CatalogError:
        return CatalogError(
            f"cannot update {self._name}: another writer changed it during each of "
            f"{MAX_WRITE_ATTEMPTS} attempts; this write was not stored"
        )

    @staticmethod
    def _copy_to(
        con: duckdb.DuckDBPyConnection, select_sql: str, params: Sequence[Any], target: Path
    ) -> None:
        con.execute(
            f"COPY ({select_sql}) TO {_literal(str(target))} (FORMAT PARQUET, COMPRESSION ZSTD)",
            list(params),
        )

    def upsert(self, rows: Mapping[str, tuple[Any, ...]]) -> int:
        """Merge ``rows`` (id -> column tuple) into the file; caller holds no lock."""
        if not rows:
            return 0
        cols = ", ".join(_quote(c) for c in self.columns)
        id_col = _quote(self.id_column)
        defs = ", ".join(f"{_quote(c)} {t}" for c, t in self.types.items())
        marks = ", ".join("?" for _ in self.columns)
        with self.locked():
            for attempt in range(MAX_WRITE_ATTEMPTS):
                self._pause(attempt)
                with self._current() as (current, version), self._connect() as con:
                    try:
                        con.execute(f"CREATE TEMP TABLE incoming ({defs})")
                        con.executemany(
                            f"INSERT INTO incoming VALUES ({marks})", list(rows.values())
                        )
                        if current is not None:
                            self._check_schema(con, current)
                            select = (
                                f"SELECT * FROM (SELECT {cols} FROM read_parquet(?) "
                                f"WHERE {id_col} NOT IN (SELECT {id_col} FROM incoming) "
                                f"UNION ALL SELECT {cols} FROM incoming) ORDER BY {id_col}"
                            )
                            params: list[Any] = [str(current)]
                        else:
                            select = f"SELECT {cols} FROM incoming ORDER BY {id_col}"
                            params = []
                        if self._publish(con, select, params, version):
                            return len(rows)
                    except duckdb.Error as exc:
                        where = current or Path(self._name)
                        raise CatalogError(
                            f"cannot update {self._name}: {self._scrub(exc, where)}"
                        ) from exc
            raise self._contended()

    def delete_where(self, column: str, value: str) -> int:
        """Remove the rows with ``column = value``; returns how many. Caller holds the lock."""
        cols = ", ".join(_quote(c) for c in self.columns)
        col = _quote(column)
        for attempt in range(MAX_WRITE_ATTEMPTS):
            self._pause(attempt)
            with self._current() as (current, version):
                if current is None:
                    return 0
                with self._connect() as con:
                    self._check_schema(con, current)
                    try:
                        row = con.execute(
                            f"SELECT count(*) FROM read_parquet(?) WHERE {col} = ?",
                            [str(current), value],
                        ).fetchone()
                        removed = int(row[0]) if row else 0
                        if removed == 0 or self._publish(
                            con,
                            f"SELECT {cols} FROM read_parquet(?) WHERE {col} <> ? "
                            f"ORDER BY {_quote(self.id_column)}",
                            [str(current), value],
                            version,
                        ):
                            return removed
                    except duckdb.Error as exc:
                        raise CatalogError(
                            f"cannot update {self._name}: {self._scrub(exc, current)}"
                        ) from exc
        raise self._contended()


# ----------------------------------------------------------------------------------- catalog
class Catalog:
    """The episode and segment catalog of one lake (see the module docstring for semantics).

    Cheap to construct (touches no files); safe to share between threads (every call opens its
    own DuckDB connection) and between processes (writes are serialized by a file lock).
    """

    def __init__(
        self,
        paths: LakePaths,
        *,
        threads: int = DEFAULT_THREADS,
        lock_timeout_sec: float = DEFAULT_LOCK_TIMEOUT_SEC,
    ) -> None:
        if threads < 1:
            raise ValueError("threads must be >= 1")
        self.paths = paths
        self._episodes = _Table(
            paths.catalog_episodes(),
            _EPISODE_TYPES,
            "episode_id",
            threads=threads,
            lock_timeout_sec=lock_timeout_sec,
        )
        self._segments = _Table(
            paths.catalog_segments(),
            _SEGMENT_TYPES,
            "segment_id",
            threads=threads,
            lock_timeout_sec=lock_timeout_sec,
        )

    # ---------------------------------------------------------------- episodes
    def append_episodes(self, rows: Sequence[EpisodeRecord | Mapping[str, Any]]) -> int:
        """Validate and upsert episodes by ``episode_id``; returns the distinct rows written."""
        validated = [_validated(EpisodeRecord, r) for r in rows]
        encoded = {ep.episode_id: _episode_tuple(ep) for ep in validated}  # last write wins
        return self._episodes.upsert(encoded)

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        rows = self._episodes.select(
            EPISODE_COLUMNS, f" WHERE {_quote('episode_id')} = ?", [episode_id]
        )
        return self._episode_from(rows[0]) if rows else None

    def query_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
        limit: int | None = None,
    ) -> list[EpisodeRecord]:
        """Episodes matching all ``filters`` (``episode_id`` / ``params.*`` only), ordered by id."""
        where, params = self._episode_where(filters, run_id, rendered)
        rows = self._episodes.select(EPISODE_COLUMNS, where, params, limit=limit)
        return [self._episode_from(r) for r in rows]

    def count_episodes(
        self,
        filters: Sequence[RangeFilter] = (),
        *,
        run_id: str | None = None,
        rendered: bool | None = None,
    ) -> int:
        where, params = self._episode_where(filters, run_id, rendered)
        return self._episodes.count(where, params)

    @staticmethod
    def _episode_where(
        filters: Sequence[RangeFilter], run_id: str | None, rendered: bool | None
    ) -> tuple[str, list[Any]]:
        where, params = _compile_filters(filters, _episode_column)
        extra: list[str] = []
        if run_id is not None:
            extra.append(f"{_quote('run_id')} = ?")
            params.append(run_id)
        if rendered is not None:
            extra.append(f"{_quote('rendered')} = ?")
            params.append(rendered)
        if extra:
            where += (" AND " if where else " WHERE ") + " AND ".join(extra)
        return where, params

    @staticmethod
    def _episode_from(row: tuple[Any, ...]) -> EpisodeRecord:
        return EpisodeRecord.from_catalog_row(dict(zip(EPISODE_COLUMNS, row, strict=True)))

    # ---------------------------------------------------------------- segments
    def append_segments(self, rows: Sequence[SegmentDocument | Mapping[str, Any]]) -> int:
        """Validate and upsert segments by ``segment_id``; returns the distinct rows written."""
        validated = [_validated(SegmentDocument, r) for r in rows]
        encoded = {doc.segment_id: _segment_tuple(doc) for doc in validated}
        return self._segments.upsert(encoded)

    def get_segment(self, segment_id: str) -> SegmentDocument | None:
        rows = self._segments.select(
            ("document_json",), f" WHERE {_quote('segment_id')} = ?", [segment_id]
        )
        return SegmentDocument.model_validate_json(rows[0][0]) if rows else None

    def query_segments(
        self, filters: Sequence[RangeFilter] = (), *, limit: int | None = None
    ) -> list[SegmentDocument]:
        """Segments matching all ``filters`` (any ``FILTERABLE_FIELDS`` path), ordered by id."""
        where, params = _compile_filters(filters, _segment_column)
        rows = self._segments.select(("document_json",), where, params, limit=limit)
        return [SegmentDocument.model_validate_json(r[0]) for r in rows]

    def count_segments(self, filters: Sequence[RangeFilter] = ()) -> int:
        where, params = _compile_filters(filters, _segment_column)
        return self._segments.count(where, params)

    def segments_of(self, episode_id: str) -> list[SegmentDocument]:
        """All segments of one episode, ordered by ``segment_id``."""
        return self.query_segments([RangeFilter(field="episode_id", eq=episode_id)])

    # ------------------------------------------------------------------ delete
    def delete_episode(self, episode_id: str) -> tuple[int, int]:
        """Remove an episode and its segments; returns ``(episodes_removed, segments_removed)``.

        Idempotent. Segments go first so a crash never leaves segments of a missing episode.
        """
        if not _ULID.fullmatch(episode_id):
            raise ValueError(f"episode_id is not a valid ULID: {episode_id!r}")
        with self._episodes.locked(), self._segments.locked():
            segments = self._segments.delete_where("episode_id", episode_id)
            episodes = self._episodes.delete_where("episode_id", episode_id)
        return episodes, segments
