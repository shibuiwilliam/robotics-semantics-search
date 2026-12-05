"""DuckDB persistence of the local index: the transactional source of truth (ADR-0002).

One table ``docs`` keyed by an internal, never-reused ``ordinal`` (NOT by ``segment_id``: the
spike's ``INSERT OR REPLACE`` by id left a window in which a replaced document was absent). It holds
the 29 mirrored filter columns (``float64`` numerics), the analysed lexical texts (so tantivy can
be rebuilt without re-tokenizing Japanese), one float16 ``BLOB`` per vector field exactly as fed,
and the zlib-compressed document JSON without vectors (hydration source). Replaced and deleted
documents get a row in ``tombstones``; rows are only physically dropped by :meth:`compact`, so a
reader holding an older snapshot can still hydrate a document that was just replaced.

Every mutation is ONE DuckDB transaction that also bumps ``meta.generation``; DuckDB's own WAL makes
it atomic and durable, which is what the crash-recovery protocol of the backend builds on.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import FilterKind, SegmentVectors

from .columns import (
    BOOLEAN_COLUMNS,
    CATEGORICAL_COLUMNS,
    FILTER_COLUMNS,
    NUMERIC_COLUMNS,
    ColumnValue,
)
from .entities import entities_of_blob
from .errors import IndexCorruptedError
from .events import EVENT_NAMES
from .text import TextFields

pa: Any = importlib.import_module("pyarrow")
pc: Any = importlib.import_module("pyarrow.compute")

LAYOUT_VERSION: Final[int] = 1
VECTOR_FIELDS: Final[tuple[str, ...]] = tuple(SegmentVectors.model_fields)
TEXT_COLUMNS: Final[tuple[str, ...]] = (
    "t_events",
    "t_caption_en",
    "t_caption_ja",
    "t_entities",
    "t_sax_force",
    "t_sax_slip",
    "t_sax_torque",
    "t_sax_ee_vel",
)
VECTOR_COLUMNS: Final[tuple[str, ...]] = tuple("v_" + f for f in VECTOR_FIELDS)
_FILTER_NAMES: Final[tuple[str, ...]] = tuple(c.name for c in FILTER_COLUMNS)
_ALL_COLUMNS: Final[tuple[str, ...]] = (
    "ordinal",
    *_FILTER_NAMES,
    *TEXT_COLUMNS,
    *VECTOR_COLUMNS,
    "doc_z",
)

I64Array = NDArray[np.int64]
U8Array = NDArray[np.uint8]
F16Array = NDArray[np.float16]


def _ddl() -> str:
    parts = ["ordinal BIGINT NOT NULL"]
    for c in FILTER_COLUMNS:
        sql = {FilterKind.numeric: "DOUBLE", FilterKind.boolean: "BOOLEAN"}.get(c.kind, "VARCHAR")
        parts.append(f"{c.name} {sql}")
    parts += [f"{name} VARCHAR" for name in TEXT_COLUMNS]
    parts += [f"{name} BLOB" for name in VECTOR_COLUMNS]
    parts.append("doc_z BLOB NOT NULL")
    return "CREATE TABLE docs (" + ", ".join(parts) + ")"


@dataclass(frozen=True, slots=True)
class LoadedState:
    """Everything the backend keeps in memory, read back from DuckDB at open."""

    n: int
    ids: list[str]
    numeric: dict[str, NDArray[np.float64]]
    boolean: dict[str, NDArray[np.bool_]]
    categorical: dict[str, tuple[NDArray[np.int32], list[str]]]
    event_matrix: U8Array
    tombstones: I64Array


def build_row_table(
    ordinals: Sequence[int],
    rows: Sequence[Sequence[ColumnValue]],
    texts: Sequence[TextFields],
    vectors: Mapping[str, Sequence[bytes | None]],
    docs_z: Sequence[bytes],
) -> Any:
    """An Arrow table with exactly the ``docs`` columns for the given rows."""
    cols: dict[str, Any] = {"ordinal": pa.array(list(ordinals), type=pa.int64())}
    for j, c in enumerate(FILTER_COLUMNS):
        values = [row[j] for row in rows]
        if c.kind is FilterKind.numeric:
            cols[c.name] = pa.array(values, type=pa.float64())
        elif c.kind is FilterKind.boolean:
            cols[c.name] = pa.array(values, type=pa.bool_())
        else:
            cols[c.name] = pa.array(values, type=pa.string())
    text_values: dict[str, list[str]] = {
        "t_events": [t.events for t in texts],
        "t_caption_en": [t.caption_en for t in texts],
        "t_caption_ja": [t.caption_ja for t in texts],
        "t_entities": [t.entities for t in texts],
        "t_sax_force": [t.sax_force for t in texts],
        "t_sax_slip": [t.sax_slip for t in texts],
        "t_sax_torque": [t.sax_torque for t in texts],
        "t_sax_ee_vel": [t.sax_ee_vel for t in texts],
    }
    for name, values in text_values.items():
        cols[name] = pa.array(values, type=pa.string())
    for f in VECTOR_FIELDS:
        cols["v_" + f] = pa.array(list(vectors[f]), type=pa.binary())
    cols["doc_z"] = pa.array(list(docs_z), type=pa.binary())
    return pa.table({name: cols[name] for name in _ALL_COLUMNS})


class DuckStore:
    """The DuckDB database file of one index directory."""

    def __init__(self, path: Path, threads: int, memory_limit: str = "128MB") -> None:
        self._path = path
        try:
            self._con = duckdb.connect(
                str(path), config={"threads": threads, "memory_limit": memory_limit}
            )
        except duckdb.IOException as exc:
            if path.exists() and "not a valid DuckDB database file" in str(exc):
                raise IndexCorruptedError(
                    f"{path.name} is not a valid DuckDB database; rebuild the index from the lake"
                ) from exc
            raise
        self._local = threading.local()
        self._cursors: list[duckdb.DuckDBPyConnection] = []
        self._cursor_lock = threading.Lock()
        self._writer_lock = threading.Lock()  # a new cursor is never opened mid-transaction
        self._closed = False

    # --------------------------------------------------------------------------- schema
    def create_schema(self) -> None:
        con = self._con
        con.begin()
        try:
            con.execute(_ddl())
            con.execute("CREATE TABLE tombstones (ordinal BIGINT NOT NULL)")
            con.execute("CREATE TABLE meta (key VARCHAR PRIMARY KEY, value VARCHAR NOT NULL)")
            con.execute(
                "INSERT INTO meta VALUES ('layout_version', ?), ('generation', '0')",
                [str(LAYOUT_VERSION)],
            )
            con.commit()
        except BaseException:
            con.rollback()
            raise

    def check_layout(self) -> None:
        try:
            rows = self._con.execute(
                "SELECT value FROM meta WHERE key = 'layout_version'"
            ).fetchall()
        except duckdb.Error as exc:
            raise IndexCorruptedError(
                f"unreadable index database {self._path.name}: {exc}"
            ) from exc
        if not rows or rows[0][0] != str(LAYOUT_VERSION):
            raise IndexCorruptedError(
                f"index layout {rows[0][0] if rows else None!r} is not supported "
                f"(expected {LAYOUT_VERSION}); rebuild the index from the lake"
            )

    def generation(self) -> int:
        rows = self._con.execute("SELECT value FROM meta WHERE key = 'generation'").fetchall()
        return int(rows[0][0])

    def n_rows(self) -> int:
        return int(self._con.execute("SELECT count(*) FROM docs").fetchall()[0][0])

    def n_tombstones(self) -> int:
        return int(self._con.execute("SELECT count(*) FROM tombstones").fetchall()[0][0])

    # --------------------------------------------------------------------------- writing
    def commit_batch(
        self, table: Any | None, tombstones: Sequence[int], new_generation: int
    ) -> None:
        """Append rows, tombstone ordinals and bump the generation: one atomic transaction."""
        with self._writer_lock:
            self._commit_batch(table, tombstones, new_generation)

    def _commit_batch(
        self, table: Any | None, tombstones: Sequence[int], new_generation: int
    ) -> None:
        con = self._con
        con.begin()
        try:
            if table is not None and table.num_rows > 0:
                cols = ", ".join(_ALL_COLUMNS)
                con.register("rs_batch", table)
                try:
                    con.execute(f"INSERT INTO docs ({cols}) SELECT {cols} FROM rs_batch")
                finally:
                    con.unregister("rs_batch")
            if tombstones:
                dead = pa.table({"ordinal": pa.array(list(tombstones), type=pa.int64())})
                con.register("rs_dead", dead)
                try:
                    con.execute("INSERT INTO tombstones SELECT ordinal FROM rs_dead")
                finally:
                    con.unregister("rs_dead")
            con.execute("UPDATE meta SET value = ? WHERE key = 'generation'", [str(new_generation)])
            con.commit()
        except BaseException:
            con.rollback()
            raise

    def compact(self, new_generation: int) -> None:
        """Drop tombstoned rows and renumber the ordinals ``0..n-1`` (one transaction)."""
        with self._writer_lock:
            self._compact(new_generation)

    def _compact(self, new_generation: int) -> None:
        rest = ", ".join(_ALL_COLUMNS[1:])
        con = self._con
        con.begin()
        try:
            con.execute(
                "CREATE TABLE docs_new AS SELECT "
                "CAST(row_number() OVER (ORDER BY ordinal) - 1 AS BIGINT) AS ordinal, "
                f"{rest} FROM docs WHERE ordinal NOT IN (SELECT ordinal FROM tombstones) "
                "ORDER BY ordinal"
            )
            con.execute("DROP TABLE docs")
            con.execute("ALTER TABLE docs_new RENAME TO docs")
            con.execute("DELETE FROM tombstones")
            con.execute("UPDATE meta SET value = ? WHERE key = 'generation'", [str(new_generation)])
            con.commit()
        except BaseException:
            con.rollback()
            raise

    # --------------------------------------------------------------------------- reading
    def _cursor(self) -> duckdb.DuckDBPyConnection:
        cur: duckdb.DuckDBPyConnection | None = getattr(self._local, "cursor", None)
        if cur is None:
            with self._writer_lock:
                cur = self._con.cursor()
            self._local.cursor = cur
            with self._cursor_lock:
                self._cursors.append(cur)
        return cur

    def doc_blobs(self, ordinals: Sequence[int]) -> dict[int, bytes]:
        """``ordinal -> zlib(document JSON without vectors)``; missing ordinals are absent."""
        if not ordinals:
            return {}
        rows = (
            self._cursor()
            .execute(
                "SELECT ordinal, doc_z FROM docs WHERE ordinal IN (SELECT unnest(?))",
                [list(ordinals)],
            )
            .fetchall()
        )
        return {int(o): bytes(b) for o, b in rows}

    def _table(self, sql: str, params: list[object] | None = None) -> Any:
        """Run ``sql`` on the writer connection and return an Arrow table (untyped: pyarrow)."""
        with self._writer_lock:  # never overlaps a transaction or the creation of a reader cursor
            table: Any = self._con.sql(sql, params=params).to_arrow_table()
        return table

    def _arrow(self, columns: Sequence[str]) -> Any:
        return self._table(f"SELECT {', '.join(columns)} FROM docs ORDER BY ordinal")

    def tombstones(self) -> I64Array:
        rows = self._table("SELECT ordinal FROM tombstones")
        return np.asarray(rows.column("ordinal").to_numpy(), dtype=np.int64)

    def load_state(self, chunk_rows: int = 20_000) -> LoadedState:
        """Read the in-memory projection back, in ordinal chunks (bounded transient memory)."""
        n = self.n_rows()
        ids: list[str] = []
        num_parts: dict[str, list[NDArray[np.float64]]] = {c.path: [] for c in NUMERIC_COLUMNS}
        bool_parts: dict[str, list[NDArray[np.bool_]]] = {c.path: [] for c in BOOLEAN_COLUMNS}
        cat_parts: dict[str, list[NDArray[np.int32]]] = {c.path: [] for c in CATEGORICAL_COLUMNS}
        lookups: dict[str, dict[str, int]] = {c.path: {} for c in CATEGORICAL_COLUMNS}
        event_parts: list[U8Array] = []
        columns = ", ".join(("ordinal", *_FILTER_NAMES, "t_events"))
        for a in range(0, n, chunk_rows):
            tbl = self._table(
                f"SELECT {columns} FROM docs WHERE ordinal >= ? AND ordinal < ? ORDER BY ordinal",
                [a, a + chunk_rows],
            )
            ords = np.asarray(tbl.column("ordinal").to_numpy(), dtype=np.int64)
            m = min(chunk_rows, n - a)
            if len(ords) != m or int(ords[0]) != a or int(ords[-1]) != a + m - 1:
                raise IndexCorruptedError("ordinals are not the contiguous range 0..n-1")
            for c in NUMERIC_COLUMNS:
                num_parts[c.path].append(
                    np.asarray(tbl.column(c.name).to_numpy(), dtype=np.float64)
                )
            for c in BOOLEAN_COLUMNS:
                bool_parts[c.path].append(
                    np.asarray(tbl.column(c.name).to_numpy(zero_copy_only=False), dtype=np.bool_)
                )
            for c in CATEGORICAL_COLUMNS:
                enc = tbl.column(c.name).combine_chunks().dictionary_encode()
                local: list[str] = enc.dictionary.to_pylist()
                lookup = lookups[c.path]
                mapping = np.asarray(
                    [lookup.setdefault(sv, len(lookup)) for sv in local] + [-1], dtype=np.int32
                )
                idx = np.asarray(enc.indices.fill_null(len(local)).to_numpy(), dtype=np.int64)
                cat_parts[c.path].append(mapping[idx])
            ids.extend(str(sv) for sv in tbl.column("c_segment_id").to_pylist())
            event_parts.append(_event_matrix(tbl.column("t_events").combine_chunks()))
        pa.default_memory_pool().release_unused()
        width = max((int(part.shape[1]) for part in event_parts), default=1)
        events = np.zeros((n, width), dtype=np.uint8)
        row = 0
        for part in event_parts:
            events[row : row + part.shape[0], : part.shape[1]] = part
            row += int(part.shape[0])
        return LoadedState(
            n=n,
            ids=ids,
            numeric={p: _concat(parts, np.float64) for p, parts in num_parts.items()},
            boolean={p: _concat(parts, np.bool_) for p, parts in bool_parts.items()},
            categorical={
                p: (_concat(parts, np.int32), sorted(lookups[p], key=lookups[p].__getitem__))
                for p, parts in cat_parts.items()
            },
            event_matrix=events,
            tombstones=self.tombstones(),
        )

    def load_vectors(
        self,
        field: str,
        dims: int,
        data: F16Array,
        present: NDArray[np.bool_],
        chunk_rows: int = 8_192,
    ) -> None:
        """Fill ``data`` (n, dims) float16 and ``present`` (n,) from the stored ``field`` rows."""
        n = int(data.shape[0])
        column = "v_" + field
        for a in range(0, n, chunk_rows):
            tbl = self._table(
                f"SELECT {column} FROM docs WHERE ordinal >= ? AND ordinal < ? ORDER BY ordinal",
                [a, a + chunk_rows],
            )
            arr = tbl.column(0).combine_chunks()
            m = len(arr)
            valid = np.asarray(arr.is_valid().to_numpy(zero_copy_only=False), dtype=np.bool_)
            present[a : a + m] = valid
            if not valid.any():
                continue
            lengths = np.asarray(pc.binary_length(arr).fill_null(0).to_numpy(), dtype=np.int64)
            if (lengths[valid] != dims * 2).any():
                raise IndexCorruptedError(
                    f"stored {field} vectors do not have {dims} float16 dims (manifest mismatch?)"
                )
            buffers = arr.buffers()
            off_dtype = np.int64 if "large" in str(arr.type) else np.int32
            offsets = np.frombuffer(buffers[1], dtype=off_dtype)[arr.offset : arr.offset + m + 1]
            raw = np.frombuffer(buffers[2], dtype=np.uint8)
            # Null rows have zero length, so the valid rows' bytes are ONE contiguous run.
            run = raw[int(offsets[0]) : int(offsets[m])]
            block = run.view(np.float16).reshape(-1, dims)
            data[a + np.flatnonzero(valid)] = block

    def load_entities(self, chunk_rows: int = 20_000) -> dict[str, list[int]]:
        """``entity name -> ascending alive ordinals`` read back from the stored documents
        (``doc_z``): the exact ``mjcf_entities`` membership (ADR-0021 D-8). Read-only."""
        n = self.n_rows()
        grouped: dict[str, list[int]] = {}
        for a in range(0, n, chunk_rows):
            tbl = self._table(
                "SELECT ordinal, doc_z FROM docs WHERE ordinal >= ? AND ordinal < ? "
                "AND ordinal NOT IN (SELECT ordinal FROM tombstones) ORDER BY ordinal",
                [a, a + chunk_rows],
            )
            ordinals: list[int] = tbl.column("ordinal").to_pylist()
            blobs: list[bytes] = tbl.column("doc_z").to_pylist()
            for ordinal, blob in zip(ordinals, blobs, strict=True):
                for name in dict.fromkeys(entities_of_blob(blob)):
                    grouped.setdefault(name, []).append(ordinal)
            del tbl, blobs
        return grouped

    def iter_alive_batches(
        self, batch_rows: int
    ) -> Iterator[tuple[list[int], list[list[ColumnValue]], list[TextFields]]]:
        """Yield ``(ordinals, filter rows, TextFields)`` of every alive row, ordinal order."""
        text_cols = ", ".join(TEXT_COLUMNS)
        filt = ", ".join(_FILTER_NAMES)
        lo = 0
        while True:
            tbl = self._table(
                f"SELECT ordinal, {filt}, {text_cols} FROM docs "
                "WHERE ordinal >= ? AND ordinal NOT IN (SELECT ordinal FROM tombstones) "
                "ORDER BY ordinal LIMIT ?",
                [lo, batch_rows],
            )
            if tbl.num_rows == 0:
                return
            ordinals: list[int] = tbl.column("ordinal").to_pylist()
            cols: dict[str, list[Any]] = {
                c.name: tbl.column(c.name).to_pylist() for c in FILTER_COLUMNS
            }
            rows: list[list[ColumnValue]] = [
                [cols[c.name][i] for c in FILTER_COLUMNS] for i in range(len(ordinals))
            ]
            tcols: dict[str, list[Any]] = {
                name: tbl.column(name).to_pylist() for name in TEXT_COLUMNS
            }
            task_name = next(c.name for c in FILTER_COLUMNS if c.path == "params.task_type")
            texts = [
                TextFields(
                    task=cols[task_name][i],
                    events=tcols["t_events"][i] or "",
                    caption_en=tcols["t_caption_en"][i] or "",
                    caption_ja=tcols["t_caption_ja"][i] or "",
                    entities=tcols["t_entities"][i] or "",
                    sax_force=tcols["t_sax_force"][i] or "",
                    sax_slip=tcols["t_sax_slip"][i] or "",
                    sax_torque=tcols["t_sax_torque"][i] or "",
                    sax_ee_vel=tcols["t_sax_ee_vel"][i] or "",
                )
                for i in range(len(ordinals))
            ]
            yield ordinals, rows, texts
            lo = ordinals[-1] + 1

    # --------------------------------------------------------------------------- lifecycle
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._cursor_lock:
            for cur in self._cursors:
                with contextlib.suppress(duckdb.Error):
                    cur.close()
            self._cursors.clear()
        self._con.close()


def _event_matrix(strings: Any) -> U8Array:
    """Vectorised ``(n, width)`` matrix of event codes from the ``t_events`` text column."""
    n = len(strings)
    split = pc.utf8_split_whitespace(strings)
    raw = np.asarray(pc.list_value_length(split).fill_null(0).to_numpy(), dtype=np.int64)
    # Arrow splits "" into [""]: count that as zero tokens and drop the empty token below.
    empty = np.asarray(pc.equal(strings, "").fill_null(False).to_numpy(zero_copy_only=False))
    lengths = raw - empty.astype(np.int64)
    width = max(int(lengths.max()) if n else 0, 1)
    matrix = np.zeros((n, width), dtype=np.uint8)
    total = int(lengths.sum())
    if total == 0:
        return matrix
    flat = pc.list_flatten(split)
    flat = flat.filter(pc.not_equal(flat, ""))
    codes = pc.index_in(flat, value_set=pa.array(list(EVENT_NAMES)))
    if codes.null_count:
        raise IndexCorruptedError("stored event_sequence_tokens hold an unknown event token")
    rows = np.repeat(np.arange(n, dtype=np.int64), lengths)
    starts = np.cumsum(lengths) - lengths
    cols = np.arange(total, dtype=np.int64) - np.repeat(starts, lengths)
    matrix[rows, cols] = np.asarray(codes.to_numpy(), dtype=np.int64) + 1
    return matrix


def _concat[S: np.generic](parts: list[NDArray[S]], dtype: type[S]) -> NDArray[S]:
    if not parts:
        return np.zeros(0, dtype=dtype)
    return np.concatenate(parts)
