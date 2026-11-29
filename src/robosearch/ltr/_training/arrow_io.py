"""Thin typed wrapper over pyarrow for the TrainingSet Parquet file (pyarrow ships no usable types).

Everything here speaks plain Python: ``{column: list}`` in, ``{column: list}`` out. Frames from
pyarrow tables, pandas-like objects (no pandas import: it is not a core dependency) and plain
mappings are normalised by :func:`columns_of`.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

__all__ = ["columns_of", "read_parquet", "write_parquet"]

Columns = dict[str, list[Any]]


def columns_of(frame: object) -> Columns:
    """``{column: values}`` of a pyarrow table, a pandas-like frame or a mapping of sequences."""
    if isinstance(frame, Mapping):
        return {
            str(k): list(cast("Sequence[Any]", v))
            for k, v in cast("Mapping[Any, Any]", frame).items()
        }
    root = type(frame).__module__.split(".")[0]
    if root == "pyarrow":
        names = cast("list[str]", getattr(frame, "column_names"))  # noqa: B009
        column = getattr(frame, "column")  # noqa: B009
        return {n: list(column(n).to_pylist()) for n in names}
    if root == "pandas":
        getitem = getattr(frame, "__getitem__")  # noqa: B009
        cols = list(getattr(frame, "columns"))  # noqa: B009
        return {str(c): list(getitem(c).tolist()) for c in cols}
    raise TypeError(f"cannot read columns from {type(frame).__name__}")


def write_parquet(
    path: Path | str, columns: Mapping[str, tuple[str, Sequence[Any]]], metadata: Mapping[str, str]
) -> None:
    """Write ``{name: (kind, values)}`` (kind: ``string|int64|float64``) as zstd Parquet."""
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")
    arrays = {
        name: pa.array(list(vals), type=getattr(pa, kind)())
        for name, (kind, vals) in columns.items()
    }
    table = pa.table(arrays).replace_schema_metadata(
        {k.encode(): v.encode() for k, v in metadata.items()}
    )
    pq.write_table(table, str(path), compression="zstd")


def read_parquet(path: Path | str) -> tuple[Columns, dict[str, str]]:
    """Columns and the ``robosearch.*`` schema metadata of a Parquet file."""
    pq = importlib.import_module("pyarrow.parquet")
    table = pq.read_table(str(path))
    raw = cast("dict[bytes, bytes]", table.schema.metadata or {})
    meta = {k.decode(): v.decode() for k, v in raw.items() if k.startswith(b"robosearch.")}
    return columns_of(table), meta
