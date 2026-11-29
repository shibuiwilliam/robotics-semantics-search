"""Thin typed wrapper over pyarrow for the export writers (pyarrow ships no usable type info).

L2 (``storage``). Columns are built from NumPy arrays with explicit Arrow types; non-finite floats
stay values (they are never turned into nulls). pyarrow is imported on first use.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "arrow",
    "fixed_list_column",
    "pandas_index_metadata",
    "typed_column",
    "write_table",
    "write_tables",
]

_COMPRESSION: Final[str] = "zstd"


def arrow() -> Any:
    """The ``pyarrow`` module."""
    return importlib.import_module("pyarrow")


def _parquet() -> Any:
    return importlib.import_module("pyarrow.parquet")


def typed_column(values: Sequence[Any] | NDArray[Any], arrow_type: Any) -> Any:
    """A column of ``arrow_type`` from a sequence or a 1-D array."""
    return arrow().array(values, type=arrow_type)


def fixed_list_column(values: NDArray[Any], dtype: str) -> Any:
    """``(T, W)`` rows as ``fixed_size_list<dtype>[W]`` (``W >= 1``)."""
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError(f"a list column needs shape (T, W >= 1), got {values.shape}")
    pa = arrow()
    flat = pa.array(np.ascontiguousarray(values).reshape(-1), type=getattr(pa, dtype)())
    return pa.FixedSizeListArray.from_arrays(flat, int(values.shape[1]))


def write_tables(
    path: Path,
    row_groups: Sequence[Mapping[str, Any]],
    *,
    metadata: Mapping[bytes, bytes] | None = None,
) -> None:
    """One Parquet file with one row group per entry of ``row_groups`` (same columns each)."""
    if not row_groups:
        raise ValueError("at least one row group is required")
    pa = arrow()
    tables = [pa.table(dict(columns)) for columns in row_groups]
    schema = tables[0].schema
    if metadata is not None:
        schema = schema.with_metadata(dict(metadata))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _parquet().ParquetWriter(str(path), schema, compression=_COMPRESSION) as writer:
        for table in tables:
            writer.write_table(table.cast(schema), row_group_size=max(1, table.num_rows))


def write_table(
    path: Path, columns: Mapping[str, Any], *, metadata: Mapping[bytes, bytes] | None = None
) -> None:
    write_tables(path, [columns], metadata=metadata)


def pandas_index_metadata(
    index_column: str, columns: Sequence[tuple[str, str, str]]
) -> dict[bytes, bytes]:
    """Schema metadata that makes pandas read ``index_column`` back as the frame's index.

    ``columns`` are ``(name, pandas_type, numpy_type)`` for every column in file order.
    """
    payload = {
        "index_columns": [index_column],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": name,
                "field_name": name,
                "pandas_type": pandas_type,
                "numpy_type": numpy_type,
                "metadata": None,
            }
            for name, pandas_type, numpy_type in columns
        ],
        "creator": {"library": "pyarrow", "version": str(arrow().__version__)},
        "pandas_version": "2.2.0",
    }
    return {b"pandas": json.dumps(payload).encode("utf-8")}
