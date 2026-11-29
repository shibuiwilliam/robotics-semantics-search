"""Thin typed wrapper over pyarrow Parquet for the qrels file (pyarrow ships no usable type info).

Bytes in, bytes out: the caller decides where the file lives (``storage.uri``). The layout is
three columns, ``query_id`` (string), ``segment_id`` (string), ``grade`` (int8), sorted by the
caller; writing is deterministic for identical input (no timestamps, fixed compression).
"""

from __future__ import annotations

import importlib

import numpy as np
from numpy.typing import NDArray

__all__ = ["decode_qrels_parquet", "encode_qrels_parquet"]

Str = NDArray[np.str_]
I8 = NDArray[np.int8]


def encode_qrels_parquet(query_ids: Str, segment_ids: Str, grades: I8) -> bytes:
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")
    table = pa.table(
        {
            "query_id": pa.array(query_ids.tolist(), type=pa.string()),
            "segment_id": pa.array(segment_ids.tolist(), type=pa.string()),
            "grade": pa.array(grades, type=pa.int8()),
        }
    )
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="zstd", version="2.6")
    return bytes(sink.getvalue().to_pybytes())


def decode_qrels_parquet(data: bytes) -> tuple[Str, Str, I8]:
    pa = importlib.import_module("pyarrow")
    pq = importlib.import_module("pyarrow.parquet")
    table = pq.read_table(pa.BufferReader(data))
    query_ids = np.array(table.column("query_id").to_pylist(), dtype=np.str_)
    segment_ids = np.array(table.column("segment_id").to_pylist(), dtype=np.str_)
    grades = np.asarray(table.column("grade").to_pylist(), dtype=np.int8)
    return query_ids, segment_ids, grades
