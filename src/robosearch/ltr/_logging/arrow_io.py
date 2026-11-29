"""The ONLY module that touches pyarrow (it ships no usable type info, so it is reached through
``importlib`` like ``ltr/_labels/tier1_parquet.py``); everything it returns is plain Python / numpy.

``queries``  : ids + the full ``QueryLogRecord`` as a JSON column (the schema is the contract).
``features`` : ids, ranks, ``model_version``, timestamp, the ``CandidateInputs`` JSON and one
float64 column ``f_<name>`` per ``FEATURE_SPEC`` feature (exact values; Parquet stores float64
losslessly, so a replay can compare at 1e-6 and in fact at 0).

Each features partition records the feature names and ``feature_spec_hash`` in its Parquet
key-value metadata so a reader refuses partitions written under a different ``FEATURE_SPEC``
instead of silently mis-aligning columns.
"""

from __future__ import annotations

import importlib
import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._logging.layout import FeatureLogError
from robosearch.ltr._logging.rows import (
    LOG_VERSION,
    META_FEATURE_NAMES,
    META_SPEC_HASH,
    META_VERSION,
    FeatureRow,
    QueryRow,
    feature_columns,
)
from robosearch.schemas import feature_names, feature_spec_hash

__all__ = [
    "num_rows",
    "read_matrix",
    "read_metadata",
    "read_partition",
    "warm_up",
    "write_features",
    "write_queries",
]

_NAMES: Final[tuple[str, ...]] = feature_names()
_pa: Any = importlib.import_module("pyarrow")
_pq: Any = importlib.import_module("pyarrow.parquet")
_TS: Any = _pa.timestamp("us", tz="UTC")


def _ts_array(values: list[int]) -> Any:
    return _pa.array(values, type=_pa.int64()).cast(_TS)


def _queries_table(rows: Sequence[QueryRow]) -> Any:
    pa = _pa
    schema = pa.schema(
        [
            pa.field("query_id", pa.string(), nullable=False),
            pa.field("timestamp", _TS, nullable=False),
            pa.field("ranking_profile", pa.string(), nullable=False),
            pa.field("model_version", pa.string()),
            pa.field("feature_spec_hash", pa.string(), nullable=False),
            pa.field("query_vectors_ref", pa.string()),
            pa.field("record_json", pa.string(), nullable=False),
        ],
        metadata={META_VERSION: LOG_VERSION.encode()},
    )
    return pa.table(
        {
            "query_id": pa.array([r.query_id for r in rows], pa.string()),
            "timestamp": _ts_array([r.ts_us for r in rows]),
            "ranking_profile": pa.array([r.ranking_profile for r in rows], pa.string()),
            "model_version": pa.array([r.model_version for r in rows], pa.string()),
            "feature_spec_hash": pa.array([r.spec_hash for r in rows], pa.string()),
            "query_vectors_ref": pa.array([r.ref for r in rows], pa.string()),
            "record_json": pa.array([r.record_json for r in rows], pa.string()),
        },
        schema=schema,
    )


def _features_table(rows: Sequence[FeatureRow]) -> Any:
    pa = _pa
    fields = [
        pa.field("query_id", pa.string(), nullable=False),
        pa.field("candidate_id", pa.string(), nullable=False),
        pa.field("ranking_profile", pa.string(), nullable=False),
        pa.field("timestamp", _TS, nullable=False),
        pa.field("model_version", pa.string()),
        pa.field("rank_pre_postprocess", pa.int64(), nullable=False),
        pa.field("rank_displayed", pa.int64()),
        pa.field("candidate_json", pa.string(), nullable=False),
    ]
    fields += [pa.field(col, pa.float64(), nullable=False) for col in feature_columns()]
    schema = pa.schema(
        fields,
        metadata={
            META_VERSION: LOG_VERSION.encode(),
            META_SPEC_HASH: feature_spec_hash().encode(),
            META_FEATURE_NAMES: json.dumps(list(_NAMES)).encode(),
        },
    )
    matrix = np.asarray([r.values for r in rows], dtype=np.float64).reshape(len(rows), len(_NAMES))
    columns: dict[str, Any] = {
        "query_id": pa.array([r.query_id for r in rows], pa.string()),
        "candidate_id": pa.array([r.candidate_id for r in rows], pa.string()),
        "ranking_profile": pa.array([r.ranking_profile for r in rows], pa.string()),
        "timestamp": _ts_array([r.ts_us for r in rows]),
        "model_version": pa.array([r.model_version for r in rows], pa.string()),
        "rank_pre_postprocess": pa.array([r.rank_pre for r in rows], pa.int64()),
        "rank_displayed": pa.array([r.rank_displayed for r in rows], pa.int64()),
        "candidate_json": pa.array([r.candidate_json for r in rows], pa.string()),
    }
    for j, column in enumerate(feature_columns()):
        columns[column] = pa.array(matrix[:, j], pa.float64())
    return pa.table(columns, schema=schema)


def write_queries(handle: BinaryIO, rows: Sequence[QueryRow], compression: str | None) -> None:
    _pq.write_table(_queries_table(rows), handle, compression=compression or "none")


def write_features(handle: BinaryIO, rows: Sequence[FeatureRow], compression: str | None) -> None:
    _pq.write_table(_features_table(rows), handle, compression=compression or "none")


def warm_up(compression: str | None) -> None:
    """Run both write paths once on empty tables (into memory; nothing touches the disk).

    pyarrow imports pandas lazily on its first array build, and that import raises once the
    interpreter is shutting down. A writer that has not built an array by then would lose what it
    flushes from ``atexit``, so it calls this at construction.
    """
    write_queries(io.BytesIO(), [], compression)
    write_features(io.BytesIO(), [], compression)


def _wrap(path: Path, exc: Exception) -> FeatureLogError:
    return FeatureLogError(f"unreadable log partition {path.name}: {exc}")


def read_metadata(path: Path) -> dict[bytes, bytes]:
    """Parquet key-value metadata of a partition."""
    try:
        meta: dict[bytes, bytes] | None = _pq.read_schema(path).metadata
    except (OSError, _pa.ArrowException) as exc:
        raise _wrap(path, exc) from exc
    return dict(meta or {})


def num_rows(path: Path) -> int:
    try:
        return int(_pq.read_metadata(path).num_rows)
    except (OSError, _pa.ArrowException) as exc:
        raise _wrap(path, exc) from exc


def read_partition(path: Path, columns: Sequence[str]) -> dict[str, list[Any]]:
    """``columns`` of one partition as lists; ``timestamp`` comes back as int microseconds."""
    try:
        table = _pq.read_table(path, columns=list(columns))
        out: dict[str, list[Any]] = {}
        for name in columns:
            column = table.column(name)
            if name == "timestamp":
                column = column.cast(_pa.int64())
            out[name] = column.to_pylist()
        return out
    except (OSError, KeyError, _pa.ArrowException) as exc:
        raise _wrap(path, exc) from exc


def read_matrix(path: Path) -> NDArray[np.float64]:
    """The ``(n, n_features)`` float64 feature matrix of a features partition (spec order)."""
    try:
        table = _pq.read_table(path, columns=list(feature_columns()))
        n = int(table.num_rows)
        out = np.empty((n, len(_NAMES)), dtype=np.float64)
        for j, name in enumerate(feature_columns()):
            out[:, j] = np.asarray(table.column(name).to_numpy(), dtype=np.float64)
        return out
    except (OSError, KeyError, _pa.ArrowException) as exc:
        raise _wrap(path, exc) from exc
