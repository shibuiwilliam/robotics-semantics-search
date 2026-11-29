"""Call overhead of the logger on the search path (enqueue only)."""

from __future__ import annotations

import importlib
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from robosearch.ltr.feature_logger import FeatureLogger, FeatureLoggerConfig

from .test_feature_logger_support import make_world

pq: Any = importlib.import_module("pyarrow.parquet")  # pyarrow ships no type info

N_QUERIES = 200
N_CANDIDATES = 300


def test_log_query_plus_300_candidates_call_latency(tmp_path: Path) -> None:
    base = make_world(N_CANDIDATES)
    records = [
        base.record.model_copy(
            update={
                "query_id": f"Q-{i}",
                "query_vectors_ref": FeatureLogger.ref_for(f"Q-{i}"),
            }
        )
        for i in range(N_QUERIES)
    ]
    config = FeatureLoggerConfig(queue_max_items=4096, flush_interval_sec=0.2)
    lat_ms: list[float] = []
    with FeatureLogger(tmp_path, config) as lg:
        for record in records:
            start = time.perf_counter()
            ok = lg.log_query(record, base.vectors) and lg.log_candidates(base.logs)
            lat_ms.append((time.perf_counter() - start) * 1000.0)
            assert ok
            time.sleep(0.001)  # the search path does other work between calls
    stats = lg.stats
    assert stats.dropped == 0 and stats.errors == 0
    assert stats.written == N_QUERIES * (1 + N_CANDIDATES)
    arr = np.asarray(lat_ms)
    p50, p95, p99, mx = (float(np.percentile(arr, q)) for q in (50, 95, 99, 100))
    print(
        f"\nlogger overhead over {N_QUERIES} queries x {N_CANDIDATES} candidates: "
        f"min={arr.min():.3f} p50={p50:.3f} p95={p95:.3f} p99={p99:.3f} max={mx:.3f} ms; "
        f"loadavg={os.getloadavg()}"
    )
    assert p95 < 20.0  # generous: the machine is shared; the real number is printed above
    rows = sum(pq.read_metadata(f).num_rows for f in (tmp_path / "features").rglob("*.parquet"))
    assert rows == N_QUERIES * N_CANDIDATES
