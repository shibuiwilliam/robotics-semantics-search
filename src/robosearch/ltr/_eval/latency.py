"""Latency measurement (ADR-0009 D3 "Latency"): the protocol as pure code over callables.

Timed quantity: ``SearchResponse.timings.total_ms`` of one ``SearchOrchestrator.search`` call with
production settings (``top_k`` 20, the real reranker, the router, query embedding, recall legs, RRF,
hydration, DTW with a PREWARMED episode cache, rerank, post-processing; HTTP excluded). For a Tier 1
query the planning of ``plan_call`` (router and waveform materialisation, run before ``search``
because the harness builds the plan itself) is added to ``plan_ms`` and to the total, so a text
query pays its routing once either way.

Protocol: one unmeasured warm-up pass over the whole set, then ``max(min_passes, ceil(min_samples /
n_queries))`` measured passes, strictly sequential, one caller thread. ``p95 = np.percentile(x, 95,
method="higher")``. A run whose 1-minute load average at the start exceeds ``max_load_avg_start`` is
``latency_valid: false`` and cannot close the latency item. Before each profile the caller waits a
bounded time for the load to settle (:func:`wait_for_settle`), then samples the start load; the
validity rule is unaffected. The DTW budget is the p95 of ``dtw_ms``
over the queries that ran DTW on at least ``dtw_min_candidates`` candidates (warm cache), the cold
number is measured separately by the caller on an empty cache.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from robosearch.ltr._eval.config import EvalConfig
from robosearch.search.orchestrator import SearchResponse

__all__ = [
    "STAGES",
    "Settle",
    "TimedQuery",
    "load_avg_1min",
    "measure_profile",
    "p95",
    "status_of",
    "wait_for_settle",
]

STAGES: Final[tuple[str, ...]] = (
    "plan",
    "vectors",
    "recall",
    "fusion",
    "hydrate",
    "dtw",
    "rerank",
    "postprocess",
)


@dataclass(frozen=True, slots=True)
class TimedQuery:
    """One query of a latency set: ``run()`` searches; ``pre_ms`` is added to plan and total."""

    query_id: str
    run: Callable[[], SearchResponse]
    pre_ms: Callable[[], float] | None = None


def load_avg_1min() -> float:
    """The 1-minute load average of the host."""
    return os.getloadavg()[0]


@dataclass(frozen=True, slots=True)
class Settle:
    """Outcome of one bounded settle wait."""

    wait_sec: float
    settled: bool  # False: the load was still above the limit when the wait ran out


def wait_for_settle(
    limit: float,
    max_wait_sec: float,
    poll_sec: float,
    *,
    load: Callable[[], float] = load_avg_1min,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Settle:
    """Poll ``load`` until it is ``<= limit``, for at most ``max_wait_sec``.

    The harness' own work (the previous profile, the warm-up) raises the load average, which decays
    only over minutes; this lets it settle before ``load_avg_start`` is sampled. It changes no
    validity rule: the caller samples the load afterwards and a load that never settled leaves the
    block invalid.
    """
    if poll_sec <= 0.0:
        raise ValueError("poll_sec must be positive")
    start = clock()
    while True:
        current = load()
        waited = clock() - start
        if current <= limit:
            return Settle(waited, True)
        remaining = max_wait_sec - waited
        if remaining <= 0.0:
            return Settle(waited, False)
        sleep(min(poll_sec, remaining))


def p95(values: Sequence[float], method: str = "higher") -> float | None:
    """``np.percentile(values, 95, method=...)`` (``None`` for no sample)."""
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), 95, method=method))  # type: ignore[call-overload]


def _run_one(q: TimedQuery) -> tuple[SearchResponse, float]:
    resp = q.run()
    pre = 0.0 if q.pre_ms is None else q.pre_ms()
    return resp, pre


def measure_profile(
    queries: Sequence[TimedQuery],
    cfg: EvalConfig,
    *,
    dtw_profile: bool,
    target_ms: float | None,
    load_avg_start: float,
    load_avg_end: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Measure one profile (warm-up, passes, percentiles); returns its ``latency`` block."""
    lat = cfg.latency
    if not queries:
        return {"n_samples": 0, "status": "not_evaluable", "latency_valid": False}
    for q in queries:  # warm-up pass: not measured
        q.run()
    passes = max(lat.min_passes, math.ceil(lat.min_samples / len(queries)))
    totals: list[float] = []
    stages: dict[str, list[float]] = {s: [] for s in STAGES}
    dtw_ms: list[float] = []
    for _ in range(passes):
        for q in queries:
            resp, pre = _run_one(q)
            t = resp.timings
            totals.append(t.total_ms + pre)
            for s in STAGES:
                value = getattr(t, f"{s}_ms") + (pre if s == "plan" else 0.0)
                stages[s].append(value)
            if (
                dtw_profile
                and resp.context.ts_query_waveform is not None
                and resp.n_fused >= lat.dtw_min_candidates
            ):
                dtw_ms.append(t.dtw_ms)
    valid = load_avg_start <= lat.max_load_avg_start
    p = p95(totals, lat.percentile_method)
    block: dict[str, Any] = {
        "n_samples": len(totals),
        "n_queries": len(queries),
        "n_passes": passes,
        "p50": float(np.percentile(np.asarray(totals), 50, method="higher")),  # type: ignore[call-overload]
        "p95": p,
        "stages_p95": {s: p95(v, lat.percentile_method) for s, v in stages.items()},
        "dtw_p95_ms": p95(dtw_ms, lat.percentile_method),
        "n_dtw_samples": len(dtw_ms),
        "latency_valid": valid,
        "load_avg_start": load_avg_start,
        "load_avg_end": load_avg_end() if load_avg_end is not None else os.getloadavg()[0],
        "target_ms": target_ms,
    }
    block["status"] = status_of(p, target_ms, valid, len(totals) >= lat.min_samples)
    return block


def status_of(p95_ms: float | None, target_ms: float | None, valid: bool, enough: bool) -> str:
    """``met`` / ``not_met`` / ``reported`` (no target) / ``not_evaluable`` (invalid or too few)."""
    if p95_ms is None or not valid or not enough:
        return "not_evaluable"
    if target_ms is None:
        return "reported"
    return "met" if p95_ms < target_ms else "not_met"
