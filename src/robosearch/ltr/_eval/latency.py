"""Latency measurement (ADR-0009 D3 "Latency"): the protocol as pure code over callables.

Timed quantity: ``SearchResponse.timings.total_ms`` of one ``SearchOrchestrator.search`` call with
production settings (``top_k`` 20, the real reranker, the router, query embedding, recall legs, RRF,
hydration, DTW with a PREWARMED episode cache, rerank, post-processing; HTTP excluded). For a Tier 1
query the planning of ``plan_call`` (router and waveform materialisation, run before ``search``
because the harness builds the plan itself) is added to ``plan_ms`` and to the total, so a text
query pays its routing once either way.

Protocol: one unmeasured warm-up pass over the whole set, then ``max(min_passes, ceil(min_samples /
n_queries))`` measured passes, strictly sequential, one caller thread. ``p95 = np.percentile(x, 95,
method="higher")``. The DTW budget is the p95 of ``dtw_ms`` over the queries that ran DTW on at
least ``dtw_min_candidates`` candidates (warm cache), the cold number is measured separately by the
caller on an empty cache.

Validity (``latency.validity_rule``; ``latency_valid`` is computed by :func:`stamp_validity` with
the gate's own ``latency_gate.validity_problems``, so producer and gate cannot disagree):

* ``adr-0020-v1`` (ADR-0020): before each profile the caller waits, bounded by
  ``settle_max_wait_sec``, for its preconditions (:func:`wait_for_preconditions`): the heavy lock is
  held by this process's parent (the ``scripts/heavy_lock.py`` wrapper), no process other than
  this one and its ancestors matches ``host_cpu.excluded_process_patterns`` (:func:`process_seen`)
  and the whole-host CPU busy mean over the last
  ``host_cpu.pre_window_sec`` is within ``host_cpu.max_host_busy_mean`` with enough samples. The
  sampler runs only inside that wait; nothing is sampled or checked during the warm-up and the
  timed passes. The load average is recorded only.
* ``adr-0009-load`` (ADR-0009 D3): a run whose 1-minute load average at the start exceeds
  ``max_load_avg_start`` is invalid; the caller waits a bounded time for the load to settle
  (:func:`wait_for_settle`), then samples the start load.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from robosearch.ltr._eval.config import EvalConfig, HostCpuConfig, LatencyConfig
from robosearch.ltr._eval.hostcpu import (
    CpuTicks,
    PreWindowStats,
    Sample,
    TickSource,
    busy_fraction,
    window_stats,
)
from robosearch.ltr._eval.latency_gate import (
    VALIDITY_LEGACY,
    VALIDITY_V1,
    host_cpu_settings,
    validity_problems,
)
from robosearch.search.orchestrator import SearchResponse

__all__ = [
    "STAGES",
    "Preconditions",
    "ProcessRow",
    "Settle",
    "TimedQuery",
    "heavy_lock_held_by_parent",
    "load_avg_1min",
    "matching_processes",
    "measure_profile",
    "p95",
    "parse_process_table",
    "precondition_fields",
    "process_seen",
    "read_process_table",
    "stamp_validity",
    "status_of",
    "wait_for_preconditions",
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


# ------------------------------------------------------------------ adr-0020-v1 preconditions
@dataclass(frozen=True, slots=True)
class ProcessRow:
    """One row of the host's process table."""

    pid: int
    ppid: int
    command: str


def parse_process_table(text: str) -> list[ProcessRow] | None:
    """Rows of ``ps -A -ww -o pid=,ppid=,command=`` (``None`` when a line is malformed)."""
    rows: list[ProcessRow] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=2)
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except (IndexError, ValueError):
            return None
        rows.append(ProcessRow(pid, ppid, parts[2] if len(parts) > 2 else ""))
    return rows


def read_process_table() -> list[ProcessRow] | None:
    """The host's process table through ``ps`` (macOS and Linux); ``None`` when it fails."""
    try:
        done = subprocess.run(  # fixed argv, no shell; ps from PATH (macOS / Linux base)
            ["ps", "-A", "-ww", "-o", "pid=,ppid=,command="],
            capture_output=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    return parse_process_table(done.stdout.decode("utf-8", errors="replace"))


def matching_processes(
    rows: Sequence[ProcessRow], patterns: Sequence[str], self_pid: int
) -> list[ProcessRow]:
    """Processes whose command line contains one of ``patterns`` (plain substring), except
    ``self_pid`` and its ancestors (the launching shell, ``heavy_lock.py``, a wrapper script): a
    launcher whose argv mentions a pattern never blocks its own measurement, on every OS."""
    parent = {row.pid: row.ppid for row in rows}
    skip: set[int] = set()
    pid: int | None = self_pid
    while pid is not None and pid > 0 and pid not in skip:
        skip.add(pid)
        pid = parent.get(pid)
    return [
        row
        for row in rows
        if row.pid not in skip and any(pattern in row.command for pattern in patterns)
    ]


def process_seen(
    patterns: Sequence[str],
    *,
    table: Callable[[], list[ProcessRow] | None] = read_process_table,
    self_pid: int | None = None,
) -> bool:
    """Whether a process other than this one and its ancestors matches one of ``patterns``.

    Fail closed: a process table that cannot be read counts as "seen".
    """
    rows = table()
    if rows is None:
        return True
    me = os.getpid() if self_pid is None else self_pid
    return bool(matching_processes(rows, patterns, me))


def heavy_lock_held_by_parent() -> bool:
    """Whether the heavy-lock holder sidecar names this process's parent on this host.

    The latency run is started as ``scripts/heavy_lock.py -- python -m ... latency``, so the
    wrapper that holds the machine-wide lock is the parent (ADR-0020 item 1).
    """
    import socket

    from robosearch.storage.heavy_lock import describe_holder

    try:
        holder = describe_holder()
    except (OSError, ValueError):
        return False
    return (
        holder is not None
        and holder.pid == os.getppid()
        and holder.hostname == socket.gethostname()
    )


@dataclass(frozen=True, slots=True)
class Preconditions:
    """Outcome of one bounded wait for the ``adr-0020-v1`` preconditions of a profile."""

    wait_sec: float
    settled: bool  # all three preconditions held together within the wait
    heavy_lock_holder_ok: bool
    pytest_seen: bool
    stats: PreWindowStats | None
    source: str | None


def wait_for_preconditions(
    lat: LatencyConfig,
    *,
    sampler: TickSource | None,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
    process_check: Callable[[], bool],
    lock_check: Callable[[], bool],
) -> Preconditions:
    """Wait, at most ``lat.settle_max_wait_sec``, until the preconditions hold together.

    The host CPU is sampled every ``host_cpu.sample_interval_sec``; once a whole pre-window has
    been observed the preconditions are evaluated every ``settle_poll_sec`` (``process_check``:
    an excluded process is running; ``lock_check``: the run holds its own heavy lock). A missing
    sampler or a lock not held by the run ends the wait at once (waiting cannot change either);
    the block is then invalid. Returns when they hold (``settled``) or the bound runs out. The
    sampler is never called after this function returns.
    """
    hc = lat.host_cpu
    bound = lat.settle_max_wait_sec
    start = clock()
    lock_now = lock_check()
    if sampler is None or not lock_now:
        return Preconditions(
            wait_sec=clock() - start,
            settled=False,
            heavy_lock_holder_ok=lock_now,
            pytest_seen=process_check(),
            stats=None,
            source=None if sampler is None else sampler.name,
        )
    samples: deque[Sample] = deque()
    prev: CpuTicks | None = sampler.read()
    prev_t = clock()
    next_check = start
    while True:
        now = clock()
        waited = now - start
        last_chance = waited >= bound
        if (waited >= hc.pre_window_sec or last_chance) and (now >= next_check or last_chance):
            next_check = now + lat.settle_poll_sec
            stats = window_stats(samples, now, hc.pre_window_sec)
            seen, lock = process_check(), lock_check()
            quiet = (
                waited >= hc.pre_window_sec
                and stats.mean is not None
                and stats.mean <= hc.max_host_busy_mean
                and stats.n_samples >= hc.min_samples()
            )
            if (quiet and not seen and lock) or not lock or last_chance:
                return Preconditions(
                    wait_sec=waited,
                    settled=quiet and not seen and lock,
                    heavy_lock_holder_ok=lock,
                    pytest_seen=seen,
                    stats=stats,
                    source=sampler.name,
                )
        sleep(min(hc.sample_interval_sec, max(0.0, bound - waited)))
        cur = sampler.read()
        t = clock()
        if prev is not None and cur is not None:
            busy = busy_fraction(prev, cur)
            if busy is not None:
                samples.append(Sample(prev_t, t, busy))
        prev, prev_t = cur, t
        while samples and samples[0].t_end <= t - hc.pre_window_sec:
            samples.popleft()


def precondition_fields(
    pre: Preconditions, *, lock_ok_at_start: bool, n_cpu: int | None, host_cpu: HostCpuConfig
) -> dict[str, Any]:
    """The ``adr-0020-v1`` fields of a block (ADR-0020 item 5), ``latency_valid`` excluded.

    ``host_cpu`` is the config the wait ran with; its window settings are stamped into the block
    (``latency_gate.host_cpu_settings``) and the gate requires them to equal the committed ones.
    """
    stats = pre.stats
    return {
        "validity_rule": VALIDITY_V1,
        "heavy_lock_holder_ok": bool(lock_ok_at_start and pre.heavy_lock_holder_ok),
        "pytest_seen": pre.pytest_seen,
        "host_cpu": {
            "pre_window": {
                "mean": None if stats is None else stats.mean,
                "max": None if stats is None else stats.max,
                "n_samples": 0 if stats is None else stats.n_samples,
                "wall_sec": 0.0 if stats is None else stats.wall_sec,
                "wait_sec": pre.wait_sec,
                "settled": pre.settled,
            },
            "n_cpu": n_cpu,
            "source": pre.source,
            **host_cpu_settings(host_cpu),
        },
    }


def stamp_validity(block: Mapping[str, Any], cfg: EvalConfig) -> tuple[bool, list[str]]:
    """``latency_valid`` of a fresh block: the gate's :func:`validity_problems` on its fields.

    The flag itself is assumed true for the check (it is what is being computed); every other
    condition of the block's rule must hold.
    """
    problems = validity_problems({**block, "latency_valid": True}, cfg)
    return not problems, problems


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
    preconditions: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Measure one profile (warm-up, passes, percentiles); returns its ``latency`` block.

    ``preconditions`` are the ``adr-0020-v1`` fields of :func:`precondition_fields` (decided before
    this call: nothing is sampled here); ``None`` stamps the ``adr-0009-load`` rule, judged on
    ``load_avg_start``. ``latency_valid`` comes from :func:`stamp_validity`.
    """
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
        "load_avg_start": load_avg_start,
        "load_avg_end": load_avg_end() if load_avg_end is not None else os.getloadavg()[0],
        "target_ms": target_ms,
    }
    if preconditions is None:
        block["validity_rule"] = VALIDITY_LEGACY
    else:
        block.update(preconditions)
    valid, _ = stamp_validity(block, cfg)
    block["latency_valid"] = valid
    block["status"] = status_of(p, target_ms, valid, len(totals) >= lat.min_samples)
    return block


def status_of(p95_ms: float | None, target_ms: float | None, valid: bool, enough: bool) -> str:
    """``met`` / ``not_met`` / ``reported`` (no target) / ``not_evaluable`` (invalid or too few)."""
    if p95_ms is None or not valid or not enough:
        return "not_evaluable"
    if target_ms is None:
        return "reported"
    return "met" if p95_ms < target_ms else "not_met"
