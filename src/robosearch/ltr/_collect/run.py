"""The collection loop: run Tier 1 queries through the search stack, log, checkpoint, resume.

Durability protocol (per ``checkpoint_every`` queries): the batch's rows are made visible with
``FeatureLogger.flush`` and only THEN the batch is appended to the journal (``journal.py``). A crash
therefore loses at most the queries of the unfinished batch (with the default
``checkpoint_every=1``:
the running query). Resuming re-reads the journal and the logged row counts, skips every finished
query and re-runs the rest; the readers keep the last row per ``(query, candidate)``, so a query
that
was logged but not yet journaled cannot create duplicate training rows.

A query is only journaled ``ok`` when the reranker and the logger report that its rows were handed
to
the writer without a drop, an error or a missing ``finalize``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from robosearch.ltr._collect.calls import CollectCall, CollectCallError, SearchLike, run_call
from robosearch.ltr._collect.journal import (
    Journal,
    JournalEntry,
    RunDescriptor,
    check_or_write_descriptor,
)
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._logging.layout import scrub_message
from robosearch.ltr.feature_logger import FeatureLogger, LoggerStats, iter_training_frames
from robosearch.ltr.ranker import LTRReranker, RankerStats

__all__ = [
    "CollectError",
    "CollectReport",
    "collect",
    "finished_queries",
    "logged_row_counts",
]


class CollectError(RuntimeError):
    """The collection cannot guarantee that logged rows are durable."""


@dataclass(frozen=True, slots=True)
class CollectReport:
    """What one :func:`collect` call did (queries of THIS call; ``n_resumed`` were skipped)."""

    n_selected: int
    n_resumed: int
    n_run: int
    n_ok: int
    n_empty: int
    n_skipped: int
    n_error: int
    seconds: float
    resumed_log_root: bool
    query_seconds: dict[str, float] = field(default_factory=lambda: {})
    errors: dict[str, str] = field(default_factory=lambda: {})
    candidates_logged: int = 0


def logged_row_counts(root: Path) -> dict[str, int]:
    """``{query_id: logged candidate rows}`` of a log root (duplicates already collapsed)."""
    return {f.query_id: len(f.candidate_ids) for f in iter_training_frames(root)}


def finished_queries(root: Path, journal: Journal) -> set[str]:
    """Queries that need no re-run: ``empty`` / ``skipped``, or ``ok`` with all journaled rows."""
    entries = journal.read()
    counts = logged_row_counts(root)
    done: set[str] = set()
    for qid, entry in entries.items():
        complete = entry.status == "ok" and (
            entry.n_candidates > 0 and counts.get(qid, 0) == entry.n_candidates
        )
        if entry.status in ("empty", "skipped") or complete:
            done.add(qid)
    return done


def _scrub(message: str) -> str:
    """Absolute paths of ANY root and secret-looking assignments never reach the journal."""
    return scrub_message(message, 300)


def collect(
    queries: Sequence[LabeledQuery],
    *,
    orchestrator: SearchLike,
    reranker: LTRReranker,
    logger: FeatureLogger,
    plan_of: Callable[[LabeledQuery], CollectCall],
    root: Path,
    descriptor: RunDescriptor,
    journal: Journal | None = None,
    checkpoint_every: int = 1,
    flush_timeout_sec: float = 60.0,
    progress: Callable[[int, int, JournalEntry], None] | None = None,
) -> CollectReport:
    """Run the not-yet-finished ``queries`` and journal them (see the module docstring)."""
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be >= 1")
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate query ids among the queries")
    resumed = check_or_write_descriptor(root, descriptor)
    jr = journal if journal is not None else Journal(root)
    done: set[str] = finished_queries(root, jr) if resumed else set()
    todo = [q for q in queries if q.query_id not in done]
    started = time.perf_counter()
    batch: list[JournalEntry] = []
    seconds: dict[str, float] = {}
    errors: dict[str, str] = {}
    final: dict[str, JournalEntry] = {}

    batch_stats = logger.stats

    def checkpoint() -> None:
        nonlocal batch, batch_stats
        if not batch:
            return
        if any(e.status == "ok" for e in batch):
            if not logger.flush(flush_timeout_sec):
                raise CollectError("the feature logger did not flush in time; rows may be lost")
            now = logger.stats
            if now.errors != batch_stats.errors or now.dropped != batch_stats.dropped:
                batch = [
                    replace(e, status="error", error="the logger reported lost rows")
                    if e.status == "ok"
                    else e
                    for e in batch
                ]
        jr.append(batch)
        for e in batch:
            final[e.query_id] = e
            if e.status == "error":
                errors[e.query_id] = e.error or "error"
        batch = []
        batch_stats = logger.stats

    for index, query in enumerate(todo, start=1):
        t0 = time.perf_counter()
        before_r, before_l = reranker.stats, logger.stats
        route = "?"
        try:
            call = plan_of(query)
            route = call.route
            response = run_call(orchestrator, call)
            n = len(response.rank_pre_postprocess)
            after_r, after_l = reranker.stats, logger.stats
            problem = _logging_problem(n, before_r, after_r, before_l, after_l, reranker)
            if problem is not None:
                entry = _error(query, route, problem, time.perf_counter() - t0)
            else:
                entry = JournalEntry(
                    query_id=query.query_id,
                    status="ok" if n > 0 else "empty",
                    profile=query.profile.value,
                    route=route,
                    n_candidates=n,
                    seconds=time.perf_counter() - t0,
                    notes=tuple(_scrub(n) for n in (*call.notes, *response.notes)),
                    extra={
                        "plan_ms": response.timings.plan_ms,
                        "recall_ms": response.timings.recall_ms,
                        "dtw_ms": response.timings.dtw_ms,
                        "total_ms": response.timings.total_ms,
                        "n_fused": float(response.n_fused),
                    },
                )
        except CollectCallError as exc:  # deterministic: nothing searchable, never retried
            entry = JournalEntry(
                query_id=query.query_id,
                status="skipped",
                profile=query.profile.value,
                route=route,
                seconds=time.perf_counter() - t0,
                error=_scrub(str(exc)),
            )
        except Exception as exc:  # one bad query must not stop the run; it is retried on resume
            entry = _error(
                query, route, f"{type(exc).__name__}: {_scrub(str(exc))}", time.perf_counter() - t0
            )
        seconds[query.query_id] = entry.seconds
        batch.append(entry)
        if progress is not None:
            progress(index, len(todo), entry)
        if len(batch) >= checkpoint_every:
            checkpoint()
    checkpoint()
    statuses = [e.status for e in final.values()]
    return CollectReport(
        n_selected=len(queries),
        n_resumed=len(queries) - len(todo),
        n_run=len(todo),
        n_ok=statuses.count("ok"),
        n_empty=statuses.count("empty"),
        n_skipped=statuses.count("skipped"),
        n_error=statuses.count("error"),
        seconds=time.perf_counter() - started,
        resumed_log_root=resumed,
        query_seconds=seconds,
        errors=errors,
        candidates_logged=sum(e.n_candidates for e in final.values() if e.status == "ok"),
    )


def _error(query: LabeledQuery, route: str, message: str, seconds: float) -> JournalEntry:
    return JournalEntry(
        query_id=query.query_id,
        status="error",
        profile=query.profile.value,
        route=route,
        seconds=seconds,
        error=_scrub(message),
    )


def _logging_problem(
    n: int,
    before_r: RankerStats,
    after_r: RankerStats,
    before_l: LoggerStats,
    after_l: LoggerStats,
    reranker: LTRReranker,
) -> str | None:
    """Why the query's rows cannot be trusted (None: they were handed to the writer cleanly)."""
    if after_r.log_dropped != before_r.log_dropped:
        return "reranker counter log_dropped changed during the query"
    if after_r.log_errors != before_r.log_errors:
        return "reranker counter log_errors changed during the query"
    if after_r.feature_errors != before_r.feature_errors:
        return "reranker counter feature_errors changed during the query"
    if after_l.dropped != before_l.dropped:
        return "logger counter dropped changed during the query"
    if after_l.errors != before_l.errors:
        return "logger counter errors changed during the query"
    if n > 0:
        if after_r.finalized - before_r.finalized != 1:
            return "finalize did not write the candidate rows of the query"
        if reranker.pending_count:
            return "the reranker still holds pending rows"
    return None
