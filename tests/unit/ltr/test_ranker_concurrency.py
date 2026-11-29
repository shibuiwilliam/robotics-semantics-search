"""Thread safety of ``LTRReranker``: 8 threads sharing one model, one pending map and one logger."""

from __future__ import annotations

import dataclasses
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr.feature_logger import read_feature_logs, read_query_log
from robosearch.ltr.ranker import LTRReranker
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import CandidatePayload
from robosearch.search.ranker import QueryContext, RerankedCandidate

from .test_ranker_support import PROFILE, logger_for, make_query, trained_model

N_THREADS = 8
QUERIES_PER_THREAD = 12
N_CANDIDATES = 10

Work = list[tuple[QueryContext, list[CandidatePayload]]]


def _work() -> list[Work]:
    out: list[Work] = []
    for t in range(N_THREADS):
        items: Work = []
        for i in range(QUERIES_PER_THREAD):
            ctx, payloads, _ = make_query(
                N_CANDIDATES, query_id=f"T{t}-Q{i}", seed=t * 100 + i, id_prefix=f"S{t}-{i}"
            )
            items.append((ctx, payloads))
        out.append(items)
    return out


def _run_threads(
    reranker: LTRReranker, work: list[Work]
) -> tuple[dict[str, list[RerankedCandidate]], list[BaseException]]:
    results: dict[str, list[RerankedCandidate]] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()
    barrier = threading.Barrier(N_THREADS)

    def body(items: Work) -> None:
        try:
            barrier.wait(timeout=30)
            for index, (ctx, payloads) in enumerate(items):
                ranked = reranker.rerank(ctx, payloads)
                with lock:
                    results[ctx.query_id] = ranked
                if index % 2 == 0:  # odd queries are never finalized (cancelled requests)
                    reranker.finalize(ctx, [r.candidate_id for r in ranked][:4])
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=body, args=(items,)) for items in work]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=120)
    return results, errors


@pytest.mark.parametrize("cap", [512, 5])
def test_eight_threads_match_the_sequential_result_and_log_every_row_once(
    tmp_path: Path, cap: int
) -> None:
    work = _work()
    model = trained_model()
    reference = LTRReranker({PROFILE: model})
    expected = {
        ctx.query_id: [(r.candidate_id, r.score) for r in reference.rerank(ctx, payloads)]
        for items in work
        for ctx, payloads in items
    }
    logger = logger_for(tmp_path)
    reranker = LTRReranker(
        {PROFILE: model}, logger, {"pending_max_queries": cap, "reaper_interval_sec": 0.0}
    )
    results, errors = _run_threads(reranker, work)
    assert errors == []
    assert {q: [(r.candidate_id, r.score) for r in ranked] for q, ranked in results.items()} == (
        expected
    )
    reranker.close()
    logger.close()
    stats = logger.stats
    assert stats.dropped == 0 and stats.errors == 0
    total_queries = N_THREADS * QUERIES_PER_THREAD
    raw = read_feature_logs(tmp_path, dedupe=False)
    # every impression exactly once: no double write from a finalize/evict race, none lost
    assert len(raw) == total_queries * N_CANDIDATES
    assert max(Counter((log.query_id, log.candidate_id) for log in raw).values()) == 1
    assert len(read_query_log(tmp_path)) == total_queries
    assert reranker.pending_count == 0
    s = reranker.stats
    assert s.queries == total_queries
    assert s.finalized + s.flushed_on_cap + s.flushed_on_expiry + s.flushed_on_close == (
        total_queries
    )
    if cap == 512:
        assert s.finalized == total_queries // 2
        assert s.flushed_on_close == total_queries // 2
        shown = {log.candidate_id: log.rank_displayed for log in raw if log.query_id == "T0-Q0"}
        assert sorted(v for v in shown.values() if v is not None) == [1, 2, 3, 4]
    else:
        assert s.flushed_on_cap > 0


def test_concurrent_close_and_rerank_do_not_raise(tmp_path: Path) -> None:
    work = _work()[:4]
    logger = logger_for(tmp_path)
    reranker = LTRReranker({PROFILE: trained_model()}, logger, {"reaper_interval_sec": 0.0})
    stop = threading.Event()
    errors: list[BaseException] = []

    def closer() -> None:
        stop.wait(0.05)
        try:
            reranker.close()
        except BaseException as exc:
            errors.append(exc)

    closing = threading.Thread(target=closer)
    closing.start()
    results, run_errors = _run_threads_n(reranker, work, stop)
    closing.join(timeout=30)
    logger.close()
    assert errors == [] and run_errors == []
    assert len(results) == sum(len(items) for items in work)


def _run_threads_n(
    reranker: LTRReranker, work: list[Work], stop: threading.Event
) -> tuple[dict[str, int], list[BaseException]]:
    results: dict[str, int] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()

    def body(items: Work) -> None:
        try:
            for index, (ctx, payloads) in enumerate(items):
                if index == 2:
                    stop.set()
                ranked = reranker.rerank(ctx, payloads)
                with lock:
                    results[ctx.query_id] = len(ranked)
                reranker.finalize(ctx, [r.candidate_id for r in ranked][:2])
        except BaseException as exc:
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=body, args=(items,)) for items in work]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=120)
    return results, errors


def test_predict_of_one_model_is_never_entered_concurrently() -> None:
    """The per-model lock: a predict that is not re-entrant must still be safe under 8 threads."""
    model = trained_model()
    guard = threading.Lock()
    state = {"inflight": 0, "max": 0}

    @dataclasses.dataclass(frozen=True, eq=False)
    class NotReentrant(TrainedModel):
        def predict(self, X: Any, *, num_threads: int | None = None) -> Any:
            with guard:
                state["inflight"] += 1
                state["max"] = max(state["max"], state["inflight"])
            try:
                time.sleep(0.002)
                return super().predict(X, num_threads=num_threads)
            finally:
                with guard:
                    state["inflight"] -= 1

    fields = {f.name: getattr(model, f.name) for f in dataclasses.fields(TrainedModel)}
    reranker = LTRReranker({PROFILE: NotReentrant(**fields)})
    work = _work()
    results, errors = _run_threads(reranker, work)
    assert errors == [] and len(results) == N_THREADS * QUERIES_PER_THREAD
    assert state["max"] == 1
