"""``candidate_filter``: a per-call keep/drop predicate applied right after RRF fusion.

The ranking-eval harness needs baseline and model on an IDENTICAL pool: the production fused top-N
minus the candidates it does not evaluate. The filter therefore runs BEFORE hydration, DTW, rerank,
NMS / MMR and top-K (MMR is list dependent), the pool is never back-filled to ``fuse_top_n`` and RRF
scores are not recomputed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import (
    CandidatePayload,
    ParsedSearchPlan,
    SearchRequest,
    SegmentDocument,
    TsMatch,
)
from robosearch.search.orchestrator import ExampleQuery, SearchOrchestrator, SearchResponse
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
    profiles_with,
)

pytestmark = pytest.mark.unit

N_DOCS = 30
FUSE_N = 10
PLAN = ParsedSearchPlan(lexical_query="alpha")


def _ids(n: int = N_DOCS) -> list[str]:
    return [doc(i, episode=i).segment_id for i in range(n)]


def _corpus(n: int = N_DOCS) -> FakeBackend:
    docs = [doc(i, episode=i) for i in range(n)]
    return make_backend(docs, script={"bm25f": hits(*_ids(n))})


def _drop(dropped: set[str]) -> Callable[[str], bool]:
    return lambda sid: sid not in dropped


class SpyReranker:
    """Identity scores; records every candidate list it was handed and every finalize."""

    def __init__(self) -> None:
        self.inner = IdentityReranker()
        self.seen: list[list[str]] = []
        self.finalized: list[tuple[str, ...]] = []

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        self.seen.append([c.segment_id for c in candidates])
        return self.inner.rerank(ctx, candidates)

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.finalized.append(tuple(displayed_ids))


class SpyDtw:
    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    def __call__(
        self, ctx: QueryContext, cands: Sequence[CandidatePayload]
    ) -> Mapping[str, TsMatch | None]:
        self.seen.append([c.segment_id for c in cands])
        return {c.segment_id: None for c in cands}


def _orchestrator(
    backend: FakeBackend,
    *,
    reranker: SpyReranker | None = None,
    dtw: SpyDtw | None = None,
    fuse_top_n: int = FUSE_N,
    **profile_overrides: object,
) -> SearchOrchestrator:
    return make_orchestrator(
        backend,
        reranker=reranker,
        dtw=dtw,
        profiles=profiles_with(fuse_top_n=fuse_top_n, **profile_overrides),
    )


def _waveform(rows: int = 100) -> NDArray[np.float32]:
    return np.random.default_rng(1).normal(size=(rows, 16)).astype(np.float32)


# ------------------------------------------------------------------ before hydration, no back-fill
def test_the_filter_runs_before_hydration_dtw_and_rerank_without_back_fill() -> None:
    ids = _ids()
    dropped = {ids[1], ids[4], ids[5], ids[9]}  # all inside the fused top 10
    backend = _corpus()
    spy, dtw = SpyReranker(), SpyDtw()
    waved = PLAN.model_copy(update={"ts_query_waveform": _waveform().astype(float).tolist()})
    with _orchestrator(backend, reranker=spy, dtw=dtw) as o:
        response = o.search(plan=waved, candidate_filter=_drop(dropped))

    kept = [s for s in ids[:FUSE_N] if s not in dropped]
    assert len(kept) == 6
    assert backend.fetched == [tuple(kept)]  # hydration saw only kept, no ids 10.. back-filled
    assert dtw.seen == [kept]
    assert spy.seen == [kept]
    assert list(response.displayed_ids) == kept  # order of the kept candidates unchanged
    assert response.n_fused == 6
    assert response.n_fused_before_filter == FUSE_N
    assert set(response.rank_pre_postprocess) == set(kept)
    assert spy.finalized == [tuple(kept)]


def test_counts_and_notes_report_the_dropped_hits() -> None:
    ids = _ids()
    with _orchestrator(_corpus()) as o:
        response = o.search(plan=PLAN, candidate_filter=_drop({ids[0], ids[2], ids[3]}))
    assert response.n_fused == FUSE_N - 3
    assert response.n_fused_before_filter == FUSE_N
    assert "candidate_filter dropped 3 of 10 fused hits" in response.notes


def test_a_filter_dropping_nothing_still_reports_zero_and_equals_the_unfiltered_run() -> None:
    with _orchestrator(_corpus()) as o:
        plain = o.search(plan=PLAN)
        keep_all = o.search(plan=PLAN, candidate_filter=lambda _sid: True)
    assert keep_all.displayed_ids == plain.displayed_ids
    assert keep_all.scores == plain.scores
    assert "candidate_filter dropped 0 of 10 fused hits" in keep_all.notes
    assert keep_all.n_fused == keep_all.n_fused_before_filter == plain.n_fused


def test_default_none_is_byte_identical_and_adds_no_note() -> None:
    with _orchestrator(_corpus()) as o:
        plain = o.search(plan=PLAN)
        explicit = o.search(plan=PLAN, candidate_filter=None)
    assert plain.n_fused == plain.n_fused_before_filter == FUSE_N
    assert not any("candidate_filter" in n for n in plain.notes)
    assert explicit.displayed_ids == plain.displayed_ids
    assert explicit.candidates == plain.candidates
    assert explicit.notes == plain.notes


def test_rrf_scores_and_relative_order_of_kept_candidates_are_untouched() -> None:
    ids = _ids()
    with _orchestrator(_corpus(), top_k=FUSE_N, mmr_lambda=1.0) as o:
        plain = o.search(plan=PLAN)
        filtered = o.search(plan=PLAN, candidate_filter=_drop({ids[0], ids[3], ids[7]}))
    before = {c.segment_id: c.rrf_score for c in plain.candidates}
    after = [(c.segment_id, c.rrf_score) for c in filtered.candidates]
    assert [s for s, _ in after] == [
        s for s in plain.displayed_ids if s in before and s in dict(after)
    ]
    for sid, score in after:
        assert score == before[sid]  # not recomputed


def test_the_filter_receives_exactly_the_fused_top_n_in_fused_order() -> None:
    ids = _ids()
    asked: list[str] = []

    def spy_filter(sid: str) -> bool:
        asked.append(sid)
        return True

    with _orchestrator(_corpus()) as o:
        o.search(plan=PLAN, candidate_filter=spy_filter)
    assert asked == ids[:FUSE_N]  # top-N trimming happened first; nothing beyond it is asked


def test_a_filter_dropping_everything_gives_an_empty_response() -> None:
    backend = _corpus()
    spy = SpyReranker()
    with _orchestrator(backend, reranker=spy) as o:
        response = o.search(plan=PLAN, candidate_filter=lambda _sid: False)
    assert response.candidates == ()
    assert response.n_fused == 0 and response.n_fused_before_filter == FUSE_N
    assert backend.fetched == [] and spy.seen == []
    assert "candidate_filter dropped 10 of 10 fused hits" in response.notes


def test_the_filter_exception_is_a_caller_error_and_propagates() -> None:
    def boom(_sid: str) -> bool:
        raise RuntimeError("bad filter")

    with _orchestrator(_corpus()) as o, pytest.raises(RuntimeError, match="bad filter"):
        o.search(plan=PLAN, candidate_filter=boom)
    backend, example = _example_backend()
    with _orchestrator(backend) as o, pytest.raises(RuntimeError, match="bad filter"):
        o.similar_to_segment(example.segment_id, candidate_filter=boom)


def test_top_k_50_is_accepted() -> None:
    ids = _ids(60)
    backend = _corpus(60)
    with _orchestrator(backend, fuse_top_n=60) as o:
        response = o.search(plan=PLAN, top_k=50, candidate_filter=_drop({ids[0]}))
    assert len(response.candidates) == 50
    assert response.n_fused_before_filter == 60 and response.n_fused == 59


# ------------------------------------------------------------------ other entry points
def test_search_request_forwards_the_filter() -> None:
    backend = _corpus()
    spy = SpyReranker()
    with _orchestrator(backend, reranker=spy) as o:
        response = o.search_request(
            SearchRequest(text="alpha", top_k=5), candidate_filter=_drop(set(_ids()[:2]))
        )
    assert response.n_fused_before_filter > response.n_fused
    assert all(s not in set(_ids()[:2]) for s in spy.seen[0])
    assert any("candidate_filter dropped" in n for n in response.notes)


def _example_backend() -> tuple[FakeBackend, SegmentDocument]:
    docs = [doc(i, episode=i) for i in range(N_DOCS)]
    ids = [d.segment_id for d in docs]
    backend = make_backend(docs, script={"ann_text:example_text_to_text_emb": hits(*ids)})
    return backend, docs[0]


def test_search_by_example_applies_the_filter_before_hydration_and_dtw() -> None:
    backend, example = _example_backend()
    ids = _ids()
    dropped = {ids[2], ids[3], ids[6]}
    spy, dtw = SpyReranker(), SpyDtw()
    with _orchestrator(backend, reranker=spy, dtw=dtw) as o:
        o._waveform_reader = lambda _seg: _waveform()  # pyright: ignore[reportPrivateUsage]
        response = o.search_by_example(
            ExampleQuery(
                segment_id=example.segment_id,
                include_example=True,
                candidate_filter=_drop(dropped),
            )
        )
    kept = [s for s in ids[:FUSE_N] if s not in dropped]
    assert backend.fetched[0] == (example.segment_id,)  # the example fetch itself
    assert backend.fetched[1:] == [tuple(kept)]  # hydration: the kept pool only
    assert dtw.seen == [kept]  # the waveform plan ran DTW on the kept pool only
    assert spy.seen == [kept]
    assert response.n_fused == len(kept) and response.n_fused_before_filter == FUSE_N
    assert "candidate_filter dropped 3 of 10 fused hits" in response.notes


def test_search_by_example_default_has_no_filter_and_exception_propagates() -> None:
    backend, example = _example_backend()

    def boom(_sid: str) -> bool:
        raise ValueError("nope")

    with _orchestrator(backend) as o:
        o._waveform_reader = lambda _seg: _waveform()  # pyright: ignore[reportPrivateUsage]
        plain = o.search_by_example(ExampleQuery(segment_id=example.segment_id))
        assert plain.n_fused == plain.n_fused_before_filter
        assert ExampleQuery(segment_id=example.segment_id).candidate_filter is None
        with pytest.raises(ValueError, match="nope"):
            o.search_by_example(ExampleQuery(segment_id=example.segment_id, candidate_filter=boom))


def test_similar_to_segment_forwards_the_filter_and_still_excludes_the_example() -> None:
    backend, example = _example_backend()
    ids = _ids()
    spy = SpyReranker()
    with _orchestrator(backend, reranker=spy) as o:
        response = o.similar_to_segment(
            example.segment_id, candidate_filter=_drop({ids[1], ids[2]})
        )
    # the example (ids[0]) is excluded by the seed rule before fusion, ids[1:3] by the filter
    assert spy.seen == [[s for s in ids[3 : FUSE_N + 1]]]
    assert response.n_fused == FUSE_N - 2 and response.n_fused_before_filter == FUSE_N


# ------------------------------------------------------------------ thread safety, response default
def test_concurrent_queries_with_different_filters_do_not_interfere() -> None:
    ids = _ids()
    barrier = threading.Barrier(4)
    with _orchestrator(_corpus()) as o:

        def run(i: int) -> tuple[int, list[str]]:
            drop = {ids[i]}
            barrier.wait()
            r = o.search(plan=PLAN, candidate_filter=_drop(drop))
            return i, list(r.displayed_ids)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(run, range(4)))
    for i, shown in results:
        assert ids[i] not in shown
        assert len(shown) == FUSE_N - 1


def test_response_without_the_field_defaults_it_to_n_fused() -> None:
    with _orchestrator(_corpus()) as o:
        r = o.search(plan=PLAN)
    rebuilt = SearchResponse(
        query_id=r.query_id,
        plan=r.plan,
        ranking_profile=r.ranking_profile,
        context=r.context,
        candidates=r.candidates,
        scores=r.scores,
        legs=r.legs,
        timings=r.timings,
        rank_pre_postprocess=r.rank_pre_postprocess,
        n_fused=7,
    )
    assert rebuilt.n_fused_before_filter == 7
