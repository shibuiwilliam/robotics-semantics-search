"""``SearchResponse.model_version`` (ADR-0013 D-11): one version per query, from ALL candidates."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.schemas import (
    CandidatePayload,
    ParsedSearchPlan,
    RangeFilter,
    SearchRequest,
)
from robosearch.search.orchestrator import (
    ExampleQuery,
    RerankerContractError,
    SearchOrchestrator,
    SearchResponse,
)
from robosearch.search.ranker import IdentityReranker, QueryContext, RerankedCandidate
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedTS,
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
    profiles_with,
)

pytestmark = pytest.mark.unit

V1 = "robosearch-ltr-scene_discovery:000000000001"
V2 = "robosearch-ltr-scene_discovery:000000000002"
N_DOCS = 5
PLAN = ParsedSearchPlan(lexical_query="alpha")

VersionOf = Callable[[QueryContext, int], "str | None"]
"""``(ctx, position in the reranker output) -> model_version``."""


class _Versioned:
    """Identity order and scores; ``version_of`` decides each candidate's ``model_version``."""

    def __init__(self, version_of: VersionOf) -> None:
        self._version_of = version_of
        self._inner = IdentityReranker()
        self.rerank_sizes: list[int] = []
        self.finalized: list[str] = []

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        self.rerank_sizes.append(len(candidates))
        ranked = self._inner.rerank(ctx, candidates)
        return [replace(r, model_version=self._version_of(ctx, i)) for i, r in enumerate(ranked)]

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.finalized.append(ctx.query_id)


def _const(version: str | None) -> VersionOf:
    return lambda _ctx, _position: version


def _backend() -> FakeBackend:
    """Document 0 is the example; every leg used by an entry path returns all documents."""
    docs = [doc(i, episode=i) for i in range(N_DOCS)]
    ranked = hits(*[d.segment_id for d in docs])
    legs = (
        "bm25f",
        "param_only",
        "ann_text:example_text_to_text_emb",
        "ann_motion_canonical:motion_to_canonical",
        "ann_video_wrist:example_video_to_video_wrist",
    )
    return make_backend(docs, script=dict.fromkeys(legs, ranked))


def _example_id() -> str:
    return doc(0, episode=0).segment_id


def _waveform() -> NDArray[np.float32]:
    return np.random.default_rng(1).normal(size=(100, 16)).astype(np.float32)


def _clip() -> NDArray[np.uint8]:
    return np.random.default_rng(2).integers(1, 255, size=(2, 8, 8, 3), dtype=np.uint8)


def _orchestrator(backend: FakeBackend, reranker: _Versioned | None) -> SearchOrchestrator:
    orchestrator = make_orchestrator(
        backend,
        reranker=reranker,
        image_embedder=AlignedImageText(),
        ts_embedder=AlignedTS(),
    )
    # no Zarr behind the fake documents: the example's own slice comes from here
    orchestrator._waveform_reader = lambda _seg: _waveform()  # pyright: ignore[reportPrivateUsage]
    return orchestrator


ENTRY_PATHS: dict[str, Callable[[SearchOrchestrator], SearchResponse]] = {
    "text": lambda o: o.search("alpha"),
    "plan": lambda o: o.search(plan=PLAN),
    "text_and_plan": lambda o: o.search("alpha", plan=PLAN),
    "filters": lambda o: o.search(
        filters=(RangeFilter(field="params.object_mass_kg", gte=0.0, lte=100.0),)
    ),
    "waveform": lambda o: o.search(waveform=_waveform().astype(float).tolist()),
    "text_with_example": lambda o: o.search("alpha", example_segment_id=_example_id()),
    "search_request": lambda o: o.search_request(SearchRequest(text="alpha")),
    "search_request_example": lambda o: o.search_request(
        SearchRequest(example_segment_id=_example_id())
    ),
    "example_segment": lambda o: o.search_by_example(ExampleQuery(segment_id=_example_id())),
    "example_waveform": lambda o: o.search_by_example(ExampleQuery(waveform=_waveform())),
    "example_clip": lambda o: o.search_by_example(ExampleQuery(clip=_clip())),
    "similar": lambda o: o.similar_to_segment(_example_id()),
}


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
def test_every_entry_path_reports_the_version_of_the_reranker(path: str) -> None:
    reranker = _Versioned(_const(V1))
    with _orchestrator(_backend(), reranker) as orchestrator:
        response = ENTRY_PATHS[path](orchestrator)
    assert response.candidates, "the path must have reranked something"
    assert response.model_version == V1


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
def test_every_entry_path_reports_none_for_the_rrf_order(path: str) -> None:
    with _orchestrator(_backend(), None) as orchestrator:
        response = ENTRY_PATHS[path](orchestrator)
    assert response.candidates
    assert response.model_version is None


@pytest.mark.parametrize("path", sorted(ENTRY_PATHS))
def test_every_entry_path_refuses_mixed_versions(path: str) -> None:
    reranker = _Versioned(lambda _ctx, position: V1 if position == 0 else V2)
    with (
        _orchestrator(_backend(), reranker) as orchestrator,
        pytest.raises(RerankerContractError, match="model_version"),
    ):
        ENTRY_PATHS[path](orchestrator)
    assert reranker.finalized == []


@pytest.mark.parametrize(
    ("first", "last"),
    [(V1, V2), (V1, None), (None, V1)],
    ids=["two_versions", "version_then_none", "none_then_version"],
)
def test_a_differing_candidate_cut_by_top_k_is_still_an_error(
    first: str | None, last: str | None
) -> None:
    # only the LAST of the reranked candidates differs and top_k = 1 would never display it
    reranker = _Versioned(lambda _ctx, position: last if position == N_DOCS - 1 else first)
    with (
        _orchestrator(_backend(), reranker) as orchestrator,
        pytest.raises(RerankerContractError, match="2 model_version values"),
    ):
        orchestrator.search(plan=PLAN, top_k=1)
    assert reranker.rerank_sizes == [N_DOCS]
    assert reranker.finalized == []


def test_a_differing_candidate_suppressed_by_nms_is_still_an_error() -> None:
    docs = [doc(0, episode=0), doc(1, episode=0)]  # IoU 0.6: the second one is suppressed
    backend = make_backend(docs, script={"bm25f": hits(*[d.segment_id for d in docs])})
    with make_orchestrator(backend) as orchestrator:
        assert [s.segment_id for s in orchestrator.search(plan=PLAN).suppressed] == [
            docs[1].segment_id
        ]
    reranker = _Versioned(lambda _ctx, position: V1 if position == 0 else V2)
    with (
        make_orchestrator(backend, reranker=reranker) as orchestrator,
        pytest.raises(RerankerContractError),
    ):
        orchestrator.search(plan=PLAN)


def test_no_candidates_means_no_version_and_no_rerank_call() -> None:
    reranker = _Versioned(_const(V1))
    backend = make_backend([doc(0, episode=0)])  # bm25f returns nothing
    with make_orchestrator(backend, reranker=reranker) as orchestrator:
        empty = orchestrator.search(plan=PLAN)
    with _orchestrator(_backend(), reranker) as orchestrator:
        filtered = orchestrator.search(plan=PLAN, candidate_filter=lambda _sid: False)
    for response in (empty, filtered):
        assert response.candidates == ()
        assert response.model_version is None
    assert reranker.rerank_sizes == []


def test_the_version_belongs_to_the_query_not_to_the_orchestrator() -> None:
    """A/B: consecutive and concurrent queries may differ; nothing is carried over."""
    versions: dict[str, str | None] = {"a": V1, "b": V2, "c": None, "d": V1}
    barrier = threading.Barrier(len(versions))
    reranker = _Versioned(lambda ctx, _position: versions[ctx.query_id])
    with make_orchestrator(
        _backend(), reranker=reranker, profiles=profiles_with(top_k=2)
    ) as orchestrator:
        for qid, expected in versions.items():
            assert orchestrator.search(plan=PLAN, query_id=qid).model_version == expected

        def run(qid: str) -> tuple[str, str | None]:
            barrier.wait()
            return qid, orchestrator.search(plan=PLAN, query_id=qid).model_version

        with ThreadPoolExecutor(max_workers=len(versions)) as pool:
            assert dict(pool.map(run, versions)) == versions


def test_the_field_defaults_to_none() -> None:
    with _orchestrator(_backend(), _Versioned(_const(V1))) as orchestrator:
        r = orchestrator.search(plan=PLAN)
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
    )
    assert rebuilt.model_version is None
