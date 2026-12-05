"""Result shaping through ``SearchOrchestrator`` (ADR-0021 D-9): cap, same-episode exclusion,
display-filter hook, unchanged logging (``rank_pre_postprocess``, reranked features) and
``rank_displayed = None`` (absent from ``finalize``) for shaped-out candidates.

The default path is pinned against a digest captured from the pre-shaping code
(``_GOLDEN_SHA256``) on the Phase 6 fixture corpus with a scripted backend.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest

from robosearch.schemas import (
    CandidatePayload,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    RankingProfile,
    ResultShaping,
    ScoredId,
    SearchRequest,
    SegmentDocument,
)
from robosearch.search.orchestrator import SearchOrchestrator, SearchResponse, request_shaping
from robosearch.search.postprocess import temporal_iou
from robosearch.search.ranker import QueryContext, RerankedCandidate
from tests.p6_fixtures import make_p6_segment, p6_episodes
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    make_backend,
    make_orchestrator,
    profiles_with,
)

# --------------------------------------------------------------------------- fixtures


def corpus_docs() -> list[SegmentDocument]:
    """Segments 0, 1, 4, 5, 8 of every fixture episode (NMS leaves up to 3 per episode)."""
    return [make_p6_segment(ep, i) for ep in p6_episodes() for i in (0, 1, 4, 5, 8)]


def _h(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _ordered(docs: Sequence[SegmentDocument], salt: str) -> list[str]:
    return [d.segment_id for d in sorted(docs, key=lambda d: _h(salt + d.segment_id))]


def scripted_backend() -> FakeBackend:
    """bm25f, event_phrase and the similar-to-segment legs each return a hash permutation."""
    docs = corpus_docs()

    def leg(salt: str, n: int) -> list[ScoredId]:
        order = _ordered(docs, salt)[:n]
        return [ScoredId(segment_id=s, score=float(n - i)) for i, s in enumerate(order)]

    return make_backend(
        docs,
        script={
            "bm25f": leg("bm25f", 120),
            "event_phrase": leg("event", 60),
            "ann_text:example_text_to_text_emb": leg("ann_text", 100),
            "ann_motion_canonical:motion_to_canonical": leg("motion", 100),
            "param_only": leg("param", 80),
        },
    )


def text_plan(profile: RankingProfile = RankingProfile.scene_discovery) -> ParsedSearchPlan:
    return ParsedSearchPlan(
        lexical_query="pick the object",
        event_query=EventQuery(
            tokens=(PhysicsEventType.CONTACT_START, PhysicsEventType.GRASP_ACQUIRED), max_gap=2
        ),
        ranking_profile=profile,
    )


class HashReranker:
    """A model-like reranker: hash scores (order differs from RRF), features, records finalize."""

    def __init__(self) -> None:
        self.reranked: list[tuple[str, ...]] = []
        self.finalized: list[tuple[str, ...]] = []

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        self.reranked.append(tuple(c.segment_id for c in candidates))
        out = [
            RerankedCandidate(
                candidate_id=c.segment_id,
                score=int(_h(ctx.query_id + c.segment_id)[:8], 16) / 0xFFFFFFFF,
                features={"rrf_rank_score": c.rrf_score},
                model_version="hash-v1",
            )
            for c in candidates
        ]
        out.sort(key=lambda r: (-r.score, r.candidate_id))
        return out

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        self.finalized.append(tuple(displayed_ids))


def response_record(r: SearchResponse) -> dict[str, Any]:
    return {
        "query_id": r.query_id,
        "plan": r.plan.model_dump(mode="json"),
        "profile": str(r.ranking_profile),
        "candidates": [c.segment_id for c in r.candidates],
        "scores": [repr(s) for s in r.scores],
        "rank_pre_postprocess": sorted(r.rank_pre_postprocess.items()),
        "suppressed": [
            [s.segment_id, s.reason, s.by_segment_id, None if s.iou is None else repr(s.iou)]
            for s in r.suppressed
        ],
        "notes": list(r.notes),
        "n_fused": r.n_fused,
        "model_version": r.model_version,
        "legs": [[d.leg_id, d.status, d.n_hits] for d in r.legs],
    }


def _seed_id() -> str:
    return make_p6_segment(p6_episodes()[3], 4).segment_id


def golden_runs() -> list[dict[str, Any]]:
    """Default-path responses: text plan (RRF and MMR profiles, identity and hash rerankers),
    a search with an example id, and ``similar_to_segment``."""
    records: list[dict[str, Any]] = []

    def run(
        call: str, *, mmr_lambda: float | None = None, hashed: bool = False, top_k: int = 10
    ) -> None:
        backend = scripted_backend()
        profiles = profiles_with(mmr_lambda=mmr_lambda) if mmr_lambda is not None else None
        reranker = HashReranker() if hashed else None
        orch: SearchOrchestrator
        with make_orchestrator(backend, reranker=reranker, profiles=profiles) as orch:
            if call == "text":
                resp = orch.search(plan=text_plan(), top_k=top_k, query_id="q-text")
            elif call == "example":
                resp = orch.search(
                    plan=text_plan(), top_k=top_k, example_segment_id=_seed_id(), query_id="q-ex"
                )
            else:
                resp = orch.similar_to_segment(_seed_id(), top_k=top_k, query_id="q-sim")
        rec = response_record(resp)
        if reranker is not None:
            rec["finalized"] = [list(f) for f in reranker.finalized]
        records.append(rec)

    run("text")
    run("text", top_k=40)
    run("text", mmr_lambda=0.6, top_k=15)
    run("text", hashed=True, top_k=25)
    run("text", hashed=True, mmr_lambda=0.3, top_k=12)
    run("example", top_k=20)
    run("similar", top_k=20)
    run("similar", hashed=True, top_k=30)
    return records


def golden_digest() -> str:
    blob = json.dumps(golden_runs(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


_GOLDEN_SHA256 = "d0860f6a3b1e90efb61bd3e21895634ad91abca57c924ec054f1cbd49e79376e"
"""``golden_digest()`` computed with the pre-shaping ``orchestrator.py`` / ``postprocess.py``
(2026-12-05, before P6-C4 changed them)."""


class DisplayRankReranker(HashReranker):
    """Derives ``rank_displayed`` per reranked candidate the way an LTR logger would."""

    def __init__(self) -> None:
        super().__init__()
        self.rank_displayed: dict[str, int | None] = {}

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        super().finalize(ctx, displayed_ids)
        pos = {sid: i for i, sid in enumerate(displayed_ids, start=1)}
        self.rank_displayed = {sid: pos.get(sid) for sid in self.reranked[-1]}


def _episodes(r: SearchResponse) -> Counter[str]:
    return Counter(c.segment.episode_id for c in r.candidates)


def _run_text(
    shaping: ResultShaping | None,
    *,
    top_k: int = 30,
    mmr_lambda: float | None = None,
    example: str | None = None,
) -> tuple[SearchResponse, DisplayRankReranker]:
    reranker = DisplayRankReranker()
    profiles = profiles_with(mmr_lambda=mmr_lambda) if mmr_lambda is not None else None
    with make_orchestrator(scripted_backend(), reranker=reranker, profiles=profiles) as orch:
        resp = orch.search(
            plan=text_plan(),
            top_k=top_k,
            example_segment_id=example,
            query_id="q-shape",
            shaping=shaping,
        )
    return resp, reranker


def _run_similar(
    shaping: ResultShaping | None, *, top_k: int = 40
) -> tuple[SearchResponse, DisplayRankReranker]:
    reranker = DisplayRankReranker()
    with make_orchestrator(scripted_backend(), reranker=reranker) as orch:
        resp = orch.similar_to_segment(_seed_id(), top_k=top_k, query_id="q-sim", shaping=shaping)
    return resp, reranker


# --------------------------------------------------------------------------- defaults


def test_default_path_equals_the_pre_shaping_code() -> None:
    assert golden_digest() == _GOLDEN_SHA256


def test_default_shaping_object_equals_no_shaping() -> None:
    plain, _ = _run_text(None)
    default, _ = _run_text(ResultShaping())
    assert response_record(default) == response_record(plain)
    assert not any("shaping" in n for n in default.notes)


# --------------------------------------------------------------------------- cap


@pytest.mark.parametrize("mmr_lambda", [None, 0.4])
@pytest.mark.parametrize("cap", [1, 2])
def test_cap_holds_and_logging_is_unchanged(cap: int, mmr_lambda: float | None) -> None:
    plain, plain_rr = _run_text(None, mmr_lambda=mmr_lambda)
    shaped, shaped_rr = _run_text(ResultShaping(max_per_episode=cap), mmr_lambda=mmr_lambda)
    counts = _episodes(shaped)
    assert max(counts.values()) <= cap
    if cap == 1:
        assert len(counts) == len(shaped.candidates)
    assert max(_episodes(plain).values()) > cap  # the cap had work to do
    # every hydrated candidate reranked exactly as before: same input, same features, same rank
    assert shaped_rr.reranked == plain_rr.reranked
    assert shaped.rank_pre_postprocess == plain.rank_pre_postprocess
    assert shaped.context.plan == plain.context.plan
    assert shaped.model_version == plain.model_version == "hash-v1"
    # finalize gets exactly the displayed ids; shaped-out candidates have no displayed rank
    assert shaped_rr.finalized == [shaped.displayed_ids]
    capped = {s.segment_id for s in shaped.suppressed if s.reason == "episode_cap"}
    assert capped
    for sid in capped:
        assert shaped_rr.rank_displayed[sid] is None
    for pos, sid in enumerate(shaped.displayed_ids, start=1):
        assert shaped_rr.rank_displayed[sid] == pos
    assert f"result shaping: max_per_episode={cap}, exclude_same_episode=false" in shaped.notes


def test_cap_does_not_back_fill() -> None:
    shaped, _ = _run_text(ResultShaping(max_per_episode=1), top_k=1000)
    assert len(shaped.candidates) == len(_episodes(shaped))
    plain, _ = _run_text(None, top_k=1000)
    assert {c.segment.episode_id for c in shaped.candidates} == set(_episodes(plain))


def test_nms_still_applies_with_shaping() -> None:
    shaped, _ = _run_text(ResultShaping(max_per_episode=3), top_k=1000)
    assert any(s.reason == "nms_overlap" for s in shaped.suppressed)
    by_episode: dict[str, list[tuple[float, float]]] = {}
    for c in shaped.candidates:
        by_episode.setdefault(c.segment.episode_id, []).append(
            (c.segment.start_sec, c.segment.end_sec)
        )
    for spans in by_episode.values():
        for i, a in enumerate(spans):
            for b in spans[i + 1 :]:
                assert temporal_iou(*a, *b) <= 0.3


# --------------------------------------------------------------------------- exclusion


def test_similar_excludes_the_seed_episode() -> None:
    seed_episode = p6_episodes()[3].episode_id
    plain, _ = _run_similar(None, top_k=1000)  # every NMS survivor is displayed
    seed_survivors = {
        c.segment_id for c in plain.candidates if c.segment.episode_id == seed_episode
    }
    assert seed_survivors  # without the flag the seed episode's other segments show up
    assert _seed_id() not in plain.displayed_ids  # the seed itself never does
    shaped, rr = _run_similar(ResultShaping(exclude_same_episode=True), top_k=1000)
    assert seed_episode not in _episodes(shaped)
    hidden = {s.segment_id for s in shaped.suppressed if s.reason == "same_episode"}
    assert hidden == seed_survivors
    assert list(shaped.displayed_ids) == [i for i in plain.displayed_ids if i not in hidden]
    assert all(rr.rank_displayed[sid] is None for sid in hidden)
    assert shaped.rank_pre_postprocess == plain.rank_pre_postprocess


def test_example_search_excludes_the_example_episode_with_the_cap() -> None:
    seed_episode = p6_episodes()[3].episode_id
    plain, _ = _run_text(None, example=_seed_id())
    assert seed_episode in _episodes(plain)
    shaped, _ = _run_text(
        ResultShaping(max_per_episode=1, exclude_same_episode=True), example=_seed_id()
    )
    assert seed_episode not in _episodes(shaped)
    assert len(_episodes(shaped)) == len(shaped.candidates)


def test_exclusion_without_a_seed_is_a_noted_no_op() -> None:
    plain, _ = _run_text(None)
    shaped, _ = _run_text(ResultShaping(exclude_same_episode=True))
    assert shaped.displayed_ids == plain.displayed_ids
    assert shaped.suppressed == plain.suppressed
    assert "exclude_same_episode ignored: the query has no seed segment" in shaped.notes


# --------------------------------------------------------------------------- request fields


def _request(**fields: object) -> SearchRequest:
    return SearchRequest.model_validate(
        {"filters": [{"field": "params.task_success", "eq": True}], **fields}
    )


def test_request_shaping_precedence() -> None:
    preset = ResultShaping(max_per_episode=2, exclude_same_episode=True)
    assert request_shaping(_request()) == ResultShaping()
    assert request_shaping(_request(), preset) == preset  # nothing given: the fallback
    assert request_shaping(_request(max_per_episode=1), preset) == ResultShaping(
        max_per_episode=1, exclude_same_episode=True
    )
    assert request_shaping(_request(exclude_same_episode=False), preset) == ResultShaping(
        max_per_episode=2
    )
    # an explicit null is given: today's default for that field, over the fallback
    assert (
        request_shaping(_request(max_per_episode=None, exclude_same_episode=None), preset)
        == ResultShaping()
    )


def test_search_request_applies_the_request_shaping() -> None:
    def run(request: SearchRequest) -> SearchResponse:
        with make_orchestrator(scripted_backend()) as orch:
            return orch.search_request(request)

    plain = run(_request(top_k=50))
    assert max(_episodes(plain).values()) > 1
    shaped = run(_request(top_k=50, max_per_episode=1))
    assert len(_episodes(shaped)) == len(shaped.candidates)
    assert shaped.rank_pre_postprocess == plain.rank_pre_postprocess
    # not given = today's behaviour
    assert run(_request(top_k=50)).displayed_ids == plain.displayed_ids
