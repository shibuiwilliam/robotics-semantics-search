"""Query by example with the REAL ``make_dtw_attach`` on small Zarr episodes.

The example's own segment is queried with its own 50 Hz slice, so its exact Subsequence DTW
distance is ~0; same-episode neighbours whose padded window contains the slice tie at 0 and share
the matched interval. A DTW-aware reranker (the role of the L5 ranker) ranks the example first and
matched-interval NMS keeps only it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from robosearch.schemas import CandidatePayload, RankingProfile, SegmentDocument
from robosearch.search.dtw_reranker import make_dtw_attach
from robosearch.search.orchestrator import ExampleQuery
from robosearch.search.ranker import QueryContext, RerankedCandidate
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.search.test_dtw_attach import PATTERN_AT, T_OFFSET, write
from tests.unit.search.test_orchestrator_support import hits, make_backend, make_orchestrator

pytestmark = pytest.mark.unit


class DistanceReranker:
    """Score = -DTW distance (a candidate without a match scores far below any match)."""

    def rerank(
        self, ctx: QueryContext, candidates: Sequence[CandidatePayload]
    ) -> list[RerankedCandidate]:
        scored = [
            RerankedCandidate(
                c.segment_id, -(c.ts_match.distance if c.ts_match is not None else 1000.0)
            )
            for c in candidates
        ]
        return sorted(scored, key=lambda r: (-r.score, r.candidate_id))

    def finalize(self, ctx: QueryContext, displayed_ids: Sequence[str]) -> None:
        return None


def _segment(n: int, ep: int, uri: str, start: float) -> SegmentDocument:
    return make_doc(
        n,
        episode=ep,
        start_sec=start,
        overrides={"uris.zarr_uri": uri, "segment_id": f"{episode_id_of(ep)}:sliding_2s:{n:04d}"},
    )


def test_the_example_matches_itself_exactly_and_ranks_first_with_real_dtw(tmp_path: Path) -> None:
    planted = write(tmp_path, 1, plant=PATTERN_AT, seed=1)
    plain = write(tmp_path, 2, plant=None, seed=2)
    start = T_OFFSET + 4.0  # the pattern spans label times [4.25, 6.25)
    own = _segment(10, 1, planted, start)
    after = _segment(11, 1, planted, start + 0.5)  # sorts AFTER the example
    before = _segment(1, 1, planted, start - 0.5)  # sorts BEFORE the example
    far = _segment(12, 1, planted, T_OFFSET)
    other_episode = _segment(20, 2, plain, start)
    docs = [own, after, before, far, other_episode]
    order = [d.segment_id for d in (before, after, far, other_episode, own)]
    backend = make_backend(docs, script={"ann_text:example_text_to_text_emb": hits(*order)})
    attach = make_dtw_attach(workers=2)
    with make_orchestrator(backend, dtw=attach, reranker=DistanceReranker()) as o:  # type: ignore[arg-type]
        response = o.search_by_example(ExampleQuery(segment_id=own.segment_id))

    assert response.ranking_profile is RankingProfile.sensor_anomaly_debug
    top = response.candidates[0]
    assert top.segment_id == own.segment_id
    assert top.ts_match is not None and top.ts_match.distance == pytest.approx(0.0, abs=1e-6)
    assert top.ts_match.match_start_sec == pytest.approx(start, abs=1e-6)
    assert top.ts_match.match_end_sec == pytest.approx(start + 2.0, abs=1e-6)
    # the +-0.5 s neighbours reach distance 0 as well (their padded window holds the slice) and
    # carry the very same matched interval ...
    # ... so matched-interval NMS keeps only the example, whatever the segment_id order
    suppressed = {s.segment_id: s for s in response.suppressed}
    assert suppressed[before.segment_id].by_segment_id == own.segment_id
    assert suppressed[after.segment_id].by_segment_id == own.segment_id
    assert attach.last_report.n_read_failed == 0 and not attach.last_report.query_rejected


def test_include_example_false_hides_it_and_a_neighbour_takes_the_match(tmp_path: Path) -> None:
    planted = write(tmp_path, 1, plant=PATTERN_AT, seed=1)
    start = T_OFFSET + 4.0
    own = _segment(10, 1, planted, start)
    after = _segment(11, 1, planted, start + 0.5)
    backend = make_backend(
        [own, after],
        script={"ann_text:example_text_to_text_emb": hits(own.segment_id, after.segment_id)},
    )
    with make_orchestrator(
        backend,
        dtw=make_dtw_attach(workers=2),
        reranker=DistanceReranker(),  # type: ignore[arg-type]
    ) as o:
        response = o.search_by_example(
            ExampleQuery(segment_id=own.segment_id, include_example=False)
        )
    assert response.displayed_ids == (after.segment_id,)
    match = response.candidates[0].ts_match
    assert match is not None and match.distance == pytest.approx(0.0, abs=1e-6)
