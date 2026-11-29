"""RRF (``search/_orchestrator/fusion.py``) against hand-computed cases (constant 60)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from robosearch.schemas import ScoredId
from robosearch.search._orchestrator.fusion import FusedHit, rrf_fuse
from tests.unit.search.test_orchestrator_support import hits

R = 60.0


def _scores(fused: list[FusedHit]) -> dict[str, float]:
    return {h.segment_id: h.rrf_score for h in fused}


def test_two_legs_hand_computed() -> None:
    # L1 = a b c ; L2 = b d
    #   a = 1/61            = 0.016393443
    #   b = 1/62 + 1/61     = 0.032522475   (two legs)
    #   c = 1/63            = 0.015873016
    #   d = 1/62            = 0.016129032   (rank 2 of L2, one leg only)
    fused = rrf_fuse({"bm25f": hits("a", "b", "c"), "event_phrase": hits("b", "d")}, top_n=10)
    assert [h.segment_id for h in fused] == ["b", "a", "d", "c"]
    s = _scores(fused)
    assert s["a"] == pytest.approx(1 / 61, abs=1e-12)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-12)
    assert s["b"] == pytest.approx(0.032522475, abs=5e-10)
    assert s["c"] == pytest.approx(1 / 63, abs=1e-12)
    assert s["d"] == pytest.approx(1 / 62, abs=1e-12)
    by_id = {h.segment_id: h for h in fused}
    assert dict(by_id["b"].ranks) == {"bm25f": 2, "event_phrase": 1}
    assert dict(by_id["d"].ranks) == {"event_phrase": 2}  # one leg only: no phantom ranks
    assert dict(by_id["b"].scores) == {"bm25f": pytest.approx(0.99), "event_phrase": 1.0}


def test_exact_ties_break_by_segment_id() -> None:
    # x: ranks (1, 2), y: ranks (2, 1) -> 1/61 + 1/62 for both: an exact tie (fsum) -> id order
    fused = rrf_fuse(
        {"bm25f": hits("y", "x"), "ann_text:text_to_text_emb": hits("x", "y")}, top_n=5
    )
    assert _scores(fused)["x"] == _scores(fused)["y"]
    assert [h.segment_id for h in fused] == ["x", "y"]
    reversed_ids = rrf_fuse(
        {"bm25f": hits("x", "y"), "ann_text:text_to_text_emb": hits("y", "x")}, top_n=5
    )
    assert [h.segment_id for h in reversed_ids] == ["x", "y"]


def test_three_leg_ties_are_independent_of_leg_order() -> None:
    # fsum makes equal multisets of terms equal regardless of the order they were added in
    legs_a = {
        "bm25f": hits("p", "q", "r"),
        "event_phrase": hits("q", "r", "p"),
        "param_only": hits("r", "p", "q"),
    }
    legs_b = dict(reversed(list(legs_a.items())))
    fa, fb = rrf_fuse(legs_a, top_n=9), rrf_fuse(legs_b, top_n=9)
    assert [(h.segment_id, h.rrf_score) for h in fa] == [(h.segment_id, h.rrf_score) for h in fb]
    # every doc has ranks {1, 2, 3} across the three legs: all tied -> id order
    assert [h.segment_id for h in fa] == ["p", "q", "r"]
    assert fa[0].rrf_score == pytest.approx(1 / 61 + 1 / 62 + 1 / 63, abs=1e-15)


def test_equal_leg_scores_share_the_best_rank_competition_ranking() -> None:
    # scores 5, 3, 3, 1 -> competition ranks 1, 2, 2, 4 (NOT 1, 2, 3, 4):
    #   a = 1/61, b = c = 1/62, d = 1/64 ; the id order of b and c must not matter
    for tied in (("b", "c"), ("c", "b")):
        leg = [
            ScoredId(segment_id="a", score=5.0),
            ScoredId(segment_id=tied[0], score=3.0),
            ScoredId(segment_id=tied[1], score=3.0),
            ScoredId(segment_id="d", score=1.0),
        ]
        fused = rrf_fuse({"bm25f": leg}, top_n=10)
        by_id = {h.segment_id: h for h in fused}
        assert {k: h.ranks["bm25f"] for k, h in by_id.items()} == {"a": 1, "b": 2, "c": 2, "d": 4}
        s = _scores(fused)
        assert s["b"] == s["c"] == pytest.approx(1 / 62, abs=1e-15)
        assert s["d"] == pytest.approx(1 / 64, abs=1e-15)
        assert [h.segment_id for h in fused] == ["a", "b", "c", "d"]


def test_tie_group_does_not_let_the_id_order_decide_the_fused_order() -> None:
    # bm25f: x 2.0 | y = z 1.0 (tie: both rank 2) ; ann_text: nine fillers, then z (rank 10), y (11)
    #   competition: y = 1/62 + 1/71 = 0.030214 < z = 1/62 + 1/70 = 0.030415
    #   position ranks would give y = 0.030214 (id order puts y first in bm25f: rank 2) and
    #   z = 1/63 + 1/70 = 0.030159, i.e. y > z: the ULID order would decide the fused order.
    fillers = [ScoredId(segment_id=f"f{i}", score=10.0 - i) for i in range(9)]
    legs = {
        "bm25f": [
            ScoredId(segment_id="x", score=2.0),
            ScoredId(segment_id="y", score=1.0),
            ScoredId(segment_id="z", score=1.0),
        ],
        "ann_text:text_to_text_emb": [
            *fillers,
            ScoredId(segment_id="z", score=0.9),
            ScoredId(segment_id="y", score=0.5),
        ],
    }
    fused = rrf_fuse(legs, top_n=100)
    s = _scores(fused)
    assert s["y"] == pytest.approx(1 / 62 + 1 / 71, abs=1e-15)
    assert s["z"] == pytest.approx(1 / 62 + 1 / 70, abs=1e-15)
    order = [h.segment_id for h in fused]
    assert order.index("z") < order.index("y")


def test_all_equal_scores_share_rank_one() -> None:
    # a filter-only param_only leg: every document scores 0.0 -> all rank 1, fused tie -> id order
    leg = [ScoredId(segment_id=sid, score=0.0) for sid in ("c", "a", "b")]
    fused = rrf_fuse({"param_only": leg}, top_n=10)
    assert [h.segment_id for h in fused] == ["a", "b", "c"]
    assert all(h.ranks["param_only"] == 1 for h in fused)
    assert all(h.rrf_score == pytest.approx(1 / 61, abs=1e-15) for h in fused)


def test_a_repeated_document_does_not_open_a_phantom_tie_group() -> None:
    # "a" appears twice with the same score: one document, so "b" is rank 2 (not 3)
    leg = [
        ScoredId(segment_id="a", score=1.0),
        ScoredId(segment_id="a", score=1.0),
        ScoredId(segment_id="b", score=0.5),
    ]
    fused = rrf_fuse({"bm25f": leg}, top_n=10)
    assert {h.segment_id: h.ranks["bm25f"] for h in fused} == {"a": 1, "b": 2}


def test_top_n_truncates_after_sorting() -> None:
    legs = {"bm25f": hits("a", "b", "c"), "event_phrase": hits("b", "d")}
    assert [h.segment_id for h in rrf_fuse(legs, top_n=2)] == ["b", "a"]
    assert [h.segment_id for h in rrf_fuse(legs, top_n=1)] == ["b"]
    assert rrf_fuse(legs, top_n=0) == []
    assert len(rrf_fuse(legs, top_n=100)) == 4


def test_doc_in_one_leg_only_scores_only_that_leg() -> None:
    fused = rrf_fuse({"bm25f": hits("only")}, top_n=3)
    assert len(fused) == 1 and fused[0].rrf_score == pytest.approx(1 / 61)


def test_rank_is_position_after_contract_ordering_and_duplicates_collapse() -> None:
    # an unsorted leg ranks by (score desc, id asc); a repeated id keeps its best position
    unsorted = [
        ScoredId(segment_id="low", score=0.1),
        ScoredId(segment_id="top", score=0.9),
        ScoredId(segment_id="low", score=0.05),
        ScoredId(segment_id="mid", score=0.5),
    ]
    fused = rrf_fuse({"ann_text:text_to_text_emb": unsorted}, top_n=10)
    assert [h.segment_id for h in fused] == ["top", "mid", "low"]
    assert [h.ranks["ann_text:text_to_text_emb"] for h in fused] == [1, 2, 3]


def test_channel_weights_scale_every_leg_of_the_channel() -> None:
    legs = {
        "ann_text:text_to_text_emb": hits("a"),
        "ann_text:example_text_to_text_emb": hits("b"),
        "bm25f": hits("c"),
    }
    fused = rrf_fuse(legs, top_n=5, weights={"ann_text": 3.0})
    s = _scores(fused)
    assert s["a"] == pytest.approx(3 / 61) and s["b"] == pytest.approx(3 / 61)
    assert s["c"] == pytest.approx(1 / 61)
    assert [h.segment_id for h in fused] == ["a", "b", "c"]


def test_components_and_raw_scores_are_kept_per_leg() -> None:
    comps = {"task": 1.5, "events": 0.0, "caption": 2.0, "entities": 0.25}
    legs = {
        "bm25f": [ScoredId(segment_id="a", score=4.0, components=comps)],
        "ann_text:text_to_text_emb": [ScoredId(segment_id="a", score=0.8)],
    }
    (hit,) = rrf_fuse(legs, top_n=3)
    assert dict(hit.components) == {"bm25f": comps}  # no empty entry for the ANN leg
    assert dict(hit.scores) == {"bm25f": 4.0, "ann_text:text_to_text_emb": 0.8}


def test_constant_changes_the_score_not_the_order_semantics() -> None:
    fused = rrf_fuse({"bm25f": hits("a", "b")}, constant=10.0, top_n=5)
    assert _scores(fused) == {"a": pytest.approx(1 / 11), "b": pytest.approx(1 / 12)}


def test_payload_fixture_rrf_scores_are_reproduced() -> None:
    """tests/fixtures/payloads.json documents ``rrf_score = sum(1 / (60 + rank))``."""
    path = Path(__file__).resolve().parents[2] / "fixtures" / "payloads.json"
    payloads = json.loads(path.read_text(encoding="utf-8"))
    for item in payloads:
        ranks: dict[str, int] = item["channel_ranks"]
        legs: dict[str, list[ScoredId]] = {}
        for leg, rank in ranks.items():
            filler = [ScoredId(segment_id=f"~f{i}", score=100.0 - i) for i in range(rank - 1)]
            legs[leg] = [*filler, ScoredId(segment_id="target", score=0.0)]
        target = next(h for h in rrf_fuse(legs, top_n=10_000) if h.segment_id == "target")
        assert dict(target.ranks) == ranks
        assert math.isclose(target.rrf_score, item["rrf_score"], abs_tol=5e-7)


@pytest.mark.parametrize("constant", [0.0, -1.0, math.nan, math.inf])
def test_invalid_constant_is_rejected(constant: float) -> None:
    with pytest.raises(ValueError, match="constant"):
        rrf_fuse({"bm25f": hits("a")}, constant=constant, top_n=1)


def test_invalid_weight_and_top_n_are_rejected() -> None:
    with pytest.raises(ValueError, match="weight"):
        rrf_fuse({"bm25f": hits("a")}, top_n=1, weights={"bm25f": 0.0})
    with pytest.raises(ValueError, match="top_n"):
        rrf_fuse({"bm25f": hits("a")}, top_n=-1)


def test_unknown_leg_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="leg id"):
        rrf_fuse({"ann_text": hits("a")}, top_n=1)  # ANN legs need ':<key>'


def test_empty_input() -> None:
    assert rrf_fuse({}, top_n=5) == []
    assert rrf_fuse({"bm25f": []}, top_n=5) == []
