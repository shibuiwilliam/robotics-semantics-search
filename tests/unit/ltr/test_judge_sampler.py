"""Strata sampler: determinism, strata counts, hard negatives via a caller predicate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pytest

from robosearch.ltr._labels.judge import StrataConfig, sample_pairs

N = 100


def _ranking(query: str, n: int = N) -> list[tuple[str, float]]:
    # scores strictly decreasing with the index; ids carry the query so queries do not overlap
    return [(f"{query}-s{i:03d}", 1.0 - i / (n + 1)) for i in range(n)]


def _rankings(*queries: str) -> dict[str, list[tuple[str, float]]]:
    return {q: _ranking(q) for q in queries}


def _other_family(_query_id: str, segment_id: str) -> bool:
    return int(segment_id[-3:]) % 2 == 1  # odd index = different scenario family


CFG = StrataConfig(top=5, mid=4, hard_negative=3)


def test_strata_counts_and_membership() -> None:
    plan = sample_pairs(_rankings("q1"), CFG, seed=7, is_hard_negative=_other_family)
    by: dict[str, list[int]] = {"top": [], "mid": [], "hard_negative": []}
    for p in plan.pairs:
        by[p.stratum].append(p.rank)
    assert plan.counts() == {"top": 5, "mid": 4, "hard_negative": 3}
    assert sorted(by["top"]) == [1, 2, 3, 4, 5]
    # hard negatives: highest-ranked different-family candidates outside top: ranks 6, 8, 10
    assert sorted(by["hard_negative"]) == [6, 8, 10]
    assert all(
        _other_family("q1", p.segment_id) for p in plan.pairs if p.stratum == "hard_negative"
    )
    # mid band [25 %, 75 %) of 100 ranks
    assert all(25 < r <= 75 for r in by["mid"])
    ids = [p.segment_id for p in plan.pairs]
    assert len(ids) == len(set(ids)), "a candidate belongs to exactly one stratum"
    assert plan.shortfalls == {}


def test_determinism_and_seed_sensitivity() -> None:
    rk = _rankings("q1", "q2", "q3")
    a = sample_pairs(rk, CFG, seed=11, is_hard_negative=_other_family)
    b = sample_pairs(rk, CFG, seed=11, is_hard_negative=_other_family)
    c = sample_pairs(rk, CFG, seed=12, is_hard_negative=_other_family)
    assert a == b
    assert [p.segment_id for p in a.pairs if p.stratum == "mid"] != [
        p.segment_id for p in c.pairs if p.stratum == "mid"
    ]
    # top and hard negatives do not depend on the seed
    assert [p for p in a.pairs if p.stratum != "mid"] == [p for p in c.pairs if p.stratum != "mid"]


def test_query_order_and_other_queries_do_not_change_a_query_plan() -> None:
    fwd = sample_pairs(_rankings("q1", "q2"), CFG, seed=3, is_hard_negative=_other_family)
    rev_rk = _rankings("q2", "q1")
    rev = sample_pairs(rev_rk, CFG, seed=3, is_hard_negative=_other_family)
    alone = sample_pairs(_rankings("q2"), CFG, seed=3, is_hard_negative=_other_family)
    assert fwd == rev
    assert [p for p in fwd.pairs if p.query_id == "q2"] == list(alone.pairs)


def test_input_order_of_candidates_is_irrelevant() -> None:
    ranked = _ranking("q1")
    shuffled = list(reversed(ranked))
    a = sample_pairs({"q1": ranked}, CFG, seed=1, is_hard_negative=_other_family)
    b = sample_pairs({"q1": shuffled}, CFG, seed=1, is_hard_negative=_other_family)
    assert a == b


def test_shortfall_reported_when_candidates_run_out() -> None:
    rk: Mapping[str, Sequence[tuple[str, float]]] = {"q1": _ranking("q1", n=8)}
    plan = sample_pairs(rk, CFG, seed=0, is_hard_negative=lambda _q, _s: False)
    assert plan.counts()["top"] == 5
    assert plan.counts()["hard_negative"] == 0
    assert plan.shortfalls[("q1", "hard_negative")] == 3
    assert ("q1", "top") not in plan.shortfalls


def test_hard_negative_predicate_required_when_requested() -> None:
    with pytest.raises(ValueError, match="is_hard_negative"):
        sample_pairs(_rankings("q1"), CFG, seed=0)
    ok = sample_pairs(_rankings("q1"), StrataConfig(top=2, mid=1, hard_negative=0), seed=0)
    assert ok.counts()["hard_negative"] == 0


def test_bad_scores_and_duplicates_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        sample_pairs(
            {"q": [("a", float("nan")), ("b", 0.1)]},
            StrataConfig(top=1, mid=0, hard_negative=0),
            seed=0,
        )
    with pytest.raises(ValueError, match="duplicate"):
        sample_pairs(
            {"q": [("a", 0.5), ("a", 0.1)]},
            StrataConfig(top=1, mid=0, hard_negative=0),
            seed=0,
        )


def test_pairs_are_sorted_by_query_stratum_rank() -> None:
    plan = sample_pairs(_rankings("q2", "q1"), CFG, seed=5, is_hard_negative=_other_family)
    order = {"top": 0, "mid": 1, "hard_negative": 2}
    keys = [(p.query_id, order[p.stratum], p.rank) for p in plan.pairs]
    assert keys == sorted(keys)
