"""Pure metrics of the G3 harness (ADR-0009 D2 / D3), including the ADR's worked NDCG example."""

from __future__ import annotations

import math

import pytest

from robosearch.ltr._eval.metrics import (
    dcg,
    episode_recall,
    feasible_ideal_grades,
    macro_mean,
    ndcg_from_lists,
    pool_has_relevant,
    reciprocal_rank,
    rrf_positions,
    stable_order,
)

from .test_eval_support import ep, episode_nms_display, plain_display, sid

pytestmark = pytest.mark.unit

TOL = 1e-9


def test_adr_worked_example_ndcg_at_10() -> None:
    """ADR-0009 "Worked examples": 16.1254 / 33.8567 = 0.4763."""
    displayed = [3, 0, 4, 2, 0, 0, 1, 0, 0, 0]
    ideal = [4, 4, 3, 3, 2, 2, 1, 1, 0, 0]
    res = ndcg_from_lists(displayed, ideal, 10, TOL)
    assert res.dcg == pytest.approx(16.1254, abs=1e-4)
    assert res.idcg == pytest.approx(33.8567, abs=1e-4)
    assert res.value == pytest.approx(0.4763, abs=1e-4)
    assert not res.clipped
    # the hand terms of the ADR: 7 + 15*0.5 + 3*0.4307 + 1*0.3333
    assert res.dcg == pytest.approx(7 + 15 * 0.5 + 3 * 0.43067655807 + 1 / 3, abs=1e-9)


def test_dcg_formula_and_cut() -> None:
    assert dcg([3], 10) == pytest.approx(7.0)  # (2^3 - 1) / log2(2)
    assert dcg([0, 1], 10) == pytest.approx(1 / math.log2(3))
    assert dcg([4, 4, 4], 1) == pytest.approx(15.0)  # only the first rank counts
    assert dcg([], 10) == 0.0
    with pytest.raises(ValueError):
        dcg([1], 0)


def test_ndcg_skips_when_the_ideal_has_no_gain_and_is_never_zero_by_default() -> None:
    res = ndcg_from_lists([0, 0], [0, 0], 10, TOL)
    assert res.value is None  # skipped, not 0 and not 1
    assert ndcg_from_lists([], [], 10, TOL).value is None


def test_single_candidate_with_a_gain_scores_one() -> None:
    assert ndcg_from_lists([2], [2], 10, TOL).value == pytest.approx(1.0)


def test_ndcg_above_one_is_clipped_and_flagged() -> None:
    res = ndcg_from_lists([4, 4], [4, 0], 10, TOL)  # the greedy ideal is not optimal
    assert res.value == 1.0 and res.clipped
    # float noise below the tolerance is not counted
    again = ndcg_from_lists([2, 1], [2, 1], 10, TOL)
    assert again.value == pytest.approx(1.0) and not again.clipped


def test_relevance_threshold_three_not_two() -> None:
    grades = [2, 2, 3]
    assert reciprocal_rank(grades, 3) == pytest.approx(1 / 3)  # the ADR's grade >= 3
    assert reciprocal_rank(grades, 2) == 1.0  # what a threshold of 2 would say
    assert reciprocal_rank([0, 1, 2], 3) == 0.0
    assert reciprocal_rank([], 3) == 0.0


def test_mrr_skip_rule_reads_the_pool_only() -> None:
    assert pool_has_relevant([0, 2, 2], 3) is False
    assert pool_has_relevant([0, 3], 3) is True
    assert pool_has_relevant([], 3) is False


def test_episode_recall_counts_episodes_and_caps_the_denominator() -> None:
    grade_of = {sid(1): 4, sid(2, 1): 3, sid(3): 2, sid(9): 4}
    relevant = frozenset({ep(1), ep(2), ep(7)})  # episode 7 is never displayed
    shown = [sid(1), sid(3), sid(2, 1), sid(9)]
    # episode 1 and 2 are found, 9 is not in R_q, episode 3 has grade 2 only
    assert episode_recall(shown, grade_of, relevant, 3, 50, 50) == pytest.approx(2 / 3)
    # two relevant segments of one episode count once
    both = {sid(1): 4, sid(1, 1): 4}
    assert episode_recall([sid(1), sid(1, 1)], both, frozenset({ep(1), ep(2)}), 3, 50, 50) == 0.5
    assert episode_recall(shown, grade_of, frozenset(), 3, 50, 50) is None  # skipped


def test_episode_recall_denominator_is_capped_at_fifty() -> None:
    eps = [ep(i) for i in range(1, 81)]
    grade_of = {sid(i): 4 for i in range(1, 81)}
    shown = [sid(i) for i in range(1, 51)]
    assert episode_recall(shown, grade_of, frozenset(eps), 3, 50, 50) == 1.0  # 50 / min(50, 80)
    assert episode_recall(shown[:25], grade_of, frozenset(eps), 3, 50, 50) == 0.5


def test_episode_recall_only_looks_at_the_first_k() -> None:
    grade_of = {sid(1): 4, sid(2): 4}
    assert episode_recall([sid(1), sid(2)], grade_of, frozenset({ep(1), ep(2)}), 3, 1, 50) == 0.5


def test_stable_order_breaks_ties_by_rrf_position_then_id() -> None:
    ids = [sid(3), sid(1), sid(2)]
    pos = rrf_positions(ids)
    scores = {sid(1): 0.5, sid(2): 0.5, sid(3): 0.5}
    assert stable_order(ids, scores, pos) == [sid(3), sid(1), sid(2)]
    scores = {sid(1): 0.1, sid(2): 0.9, sid(3): 0.5}
    assert stable_order(ids, scores, pos) == [sid(2), sid(3), sid(1)]
    # equal score AND equal position cannot happen; the id is the last resort
    assert stable_order([sid(2), sid(1)], {sid(1): 1.0, sid(2): 1.0}, {sid(1): 1, sid(2): 1}) == [
        sid(1),
        sid(2),
    ]


def test_feasible_ideal_applies_nms_so_duplicates_do_not_inflate_it() -> None:
    # two perfect segments of episode 1 (the NMS stand-in keeps one) and one of episode 2
    pool = [sid(1, 0), sid(1, 1), sid(2, 0), sid(3, 0)]
    grades = {sid(1, 0): 4, sid(1, 1): 4, sid(2, 0): 3, sid(3, 0): 1}
    pos = rrf_positions(pool)
    plain = feasible_ideal_grades(pool, grades, pos, plain_display, 10)
    nms = feasible_ideal_grades(pool, grades, pos, episode_nms_display, 10)
    assert plain == [4, 4, 3, 1]
    assert nms == [4, 3, 1]  # the duplicate is not in the feasible ideal
    # a ranker that displays the NMS-surviving best list reaches exactly 1.0, never more
    assert ndcg_from_lists([4, 3, 1], nms, 10, TOL).value == pytest.approx(1.0)


def test_feasible_ideal_ties_by_rrf_position() -> None:
    pool = [sid(5), sid(4), sid(3)]
    grades = {sid(5): 2, sid(4): 2, sid(3): 2}
    order = feasible_ideal_grades(pool, grades, rrf_positions(pool), plain_display, 2)
    assert order == [2, 2]


def test_macro_mean_skips_undefined_and_is_none_when_nothing_is_defined() -> None:
    assert macro_mean({"a": 1.0, "b": None, "c": 0.0}) == pytest.approx(0.5)
    assert macro_mean({"a": None}) is None
    assert macro_mean({}) is None
    assert macro_mean({"a": 1.0, "b": 0.0}, ["a"]) == 1.0


def test_all_zero_queries_are_skipped_for_every_ranker_identically() -> None:
    pool = [sid(1), sid(2)]
    grades = {sid(1): 0, sid(2): 0}
    ideal = feasible_ideal_grades(pool, grades, rrf_positions(pool), plain_display, 10)
    a = ndcg_from_lists([0, 0], ideal, 10, TOL)
    b = ndcg_from_lists([0, 0][::-1], ideal, 10, TOL)
    assert a.value is None and b.value is None
