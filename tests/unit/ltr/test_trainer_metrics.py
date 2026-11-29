"""Ranking metrics against hand-computed values (ties, all-zero queries, single candidates)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from robosearch.ltr.trainer import (
    baseline_scores,
    evaluate_baseline,
    evaluate_scores,
    format_comparison,
    mrr,
    ndcg_at_k,
    ndcg_query,
    rank_order,
    recall_at_k,
)
from tests.unit.ltr.test_trainer_support import make_config, make_training_set

Y = [3, 2, 0, 1]
S = [0.1, 0.9, 0.5, 0.3]  # ranking: idx1 (2), idx2 (0), idx3 (1), idx0 (3)


def test_ndcg_exponential_hand_computed() -> None:
    dcg = 3 / 1 + 0 / math.log2(3) + 1 / 2 + 7 / math.log2(5)
    ideal = 7 / 1 + 3 / math.log2(3) + 1 / 2 + 0
    assert ndcg_query(Y, S, 4) == pytest.approx(dcg / ideal, abs=1e-12)
    assert ndcg_query(Y, S, 4) == pytest.approx(0.6935890634491111, abs=1e-12)


def test_ndcg_cutoff_is_k_not_k_plus_one() -> None:
    # NDCG@2: DCG = 3/1 + 0/log2(3) = 3; ideal = 7 + 3/log2(3)
    assert ndcg_query(Y, S, 2) == pytest.approx(0.3373519727104165, abs=1e-12)
    assert ndcg_query(Y, S, 1) == pytest.approx(3 / 7, abs=1e-12)


def test_ndcg_linear_gain() -> None:
    assert ndcg_query(Y, S, 4, "linear") == pytest.approx(0.7963337995444919, abs=1e-12)


def test_ndcg_perfect_and_worst_order() -> None:
    assert ndcg_query(Y, [4, 3, 1, 2], 4) == pytest.approx(1.0)  # best-first by grade
    assert ndcg_query([0, 0, 3], [3, 2, 1], 3) == pytest.approx((7 / 2) / 7)  # relevant last


def test_ndcg_k_larger_than_pool_truncates() -> None:
    assert ndcg_query([1, 0], [0.0, 1.0], 10) == pytest.approx(1 / math.log2(3), abs=1e-12)


def test_ties_keep_candidate_order() -> None:
    assert rank_order([1.0, 1.0, 1.0]).tolist() == [0, 1, 2]
    assert rank_order([1.0, 2.0, 2.0, 0.0]).tolist() == [1, 2, 0, 3]
    # all scores equal: the earlier candidate wins the tie
    assert ndcg_query([3, 0, 0], [1, 1, 1], 3) == pytest.approx(1.0)
    assert ndcg_query([0, 0, 3], [1, 1, 1], 3) == pytest.approx(0.5)  # 7/log2(4) over 7
    assert mrr({"q": [0, 2, 2]}, {"q": [1, 1, 1]}, 2) == pytest.approx(0.5)
    assert recall_at_k({"q": [0, 2, 2]}, {"q": [1, 1, 1]}, 1, 2) == 0.0
    assert recall_at_k({"q": [0, 2, 2]}, {"q": [1, 1, 1]}, 2, 2) == pytest.approx(0.5)


def test_all_zero_query_is_skipped_not_counted() -> None:
    assert ndcg_query([0, 0, 0], [3, 2, 1], 3) is None
    y = {"a": [0, 0, 0], "b": [0, 1]}
    s = {"a": [1.0, 2.0, 3.0], "b": [0.0, 1.0]}
    assert ndcg_at_k(y, s, 5) == pytest.approx(ndcg_query([0, 1], [0.0, 1.0], 5))  # a skipped
    assert ndcg_at_k({"a": [0, 0, 0]}, {"a": [1.0, 2.0, 3.0]}, 5) == 0.0  # nothing left
    assert ndcg_at_k({}, {}, 5) == 0.0


def test_single_candidate_queries() -> None:
    assert ndcg_query([3], [0.2], 10) == pytest.approx(1.0)
    assert ndcg_query([0], [0.2], 10) is None
    assert mrr({"q": [3]}, {"q": [0.0]}, 2) == 1.0
    assert mrr({"q": [1]}, {"q": [0.0]}, 2) == 0.0  # no relevant at the threshold: skipped
    assert recall_at_k({"q": [3]}, {"q": [0.0]}, 1, 2) == 1.0


def test_mrr_hand_computed_and_skips_queries_without_relevant() -> None:
    y = {"q1": [0, 2, 3], "q2": [2, 0], "q3": [1, 0]}
    s = {"q1": [0.9, 0.1, 0.5], "q2": [1.0, 0.0], "q3": [1.0, 0.0]}
    # q1: order idx0, idx2 (grade 3 >= 2) -> rank 2 -> 0.5; q2 -> 1; q3 has none: skipped
    assert mrr(y, s, 2) == pytest.approx(0.75)
    assert mrr(y, s, 1) == pytest.approx((0.5 + 1.0 + 1.0) / 3)  # q3: grade 1 at rank 1


def test_recall_hand_computed() -> None:
    y = {"q1": [0, 2, 3], "q2": [2, 0]}
    s = {"q1": [0.9, 0.1, 0.5], "q2": [1.0, 0.0]}
    # q1 relevant {1, 2}: top2 = idx0, idx2 -> 1/2; q2 relevant {0}: found -> 1
    assert recall_at_k(y, s, 2, 2) == pytest.approx(0.75)
    assert recall_at_k(y, s, 1, 2) == pytest.approx(0.5)  # q1: top1 idx0 not relevant -> 0
    assert recall_at_k(y, s, 3, 2) == pytest.approx(1.0)


def test_recall_denominator_is_all_relevant_not_min_k() -> None:
    # 3 relevant candidates, k = 2 and both top-2 are relevant: 2/3, not 2/2
    y, s = {"q": [2, 2, 2, 0]}, {"q": [4.0, 3.0, 2.0, 1.0]}
    assert recall_at_k(y, s, 2, 2) == pytest.approx(2 / 3)
    assert recall_at_k(y, s, 3, 2) == pytest.approx(1.0)


def test_metric_input_validation() -> None:
    with pytest.raises(ValueError, match="NaN"):
        ndcg_query([1, 0], [float("nan"), 0.0], 2)
    with pytest.raises(ValueError, match="shape"):
        ndcg_query([1, 0], [0.0], 2)
    with pytest.raises(ValueError, match=">= 1"):
        ndcg_query([1, 0], [0.0, 1.0], 0)
    with pytest.raises(ValueError, match="same query ids"):
        ndcg_at_k({"a": [1]}, {"b": [1.0]}, 3)
    with pytest.raises(ValueError, match="unknown gain"):
        ndcg_query([1], [1.0], 1, "log")  # pyright: ignore[reportArgumentType]


def test_evaluate_scores_and_rrf_baseline_on_a_training_set() -> None:
    ts = make_training_set(seed=1, queries={"train": 5, "val": 4, "test": 6}, candidates=10)
    cfg = make_config()
    scores = ts.X[:, ts.feature_index("rrf_rank_score")]
    m = evaluate_scores(ts, scores, "test", cfg)
    b = evaluate_baseline(ts, "test", cfg)
    assert m == b  # the RRF baseline IS the rrf_rank_score ordering
    y = ts.by_query(ts.y, "test")
    s = ts.by_query(scores, "test")
    assert m["ndcg@10"] == pytest.approx(ndcg_at_k(y, s, 10))
    assert m["ndcg@5"] == pytest.approx(ndcg_at_k(y, s, 5))
    assert m["mrr"] == pytest.approx(mrr(y, s, cfg.relevance_threshold))
    assert m["recall@10"] == pytest.approx(recall_at_k(y, s, 10, cfg.relevance_threshold))
    assert m["n_queries"] == 6.0
    # -rank_pre is the same ordering (rank_pre was derived from the RRF score)
    assert evaluate_baseline(ts, "test", cfg, "rank_pre") == b
    assert np.array_equal(baseline_scores(ts, "rank_pre"), -ts.rank_pre.astype(float))  # pyright: ignore[reportOptionalMemberAccess]


def test_evaluate_empty_split_and_formatting() -> None:
    ts = make_training_set(seed=1, queries={"train": 3, "val": 3}, candidates=6)
    m = evaluate_baseline(ts, "test", make_config())
    assert m["n_queries"] == 0.0 and m["ndcg@10"] == 0.0
    text = format_comparison(
        {"val": evaluate_baseline(ts, "val", make_config()), "test": m},
        {"val": evaluate_baseline(ts, "val", make_config()), "test": m},
    )
    assert "val" in text and "ndcg@10" in text and "test" not in text.replace("split", "")


def test_baseline_rank_pre_needs_the_column() -> None:
    ts = make_training_set(seed=1, queries={"train": 2, "val": 2, "test": 2}, candidates=5)
    bare = ts.select(np.ones(ts.n_rows, bool))
    object.__setattr__(bare, "rank_pre", None)
    with pytest.raises(ValueError, match="rank_pre"):
        baseline_scores(bare, "rank_pre")
    with pytest.raises(ValueError, match="unknown baseline"):
        baseline_scores(ts, "bm25")  # pyright: ignore[reportArgumentType]
