"""P7-K2 offline statistics: NDCG@10 with pooled ideal and the paired cluster bootstrap."""

from __future__ import annotations

import math

import pytest

from robosearch.ltr._labels.judge_cache import JudgeIdentity, Judgment, Tier2Qrels
from robosearch.ltr._labels.k2_stats import (
    BOOTSTRAP_B,
    QueryNdcg,
    ndcg_at_10,
    ndcg_per_query,
    paired_ndcg_bootstrap,
    query_grades,
    rank_by_score,
)
from robosearch.schemas.feature_log import query_hash_of

GRADES = {"a": 3, "b": 2, "c": 1, "d": 0}
IDCG = 7 / math.log2(2) + 3 / math.log2(3) + 1 / math.log2(4)


def test_perfect_ranking_is_one() -> None:
    res = ndcg_at_10(["a", "b", "c", "d"], GRADES)
    assert res.value == pytest.approx(1.0)
    assert res.idcg == pytest.approx(IDCG)
    assert (res.n_considered, res.n_unjudged) == (4, 0)


def test_swapped_and_short_ranking_by_hand() -> None:
    res = ndcg_at_10(["b", "a"], GRADES)  # fewer than 10 results, the rest gains 0
    dcg = 3 / math.log2(2) + 7 / math.log2(3)
    assert res.dcg == pytest.approx(dcg)
    assert res.value == pytest.approx(dcg / IDCG)
    assert res.value == pytest.approx(0.7896, abs=1e-4)


def test_unjudged_counts_as_zero_and_is_reported() -> None:
    res = ndcg_at_10(["x", "a"], GRADES)
    assert res.n_unjudged == 1 and res.n_considered == 2
    assert res.dcg == pytest.approx(7 / math.log2(3))
    assert res.value == pytest.approx(7 / math.log2(3) / IDCG)


def test_only_the_top_ten_count() -> None:
    ranked = [f"u{i}" for i in range(10)] + ["a"]
    res = ndcg_at_10(ranked, GRADES)
    assert res.value == 0.0 and res.n_considered == 10 and res.n_unjudged == 10
    ranked = ["a", *[f"u{i}" for i in range(9)], "b"]
    assert ndcg_at_10(ranked, GRADES).dcg == pytest.approx(7.0)


def test_pool_without_gain_has_no_value() -> None:
    res = ndcg_at_10(["a", "b"], {"a": 0, "b": 0})
    assert res.value is None and res.idcg == 0.0
    assert ndcg_at_10(["a"], {}).value is None


def test_ties_in_grades_and_scores_are_deterministic() -> None:
    assert ndcg_at_10(["a", "b"], {"a": 2, "b": 2}).value == pytest.approx(1.0)
    assert rank_by_score({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]


def test_invalid_input_is_refused() -> None:
    with pytest.raises(ValueError, match="repeats"):
        ndcg_at_10(["a", "a"], GRADES)
    with pytest.raises(ValueError, match=r"integer 0\.\.4"):
        ndcg_at_10(["a"], {"a": 5})
    with pytest.raises(ValueError, match=r"integer 0\.\.4"):
        ndcg_at_10(["a"], {"a": True})  # a bool is not a grade


def test_ndcg_per_query() -> None:
    res = ndcg_per_query({"q1": ["a", "b"], "q2": ["z"]}, {"q1": GRADES})
    assert set(res) == {"q1", "q2"}
    assert res["q2"].value is None


def _q(value: float | None) -> QueryNdcg:
    return QueryNdcg(value, 0.0, 0.0, 0, 0)


def test_bootstrap_constant_difference() -> None:
    a = {f"q{i}": _q(0.6) for i in range(6)}
    b = {f"q{i}": _q(0.5) for i in range(6)}
    res = paired_ndcg_bootstrap(a, b, seed=0)
    assert res.n_boot == BOOTSTRAP_B == 2000
    assert res.mean_diff == pytest.approx(0.1)
    assert res.ci_lo == pytest.approx(0.1) and res.ci_hi == pytest.approx(0.1)
    assert (res.n_queries, res.n_clusters, res.n_skipped) == (6, 6, 0)


def test_bootstrap_hand_numbers_and_determinism() -> None:
    a = {"q1": _q(0.9), "q2": _q(0.5), "q3": _q(0.4), "q4": _q(0.8), "q5": _q(None)}
    b = {"q1": _q(0.7), "q2": _q(0.5), "q3": _q(0.5), "q4": _q(0.5), "q5": _q(0.3)}
    r1 = paired_ndcg_bootstrap(a, b, seed=7)
    # deltas 0.2, 0.0, -0.1, 0.3 over the 4 usable queries; q5 skipped (no NDCG in a)
    assert r1.mean_diff == pytest.approx(0.1)
    assert r1.mean_a == pytest.approx((0.9 + 0.5 + 0.4 + 0.8) / 4)
    assert r1.mean_b == pytest.approx((0.7 + 0.5 + 0.5 + 0.5) / 4)
    assert r1.n_queries == 4 and r1.n_skipped == 1
    assert -0.1 <= r1.ci_lo <= r1.mean_diff <= r1.ci_hi <= 0.3
    assert r1 == paired_ndcg_bootstrap(a, b, seed=7)
    swapped = paired_ndcg_bootstrap(b | {"q5": _q(None)}, a | {"q5": _q(0.3)}, seed=7)
    assert swapped.mean_diff == pytest.approx(-r1.mean_diff)
    assert swapped.ci_lo == pytest.approx(-r1.ci_hi) and swapped.ci_hi == pytest.approx(-r1.ci_lo)
    assert r1.to_json()["ci95"] == [r1.ci_lo, r1.ci_hi]


def test_other_seed_gives_another_resampling() -> None:
    a = {f"q{i:02d}": _q(0.30 + 0.05 * i) for i in range(12)}
    b = {f"q{i:02d}": _q(0.50 + 0.01 * i * i % 0.4) for i in range(12)}
    r1, r2 = paired_ndcg_bootstrap(a, b, seed=1), paired_ndcg_bootstrap(a, b, seed=2)
    assert r1.mean_diff == pytest.approx(r2.mean_diff)
    assert (r1.ci_lo, r1.ci_hi) != (r2.ci_lo, r2.ci_hi)


def test_bootstrap_clusters_resample_together() -> None:
    a = {f"q{i}": _q(1.0 if i < 4 else 0.0) for i in range(8)}
    b = {q: _q(0.5) for q in a}
    groups = {f"q{i}": "A" if i < 4 else "B" for i in range(8)}
    singles = paired_ndcg_bootstrap(a, b, seed=1)
    paired = paired_ndcg_bootstrap(a, b, seed=1, clusters=groups)
    assert singles.n_clusters == 8 and paired.n_clusters == 2
    assert singles.mean_diff == pytest.approx(0.0) == pytest.approx(paired.mean_diff)
    # two clusters of +0.5 / -0.5: the interval is the whole range; eight singles are narrower
    assert paired.ci_lo == pytest.approx(-0.5) and paired.ci_hi == pytest.approx(0.5)
    assert singles.ci_hi - singles.ci_lo < paired.ci_hi - paired.ci_lo


def test_bootstrap_refuses_bad_input() -> None:
    a = {"q1": _q(0.5)}
    with pytest.raises(ValueError, match="same queries"):
        paired_ndcg_bootstrap(a, {"q2": _q(0.5)}, seed=0)
    with pytest.raises(ValueError, match="no query"):
        paired_ndcg_bootstrap({"q1": _q(None)}, {"q1": _q(0.5)}, seed=0)
    with pytest.raises(ValueError, match="n_boot"):
        paired_ndcg_bootstrap(a, a, seed=0, n_boot=0)
    with pytest.raises(ValueError, match="seed"):
        paired_ndcg_bootstrap(a, a, seed=-1)


def test_query_grades_from_a_qrels_view() -> None:
    from datetime import UTC, datetime

    ident = JudgeIdentity(
        provider="mock", model="m", revision="r", prompt_version="p", options_hash="o"
    )
    ts = datetime(2026, 12, 23, tzinfo=UTC)
    h1, h2 = query_hash_of("first query"), query_hash_of("second query")
    rows = [
        Judgment.ok(
            query_hash=h1, segment_id="s1", grade=4, rationale="", identity=ident, timestamp=ts
        ),
        Judgment.ok(
            query_hash=h1, segment_id="s2", grade=1, rationale="", identity=ident, timestamp=ts
        ),
        Judgment.failed(
            query_hash=h2, segment_id="s1", error="bad", attempts=1, identity=ident, timestamp=ts
        ),
    ]
    qrels = Tier2Qrels(
        identity=ident,
        grades={j.key: j.grade or 0 for j in rows if j.status == "ok"},
        failed=frozenset(j.key for j in rows if j.status == "failed"),
    )
    out = query_grades(qrels, {"q1": "first query", "q2": "second query", "q3": "third"})
    assert out == {"q1": {"s1": 4, "s2": 1}, "q2": {}, "q3": {}}
    with pytest.raises(ValueError, match="same text"):
        query_grades(qrels, {"a": "first query", "b": "First  query"})
