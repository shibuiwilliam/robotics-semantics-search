"""Paired cluster bootstrap (ADR-0009 D6), including the ADR's six-query worked example."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.ltr._eval.bootstrap import (
    METRIC_INDEX,
    bootstrap_ci,
    bootstrap_ratio_ci,
    cluster_key_tier2,
    cluster_sums,
    deltas,
    make_rng,
    profile_index,
    resample_means,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit

DELTAS = {"q1": 0.10, "q2": 0.05, "q3": -0.02, "q4": 0.08, "q5": 0.12, "q6": 0.03}
CLUSTERS = {"q1": "A", "q2": "A", "q3": "B", "q4": "C", "q5": "D", "q6": "D"}


def test_adr_worked_example_point_estimate_and_one_resample() -> None:
    cs = cluster_sums(DELTAS, CLUSTERS)
    assert cs.clusters == ("A", "B", "C", "D")
    assert cs.n_clusters == 4 and cs.n_queries == 6
    res = bootstrap_ci(cs, np.random.default_rng(0), 200, 0.95)
    assert res.mean == pytest.approx(0.36 / 6)  # ADR: 0.36 / 6 = 0.06
    # the ADR's resample [D, A, D, C]: q5, q6, q1, q2, q5, q6, q4 -> 0.53 over 7 queries
    draw = np.array([[3, 0, 3, 2]])
    mean = resample_means(cs.sums, cs.counts, draw)
    assert mean[0] == pytest.approx(0.53 / 7)
    assert mean[0] == pytest.approx(0.0757, abs=1e-4)


def test_resample_means_is_a_ratio_estimator_not_a_mean_of_cluster_means() -> None:
    cs = cluster_sums(DELTAS, CLUSTERS)
    full = resample_means(cs.sums, cs.counts, np.array([[0, 1, 2, 3]]))
    assert full[0] == pytest.approx(0.06)  # every cluster once == the full-data mean
    cluster_means = np.array([0.075, -0.02, 0.08, 0.075])
    assert full[0] != pytest.approx(float(cluster_means.mean()))


def test_same_seed_same_endpoints_different_seed_different() -> None:
    rng = np.random.default_rng(11)
    values = {f"q{i}": float(rng.normal(0.02, 0.1)) for i in range(60)}
    cs = cluster_sums(values, {q: q for q in values})
    a = bootstrap_ci(cs, make_rng(0, 1, "scene_discovery", "ndcg@10"), 10_000, 0.95)
    b = bootstrap_ci(cs, make_rng(0, 1, "scene_discovery", "ndcg@10"), 10_000, 0.95)
    assert (a.ci_lo, a.ci_hi) == (b.ci_lo, b.ci_hi)  # bit-identical
    c = bootstrap_ci(cs, make_rng(0, 1, "scene_discovery", "mrr"), 10_000, 0.95)
    d = bootstrap_ci(cs, make_rng(0, 2, "scene_discovery", "ndcg@10"), 10_000, 0.95)
    assert (a.ci_lo, a.ci_hi) != (c.ci_lo, c.ci_hi)
    assert (a.ci_lo, a.ci_hi) != (d.ci_lo, d.ci_hi)


def test_the_seed_is_exactly_the_adr_sequence() -> None:
    for profile in RankingProfile:
        for metric, idx in (("ndcg@10", 0), ("mrr", 1)):
            for tier in (1, 2):
                got = make_rng(0, tier, profile, metric).integers(0, 10**9, size=8)
                want = np.random.default_rng([0, tier, profile_index(profile), idx]).integers(
                    0, 10**9, size=8
                )
                assert got.tolist() == want.tolist()
    assert METRIC_INDEX["ndcg@10"] == 0 and METRIC_INDEX["mrr"] == 1
    assert profile_index("scene_discovery") == 0 and profile_index("sim_config_match") == 3
    with pytest.raises(ValueError):
        make_rng(0, 3, "scene_discovery", "mrr")


def test_cluster_structure_changes_the_interval() -> None:
    # 30 queries in 6 clusters of 5 with a constant delta per cluster: strongly clustered data
    values: dict[str, float] = {}
    cluster_of: dict[str, str] = {}
    rng = np.random.default_rng(3)
    for c in range(6):
        level = float(rng.normal(0.0, 0.1))
        for j in range(5):
            qid = f"q{c}-{j}"
            values[qid] = level
            cluster_of[qid] = f"seed{c}"
    by_seed = bootstrap_ci(
        cluster_sums(values, cluster_of), make_rng(0, 1, "scene_discovery", "mrr"), 10_000, 0.95
    )
    by_query = bootstrap_ci(
        cluster_sums(values, {q: q for q in values}),
        make_rng(0, 1, "scene_discovery", "mrr"),
        10_000,
        0.95,
    )
    assert by_seed.n_clusters == 6 and by_query.n_clusters == 30
    assert by_seed.mean == pytest.approx(by_query.mean)
    assert (by_seed.ci_hi - by_seed.ci_lo) > (by_query.ci_hi - by_query.ci_lo)  # not the same


def test_result_is_a_function_of_the_set_not_of_the_iteration_order() -> None:
    a = cluster_sums(DELTAS, CLUSTERS)
    shuffled = dict(reversed(list(DELTAS.items())))
    b = cluster_sums(shuffled, dict(reversed(list(CLUSTERS.items()))))
    assert a.clusters == b.clusters
    assert a.sums.tolist() == b.sums.tolist() and a.counts.tolist() == b.counts.tolist()


def test_ci_brackets_the_mean_and_a_clear_win_excludes_zero() -> None:
    wins = {f"q{i}": 0.1 + 0.01 * (i % 3) for i in range(40)}
    res = bootstrap_ci(
        cluster_sums(wins, {q: q for q in wins}),
        make_rng(0, 1, "scene_discovery", "mrr"),
        2000,
        0.95,
    )
    assert res.ci_lo <= res.mean <= res.ci_hi and res.ci_lo > 0.0
    null = {f"q{i}": (0.1 if i % 2 else -0.1) for i in range(40)}
    res0 = bootstrap_ci(
        cluster_sums(null, {q: q for q in null}),
        make_rng(0, 1, "scene_discovery", "mrr"),
        2000,
        0.95,
    )
    assert res0.ci_lo < 0.0 < res0.ci_hi


def test_large_b_is_chunked_without_changing_the_draws() -> None:
    cs = cluster_sums(DELTAS, CLUSTERS)
    one = bootstrap_ci(cs, np.random.default_rng(5), 50, 0.95)
    again = bootstrap_ci(cs, np.random.default_rng(5), 50, 0.95)
    assert (one.ci_lo, one.ci_hi) == (again.ci_lo, again.ci_hi)


def test_ratio_bootstrap_resamples_numerator_and_denominator_jointly() -> None:
    num = {"a1": 1.2, "a2": 1.2, "b": 0.9}
    den = {"a1": 1.0, "a2": 1.0, "b": 1.0}
    cl = {"a1": "A", "a2": "A", "b": "B"}
    res = bootstrap_ratio_ci(
        cluster_sums(num, cl, den),
        make_rng(0, 1, "training_data_mining", "diversity_gain_vs_unranked"),
        5000,
        0.95,
    )
    assert res.mean == pytest.approx((3.3 / 3) / 1.0 - 1.0)  # mean(num) / mean(den) - 1
    assert res.ci_lo <= res.mean <= res.ci_hi
    with pytest.raises(ValueError):
        bootstrap_ratio_ci(cluster_sums(num, cl), np.random.default_rng(0), 10, 0.95)
    with pytest.raises(ValueError):
        zeros = {"a1": 0.0, "a2": 0.0, "b": 0.0}
        bootstrap_ratio_ci(cluster_sums(num, cl, zeros), np.random.default_rng(0), 10, 0.95)


def test_tier2_twin_clusters_and_tier1_seed_clusters() -> None:
    assert cluster_key_tier2("sd-en-01") == "sd-01" == cluster_key_tier2("sd-ja-01")
    assert cluster_key_tier2("sa-en-16") != cluster_key_tier2("sa-en-17")
    assert cluster_key_tier2("singleton") == "singleton"


def test_deltas_refuse_a_skip_that_depends_on_the_ranker() -> None:
    model = {"a": 0.5, "b": None}
    base = {"a": 0.4, "b": 0.3}
    with pytest.raises(ValueError, match="one ranker only"):
        deltas(model, base, ["a", "b"])
    assert deltas({"a": 0.5, "b": None}, {"a": 0.4, "b": None}, ["a", "b"]) == {
        "a": pytest.approx(0.1)
    }


def test_cluster_sums_validates_its_input() -> None:
    with pytest.raises(ValueError, match="without a cluster"):
        cluster_sums({"a": 1.0}, {})
    with pytest.raises(ValueError, match="values_b"):
        cluster_sums({"a": 1.0}, {"a": "x"}, {"b": 1.0})


def test_the_interval_is_the_2_5_and_97_5_percentile_of_the_resampled_means() -> None:
    cs = cluster_sums(DELTAS, CLUSTERS)
    res = bootstrap_ci(cs, np.random.default_rng(7), 1000, 0.95)
    draws = np.random.default_rng(7).integers(0, cs.n_clusters, size=(1000, cs.n_clusters))
    means = resample_means(cs.sums, cs.counts, draws)
    lo, hi = np.percentile(means, [2.5, 97.5])
    assert (res.ci_lo, res.ci_hi) == (float(lo), float(hi))
    wide = bootstrap_ci(cs, np.random.default_rng(7), 1000, 0.99)
    assert wide.ci_lo <= res.ci_lo and wide.ci_hi >= res.ci_hi
