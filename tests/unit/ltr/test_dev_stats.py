"""Pairing and bootstrap helpers of the development tool."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.ltr._dev.stats import (
    PairedDelta,
    breakdown_by,
    cross_config_delta,
    paired_bootstrap,
)
from robosearch.ltr._eval.bootstrap import bootstrap_ci, cluster_sums

pytestmark = pytest.mark.unit
CLUSTERS = {"q1": "a", "q2": "a", "q3": "b", "q4": "c", "q5": "d"}


def test_cross_config_delta_uses_the_queries_defined_for_both_and_counts_the_rest() -> None:
    cand = {"q1": 0.9, "q2": None, "q3": 0.5, "q4": 0.4}
    base = {"q1": 0.5, "q2": 0.3, "q3": None, "q4": 0.4}
    pd = cross_config_delta(cand, base, ["q1", "q2", "q3", "q4", "q5"])
    assert pd.delta == {"q1": pytest.approx(0.4), "q4": 0.0}
    assert pd.n_both == 2 and pd.n_dropped == 3  # q2, q3 one-sided; q5 in neither
    # RV-5 F2 finding 4: the one-sided queries are counted per side (base = C0)
    assert pd.n_base_only == 1  # q2: defined under C0 only
    assert pd.n_candidate_only == 1  # q3: defined under the candidate only
    assert pd.n_neither == 1  # q5
    assert pd.mean == pytest.approx(0.2)
    # diagnostic: an undefined value counted as 0.0 on that side, over every listed query
    assert pd.mean_zero_filled == pytest.approx(
        ((0.9 - 0.5) + (0.0 - 0.3) + (0.5 - 0.0) + 0.0 + 0.0) / 5
    )


def test_cross_config_delta_without_a_common_query_has_no_mean() -> None:
    pd = cross_config_delta({"q1": None}, {"q1": 0.2}, ["q1"])
    assert pd.mean is None and pd.n_both == 0


def test_paired_bootstrap_equals_the_harness_bootstrap_with_the_same_stream() -> None:
    delta = {"q1": 0.2, "q2": 0.1, "q3": -0.1, "q4": 0.3, "q5": 0.0}
    got = paired_bootstrap(delta, CLUSTERS, np.random.default_rng([3, 1, 0]), 500, 0.95)
    assert got is not None
    want = bootstrap_ci(cluster_sums(delta, CLUSTERS), np.random.default_rng([3, 1, 0]), 500, 0.95)
    assert (got.mean, got.ci_lo, got.ci_hi) == (want.mean, want.ci_lo, want.ci_hi)
    assert got.n_queries == 5 and got.n_clusters == 4
    again = paired_bootstrap(delta, CLUSTERS, np.random.default_rng([3, 1, 0]), 500, 0.95)
    assert again == got


def test_paired_bootstrap_of_nothing_is_none() -> None:
    assert paired_bootstrap({}, CLUSTERS, np.random.default_rng(0), 100, 0.95) is None


def test_the_paired_delta_json_is_plain_data() -> None:
    pd = PairedDelta({"q1": 0.1}, 1, 0, 0.1, 0.1)
    assert pd.to_json() == {
        "mean": 0.1,
        "n_both": 1,
        "n_dropped": 0,
        "n_base_only": 0,
        "n_candidate_only": 0,
        "n_neither": 0,
        "mean_zero_filled": 0.1,
    }


def test_the_one_sided_counts_reach_the_json_and_the_decision_mean_is_unchanged() -> None:
    cand = {"q1": 0.9, "q2": None, "q3": 0.5}
    base = {"q1": 0.5, "q2": 0.3, "q3": None}
    pd = cross_config_delta(cand, base, ["q1", "q2", "q3"])
    js = pd.to_json()
    assert js["n_base_only"] == 1 and js["n_candidate_only"] == 1 and js["n_neither"] == 0
    assert js["n_base_only"] + js["n_candidate_only"] + js["n_neither"] == js["n_dropped"]
    assert js["mean"] == pytest.approx(0.4)  # the decision statistic: paired over q1 only
    assert js["mean_zero_filled"] == pytest.approx((0.4 - 0.3 + 0.5) / 3)


def test_breakdown_groups_by_a_key_and_reports_means_and_counts() -> None:
    vals = {
        "rrf": {"q1": 0.2, "q2": 0.4, "q3": 0.6},
        "model": {"q1": 0.3, "q2": 0.4, "q3": 0.9},
    }
    groups = {"q1": "ja", "q2": "ja", "q3": "en"}
    table = breakdown_by(vals, ["q1", "q2", "q3"], groups, baseline="rrf")
    assert table["ja"]["n"] == 2 and table["en"]["n"] == 1
    assert table["ja"]["means"] == {"rrf": pytest.approx(0.3), "model": pytest.approx(0.35)}
    assert table["ja"]["delta_vs_rrf"] == {"model": pytest.approx(0.05)}
    assert table["en"]["delta_vs_rrf"] == {"model": pytest.approx(0.3)}
