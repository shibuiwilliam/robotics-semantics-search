"""Condition Z as pure functions (ADR-0019 D-3): rank test, interval test, bootstrap seeding,
not-evaluable handling and the degenerate-ensemble detector."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from robosearch.ltr._nulls import (
    BOOTSTRAP_SEED_PREFIX,
    FAMILIES,
    METRICS,
    N_BOOT,
    ZComparison,
    ensemble_is_degenerate,
    evaluate_condition_z,
    identical_to_rrf,
    z_compare,
    z_condition_name,
    z_rng,
)
from robosearch.schemas import RankingProfile

pytestmark = pytest.mark.unit

PROFILE = RankingProfile.sensor_anomaly_debug
B = 1500  # fewer resamples than the default keeps the unit tests fast; one test uses the default
Values = Mapping[str, float | None]


def _queries(n_clusters: int = 60, per_cluster: int = 2) -> tuple[list[str], dict[str, str]]:
    ids: list[str] = []
    clusters: dict[str, str] = {}
    for c in range(n_clusters):
        for j in range(per_cluster):
            q = f"q{c:03d}-{j}"
            ids.append(q)
            clusters[q] = f"ep{c:03d}"
    return ids, clusters


def _draw(ids: Sequence[str], rng: np.random.Generator, centre: float, sd: float = 0.15) -> Values:
    return {q: float(np.clip(centre + sd * rng.normal(), 0.0, 1.0)) for q in ids}


def _noise_world(
    seed: int, *, signal: float, n_members: int = 99
) -> tuple[Values, list[Values], dict[str, str]]:
    ids, clusters = _queries()
    rng = np.random.default_rng(seed)
    nulls = [_draw(ids, rng, 0.40) for _ in range(n_members)]
    candidate = _draw(ids, rng, 0.40 + signal)
    return candidate, nulls, clusters


def _z(
    candidate: Values, nulls: Sequence[Values], clusters: Mapping[str, str], **kw: object
) -> ZComparison:
    args: dict[str, object] = {
        "profile": PROFILE,
        "family": "shuffled",
        "metric": "ndcg@10",
        "n_boot": B,
    }
    args.update(kw)
    return z_compare(candidate, nulls, clusters, **args)  # type: ignore[arg-type]


# -------------------------------------------------------------------------------- constants
def test_constants_and_names() -> None:
    assert (N_BOOT, BOOTSTRAP_SEED_PREFIX) == (10_000, 2)
    assert FAMILIES == ("shuffled", "random") and METRICS == ("ndcg@10", "mrr")
    assert z_condition_name("shuffled", "ndcg@10") == "Z.shuffled.ndcg@10"
    assert z_condition_name("random", "mrr") == "Z.random.mrr"


def test_the_bootstrap_is_seeded_exactly_as_the_adr_says() -> None:
    # default_rng([2, 1, profile_idx, metric_idx, family_idx]); S = 0, R = 1
    idx = list(RankingProfile).index(PROFILE)
    for metric_idx, metric in enumerate(METRICS):
        for family_idx, family in enumerate(FAMILIES):
            got = z_rng(PROFILE, metric, family).integers(0, 10**9, size=5)
            want = np.random.default_rng([2, 1, idx, metric_idx, family_idx]).integers(
                0, 10**9, size=5
            )
            np.testing.assert_array_equal(got, want)
    a = z_rng(PROFILE, "mrr", "shuffled").integers(0, 10**9, size=3)
    b = z_rng(PROFILE, "mrr", "random").integers(0, 10**9, size=3)
    assert not np.array_equal(a, b)


# -------------------------------------------------------------------------- the two tests
def test_a_planted_signal_passes_both_tests() -> None:
    candidate, nulls, clusters = _noise_world(1, signal=0.25)
    r = _z(candidate, nulls, clusters)
    assert (r.status, r.rank_pass, r.interval_pass) == ("pass", True, True)
    assert r.ci_lo is not None and r.ci_lo > 0 and r.mean_delta is not None and r.mean_delta > 0
    assert r.candidate_mean is not None and r.null_max is not None
    assert r.candidate_mean > r.null_max
    assert r.n_members == 99 and r.n_queries == 120 and r.n_clusters == 60
    assert r.share_ge_candidate == 0.0


def test_planted_noise_is_refused() -> None:
    statuses: list[str] = []
    for seed in range(8):
        candidate, nulls, clusters = _noise_world(100 + seed, signal=0.0)
        statuses.append(_z(candidate, nulls, clusters).status)
    assert "pass" not in statuses and set(statuses) == {"fail"}


def test_equality_with_the_best_null_fails_the_rank_test() -> None:
    candidate, nulls, clusters = _noise_world(3, signal=0.30)
    tied = list(nulls)
    tied[17] = dict(candidate)  # a null member that IS the candidate
    r = _z(candidate, tied, clusters)
    assert r.rank_pass is False  # strict: equality fails
    assert r.interval_pass is True and r.status == "fail"
    assert r.candidate_mean == r.null_max and r.share_ge_candidate == pytest.approx(1 / 99)


def test_a_lower_bound_of_exactly_zero_fails_the_interval_test() -> None:
    # three one-query clusters; the gain is [0, 0, x]: two thirds of the resamples are all-zero
    # draws with probability 0.30, so the 2.5th percentile is exactly 0.0 while the mean is > 0
    clusters = {"a": "e1", "b": "e2", "c": "e3"}
    base = {
        "a": 0.25,
        "b": 0.5,
        "c": 0.75,
    }  # binary fractions: the mean of 99 equal values is exact
    candidate = {"a": 0.25, "b": 0.5, "c": 1.0}
    r = _z(candidate, [base] * 99, clusters)
    assert r.rank_pass is True  # V(C) > max V(f)
    assert r.ci_lo == 0.0 and r.interval_pass is False and r.status == "fail"
    # the bound is configurable only upwards: > -1e-9 would pass, > 0 never
    loose = _z(candidate, [base] * 99, clusters, ci_lower_bound_gt=-1e-9)
    assert loose.interval_pass is True


def test_the_interval_tests_the_gain_over_the_mean_of_the_nulls_not_the_best_null() -> None:
    ids, clusters = _queries()
    rng = np.random.default_rng(5)
    nulls = [_draw(ids, rng, 0.40) for _ in range(99)]
    mean = {q: math.fsum(n[q] for n in nulls) / 99 for q in ids}  # type: ignore[misc]
    candidate = {q: mean[q] + 0.05 for q in ids}
    r = _z(candidate, nulls, clusters)
    assert r.mean_delta == pytest.approx(0.05, abs=1e-9)
    assert r.ci_lo is not None and r.ci_hi is not None
    assert r.ci_lo == pytest.approx(0.05, abs=1e-9) and r.ci_hi == pytest.approx(0.05, abs=1e-9)


def test_the_result_is_deterministic_and_clustered() -> None:
    candidate, nulls, clusters = _noise_world(7, signal=0.05)
    a = _z(candidate, nulls, clusters)
    b = _z(candidate, nulls, clusters)
    assert (a.ci_lo, a.ci_hi) == (b.ci_lo, b.ci_hi)
    c = _z(candidate, nulls, clusters, family="random")  # another seed stream
    assert (a.ci_lo, a.ci_hi) != (c.ci_lo, c.ci_hi)
    singletons = {q: q for q in clusters}  # every query its own cluster: another interval
    d = _z(candidate, nulls, singletons)
    assert d.n_clusters == 120 and (a.ci_lo, a.ci_hi) != (d.ci_lo, d.ci_hi)


def test_the_default_number_of_resamples_is_10000() -> None:
    candidate, nulls, clusters = _noise_world(2, signal=0.2)
    r = z_compare(candidate, nulls, clusters, profile=PROFILE, family="random", metric="mrr")
    assert r.n_boot == 10_000 and r.status == "pass"


# --------------------------------------------------------------------- not evaluable
def test_an_undefined_metric_is_not_evaluable_never_a_failed_comparison() -> None:
    candidate, nulls, clusters = _noise_world(4, signal=0.3)
    none = {q: None for q in candidate}
    r = _z(none, nulls, clusters)
    assert r.status == "not_evaluable" and r.rank_pass is None and r.interval_pass is None
    assert r.reason is not None and "defined" in r.reason
    nan = {q: float("nan") for q in candidate}
    assert _z(nan, nulls, clusters).status == "not_evaluable"
    assert _z({}, [], clusters).status == "not_evaluable"


def test_a_ranker_dependent_undefined_set_is_not_evaluable() -> None:
    candidate, nulls, clusters = _noise_world(4, signal=0.3)
    skewed = list(nulls)
    q0 = next(iter(candidate))
    skewed[40] = {**skewed[40], q0: None}  # defined for the candidate, not for one null
    r = _z(candidate, skewed, clusters)
    assert r.status == "not_evaluable" and r.reason is not None and "differs" in r.reason
    partial = {q: v for q, v in candidate.items() if q != q0}  # an undefined candidate query
    assert _z(partial, nulls, clusters).status == "not_evaluable"


def test_the_queries_without_a_defined_metric_are_dropped_for_every_ranker() -> None:
    candidate, nulls, clusters = _noise_world(4, signal=0.3)
    q0 = next(iter(candidate))
    candidate = {**candidate, q0: None}
    nulls = [{**n, q0: None} for n in nulls]
    r = _z(candidate, nulls, clusters)
    assert r.status == "pass" and r.n_queries == 119


def test_a_wrong_member_count_is_not_evaluable() -> None:
    candidate, nulls, clusters = _noise_world(4, signal=0.3, n_members=98)
    r = _z(candidate, nulls, clusters)
    assert r.status == "not_evaluable" and r.reason is not None and "98" in r.reason
    assert _z(candidate, nulls, clusters, expected_members=98).status == "pass"


def test_a_query_without_a_cluster_is_a_harness_error() -> None:
    candidate, nulls, clusters = _noise_world(4, signal=0.3)
    del clusters[next(iter(candidate))]
    with pytest.raises(ValueError, match="cluster"):
        _z(candidate, nulls, clusters)


# -------------------------------------------------------------------- the four conditions
def _families(
    seed: int, *, shuffled_signal: float, random_signal: float
) -> tuple[Mapping[str, Values], Mapping[str, Mapping[str, Sequence[Values]]], dict[str, str]]:
    ids, clusters = _queries()
    rng = np.random.default_rng(seed)
    cand: dict[str, Values] = {}
    nulls: dict[str, dict[str, Sequence[Values]]] = {"shuffled": {}, "random": {}}
    for metric in METRICS:
        base = _draw(ids, rng, 0.45)
        cand[metric] = {q: float(np.clip(v + 0.0, 0, 1)) for q, v in base.items()}  # type: ignore[operator]
        nulls["shuffled"][metric] = [_draw(ids, rng, 0.45 - shuffled_signal) for _ in range(99)]
        nulls["random"][metric] = [_draw(ids, rng, 0.45 - random_signal) for _ in range(99)]
    return cand, nulls, clusters


def test_condition_z_needs_all_four_comparisons() -> None:
    cand, nulls, clusters = _families(1, shuffled_signal=0.25, random_signal=0.25)
    z = evaluate_condition_z(
        profile=PROFILE, candidate=cand, nulls=nulls, clusters=clusters, n_boot=B
    )
    assert z.status == "pass"
    assert [c.name for c in z.comparisons] == [
        "Z.shuffled.ndcg@10",
        "Z.shuffled.mrr",
        "Z.random.ndcg@10",
        "Z.random.mrr",
    ]
    assert z.failed == ()
    body = z.to_json()
    assert body["status"] == "pass" and len(body["comparisons"]) == 4  # type: ignore[arg-type]
    cand, nulls, clusters = _families(1, shuffled_signal=0.25, random_signal=0.0)
    z = evaluate_condition_z(
        profile=PROFILE, candidate=cand, nulls=nulls, clusters=clusters, n_boot=B
    )
    assert z.status == "fail" and z.failed == ("Z.random.ndcg@10", "Z.random.mrr")


def test_condition_z_reports_not_evaluable_apart_from_fail() -> None:
    cand, nulls, clusters = _families(1, shuffled_signal=0.25, random_signal=0.25)
    cand = {**cand, "mrr": {q: None for q in cand["mrr"]}}
    z = evaluate_condition_z(
        profile=PROFILE, candidate=cand, nulls=nulls, clusters=clusters, n_boot=B
    )
    assert z.status == "not_evaluable" and z.failed == ()
    assert {c.status for c in z.comparisons} == {"pass", "not_evaluable"}


# ------------------------------------------------------------------ degenerate ensembles
def test_an_ensemble_is_degenerate_when_more_than_half_return_the_rrf_list() -> None:
    assert ensemble_is_degenerate([True] * 50 + [False] * 49) is True
    assert ensemble_is_degenerate([True] * 49 + [False] * 50) is False
    assert ensemble_is_degenerate([True] * 99) is True
    assert ensemble_is_degenerate([False] * 99) is False
    assert ensemble_is_degenerate([True, False]) is False  # exactly half is not "more than half"
    with pytest.raises(ValueError):
        ensemble_is_degenerate([])


def test_a_member_is_identical_to_rrf_only_if_every_query_list_is_equal() -> None:
    rrf = {"q1": ["a", "b", "c"], "q2": ["x", "y"]}
    assert identical_to_rrf({"q1": ["a", "b", "c"], "q2": ["x", "y"]}, rrf) is True
    assert identical_to_rrf({"q1": ["a", "c", "b"], "q2": ["x", "y"]}, rrf) is False
    assert identical_to_rrf({"q1": ["a", "b", "c"]}, rrf) is False  # a missing query
    assert identical_to_rrf({"q1": ["a", "b", "c"], "q2": ["x", "y"], "q3": ["z"]}, rrf) is False
