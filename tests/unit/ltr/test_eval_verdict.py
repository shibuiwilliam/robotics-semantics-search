"""The G3 decision rule of ADR-0009 D6: every branch of the truth table."""

from __future__ import annotations

from dataclasses import replace

import pytest

from robosearch.ltr._eval.verdict import (
    DeltaStat,
    ProfileEvidence,
    decide_g3,
    decide_profile,
)

pytestmark = pytest.mark.unit


def stat(mean: float, lo: float, hi: float | None = None) -> DeltaStat:
    return DeltaStat(mean, lo, hi if hi is not None else mean + 0.1, 100, 80)


STRONG = stat(0.05, 0.02)  # mean > 0, CI above 0
WEAK = stat(0.03, -0.01)  # mean > 0, CI contains 0
NEG = stat(-0.01, -0.05)


def evidence(**kw: object) -> ProfileEvidence:
    base = ProfileEvidence(
        profile="scene_discovery",
        model_run=True,
        n_tier1_test=100,
        n_tier1_defined_ndcg=90,
        n_tier1_empty_pool=2,
        tier1_ndcg=STRONG,
        tier1_mrr=STRONG,
        tier2_ndcg=STRONG,
        tier2_mrr=STRONG,
        masked_ndcg=STRONG,
        masked_mrr=STRONG,
        mask_empty=False,
        masked_run=True,
        coverage={"rrf": 0.97, "model": 0.96, "masked": 0.99},
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def test_pass_when_everything_holds() -> None:
    d = decide_profile(evidence())
    assert d.verdict == "PASS"
    assert (d.t1_strict, d.t2_positive, d.t2_strong, d.rule_relearning) == (True, True, True, False)


def test_pass_with_an_empty_mask_flag_not_applicable() -> None:
    d = decide_profile(
        evidence(mask_empty=True, masked_run=False, masked_ndcg=None, masked_mrr=None)
    )
    assert d.verdict == "PASS" and d.rule_relearning == "not_applicable"


@pytest.mark.parametrize("which", ["tier1_ndcg", "tier1_mrr"])
def test_fail_when_tier1_is_not_strict_in_either_metric(which: str) -> None:
    d = decide_profile(evidence(**{which: WEAK}))  # CI contains 0 on Tier 1
    assert d.verdict == "FAIL" and d.t1_strict is False
    d = decide_profile(evidence(**{which: NEG}))
    assert d.verdict == "FAIL"


def test_tier1_needs_the_ci_lower_bound_above_zero_not_just_the_mean() -> None:
    d = decide_profile(evidence(tier1_ndcg=stat(0.1, 0.0)))  # lower bound exactly 0
    assert d.t1_strict is False and d.verdict == "FAIL"


@pytest.mark.parametrize("which", ["tier2_ndcg", "tier2_mrr"])
def test_fail_when_a_tier2_mean_is_not_positive(which: str) -> None:
    d = decide_profile(evidence(**{which: NEG}))
    assert d.verdict == "FAIL" and d.t2_positive is False
    d = decide_profile(evidence(**{which: stat(0.0, -0.1)}))  # a zero mean is not positive
    assert d.verdict == "FAIL"


def test_conditional_when_tier2_is_positive_but_weak() -> None:
    d = decide_profile(evidence(tier2_ndcg=WEAK))
    assert d.verdict == "CONDITIONAL"
    assert d.t2_positive is True and d.t2_strong is False
    assert any("weak" in r for r in d.reasons)
    d = decide_profile(evidence(tier2_mrr=WEAK))
    assert d.verdict == "CONDITIONAL"


def test_conditional_when_the_masked_model_does_not_beat_rrf() -> None:
    for kw in ({"masked_ndcg": stat(0.0, -0.02)}, {"masked_mrr": NEG}, {"masked_ndcg": NEG}):
        d = decide_profile(evidence(**kw))
        assert d.rule_relearning is True and d.verdict == "CONDITIONAL"
        assert any("rule_relearning" in r for r in d.reasons)


def test_masked_flag_uses_the_mean_only_not_the_ci() -> None:
    d = decide_profile(evidence(masked_ndcg=WEAK, masked_mrr=WEAK))  # means > 0, CI contains 0
    assert d.rule_relearning is False and d.verdict == "PASS"


def test_both_weak_tier2_and_raised_flag_is_still_conditional() -> None:
    d = decide_profile(evidence(tier2_ndcg=WEAK, masked_mrr=NEG))
    assert d.verdict == "CONDITIONAL" and len(d.reasons) == 2


def test_tier1_failure_beats_a_raised_flag_and_weak_tier2() -> None:
    d = decide_profile(evidence(tier1_ndcg=NEG, tier2_ndcg=WEAK, masked_ndcg=NEG))
    assert d.verdict == "FAIL"


def test_masked_required_but_not_run_caps_the_verdict_at_conditional() -> None:
    d = decide_profile(
        evidence(
            masked_run=False, masked_ndcg=None, masked_mrr=None, coverage={"rrf": 1.0, "model": 1.0}
        )
    )
    assert d.rule_relearning == "not_run" and d.verdict == "CONDITIONAL"


def test_not_evaluable_when_the_model_was_not_run() -> None:
    d = decide_profile(
        evidence(
            model_run=False,
            tier1_ndcg=None,
            tier1_mrr=None,
            tier2_ndcg=None,
            tier2_mrr=None,
            masked_run=False,
        )
    )
    assert d.verdict == "not_evaluable" and "model not run" in d.reasons[0]
    assert d.t1_strict is None and d.rule_relearning is None


def test_not_evaluable_below_the_minimum_sample_even_for_a_perfect_model() -> None:
    d = decide_profile(evidence(n_tier1_defined_ndcg=49))
    assert d.verdict == "not_evaluable" and any("underpowered" in r for r in d.reasons)
    assert (
        decide_profile(evidence(n_tier1_defined_ndcg=50)).verdict == "PASS"
    )  # exactly 50 is enough


def test_not_evaluable_when_more_than_ten_percent_of_the_pools_are_empty() -> None:
    d = decide_profile(evidence(n_tier1_test=100, n_tier1_empty_pool=11))
    assert d.verdict == "not_evaluable" and any("empty pools" in r for r in d.reasons)
    assert decide_profile(evidence(n_tier1_test=100, n_tier1_empty_pool=10)).verdict == "PASS"


@pytest.mark.parametrize("ranker", ["rrf", "model", "masked"])
def test_not_evaluable_when_any_ranker_has_tier2_coverage_below_threshold(ranker: str) -> None:
    cov = {"rrf": 0.97, "model": 0.96, "masked": 0.99} | {ranker: 0.949}
    d = decide_profile(evidence(coverage=cov))
    assert d.verdict == "not_evaluable"
    assert any(ranker in r and "coverage" in r for r in d.reasons)


def test_coverage_exactly_at_the_threshold_is_enough() -> None:
    assert (
        decide_profile(evidence(coverage={"rrf": 0.95, "model": 0.95, "masked": 0.95})).verdict
        == "PASS"
    )


def test_unjudged_coverage_blocks_even_a_failing_model_but_the_flags_stay_visible() -> None:
    d = decide_profile(evidence(coverage={"rrf": 0.72, "model": 0.7}, tier1_ndcg=NEG))
    assert d.verdict == "not_evaluable"
    assert d.t1_strict is False  # a Tier 1 failure is still visible in the decision block


def test_undefined_delta_is_not_evaluable() -> None:
    d = decide_profile(evidence(tier2_ndcg=None))
    assert d.verdict == "not_evaluable"


def test_g3_is_a_conjunction() -> None:
    assert decide_g3({"a": "PASS", "b": "PASS"}) == "pass"
    assert decide_g3({"a": "PASS", "b": "CONDITIONAL"}) == "conditional"
    assert decide_g3({"a": "PASS", "b": "FAIL", "c": "not_evaluable"}) == "fail"
    assert decide_g3({"a": "PASS", "b": "not_evaluable"}) == "not_evaluable"
    assert decide_g3({"a": "CONDITIONAL", "b": "not_evaluable"}) == "not_evaluable"
    assert decide_g3({}) == "not_evaluable"
