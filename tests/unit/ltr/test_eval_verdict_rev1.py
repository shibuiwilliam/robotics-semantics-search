"""The ADR-0012 rev1 verdict rule: every threshold is pinned from both sides (mutation style).

``T1_strict`` (unchanged), ``T2_no_harm`` (CI upper bound ``>= 0.0``, margin exactly zero),
``rule_relearning`` (unchanged), the Tier 2 annotation, ``rrf_fallback`` scope and the shipped-only
G3 conjunction. The numbers of the final run (``p3-eval-cf330fdf543c``, ADR-0012 evidence table) are
reproduced from their stored deltas.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from robosearch.ltr._eval.verdict import (
    DEFAULT_T2_CI_UPPER_MIN,
    RULE_ADR_0009,
    RULE_REV1,
    DeltaStat,
    ProfileEvidence,
    decide_g3,
    decide_profile,
    decision_to_json,
    display_verdict,
    rederive,
    stored_rule,
)

pytestmark = pytest.mark.unit

TINY = 1e-12


def stat(mean: float, lo: float, hi: float) -> DeltaStat:
    return DeltaStat(mean, lo, hi, 100, 80)


T1_OK = stat(0.10, 0.05, 0.15)  # mean > 0, CI lower bound > 0
T2_OK = stat(0.01, -0.05, 0.06)  # CI includes 0: no harm, weak
MASK_OK = stat(0.05, -0.02, 0.12)  # mean > 0 (CI irrelevant)


def evidence(**kw: object) -> ProfileEvidence:
    base = ProfileEvidence(
        profile="sensor_anomaly_debug",
        model_run=True,
        n_tier1_test=100,
        n_tier1_defined_ndcg=90,
        n_tier1_empty_pool=2,
        tier1_ndcg=T1_OK,
        tier1_mrr=T1_OK,
        tier2_ndcg=T2_OK,
        tier2_mrr=T2_OK,
        masked_ndcg=MASK_OK,
        masked_mrr=MASK_OK,
        mask_empty=False,
        masked_run=True,
        coverage={"rrf": 0.97, "model": 0.96, "masked": 0.99},
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def rev1(ev: ProfileEvidence, **kw: Any):
    return decide_profile(ev, RULE_REV1, **kw)


# ----------------------------------------------------------------------------------- the rule
def test_pass_rev1_when_t1_strict_no_harm_and_no_relearning() -> None:
    d = rev1(evidence())
    assert d.verdict == "PASS" and d.rule == RULE_REV1
    assert (d.t1_strict, d.t2_no_harm, d.rule_relearning) == (True, True, False)
    assert d.serving == "model" and d.evidence_verdict is None
    assert display_verdict(d.verdict, RULE_REV1) == "PASS(rev1)"
    assert display_verdict(d.verdict, RULE_ADR_0009) == "PASS"
    assert display_verdict("FAIL", RULE_REV1) == "FAIL"


def test_margin_default_is_exactly_zero() -> None:
    assert DEFAULT_T2_CI_UPPER_MIN == 0.0


@pytest.mark.parametrize("which", ["tier1_ndcg", "tier1_mrr"])
def test_t1_strict_boundary_ci_lower_bound_exactly_zero_fails(which: str) -> None:
    assert rev1(evidence(**{which: stat(0.1, TINY, 0.2)})).t1_strict is True
    d = rev1(evidence(**{which: stat(0.1, 0.0, 0.2)}))  # lower bound exactly 0: not strict
    assert d.t1_strict is False and d.verdict == "FAIL"
    assert rev1(evidence(**{which: stat(0.1, -TINY, 0.2)})).verdict == "FAIL"


@pytest.mark.parametrize("which", ["tier1_ndcg", "tier1_mrr"])
def test_t1_strict_boundary_mean_exactly_zero_fails(which: str) -> None:
    d = rev1(evidence(**{which: stat(0.0, TINY, 0.2)}))  # mean 0 with a (contradictory) CI above 0
    assert d.t1_strict is False and d.verdict == "FAIL"
    assert rev1(evidence(**{which: stat(TINY, TINY, 0.2)})).t1_strict is True


@pytest.mark.parametrize("which", ["tier2_ndcg", "tier2_mrr"])
def test_t2_upper_bound_exactly_zero_passes_slightly_below_fails(which: str) -> None:
    on_the_line = rev1(evidence(**{which: stat(-0.06, -0.12, 0.0)}))
    assert on_the_line.t2_no_harm is True and on_the_line.verdict == "PASS"
    below = rev1(evidence(**{which: stat(-0.06, -0.12, -TINY)}))
    assert below.t2_no_harm is False and below.verdict == "FAIL"
    above = rev1(evidence(**{which: stat(-0.06, -0.12, TINY)}))
    assert above.t2_no_harm is True and above.verdict == "PASS"


@pytest.mark.parametrize("which", ["tier2_ndcg", "tier2_mrr"])
def test_t2_guard_reads_the_upper_bound_not_the_mean(which: str) -> None:
    # a clearly negative mean whose CI still reaches 0 is no harm; a positive mean cannot rescue an
    # upper bound below 0 (a contradictory CI) - the CI upper bound alone decides
    assert rev1(evidence(**{which: stat(-0.2, -0.4, 0.0)})).t2_no_harm is True
    assert rev1(evidence(**{which: stat(0.2, 0.1, -TINY)})).t2_no_harm is False


def test_t2_margin_is_a_parameter_and_the_comparison_is_inclusive() -> None:
    ev = evidence(tier2_mrr=stat(-0.1, -0.2, -0.05))
    assert rev1(ev).t2_no_harm is False  # margin 0.0
    assert rev1(ev, t2_ci_upper_min=-0.05).t2_no_harm is True  # == margin passes
    assert rev1(ev, t2_ci_upper_min=-0.0499).t2_no_harm is False
    assert rev1(ev, t2_ci_upper_min=-0.06).t2_no_harm is True


def test_a_tier2_negative_mean_alone_no_longer_fails_but_is_annotated() -> None:
    d = rev1(evidence(tier2_ndcg=stat(-0.03, -0.09, 0.03), tier2_mrr=stat(-0.03, -0.1, 0.07)))
    assert d.verdict == "PASS" and d.t2_positive is False
    assert d.tier2_note == "Tier 2 not positive (a mean <= 0; no CI entirely below 0)"
    assert d.tier2_note in d.reasons
    # the same evidence is a FAIL under the original rule
    assert decide_profile(evidence(tier2_ndcg=stat(-0.03, -0.09, 0.03))).verdict == "FAIL"


def test_tier2_annotations_are_mechanical() -> None:
    strong = stat(0.05, 0.01, 0.09)
    d = rev1(evidence(tier2_ndcg=strong, tier2_mrr=strong))
    assert d.tier2_note == "Tier 2 strong" and d.t2_strong is True
    weak = rev1(evidence(tier2_ndcg=strong, tier2_mrr=T2_OK))
    assert weak.tier2_note == "Tier 2 weak (positive means, CIs include 0)"
    assert weak.verdict == "PASS" and weak.t2_positive is True and weak.t2_strong is False
    zero_mean = rev1(evidence(tier2_ndcg=stat(0.0, -0.05, 0.05), tier2_mrr=strong))
    assert zero_mean.tier2_note.startswith("Tier 2 not positive")  # type: ignore[union-attr]


@pytest.mark.parametrize("which", ["tier1_ndcg", "tier1_mrr"])
def test_fail_on_t1_even_with_a_perfect_tier2(which: str) -> None:
    d = rev1(evidence(**{which: stat(0.1, -0.01, 0.2)}))
    assert d.verdict == "FAIL" and d.t2_no_harm is True
    assert any(r.startswith("Tier 1") for r in d.reasons)


def test_fail_reasons_name_both_causes() -> None:
    d = rev1(evidence(tier1_mrr=stat(0.1, -0.1, 0.3), tier2_ndcg=stat(-0.2, -0.3, -0.1)))
    assert d.verdict == "FAIL"
    assert any(r.startswith("Tier 1") for r in d.reasons)
    assert any("harm guard" in r for r in d.reasons)


# ----------------------------------------------------------------------------- rule_relearning
@pytest.mark.parametrize("which", ["masked_ndcg", "masked_mrr"])
def test_relearning_flag_mean_exactly_zero_raises_it_tiny_positive_does_not(which: str) -> None:
    raised = rev1(evidence(**{which: stat(0.0, -0.05, 0.05)}))
    assert raised.rule_relearning is True and raised.verdict == "CONDITIONAL"
    assert any("rule_relearning" in r for r in raised.reasons)
    ok = rev1(evidence(**{which: stat(TINY, -0.05, 0.05)}))
    assert ok.rule_relearning is False and ok.verdict == "PASS"
    assert rev1(evidence(**{which: stat(-TINY, -0.05, 0.05)})).rule_relearning is True


def test_relearning_flag_uses_the_masked_mean_only() -> None:
    d = rev1(evidence(masked_ndcg=stat(0.01, -0.5, 0.5), masked_mrr=stat(0.01, -0.5, 0.5)))
    assert d.rule_relearning is False and d.verdict == "PASS"


def test_missing_masked_twin_caps_at_conditional_not_run() -> None:
    d = rev1(
        evidence(
            masked_run=False,
            masked_ndcg=None,
            masked_mrr=None,
            coverage={"rrf": 1.0, "model": 1.0},
        )
    )
    assert d.rule_relearning == "not_run" and d.verdict == "CONDITIONAL"
    assert any("masked model was not run" in r for r in d.reasons)
    # a masked run whose deltas are missing is also undetermined
    d2 = rev1(evidence(masked_ndcg=None))
    assert d2.rule_relearning == "not_run" and d2.verdict == "CONDITIONAL"


def test_empty_mask_is_not_applicable_and_passes() -> None:
    d = rev1(evidence(mask_empty=True, masked_run=False, masked_ndcg=None, masked_mrr=None))
    assert d.rule_relearning == "not_applicable" and d.verdict == "PASS"


def test_conditional_still_needs_t1_and_no_harm() -> None:
    d = rev1(evidence(masked_ndcg=stat(-0.1, -0.2, 0.0), tier1_ndcg=stat(0.1, -0.1, 0.2)))
    assert d.rule_relearning is True and d.verdict == "FAIL"  # FAIL outranks CONDITIONAL
    d = rev1(evidence(masked_ndcg=stat(-0.1, -0.2, 0.0), tier2_mrr=stat(-0.3, -0.4, -0.1)))
    assert d.verdict == "FAIL"


# ------------------------------------------------------------------------------ not_evaluable
def test_not_evaluable_conditions_are_checked_first_and_unchanged() -> None:
    assert rev1(evidence(model_run=False)).verdict == "not_evaluable"
    d = rev1(evidence(n_tier1_defined_ndcg=49))
    assert d.verdict == "not_evaluable" and any("underpowered" in r for r in d.reasons)
    assert rev1(evidence(n_tier1_defined_ndcg=50)).verdict == "PASS"
    assert rev1(evidence(n_tier1_test=100, n_tier1_empty_pool=11)).verdict == "not_evaluable"
    assert rev1(evidence(max_empty_pool_share=0.15, n_tier1_empty_pool=15)).verdict == "PASS"
    assert rev1(evidence(max_empty_pool_share=0.15, n_tier1_empty_pool=16)).verdict == (
        "not_evaluable"
    )
    for ranker in ("rrf", "model", "masked"):
        cov = {"rrf": 0.97, "model": 0.96, "masked": 0.99} | {ranker: 0.949}
        assert rev1(evidence(coverage=cov)).verdict == "not_evaluable"
    assert rev1(evidence(coverage={"rrf": 0.95, "model": 0.95, "masked": 0.95})).verdict == "PASS"


def test_not_evaluable_beats_fail() -> None:
    d = rev1(evidence(n_tier1_defined_ndcg=10, tier1_ndcg=stat(-0.1, -0.2, 0.0)))
    assert d.verdict == "not_evaluable" and d.t1_strict is False


@pytest.mark.parametrize("which", ["tier1_ndcg", "tier1_mrr", "tier2_ndcg", "tier2_mrr"])
def test_an_undefined_delta_is_not_evaluable(which: str) -> None:
    d = rev1(evidence(**{which: None}))
    assert d.verdict == "not_evaluable"
    assert any("undefined" in r for r in d.reasons)


def test_an_undefined_tier2_positive_delta_still_blocks_even_if_no_harm_is_defined() -> None:
    # t2_no_harm is None as soon as one Tier 2 delta is missing
    assert rev1(evidence(tier2_mrr=None)).t2_no_harm is None


# ------------------------------------------------------------------------- scope: the fallback
def test_fallback_profile_keeps_the_table_result_as_evidence_only() -> None:
    d = rev1(evidence(), serving="rrf_fallback")
    assert d.verdict == "rrf_fallback" and d.serving == "rrf_fallback"
    assert d.evidence_verdict == "PASS"
    failing = rev1(evidence(tier1_mrr=stat(0.047, -0.037, 0.128)), serving="rrf_fallback")
    assert failing.verdict == "rrf_fallback" and failing.evidence_verdict == "FAIL"
    flagged = rev1(evidence(masked_ndcg=stat(-0.016, -0.043, 0.011)), serving="rrf_fallback")
    assert flagged.evidence_verdict == "CONDITIONAL"
    unrun = rev1(evidence(model_run=False), serving="rrf_fallback")
    assert unrun.evidence_verdict == "not_evaluable" and unrun.verdict == "rrf_fallback"


def test_serving_fallback_exists_only_under_rev1_and_unknown_rules_are_refused() -> None:
    with pytest.raises(ValueError, match="rev1"):
        decide_profile(evidence(), RULE_ADR_0009, serving="rrf_fallback")
    with pytest.raises(ValueError, match="unknown G3 rule"):
        decide_profile(evidence(), "adr-9999")


def test_adr_0009_decisions_keep_their_historical_json_shape() -> None:
    old = decision_to_json(decide_profile(evidence()))
    assert set(old) == {"t1_strict", "t2_positive", "t2_strong", "rule_relearning", "verdict",
                        "reasons"}  # fmt: skip
    new = decision_to_json(rev1(evidence()))
    assert set(new) == set(old) | {"t2_no_harm", "tier2_note", "serving"}
    fb = decision_to_json(rev1(evidence(), serving="rrf_fallback"))
    assert set(fb) == set(new) | {"evidence_verdict"}
    assert fb["verdict"] == "rrf_fallback"


def test_adr_0009_rule_is_unchanged_and_the_default() -> None:
    assert decide_profile(evidence(tier2_ndcg=stat(-0.01, -0.05, 0.03))).verdict == "FAIL"
    assert decide_profile(evidence(tier2_ndcg=T2_OK, tier2_mrr=T2_OK)).verdict == "CONDITIONAL"
    assert decide_profile(evidence(), RULE_ADR_0009) == decide_profile(evidence())


# ------------------------------------------------------------------------------------- G3
def test_g3_rev1_is_over_the_shipped_profiles_only() -> None:
    verdicts: Any = {
        "sensor_anomaly_debug": "PASS",
        "training_data_mining": "PASS",
        "scene_discovery": "rrf_fallback",
        "sim_config_match": "rrf_fallback",
    }
    shipped = ["sensor_anomaly_debug", "training_data_mining"]
    assert decide_g3(verdicts, shipped) == "pass"
    assert decide_g3({**verdicts, "training_data_mining": "FAIL"}, shipped) == "fail"
    assert decide_g3({**verdicts, "training_data_mining": "CONDITIONAL"}, shipped) == "conditional"
    assert decide_g3({**verdicts, "training_data_mining": "not_evaluable"}, shipped) == (
        "not_evaluable"
    )
    assert decide_g3({**verdicts, "sensor_anomaly_debug": "FAIL",
                      "training_data_mining": "not_evaluable"}, shipped) == "fail"  # fmt: skip
    assert decide_g3(verdicts, []) == "not_evaluable"  # nothing shipped, nothing decided
    assert (
        decide_g3({"sensor_anomaly_debug": "PASS"}, shipped) == "not_evaluable"
    )  # missing verdict


def test_g3_without_a_scope_is_the_original_conjunction() -> None:
    assert decide_g3({"a": "PASS", "b": "PASS"}) == "pass"
    assert decide_g3({"a": "PASS", "b": "FAIL"}) == "fail"
    assert decide_g3({}) == "not_evaluable"


# ----------------------------------------------------------------- the final run, from deltas
def _report(**per_profile: dict[str, Any]) -> dict[str, Any]:
    """A minimal stored report: only the keys ``evidence_from_report`` reads."""

    def delta(m: float, lo: float, hi: float) -> dict[str, Any]:
        return {"mean": m, "ci95": [lo, hi], "n_queries": 100, "n_clusters": 80}

    def block(t1: tuple[Any, Any], t2: tuple[Any, Any], masked: tuple[Any, Any]) -> dict[str, Any]:
        return {
            "n": {
                "tier1_test": 100,
                "tier1_defined_ndcg": 90,
                "empty_pool_tier1": 0,
                "empty_pool": 0,
            },
            "mask_empty": False,
            "tier1": {
                "model": {},
                "masked": {},
                "delta": {"ndcg@10": delta(*t1[0]), "mrr": delta(*t1[1])},
                "masked_delta": {"ndcg@10": delta(*masked[0]), "mrr": delta(*masked[1])},
            },
            "tier2": {
                "delta": {"ndcg@10": delta(*t2[0]), "mrr": delta(*t2[1])},
                "coverage": {k: {"top10_coverage": 1.0} for k in ("rrf", "model", "masked")},
            },
        }

    # ADR-0012 evidence table (final run p3-eval-cf330fdf543c)
    quality = {
        "sensor_anomaly_debug": block(
            ((0.1103, 0.0587, 0.1596), (0.1254, 0.0455, 0.1976)),
            ((0.0003, -0.0518, 0.0542), (-0.0257, -0.1236, 0.0716)),
            ((0.0834, 0.0339, 0.1313), (0.0799, -0.0032, 0.1551)),
        ),
        "training_data_mining": block(
            ((0.1481, 0.1330, 0.1625), (0.2843, 0.2387, 0.3305)),
            ((0.0154, -0.0239, 0.0597), (0.0150, -0.0620, 0.1257)),
            ((0.0473, 0.0340, 0.0605), (0.1688, 0.1222, 0.2162)),
        ),
        "scene_discovery": block(
            ((0.1533, 0.1106, 0.1996), (0.0470, -0.0366, 0.1284)),
            ((0.0448, 0.0077, 0.0830), (-0.0138, -0.0842, 0.0531)),
            ((0.0953, 0.0584, 0.1332), (0.0158, -0.0612, 0.0882)),
        ),
        "sim_config_match": block(
            ((0.0806, 0.0450, 0.1190), (0.0388, 0.0115, 0.0728)),
            ((0.0009, -0.0638, 0.0660), (-0.0620, -0.2147, 0.0614)),
            ((-0.0160, -0.0425, 0.0106), (0.0105, -0.0209, 0.0422)),
        ),
    }
    return {
        "quality": quality,
        "settings": {"min_queries": 50, "min_coverage": 0.95, "max_empty_pool_share": 0.15},
    }


SHIPPED = ["sensor_anomaly_debug", "training_data_mining"]
FALLBACK = ["scene_discovery", "sim_config_match"]


def test_the_final_run_gives_the_adr_hand_computed_rev1_verdicts() -> None:
    out = rederive(_report(), RULE_REV1, shipped=SHIPPED, fallback=FALLBACK)
    anomaly, mining = out["sensor_anomaly_debug"], out["training_data_mining"]
    scene, sim = out["scene_discovery"], out["sim_config_match"]
    assert (anomaly["verdict"], anomaly["t1_strict"], anomaly["t2_no_harm"]) == ("PASS", True, True)
    assert anomaly["rule_relearning"] is False
    assert (mining["verdict"], mining["t1_strict"], mining["t2_no_harm"]) == ("PASS", True, True)
    assert mining["tier2_note"] == "Tier 2 weak (positive means, CIs include 0)"
    assert mining["tier2_note"] in mining["reasons"]
    assert scene["verdict"] == "rrf_fallback" and scene["evidence_verdict"] == "FAIL"
    assert scene["t1_strict"] is False  # MRR lower bound -0.0366
    assert sim["verdict"] == "rrf_fallback" and sim["evidence_verdict"] == "CONDITIONAL"
    assert sim["rule_relearning"] is True and sim["t2_no_harm"] is True
    assert out["g3"] == "pass"
    assert {n: out[n]["serving"] for n in out if n != "g3"} == {
        "sensor_anomaly_debug": "model",
        "training_data_mining": "model",
        "scene_discovery": "rrf_fallback",
        "sim_config_match": "rrf_fallback",
    }


def test_the_final_run_under_adr_0009_is_the_stored_fail() -> None:
    out = rederive(_report(), RULE_ADR_0009)
    assert out["g3"] == "fail"
    assert out["training_data_mining"]["verdict"] == "CONDITIONAL"
    assert out["sensor_anomaly_debug"]["verdict"] == "FAIL"  # Tier 2 MRR mean -0.0257
    assert "t2_no_harm" not in out["sensor_anomaly_debug"]


def test_rederive_requires_a_complete_partition_under_rev1() -> None:
    with pytest.raises(ValueError, match="neither shipped nor rrf_fallback"):
        rederive(_report(), RULE_REV1, shipped=SHIPPED, fallback=["scene_discovery"])
    with pytest.raises(ValueError, match="both shipped and fallback"):
        rederive(_report(), RULE_REV1, shipped=[*SHIPPED, "scene_discovery"], fallback=FALLBACK)
    with pytest.raises(ValueError, match="unknown G3 rule"):
        rederive(_report(), "adr-9999")


def test_rederive_margin_is_applied_to_every_profile() -> None:
    out = rederive(_report(), RULE_REV1, shipped=SHIPPED, fallback=FALLBACK, t2_ci_upper_min=0.06)
    # the anomaly Tier 2 NDCG upper bound is +0.0542 < 0.06 -> harm guard fails
    assert out["sensor_anomaly_debug"]["verdict"] == "FAIL"
    assert out["g3"] == "fail"


def test_stored_rule_defaults_to_adr_0009() -> None:
    assert stored_rule({}) == RULE_ADR_0009
    assert stored_rule({"g3_rule": RULE_REV1}) == RULE_REV1
    with pytest.raises(ValueError, match="unknown g3_rule"):
        stored_rule({"g3_rule": "adr-9999"})
