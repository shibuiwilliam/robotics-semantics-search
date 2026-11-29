"""The ADR-0012 additions of ``ltr/_eval/gate.py``: rule in force, scope, approved deviations."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.report import quality_digest
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1
from robosearch.ltr.ship import GATE_TARGET_IDS, ShipConfig, load_ship_config

from .test_eval_rev1_report import _legacy_report, _rev1_report  # pyright: ignore[reportPrivateUsage]
from .test_latency_support import bound_ship, with_good_latency

pytestmark = pytest.mark.unit

SHIP = load_ship_config()
SHIPPED = ("sensor_anomaly_debug", "training_data_mining")
FALLBACK = ("scene_discovery", "sim_config_match")
REV1_ENV = {gate.RULE_ENV: RULE_REV1}


@pytest.fixture(scope="module")
def legacy() -> dict[str, Any]:
    return _legacy_report()


@pytest.fixture(scope="module")
def rev1() -> dict[str, Any]:
    return _rev1_report()


# ------------------------------------------------------------------------------ rule in force
def test_a_legacy_report_is_read_under_adr_0009_unless_the_environment_says_otherwise(
    legacy: dict[str, Any],
) -> None:
    assert gate.rule_in_force(legacy, {}) == RULE_ADR_0009
    assert gate.rule_in_force(legacy, {gate.RULE_ENV: ""}) == RULE_ADR_0009
    assert gate.rule_in_force(legacy, REV1_ENV) == RULE_REV1
    assert gate.rule_in_force(legacy, {gate.RULE_ENV: RULE_ADR_0009}) == RULE_ADR_0009


def test_a_report_with_a_rule_is_never_read_under_another_one(rev1: dict[str, Any]) -> None:
    assert gate.rule_in_force(rev1, {}) == RULE_REV1
    assert gate.rule_in_force(rev1, REV1_ENV) == RULE_REV1
    with pytest.raises(gate.GateRuleError, match="never read under another rule"):
        gate.rule_in_force(rev1, {gate.RULE_ENV: RULE_ADR_0009})
    with pytest.raises(gate.GateRuleError, match="effective"):
        gate.effective_report({**rev1}, {gate.RULE_ENV: "effective"})


def test_an_unknown_rule_in_the_environment_is_refused(legacy: dict[str, Any]) -> None:
    with pytest.raises(gate.GateRuleError, match="not a rule"):
        gate.rule_in_force(legacy, {gate.RULE_ENV: "adr-9999"})


# ------------------------------------------------------------------------- effective report
def test_effective_report_derives_decisions_under_the_rule_in_force(
    legacy: dict[str, Any],
) -> None:
    same = gate.effective_report(legacy, {})
    assert same["decisions"] == legacy["decisions"]  # adr-0009: unchanged
    view = gate.effective_report(legacy, REV1_ENV)
    assert view["decisions"]["scene_discovery"]["verdict"] == "rrf_fallback"
    assert view["decisions"]["sensor_anomaly_debug"]["verdict"] == "PASS"
    assert view["quality"]["scene_discovery"]["targets"]["ndcg@10"]["ranker"] == "rrf"
    assert view["quality"]["sensor_anomaly_debug"]["targets"]["mrr"]["ranker"] == "model"
    assert legacy["decisions"]["scene_discovery"]["verdict"] != "rrf_fallback"  # input untouched
    assert "ranker" not in legacy["quality"]["scene_discovery"]["targets"]["ndcg@10"]


def test_effective_report_of_a_rev1_report_is_the_report(rev1: dict[str, Any]) -> None:
    view = gate.effective_report(rev1, {})
    assert view["decisions"] == rev1["decisions"]
    assert view["quality"] == rev1["quality"]


# ------------------------------------------------------------------------------- the scope
def test_shipped_profiles_must_pass_and_fallback_profiles_must_serve_rrf(
    rev1: dict[str, Any],
) -> None:
    for p in SHIPPED + FALLBACK:
        assert gate.check_profile_scope(rev1, p, {}, SHIP) is None, p
    assert gate.check_g3_overall(rev1, {}) is None


def test_a_failing_shipped_profile_does_not_pass_the_gate(rev1: dict[str, Any]) -> None:
    bad = copy.deepcopy(rev1)
    bad["decisions"]["sensor_anomaly_debug"]["verdict"] = "FAIL"
    bad["decisions"]["g3"] = "fail"
    msg = gate.check_profile_scope(bad, "sensor_anomaly_debug", {}, SHIP)
    assert msg is not None and "FAIL" in msg
    assert gate.check_g3_overall(bad, {}) is not None


def test_a_fallback_verdict_is_not_a_model_pass(rev1: dict[str, Any]) -> None:
    msg = gate.check_verdict(rev1, "scene_discovery", {})
    assert msg is not None and "rrf_fallback" in msg
    # but the scope check accepts it, because serving skips the model
    assert gate.check_profile_scope(rev1, "scene_discovery", {}, SHIP) is None


def test_the_fallback_check_reads_the_ship_config() -> None:
    assert gate.check_fallback_not_served("scene_discovery", SHIP) is None
    msg = gate.check_fallback_not_served("sensor_anomaly_debug", SHIP)
    assert msg is not None and "shipped" in msg
    all_shipped = ShipConfig.model_validate(
        {
            **SHIP.model_dump(mode="json"),
            "shipped_model_profiles": [
                "sensor_anomaly_debug",
                "training_data_mining",
                "scene_discovery",
                "sim_config_match",
            ],
            "rrf_fallback_profiles": {},
            "approved_deviations": [],
            "approved_on": None,
        }
    )
    msg = gate.check_fallback_not_served("scene_discovery", all_shipped)
    assert msg is not None and "shipped" in msg


def test_a_fallback_decision_whose_ship_entry_is_missing_fails(rev1: dict[str, Any]) -> None:
    swapped = ShipConfig.model_validate(
        {
            **SHIP.model_dump(mode="json"),
            "shipped_model_profiles": [
                "scene_discovery",
                "training_data_mining",
                "sensor_anomaly_debug",
            ],
            "rrf_fallback_profiles": {"sim_config_match": {"reason": "x"}},
        }
    )
    msg = gate.check_profile_scope(rev1, "scene_discovery", {}, swapped)
    assert msg is not None and "shipped" in msg


def test_adr_0009_scope_is_the_old_check(legacy: dict[str, Any]) -> None:
    view = gate.effective_report(legacy, {})
    for p in SHIPPED + FALLBACK:
        assert gate.check_profile_scope(view, p, {}, SHIP) == gate.check_verdict(view, p, {})


def test_conditional_is_still_accepted_only_by_name(rev1: dict[str, Any]) -> None:
    cond = copy.deepcopy(rev1)
    cond["decisions"]["training_data_mining"]["verdict"] = "CONDITIONAL"
    cond["decisions"]["g3"] = "conditional"
    msg = gate.check_profile_scope(cond, "training_data_mining", {}, SHIP)
    assert msg is not None and "ROBOSEARCH_G3_ACCEPT_CONDITIONAL=training_data_mining" in msg
    assert gate.check_g3_overall(cond, {}) is not None
    env = {gate.ACCEPT_CONDITIONAL_ENV: "training_data_mining"}
    assert gate.check_profile_scope(cond, "training_data_mining", env, SHIP) is None
    assert gate.check_g3_overall(cond, env) is None  # fallback profiles are not pending


def test_g3_overall_conditional_ignores_fallback_profiles(rev1: dict[str, Any]) -> None:
    cond = copy.deepcopy(rev1)
    cond["decisions"]["g3"] = "conditional"  # no shipped profile is CONDITIONAL
    assert gate.check_g3_overall(cond, {}) is None
    assert gate.check_g3_overall({**cond, "decisions": {**cond["decisions"], "g3": "fail"}},
                                 {}) is not None  # fmt: skip


# ----------------------------------------------------------------------- approved deviations
APPROVED_TARGETS = (
    ("sensor_anomaly_debug", "recall_episode@50"),
    ("sim_config_match", "param_error"),
    ("sensor_anomaly_debug", "mrr"),
    ("training_data_mining", "diversity_gain"),
    ("scene_discovery", "ndcg@10"),
)
NOT_APPROVED_LATENCY = ("scene_discovery", "sensor_anomaly_debug", "sim_config_match")


def _target_report(profile: str, target: str, status: str) -> dict[str, Any]:
    quality = {profile: {"targets": {target: {"status": status}}}}
    return {"quality": quality, "decisions": {}, "quality_digest": quality_digest(quality, {})}


def _approved_for(report: dict[str, Any], rule: str = RULE_REV1) -> frozenset[str]:
    """The committed approvals, with ``report`` standing for the evidence run."""
    return gate.approved_deviations(rule, bound_ship(report), report)


def test_approved_deviations_come_from_the_ship_config_under_rev1_only() -> None:
    report = _target_report("scene_discovery", "ndcg@10", "not_met")
    assert _approved_for(report) == {f"{p}:{t}" for p, t in APPROVED_TARGETS}
    assert _approved_for(report, RULE_ADR_0009) == frozenset()
    assert gate.approved_deviations(RULE_REV1, None, report) == frozenset()


@pytest.mark.parametrize("status", ["unattainable_on_corpus", "not_met"])
@pytest.mark.parametrize(("profile", "target"), APPROVED_TARGETS)
def test_an_approved_id_accepts_a_deviation_and_nothing_else_does(
    profile: str, target: str, status: str
) -> None:
    rep = _target_report(profile, target, status)
    before = copy.deepcopy(rep)
    approved = _approved_for(rep)
    assert gate.check_target(rep, profile, target, {}, approved) is None
    assert rep == before  # accepting never rewrites the status
    # without the approval (none given, or the old rule) the same item stays red
    assert gate.check_target(rep, profile, target, {}) is not None
    old = _approved_for(rep, RULE_ADR_0009)
    assert gate.check_target(rep, profile, target, {}, old) is not None


def test_corrupted_rate_is_not_covered_by_any_approval() -> None:
    rep = _target_report("training_data_mining", "corrupted_rate", "not_met")
    approved = _approved_for(rep)
    assert approved  # the report is the evidence; the id itself is what is not approved
    msg = gate.check_target(rep, "training_data_mining", "corrupted_rate", {}, approved)
    assert msg is not None
    assert "ROBOSEARCH_G3_ACCEPT_DEVIATIONS=training_data_mining:corrupted_rate" in msg


def test_the_environment_still_accepts_in_addition_to_the_approved_ids() -> None:
    rep = _target_report("training_data_mining", "corrupted_rate", "not_met")  # not approved
    approved = _approved_for(rep)
    env = {gate.ACCEPT_DEVIATIONS_ENV: "training_data_mining:corrupted_rate"}
    assert gate.check_target(rep, "training_data_mining", "corrupted_rate", env, approved) is None


@pytest.mark.parametrize(("profile", "target"), APPROVED_TARGETS)
def test_an_approval_never_accepts_a_not_evaluable_target(profile: str, target: str) -> None:
    rep = _target_report(profile, target, "not_evaluable")
    approved = _approved_for(rep)
    assert gate.check_target(rep, profile, target, {}, approved) is not None


@pytest.mark.parametrize("status", ["not_met", "unattainable_on_corpus", "not_evaluable"])
def test_the_committed_approvals_cover_no_latency_or_dtw_item(status: str) -> None:
    """A VALID latency block that misses its budget stays red with the committed ship config."""
    rep = with_good_latency(_rev1_report())
    for p in NOT_APPROVED_LATENCY:
        rep["latency"][p].update(status=status, p95=10_000.0)
    rep["latency"]["sensor_anomaly_debug"].update(dtw_status=status, dtw_p95_ms=10_000.0)
    approved = _approved_for(rep)
    assert approved
    for p in NOT_APPROVED_LATENCY:
        assert gate.check_latency(rep, p, {}, approved) is not None, p
    assert gate.check_dtw(rep, {}, approved) is not None


@pytest.mark.parametrize("status", ["met", "not_met", "unattainable_on_corpus"])
@pytest.mark.parametrize("valid", [False, None, "true"])
def test_no_approval_of_any_id_rescues_an_invalid_latency_measurement(
    valid: object, status: str
) -> None:
    rep = {
        "latency": {
            p: {"latency_valid": valid, "status": status, "dtw_status": status}
            for p in NOT_APPROVED_LATENCY
        }
    }
    everything = GATE_TARGET_IDS
    env = {gate.ACCEPT_DEVIATIONS_ENV: ",".join(sorted(everything))}
    for p in NOT_APPROVED_LATENCY:
        assert "quiet machine" in (gate.check_latency(rep, p, env, everything) or ""), p
    assert "quiet machine" in (gate.check_dtw(rep, env, everything) or "")


def test_an_approval_cannot_accept_an_invalid_latency_block(rev1: dict[str, Any]) -> None:
    approved = frozenset({"sim_config_match:latency_p95", "sensor_anomaly_debug:dtw_200"})
    rep = with_good_latency(rev1)
    rep["latency"]["sim_config_match"].update(latency_valid=False, status="not_met", p95=500.0)
    rep["latency"]["sensor_anomaly_debug"].update(
        latency_valid=False, dtw_status="not_met", dtw_p95_ms=500.0
    )
    msg = gate.check_latency(rep, "sim_config_match", {}, approved)
    assert msg is not None and "quiet machine" in msg
    assert "quiet machine" in (gate.check_dtw(rep, {}, approved) or "")
    # with a valid block an approved id does accept the deviation
    rep["latency"]["sim_config_match"]["latency_valid"] = True
    assert gate.check_latency(rep, "sim_config_match", {}, approved) is None
    rep["latency"]["sensor_anomaly_debug"]["latency_valid"] = True
    assert gate.check_dtw(rep, {}, approved) is None


def test_a_missing_latency_block_is_red_for_fallback_profiles_too(rev1: dict[str, Any]) -> None:
    assert rev1["latency"] == {}
    for p in ("scene_discovery", "sim_config_match", "sensor_anomaly_debug"):
        assert "quiet machine" in (gate.check_latency(rev1, p, {}) or "")
    assert "quiet machine" in (gate.check_dtw(rev1, {}) or "")


def test_the_fallback_targets_of_the_view_are_the_rrf_ones(legacy: dict[str, Any]) -> None:
    view = gate.effective_report(legacy, REV1_ENV)
    scene = view["quality"]["scene_discovery"]["targets"]["ndcg@10"]
    assert scene["value"] == legacy["quality"]["scene_discovery"]["targets"]["ndcg@10"]["rrf_value"]
    assert (
        scene["model_value"] == legacy["quality"]["scene_discovery"]["targets"]["ndcg@10"]["value"]
    )
