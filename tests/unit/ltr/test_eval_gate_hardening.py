"""The G3 gate trusts no summary flag: latency provenance (M1), committed settings (M2), approvals
bound to their evidence (M3) and the Tier 2 harm annotation. Every case here passed the gate (or
contradicted itself) before the fix.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.config import T2NoHarmConfig
from robosearch.ltr._eval.fsio import canonical_json
from robosearch.ltr._eval.latency_gate import (
    FALLBACK_RERANKER_LABEL,
    GATED_LATENCY_PROFILES,
    MODEL_RERANKER_LABEL,
    NO_MODEL_RERANKER_LABEL,
    expected_query_count,
)
from robosearch.ltr._eval.report import quality_digest, validate_report
from robosearch.ltr._eval.verdict import (
    RULE_ADR_0009,
    RULE_REV1,
    T2_NOTE_HARM,
    DeltaStat,
    decide_profile,
)
from robosearch.ltr.evaluation import derive_verdict, rederive_decisions
from robosearch.ltr.ship import GATE_TARGET_IDS, ShipConfig

from .test_eval_rev1_report import _legacy_report, _rev1_report  # pyright: ignore[reportPrivateUsage]
from .test_eval_verdict_rev1 import evidence
from .test_latency_support import (
    ALL_PROFILES,
    CFG,
    SHIP,
    bound_ship,
    good_block,
    model_sha,
    with_good_latency,
)

pytestmark = pytest.mark.unit

ANOMALY = "sensor_anomaly_debug"
MINING = "training_data_mining"
SCENE = "scene_discovery"
EVERYTHING = {gate.ACCEPT_DEVIATIONS_ENV: ",".join(sorted(GATE_TARGET_IDS))}


@pytest.fixture(scope="module")
def rev1() -> dict[str, Any]:
    return with_good_latency(_rev1_report())


def _with_block(report: dict[str, Any], profile: str, **over: Any) -> dict[str, Any]:
    out = copy.deepcopy(report)
    out["latency"][profile] = good_block(out, profile, **over)
    return out


def _item_failures(report: dict[str, Any], profile: str) -> list[str | None]:
    """The latency items of ``profile``, with EVERY deviation id accepted both ways."""
    found = [gate.check_latency(report, profile, EVERYTHING, GATE_TARGET_IDS)]
    if profile == ANOMALY:
        found.append(gate.check_dtw(report, EVERYTHING, GATE_TARGET_IDS))
    return found


def _assert_rejected(report: dict[str, Any], profile: str, needle: str) -> None:
    for message in _item_failures(report, profile):
        assert message is not None and needle in message, message


# ----------------------------------------------------------------------------- M1: provenance
def test_an_evidential_block_closes_every_latency_item(rev1: dict[str, Any]) -> None:
    for profile in GATED_LATENCY_PROFILES:
        assert gate.check_latency(rev1, profile, {}) is None, profile
    assert gate.check_dtw(rev1, {}) is None
    assert gate.check_latency_provenance(rev1, MINING, {}) is None


@pytest.mark.parametrize("profile", GATED_LATENCY_PROFILES)
def test_a_one_query_block_is_rejected(rev1: dict[str, Any], profile: str) -> None:
    """The reviewer's reproduction: one query timed 100 times, valid and under budget."""
    one = _with_block(rev1, profile, n_queries=1, n_passes=100, n_samples=100)
    _assert_rejected(one, profile, "n_queries is 1 but the report has")


@pytest.mark.parametrize("delta", [-1, 1])
def test_n_queries_must_equal_the_report_counts_exactly(rev1: dict[str, Any], delta: int) -> None:
    n = rev1["latency"][ANOMALY]["n_queries"] + delta
    off = _with_block(rev1, ANOMALY, n_queries=n, n_passes=2, n_samples=2 * n)
    _assert_rejected(off, ANOMALY, "n_queries")


def test_only_tier1_plan_errors_reduce_the_expected_query_count(rev1: dict[str, Any]) -> None:
    report = copy.deepcopy(rev1)
    n = report["quality"][ANOMALY]["n"]
    total = n["tier1_test"] + n["tier2"]
    report["quality"][ANOMALY]["dropped_queries"] = [
        {"id": "a", "tier": 1, "reason": "plan_error: no text"},
        {"id": "b", "tier": 1, "reason": "plan_error: ValueError"},
        {"id": "c", "tier": 1, "reason": "empty_pool"},
        {"id": "d", "tier": 1, "reason": "search_error: RuntimeError"},
        {"id": "e", "tier": 1, "reason": "ndcg_undefined: no gain in the pool"},
        {"id": "f", "tier": 2, "reason": "plan_error: x"},  # the latency run times every Tier 2
    ]
    got = expected_query_count(report, ANOMALY)
    assert got is not None and got[0] == total - 2
    assert gate.check_latency(report, ANOMALY, {}) is not None  # the block still holds ``total``
    report["latency"][ANOMALY] = good_block(report, ANOMALY)
    assert report["latency"][ANOMALY]["n_queries"] == total - 2
    assert gate.check_latency(report, ANOMALY, {}) is None


def test_a_report_without_query_counts_cannot_be_matched(rev1: dict[str, Any]) -> None:
    report = copy.deepcopy(rev1)
    del report["quality"][SCENE]["dropped_queries"]
    _assert_rejected(report, SCENE, "records no query counts")


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"n_passes": 1}, "full passes"),
        ({"n_samples": 99}, "full passes"),
        ({"n_passes": None}, "full passes"),
        ({"limit_per_profile": 5}, "limited run"),
    ],
)
def test_the_protocol_sample_counts_and_no_limit_are_required(
    rev1: dict[str, Any], over: dict[str, Any], needle: str
) -> None:
    _assert_rejected(_with_block(rev1, SCENE, **over), SCENE, needle)


@pytest.mark.parametrize(
    ("profile", "label"),
    [
        (SCENE, MODEL_RERANKER_LABEL),  # a fallback profile timed with its model
        ("sim_config_match", MODEL_RERANKER_LABEL),
        (ANOMALY, FALLBACK_RERANKER_LABEL),  # a shipped profile timed on the RRF path
        (ANOMALY, NO_MODEL_RERANKER_LABEL),
        (ANOMALY, None),
        (SCENE, NO_MODEL_RERANKER_LABEL),
    ],
)
def test_the_wrong_reranker_label_is_rejected(
    rev1: dict[str, Any], profile: str, label: str | None
) -> None:
    _assert_rejected(_with_block(rev1, profile, reranker=label), profile, "reranker is")


@pytest.mark.parametrize(
    ("profile", "over", "needle"),
    [
        (ANOMALY, {"served_model_sha256": "f" * 64}, "not the model the report evaluated"),
        (ANOMALY, {"served_model_sha256": None}, "not the model the report evaluated"),
        (ANOMALY, {"served_model_sha256": model_sha(MINING)}, "not the model"),
        (SCENE, {"served_model_sha256": model_sha(SCENE)}, "timed with a served model"),
        (ANOMALY, {"ship_config_sha256": "0" * 64}, "ship_config_sha256"),
        (SCENE, {"ship_config_sha256": None}, "ship_config_sha256"),
        (SCENE, {"target_ms": 1e9}, "target_ms"),
        (SCENE, {"target_ms": None}, "target_ms"),
        (ANOMALY, {"dtw_target_ms": 1e9}, "dtw_target_ms"),
        (ANOMALY, {"dtw_target_ms": None}, "dtw_target_ms"),
    ],
)
def test_model_ship_and_budgets_are_checked(
    rev1: dict[str, Any], profile: str, over: dict[str, Any], needle: str
) -> None:
    _assert_rejected(_with_block(rev1, profile, **over), profile, needle)


@pytest.mark.parametrize(
    "key", ["served_model_sha256", "ship_config_sha256", "reranker", "target_ms", "n_queries"]
)
def test_a_block_that_omits_a_provenance_key_is_rejected(rev1: dict[str, Any], key: str) -> None:
    for profile in (ANOMALY, SCENE):
        report = copy.deepcopy(rev1)
        del report["latency"][profile][key]
        assert gate.check_latency(report, profile, {}) is not None, (profile, key)


def test_a_served_profile_needs_a_model_in_the_report(rev1: dict[str, Any]) -> None:
    report = copy.deepcopy(rev1)
    report["inputs"]["models"][ANOMALY]["sha256"] = None
    report["latency"][ANOMALY]["served_model_sha256"] = None
    _assert_rejected(report, ANOMALY, "records no model sha256")


@pytest.mark.parametrize("load", [2.0001, 14.6, None, "1.0", float("nan"), -1.0, True])
def test_load_avg_start_is_checked_even_when_the_block_says_valid(
    rev1: dict[str, Any], load: object
) -> None:
    for profile in GATED_LATENCY_PROFILES:
        bad = _with_block(rev1, profile, load_avg_start=load, latency_valid=True)
        _assert_rejected(bad, profile, "quiet machine")


def test_a_load_exactly_at_the_limit_is_valid(rev1: dict[str, Any]) -> None:
    assert CFG.latency.max_load_avg_start == 2.0
    edge = _with_block(rev1, SCENE, load_avg_start=2.0)
    assert gate.check_latency(edge, SCENE, {}) is None


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"p95": 300.0}, "status is 'met'"),  # the scene target is strict: < 300
        ({"p95": 5000.0}, "status is 'met'"),
        ({"p95": None}, "nothing was measured"),
        ({"status": "unattainable_on_corpus"}, "status is"),
        ({"status": "not_met"}, "status is 'not_met'"),
    ],
)
def test_the_status_must_follow_from_the_p95(
    rev1: dict[str, Any], over: dict[str, Any], needle: str
) -> None:
    _assert_rejected(_with_block(rev1, SCENE, **over), SCENE, needle)


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"dtw_p95_ms": 250.0}, "dtw_status is 'met'"),
        ({"dtw_p95_ms": None}, "nothing was measured"),
        ({"n_dtw_samples": 0}, "no DTW query was timed"),
    ],
)
def test_the_dtw_status_must_follow_from_samples_and_budget(
    rev1: dict[str, Any], over: dict[str, Any], needle: str
) -> None:
    message = gate.check_dtw(_with_block(rev1, ANOMALY, **over), EVERYTHING, GATE_TARGET_IDS)
    assert message is not None and needle in message, message


def test_a_valid_miss_is_still_accepted_only_by_name(rev1: dict[str, Any]) -> None:
    slow = _with_block(rev1, SCENE, p95=400.0, status="not_met")
    assert gate.check_latency(slow, SCENE, {}) is not None
    env = {gate.ACCEPT_DEVIATIONS_ENV: f"{SCENE}:latency_p95"}
    assert gate.check_latency(slow, SCENE, env) is None


def test_the_partition_comes_from_the_committed_ship_config_not_the_report(
    rev1: dict[str, Any],
) -> None:
    """A report whose own ship block ships the scene profile does not change what is expected."""
    report = copy.deepcopy(rev1)
    report["ship"]["shipped_model_profiles"] = list(ALL_PROFILES)
    report["ship"]["rrf_fallback_profiles"] = []
    report["latency"][SCENE] = good_block(
        report, SCENE, reranker=MODEL_RERANKER_LABEL, served_model_sha256=model_sha(SCENE)
    )
    assert gate.check_latency(report, SCENE, {}) is not None


def test_under_adr_0009_every_profile_serves_its_model_and_needs_no_ship_hash() -> None:
    legacy = with_good_latency(_legacy_report(), rule=RULE_ADR_0009)
    for profile in GATED_LATENCY_PROFILES:
        assert gate.check_latency(legacy, profile, {}) is None, profile
    # the same blocks are no evidence under rev1 (scene must run on the RRF path)
    env = {gate.RULE_ENV: RULE_REV1}
    assert gate.check_latency(legacy, SCENE, env) is not None


@pytest.mark.parametrize(
    ("over", "needle"),
    [
        ({"n_queries": 1, "n_passes": 100, "n_samples": 100}, "n_queries"),
        ({"reranker": FALLBACK_RERANKER_LABEL}, "reranker is"),
        ({"served_model_sha256": "e" * 64}, "not the model"),
    ],
)
def test_the_mining_block_must_match_the_report_too(
    rev1: dict[str, Any], over: dict[str, Any], needle: str
) -> None:
    message = gate.check_latency_provenance(_with_block(rev1, MINING, **over), MINING, {})
    assert message is not None and needle in message


def test_the_mining_block_needs_no_quiet_host_but_must_exist(rev1: dict[str, Any]) -> None:
    busy = _with_block(rev1, MINING, latency_valid=False, load_avg_start=9.0)
    assert gate.check_latency_provenance(busy, MINING, {}) is None  # no target, no validity gate
    del busy["latency"][MINING]
    assert gate.check_latency_provenance(busy, MINING, {}) is not None


# --------------------------------------------------------------------- M2: committed settings
def _tampered(report: dict[str, Any], **settings: Any) -> dict[str, Any]:
    """``report`` with other settings, its decisions re-derived under THOSE (self-consistent)."""
    out = copy.deepcopy(report)
    out["settings"].update(settings)
    out["decisions"] = rederive_decisions(out)
    out["quality_digest"] = quality_digest(out["quality"], out["decisions"])
    validate_report(out)
    return out


TAMPERED = [
    {"t2_no_harm_ci_upper_min": -1.0},
    {"t2_no_harm_ci_upper_min": -1e-9},
    {"t2_no_harm_ci_upper_min": 0.5},
    {"min_queries": 1},
    {"min_coverage": 0.0},
    {"max_empty_pool_share": 1.0},
    {"max_empty_pool_share": 0.1500001},
    {"relevance_threshold": 1},
    {"tau": 0.9},
    {"corrupt_stability_below": 0.0},
]


@pytest.mark.parametrize("change", TAMPERED, ids=[str(c) for c in TAMPERED])
def test_a_report_decided_with_other_settings_fails_the_gate(
    rev1: dict[str, Any], change: dict[str, Any]
) -> None:
    bad = _tampered(rev1, **change)
    [key] = change
    message = gate.check_report_settings(bad, {})
    assert message is not None and key in message
    with pytest.raises(gate.GateSettingsError, match=key):
        gate.effective_report(bad, {})


def test_the_margin_minus_one_reproduction(rev1: dict[str, Any]) -> None:
    """A shipped profile significantly worse on Tier 2 passed under a stored margin of -1.0."""
    harmed = copy.deepcopy(rev1)
    for metric in ("ndcg@10", "mrr"):
        harmed["quality"][ANOMALY]["tier2"]["delta"][metric].update(mean=-0.3, ci95=[-0.4, -0.2])
    lenient = _tampered(harmed, t2_no_harm_ci_upper_min=-1.0)
    assert lenient["decisions"][ANOMALY]["verdict"] == "PASS"  # what the stored report claims
    assert rederive_decisions(lenient) == lenient["decisions"]  # and it is self-consistent
    with pytest.raises(gate.GateSettingsError):
        gate.effective_report(lenient, {})
    honest = _tampered(harmed)
    view = gate.effective_report(honest, {})
    assert view["decisions"][ANOMALY]["verdict"] == "FAIL"


def test_the_committed_margin_must_be_exactly_zero(rev1: dict[str, Any]) -> None:
    loose = CFG.model_copy(update={"t2_no_harm": T2NoHarmConfig(ci_upper_min=-1.0)})
    message = gate.check_report_settings(rev1, {}, loose)
    assert message is not None and "exactly 0.0" in message
    with pytest.raises(gate.GateSettingsError):
        gate.effective_report(rev1, {}, cfg=loose)
    matching = _tampered(rev1, t2_no_harm_ci_upper_min=-1.0)  # report and config agree: still no
    assert gate.check_report_settings(matching, {}, loose) is not None


def test_a_rev1_report_must_record_the_margin_and_a_legacy_report_has_none(
    rev1: dict[str, Any],
) -> None:
    missing = copy.deepcopy(rev1)
    del missing["settings"]["t2_no_harm_ci_upper_min"]
    message = gate.check_report_settings(missing, {})
    assert message is not None and "missing" in message
    legacy = _legacy_report()
    for env in ({}, {gate.RULE_ENV: RULE_REV1}):
        assert gate.check_report_settings(legacy, env) is None
        gate.effective_report(legacy, env)


REMOVED = "<removed>"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("min_queries", REMOVED),
        ("min_queries", "50"),
        ("min_coverage", None),
        ("t2_no_harm_ci_upper_min", False),
    ],
)
def test_missing_or_mistyped_settings_fail(rev1: dict[str, Any], key: str, value: object) -> None:
    bad = copy.deepcopy(rev1)
    if value == REMOVED:
        del bad["settings"][key]
    else:
        bad["settings"][key] = value
    assert gate.check_report_settings(bad, {}) is not None


def test_no_verdict_file_is_written_for_other_settings(
    tmp_path: Path, rev1: dict[str, Any]
) -> None:
    path = tmp_path / "report.json"
    path.write_text(canonical_json(_tampered(rev1, min_queries=1)), encoding="utf-8")
    with pytest.raises(ValueError, match="committed settings"):
        derive_verdict(path, rule=RULE_REV1, write=True)
    assert [p.name for p in tmp_path.iterdir()] == ["report.json"]
    derive_verdict(path, rule=RULE_REV1)  # printing the derivation stays possible (it is data)


# ---------------------------------------------------------------- M3: approvals and evidence
APPROVED = {
    (ANOMALY, "recall_episode@50"),
    (ANOMALY, "mrr"),
    (MINING, "diversity_gain"),
    (SCENE, "ndcg@10"),
    ("sim_config_match", "param_error"),
}


def _evidence_run() -> dict[str, Any]:
    """A report with the approved items ``not_met`` (the evidence the user looked at)."""
    report = _rev1_report()
    for profile, target in APPROVED:
        report["quality"][profile]["targets"][target]["status"] = "not_met"
    report["quality"][ANOMALY]["targets"]["mrr"]["value"] = 0.638
    report["quality_digest"] = quality_digest(report["quality"], report["decisions"])
    return report


def test_approvals_apply_to_the_evidence_report() -> None:
    report = _evidence_run()
    ship = bound_ship(report)
    approved = gate.approved_deviations(RULE_REV1, ship, report)
    assert approved == {f"{p}:{t}" for p, t in APPROVED}
    view = gate.effective_report(report, {}, ship)
    for profile, target in APPROVED:
        assert gate.check_target(view, profile, target, {}, approved) is None


def test_a_changed_run_inherits_no_approval() -> None:
    """The reviewer's reproduction: a new run with MRR 0.01 passed on the old approval."""
    evidence_report = _evidence_run()
    ship = bound_ship(evidence_report)
    changed = copy.deepcopy(evidence_report)
    changed["quality"][ANOMALY]["targets"]["mrr"]["value"] = 0.01
    changed["quality_digest"] = quality_digest(changed["quality"], changed["decisions"])
    validate_report(changed)
    approved = gate.approved_deviations(RULE_REV1, ship, changed)
    assert approved == frozenset()
    view = gate.effective_report(changed, {}, ship)
    for profile, target in APPROVED:
        message = gate.check_target(view, profile, target, {}, approved)
        assert message is not None and "evidence_quality_digest" in message
    # the environment variable is a separate, explicit per-invocation decision
    env = {gate.ACCEPT_DEVIATIONS_ENV: f"{ANOMALY}:mrr"}
    assert gate.check_target(view, ANOMALY, "mrr", env, approved) is None
    assert gate.check_target(view, SCENE, "ndcg@10", env, approved) is not None


def test_a_copied_digest_field_inherits_no_approval() -> None:
    evidence_report = _evidence_run()
    ship = bound_ship(evidence_report)
    forged = copy.deepcopy(evidence_report)
    forged["quality"][ANOMALY]["targets"]["mrr"]["value"] = 0.01  # the digest field is kept
    assert forged["quality_digest"] == ship.evidence_quality_digest
    assert gate.approved_deviations(RULE_REV1, ship, forged) == frozenset()
    relabelled = copy.deepcopy(evidence_report)
    relabelled["quality_digest"] = "0" * 64
    assert gate.approved_deviations(RULE_REV1, ship, relabelled) == frozenset()
    for missing in ("quality", "decisions", "quality_digest"):
        partial = {k: v for k, v in evidence_report.items() if k != missing}
        assert gate.approved_deviations(RULE_REV1, ship, partial) == frozenset()


def test_the_committed_approvals_do_not_apply_to_an_arbitrary_rev1_report() -> None:
    report = _evidence_run()
    assert gate.approved_deviations(RULE_REV1, SHIP, report) == frozenset()


def test_approved_deviations_need_the_evidence_digest_in_the_ship_config() -> None:
    raw = SHIP.model_dump(mode="json")
    raw["evidence_quality_digest"] = None
    with pytest.raises(ValueError, match="evidence_quality_digest"):
        ShipConfig.model_validate(raw)
    unbound = ShipConfig.model_validate({**raw, "approved_deviations": []})
    report = _evidence_run()
    assert gate.approved_deviations(RULE_REV1, unbound, report) == frozenset()


# ------------------------------------------------------------------ the Tier 2 harm annotation
@pytest.mark.parametrize(
    ("ndcg", "mrr"),
    [
        (DeltaStat(-0.3, -0.4, -0.2, 40, 20), DeltaStat(-0.3, -0.4, -0.2, 40, 20)),
        (DeltaStat(0.05, 0.01, 0.09, 40, 20), DeltaStat(-0.2, -0.3, -0.1, 40, 20)),
        (DeltaStat(0.01, -0.05, 0.06, 40, 20), DeltaStat(0.0, -0.2, -1e-9, 40, 20)),
    ],
)
@pytest.mark.parametrize("serving", ["model", "rrf_fallback"])
def test_a_harm_fail_is_annotated_as_harm_not_as_harmless(
    ndcg: DeltaStat, mrr: DeltaStat, serving: Any
) -> None:
    ev = replace(evidence(), tier2_ndcg=ndcg, tier2_mrr=mrr)
    decision = decide_profile(ev, RULE_REV1, serving=serving)
    assert decision.t2_no_harm is False
    assert (decision.evidence_verdict or decision.verdict) == "FAIL"
    assert decision.tier2_note == T2_NOTE_HARM and T2_NOTE_HARM in decision.reasons
    assert not any("no CI entirely below 0" in reason for reason in decision.reasons)
    assert not any("CIs include 0" in reason for reason in decision.reasons)
