"""ADR-0012 on the stored final run ``p3-eval-cf330fdf543c`` (read-only; skipped without the data).

The rev1 verdicts must reproduce the hand-computed ones of the ADR evidence table. The report is
only read: it is the evidence of five test-fold looks and ``eval run`` is never called here.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.report import quality_digest, validate_report
from robosearch.ltr._eval.served import served_targets_for_report
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1
from robosearch.ltr.evaluation import derive_verdict, rederive_decisions
from robosearch.ltr.ship import load_ship_config

pytestmark = pytest.mark.unit

REPORT = (
    Path(__file__).resolve().parents[3] / "data/reports/p3-eval/p3-eval-cf330fdf543c/report.json"
)

if not REPORT.is_file():
    pytest.skip(
        "the stored final run p3-eval-cf330fdf543c is not on this machine", allow_module_level=True
    )


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(REPORT.read_text(encoding="utf-8"))
    validate_report(data)
    return data


def test_the_stored_run_is_an_adr_0009_report_and_re_derives_to_itself(
    report: dict[str, Any],
) -> None:
    assert "g3_rule" not in report
    assert rederive_decisions(report) == report["decisions"]
    assert report["decisions"]["g3"] == "fail"  # the stored result of five looks: unchanged


def test_the_rev1_verdicts_are_the_hand_computed_ones(report: dict[str, Any]) -> None:
    out = rederive_decisions(report, RULE_REV1)
    assert out["sensor_anomaly_debug"]["verdict"] == "PASS"
    assert out["training_data_mining"]["verdict"] == "PASS"
    assert "Tier 2 weak" in out["training_data_mining"]["tier2_note"]
    assert out["scene_discovery"]["verdict"] == "rrf_fallback"
    assert out["scene_discovery"]["evidence_verdict"] == "FAIL"
    assert out["sim_config_match"]["verdict"] == "rrf_fallback"
    assert out["sim_config_match"]["evidence_verdict"] == "CONDITIONAL"
    assert out["sim_config_match"]["rule_relearning"] is True
    assert out["g3"] == "pass"
    # the ship config's partition is exactly the set of profiles that earn a model
    ship = load_ship_config()
    for name in ship.shipped:
        assert out[name]["verdict"] == "PASS", name
    for name in ship.fallback:
        assert out[name]["verdict"] == "rrf_fallback", name


def test_the_adr_0009_re_derivation_still_works_under_an_explicit_rule(
    report: dict[str, Any],
) -> None:
    assert rederive_decisions(report, RULE_ADR_0009) == report["decisions"]


def test_the_committed_approvals_are_bound_to_this_run(report: dict[str, Any]) -> None:
    ship = load_ship_config()
    assert ship.evidence_run == report["run_id"]
    recomputed = quality_digest(report["quality"], report["decisions"])
    assert ship.evidence_quality_digest == report["quality_digest"] == recomputed
    assert gate.approved_deviations(RULE_REV1, ship, report) == frozenset(ship.approved_deviations)
    changed = copy.deepcopy(report)
    changed["quality"]["sensor_anomaly_debug"]["targets"]["mrr"]["value"] = 0.01
    changed["quality_digest"] = quality_digest(changed["quality"], changed["decisions"])
    assert gate.approved_deviations(RULE_REV1, ship, changed) == frozenset()


def test_this_run_was_decided_with_the_committed_settings(report: dict[str, Any]) -> None:
    for env in ({}, {gate.RULE_ENV: RULE_REV1}):
        assert gate.check_report_settings(report, env) is None


def test_the_committed_tier2_inputs_are_the_ones_of_this_run(report: dict[str, Any]) -> None:
    """``eval.yaml`` points at the judgments the evidence run used (qrels hashes and partition)."""
    inputs = load_eval_config().inputs.tier2
    data = REPORT.parents[3]
    qrels_dir = data / inputs.qrels_dir
    if not (qrels_dir / "manifest.json").is_file():
        pytest.skip("the Tier 2 qrels are not on this machine")
    used = report["inputs"]["tier2"]
    for name, expected in used["qrels_files"].items():
        assert hashlib.sha256((qrels_dir / name).read_bytes()).hexdigest() == expected, name
    manifest = json.loads((qrels_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == used["qrels_files"]
    assert manifest["partition_id"] == used["judge_partition_id"]
    assert inputs.queries_sha256 == used["queries_sha256"]


def test_fallback_targets_are_evaluated_on_the_served_rrf_list(report: dict[str, Any]) -> None:
    served = served_targets_for_report(report, load_ship_config().fallback)
    scene = served["scene_discovery"]["ndcg@10"]
    assert scene["ranker"] == "rrf" and scene["status"] == "not_met"
    assert scene["value"] == pytest.approx(0.4932, abs=1e-4)
    assert scene["model_value"] == pytest.approx(0.6464, abs=1e-4)
    sim = served["sim_config_match"]["param_error"]
    assert sim["ranker"] == "rrf" and sim["status"] == "unattainable_on_corpus"
    assert sim["value"] == pytest.approx(0.1956, abs=1e-4)
    assert sim["model_value"] == pytest.approx(0.1723, abs=1e-4)
    anomaly = served["sensor_anomaly_debug"]
    assert anomaly["mrr"]["ranker"] == "model" and anomaly["mrr"]["status"] == "not_met"
    assert anomaly["recall_episode@50"]["status"] == "unattainable_on_corpus"
    mining = served["training_data_mining"]
    assert mining["diversity_gain"]["status"] == "not_met"
    assert mining["corrupted_rate"]["status"] == "met"


@pytest.mark.parametrize(
    ("profile", "target", "value"),
    [
        ("sensor_anomaly_debug", "mrr", 0.6379),
        ("training_data_mining", "diversity_gain", 0.1327),
        ("scene_discovery", "ndcg@10", 0.4932),
    ],
)
def test_the_newly_approved_items_are_accepted_but_still_reported_not_met(
    report: dict[str, Any], profile: str, target: str, value: float
) -> None:
    ship = load_ship_config()
    view = gate.effective_report(report, {gate.RULE_ENV: RULE_REV1}, ship)
    approved = gate.approved_deviations(RULE_REV1, ship, report)
    assert gate.check_target(view, profile, target, {}, approved) is None
    entry = view["quality"][profile]["targets"][target]
    assert entry["status"] == "not_met"  # neither met nor unattainable_on_corpus
    assert entry["value"] == pytest.approx(value, abs=1e-4)
    assert entry["value"] < entry["threshold"]
    # red without the approval: the approval is the only thing that accepts it
    msg = gate.check_target(view, profile, target, {})
    assert msg is not None and "status not_met is not accepted" in msg
    doc = derive_verdict(REPORT, rule=RULE_REV1, ship=ship).document  # write=False
    assert doc["targets"][profile][target] == entry


def test_latency_and_dtw_of_the_stored_run_stay_red_under_the_committed_approvals(
    report: dict[str, Any],
) -> None:
    """Holds while the stored latency blocks are invalid (the run needs a quiet machine)."""
    latency: dict[str, dict[str, Any]] = report.get("latency") or {}
    profiles = ("scene_discovery", "sensor_anomaly_debug", "sim_config_match")
    invalid = [p for p in profiles if latency.get(p, {}).get("latency_valid") is not True]
    if not invalid:
        pytest.skip("the stored report carries a valid latency measurement")
    approved = gate.approved_deviations(RULE_REV1, load_ship_config(), report)
    for p in invalid:
        assert "quiet machine" in (gate.check_latency(report, p, {}, approved) or ""), p
    if "sensor_anomaly_debug" in invalid:
        assert "quiet machine" in (gate.check_dtw(report, {}, approved) or "")
