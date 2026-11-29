"""G3 gate logic (``ltr/_eval/gate.py``) on planted reports: no report on disk is needed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.verdict import RULE_ADR_0009

from .test_latency_support import good_block, with_model_shas

P = gate.PROFILES
ROOT = Path(__file__).resolve().parents[3]


def _report(**over: Any) -> dict[str, Any]:
    verdicts = {p: {"verdict": "PASS"} for p in P}
    quality: dict[str, Any] = {
        p: {
            "targets": {"ndcg@10": {"status": "met"}, "mrr": {"status": "met"}},
            "n": {"tier1_test": 80, "tier2": 20},
            "dropped_queries": [],
        }
        for p in P
    }
    rep: dict[str, Any] = with_model_shas(
        {"decisions": {**verdicts, "g3": "pass"}, "quality": quality}
    )
    rep["latency"] = {
        p: good_block(rep, p, rule=RULE_ADR_0009)
        for p in ("scene_discovery", "sensor_anomaly_debug", "sim_config_match")
    }
    rep.update(over)
    return rep


def test_all_pass_report_passes_with_an_empty_environment() -> None:
    rep = _report()
    for p in P:
        assert gate.check_verdict(rep, p, {}) is None
        assert gate.check_no_unjudged_profile(rep, p) is None
    assert gate.check_g3_overall(rep, {}) is None
    assert gate.check_target(rep, "scene_discovery", "ndcg@10", {}) is None
    assert gate.check_latency(rep, "scene_discovery", {}) is None
    assert gate.check_dtw(rep, {}) is None


def test_conditional_needs_the_explicit_profile_in_the_environment() -> None:
    rep = _report()
    rep["decisions"]["training_data_mining"] = {"verdict": "CONDITIONAL"}
    rep["decisions"]["g3"] = "conditional"
    msg = gate.check_verdict(rep, "training_data_mining", {})
    assert msg is not None and "ROBOSEARCH_G3_ACCEPT_CONDITIONAL=training_data_mining" in msg
    assert gate.check_g3_overall(rep, {}) is not None
    env = {gate.ACCEPT_CONDITIONAL_ENV: " scene_discovery , training_data_mining "}
    assert gate.check_verdict(rep, "training_data_mining", env) is None
    assert gate.check_g3_overall(rep, env) is None
    other = {gate.ACCEPT_CONDITIONAL_ENV: "scene_discovery"}  # naming another profile is no help
    assert gate.check_verdict(rep, "training_data_mining", other) is not None


@pytest.mark.parametrize("verdict", ["FAIL", "not_evaluable"])
def test_fail_and_not_evaluable_are_never_accepted(verdict: str) -> None:
    rep = _report()
    rep["decisions"]["scene_discovery"] = {"verdict": verdict}
    rep["decisions"]["g3"] = "fail" if verdict == "FAIL" else "not_evaluable"
    env = {gate.ACCEPT_CONDITIONAL_ENV: ",".join(P), gate.ACCEPT_DEVIATIONS_ENV: "scene_discovery"}
    assert gate.check_verdict(rep, "scene_discovery", env) is not None
    assert gate.check_g3_overall(rep, env) is not None
    assert (gate.check_no_unjudged_profile(rep, "scene_discovery") is not None) == (
        verdict == "not_evaluable"
    )


@pytest.mark.parametrize("status", ["unattainable_on_corpus", "not_met"])
def test_deviating_targets_need_their_exact_id(status: str) -> None:
    rep = _report()
    rep["quality"]["sensor_anomaly_debug"]["targets"]["mrr"]["status"] = status
    msg = gate.check_target(rep, "sensor_anomaly_debug", "mrr", {})
    assert msg is not None and "ROBOSEARCH_G3_ACCEPT_DEVIATIONS=sensor_anomaly_debug:mrr" in msg
    env = {gate.ACCEPT_DEVIATIONS_ENV: "scene_discovery:ndcg@10, sensor_anomaly_debug:mrr"}
    assert gate.check_target(rep, "sensor_anomaly_debug", "mrr", env) is None
    assert gate.check_target(rep, "scene_discovery", "ndcg@10", env) is None  # already met
    wrong = {gate.ACCEPT_DEVIATIONS_ENV: "mrr"}  # a bare target name is not an id
    assert gate.check_target(rep, "sensor_anomaly_debug", "mrr", wrong) is not None


def test_a_not_evaluable_target_is_never_accepted() -> None:
    rep = _report()
    rep["quality"]["scene_discovery"]["targets"]["ndcg@10"]["status"] = "not_evaluable"
    env = {gate.ACCEPT_DEVIATIONS_ENV: "scene_discovery:ndcg@10"}
    assert gate.check_target(rep, "scene_discovery", "ndcg@10", env) is not None


@pytest.mark.parametrize("latency", [None, {}, {"scene_discovery": {}}])
def test_a_missing_latency_block_fails_rather_than_skips(latency: Any) -> None:
    rep = _report(latency=latency)
    msg = gate.check_latency(rep, "scene_discovery", {})
    assert msg is not None and "quiet machine" in msg
    assert "quiet machine" in (gate.check_dtw(rep, {}) or "")


def test_an_invalid_latency_block_fails_even_with_a_deviation_accepted() -> None:
    rep = _report()
    rep["latency"]["scene_discovery"]["latency_valid"] = False
    rep["latency"]["sensor_anomaly_debug"]["latency_valid"] = False
    env = {gate.ACCEPT_DEVIATIONS_ENV: "scene_discovery:latency_p95,sensor_anomaly_debug:dtw_200"}
    msg = gate.check_latency(rep, "scene_discovery", env)
    assert msg is not None and "quiet machine" in msg
    assert "quiet machine" in (gate.check_dtw(rep, env) or "")


def test_latency_and_dtw_not_met_need_their_deviation_ids() -> None:
    rep = _report()
    rep["latency"]["sim_config_match"].update(status="not_met", p95=151.0)
    rep["latency"]["sensor_anomaly_debug"].update(dtw_status="not_met", dtw_p95_ms=251.0)
    msg = gate.check_latency(rep, "sim_config_match", {})
    assert msg is not None and "ROBOSEARCH_G3_ACCEPT_DEVIATIONS=sim_config_match:latency_p95" in msg
    msg = gate.check_dtw(rep, {})
    assert msg is not None and "sensor_anomaly_debug:dtw_200" in msg
    env = {gate.ACCEPT_DEVIATIONS_ENV: "sim_config_match:latency_p95,sensor_anomaly_debug:dtw_200"}
    assert gate.check_latency(rep, "sim_config_match", env) is None
    assert gate.check_dtw(rep, env) is None


def test_the_gate_module_skips_without_an_explicit_report_path() -> None:
    """No report guessing: without ROBOSEARCH_G3_REPORT the whole module is skipped."""
    import os

    env = {k: v for k, v in os.environ.items() if k != gate.REPORT_ENV}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/ranking_eval/test_ranking_gate.py", "-q", "-rs"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    text = out.stdout + out.stderr
    assert "ROBOSEARCH_G3_REPORT is not set" in text, text
    assert "passed" not in text and "failed" not in text, text
