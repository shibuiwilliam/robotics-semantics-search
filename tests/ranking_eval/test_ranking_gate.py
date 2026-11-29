"""G3 checklist assertions read from a STORED harness report (ADR-0009, revised by ADR-0012).

The report path comes ONLY from ``$ROBOSEARCH_G3_REPORT`` (no guessing of "the newest report");
the whole module is skipped, with that reason, when the variable is unset. The logic lives in
``robosearch.ltr._eval.gate`` (unit-tested without a report). Each test is one checklist item of
CLAUDE.md section 7 (Phase 3 gate) and ADR-0009 D4, D6 as revised by ADR-0012:

* the rule in force is the report's own ``g3_rule``; a report without one is read under
  ``$ROBOSEARCH_G3_RULE`` (default ``adr-0009``; the stored final run ``p3-eval-cf330fdf543c``
  needs ``ROBOSEARCH_G3_RULE=adr-0012-rev1``, an explicit choice) and a report that carries a rule
  is never read under another one;
* under ``adr-0012-rev1`` a SHIPPED profile must be PASS and an ``rrf_fallback`` profile must be
  ``rrf_fallback`` and not on the shipped list of ``configs/ltr/ship.yaml``; the targets of a
  fallback profile are read on the RRF list;
* the report's decision settings (``min_queries``, ``min_coverage``, ``max_empty_pool_share``, the
  harm-guard margin and the rest) must equal the committed ``configs/ltr/eval.yaml`` (margin exactly
  0.0), else every item that reads the derived report fails;
* latency / DTW tests FAIL (never skip) when the report carries no latency block that is valid AND
  evidence for this report: the committed load limit and budgets, the report's full query set, the
  path and model each profile serves (committed ship config), a status that follows from the p95
  (``ltr/_eval/latency_gate.py``);
* a ``CONDITIONAL`` verdict counts as a pass only when ``ROBOSEARCH_G3_ACCEPT_CONDITIONAL`` names
  the profile; ``unattainable_on_corpus`` / ``not_met`` targets only when
  ``ROBOSEARCH_G3_ACCEPT_DEVIATIONS`` names ``<profile>:<target>`` or (rev1) ``ship.yaml`` lists the
  id under ``approved_deviations`` (the five the user approved on 2026-11-29: ADR-0012 D-3 and its
  addendum) AND the report's ``quality_digest`` is ``ship.yaml`` ``evidence_quality_digest``. The
  two environment variables are per-invocation user decisions (set them only on the user's explicit
  instruction; they are recorded nowhere). The failure message names the exact variable to set. An
  approval changes no status (the item is still reported as stored, e.g. ``not_met``); no latency or
  DTW item is approved, and nothing accepts an invalid latency measurement.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval import gate
from robosearch.ltr._eval.report import validate_report
from robosearch.ltr._eval.verdict import RULE_REV1, stored_rule
from robosearch.ltr.evaluation import rederive_decisions
from robosearch.ltr.ship import ShipConfig, load_ship_config

PROFILES = gate.PROFILES

pytestmark = pytest.mark.ranking_eval

# The environment as the user set it, captured at collection time: tests/conftest.py strips every
# ROBOSEARCH_* variable from ``os.environ`` for the body of each test (hermetic settings), which
# would make ROBOSEARCH_G3_ACCEPT_* and ROBOSEARCH_G3_RULE invisible to the checks below.
ENV: dict[str, str] = dict(os.environ)

if not ENV.get(gate.REPORT_ENV):
    pytest.skip(
        f"{gate.REPORT_ENV} is not set: the G3 gate reads one explicit stored harness report",
        allow_module_level=True,
    )


@pytest.fixture(scope="module")
def stored() -> dict[str, Any]:
    path = Path(ENV[gate.REPORT_ENV])
    if not path.is_file():
        pytest.fail(f"{gate.REPORT_ENV}={path} is not a file")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    validate_report(data)  # schema and quality_digest
    if data.get("split", "test") != "test":
        pytest.fail("a val-split report carries no verdict: the G3 gate reads test reports only")
    return data


@pytest.fixture(scope="module")
def ship() -> ShipConfig:
    return load_ship_config()


@pytest.fixture(scope="module")
def rule(stored: dict[str, Any]) -> str:
    """The rule in force (fails on a rule that contradicts the stored one: no silent mixing)."""
    try:
        return gate.rule_in_force(stored, ENV)
    except gate.GateRuleError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def report(stored: dict[str, Any], rule: str) -> dict[str, Any]:
    """The stored report with its decisions and targets derived under the rule in force."""
    del rule  # the fixture only orders the rule check before the derivation
    try:
        return gate.effective_report(stored, ENV)
    except gate.GateSettingsError as exc:
        pytest.fail(str(exc))


@pytest.fixture(scope="module")
def approved(rule: str, ship: ShipConfig, stored: dict[str, Any]) -> frozenset[str]:
    """The recorded approvals that apply to the STORED report (its digest, not the view's)."""
    return gate.approved_deviations(rule, ship, stored)


def _ok(failure: str | None) -> None:
    assert failure is None, failure


def test_stored_decisions_follow_from_the_stored_evidence(stored: dict[str, Any]) -> None:
    """Under the report's OWN rule (the rule in force may differ for a legacy report)."""
    assert rederive_decisions(stored, stored_rule(stored)) == stored["decisions"]


def test_the_rule_in_force_is_the_stored_one_or_an_explicit_choice(
    stored: dict[str, Any], rule: str
) -> None:
    if "g3_rule" in stored:
        assert rule == stored["g3_rule"]
    else:
        assert rule in (stored_rule(stored), ENV.get(gate.RULE_ENV))


def test_report_settings_equal_the_committed_config(stored: dict[str, Any], rule: str) -> None:
    del rule  # a contradicting rule fails in its fixture
    _ok(gate.check_report_settings(stored, ENV))


@pytest.mark.parametrize("profile", PROFILES)
def test_every_profile_beats_rrf_on_both_tiers(
    report: dict[str, Any], profile: str, ship: ShipConfig
) -> None:
    """Shipped: PASS (CONDITIONAL only when named). Fallback: rrf_fallback and not served."""
    _ok(gate.check_profile_scope(report, profile, ENV, ship))


def test_g3_overall(report: dict[str, Any]) -> None:
    _ok(gate.check_g3_overall(report, ENV))


@pytest.mark.parametrize("profile", PROFILES)
def test_no_profile_is_decided_on_underpowered_or_unjudged_data(
    report: dict[str, Any], profile: str
) -> None:
    _ok(gate.check_no_unjudged_profile(report, profile))


@pytest.mark.parametrize(
    ("profile", "target"),
    [
        ("scene_discovery", "ndcg@10"),
        ("sensor_anomaly_debug", "recall_episode@50"),
        ("sensor_anomaly_debug", "mrr"),
        ("training_data_mining", "diversity_gain"),
        ("training_data_mining", "corrupted_rate"),
        ("sim_config_match", "param_error"),
    ],
)
def test_absolute_targets_are_met_or_explicitly_accepted(
    report: dict[str, Any], profile: str, target: str, approved: frozenset[str]
) -> None:
    _ok(gate.check_target(report, profile, target, ENV, approved))


@pytest.mark.parametrize("profile", ["scene_discovery", "sensor_anomaly_debug", "sim_config_match"])
def test_latency_p95_targets(
    report: dict[str, Any], profile: str, approved: frozenset[str]
) -> None:
    _ok(gate.check_latency(report, profile, ENV, approved))


def test_dtw_over_200_candidates_is_within_the_budget(
    report: dict[str, Any], approved: frozenset[str]
) -> None:
    _ok(gate.check_dtw(report, ENV, approved))


def test_the_latency_block_of_the_reported_only_profile_timed_the_report(
    report: dict[str, Any],
) -> None:
    """``training_data_mining`` has no p95 target; its block must still match the report."""
    _ok(gate.check_latency_provenance(report, "training_data_mining", ENV))


def test_rev1_fallback_profiles_serve_rrf(
    report: dict[str, Any], rule: str, ship: ShipConfig
) -> None:
    """Under rev1 the report's partition is the ship config's (the stored ship block, if any)."""
    if rule != RULE_REV1:
        pytest.skip("only the adr-0012-rev1 rule has fallback profiles")
    for name, decision in report["decisions"].items():
        if name == "g3":
            continue
        assert (decision["serving"] == "rrf_fallback") == ship.is_fallback(name), name
