"""Pure G3 gate checks over a STORED harness report (ADR-0009 D4, D6, revised by ADR-0012).

L5 (``ltr``). ``tests/ranking_eval/test_ranking_gate.py`` is a thin pytest layer over these
functions, so the gate logic is unit-testable without a report on disk. Nothing is recomputed:
every check reads the stored report. Each ``check_*`` returns ``None`` (passes) or the failure
message (which names the exact environment variable that would accept the item, when one exists).

Acceptance is explicit and never implicit:

* ``PASS`` is a pass. ``CONDITIONAL`` is a pass only if the profile is named in
  ``ROBOSEARCH_G3_ACCEPT_CONDITIONAL`` (comma separated profile names); ``FAIL`` and
  ``not_evaluable`` never pass.
* A target with status ``met`` passes. ``unattainable_on_corpus`` and ``not_met`` pass only if the
  target id ``<profile>:<target>`` is named in ``ROBOSEARCH_G3_ACCEPT_DEVIATIONS`` (comma
  separated); ``not_evaluable`` never passes. The latency items use the target ids
  ``<profile>:latency_p95`` and ``sensor_anomaly_debug:dtw_200``.
* The two environment variables are PER-INVOCATION user decisions: whoever runs the gate names the
  items the user accepted for that run. They are stored nowhere, are not bound to a report and are
  separate from the recorded approvals of ``ship.yaml`` below; set them only on the user's explicit
  instruction.
* The thresholds are the COMMITTED ones: :func:`effective_report` refuses a report whose
  ``min_queries`` / ``min_coverage`` / ``max_empty_pool_share`` / harm-guard margin (or any other
  setting) differs from ``configs/ltr/eval.yaml``; the margin must be exactly 0.0.
* ADR-0012 (rule ``adr-0012-rev1``): the gate re-derives the decisions of the stored evidence under
  the rule in force (:func:`rule_in_force`: the report's own ``g3_rule``; for a report without one,
  ``$ROBOSEARCH_G3_RULE``, default ``adr-0009``; a report that carries ``g3_rule`` is never read
  under another rule: no silent mixing). A SHIPPED profile must be ``PASS`` (a ``CONDITIONAL`` only
  when named as above); an ``rrf_fallback`` profile must have the verdict ``rrf_fallback`` and must
  not be on the shipped list of the ship config. The targets of a fallback profile are read on the
  RRF list (``ranker: "rrf"``). The deviations the user approved are listed in
  ``configs/ltr/ship.yaml`` (``approved_deviations``, with the approval date) and are accepted from
  there in addition to the environment variable, under the rev1 rule only and ONLY for the evidence
  they were given for: the report whose ``quality`` and ``decisions`` hash to
  ``evidence_quality_digest``. Every other item stays red until the user names it.
* Latency and DTW need a valid latency block that is evidence for this report
  (``latency_gate``: valid under its validity rule, the whole query set, the served path and
  model, the committed budgets, a status that follows from the p95): anything else FAILS (the
  measurement must be repeated, on a quiet machine) and cannot be accepted by a deviation either.
* Validity rule (ADR-0020 item 7, independent of the G3 rule): each block is judged under its own
  ``validity_rule`` (absent: ``adr-0009-load``, ``latency_valid`` and ``load_avg_start`` within the
  committed limit, exactly as before; ``adr-0020-v1``: own heavy lock, no ``pytest`` seen, the
  pre-window host CPU mean and sample count and ``settled``, re-checked against the committed
  values). ``ROBOSEARCH_G3_LATENCY_VALIDITY`` (read from the ``env`` mapping, like the other
  variables) judges every block under the named rule instead, e.g. ``adr-0009-load`` for the old
  verdict; it must name a committed ``accepted_validity_rules`` entry, otherwise every latency item
  fails. A rule the committed config does not accept is invalid.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, cast

from robosearch.ltr._eval.config import EvalConfig, load_eval_config
from robosearch.ltr._eval.latency_gate import (
    DTW_PROFILE,
    dtw_consistency_problems,
    latency_consistency_problems,
    provenance_problems,
    validity_problems,
)
from robosearch.ltr._eval.rederive import (
    rederive_decisions,
    report_settings_problems,
    resolve_scope,
)
from robosearch.ltr._eval.report import quality_digest
from robosearch.ltr._eval.served import served_targets_for_report
from robosearch.ltr._eval.verdict import RULE_ADR_0009, RULE_REV1, RULES, stored_rule
from robosearch.ltr.ship import ShipConfig, load_ship_config

__all__ = [
    "ACCEPT_CONDITIONAL_ENV",
    "ACCEPT_DEVIATIONS_ENV",
    "LATENCY_VALIDITY_ENV",
    "PROFILES",
    "REPORT_ENV",
    "RULE_ENV",
    "GateRuleError",
    "GateSettingsError",
    "accepted",
    "approved_deviations",
    "check_dtw",
    "check_fallback_not_served",
    "check_g3_overall",
    "check_latency",
    "check_latency_provenance",
    "check_no_unjudged_profile",
    "check_profile_scope",
    "check_report_settings",
    "check_target",
    "check_verdict",
    "effective_report",
    "evidence_matches",
    "latency_validity_override",
    "rule_in_force",
]

REPORT_ENV: Final[str] = "ROBOSEARCH_G3_REPORT"
RULE_ENV: Final[str] = "ROBOSEARCH_G3_RULE"
ACCEPT_CONDITIONAL_ENV: Final[str] = "ROBOSEARCH_G3_ACCEPT_CONDITIONAL"
ACCEPT_DEVIATIONS_ENV: Final[str] = "ROBOSEARCH_G3_ACCEPT_DEVIATIONS"
LATENCY_VALIDITY_ENV: Final[str] = "ROBOSEARCH_G3_LATENCY_VALIDITY"
PROFILES: Final[tuple[str, ...]] = (
    "scene_discovery",
    "sensor_anomaly_debug",
    "training_data_mining",
    "sim_config_match",
)
_QUIET = "repeat the latency run on a quiet machine (the stored measurement is not valid)"


def accepted(env: Mapping[str, str], variable: str) -> frozenset[str]:
    """The comma-separated names listed in ``env[variable]`` (empty when unset)."""
    return frozenset(x.strip() for x in env.get(variable, "").split(",") if x.strip())


class GateRuleError(ValueError):
    """The rule in force contradicts the rule the report was stored under (or is unknown)."""


class GateSettingsError(ValueError):
    """The report was decided with settings other than the committed ``configs/ltr/eval.yaml``."""


def _decisions(report: Mapping[str, Any]) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", report["decisions"])


def rule_in_force(report: Mapping[str, Any], env: Mapping[str, str]) -> str:
    """The G3 rule the gate applies to ``report``.

    A report that carries ``g3_rule`` is read under that rule, and ``$ROBOSEARCH_G3_RULE`` must be
    unset or equal to it (:class:`GateRuleError` otherwise: no silent mixing). A report without the
    field is an ``adr-0009`` report; its checks use ``$ROBOSEARCH_G3_RULE`` (default ``adr-0009``),
    so deriving its verdicts under ``adr-0012-rev1`` is an explicit choice, never an accident.
    """
    requested = env.get(RULE_ENV, "").strip() or None
    if requested is not None and requested not in RULES:
        raise GateRuleError(
            f"{RULE_ENV}={requested!r} is not a rule; expected one of {list(RULES)}"
        )
    if "g3_rule" in report:
        stored = stored_rule(report)
        if requested is not None and requested != stored:
            raise GateRuleError(
                f"the report was stored under {stored} but {RULE_ENV}={requested}: a verdict "
                "is never read under another rule than the stored one"
            )
        return stored
    return requested or RULE_ADR_0009


def latency_validity_override(env: Mapping[str, str], cfg: EvalConfig) -> str | None:
    """The validity rule ``$ROBOSEARCH_G3_LATENCY_VALIDITY`` forces (``None``: each block's own).

    Raises :class:`GateRuleError` when it names no rule of the committed
    ``latency.accepted_validity_rules``.
    """
    requested = env.get(LATENCY_VALIDITY_ENV, "").strip() or None
    if requested is None:
        return None
    accepted = tuple(cfg.latency.accepted_validity_rules)
    if requested not in accepted:
        raise GateRuleError(
            f"{LATENCY_VALIDITY_ENV}={requested!r} is not an accepted latency validity rule; "
            f"expected one of {list(accepted)}"
        )
    return requested


def evidence_matches(report: Mapping[str, Any], ship: ShipConfig) -> bool:
    """Whether the STORED ``report`` is the evidence the approvals of ``ship`` were given for.

    The recorded ``quality_digest`` AND the digest recomputed from the report's ``quality`` and
    ``decisions`` sections must both equal ``ship.evidence_quality_digest`` (so neither a copied
    digest field nor an edited report inherits an approval). Pass the report as stored, not the
    :func:`effective_report` view, whose sections are re-derived.
    """
    digest = ship.evidence_quality_digest
    if digest is None or report.get("quality_digest") != digest:
        return False
    quality, decisions = report.get("quality"), report.get("decisions")
    if not isinstance(quality, Mapping) or not isinstance(decisions, Mapping):
        return False
    computed = quality_digest(
        cast("Mapping[str, Any]", quality), cast("Mapping[str, Any]", decisions)
    )
    return computed == digest


def approved_deviations(
    rule: str, ship: ShipConfig | None, report: Mapping[str, Any]
) -> frozenset[str]:
    """The target ids the user approved (``ship.yaml``) that apply to the stored ``report``.

    Only under the rev1 rule, and only when :func:`evidence_matches`: an approval was given with
    the numbers of one evidence report in view and does not carry over to any other.
    """
    if rule != RULE_REV1 or ship is None or not evidence_matches(report, ship):
        return frozenset()
    return frozenset(ship.approved_deviations)


def check_report_settings(
    report: Mapping[str, Any], env: Mapping[str, str], cfg: EvalConfig | None = None
) -> str | None:
    """The report's decision settings equal the committed ``eval.yaml`` (margin exactly 0.0)."""
    committed = cfg if cfg is not None else load_eval_config()
    problems = report_settings_problems(report, committed, rule_in_force(report, env))
    if not problems:
        return None
    return "the report was not decided with the committed settings: " + "; ".join(problems)


def effective_report(
    report: Mapping[str, Any],
    env: Mapping[str, str],
    ship: ShipConfig | None = None,
    cfg: EvalConfig | None = None,
) -> dict[str, Any]:
    """The report the ``check_*`` functions read: decisions and targets under the rule in force.

    Decisions are re-derived from the stored evidence (``rederive_decisions``; for the report's own
    rule they equal the stored ones, which ``test_stored_decisions_follow_from_the_stored_evidence``
    asserts). Under rev1 the targets are those of the list each profile serves. ``ship`` defaults
    to the report's own ship block, else the repository's ship config. ``cfg`` defaults to the
    committed ``eval.yaml``: a report whose settings differ from it raises
    :class:`GateSettingsError` and the margin used here is the committed one.
    """
    rule = rule_in_force(report, env)
    committed = cfg if cfg is not None else load_eval_config()
    failure = check_report_settings(report, env, committed)
    if failure is not None:
        raise GateSettingsError(failure)
    out = dict(report)
    out["decisions"] = rederive_decisions(
        report, rule, ship=ship, t2_ci_upper_min=committed.t2_no_harm.ci_upper_min
    )
    if rule == RULE_REV1:
        _, fallback, _ = resolve_scope(report, rule, ship)
        served = served_targets_for_report(report, frozenset(fallback))
        quality: dict[str, Any] = {}
        for name, block in cast("Mapping[str, Any]", report["quality"]).items():
            quality[name] = {**cast("Mapping[str, Any]", block), "targets": served[name]}
        out["quality"] = quality
    return out


def check_profile_scope(
    report: Mapping[str, Any],
    profile: str,
    env: Mapping[str, str],
    ship: ShipConfig | None = None,
) -> str | None:
    """Per profile: shipped means ``PASS``; a fallback means ``rrf_fallback`` and not served.

    Under ``adr-0009`` (no ``serving`` in the decision) every profile must be ``PASS``.
    ``report`` is an :func:`effective_report`.
    """
    decision = cast("Mapping[str, Any]", _decisions(report)[profile])
    if "serving" not in decision:
        return check_verdict(report, profile, env)
    if decision["serving"] == "rrf_fallback":
        if decision["verdict"] != "rrf_fallback":
            return f"{profile}: serving rrf_fallback but verdict {decision['verdict']}"
        return check_fallback_not_served(profile, ship if ship is not None else load_ship_config())
    return check_verdict(report, profile, env)


def check_fallback_not_served(profile: str, ship: ShipConfig) -> str | None:
    """A fallback profile must not be on the shipped list of the ship config (serving reads it)."""
    if profile in ship.shipped:
        return f"{profile}: verdict rrf_fallback but the ship config lists it as shipped"
    if not ship.is_fallback(profile):
        return f"{profile}: verdict rrf_fallback but the ship config does not list it as fallback"
    return None


def check_verdict(report: Mapping[str, Any], profile: str, env: Mapping[str, str]) -> str | None:
    """PASS passes; CONDITIONAL only when named in ``ROBOSEARCH_G3_ACCEPT_CONDITIONAL``."""
    verdict = str(cast("Mapping[str, Any]", _decisions(report)[profile])["verdict"])
    if verdict == "PASS":
        return None
    if verdict == "CONDITIONAL":
        if profile in accepted(env, ACCEPT_CONDITIONAL_ENV):
            return None
        return (
            f"{profile}: verdict CONDITIONAL is not accepted; to accept it set "
            f"{ACCEPT_CONDITIONAL_ENV}={profile} (comma separated for several profiles)"
        )
    if verdict == "rrf_fallback":
        return f"{profile}: an rrf_fallback profile is not shipped; it has no model verdict"
    return f"{profile}: verdict {verdict} does not pass the gate"


def check_g3_overall(report: Mapping[str, Any], env: Mapping[str, str]) -> str | None:
    """``pass``, or ``conditional`` with every conditional profile accepted."""
    g3 = str(_decisions(report)["g3"])
    if g3 == "pass":
        return None
    if g3 == "conditional":
        pending = [
            p
            for p in PROFILES
            if _decisions(report)[p].get("verdict") != "rrf_fallback"  # not part of rev1 G3
            and check_verdict(report, p, env) is not None
        ]
        if not pending:
            return None
        return (
            f"g3 is conditional and {pending} are not accepted; set "
            f"{ACCEPT_CONDITIONAL_ENV}=<comma separated profiles>"
        )
    return f"g3 is {g3}"


def check_no_unjudged_profile(report: Mapping[str, Any], profile: str) -> str | None:
    """A ``not_evaluable`` verdict (underpowered or unjudged data) never passes."""
    verdict = cast("Mapping[str, Any]", _decisions(report)[profile])["verdict"]
    if verdict == "not_evaluable":
        return (
            f"{profile}: not_evaluable (underpowered or unjudged data): "
            f"{_decisions(report)[profile]}"
        )
    return None


def _deviation(
    env: Mapping[str, str],
    target_id: str,
    status: str,
    detail: object,
    approved: frozenset[str] = frozenset(),
) -> str | None:
    """Failure message for a non-``met`` item unless ``target_id`` is an accepted deviation.

    Accepted: named in ``$ROBOSEARCH_G3_ACCEPT_DEVIATIONS`` (a per-invocation user decision), or in
    ``approved`` (:func:`approved_deviations`: the recorded approvals that apply to this report).
    """
    if status in ("unattainable_on_corpus", "not_met") and (
        target_id in accepted(env, ACCEPT_DEVIATIONS_ENV) or target_id in approved
    ):
        return None
    if status in ("unattainable_on_corpus", "not_met"):
        return (
            f"{target_id}: status {status} is not accepted ({detail}); to accept the documented "
            f"deviation set {ACCEPT_DEVIATIONS_ENV}={target_id} (comma separated for several; a "
            "per-invocation user decision). Approvals of configs/ltr/ship.yaml apply only to the "
            "report with its evidence_quality_digest"
        )
    return f"{target_id}: status {status} does not pass ({detail})"


def check_target(
    report: Mapping[str, Any],
    profile: str,
    target: str,
    env: Mapping[str, str],
    approved: frozenset[str] = frozenset(),
) -> str | None:
    """An absolute quality target: ``met``, or an explicitly accepted deviation."""
    block = cast("Mapping[str, Any]", report["quality"])[profile]["targets"][target]
    status = str(block["status"])
    if status == "met":
        return None
    return _deviation(env, f"{profile}:{target}", status, block, approved)


def _latency_block(report: Mapping[str, Any], profile: str) -> Mapping[str, Any] | str:
    block = cast("Mapping[str, Any]", report.get("latency") or {}).get(profile)
    if not block:
        return f"{profile}: the report has no latency block; {_QUIET}"
    if block.get("latency_valid") is not True:
        return f"{profile}: latency_valid is not true; {_QUIET}"
    return cast("Mapping[str, Any]", block)


def _evidence_failure(
    report: Mapping[str, Any],
    profile: str,
    block: Mapping[str, Any],
    env: Mapping[str, str],
    ship: ShipConfig | None,
    cfg: EvalConfig,
    consistency: list[str],
) -> str | None:
    """Why ``block`` cannot close an item of ``profile`` (``None``: it is evidence)."""
    rule = rule_in_force(report, env)
    if rule == RULE_REV1 and ship is None:
        ship = load_ship_config()  # the COMMITTED partition, never the report's own ship block
    try:
        invalid = validity_problems(block, cfg, force_rule=latency_validity_override(env, cfg))
    except GateRuleError as exc:  # fail closed: an unusable override accepts nothing
        invalid = [str(exc)]
    problems = invalid + provenance_problems(report, profile, block, rule=rule, ship=ship, cfg=cfg)
    if not invalid:
        problems += consistency
    if not problems:
        return None
    action = _QUIET if invalid else "repeat the latency run"
    return (
        f"{profile}: the latency block is not evidence for this report: "
        + "; ".join(problems)
        + f"; {action}"
    )


def check_latency(
    report: Mapping[str, Any],
    profile: str,
    env: Mapping[str, str],
    approved: frozenset[str] = frozenset(),
    *,
    ship: ShipConfig | None = None,
    cfg: EvalConfig | None = None,
) -> str | None:
    """p95 target of ``profile``: an evidential block is REQUIRED, then ``met`` or accepted.

    ``ship`` and ``cfg`` default to the committed configs.
    """
    block = _latency_block(report, profile)
    if isinstance(block, str):
        return block
    committed = cfg if cfg is not None else load_eval_config()
    status = str(block.get("status"))
    if status == "not_evaluable":
        return _deviation(env, f"{profile}:latency_p95", status, block)
    failure = _evidence_failure(
        report,
        profile,
        block,
        env,
        ship,
        committed,
        latency_consistency_problems(profile, block, committed),
    )
    if failure is not None:
        return failure
    if status == "met":
        return None
    return _deviation(env, f"{profile}:latency_p95", status, block, approved)


def check_dtw(
    report: Mapping[str, Any],
    env: Mapping[str, str],
    approved: frozenset[str] = frozenset(),
    *,
    ship: ShipConfig | None = None,
    cfg: EvalConfig | None = None,
) -> str | None:
    """DTW over 200 candidates (``sensor_anomaly_debug`` block): evidential, met or accepted."""
    block = _latency_block(report, DTW_PROFILE)
    if isinstance(block, str):
        return block
    committed = cfg if cfg is not None else load_eval_config()
    status = str(block.get("dtw_status"))
    if status == "not_evaluable":
        return _deviation(env, f"{DTW_PROFILE}:dtw_200", status, block)
    failure = _evidence_failure(
        report,
        DTW_PROFILE,
        block,
        env,
        ship,
        committed,
        dtw_consistency_problems(block, committed),
    )
    if failure is not None:
        return failure
    if status == "met":
        return None
    return _deviation(env, f"{DTW_PROFILE}:dtw_200", status, block, approved)


def check_latency_provenance(
    report: Mapping[str, Any],
    profile: str,
    env: Mapping[str, str],
    *,
    ship: ShipConfig | None = None,
    cfg: EvalConfig | None = None,
) -> str | None:
    """A profile without a latency target (``training_data_mining``) still needs a block that timed
    the report's queries, on the served path and model (its load validity is not gated)."""
    block = cast("Mapping[str, Any]", report.get("latency") or {}).get(profile)
    if not block:
        return f"{profile}: the report has no latency block; repeat the latency run"
    committed = cfg if cfg is not None else load_eval_config()
    rule = rule_in_force(report, env)
    if rule == RULE_REV1 and ship is None:
        ship = load_ship_config()
    problems = provenance_problems(
        report,
        profile,
        cast("Mapping[str, Any]", block),
        rule=rule,
        ship=ship,
        cfg=committed,
    )
    if not problems:
        return None
    return (
        f"{profile}: the latency block is not evidence for this report: "
        + "; ".join(problems)
        + "; repeat the latency run"
    )
