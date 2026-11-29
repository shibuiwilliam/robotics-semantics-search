"""Re-derivation of the G3 decisions from a STORED report (ADR-0012 D-7.2, D-7.4).

``rederive_decisions`` resolves the rule, the ship config and the harm-guard margin and calls the
pure :func:`robosearch.ltr._eval.verdict.rederive`; ``derive_verdict`` is the ``eval verdict``
command without the printing (read the report, derive, optionally write ``verdict.<rule>.json``
beside it). No list is scored; ``report.json`` is never modified.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from robosearch.ltr._eval.config import EvalConfig, load_eval_config
from robosearch.ltr._eval.report import validate_report
from robosearch.ltr._eval.split import not_applicable_decisions
from robosearch.ltr._eval.verdict import (
    DEFAULT_T2_CI_UPPER_MIN,
    RULE_REV1,
    RULES,
    rederive,
    stored_rule,
)
from robosearch.ltr._eval.verdict_file import build_verdict_document, write_verdict_document
from robosearch.ltr._labels.tier1_config import load_tier1_config
from robosearch.ltr.ship import ShipConfig, load_ship_config, ship_config_sha256

__all__ = [
    "VerdictOutcome",
    "derive_verdict",
    "rederive_decisions",
    "report_settings_problems",
    "resolve_scope",
]

_MARGIN_KEY = "t2_no_harm_ci_upper_min"


def report_settings_problems(report: Mapping[str, Any], cfg: EvalConfig, rule: str) -> list[str]:
    """How ``report.settings`` (what the verdicts are re-derived with) differ from the committed
    config ``cfg`` and ``labels.yaml`` (empty list: they are the committed ones).

    The harm-guard margin is pinned to exactly 0.0 (ADR-0012 D-2): the committed config must say
    0.0 and so must the report when it records one; a report STORED under rev1 must record it (an
    adr-0009 report has no such key).
    """
    problems: list[str] = []
    if cfg.t2_no_harm.ci_upper_min != DEFAULT_T2_CI_UPPER_MIN:
        problems.append(
            f"the committed t2_no_harm.ci_upper_min is {cfg.t2_no_harm.ci_upper_min!r}, "
            "it must be exactly 0.0"
        )
    raw = report.get("settings")
    if not isinstance(raw, Mapping):
        return [*problems, "the report has no settings"]
    settings = cast("Mapping[str, Any]", raw)
    corrupt = load_tier1_config().rules.training_data_mining.corrupt_stability_below
    expected = cfg.settings_block(corrupt)
    expected.pop(_MARGIN_KEY, None)
    for key, value in expected.items():
        found = settings.get(key)
        if isinstance(found, bool) or found != value:
            problems.append(f"settings.{key} is {found!r}, the committed value is {value!r}")
    if _MARGIN_KEY in settings:
        margin = settings[_MARGIN_KEY]
        if isinstance(margin, bool) or margin != DEFAULT_T2_CI_UPPER_MIN:
            problems.append(f"settings.{_MARGIN_KEY} is {margin!r}, it must be exactly 0.0")
    elif rule == RULE_REV1 and stored_rule(report) == RULE_REV1:
        problems.append(f"settings.{_MARGIN_KEY} is missing from a rev1 report")
    return problems


def resolve_scope(
    report: Mapping[str, Any], rule: str, ship: ShipConfig | None
) -> tuple[list[str], list[str], str | None]:
    """``(shipped, fallback, ship sha256)`` of ``rule``: empty for adr-0009.

    Under rev1 an explicit ``ship`` wins; else the ship block stored in a rev1 report (so a report
    keeps re-deriving to its own decisions after the ship config changed); else the repository's
    ``configs/ltr/ship.yaml`` (an adr-0009 report evaluated under rev1).
    """
    if rule != RULE_REV1:
        return [], [], None
    if ship is not None:
        return (
            list(ship.shipped_model_profiles),
            list(ship.rrf_fallback_profiles),
            (ship_config_sha256(ship)),
        )
    stored = cast("Mapping[str, Any] | None", report.get("ship"))
    if stored is not None and stored_rule(report) == RULE_REV1:
        return (
            [str(x) for x in stored["shipped_model_profiles"]],
            [str(x) for x in stored["rrf_fallback_profiles"]],
            str(stored["sha256"]),
        )
    loaded = load_ship_config()
    return (
        list(loaded.shipped_model_profiles),
        list(loaded.rrf_fallback_profiles),
        (ship_config_sha256(loaded)),
    )


def _margin(report: Mapping[str, Any], t2_ci_upper_min: float | None) -> float:
    if t2_ci_upper_min is not None:
        return t2_ci_upper_min
    settings = cast("Mapping[str, Any]", report.get("settings") or {})
    return float(settings.get("t2_no_harm_ci_upper_min", DEFAULT_T2_CI_UPPER_MIN))


def rederive_decisions(
    report: Mapping[str, Any],
    rule: str | None = None,
    *,
    ship: ShipConfig | None = None,
    t2_ci_upper_min: float | None = None,
) -> dict[str, Any]:
    """The ``decisions`` section re-derived from the evidence stored in ``report`` (``verdict``).

    ``rule`` defaults to the report's ``g3_rule`` (absent: ``adr-0009``); ``adr-0012-rev1`` also
    reads the ship config (``ship``, else the report's own ship block, else the repository's) and
    the harm-guard margin (``t2_ci_upper_min``, else ``settings.t2_no_harm_ci_upper_min``, else
    0.0).
    A ``val`` report has no verdict: its decisions are the ``not_applicable_val_split`` marker.
    """
    if report.get("split", "test") == "val":
        return not_applicable_decisions(list(cast("Mapping[str, Any]", report["quality"])))
    used = rule if rule is not None else stored_rule(report)
    if used not in RULES:
        raise ValueError(f"unknown G3 rule {used!r}; expected one of {list(RULES)}")
    shipped, fallback, _ = resolve_scope(report, used, ship)
    return rederive(
        report,
        used,
        shipped=shipped,
        fallback=fallback,
        t2_ci_upper_min=_margin(report, t2_ci_upper_min),
    )


@dataclass(frozen=True, slots=True, eq=False)
class VerdictOutcome:
    """What ``eval verdict`` derived (``derive_verdict``)."""

    rule: str  # the rule the decisions were derived under
    stored_rule: str  # the rule of the stored report (adr-0009 when it has no g3_rule)
    decisions: dict[str, Any]
    stored_equals_rederived: bool  # stored decisions vs re-derived under the STORED rule
    document: dict[str, Any]  # the robosearch-g3-verdict-v1 document
    written: Path | None  # verdict.<rule>.json beside the report (``write=True``)


def derive_verdict(
    report_path: Path | str,
    *,
    rule: str | None = None,
    ship: ShipConfig | None = None,
    write: bool = False,
) -> VerdictOutcome:
    """Re-derive the verdicts of a stored report; ``write`` puts them beside it (ADR-0012 D-7.4).

    Never modifies ``report.json`` and never scores a list. ``stored_equals_rederived`` compares the
    stored decisions with the ones re-derived under the report's OWN rule, which is what decides
    the ``eval verdict`` exit code; deriving another ``rule`` is data. A ``val`` report has no
    verdict, so ``write`` is refused for it, and a rev1 verdict file is refused for a report whose
    settings differ from the committed ones (:func:`report_settings_problems`; ``ValueError``).
    """
    path = Path(report_path)
    raw = path.read_bytes()
    report = cast("dict[str, Any]", json.loads(raw.decode("utf-8")))
    validate_report(report)
    own = stored_rule(report)
    used = rule if rule is not None else own
    if used not in RULES:
        raise ValueError(f"unknown G3 rule {used!r}; expected one of {list(RULES)}")
    if write and report.get("split", "test") == "val":
        raise ValueError("a val report carries no verdict: nothing to write")
    if write and used == RULE_REV1:
        problems = report_settings_problems(report, load_eval_config(), used)
        if problems:
            raise ValueError(
                "no verdict file: the report was not decided with the committed settings: "
                + "; ".join(problems)
            )
    decisions = rederive_decisions(report, used, ship=ship)
    same = (
        decisions == report["decisions"]
        if used == own
        else rederive_decisions(report, own, ship=ship) == report["decisions"]
    )
    shipped, fallback, ship_sha = resolve_scope(report, used, ship)
    doc = build_verdict_document(
        report=report,
        report_sha256=hashlib.sha256(raw).hexdigest(),
        stored_rule=own,
        rule=used,
        decisions=decisions,
        ship_sha256=ship_sha,
        shipped=shipped if used == RULE_REV1 else None,
        fallback=fallback if used == RULE_REV1 else None,
        t2_ci_upper_min=_margin(report, None) if used == RULE_REV1 else None,
    )
    written = write_verdict_document(path, used, doc) if write else None
    return VerdictOutcome(used, own, decisions, same, doc, written)
