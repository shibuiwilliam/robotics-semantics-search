"""``verdict.<rule>.json``: the verdicts re-derived from a STORED report (ADR-0012 D-7.4).

``report.json`` is the evidence of five test-fold evaluations and its ``quality_digest`` is pinned,
so a new rule never rewrites it: the derived verdicts go to ``verdict.<rule>.json`` BESIDE it
(schema ``robosearch-g3-verdict-v1``). The document is a pure function of the report bytes, the rule
and the ship config (no timestamp, canonical JSON), so deriving twice writes identical bytes.

Keys: ``g3_rule``, ``source_run_id``, ``source_report_sha256`` (the bytes of ``report.json``),
``source_quality_digest``, ``source_g3_rule``, ``ship_config_sha256``, ``decisions`` and the honesty
line ``evaluated_after_test_looks: 5`` (ADR-0012 D-5); additive: ``ship`` (the two profile lists),
``t2_no_harm_ci_upper_min`` and ``targets`` (the absolute targets on the list each profile serves).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from robosearch.ltr._eval.fsio import atomic_write_bytes, canonical_json
from robosearch.ltr._eval.served import served_targets_for_report
from robosearch.ltr._eval.verdict import RULE_REV1

__all__ = [
    "EVALUATED_AFTER_TEST_LOOKS",
    "VERDICT_SCHEMA",
    "build_verdict_document",
    "verdict_path",
    "write_verdict_document",
]

VERDICT_SCHEMA: Final[str] = "robosearch-g3-verdict-v1"
EVALUATED_AFTER_TEST_LOOKS: Final[int] = 5
"""ADR-0012 D-5: the test fold had been scored five times when the rule was revised."""


def verdict_path(report_path: Path, rule: str) -> Path:
    """``verdict.<rule>.json`` in the directory of ``report_path``."""
    return report_path.parent / f"verdict.{rule}.json"


def build_verdict_document(
    *,
    report: Mapping[str, Any],
    report_sha256: str,
    stored_rule: str,
    rule: str,
    decisions: Mapping[str, Any],
    ship_sha256: str | None,
    shipped: list[str] | None,
    fallback: list[str] | None,
    t2_ci_upper_min: float | None,
) -> dict[str, Any]:
    """The verdict document (module docstring); rev1 adds ship, margin and the served targets."""
    doc: dict[str, Any] = {
        "schema": VERDICT_SCHEMA,
        "g3_rule": rule,
        "source_run_id": report["run_id"],
        "source_report_sha256": report_sha256,
        "source_quality_digest": report["quality_digest"],
        "source_g3_rule": stored_rule,
        "ship_config_sha256": ship_sha256,
        "decisions": dict(decisions),
        "evaluated_after_test_looks": EVALUATED_AFTER_TEST_LOOKS,
    }
    if rule == RULE_REV1:
        doc["ship"] = {"shipped_model_profiles": shipped, "rrf_fallback_profiles": fallback}
        doc["t2_no_harm_ci_upper_min"] = t2_ci_upper_min
        doc["targets"] = served_targets_for_report(report, frozenset(fallback or ()))
    return doc


def write_verdict_document(report_path: Path, rule: str, doc: Mapping[str, Any]) -> Path:
    """Write ``doc`` atomically beside ``report_path`` (never touches ``report.json``)."""
    target = verdict_path(report_path, rule)
    if (
        target.resolve() == report_path.resolve()
    ):  # cannot happen with the fixed name; belt and braces
        raise ValueError("the verdict file must not overwrite the report")
    atomic_write_bytes(target, (canonical_json(doc, indent=1) + "\n").encode())
    return target
