"""The G3 decision rule of ADR-0009 D6 as a pure function of the evidence.

Per profile ``p`` (paired deltas model - RRF, bootstrap CIs from ``bootstrap.py``)::

    T1_strict    both metrics: mean delta > 0 and CI lower bound > 0           (Tier 1)
    T2_positive  both metrics: mean delta > 0                                  (Tier 2)
    T2_strong    T2_positive and both CI lower bounds > 0
    rule_relearning  the MASKED model's Tier 1 mean delta <= 0 for NDCG@10 or for MRR
                 ('not_applicable' for an empty ablation mask)

    not T1_strict or not T2_positive                           -> FAIL
    T1_strict and T2_strong and flag not raised                -> PASS
    T1_strict and T2_positive and (T2_weak or flag raised)     -> CONDITIONAL
    minimum sample / empty-pool share / Tier 2 coverage unmet  -> not_evaluable (no verdict)

``not_evaluable`` conditions are checked FIRST and always win (also over FAIL): a verdict on
underpowered or partially judged data is withheld, as the ADR says ("never PASS"; "verdict
withheld"). The decisions block still carries ``t1_strict`` and the other flags so a Tier 1 failure
is visible even when the verdict is withheld. A model that was not run, or a masked model that was
not run although the ablation mask is non-empty, cannot produce a PASS: the former is
``not_evaluable``, the latter caps the verdict at ``CONDITIONAL`` (the flag is undetermined).

G3 as a whole: ``pass`` iff all four profiles are PASS; ``fail`` if any is FAIL; else
``not_evaluable`` if any is; else ``conditional`` (PASS or CONDITIONAL only, the user must accept
the CONDITIONAL ones).

Rule ``adr-0012-rev1`` (ADR-0012 D-2; the ``g3_rule`` of a report, absent = ``adr-0009``) replaces
the Tier 2 part of the table and scopes G3 to the shipped profiles::

    T2_no_harm   both Tier 2 metrics: CI UPPER bound >= ci_upper_min (margin zero: an upper bound of
                 exactly 0.0 passes; no tolerance, no minimum effect)
    T2_positive / T2_strong are still computed and reported, as annotations only (a result that
    fails the guard is annotated as harm, never as "no CI entirely below 0")

    not_evaluable conditions (same list, checked first)         -> not_evaluable
    not T1_strict or not T2_no_harm                              -> FAIL
    T1_strict and T2_no_harm and flag in (False, not_applicable) -> PASS   (printed PASS(rev1))
    T1_strict and T2_no_harm and flag in (True, not_run)         -> CONDITIONAL
    a profile served as ``rrf_fallback``                         -> verdict "rrf_fallback"; the
                 table result is kept as ``evidence_verdict`` (informational, never counted)

G3 (rev1) = over the SHIPPED profiles only: ``pass`` iff all are PASS; ``fail`` if any is FAIL; else
``not_evaluable`` if any is; else ``conditional``. Fallback profiles do not enter the conjunction.
The rule is a pure function of the evidence a stored ``report.json`` already holds
(:func:`rederive`): no test fold is scored again to apply it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

__all__ = [
    "DEFAULT_T2_CI_UPPER_MIN",
    "REV1_DECISION_KEYS",
    "RULES",
    "RULE_ADR_0009",
    "RULE_REV1",
    "T2_NOTE_HARM",
    "Decision",
    "DeltaStat",
    "ProfileEvidence",
    "decide_g3",
    "decide_profile",
    "decision_to_json",
    "display_verdict",
    "evidence_from_report",
    "rederive",
    "stored_rule",
]

Verdict = Literal["PASS", "FAIL", "CONDITIONAL", "not_evaluable", "rrf_fallback"]
Flag = Literal[True, False, "not_applicable", "not_run"]
G3 = Literal["pass", "fail", "conditional", "not_evaluable"]
Serving = Literal["model", "rrf_fallback"]
RANKERS_FOR_COVERAGE: Final[tuple[str, ...]] = ("rrf", "model", "masked")
RULE_ADR_0009: Final[str] = "adr-0009"
RULE_REV1: Final[str] = "adr-0012-rev1"
RULES: Final[tuple[str, ...]] = (RULE_ADR_0009, RULE_REV1)
DEFAULT_T2_CI_UPPER_MIN: Final[float] = 0.0
"""Margin of the Tier 2 harm guard (ADR-0012 D-2): exactly zero, pinned against ``eval.yaml``."""
REV1_DECISION_KEYS: Final[frozenset[str]] = frozenset({"t2_no_harm", "tier2_note", "serving"})
T2_NOTE_HARM: Final[str] = "Tier 2 harm (a CI upper bound is below the harm-guard margin)"


@dataclass(frozen=True, slots=True)
class DeltaStat:
    """A paired delta with its cluster-bootstrap CI."""

    mean: float
    ci_lo: float
    ci_hi: float
    n_queries: int
    n_clusters: int

    @classmethod
    def from_json(cls, obj: Mapping[str, Any]) -> DeltaStat:
        lo, hi = obj["ci95"]
        return cls(
            float(obj["mean"]), float(lo), float(hi), int(obj["n_queries"]), int(obj["n_clusters"])
        )


@dataclass(frozen=True, slots=True)
class ProfileEvidence:
    """Everything the rule reads for one profile (all of it is in ``report.json``)."""

    profile: str
    model_run: bool
    n_tier1_test: int
    n_tier1_defined_ndcg: int
    n_tier1_empty_pool: int
    tier1_ndcg: DeltaStat | None
    tier1_mrr: DeltaStat | None
    tier2_ndcg: DeltaStat | None
    tier2_mrr: DeltaStat | None
    masked_ndcg: DeltaStat | None
    masked_mrr: DeltaStat | None
    mask_empty: bool
    masked_run: bool
    coverage: Mapping[str, float | None] = field(default_factory=lambda: {})
    min_queries: int = 50
    min_coverage: float = 0.95
    max_empty_pool_share: float = 0.10


@dataclass(frozen=True, slots=True)
class Decision:
    t1_strict: bool | None
    t2_positive: bool | None
    t2_strong: bool | None
    rule_relearning: Flag | None
    verdict: Verdict
    reasons: tuple[str, ...]
    rule: str = RULE_ADR_0009
    t2_no_harm: bool | None = None
    tier2_note: str | None = None
    serving: Serving | None = None
    evidence_verdict: Verdict | None = None


def _strict(stats: Sequence[DeltaStat | None]) -> bool | None:
    if any(s is None for s in stats):
        return None
    return all(s is not None and s.mean > 0.0 and s.ci_lo > 0.0 for s in stats)


def _positive(stats: Sequence[DeltaStat | None]) -> bool | None:
    if any(s is None for s in stats):
        return None
    return all(s is not None and s.mean > 0.0 for s in stats)


def _no_harm(stats: Sequence[DeltaStat | None], ci_upper_min: float) -> bool | None:
    """Both CI UPPER bounds ``>= ci_upper_min`` (ADR-0012 D-2; the mean plays no role)."""
    if any(s is None for s in stats):
        return None
    return all(s is not None and s.ci_hi >= ci_upper_min for s in stats)


def _flag(ev: ProfileEvidence) -> Flag:
    if ev.mask_empty:
        return "not_applicable"
    if not ev.masked_run or ev.masked_ndcg is None or ev.masked_mrr is None:
        return "not_run"
    return ev.masked_ndcg.mean <= 0.0 or ev.masked_mrr.mean <= 0.0


def _blockers(ev: ProfileEvidence, undefined: bool) -> list[str]:
    """The ``not_evaluable`` conditions (identical in both rules; they are checked first)."""
    blockers: list[str] = []
    if not ev.model_run:
        blockers.append("model not run")
    if ev.n_tier1_defined_ndcg < ev.min_queries:
        blockers.append(
            f"underpowered: {ev.n_tier1_defined_ndcg} Tier 1 queries with a defined NDCG@10 "
            f"(< {ev.min_queries})"
        )
    if ev.n_tier1_test > 0 and ev.n_tier1_empty_pool / ev.n_tier1_test > ev.max_empty_pool_share:
        blockers.append(
            f"empty pools: {ev.n_tier1_empty_pool} of {ev.n_tier1_test} Tier 1 test queries "
            f"(> {ev.max_empty_pool_share:.0%})"
        )
    for ranker in RANKERS_FOR_COVERAGE:
        if ranker not in ev.coverage:
            continue
        cov = ev.coverage[ranker]
        if cov is None or cov < ev.min_coverage:
            shown = "n/a" if cov is None else f"{cov:.3f}"
            blockers.append(
                f"Tier 2 top-10 coverage of {ranker} is {shown} (< {ev.min_coverage}): "
                "stage B judging is missing"
            )
    if ev.model_run and undefined:
        blockers.append("a Tier 1 / Tier 2 delta is undefined (no defined query)")
    return blockers


def _tier2_note(
    t2_positive: bool | None, t2_strong: bool | None, t2_no_harm: bool | None
) -> str | None:
    """The mechanical Tier 2 annotation of ADR-0012 D-2 (how the old CONDITIONAL is reported).

    A result that fails the harm guard says so: the "not positive" wording of D-2 ("no CI entirely
    below 0") would contradict it.
    """
    if t2_positive is None or t2_strong is None:
        return None
    if t2_no_harm is False:
        return T2_NOTE_HARM
    if t2_strong:
        return "Tier 2 strong"
    if t2_positive:
        return "Tier 2 weak (positive means, CIs include 0)"
    return "Tier 2 not positive (a mean <= 0; no CI entirely below 0)"


def decide_profile(
    ev: ProfileEvidence,
    rule: str = RULE_ADR_0009,
    *,
    serving: Serving = "model",
    t2_ci_upper_min: float = DEFAULT_T2_CI_UPPER_MIN,
) -> Decision:
    """Apply the verdict table of ``rule`` to one profile (see the module docstring).

    ``rule`` is ``adr-0009`` (the default: a report without ``g3_rule``) or ``adr-0012-rev1``.
    ``serving="rrf_fallback"`` (rev1 only) turns the verdict into ``rrf_fallback`` and keeps the
    table result as ``evidence_verdict``. ``t2_ci_upper_min`` is the rev1 harm-guard margin.
    """
    if rule not in RULES:
        raise ValueError(f"unknown G3 rule {rule!r}; expected one of {list(RULES)}")
    if rule == RULE_ADR_0009:
        if serving != "model":
            raise ValueError("serving=rrf_fallback exists only under the adr-0012-rev1 rule")
        return _decide_adr0009(ev)
    return _decide_rev1(ev, serving, t2_ci_upper_min)


def _decide_adr0009(ev: ProfileEvidence) -> Decision:
    t1 = [ev.tier1_ndcg, ev.tier1_mrr]
    t2 = [ev.tier2_ndcg, ev.tier2_mrr]
    t1_strict = _strict(t1) if ev.model_run else None
    t2_positive = _positive(t2) if ev.model_run else None
    t2_strong = (
        None
        if not ev.model_run or t2_positive is None
        else bool(t2_positive and _strict(t2) is True)
    )
    flag: Flag | None = _flag(ev) if ev.model_run else None

    blockers = _blockers(ev, t1_strict is None or t2_positive is None)
    if blockers:
        return Decision(t1_strict, t2_positive, t2_strong, flag, "not_evaluable", tuple(blockers))

    reasons: list[str] = []
    if not t1_strict:
        reasons.append("Tier 1: not (both deltas > 0 with CI lower bound > 0)")
    if not t2_positive:
        reasons.append("Tier 2: not both mean deltas > 0")
    if reasons:
        return Decision(t1_strict, t2_positive, t2_strong, flag, "FAIL", tuple(reasons))
    if t2_strong and flag in (False, "not_applicable"):
        return Decision(t1_strict, t2_positive, t2_strong, flag, "PASS", ("all conditions met",))
    if not t2_strong:
        reasons.append("Tier 2 evidence is weak: positive means, a CI contains 0")
    if flag is True:
        reasons.append("rule_relearning: the masked model does not beat RRF on Tier 1")
    if flag == "not_run":
        reasons.append("the masked model was not run: rule_relearning is undetermined")
    return Decision(t1_strict, t2_positive, t2_strong, flag, "CONDITIONAL", tuple(reasons))


def _decide_rev1(ev: ProfileEvidence, serving: Serving, ci_upper_min: float) -> Decision:
    t1 = [ev.tier1_ndcg, ev.tier1_mrr]
    t2 = [ev.tier2_ndcg, ev.tier2_mrr]
    t1_strict = _strict(t1) if ev.model_run else None
    t2_positive = _positive(t2) if ev.model_run else None
    t2_strong = (
        None
        if not ev.model_run or t2_positive is None
        else bool(t2_positive and _strict(t2) is True)
    )
    t2_no_harm = _no_harm(t2, ci_upper_min) if ev.model_run else None
    flag: Flag | None = _flag(ev) if ev.model_run else None
    note = _tier2_note(t2_positive, t2_strong, t2_no_harm)

    def make(verdict: Verdict, reasons: Sequence[str], with_note: bool) -> Decision:
        shown = [*reasons, note] if with_note and note is not None else list(reasons)
        if serving == "rrf_fallback":
            return Decision(
                t1_strict, t2_positive, t2_strong, flag, "rrf_fallback", tuple(shown),
                RULE_REV1, t2_no_harm, note, "rrf_fallback", verdict,
            )  # fmt: skip
        return Decision(
            t1_strict, t2_positive, t2_strong, flag, verdict, tuple(shown),
            RULE_REV1, t2_no_harm, note, "model", None,
        )  # fmt: skip

    blockers = _blockers(ev, t1_strict is None or t2_no_harm is None)
    if blockers:
        return make("not_evaluable", blockers, with_note=False)
    reasons: list[str] = []
    if not t1_strict:
        reasons.append("Tier 1: not (both deltas > 0 with CI lower bound > 0)")
    if not t2_no_harm:
        reasons.append(
            f"Tier 2 harm guard: a CI upper bound is below {ci_upper_min} "
            "(significantly worse than RRF)"
        )
    if reasons:
        return make("FAIL", reasons, with_note=True)
    if flag in (False, "not_applicable"):
        return make("PASS", ("all conditions met (rev1)",), with_note=True)
    if flag is True:
        reasons.append("rule_relearning: the masked model does not beat RRF on Tier 1")
    else:
        reasons.append("the masked model was not run: rule_relearning is undetermined")
    return make("CONDITIONAL", reasons, with_note=True)


def decide_g3(verdicts: Mapping[str, Verdict], shipped: Collection[str] | None = None) -> G3:
    """The conjunction over profiles (see the module docstring).

    ``shipped`` (rev1) restricts it to the shipped profiles: every other entry (the
    ``rrf_fallback`` ones) is ignored. A shipped profile without a verdict is ``not_evaluable``
    (so is an empty ``shipped``).
    """
    if shipped is None:
        values = list(verdicts.values())
    else:
        values = [verdicts.get(name, "not_evaluable") for name in shipped]
    if "FAIL" in values:
        return "fail"
    if "not_evaluable" in values or "rrf_fallback" in values or not values:
        return "not_evaluable"
    if "CONDITIONAL" in values:
        return "conditional"
    return "pass"


def decision_to_json(d: Decision) -> dict[str, Any]:
    out: dict[str, Any] = {
        "t1_strict": d.t1_strict,
        "t2_positive": d.t2_positive,
        "t2_strong": d.t2_strong,
        "rule_relearning": d.rule_relearning,
        "verdict": d.verdict,
        "reasons": list(d.reasons),
    }
    if d.rule == RULE_REV1:  # the adr-0009 decisions keep their exact historical shape
        out["t2_no_harm"] = d.t2_no_harm
        out["tier2_note"] = d.tier2_note
        out["serving"] = d.serving
        if d.evidence_verdict is not None:
            out["evidence_verdict"] = d.evidence_verdict
    return out


def display_verdict(verdict: object, rule: str) -> str:
    """``PASS(rev1)`` under the rev1 rule, the verdict string otherwise (``report.md``, the CLI)."""
    return "PASS(rev1)" if rule == RULE_REV1 and verdict == "PASS" else str(verdict)


def stored_rule(report: Mapping[str, Any]) -> str:
    """The ``g3_rule`` of a report; a report without the field is an ``adr-0009`` report."""
    rule = report.get("g3_rule", RULE_ADR_0009)
    if rule not in RULES:
        raise ValueError(f"unknown g3_rule {rule!r} in the report; expected one of {list(RULES)}")
    return str(rule)


def rederive(
    report: Mapping[str, Any],
    rule: str,
    *,
    shipped: Collection[str] = (),
    fallback: Collection[str] = (),
    t2_ci_upper_min: float = DEFAULT_T2_CI_UPPER_MIN,
) -> dict[str, Any]:
    """The ``decisions`` section of ``report`` under ``rule`` (pure; reads the stored evidence).

    Under ``adr-0012-rev1`` ``shipped`` / ``fallback`` partition the profiles of the report (the
    ship config); under ``adr-0009`` they are not read.
    """
    if rule not in RULES:
        raise ValueError(f"unknown G3 rule {rule!r}; expected one of {list(RULES)}")
    names = list(cast("Mapping[str, Any]", report["quality"]))
    shipped_set, fallback_set = frozenset(shipped), frozenset(fallback)
    if rule == RULE_REV1:
        if shipped_set & fallback_set:
            raise ValueError(
                f"profiles both shipped and fallback: {sorted(shipped_set & fallback_set)}"
            )
        unknown = [n for n in names if n not in shipped_set | fallback_set]
        if unknown:
            raise ValueError(f"profiles {unknown} are neither shipped nor rrf_fallback")
    out: dict[str, Any] = {}
    verdicts: dict[str, Verdict] = {}
    for name in names:
        evidence = evidence_from_report(report, name)
        if rule == RULE_ADR_0009:
            decision = decide_profile(evidence)
        else:
            decision = decide_profile(
                evidence,
                rule,
                serving="rrf_fallback" if name in fallback_set else "model",
                t2_ci_upper_min=t2_ci_upper_min,
            )
        out[name] = decision_to_json(decision)
        verdicts[name] = decision.verdict
    out["g3"] = decide_g3(verdicts) if rule == RULE_ADR_0009 else decide_g3(verdicts, shipped_set)
    return out


# ------------------------------------------------------------------------------ from a report
def _stat(obj: Mapping[str, Any] | None) -> DeltaStat | None:
    return None if obj is None else DeltaStat.from_json(obj)


def evidence_from_report(report: Mapping[str, Any], profile: str) -> ProfileEvidence:
    """Rebuild the evidence of ``profile`` from a stored ``report.json`` (``verdict`` command)."""
    q = cast("Mapping[str, Any]", report["quality"][profile])
    st = cast("Mapping[str, Any]", report["settings"])
    t1 = cast("Mapping[str, Any]", q["tier1"])
    t2 = cast("Mapping[str, Any]", q["tier2"])
    n = cast("Mapping[str, Any]", q["n"])
    delta1 = cast("Mapping[str, Any]", t1.get("delta") or {})
    delta2 = cast("Mapping[str, Any]", t2.get("delta") or {})
    masked_delta = cast("Mapping[str, Any]", t1.get("masked_delta") or {})
    cov_obj = cast("Mapping[str, Any]", t2.get("coverage") or {})
    coverage: dict[str, float | None] = {}
    for ranker, entry in cov_obj.items():
        if entry is None:
            continue
        value = cast("Mapping[str, Any]", entry).get("top10_coverage")
        coverage[ranker] = None if value is None else float(value)
    return ProfileEvidence(
        profile=profile,
        model_run=t1.get("model") is not None,
        n_tier1_test=int(n["tier1_test"]),
        n_tier1_defined_ndcg=int(n["tier1_defined_ndcg"]),
        n_tier1_empty_pool=int(n.get("empty_pool_tier1", n["empty_pool"])),
        tier1_ndcg=_stat(delta1.get("ndcg@10")),
        tier1_mrr=_stat(delta1.get("mrr")),
        tier2_ndcg=_stat(delta2.get("ndcg@10")),
        tier2_mrr=_stat(delta2.get("mrr")),
        masked_ndcg=_stat(masked_delta.get("ndcg@10")),
        masked_mrr=_stat(masked_delta.get("mrr")),
        mask_empty=bool(q.get("mask_empty", False)),
        masked_run=t1.get("masked") is not None,
        coverage=coverage,
        min_queries=int(st["min_queries"]),
        min_coverage=float(st["min_coverage"]),
        max_empty_pool_share=float(st["max_empty_pool_share"]),
    )
