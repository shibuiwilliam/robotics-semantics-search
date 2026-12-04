"""The decisions of the gate as pure functions of the evidence (ADR-0013 D-8, D-13).

* :func:`table_verdict`: ONE model against RRF, the ADR-0012 D-2 table with the thresholds of
  condition P, independent of ``ship.yaml``. ``not_evaluable`` is checked first and wins; a missing
  or unverifiable masked twin (non-empty ablation mask) is ``not_evaluable``, never CONDITIONAL.
* :func:`candidate_decision`: ``promote`` / ``refuse`` / ``not_evaluable`` from P, A, Z and N1 to
  N5. Condition Z (ADR-0019 D-3) is given as a :class:`ZOutcome`; ``None`` means "not applied"
  (a negative control, or a replay of a report that predates Z). A Z that is ``not_evaluable``
  (degenerate ensemble, undefined metric) makes the decision ``not_evaluable`` through the
  precondition ``P.null_models``; a failed Z is ``refuse``.
* :func:`pointer_action` and the pointer builders of D-13.4.

Nothing here reads a file, and latency is not an input.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Final, Literal

from robosearch.ltr._eval.verdict import RULE_REV1, DeltaStat, ProfileEvidence, decide_profile
from robosearch.ltr._promotion.config import PromotionConfig
from robosearch.ltr._promotion.ledger import CandidateDecision, PointerChange, Verdict
from robosearch.ltr._promotion.nullz import ZOutcome
from robosearch.ltr._promotion.pointer import (
    Demotion,
    Experiment,
    ModelBlock,
    Override,
    Pointer,
    Previous,
    RestoredModel,
    build_pointer,
)
from robosearch.schemas import RankingProfile, experiment_id_of

__all__ = [
    "FAILING",
    "Condition",
    "Decision",
    "IncumbentDeltas",
    "ModelResult",
    "NegativeControlResult",
    "candidate_decision",
    "demotion_pointer",
    "experiment_of",
    "negative_control_result",
    "pointer_action",
    "previous_of",
    "promotion_pointer",
    "table_verdict",
]

NegativeControlResult = Literal["refused", "satisfies_promote_rule", "not_evaluable"]
FAILING: Final[frozenset[str]] = frozenset({"FAIL", "CONDITIONAL"})
CORRUPTION_PROFILE: Final[RankingProfile] = RankingProfile.training_data_mining
NO_EXPERIMENT_BP: Final[int] = 10_000


@dataclass(frozen=True, slots=True)
class ModelResult:
    """One model measured against RRF on the gate set."""

    model_sha256: str
    evidence: ProfileEvidence  # thresholds are overridden by the promotion config
    n_tier2_defined: int
    targets: Mapping[str, str]  # section 1.3 target name -> status on this set
    corrupted: tuple[int | None, int | None] = (None, None)  # shown corrupted (tier 1, tier 2)


@dataclass(frozen=True, slots=True)
class IncumbentDeltas:
    """Paired deltas candidate - incumbent (``None``: undefined)."""

    t1_ndcg: DeltaStat | None
    t1_mrr: DeltaStat | None
    t2_ndcg: DeltaStat | None
    t2_mrr: DeltaStat | None


@dataclass(frozen=True, slots=True)
class Condition:
    id: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class Decision:
    decision: CandidateDecision
    conditions: tuple[Condition, ...]
    reasons: tuple[str, ...]


def _thresholds(ev: ProfileEvidence, config: PromotionConfig) -> ProfileEvidence:
    e = config.eligibility
    return replace(
        ev,
        min_queries=e.min_tier1_defined_ndcg,
        min_coverage=e.min_tier2_top10_coverage,
        max_empty_pool_share=e.max_empty_pool_share,
    )


def _coverage_ok(value: float | None, config: PromotionConfig) -> bool:
    return value is not None and value >= config.eligibility.min_tier2_top10_coverage


def _shown(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _empty_share(ev: ProfileEvidence) -> float:
    return ev.n_tier1_empty_pool / ev.n_tier1_test if ev.n_tier1_test > 0 else 0.0


def _masked_missing(ev: ProfileEvidence) -> bool:
    return not ev.mask_empty and (
        not ev.masked_run or ev.masked_ndcg is None or ev.masked_mrr is None
    )


def table_verdict(result: ModelResult, config: PromotionConfig) -> tuple[Verdict, tuple[str, ...]]:
    """The served verdict of D-13.3 (also condition A for a candidate)."""
    ev = _thresholds(result.evidence, config)
    e = config.eligibility
    blockers: list[str] = []
    if not ev.model_run:
        blockers.append("model not run")
    if ev.n_tier1_defined_ndcg < e.min_tier1_defined_ndcg:
        blockers.append(
            f"{ev.n_tier1_defined_ndcg} Tier 1 queries with a defined NDCG@10 "
            f"(< {e.min_tier1_defined_ndcg})"
        )
    if result.n_tier2_defined < e.min_tier2_evaluable:
        blockers.append(
            f"{result.n_tier2_defined} evaluable Tier 2 queries (< {e.min_tier2_evaluable})"
        )
    if _empty_share(ev) > e.max_empty_pool_share:
        blockers.append(f"empty-pool share {_empty_share(ev):.3f} (> {e.max_empty_pool_share})")
    rankers = ("rrf", "model") if ev.mask_empty else ("rrf", "model", "masked")
    for ranker in rankers:
        value = ev.coverage.get(ranker)
        if not _coverage_ok(value, config):
            blockers.append(
                f"Tier 2 top-10 coverage of {ranker} is {_shown(value)} "
                f"(< {e.min_tier2_top10_coverage})"
            )
    if _masked_missing(ev):
        blockers.append("the masked twin is missing or unverifiable (non-empty ablation mask)")
    if any(s is None for s in (ev.tier1_ndcg, ev.tier1_mrr, ev.tier2_ndcg, ev.tier2_mrr)):
        blockers.append("a Tier 1 / Tier 2 delta against RRF is undefined")
    if blockers:
        return "not_evaluable", tuple(blockers)
    decision = decide_profile(
        ev,
        RULE_REV1,
        serving="model",
        t2_ci_upper_min=config.absolute.t2_no_harm_ci_upper_min,
    )
    if decision.verdict == "rrf_fallback":  # serving="model" never yields it
        raise AssertionError("a gate verdict cannot be rrf_fallback")
    return decision.verdict, decision.reasons


def _eligibility(
    candidate: ModelResult,
    incumbent: ModelResult | None,
    deltas: IncumbentDeltas | None,
    config: PromotionConfig,
) -> list[Condition]:
    """Condition P (freshness, look budget and verification were checked before the look)."""
    ev = candidate.evidence
    e = config.eligibility
    out = [
        Condition(
            "P.tier1_queries",
            ev.n_tier1_defined_ndcg >= e.min_tier1_defined_ndcg,
            f"{ev.n_tier1_defined_ndcg} Tier 1 queries with a defined NDCG@10 "
            f"(need {e.min_tier1_defined_ndcg})",
        ),
        Condition(
            "P.tier2_queries",
            candidate.n_tier2_defined >= e.min_tier2_evaluable,
            f"{candidate.n_tier2_defined} evaluable Tier 2 queries (need {e.min_tier2_evaluable})",
        ),
        Condition(
            "P.empty_pool",
            _empty_share(ev) <= e.max_empty_pool_share,
            f"empty-pool share {_empty_share(ev):.3f} (at most {e.max_empty_pool_share})",
        ),
    ]
    compared: list[tuple[str, float | None]] = [
        ("rrf", ev.coverage.get("rrf")),
        ("candidate", ev.coverage.get("model")),
    ]
    if not ev.mask_empty:
        compared.append(("candidate_masked", ev.coverage.get("masked")))
    if incumbent is not None:
        compared.append(("incumbent", incumbent.evidence.coverage.get("model")))
    for name, value in compared:
        out.append(
            Condition(
                f"P.coverage.{name}",
                _coverage_ok(value, config),
                f"Tier 2 top-10 coverage of {name} is {_shown(value)} "
                f"(need {e.min_tier2_top10_coverage})",
            )
        )
    undefined = (
        not ev.model_run
        or _masked_missing(ev)
        or any(s is None for s in (ev.tier1_ndcg, ev.tier1_mrr, ev.tier2_ndcg, ev.tier2_mrr))
    )
    if incumbent is not None:
        undefined = (
            undefined
            or deltas is None
            or any(
                s is None for s in (deltas.t1_ndcg, deltas.t1_mrr, deltas.t2_ndcg, deltas.t2_mrr)
            )
        )
    out.append(
        Condition(
            "P.defined",
            not undefined,
            "every compared ranker ran and every delta is defined",
        )
    )
    return out


def _interval(stat: DeltaStat | None) -> str:
    if stat is None:
        return "undefined"
    return f"{stat.mean:+.4f} [{stat.ci_lo:+.4f}, {stat.ci_hi:+.4f}]"


def _z_conditions(z: ZOutcome) -> list[Condition]:
    """The four ``Z.<family>.<metric>`` conditions (a comparison that was not evaluable inside a
    failed result counts as not passed). The bound quoted is the one Z was DECIDED with (the
    stored settings on a replay), never the current config's."""
    assert z.result is not None
    bound = z.ci_lower_bound_gt
    out: list[Condition] = []
    for c in z.result.comparisons:
        if c.status == "not_evaluable":
            detail = f"not evaluable: {c.reason}"
        else:
            detail = (
                f"candidate {_shown(c.candidate_mean)}, {c.n_members} null rankers: max "
                f"{_shown(c.null_max)} (rank {'pass' if c.rank_pass else 'fail'}); paired gain "
                f"{_shown(c.mean_delta)} lower bound {_shown(c.ci_lo)} (need > {bound}: "
                f"{'pass' if c.interval_pass else 'fail'})"
            )
        out.append(Condition(c.name, c.status == "pass", detail))
    return out


def candidate_decision(
    profile: RankingProfile,
    *,
    candidate: ModelResult,
    a_verdict: Verdict,
    incumbent: ModelResult | None,
    deltas: IncumbentDeltas | None,
    config: PromotionConfig,
    z: ZOutcome | None = None,
) -> Decision:
    """``promote`` iff P, A, Z (all four comparisons, when ``z`` is given), N5 and, with a model
    incumbent, N1 to N4.

    ``a_verdict`` is the candidate's effective verdict against RRF (its verdict of record if it has
    one). ``incumbent`` is the incumbent as measured in THIS run, also when it is found failing.
    ``z`` is condition Z of ADR-0019 D-3; ``None`` skips it (negative control, old-report replay).
    """
    conditions = _eligibility(candidate, incumbent, deltas, config)
    if z is not None:
        conditions.append(
            Condition(
                "P.null_models",
                z.status != "not_evaluable",
                "the null rankers of condition Z were evaluable"
                if z.status != "not_evaluable"
                else f"condition Z is not evaluable: {z.reason}",
            )
        )
    eligible = all(c.passed for c in conditions)
    n = config.non_regression
    rest = [
        Condition("A", a_verdict == "PASS", f"candidate against RRF: {a_verdict}"),
    ]
    if z is not None and z.result is not None:
        rest += _z_conditions(z)
    if profile is CORRUPTION_PROFILE:
        t1, t2 = candidate.corrupted
        ok = (
            t1 is not None
            and t2 is not None
            and t1 <= n.n5_max_corrupted
            and t2 <= n.n5_max_corrupted
        )
        rest.append(Condition("N5", ok, f"corrupted segments shown: tier 1 {t1}, tier 2 {t2}"))
    if incumbent is not None:
        d = deltas or IncumbentDeltas(None, None, None, None)
        s = d.t1_ndcg
        rest.append(
            Condition(
                "N1",
                s is not None
                and s.mean > n.n1_tier1_ndcg_mean_gt
                and s.ci_lo > n.n1_tier1_ndcg_ci_lo_gt,
                f"Tier 1 NDCG@10 candidate - incumbent {_interval(s)}",
            )
        )
        s = d.t1_mrr
        rest.append(
            Condition(
                "N2",
                s is not None
                and s.mean >= n.n2_tier1_mrr_mean_ge
                and s.ci_hi >= n.n2_tier1_mrr_ci_hi_ge,
                f"Tier 1 MRR candidate - incumbent {_interval(s)}",
            )
        )
        for name, s in (("ndcg@10", d.t2_ndcg), ("mrr", d.t2_mrr)):
            rest.append(
                Condition(
                    f"N3.{name}",
                    s is not None
                    and s.mean >= n.n3_tier2_mean_ge
                    and s.ci_hi >= n.n3_tier2_ci_hi_ge,
                    f"Tier 2 {name} candidate - incumbent {_interval(s)}",
                )
            )
        met = sorted(k for k, v in incumbent.targets.items() if v == "met")
        lost = [k for k in met if candidate.targets.get(k) != "met"]
        rest.append(
            Condition(
                "N4",
                not lost,
                f"targets the incumbent meets: {met or 'none'}; not met by the candidate: "
                f"{lost or 'none'}",
            )
        )
    conditions += rest
    failed = tuple(f"{c.id}: {c.detail}" for c in conditions if not c.passed)
    if not eligible:
        return Decision("not_evaluable", tuple(conditions), failed)
    if failed:
        return Decision("refuse", tuple(conditions), failed)
    return Decision("promote", tuple(conditions), ("all conditions met",))


def negative_control_result(decision: Decision) -> NegativeControlResult:
    """What a negative control showed (D-10.5; G4 item 5 as amended by ADR-0019 D-2: the control
    is judged by the rule WITHOUT condition Z, so its decision never carries Z conditions).

    ``refused`` needs the decision ``refuse`` WITH every precondition (the ``P.`` conditions)
    passed: a degraded model the gate could not evaluate was not refused by it.
    """
    if decision.decision == "promote":
        return "satisfies_promote_rule"
    preconditions = [c for c in decision.conditions if c.id.startswith("P.")]
    if decision.decision == "refuse" and preconditions and all(c.passed for c in preconditions):
        return "refused"
    return "not_evaluable"


def pointer_action(
    candidate: CandidateDecision, served_verdicts: Mapping[str, str]
) -> PointerChange:
    """D-13.4: promotion if the candidate is promoted, else demotion if any served model failed."""
    if candidate == "promote":
        return "promotion"
    if any(v in FAILING for v in served_verdicts.values()):
        return "demotion"
    return "none"


# ------------------------------------------------------------------------------ pointers
def previous_of(before: Pointer | None) -> Previous:
    """The ``previous`` block that restores the state of ``before`` (``None``: nothing served)."""
    if before is None:
        return Previous(
            version=None,
            model_sha256=None,
            manifest_sha256=None,
            masked_model_sha256=None,
            evidence=None,
            experiment=None,
        )
    return Previous(
        version=before.version,
        model_sha256=before.model_sha256,
        manifest_sha256=before.manifest_sha256,
        masked_model_sha256=before.masked_model_sha256,
        evidence=before.evidence,
        experiment=before.experiment,
    )


def experiment_of(
    profile: RankingProfile,
    treatment: ModelBlock | None,
    control: ModelBlock | None,
    share_bp: int,
) -> Experiment | None:
    """The experiment of two arms; ``None`` for ``share_bp`` 10000 or when both arms are RRF."""
    if share_bp >= NO_EXPERIMENT_BP or (treatment is None and control is None):
        return None
    control_version = None if control is None else control.version
    return Experiment(
        experiment_id=experiment_id_of(
            profile,
            control_version,
            None if treatment is None else treatment.version,
            share_bp,
        ),
        control_version=control_version,
        control_model_sha256=None if control is None else control.model_sha256,
        control_manifest_sha256=None if control is None else control.manifest_sha256,
        control_masked_model_sha256=None if control is None else control.masked_model_sha256,
        control_evidence=None if control is None else control.evidence,
        treatment_share_bp=share_bp,
    )


def promotion_pointer(
    profile: RankingProfile,
    before: Pointer | None,
    candidate: ModelBlock,
    *,
    share_bp: int,
    control: ModelBlock | None,
    replaced: tuple[Demotion, ...],
    written_at: datetime,
) -> Pointer:
    """The pointer of a promotion; ``control`` is the eligible previous model (``None``: RRF)."""
    return build_pointer(
        profile,
        "promotion",
        served=candidate,
        experiment=experiment_of(profile, candidate, control, share_bp),
        demotions=replaced,
        previous=previous_of(before),
        written_at=written_at,
    )


def demotion_pointer(
    before: Pointer,
    failing: Mapping[Literal["served", "control"], Demotion],
    *,
    still_restored: tuple[RestoredModel, ...],
    written_at: datetime,
) -> Pointer:
    """Each failing arm gets version null (RRF); a passing arm keeps its model and evidence.

    ``still_restored``: restore overrides of SURVIVING arms whose latest verdict of record is still
    FAIL or CONDITIONAL (kept so that health keeps saying so).
    """
    if not failing:
        raise ValueError("a demotion needs at least one failing arm")
    served = None if "served" in failing else before.block()
    control = None if "control" in failing else before.control_block()
    share = None if before.experiment is None else before.experiment.treatment_share_bp
    experiment = None if share is None else experiment_of(before.profile, served, control, share)
    order: tuple[Literal["served", "control"], ...] = ("served", "control")
    return build_pointer(
        before.profile,
        "demotion",
        served=served,
        experiment=experiment,
        demotions=tuple(failing[r] for r in order if r in failing),
        override=None
        if not still_restored
        else Override(kind="restored_failed_model", restored=still_restored),
        previous=previous_of(before),
        written_at=written_at,
    )
