"""The development decision rules of ADR-0019 as pure functions (no I/O, no stack).

* **D-5 train selection** (:func:`select_ja_candidate`): eligible = all eight mean deltas
  (4 profiles x NDCG@10 / MRR, candidate minus C0) ``>= -0.01`` (inclusive) and both
  ``sensor_anomaly_debug`` deltas ``>= 0``; chosen = the eligible candidate with the largest
  ``training_data_mining`` MRR delta if that is ``> 0``, ties in the order J1, J2, J3; none
  eligible, or no positive mining MRR delta: no fix. An undefined mean (no query) cannot be shown
  to satisfy a bound, so it makes a candidate ineligible.
* **D-5 val confirmation** (:func:`confirm_ja_candidate`): (a) mining MRR interval lower bound
  ``> 0`` and mining NDCG@10 mean ``>= 0``; (b) every profile and metric: mean ``>= -0.01`` and
  interval upper bound ``>= 0``; (c) both anomaly means ``>= 0``.
* **D-9 criteria** (:func:`evaluate_s1`, :func:`evaluate_s3`): S1 candidate minus RRF on the base
  val queries, NDCG@10 and MRR mean ``> 0`` with interval lower bound ``> 0``, masked twin mean
  ``> 0`` on both; S3 on the val ``description`` queries, interval upper bound ``>= 0`` on both.
  S2 is condition Z (``ltr/_nulls/zstat``) and is not re-implemented here.
* **D-6 adoption** (:func:`decide_augmentation`): paired NDCG@10 interval lower bound ``> 0`` on
  the val ``description`` queries and the augmented candidate meets S1.

A statistic that is ``None`` (no query to compute it from) never passes: ``not_evaluable`` for S1
and S3, a failed condition for the confirmation.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from robosearch.ltr._eval.bootstrap import BootstrapResult
from robosearch.schemas import RankingProfile

__all__ = [
    "ANOMALY",
    "CANDIDATE_ORDER",
    "METRICS",
    "MINING",
    "MIN_MEAN_DELTA",
    "Adoption",
    "Condition",
    "Confirmation",
    "CriterionResult",
    "Selection",
    "confirm_ja_candidate",
    "decide_augmentation",
    "evaluate_s1",
    "evaluate_s3",
    "select_ja_candidate",
]

CANDIDATE_ORDER: Final[tuple[str, ...]] = ("J1", "J2", "J3")
METRICS: Final[tuple[str, ...]] = ("ndcg@10", "mrr")
MIN_MEAN_DELTA: Final[float] = -0.01
ANOMALY: Final[str] = RankingProfile.sensor_anomaly_debug.value
MINING: Final[str] = RankingProfile.training_data_mining.value
_PROFILES: Final[tuple[str, ...]] = tuple(p.value for p in RankingProfile)
Status = Literal["pass", "fail", "not_evaluable"]
MeanDeltas = Mapping[str, Mapping[str, float | None]]
Stats = Mapping[str, Mapping[str, BootstrapResult | None]]


@dataclass(frozen=True, slots=True)
class Condition:
    """One named check with the numbers behind it."""

    name: str
    ok: bool
    detail: str

    def to_json(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail}


# ------------------------------------------------------------------------------- D-5 selection
@dataclass(frozen=True, slots=True)
class Selection:
    """Outcome of the train-fold selection."""

    eligible: tuple[str, ...]
    reasons: Mapping[str, tuple[str, ...]]  # per ineligible candidate
    mining_mrr_delta: Mapping[str, float | None]
    chosen: str | None
    reason: str

    def to_json(self) -> dict[str, Any]:
        return {
            "eligible": list(self.eligible),
            "ineligible": {k: list(v) for k, v in sorted(self.reasons.items())},
            "mining_mrr_delta": dict(sorted(self.mining_mrr_delta.items())),
            "chosen": self.chosen,
            "reason": self.reason,
        }


def _ineligible_reasons(deltas: MeanDeltas) -> tuple[str, ...]:
    reasons: list[str] = []
    for profile in _PROFILES:
        for metric in METRICS:
            value = deltas.get(profile, {}).get(metric)
            if value is None:
                reasons.append(f"{profile} {metric}: undefined")
                continue
            if value < MIN_MEAN_DELTA:
                reasons.append(f"{profile} {metric}: {value:+.6f} < {MIN_MEAN_DELTA}")
            if profile == ANOMALY and value < 0.0:
                reasons.append(f"{ANOMALY} {metric}: {value:+.6f} < 0")
    return tuple(reasons)


def select_ja_candidate(
    deltas: Mapping[str, MeanDeltas], order: tuple[str, ...] = CANDIDATE_ORDER
) -> Selection:
    """Apply the D-5 eligibility and choice rule to ``deltas[candidate][profile][metric]``.

    Candidates absent from ``deltas`` are not considered; an id outside ``order`` is an error.
    """
    unknown = sorted(set(deltas) - set(order))
    if unknown:
        raise ValueError(f"unknown candidate ids: {unknown}")
    eligible: list[str] = []
    reasons: dict[str, tuple[str, ...]] = {}
    mining: dict[str, float | None] = {}
    for cand in order:
        if cand not in deltas:
            continue
        mining[cand] = deltas[cand].get(MINING, {}).get("mrr")
        why = _ineligible_reasons(deltas[cand])
        if why:
            reasons[cand] = why
        else:
            eligible.append(cand)
    if not eligible:
        return Selection((), reasons, mining, None, "no candidate is eligible: no fix")
    chosen: str | None = None
    best = 0.0
    for cand in eligible:  # J1, J2, J3 order: a tie keeps the earlier candidate
        value = mining[cand]
        assert value is not None  # eligible implies defined
        if value > best:
            best, chosen = value, cand
    if chosen is None:
        return Selection(
            tuple(eligible),
            reasons,
            mining,
            None,
            "no eligible candidate has a training_data_mining MRR delta > 0: no fix",
        )
    return Selection(
        tuple(eligible), reasons, mining, chosen, f"{chosen}: largest mining MRR delta {best:+.6f}"
    )


# ---------------------------------------------------------------------------- D-5 confirmation
@dataclass(frozen=True, slots=True)
class Confirmation:
    confirmed: bool
    conditions: tuple[Condition, ...]

    def to_json(self) -> dict[str, Any]:
        return {"confirmed": self.confirmed, "conditions": [c.to_json() for c in self.conditions]}


def _fmt(res: BootstrapResult | None) -> str:
    if res is None:
        return "undefined"
    return f"mean {res.mean:+.6f} ci95 [{res.ci_lo:+.6f}, {res.ci_hi:+.6f}]"


def confirm_ja_candidate(stats: Stats) -> Confirmation:
    """Conditions (a) to (c) of the D-5 confirmation on ``stats[profile][metric]`` (deltas of the
    chosen candidate minus C0 on the val fold)."""

    def get(profile: str, metric: str) -> BootstrapResult | None:
        return stats.get(profile, {}).get(metric)

    m_mrr, m_ndcg = get(MINING, "mrr"), get(MINING, "ndcg@10")
    a_ok = m_mrr is not None and m_ndcg is not None and m_mrr.ci_lo > 0.0 and m_ndcg.mean >= 0.0
    a = Condition(
        "a",
        a_ok,
        f"mining MRR {_fmt(m_mrr)} (lower bound must be > 0); "
        f"mining NDCG@10 {_fmt(m_ndcg)} (mean must be >= 0)",
    )
    b_bad: list[str] = []
    for profile in _PROFILES:
        for metric in METRICS:
            res = get(profile, metric)
            if res is None or res.mean < MIN_MEAN_DELTA or res.ci_hi < 0.0:
                b_bad.append(f"{profile} {metric}: {_fmt(res)}")
    b = Condition(
        "b",
        not b_bad,
        "every mean >= -0.01 and every interval upper bound >= 0"
        + (f"; violated: {'; '.join(b_bad)}" if b_bad else ""),
    )
    c_bad = [
        f"{ANOMALY} {metric}: {_fmt(get(ANOMALY, metric))}"
        for metric in METRICS
        if (res := get(ANOMALY, metric)) is None or res.mean < 0.0
    ]
    c = Condition(
        "c",
        not c_bad,
        "both sensor_anomaly_debug means >= 0"
        + (f"; violated: {'; '.join(c_bad)}" if c_bad else ""),
    )
    return Confirmation(a.ok and b.ok and c.ok, (a, b, c))


# ------------------------------------------------------------------------------- D-9 criteria
@dataclass(frozen=True, slots=True)
class CriterionResult:
    name: str
    status: Status
    checks: tuple[Condition, ...]

    @property
    def met(self) -> bool:
        return self.status == "pass"

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "checks": [c.to_json() for c in self.checks],
        }


def evaluate_s1(
    candidate: Mapping[str, BootstrapResult | None],
    twin: Mapping[str, BootstrapResult | None] | None,
) -> CriterionResult:
    """S1: ``candidate`` / ``twin`` map a metric to the paired delta (minus RRF) on the base val
    queries. ``twin=None`` (no masked twin) or an undefined statistic: ``not_evaluable``."""
    if twin is None:
        return CriterionResult(
            "S1", "not_evaluable", (Condition("masked_twin", False, "no masked twin given"),)
        )
    checks: list[Condition] = []
    undefined = False
    for metric in METRICS:
        cand, tw = candidate.get(metric), twin.get(metric)
        if cand is None or tw is None:
            undefined = True
            checks.append(Condition(metric, False, "undefined"))
            continue
        checks.append(
            Condition(
                f"candidate {metric}",
                cand.mean > 0.0 and cand.ci_lo > 0.0,
                f"{_fmt(cand)} (mean > 0 and lower bound > 0)",
            )
        )
        checks.append(
            Condition(f"twin {metric}", tw.mean > 0.0, f"{_fmt(tw)} (twin mean must be > 0)")
        )
    if undefined:
        return CriterionResult("S1", "not_evaluable", tuple(checks))
    return CriterionResult("S1", "pass" if all(c.ok for c in checks) else "fail", tuple(checks))


def evaluate_s3(description: Mapping[str, BootstrapResult | None]) -> CriterionResult:
    """S3: both interval upper bounds (candidate minus RRF, val ``description``) are ``>= 0``."""
    checks: list[Condition] = []
    undefined = False
    for metric in METRICS:
        res = description.get(metric)
        if res is None:
            undefined = True
            checks.append(Condition(metric, False, "undefined"))
        else:
            checks.append(
                Condition(metric, res.ci_hi >= 0.0, f"{_fmt(res)} (upper bound must be >= 0)")
            )
    if undefined:
        return CriterionResult("S3", "not_evaluable", tuple(checks))
    return CriterionResult("S3", "pass" if all(c.ok for c in checks) else "fail", tuple(checks))


# --------------------------------------------------------------------------- D-6 adoption
@dataclass(frozen=True, slots=True)
class Adoption:
    adopted: bool
    reasons: tuple[str, ...]
    ndcg_ci_lo: float | None
    s1_status: Status

    def to_json(self) -> dict[str, Any]:
        return {
            "adopted": self.adopted,
            "reasons": list(self.reasons),
            "ndcg_ci_lo": self.ndcg_ci_lo,
            "s1_status": self.s1_status,
        }


def decide_augmentation(ndcg_delta: BootstrapResult | None, s1: CriterionResult) -> Adoption:
    """D-6: adopt iff the paired NDCG@10 interval lower bound (augmented minus without, val
    ``description`` queries) is ``> 0`` and the augmented candidate meets S1."""
    reasons: list[str] = []
    if ndcg_delta is None:
        reasons.append("paired NDCG@10 on the description queries is undefined")
    elif not ndcg_delta.ci_lo > 0.0:
        reasons.append(f"paired NDCG@10 lower bound {ndcg_delta.ci_lo:+.6f} is not > 0")
    if not s1.met:
        reasons.append(f"the augmented candidate does not meet S1 ({s1.status})")
    return Adoption(
        not reasons, tuple(reasons), None if ndcg_delta is None else ndcg_delta.ci_lo, s1.status
    )
