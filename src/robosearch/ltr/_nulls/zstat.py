"""Condition Z as pure functions (ADR-0019 D-3): the candidate must beat meaningless rankers.

Inputs are per-query metric values (NDCG@10 and MRR, query id -> value; ``None`` or NaN = the
metric is undefined for that query) of the candidate and of every null ranker of a family, all
measured on the same pools and the same queries, and the cluster (seed episode) of every query.
No file, model or index is read here; the gate computes the per-query values and calls these.

For a family ``F`` in {shuffled, random} and a metric ``m`` over the queries for which ``m`` is
defined (a ranker-independent set), ``V_m(r)`` is the mean of ``m`` for ranker ``r`` and the
comparison ``Z.<family>.<metric>`` passes iff BOTH hold:

1. **rank**: ``V_m(candidate) > max over f in F of V_m(f)`` (strict: equality fails);
2. **interval**: the lower bound of the 95 % cluster-bootstrap percentile interval of
   ``mean over q of [v_m(candidate, q) - mean over f in F of v_m(f, q)]`` is ``> ci_lower_bound_gt``
   (0.0; strict: a bound of exactly 0 fails). ``B = 10,000`` resamples of clusters, seeded
   ``default_rng([2, 1, profile_idx, metric_idx, family_idx])`` (``profile_idx`` the position in
   ``RankingProfile`` declaration order, ``metric_idx`` 0 = NDCG@10 and 1 = MRR, ``family_idx``
   0 = shuffled and 1 = random); the resampling is that of ADR-0009 D6 (``_eval.bootstrap``).

``not_evaluable`` is reported, never a failed comparison, when the metric is undefined for every
query, when the defined set differs between rankers (the skip rule must be ranker independent), or
when the family does not have the expected number of members. A query without a cluster is a
harness error (``ValueError``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

from robosearch.ltr._eval.bootstrap import METRIC_INDEX, bootstrap_ci, cluster_sums, profile_index
from robosearch.ltr._nulls.spec import BOOTSTRAP_SEED_PREFIX, N_BOOT, N_SHUFFLED
from robosearch.schemas import RankingProfile

__all__ = [
    "FAMILIES",
    "METRICS",
    "ZComparison",
    "ZResult",
    "ensemble_is_degenerate",
    "evaluate_condition_z",
    "identical_to_rrf",
    "z_compare",
    "z_condition_name",
    "z_rng",
]

FAMILIES: Final[tuple[str, ...]] = ("shuffled", "random")
METRICS: Final[tuple[str, ...]] = ("ndcg@10", "mrr")
_KIND: Final[int] = 1  # the Z stream of the bootstrap seed (D-3: [2, 1, ...])
_CI: Final[float] = 0.95
Status = Literal["pass", "fail", "not_evaluable"]
Values = Mapping[str, float | None]


def z_condition_name(family: str, metric: str) -> str:
    """``Z.<shuffled|random>.<ndcg@10|mrr>``."""
    _check_names(family, metric)
    return f"Z.{family}.{metric}"


def _check_names(family: str, metric: str) -> None:
    if family not in FAMILIES:
        raise ValueError(f"unknown null family {family!r}")
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")


def z_rng(
    profile: RankingProfile | str,
    metric: str,
    family: str,
    *,
    seed_prefix: int = BOOTSTRAP_SEED_PREFIX,
) -> np.random.Generator:
    """``default_rng([seed_prefix, 1, profile_idx, metric_idx, family_idx])`` (D-3)."""
    _check_names(family, metric)
    return np.random.default_rng(
        [seed_prefix, _KIND, profile_index(profile), METRIC_INDEX[metric], FAMILIES.index(family)]
    )


@dataclass(frozen=True, slots=True)
class ZComparison:
    """One of the four comparisons; ``None`` fields were not computed (``not_evaluable``)."""

    name: str
    family: str
    metric: str
    status: Status
    rank_pass: bool | None
    interval_pass: bool | None
    n_members: int
    n_queries: int
    n_clusters: int
    n_boot: int
    candidate_mean: float | None = None
    null_min: float | None = None
    null_median: float | None = None
    null_max: float | None = None
    null_mean: float | None = None
    share_ge_candidate: float | None = None  # share of null rankers with V(f) >= V(candidate)
    mean_delta: float | None = None
    ci_lo: float | None = None
    ci_hi: float | None = None
    reason: str | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "metric": self.metric,
            "status": self.status,
            "rank_pass": self.rank_pass,
            "interval_pass": self.interval_pass,
            "n_members": self.n_members,
            "n_queries": self.n_queries,
            "n_clusters": self.n_clusters,
            "n_boot": self.n_boot,
            "candidate_mean": self.candidate_mean,
            "null_min": self.null_min,
            "null_median": self.null_median,
            "null_max": self.null_max,
            "null_mean": self.null_mean,
            "share_ge_candidate": self.share_ge_candidate,
            "mean_delta": self.mean_delta,
            "ci95": None if self.ci_lo is None else [self.ci_lo, self.ci_hi],
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class ZResult:
    """Condition Z: ``pass`` iff all four comparisons pass; ``fail`` if any fails; otherwise
    ``not_evaluable``."""

    status: Status
    comparisons: tuple[ZComparison, ...]

    @property
    def failed(self) -> tuple[str, ...]:
        """Names of the comparisons that failed (``not_evaluable`` ones are not in here)."""
        return tuple(c.name for c in self.comparisons if c.status == "fail")

    @property
    def not_evaluable(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.comparisons if c.status == "not_evaluable")

    def to_json(self) -> dict[str, Any]:
        return {"status": self.status, "comparisons": [c.to_json() for c in self.comparisons]}


def _defined(values: Values) -> dict[str, float]:
    return {q: float(v) for q, v in values.items() if v is not None and math.isfinite(float(v))}


def _mean(values: Mapping[str, float], order: Sequence[str]) -> float:
    return math.fsum(values[q] for q in order) / len(order)


def _not_evaluable(
    name: str,
    family: str,
    metric: str,
    n_members: int,
    n_boot: int,
    reason: str,
    n_queries: int = 0,
) -> ZComparison:
    return ZComparison(
        name=name, family=family, metric=metric, status="not_evaluable", rank_pass=None,
        interval_pass=None, n_members=n_members, n_queries=n_queries, n_clusters=0,
        n_boot=n_boot, reason=reason,
    )  # fmt: skip


def z_compare(
    candidate: Values,
    nulls: Sequence[Values],
    clusters: Mapping[str, str],
    *,
    profile: RankingProfile | str,
    family: str,
    metric: str,
    expected_members: int | None = N_SHUFFLED,
    n_boot: int = N_BOOT,
    seed_prefix: int = BOOTSTRAP_SEED_PREFIX,
    ci_lower_bound_gt: float = 0.0,
) -> ZComparison:
    """The comparison ``Z.<family>.<metric>`` of one candidate against one null family.

    ``candidate`` and every element of ``nulls`` map query id to the per-query metric value (or
    ``None``); ``clusters`` maps query id to its seed episode. ``expected_members`` is the number
    of null rankers the family must have (99; ``None`` disables the count check, for tests).
    """
    name = z_condition_name(family, metric)
    n_members = len(nulls)

    def refuse(reason: str, n_queries: int = 0) -> ZComparison:
        return _not_evaluable(name, family, metric, n_members, n_boot, reason, n_queries)

    if expected_members is not None and n_members != expected_members:
        return refuse(f"the family has {n_members} members, expected {expected_members}")
    if n_members == 0:
        return refuse("the family has no member")
    cand = _defined(candidate)
    if not cand:
        return refuse("the metric is defined for no query")
    nulls_defined = [_defined(n) for n in nulls]
    if any(set(d) != set(cand) for d in nulls_defined):
        return refuse("the set of queries with a defined metric differs between rankers", len(cand))
    order = sorted(cand)
    v_cand = _mean(cand, order)
    v_null = np.array([_mean(d, order) for d in nulls_defined], dtype=np.float64)
    v_max = float(v_null.max())
    rank_pass = v_cand > v_max

    gain = {q: cand[q] - math.fsum(d[q] for d in nulls_defined) / n_members for q in order}
    cs = cluster_sums(gain, clusters)
    rng = z_rng(profile, metric, family, seed_prefix=seed_prefix)
    boot = bootstrap_ci(cs, rng, n_boot, _CI)
    interval_pass = boot.ci_lo > ci_lower_bound_gt
    return ZComparison(
        name=name,
        family=family,
        metric=metric,
        status="pass" if rank_pass and interval_pass else "fail",
        rank_pass=bool(rank_pass),
        interval_pass=bool(interval_pass),
        n_members=n_members,
        n_queries=len(order),
        n_clusters=cs.n_clusters,
        n_boot=n_boot,
        candidate_mean=v_cand,
        null_min=float(v_null.min()),
        null_median=float(np.median(v_null)),
        null_max=v_max,
        null_mean=float(v_null.mean()),
        share_ge_candidate=float(np.mean(v_null >= v_cand)),
        mean_delta=boot.mean,
        ci_lo=boot.ci_lo,
        ci_hi=boot.ci_hi,
    )


def evaluate_condition_z(
    *,
    profile: RankingProfile | str,
    candidate: Mapping[str, Values],
    nulls: Mapping[str, Mapping[str, Sequence[Values]]],
    clusters: Mapping[str, str],
    expected_members: int | None = N_SHUFFLED,
    n_boot: int = N_BOOT,
    seed_prefix: int = BOOTSTRAP_SEED_PREFIX,
    ci_lower_bound_gt: float = 0.0,
) -> ZResult:
    """All four comparisons: ``candidate[metric]`` against ``nulls[family][metric]`` (one mapping
    per null ranker) for family in (shuffled, random) and metric in (ndcg@10, mrr).

    ``pass`` iff all four pass; ``fail`` if any fails; otherwise (a comparison was not
    evaluable and none failed) ``not_evaluable``.
    """
    comparisons: list[ZComparison] = []
    for family in FAMILIES:
        for metric in METRICS:
            comparisons.append(
                z_compare(
                    candidate[metric],
                    nulls[family][metric],
                    clusters,
                    profile=profile,
                    family=family,
                    metric=metric,
                    expected_members=expected_members,
                    n_boot=n_boot,
                    seed_prefix=seed_prefix,
                    ci_lower_bound_gt=ci_lower_bound_gt,
                )
            )
    statuses = {c.status for c in comparisons}
    status: Status = (
        "fail" if "fail" in statuses else "not_evaluable" if "not_evaluable" in statuses else "pass"
    )
    return ZResult(status, tuple(comparisons))


# ------------------------------------------------------------------ degenerate ensembles
def identical_to_rrf(
    member_lists: Mapping[str, Sequence[str]], rrf_lists: Mapping[str, Sequence[str]]
) -> bool:
    """True iff a ranker returns exactly the RRF list on EVERY query (same queries, same ids in
    the same order). ``*_lists`` map query id to the ranked segment ids."""
    if set(member_lists) != set(rrf_lists):
        return False
    return all(list(member_lists[q]) == list(rrf_lists[q]) for q in rrf_lists)


def ensemble_is_degenerate(identical_flags: Sequence[bool]) -> bool:
    """D-3: the shuffled ensemble is degenerate (the candidate is ``not_evaluable``) when MORE
    than half of its members return exactly the RRF list on every query. ``identical_flags`` holds
    :func:`identical_to_rrf` of every member."""
    if not identical_flags:
        raise ValueError("an empty ensemble cannot be judged")
    return 2 * sum(bool(f) for f in identical_flags) > len(identical_flags)
