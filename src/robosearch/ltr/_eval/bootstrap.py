"""Paired cluster bootstrap (ADR-0009 D6).

Queries are not independent (several Tier 1 queries share a seed episode; each Tier 2 query has an
EN / JA twin), so the resampling unit is the CLUSTER: draw ``n_clusters`` cluster indices with
replacement, take the mean of ``delta_q`` over ALL queries of the drawn clusters (ratio estimator,
consistent with the full-data mean), repeat ``B`` times, CI = percentiles 2.5 / 97.5 of the ``B``
means (``np.percentile``, linear interpolation).

Seeding: ``np.random.default_rng([seed_prefix, tier, profile_idx, metric_idx])`` with ``tier`` in
{1, 2}, ``profile_idx`` the position of the profile in ``RankingProfile`` declaration order and
``metric_idx`` 0 for NDCG@10 and 1 for MRR (:data:`METRIC_INDEX`; the diversity gains and the judge
precheck take the further indices 2..4, an ADR gap documented in the harness report).

The cluster order is the sorted cluster key and the query order inside a cluster is the sorted
query id, so the result is a function of the SET of (query, cluster, delta) triples and not of the
iteration order of the caller.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import RankingProfile

__all__ = [
    "METRIC_INDEX",
    "BootstrapResult",
    "ClusterSums",
    "bootstrap_ci",
    "bootstrap_ratio_ci",
    "cluster_key_tier2",
    "cluster_sums",
    "deltas",
    "make_rng",
    "profile_index",
    "resample_means",
]

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]

METRIC_INDEX: Final[dict[str, int]] = {
    "ndcg@10": 0,
    "mrr": 1,
    "diversity_gain_vs_unranked": 2,
    "diversity_gain_vs_baseline": 3,
    "judge_precheck": 4,
}
_CHUNK_CELLS: Final[int] = 4_000_000  # draws held in memory at once (B x n_clusters per chunk)


def profile_index(profile: RankingProfile | str) -> int:
    """Position of ``profile`` in the ``RankingProfile`` declaration order."""
    return list(RankingProfile).index(RankingProfile(profile))


def make_rng(
    seed_prefix: int, tier: int, profile: RankingProfile | str, metric: str
) -> np.random.Generator:
    """``default_rng([seed_prefix, tier, profile_idx, metric_idx])`` (ADR-0009 D6)."""
    if tier not in (1, 2):
        raise ValueError("tier must be 1 or 2")
    return np.random.default_rng([seed_prefix, tier, profile_index(profile), METRIC_INDEX[metric]])


@dataclass(frozen=True, slots=True, eq=False)
class ClusterSums:
    """Per-cluster sums of one or two paired quantities: ``sums`` (C,) / ``counts`` (C,) integers
    for the first and ``sums_b`` (C,) for an optional second quantity over the same queries."""

    clusters: tuple[str, ...]
    sums: F64
    counts: I64
    sums_b: F64 | None = None

    @property
    def n_clusters(self) -> int:
        return len(self.clusters)

    @property
    def n_queries(self) -> int:
        return int(self.counts.sum())


def cluster_sums(
    values: Mapping[str, float],
    clusters: Mapping[str, str],
    values_b: Mapping[str, float] | None = None,
) -> ClusterSums:
    """Group ``values`` (query id -> value) by ``clusters`` (query id -> cluster key).

    Every query id of ``values`` needs a cluster; ``values_b`` (when given) must cover the same
    queries. Sums use ``fsum`` over the queries of a cluster in sorted query-id order.
    """
    if values_b is not None and set(values_b) != set(values):
        raise ValueError("values_b must cover exactly the queries of values")
    missing = sorted(set(values) - set(clusters))
    if missing:
        raise ValueError(f"queries without a cluster: {missing[:5]}")
    keys = sorted({clusters[q] for q in values})
    pos = {k: i for i, k in enumerate(keys)}
    members: list[list[str]] = [[] for _ in keys]
    for q in sorted(values):
        members[pos[clusters[q]]].append(q)
    sums = np.array([math.fsum(values[q] for q in m) for m in members], dtype=np.float64)
    counts = np.array([len(m) for m in members], dtype=np.int64)
    sums_b = (
        None
        if values_b is None
        else np.array([math.fsum(values_b[q] for q in m) for m in members], dtype=np.float64)
    )
    return ClusterSums(tuple(keys), sums, counts, sums_b)


def resample_means(sums: F64, counts: I64, draws: I64) -> F64:
    """Mean of the queries of the drawn clusters, per resample (rows of ``draws`` are resamples).

    ``draws`` has shape ``(B, n_clusters)`` of cluster indices; the ADR example: clusters A = {q1,
    q2}, B = {q3}, C = {q4}, D = {q5, q6} and the draw ``[D, A, D, C]`` give the sum 0.53 over 7
    queries, i.e. 0.0757.
    """
    num = sums[draws].sum(axis=1)
    den = counts[draws].sum(axis=1)
    return np.asarray(num / den, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Point estimate (full-data mean / ratio), percentile CI and the sizes behind them."""

    mean: float
    ci_lo: float
    ci_hi: float
    n_queries: int
    n_clusters: int

    def to_json(self) -> dict[str, object]:
        return {
            "mean": self.mean,
            "ci95": [self.ci_lo, self.ci_hi],
            "n_queries": self.n_queries,
            "n_clusters": self.n_clusters,
        }


def _percentiles(ci: float) -> tuple[float, float]:
    tail = round((1.0 - ci) / 2.0 * 100.0, 9)  # 2.5 exactly, not 2.5000000000000027
    return tail, 100.0 - tail


def _draws(rng: np.random.Generator, n_clusters: int, b: int) -> list[I64]:
    chunk = max(1, _CHUNK_CELLS // max(1, n_clusters))
    out: list[I64] = []
    done = 0
    while done < b:
        n = min(chunk, b - done)
        out.append(rng.integers(0, n_clusters, size=(n, n_clusters)))
        done += n
    return out


def bootstrap_ci(cs: ClusterSums, rng: np.random.Generator, b: int, ci: float) -> BootstrapResult:
    """Cluster bootstrap of the mean of the per-query values summed in ``cs``."""
    if cs.n_clusters == 0:
        raise ValueError("no cluster to resample")
    means = np.concatenate(
        [resample_means(cs.sums, cs.counts, d) for d in _draws(rng, cs.n_clusters, b)]
    )
    lo_p, hi_p = _percentiles(ci)
    lo, hi = np.percentile(means, [lo_p, hi_p])
    point = float(cs.sums.sum() / cs.counts.sum())
    return BootstrapResult(point, float(lo), float(hi), cs.n_queries, cs.n_clusters)


def bootstrap_ratio_ci(
    cs: ClusterSums, rng: np.random.Generator, b: int, ci: float
) -> BootstrapResult:
    """Cluster bootstrap of ``mean(a) / mean(b) - 1`` (a: ``cs.sums``, b: ``cs.sums_b``) with ``a``
    and ``b`` resampled JOINTLY (the same drawn clusters), e.g. the diversity gain.

    A resample whose ``b`` mean is 0 yields NaN and is excluded from the percentiles (counted
    nowhere: diversity is positive on this corpus); a zero full-data ``b`` raises.
    """
    if cs.sums_b is None:
        raise ValueError("ratio bootstrap needs ClusterSums.sums_b")
    if cs.n_clusters == 0:
        raise ValueError("no cluster to resample")
    den_full = float(cs.sums_b.sum())
    if den_full == 0.0:
        raise ValueError("the denominator mean is 0")
    vals: list[F64] = []
    for d in _draws(rng, cs.n_clusters, b):
        num = cs.sums[d].sum(axis=1)
        den = cs.sums_b[d].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            vals.append(np.where(den != 0.0, num / den - 1.0, np.nan))
    ratios = np.concatenate(vals)
    ratios = ratios[~np.isnan(ratios)]
    lo_p, hi_p = _percentiles(ci)
    lo, hi = np.percentile(ratios, [lo_p, hi_p])
    point = float(cs.sums.sum() / den_full - 1.0)
    return BootstrapResult(point, float(lo), float(hi), cs.n_queries, cs.n_clusters)


def cluster_key_tier2(query_id: str) -> str:
    """Twin pair of a Tier 2 query: the id with the ``-en-`` / ``-ja-`` token removed."""
    for lang in ("en", "ja"):
        token = f"-{lang}-"
        if token in query_id:
            return query_id.replace(token, "-", 1)
    return query_id


def deltas(
    model: Mapping[str, float | None], base: Mapping[str, float | None], ids: Sequence[str]
) -> dict[str, float]:
    """Paired deltas over ``ids``; a query defined for one ranker but not the other is an error
    (the skip rule is ranker independent, so this signals a harness bug)."""
    out: dict[str, float] = {}
    for q in ids:
        m, b = model.get(q), base.get(q)
        if (m is None) != (b is None):
            raise ValueError(f"query {q!r} is defined for one ranker only (skip rule violated)")
        if m is not None and b is not None:
            out[q] = m - b
    return out
