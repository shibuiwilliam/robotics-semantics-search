"""P7-K2 offline statistics: per-query grades of a judge partition, NDCG@10, paired bootstrap.

Pure functions over finished labels (no model, no I/O except reading a cache view).

* :func:`query_grades` turns a :class:`Tier2Qrels` view of one partition into
  ``query_id -> {segment_id: grade}`` (grades 0..4; failed pairs are absent, never graded).
* :func:`ndcg_at_10` is NDCG@10 of one ranked segment list with exponential gain ``2^g - 1``. It
  reuses the harness DCG / NDCG (``ltr/_eval/metrics.py``, ADR-0009 D2); the ideal list is the
  pooled one: every judged segment of the query, best grade first. A ranked segment without a
  grade counts as grade 0 and is reported in ``n_unjudged`` (never silently dropped). A ranking
  shorter than 10 is scored on what it has (the missing positions gain 0). A query whose pool
  has no gain (``IDCG = 0``) has ``value = None``.
* :func:`paired_ndcg_bootstrap` is the paired query-cluster bootstrap of the NDCG@10 difference
  of two rankers (ADR-0009 D6 resampling, ``ltr/_eval/bootstrap.py``): default ``B = 2000``, an
  explicit seed and ``np.random.Generator``, percentile 95 % interval.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

from robosearch.ltr._eval.bootstrap import bootstrap_ci, cluster_sums
from robosearch.ltr._eval.metrics import ndcg_from_lists
from robosearch.ltr._labels.judge_cache import N_GRADES, Tier2Qrels
from robosearch.schemas.feature_log import query_hash_of

__all__ = [
    "BOOTSTRAP_B",
    "CI_LEVEL",
    "NDCG_K",
    "PairedNdcgResult",
    "QueryNdcg",
    "ndcg_at_10",
    "ndcg_per_query",
    "paired_ndcg_bootstrap",
    "query_grades",
    "rank_by_score",
]

NDCG_K: Final = 10
BOOTSTRAP_B: Final = 2000
CI_LEVEL: Final = 0.95
_CLIP_TOLERANCE: Final = 1e-9


def query_grades(qrels: Tier2Qrels, query_texts: Mapping[str, str]) -> dict[str, dict[str, int]]:
    """``query_id -> {segment_id: grade}`` of the graded pairs of ``qrels``.

    ``query_texts`` maps ``query_id`` to the query text the pairs were judged with; the key of a
    pair is ``(query_hash_of(text), segment_id)``. A query without a graded pair maps to ``{}``.
    Two query ids with the same normalised text would share one hash and are refused.
    """
    by_hash = qrels.by_query()
    seen: dict[str, str] = {}
    out: dict[str, dict[str, int]] = {}
    for query_id in sorted(query_texts):
        h = query_hash_of(query_texts[query_id])
        if h in seen:
            raise ValueError(f"queries {seen[h]!r} and {query_id!r} have the same text")
        seen[h] = query_id
        out[query_id] = dict(by_hash.get(h, {}))
    return out


@dataclass(frozen=True, slots=True)
class QueryNdcg:
    """NDCG@10 of one query. ``value`` is ``None`` when the pool has no gain (``idcg == 0``).

    ``n_considered`` is the number of ranked segments inside the top 10; ``n_unjudged`` how many
    of them have no grade (counted as grade 0).
    """

    value: float | None
    dcg: float
    idcg: float
    n_considered: int
    n_unjudged: int


def rank_by_score(scores: Mapping[str, float]) -> list[str]:
    """Segment ids best first: score descending, ties by segment id ascending (deterministic)."""
    return [sid for sid, _ in sorted(scores.items(), key=lambda kv: (-float(kv[1]), kv[0]))]


def _check_grades(grades: Mapping[str, int]) -> None:
    for sid, g in grades.items():
        if type(g) is not int or not 0 <= g < N_GRADES:
            raise ValueError(f"grade of {sid!r} must be an integer 0..{N_GRADES - 1}, got {g!r}")


def ndcg_at_10(ranked_ids: Sequence[str], grades: Mapping[str, int]) -> QueryNdcg:
    """NDCG@10 of ``ranked_ids`` (best first) against the pooled ``grades`` of one query.

    Gain ``2^g - 1``, discount ``1 / log2(rank + 1)``. Duplicate ids in the top 10 are refused (a
    ranking shown to a user has none). See the module docstring for unjudged and short lists.
    """
    _check_grades(grades)
    top = list(ranked_ids[:NDCG_K])
    if len(set(top)) != len(top):
        raise ValueError("the ranked list repeats a segment id inside its top 10")
    displayed = [grades.get(sid, 0) for sid in top]
    n_unjudged = sum(1 for sid in top if sid not in grades)
    ideal = sorted(grades.values(), reverse=True)
    res = ndcg_from_lists(displayed, ideal, NDCG_K, _CLIP_TOLERANCE)
    return QueryNdcg(
        value=res.value, dcg=res.dcg, idcg=res.idcg, n_considered=len(top), n_unjudged=n_unjudged
    )


def ndcg_per_query(
    rankings: Mapping[str, Sequence[str]], grades: Mapping[str, Mapping[str, int]]
) -> dict[str, QueryNdcg]:
    """:func:`ndcg_at_10` of every query of ``rankings``; a query without grades has ``idcg 0``."""
    return {q: ndcg_at_10(rankings[q], grades.get(q, {})) for q in sorted(rankings)}


@dataclass(frozen=True, slots=True)
class PairedNdcgResult:
    """``mean_diff = mean(a) - mean(b)`` over the queries both rankers have an NDCG for.

    ``ci_lo`` / ``ci_hi`` are the 2.5 / 97.5 percentiles of the ``n_boot`` resampled means.
    """

    mean_a: float
    mean_b: float
    mean_diff: float
    ci_lo: float
    ci_hi: float
    n_queries: int
    n_clusters: int
    n_skipped: int
    n_boot: int
    seed: int

    def to_json(self) -> dict[str, object]:
        return {
            "mean_a": self.mean_a,
            "mean_b": self.mean_b,
            "mean_diff": self.mean_diff,
            "ci95": [self.ci_lo, self.ci_hi],
            "n_queries": self.n_queries,
            "n_clusters": self.n_clusters,
            "n_skipped": self.n_skipped,
            "n_boot": self.n_boot,
            "seed": self.seed,
        }


def paired_ndcg_bootstrap(
    a: Mapping[str, QueryNdcg],
    b: Mapping[str, QueryNdcg],
    *,
    seed: int,
    n_boot: int = BOOTSTRAP_B,
    clusters: Mapping[str, str] | None = None,
    ci: float = CI_LEVEL,
) -> PairedNdcgResult:
    """Paired cluster bootstrap of ``NDCG@10(a) - NDCG@10(b)``.

    Queries are paired by id; a query is used only when both have a defined NDCG (a pool without
    gain is skipped for both, counted in ``n_skipped``). ``clusters`` maps a query id to its
    cluster key (default: every query is its own cluster); whole clusters are resampled with
    replacement ``n_boot`` times by ``np.random.default_rng(seed)``.
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if seed < 0:
        raise ValueError("seed must be >= 0")
    if not 0.0 < ci < 1.0:
        raise ValueError("ci must be in (0, 1)")
    if set(a) != set(b):
        raise ValueError("both rankers must cover the same queries")
    usable: list[str] = []
    for q in sorted(a):
        if a[q].value is not None and b[q].value is not None:
            usable.append(q)
    if not usable:
        raise ValueError("no query has a defined NDCG@10 for both rankers")
    va = {q: float(a[q].value or 0.0) for q in usable}
    vb = {q: float(b[q].value or 0.0) for q in usable}
    delta = {q: va[q] - vb[q] for q in usable}
    keys = clusters if clusters is not None else {q: q for q in usable}
    res = bootstrap_ci(cluster_sums(delta, keys), np.random.default_rng(seed), n_boot, ci)
    return PairedNdcgResult(
        mean_a=math.fsum(va.values()) / len(usable),
        mean_b=math.fsum(vb.values()) / len(usable),
        mean_diff=res.mean,
        ci_lo=res.ci_lo,
        ci_hi=res.ci_hi,
        n_queries=res.n_queries,
        n_clusters=res.n_clusters,
        n_skipped=len(a) - len(usable),
        n_boot=n_boot,
        seed=seed,
    )
