"""The paired deltas candidate - incumbent and the seed of their bootstrap (ADR-0013 D-8)."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.ltr._eval.bootstrap import BootstrapResult, bootstrap_ci, cluster_sums
from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.scoring import (
    QueryRecord,
    RankedList,
    score_tier1_query,
    score_tier2_record,
)
from robosearch.ltr._eval.verdict import DeltaStat
from robosearch.ltr._promotion.config import load_promotion_config
from robosearch.ltr._promotion.scoring import gate_eval_config, incumbent_deltas
from robosearch.schemas import RankingProfile

from .test_eval_support import plain_display, sid

pytestmark = pytest.mark.unit

ANOMALY = RankingProfile.sensor_anomaly_debug
CONFIG = load_promotion_config()
CFG = gate_eval_config(load_eval_config(), CONFIG)
N_QUERIES = 61
POOL = 30


def _records() -> list[QueryRecord]:
    """Both tiers: 61 queries each in 31 clusters; the candidate follows the grades more closely
    than the incumbent, with noise, so that the deltas vary from cluster to cluster."""
    out: list[QueryRecord] = []
    for tier in (1, 2):
        for q in range(N_QUERIES):
            rng = np.random.default_rng([77, tier, q])
            pool = tuple(sid(q * POOL + j) for j in range(POOL))
            grades = rng.choice(5, size=POOL, p=(0.5, 0.2, 0.1, 0.1, 0.1))
            grades[int(rng.integers(POOL))] = 4
            lists: dict[str, RankedList] = {}
            for name, noise in (("rrf", 50.0), ("candidate", 1.0), ("served", 3.0)):
                score = grades + noise * rng.normal(size=POOL)
                order: list[int] = np.argsort(-score, kind="stable").tolist()
                lists[name] = RankedList(
                    tuple(pool[i] for i in order), tuple(float(score[i]) for i in order)
                )
            graded = {s: int(g) for s, g in zip(pool, grades.tolist(), strict=True)}
            out.append(
                QueryRecord(
                    tier=tier,
                    query_id=f"q{tier}-{q:03d}",
                    profile=ANOMALY.value,
                    cluster=f"c{q // 2:03d}",
                    pool_ids=pool,
                    n_before_filter=POOL,
                    lists=lists,
                    display=plain_display,
                    grade_of={s: g for s, g in graded.items() if g > 0} if tier == 1 else {},
                    judged=graded if tier == 2 else {},
                )
            )
    return out


def _expected(records: list[QueryRecord], tier: int, metric: str, prefix: int) -> BootstrapResult:
    """The interval computed here from the per-query values with ``rng([prefix, tier, 1, m])``."""
    deltas: dict[str, float] = {}
    clusters: dict[str, str] = {}
    for record in (r for r in records if r.tier == tier):
        values: dict[str, float | None] = {}
        if tier == 1:
            first = score_tier1_query(record, CFG)
            values = dict(first.ndcg if metric == "ndcg@10" else first.mrr)
        else:
            for name, score in score_tier2_record(record, CFG).items():
                values[name] = score.ndcg if metric == "ndcg@10" else score.mrr
        c, i = values["candidate"], values["served"]
        assert c is not None and i is not None
        deltas[record.query_id] = c - i
        clusters[record.query_id] = record.cluster
    # sensor_anomaly_debug is the second profile; NDCG@10 is metric 0 and MRR metric 1
    seed = [prefix, tier, 1, 0 if metric == "ndcg@10" else 1]
    return bootstrap_ci(cluster_sums(deltas, clusters), np.random.default_rng(seed), 10_000, 0.95)


def test_the_incumbent_bootstrap_is_seeded_with_prefix_one() -> None:
    assert list(RankingProfile).index(ANOMALY) == 1
    records = _records()
    got = incumbent_deltas(ANOMALY, "candidate", "served", records=records, cfg=CFG, config=CONFIG)
    stats: dict[tuple[int, str], DeltaStat | None] = {
        (1, "ndcg@10"): got.t1_ndcg,
        (1, "mrr"): got.t1_mrr,
        (2, "ndcg@10"): got.t2_ndcg,
        (2, "mrr"): got.t2_mrr,
    }
    told_apart = 0
    for (tier, metric), stat in stats.items():
        assert stat is not None
        want = _expected(records, tier, metric, 1)
        assert (stat.mean, stat.ci_lo, stat.ci_hi) == (want.mean, want.ci_lo, want.ci_hi), (
            tier,
            metric,
        )
        assert (stat.n_queries, stat.n_clusters) == (N_QUERIES, 31)
        other = _expected(records, tier, metric, 0)  # the seed of the comparison with RRF
        told_apart += (other.ci_lo, other.ci_hi) != (want.ci_lo, want.ci_hi)
    assert told_apart == 4  # the planted data distinguish the two seeds in every interval
