"""Per-query scoring of the ranked lists of one evaluation run (pure; no search stack).

A :class:`QueryRecord` is what the runner leaves behind for one query: the pool in RRF order, the
displayed lists of every ranker (``rrf``, ``rrf_nms_only``, ``model``, ``masked``), the labels of
its tier and a ``Display`` callable that reproduces the production NMS / MMR (needed only for the
feasible oracle lists). This module turns records into per-query metric values; ``quality.py``
aggregates them.

Rankers that share a pool are scored on the SAME query set because the skip rules depend on the
pool only (see ``metrics.py``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from robosearch.ltr._eval.config import EvalConfig, Spans
from robosearch.ltr._eval.groundtruth import (
    GroundTruthIndex,
    diversity_at_k,
    in_ranges,
    is_corrupted,
    param_distance,
)
from robosearch.ltr._eval.metrics import (
    Display,
    episode_recall,
    feasible_ideal_grades,
    feasible_ideal_ids,
    ndcg_from_lists,
    pool_has_relevant,
    reciprocal_rank,
    rrf_positions,
)
from robosearch.ltr._eval.tier2 import Tier2Score, score_tier2_query

__all__ = [
    "QueryRecord",
    "RankedList",
    "Tier1QueryScore",
    "score_tier1_query",
    "score_tier2_record",
    "tier1_extras",
]

RANKERS: tuple[str, ...] = ("rrf", "rrf_nms_only", "model", "masked")


@dataclass(frozen=True, slots=True)
class RankedList:
    """A displayed list (best first) with the ranker's scores (RRF score for the baselines)."""

    ids: tuple[str, ...]
    scores: tuple[float, ...]


@dataclass(frozen=True, slots=True, eq=False)
class QueryRecord:
    """One evaluated query (see the module docstring)."""

    tier: int
    query_id: str
    profile: str
    cluster: str
    pool_ids: tuple[str, ...]  # RRF order, after the held-out filter
    n_before_filter: int
    lists: Mapping[str, RankedList]
    display: Display
    kind: str | None = None
    lang: str | None = None
    # Tier 1
    grade_of: Mapping[str, int] = field(default_factory=lambda: {})
    relevant_episodes: frozenset[str] = frozenset()
    param_targets: Mapping[str, float | str] = field(default_factory=lambda: {})
    seed_episode: str | None = None
    # Tier 2
    judged: Mapping[str, int] = field(default_factory=lambda: {})
    intended_ranges: Mapping[str, Sequence[float]] = field(default_factory=lambda: {})
    notes: tuple[str, ...] = ()

    @property
    def empty_pool(self) -> bool:
        return not self.pool_ids


@dataclass(frozen=True, slots=True)
class Tier1QueryScore:
    """Per-ranker values of one Tier 1 query; ``None`` = undefined for the pool (all rankers)."""

    ndcg: Mapping[str, float | None]
    mrr: Mapping[str, float | None]
    recall: Mapping[str, float | None]
    recall_denominator: int
    clipped: int
    recall_oracle: float | None = None


def score_tier1_query(rec: QueryRecord, cfg: EvalConfig) -> Tier1QueryScore:
    """NDCG@10, MRR (grade >= 3) and episode Recall@50 of every ranked list of ``rec``."""
    thr = cfg.relevance_threshold
    pool_grades = [rec.grade_of.get(i, 0) for i in rec.pool_ids]
    rrf_pos = rrf_positions(rec.pool_ids)
    ideal = feasible_ideal_grades(rec.pool_ids, rec.grade_of, rrf_pos, rec.display, cfg.ndcg_k)
    mrr_defined = pool_has_relevant(pool_grades, thr)
    recall_defined = bool(rec.relevant_episodes)
    ndcg: dict[str, float | None] = {}
    mrr: dict[str, float | None] = {}
    recall: dict[str, float | None] = {}
    clipped = 0
    for name, lst in rec.lists.items():
        grades = [rec.grade_of.get(i, 0) for i in lst.ids]
        res = ndcg_from_lists(grades, ideal, cfg.ndcg_k, cfg.ndcg_clip_tolerance)
        ndcg[name] = res.value
        clipped += int(res.clipped)
        mrr[name] = reciprocal_rank(grades, thr) if mrr_defined else None
        recall[name] = (
            episode_recall(
                lst.ids,
                rec.grade_of,
                rec.relevant_episodes,
                thr,
                cfg.recall_k,
                cfg.recall_k,
            )
            if recall_defined
            else None
        )
    oracle: float | None = None
    if recall_defined:  # the best Recall@50 any ranker could reach on THIS pool (attainability)
        best = feasible_ideal_ids(rec.pool_ids, rec.grade_of, rrf_pos, rec.display, cfg.recall_k)
        oracle = episode_recall(
            best, rec.grade_of, rec.relevant_episodes, thr, cfg.recall_k, cfg.recall_k
        )
    return Tier1QueryScore(ndcg, mrr, recall, len(rec.relevant_episodes), clipped, oracle)


def score_tier2_record(rec: QueryRecord, cfg: EvalConfig) -> dict[str, Tier2Score]:
    """Condensed-list scores of every ranked list of ``rec`` against its judged items."""
    return {
        name: score_tier2_query(rec.pool_ids, lst.ids, rec.judged, rec.display, cfg)
        for name, lst in rec.lists.items()
    }


# ------------------------------------------------------------------------- profile extras (GT)
def tier1_extras(
    rec: QueryRecord,
    profile: str,
    gt: GroundTruthIndex,
    spans: Spans,
    cfg: EvalConfig,
) -> dict[str, dict[str, object]]:
    """Ground-truth metrics of the displayed top-10 per ranker (mining / sim_config_match only).

    ``training_data_mining``: ``diversity`` (None if < 2 shown), ``corrupted`` / ``unsuccessful`` /
    ``shown`` counts. ``sim_config_match``: ``pe`` (mean ``d_s`` over the top 10), ``within`` /
    ``shown`` counts, physical errors, and the oracle PE of the query (key ``oracle``).
    """
    k = cfg.ndcg_k
    out: dict[str, dict[str, object]] = {}
    if profile not in ("training_data_mining", "sim_config_match"):
        return out
    for name, lst in rec.lists.items():
        top = lst.ids[:k]
        items = gt.many(top)
        entry: dict[str, object] = {"shown": len(top)}
        if profile == "training_data_mining":
            entry["diversity"] = diversity_at_k(items, spans, cfg_diversity_k(cfg))
            entry["corrupted"] = sum(is_corrupted(g, spans.corrupt_stability_below) for g in items)
            entry["unsuccessful"] = sum(g.task_success is False for g in items)
        elif profile == "sim_config_match" and rec.param_targets:
            ds = [param_distance(g, rec.param_targets, spans) for g in items]
            entry["pe"] = math.fsum(ds) / len(ds) if ds else None
            entry["within"] = sum(d <= cfg.tau for d in ds)
            mass_t = rec.param_targets.get("object_mass_kg")
            fric_t = rec.param_targets.get("surface_friction")
            entry["mass_rel_err"] = [
                abs(g.object_mass_kg / float(mass_t) - 1.0)
                for g in items
                if mass_t is not None
                and g.object_mass_kg is not None
                and not isinstance(mass_t, str)
            ]
            entry["friction_abs_err"] = [
                abs(g.surface_friction - float(fric_t))
                for g in items
                if fric_t is not None
                and g.surface_friction is not None
                and not isinstance(fric_t, str)
            ]
        elif profile == "sim_config_match" and rec.tier == 2 and rec.intended_ranges:
            flags = [in_ranges(g, rec.intended_ranges) for g in items]
            entry["in_range"] = sum(1 for f in flags if f)
            entry["in_range_defined"] = sum(1 for f in flags if f is not None)
        out[name] = entry
    if profile == "sim_config_match" and rec.tier == 1 and rec.param_targets and rec.pool_ids:
        pos = rrf_positions(rec.pool_ids)
        order = sorted(
            rec.pool_ids,
            key=lambda i: (param_distance(gt.get(i), rec.param_targets, spans), pos[i], i),
        )
        shown = rec.display(order, None, False, k)
        ds = [param_distance(g, rec.param_targets, spans) for g in gt.many(shown[:k])]
        out["oracle"] = {"pe": math.fsum(ds) / len(ds) if ds else None, "shown": len(ds)}
    return out


def cfg_diversity_k(cfg: EvalConfig) -> int:
    return cfg.diversity.list_k
