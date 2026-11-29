"""Aggregation of per-query scores into the ``quality`` block of one profile (ADR-0009 D3 - D6).

``build_profile_quality`` consumes the :class:`~robosearch.ltr._eval.scoring.QueryRecord` of one
profile (both tiers) and returns the ``quality[<profile>]`` mapping of the report schema, the
:class:`~robosearch.ltr._eval.verdict.ProfileEvidence` the decision rule reads and a per-query dump
(written next to the report and hashed into ``determinism`` so the digest covers it).

Numbers are macro averages over the queries that are DEFINED for the pool; the paired deltas run
over the same set for every ranker, resampled by cluster (Tier 1: the seed episode; Tier 2: the EN /
JA twin pair).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from robosearch.ltr._eval.bootstrap import (
    BootstrapResult,
    bootstrap_ci,
    bootstrap_ratio_ci,
    cluster_sums,
    deltas,
    make_rng,
)
from robosearch.ltr._eval.config import EvalConfig, Spans
from robosearch.ltr._eval.groundtruth import GroundTruthIndex
from robosearch.ltr._eval.metrics import macro_mean
from robosearch.ltr._eval.scoring import (
    QueryRecord,
    Tier1QueryScore,
    score_tier1_query,
    score_tier2_record,
    tier1_extras,
)
from robosearch.ltr._eval.served import rebase_targets
from robosearch.ltr._eval.tier2 import Tier2Data, Tier2Score, judge_precheck
from robosearch.ltr._eval.verdict import (
    DEFAULT_T2_CI_UPPER_MIN,
    RULE_ADR_0009,
    RULE_REV1,
    DeltaStat,
    ProfileEvidence,
    decide_profile,
)

__all__ = ["Dropped", "ProfileQuality", "build_profile_quality", "digest_of"]


@dataclass(frozen=True, slots=True)
class Dropped:
    """A query that produced no record (plan / search failure) or is undefined for a metric."""

    query_id: str
    tier: int
    reason: str
    profile: str = ""


@dataclass(frozen=True, slots=True, eq=False)
class ProfileQuality:
    block: dict[str, Any]
    evidence: ProfileEvidence
    per_query: dict[str, Any] = field(default_factory=lambda: {})


def digest_of(obj: object) -> str:
    """sha256 of the canonical JSON (sorted keys, no NaN) of ``obj``."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _delta_block(res: BootstrapResult | None) -> dict[str, Any] | None:
    return None if res is None else res.to_json()


def _bootstrap_delta(
    model: Mapping[str, float | None],
    base: Mapping[str, float | None],
    ids: Sequence[str],
    clusters: Mapping[str, str],
    tier: int,
    profile: str,
    metric: str,
    cfg: EvalConfig,
) -> BootstrapResult | None:
    d = deltas(model, base, ids)
    if not d:
        return None
    rng = make_rng(cfg.bootstrap.seed_prefix, tier, profile, metric)
    return bootstrap_ci(cluster_sums(d, clusters), rng, cfg.bootstrap.B, cfg.bootstrap.ci)


def _tier1(
    recs: Sequence[QueryRecord],
    profile: str,
    cfg: EvalConfig,
) -> tuple[
    dict[str, Any], dict[str, dict[str, dict[str, float | None]]], dict[str, Tier1QueryScore]
]:
    """Per-query Tier 1 metrics and the ranker summaries / paired deltas of the profile."""
    live = [r for r in recs if not r.empty_pool]
    per: dict[str, Tier1QueryScore] = {r.query_id: score_tier1_query(r, cfg) for r in live}
    rankers = sorted({name for r in live for name in r.lists})
    metrics: dict[str, dict[str, dict[str, float | None]]] = {n: {} for n in rankers}
    for name in rankers:
        metrics[name] = {
            "ndcg@10": {q: s.ndcg.get(name) for q, s in per.items() if name in s.ndcg},
            "mrr": {q: s.mrr.get(name) for q, s in per.items() if name in s.mrr},
            "recall_episode@50": {
                q: s.recall.get(name) for q, s in per.items() if name in s.recall
            },
        }
    summary: dict[str, Any] = {}
    oracle_recall = {q: s.recall_oracle for q, s in per.items()}
    summary["oracle"] = {
        "recall_episode@50": macro_mean(oracle_recall),
        "n_recall": sum(v is not None for v in oracle_recall.values()),
    }
    for name in rankers:
        m = metrics[name]
        summary[name] = {
            "ndcg@10": macro_mean(m["ndcg@10"]),
            "mrr": macro_mean(m["mrr"]),
            "recall_episode@50": macro_mean(m["recall_episode@50"]),
            "n_ndcg": sum(v is not None for v in m["ndcg@10"].values()),
            "n_mrr": sum(v is not None for v in m["mrr"].values()),
            "n_recall": sum(v is not None for v in m["recall_episode@50"].values()),
            "recall_denominator_mean": macro_mean(
                {q: float(s.recall_denominator) for q, s in per.items() if s.recall_denominator > 0}
            ),
        }
    return summary, metrics, per


def _tier2(
    recs: Sequence[QueryRecord], cfg: EvalConfig
) -> tuple[dict[str, dict[str, Tier2Score]], list[str]]:
    live = [r for r in recs if not r.empty_pool]
    return {r.query_id: score_tier2_record(r, cfg) for r in live}, [r.query_id for r in live]


def _t2_values(
    scores: Mapping[str, Mapping[str, Tier2Score]], ranker: str, attr: str
) -> dict[str, float | None]:
    return {q: getattr(s[ranker], attr) for q, s in scores.items() if ranker in s}


def _div_pair(
    a: Mapping[str, float | None], b: Mapping[str, float | None]
) -> tuple[dict[str, float], dict[str, float]]:
    out_a: dict[str, float] = {}
    out_b: dict[str, float] = {}
    for q in sorted(a):
        x, y = a.get(q), b.get(q)
        if x is not None and y is not None:
            out_a[q], out_b[q] = x, y
    return out_a, out_b


def _gain(
    num: Mapping[str, float | None],
    den: Mapping[str, float | None],
    clusters: Mapping[str, str],
    tier: int,
    profile: str,
    metric: str,
    cfg: EvalConfig,
) -> tuple[BootstrapResult | None, float | None, float | None]:
    """Gain ``mean(num) / mean(den) - 1`` with its cluster-bootstrap CI over the pairs defined for
    both; also the two means over that common set."""
    a, b = _div_pair(num, den)
    if not a or math.fsum(b.values()) == 0.0:
        return None, None, None
    res = bootstrap_ratio_ci(
        cluster_sums(a, clusters, b),
        make_rng(cfg.bootstrap.seed_prefix, tier, profile, metric),
        cfg.bootstrap.B,
        cfg.bootstrap.ci,
    )
    return res, math.fsum(a.values()) / len(a), math.fsum(b.values()) / len(b)


def _gain_block(res: BootstrapResult | None) -> dict[str, Any] | None:
    if res is None:
        return None
    return {"value": res.mean, "ci95": [res.ci_lo, res.ci_hi]}


def build_profile_quality(
    *,
    profile: str,
    records: Sequence[QueryRecord],
    dropped: Sequence[Dropped],
    cfg: EvalConfig,
    spans: Spans,
    gt: GroundTruthIndex,
    tier2: Tier2Data | None,
    mask_empty: bool,
    div_random: float | None,
    compute_verdict: bool = True,
    rule: str = RULE_ADR_0009,
    rrf_fallback: bool = False,
    t2_ci_upper_min: float = DEFAULT_T2_CI_UPPER_MIN,
) -> ProfileQuality:
    """The ``quality[profile]`` block, the decision evidence and the per-query dump.

    ``compute_verdict=False`` (a ``val``-split run, D-030) skips the G3 decision entirely: the block
    carries no ``_decision`` and ``diversity.gain_evaluated`` is False (the numbers remain).

    ``rule`` selects the verdict table (``adr-0009`` default, or ``adr-0012-rev1``);
    ``rrf_fallback`` (rev1) marks a profile that serves the RRF order: its verdict is
    ``rrf_fallback`` and its absolute targets are re-evaluated on the RRF list (ADR-0012 D-3).
    """
    t1 = [r for r in records if r.tier == 1 and r.profile == profile]
    t2 = [r for r in records if r.tier == 2 and r.profile == profile]
    drop = [d for d in dropped if d.profile == profile]
    model_run = any(
        "model" in r.lists for r in records if not r.empty_pool and r.profile == profile
    )
    masked_run = any(
        "masked" in r.lists for r in records if not r.empty_pool and r.profile == profile
    )

    # ------------------------------------------------------------------------------ Tier 1
    t1_summary, t1_metrics, t1_scores = _tier1(t1, profile, cfg)
    clusters1 = {r.query_id: (r.cluster) for r in t1}
    ids1_ndcg = sorted(q for q, s in t1_scores.items() if s.ndcg.get("rrf") is not None)
    ids1_mrr = sorted(q for q, s in t1_scores.items() if s.mrr.get("rrf") is not None)
    tier1: dict[str, Any] = {
        "oracle": t1_summary.get("oracle"),
        "rrf": t1_summary.get("rrf"),
        "rrf_nms_only": t1_summary.get("rrf_nms_only"),
        "model": t1_summary.get("model"),
        "masked": t1_summary.get("masked"),
        "delta": {},
        "masked_delta": {},
    }
    deltas1: dict[str, BootstrapResult | None] = {}
    deltas1_masked: dict[str, BootstrapResult | None] = {}
    for metric, ids in (("ndcg@10", ids1_ndcg), ("mrr", ids1_mrr)):
        if model_run:
            deltas1[metric] = _bootstrap_delta(
                t1_metrics["model"][metric],
                t1_metrics["rrf"][metric],
                ids,
                clusters1,
                1,
                profile,
                metric,
                cfg,
            )
            tier1["delta"][metric] = _delta_block(deltas1[metric])
        if masked_run:
            deltas1_masked[metric] = _bootstrap_delta(
                t1_metrics["masked"][metric],
                t1_metrics["rrf"][metric],
                ids,
                clusters1,
                1,
                profile,
                metric,
                cfg,
            )
            tier1["masked_delta"][metric] = _delta_block(deltas1_masked[metric])
    if model_run:  # descriptive: the recall delta has no CI and is not part of the rule
        tier1["delta_recall_episode@50_mean"] = _mean_delta(
            t1_metrics["model"]["recall_episode@50"], t1_metrics["rrf"]["recall_episode@50"]
        )
    n_clipped = sum(s.clipped for s in t1_scores.values())

    # ------------------------------------------------------------------------------ Tier 2
    t2_scores, t2_live = _tier2(t2, cfg)
    clusters2 = {r.query_id: r.cluster for r in t2}
    tier2_block: dict[str, Any] = {"rrf": None, "model": None, "masked": None, "delta": {}}
    rankers2 = sorted({n for r in t2 if not r.empty_pool for n in r.lists})
    coverage: dict[str, Any] = {}
    for name in rankers2:
        ndcg = _t2_values(t2_scores, name, "ndcg")
        mrr = _t2_values(t2_scores, name, "mrr")
        cov = [s[name].top10_coverage for s in t2_scores.values() if name in s]
        tier2_block[name] = {
            "ndcg@10": macro_mean(ndcg),
            "mrr": macro_mean(mrr),
            "mrr@>=4": macro_mean(_t2_values(t2_scores, name, "mrr_ge4")),
            "n_ndcg": sum(v is not None for v in ndcg.values()),
            "n_mrr": sum(v is not None for v in mrr.values()),
        }
        coverage[name] = {
            "top10_coverage": math.fsum(cov) / len(cov) if cov else None,
            "share_queries_full": sum(c == 1.0 for c in cov) / len(cov) if cov else None,
            "n_judged_in_pool": (
                math.fsum(float(len(r.judged)) for r in t2 if not r.empty_pool)
                / max(1, len([r for r in t2 if not r.empty_pool]))
            ),
        }
    tier2_block["coverage"] = coverage or None
    deltas2: dict[str, BootstrapResult | None] = {}
    if "model" in rankers2 and "rrf" in rankers2:
        for metric, attr in (("ndcg@10", "ndcg"), ("mrr", "mrr")):
            m = _t2_values(t2_scores, "model", attr)
            b = _t2_values(t2_scores, "rrf", attr)
            ids = sorted(q for q, v in b.items() if v is not None)
            deltas2[metric] = _bootstrap_delta(m, b, ids, clusters2, 2, profile, metric, cfg)
            tier2_block["delta"][metric] = _delta_block(deltas2[metric])
        tier2_block["pessimistic_unjudged_zero"] = {
            name: {
                "ndcg@10": macro_mean(_t2_values(t2_scores, name, "ndcg_pessimistic")),
                "mrr": macro_mean(_t2_values(t2_scores, name, "mrr_pessimistic")),
            }
            for name in rankers2
        }
    by_lang: dict[str, Any] = {}
    for lang in ("en", "ja"):
        sub = {r.query_id for r in t2 if r.lang == lang and not r.empty_pool}
        by_lang[lang] = {
            name: {
                "ndcg@10": macro_mean(_t2_values(t2_scores, name, "ndcg"), sorted(sub)),
                "mrr": macro_mean(_t2_values(t2_scores, name, "mrr"), sorted(sub)),
                "n": len(sub),
            }
            for name in rankers2
            if name in ("rrf", "model")
        }
    tier2_block["by_lang"] = by_lang
    tier2_block["judge_precheck"] = None if tier2 is None else judge_precheck(profile, tier2, cfg)

    # ---------------------------------------------------------------- counts, dropped queries
    fused = {r.query_id: r.n_before_filter for r in (*t1, *t2)}
    empties1 = [r.query_id for r in t1 if r.empty_pool]
    empties2 = [r.query_id for r in t2 if r.empty_pool]
    errors1 = [d for d in drop if d.tier == 1]
    errors2 = [d for d in drop if d.tier == 2]
    dropped_out: list[dict[str, Any]] = (
        [
            {"id": q, "tier": 1, "reason": "empty_pool", "n_fused_before_filter": fused[q]}
            for q in sorted(empties1)
        ]
        + [
            {"id": q, "tier": 2, "reason": "empty_pool", "n_fused_before_filter": fused[q]}
            for q in sorted(empties2)
        ]
        + [
            {"id": d.query_id, "tier": d.tier, "reason": d.reason}
            for d in sorted(drop, key=lambda d: (d.tier, d.query_id))
        ]
        + [
            {"id": q, "tier": 1, "reason": "ndcg_undefined: no gain in the pool"}
            for q in sorted(set(t1_scores) - set(ids1_ndcg))
        ]
    )
    n_block: dict[str, Any] = {
        "tier1_test": len(t1) + len(errors1),
        "tier1_defined_ndcg": len(ids1_ndcg),
        "tier2": len(t2) + len(errors2),
        "tier2_defined": sum(
            1
            for q in t2_live
            if any(s.ndcg is not None for s in t2_scores[q].values())
            and t2_scores[q].get("rrf") is not None
            and t2_scores[q]["rrf"].ndcg is not None
        ),
        "empty_pool": len(empties1) + len(empties2),
        "empty_pool_tier1": len(empties1),
        "empty_pool_tier2": len(empties2),
        "pool_size_tier1": _pool_stats(t1),
        "pool_size_tier2": _pool_stats(t2),
        "error_tier1": len(errors1),
        "error_tier2": len(errors2),
        "clipped": n_clipped
        + sum(int(s.clipped) for per in t2_scores.values() for s in per.values()),
    }

    # ----------------------------------------------------------- evidence and the decision
    evidence = ProfileEvidence(
        profile=profile,
        model_run=model_run,
        n_tier1_test=n_block["tier1_test"],
        n_tier1_defined_ndcg=n_block["tier1_defined_ndcg"],
        n_tier1_empty_pool=len(empties1),
        tier1_ndcg=_stat(deltas1.get("ndcg@10")),
        tier1_mrr=_stat(deltas1.get("mrr")),
        tier2_ndcg=_stat(deltas2.get("ndcg@10")),
        tier2_mrr=_stat(deltas2.get("mrr")),
        masked_ndcg=_stat(deltas1_masked.get("ndcg@10")),
        masked_mrr=_stat(deltas1_masked.get("mrr")),
        mask_empty=mask_empty,
        masked_run=masked_run,
        coverage={n: (c["top10_coverage"] if c else None) for n, c in coverage.items()},
        min_queries=cfg.min_queries,
        min_coverage=cfg.min_coverage,
        max_empty_pool_share=cfg.max_empty_pool_share,
    )
    if rrf_fallback and rule != RULE_REV1:
        raise ValueError("rrf_fallback exists only under the adr-0012-rev1 rule")
    decision = (
        decide_profile(
            evidence,
            rule,
            serving="rrf_fallback" if rrf_fallback else "model",
            t2_ci_upper_min=t2_ci_upper_min,
        )
        if compute_verdict
        else None
    )
    # the diversity gain is evaluated only for a model that beats RRF on relevance, so diversity
    # cannot be bought with relevance: Tier 2 positive (adr-0009) or Tier 2 no harm (rev1)
    t2_ok = (
        None
        if decision is None
        else (decision.t2_no_harm if rule == RULE_REV1 else decision.t2_positive)
    )
    beats = decision is not None and bool(decision.t1_strict) and bool(t2_ok)

    # ----------------------------------------------------- profile specific ground-truth metrics
    block: dict[str, Any] = {
        "n": n_block,
        "mask_empty": mask_empty,
        "tier1": tier1,
        "tier2": tier2_block,
        "targets": {},
        "dropped_queries": dropped_out,
    }
    extras1 = {r.query_id: tier1_extras(r, profile, gt, spans, cfg) for r in t1 if not r.empty_pool}
    extras2 = {r.query_id: tier1_extras(r, profile, gt, spans, cfg) for r in t2 if not r.empty_pool}
    if profile == "training_data_mining":
        _mining(
            block,
            extras1,
            extras2,
            clusters1,
            clusters2,
            cfg,
            profile,
            div_random,
            model_run,
            beats,
        )
    elif profile == "sim_config_match":
        _sim(block, extras1, extras2, cfg, model_run, masked_run)
    _targets(block, profile, cfg, tier1, model_run, masked_run)
    if (
        rule == RULE_REV1
    ):  # ranker recorded per target; a fallback profile is judged on the RRF list
        block["targets"] = rebase_targets(block["targets"], block, fallback=rrf_fallback)

    per_query = {
        "tier1": {
            q: {
                "ndcg@10": dict(s.ndcg),
                "mrr": dict(s.mrr),
                "recall_episode@50": dict(s.recall),
            }
            for q, s in sorted(t1_scores.items())
        },
        "tier2": {
            q: {
                name: {
                    "ndcg": sc.ndcg,
                    "mrr": sc.mrr,
                    "mrr_ge4": sc.mrr_ge4,
                    "top10_coverage": sc.top10_coverage,
                }
                for name, sc in per.items()
            }
            for q, per in sorted(t2_scores.items())
        },
        "extras_tier1": {q: _jsonable(e) for q, e in sorted(extras1.items())},
        "extras_tier2": {q: _jsonable(e) for q, e in sorted(extras2.items())},
    }
    block["_decision"] = decision
    return ProfileQuality(block=block, evidence=evidence, per_query=per_query)


def _mean_delta(
    model: Mapping[str, float | None], base: Mapping[str, float | None]
) -> float | None:
    diffs: list[float] = []
    for q in sorted(model):
        m, b = model[q], base.get(q)
        if m is not None and b is not None:
            diffs.append(m - b)
    return math.fsum(diffs) / len(diffs) if diffs else None


def _stat(res: BootstrapResult | None) -> DeltaStat | None:
    if res is None:
        return None
    return DeltaStat(res.mean, res.ci_lo, res.ci_hi, res.n_queries, res.n_clusters)


def _pool_stats(recs: Sequence[QueryRecord]) -> dict[str, Any]:
    """Pool sizes after the held-out filter (and fused sizes before it): median, min, max."""
    after = sorted(len(r.pool_ids) for r in recs)
    before = sorted(r.n_before_filter for r in recs)
    if not after:
        return {"median": None, "min": None, "max": None, "fused_before_filter_median": None}
    return {
        "median": float(np.median(after)),
        "min": after[0],
        "max": after[-1],
        "fused_before_filter_median": float(np.median(before)),
    }


def as_map(obj: object) -> dict[str, Any]:
    """``obj`` as a dict (``None`` / non-mapping gives an empty one)."""
    return dict(cast("Mapping[str, Any]", obj)) if isinstance(obj, Mapping) else {}


def _jsonable(obj: object) -> object:
    if isinstance(obj, Mapping):
        items = cast("Mapping[object, object]", obj)
        return {str(k): _jsonable(v) for k, v in items.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in cast("Sequence[object]", obj)]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


# ---------------------------------------------------------------------------- training_data_mining
def _mining_tier(
    extras: Mapping[str, Mapping[str, Mapping[str, object]]],
    clusters: Mapping[str, str],
    tier: int,
    profile: str,
    cfg: EvalConfig,
    model_run: bool,
    div_random: float | None,
) -> dict[str, Any]:
    def div(ranker: str) -> dict[str, float | None]:
        return {
            q: (None if e[ranker].get("diversity") is None else float(e[ranker]["diversity"]))  # type: ignore[arg-type]
            for q, e in extras.items()
            if ranker in e
        }

    out: dict[str, Any] = {
        "div_rrf": macro_mean(div("rrf")),
        "div_rrf_nms_only": macro_mean(div("rrf_nms_only")),
        "div_model": None,
        "div_random": div_random,
        "gain_vs_unranked": None,
        "gain_vs_baseline": None,
    }
    if model_run:
        r1, m1, b1 = _gain(
            div("model"),
            div("rrf_nms_only"),
            clusters,
            tier,
            profile,
            "diversity_gain_vs_unranked",
            cfg,
        )
        r2, _, _ = _gain(
            div("model"), div("rrf"), clusters, tier, profile, "diversity_gain_vs_baseline", cfg
        )
        out["gain_vs_unranked"] = _gain_block(r1)
        out["gain_vs_baseline"] = _gain_block(r2)
        out["div_model"] = m1
        if b1 is not None:
            out["div_rrf_nms_only"] = b1
    return out


def _corrupt_tier(
    extras: Mapping[str, Mapping[str, Mapping[str, object]]], ranker: str
) -> dict[str, Any]:
    rows = [e[ranker] for e in extras.values() if ranker in e]
    shown = sum(int(r["shown"]) for r in rows)  # type: ignore[arg-type]
    count = sum(int(r["corrupted"]) for r in rows)  # type: ignore[arg-type]
    unsuccessful = sum(int(r["unsuccessful"]) for r in rows)  # type: ignore[arg-type]
    return {
        "rate": count / shown if shown else None,
        "count": count,
        "shown": shown,
        "queries_with_any": sum(int(r["corrupted"]) > 0 for r in rows),  # type: ignore[arg-type]
        "unsuccessful_rate": unsuccessful / shown if shown else None,
    }


def _mining(
    block: dict[str, Any],
    extras1: Mapping[str, Mapping[str, Mapping[str, object]]],
    extras2: Mapping[str, Mapping[str, Mapping[str, object]]],
    clusters1: Mapping[str, str],
    clusters2: Mapping[str, str],
    cfg: EvalConfig,
    profile: str,
    div_random: float | None,
    model_run: bool,
    beats: bool,
) -> None:
    d1 = _mining_tier(extras1, clusters1, 1, profile, cfg, model_run, div_random)
    d2 = _mining_tier(extras2, clusters2, 2, profile, cfg, model_run, div_random)
    block["diversity"] = {**d1, "tier2": d2, "gain_evaluated": bool(model_run and beats)}
    ranker = "model" if model_run else "rrf"
    c1 = _corrupt_tier(extras1, ranker)
    c2 = _corrupt_tier(extras2, ranker)
    for c, ex in ((c1, extras1), (c2, extras2)):
        base = _corrupt_tier(ex, "rrf")
        c["baseline_rate"] = base["rate"]
        c["baseline_count"] = base["count"]
    block["corrupted"] = {"tier1": c1, "tier2": c2, "ranker": ranker}


# -------------------------------------------------------------------------------- sim_config_match
def _pe_tier(
    extras: Mapping[str, Mapping[str, Mapping[str, object]]], ranker: str, tau: float
) -> dict[str, Any]:
    rows = [(q, e[ranker]) for q, e in extras.items() if ranker in e]
    pe = {q: (None if r.get("pe") is None else float(r["pe"])) for q, r in rows}  # type: ignore[arg-type]
    within = sum(int(r.get("within", 0)) for _, r in rows)  # type: ignore[arg-type]
    shown = sum(int(r["shown"]) for _, r in rows if r.get("pe") is not None)  # type: ignore[arg-type]
    mass = [float(v) for _, r in rows for v in r.get("mass_rel_err", [])]  # type: ignore[union-attr]
    fric = [float(v) for _, r in rows for v in r.get("friction_abs_err", [])]  # type: ignore[union-attr]
    return {
        "pe": macro_mean(pe),
        "share_within_tol": within / shown if shown else None,
        "median_rel_mass_err": float(np.median(mass)) if mass else None,
        "median_abs_friction_err": float(np.median(fric)) if fric else None,
        "n_queries": sum(v is not None for v in pe.values()),
        "tau": tau,
    }


def _sim(
    block: dict[str, Any],
    extras1: Mapping[str, Mapping[str, Mapping[str, object]]],
    extras2: Mapping[str, Mapping[str, Mapping[str, object]]],
    cfg: EvalConfig,
    model_run: bool,
    masked_run: bool,
) -> None:
    ranker = "model" if model_run else "rrf"
    base = _pe_tier(extras1, "rrf", cfg.tau)
    cur = _pe_tier(extras1, ranker, cfg.tau)
    oracle_pe = {
        q: (None if e["oracle"].get("pe") is None else float(e["oracle"]["pe"]))  # type: ignore[arg-type]
        for q, e in extras1.items()
        if "oracle" in e
    }
    rows2 = [e[ranker] for e in extras2.values() if ranker in e]
    inr = sum(int(r.get("in_range", 0)) for r in rows2)  # type: ignore[arg-type]
    den = sum(int(r.get("in_range_defined", 0)) for r in rows2)  # type: ignore[arg-type]
    block["param_error"] = {
        "pe": cur["pe"],
        "pe_rrf": base["pe"],
        "pe_masked": _pe_tier(extras1, "masked", cfg.tau)["pe"] if masked_run else None,
        "pe_oracle": macro_mean(oracle_pe),
        "share_within_tol": cur["share_within_tol"],
        "median_rel_mass_err": cur["median_rel_mass_err"],
        "median_abs_friction_err": cur["median_abs_friction_err"],
        "in_range_rate_tier2": inr / den if den else None,
        "ranker": ranker,
    }


# ------------------------------------------------------------------------------------ targets
def _status(value: float | None, ok: bool | None, model_run: bool) -> str:
    if not model_run or value is None or ok is None:
        return "not_evaluable"
    return "met" if ok else "not_met"


def _targets(
    block: dict[str, Any],
    profile: str,
    cfg: EvalConfig,
    tier1: Mapping[str, Any],
    model_run: bool,
    masked_run: bool,
) -> None:
    t = cfg.targets
    out: dict[str, Any] = {}

    def entry(
        name: str,
        value: float | None,
        rrf_value: float | None,
        masked_value: float | None,
        threshold: float,
        set_: str,
        ok: bool | None,
    ) -> None:
        out[name] = {
            "value": value,
            "rrf_value": rrf_value,
            "masked_value": masked_value,
            "threshold": threshold,
            "set": set_,
            "status": _status(value, ok, model_run),
        }

    def get(name: str, key: str) -> float | None:
        s = tier1.get(name)
        return None if s is None else s.get(key)

    if profile == "scene_discovery":
        v = get("model", "ndcg@10")
        entry(
            "ndcg@10",
            v,
            get("rrf", "ndcg@10"),
            get("masked", "ndcg@10"),
            t.scene_discovery_ndcg10,
            "tier1_test",
            None if v is None else v >= t.scene_discovery_ndcg10,
        )
        out["ndcg@10"]["tier2_value"] = as_map(block["tier2"].get("model")).get("ndcg@10")
    elif profile == "sensor_anomaly_debug":
        v = get("model", "recall_episode@50")
        entry(
            "recall_episode@50",
            v,
            get("rrf", "recall_episode@50"),
            get("masked", "recall_episode@50"),
            t.sensor_anomaly_recall50,
            "tier1_test",
            None if v is None else v >= t.sensor_anomaly_recall50,
        )
        oracle = as_map(tier1.get("oracle")).get("recall_episode@50")
        out["recall_episode@50"]["oracle_value"] = oracle
        if oracle is not None and oracle < t.sensor_anomaly_recall50:
            out["recall_episode@50"]["status"] = "unattainable_on_corpus"  # no ranker can reach it
        v = get("model", "mrr")
        entry(
            "mrr",
            v,
            get("rrf", "mrr"),
            get("masked", "mrr"),
            t.sensor_anomaly_mrr,
            "tier1_test",
            None if v is None else v >= t.sensor_anomaly_mrr,
        )
    elif profile == "training_data_mining":
        div = block["diversity"]
        gain = div["gain_vs_unranked"]
        ok: bool | None = None
        if gain is not None and div["gain_evaluated"]:
            ok = gain["value"] >= t.training_data_mining_div_gain and gain["ci95"][0] > 0.0
        value = None if gain is None else gain["value"]
        entry(
            "diversity_gain",
            value,
            None,
            None,
            t.training_data_mining_div_gain,
            "tier1_test",
            ok if div["gain_evaluated"] else None,
        )
        out["diversity_gain"]["ci95"] = None if gain is None else gain["ci95"]
        out["diversity_gain"]["tier2_gain"] = as_map(div["tier2"].get("gain_vs_unranked")).get(
            "value"
        )
        corr = block["corrupted"]
        c1, c2 = corr["tier1"], corr["tier2"]
        both = (
            None
            if c1["count"] is None or c2["count"] is None
            else (c1["count"] == 0 and c2["count"] == 0)
        )
        entry(
            "corrupted_rate",
            c1["rate"],
            c1["baseline_rate"],
            None,
            t.training_data_mining_corrupted,
            "tier1_test+tier2",
            both,
        )
        out["corrupted_rate"]["tier2_value"] = c2["rate"]
        out["corrupted_rate"]["count_tier1"] = c1["count"]
        out["corrupted_rate"]["count_tier2"] = c2["count"]
    elif profile == "sim_config_match":
        pe = block["param_error"]
        v = pe["pe"]
        attainable = pe["pe_oracle"] is not None and pe["pe_oracle"] <= cfg.tau
        entry(
            "param_error",
            v,
            pe["pe_rrf"],
            pe["pe_masked"],
            cfg.tau,
            "tier1_test",
            None if v is None else v <= cfg.tau,
        )
        out["param_error"]["pe_oracle"] = pe["pe_oracle"]
        if pe["pe_oracle"] is not None and not attainable:
            out["param_error"]["status"] = "unattainable_on_corpus"
    block["targets"] = out
