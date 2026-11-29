"""From the records of a gate evaluation to the numbers the decisions read (ADR-0013 D-8).

Every model is measured by the unchanged ADR-0009 aggregation (``build_profile_quality``: metrics,
paired cluster bootstrap against RRF with ``rng([0, tier, profile, metric])``, targets); the
candidate is compared with the incumbent on the same per-query values with
``rng([1, tier, profile, metric])``. All rankers of one run share the pools, the judged grades and
therefore the set of defined queries.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final, cast

from robosearch.ltr._eval.bootstrap import (
    BootstrapResult,
    bootstrap_ci,
    cluster_sums,
    deltas,
    make_rng,
)
from robosearch.ltr._eval.config import BootstrapConfig, EvalConfig, Spans
from robosearch.ltr._eval.groundtruth import GroundTruthIndex, random_pair_diversity
from robosearch.ltr._eval.quality import Dropped, build_profile_quality
from robosearch.ltr._eval.report import ListRow
from robosearch.ltr._eval.scoring import (
    QueryRecord,
    RankedList,
    score_tier1_query,
    score_tier2_record,
)
from robosearch.ltr._eval.tier2 import Tier2Query
from robosearch.ltr._eval.verdict import RULE_REV1, DeltaStat
from robosearch.ltr._promotion.config import PromotionConfig
from robosearch.ltr._promotion.decision import IncumbentDeltas, ModelResult
from robosearch.schemas import RankingProfile

__all__ = [
    "MASKED_SUFFIX",
    "attach_grades",
    "gate_eval_config",
    "incumbent_deltas",
    "list_rows",
    "measure_model",
]

MASKED_SUFFIX: Final[str] = "_masked"
_BASELINES: Final[tuple[str, ...]] = ("rrf", "rrf_nms_only")


def gate_eval_config(cfg: EvalConfig, config: PromotionConfig) -> EvalConfig:
    """The harness configuration with the gate's bootstrap and eligibility thresholds."""
    b = config.bootstrap
    e = config.eligibility
    return cfg.model_copy(
        update={
            "g3_rule": RULE_REV1,
            "min_queries": e.min_tier1_defined_ndcg,
            "min_coverage": e.min_tier2_top10_coverage,
            "max_empty_pool_share": e.max_empty_pool_share,
            "bootstrap": BootstrapConfig(B=b.B, seed_prefix=b.seed_prefix_rrf, ci=b.ci),
        }
    )


def attach_grades(
    records: Sequence[QueryRecord],
    queries: Mapping[str, Tier2Query],
    grades: Mapping[str, Mapping[str, int]],
) -> list[QueryRecord]:
    """Tier 2 records with the judged grades of their query (``{query_hash: {segment: grade}}``)."""
    return [
        r
        if r.tier != 2
        else replace(r, judged=dict(grades.get(queries[r.query_id].query_hash, {})))
        for r in records
    ]


def _view(records: Sequence[QueryRecord], rankers: Mapping[str, str]) -> list[QueryRecord]:
    """The records with the lists renamed (``{new name: name in the record}``)."""
    out: list[QueryRecord] = []
    for record in records:
        lists: dict[str, RankedList] = {
            new: record.lists[old] for new, old in rankers.items() if old in record.lists
        }
        out.append(replace(record, lists=lists))
    return out


def measure_model(
    profile: RankingProfile,
    name: str,
    model_sha256: str,
    *,
    records: Sequence[QueryRecord],
    dropped: Sequence[Dropped],
    gt: GroundTruthIndex,
    spans: Spans,
    cfg: EvalConfig,
    mask_nonempty: bool,
) -> tuple[ModelResult, dict[str, Any]]:
    """Ranker ``name`` (and its masked twin) against RRF: the decision input and the quality
    block of the report. ``cfg`` is :func:`gate_eval_config`."""
    view = _view(
        records,
        {
            "rrf": "rrf",
            "rrf_nms_only": "rrf_nms_only",
            "model": name,
            "masked": name + MASKED_SUFFIX,
        },
    )
    div_random: float | None = None
    if profile is RankingProfile.training_data_mining:
        rows = [gt.get(i) for i in sorted(gt.ids())]
        if len(rows) >= 2:
            div_random = random_pair_diversity(
                rows, spans, cfg.diversity.random_pairs, cfg.diversity.random_seed
            )
    quality = build_profile_quality(
        profile=profile.value,
        records=view,
        dropped=dropped,
        cfg=cfg,
        spans=spans,
        gt=gt,
        tier2=None,
        mask_empty=not mask_nonempty,
        div_random=div_random,
        compute_verdict=True,
        rule=RULE_REV1,
        rrf_fallback=False,
        t2_ci_upper_min=cfg.t2_no_harm.ci_upper_min,
    )
    block = {k: v for k, v in quality.block.items() if k != "_decision"}
    targets = {
        str(k): str(cast("Mapping[str, Any]", v)["status"])
        for k, v in cast("Mapping[str, Any]", block["targets"]).items()
    }
    corrupted: tuple[int | None, int | None] = (None, None)
    corr = cast("Mapping[str, Any] | None", block.get("corrupted"))
    if corr is not None and corr.get("ranker") == "model":
        corrupted = (int(corr["tier1"]["count"]), int(corr["tier2"]["count"]))
    result = ModelResult(
        model_sha256=model_sha256,
        evidence=quality.evidence,
        n_tier2_defined=int(block["n"]["tier2_defined"]),
        targets=targets,
        corrupted=corrupted,
    )
    return result, block


def _stat(result: BootstrapResult | None) -> DeltaStat | None:
    if result is None:
        return None
    return DeltaStat(result.mean, result.ci_lo, result.ci_hi, result.n_queries, result.n_clusters)


def incumbent_deltas(
    profile: RankingProfile,
    candidate: str,
    incumbent: str,
    *,
    records: Sequence[QueryRecord],
    cfg: EvalConfig,
    config: PromotionConfig,
) -> IncumbentDeltas:
    """Paired deltas ``candidate - incumbent`` with their cluster-bootstrap CIs."""
    view = _view(records, {"rrf": "rrf", "c": candidate, "i": incumbent})
    out: dict[tuple[int, str], DeltaStat | None] = {}
    for tier in (1, 2):
        live = [r for r in view if r.tier == tier and not r.empty_pool]
        clusters = {r.query_id: r.cluster for r in live}
        values: dict[str, dict[str, dict[str, float | None]]] = {
            m: {"c": {}, "i": {}, "rrf": {}} for m in ("ndcg@10", "mrr")
        }
        for record in live:
            if tier == 1:
                s1 = score_tier1_query(record, cfg)
                for name in record.lists:
                    values["ndcg@10"][name][record.query_id] = s1.ndcg.get(name)
                    values["mrr"][name][record.query_id] = s1.mrr.get(name)
            else:
                s2 = score_tier2_record(record, cfg)
                for name, score in s2.items():
                    values["ndcg@10"][name][record.query_id] = score.ndcg
                    values["mrr"][name][record.query_id] = score.mrr
        for metric, by_ranker in values.items():
            ids = sorted(q for q, v in by_ranker["rrf"].items() if v is not None)
            if any(q not in by_ranker["c"] or q not in by_ranker["i"] for q in ids):
                out[(tier, metric)] = None  # a compared ranker did not run: undefined
                continue
            d = deltas(by_ranker["c"], by_ranker["i"], ids)
            if not d:
                out[(tier, metric)] = None
                continue
            rng = make_rng(config.bootstrap.seed_prefix_incumbent, tier, profile, metric)
            out[(tier, metric)] = _stat(
                bootstrap_ci(
                    cluster_sums(d, clusters), rng, config.bootstrap.B, config.bootstrap.ci
                )
            )
    return IncumbentDeltas(
        t1_ndcg=out[(1, "ndcg@10")],
        t1_mrr=out[(1, "mrr")],
        t2_ndcg=out[(2, "ndcg@10")],
        t2_mrr=out[(2, "mrr")],
    )


def list_rows(records: Sequence[QueryRecord]) -> list[ListRow]:
    """The displayed lists as the rows of ``lists.parquet`` (query id, ranker, rank order)."""
    rows: list[ListRow] = []
    for record in sorted(records, key=lambda r: (r.tier, r.query_id)):
        grades = record.grade_of if record.tier == 1 else record.judged
        for ranker in sorted(record.lists):
            lst = record.lists[ranker]
            for rank, (sid, score) in enumerate(zip(lst.ids, lst.scores, strict=True), 1):
                rows.append(
                    (record.tier, record.query_id, ranker, rank, sid, float(score), grades.get(sid))
                )
    return rows
