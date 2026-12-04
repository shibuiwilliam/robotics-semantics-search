"""Condition Z inside the gate: the null rankers, their per-query metrics and the outcome
(ADR-0019 D-3). The statistic itself is ``ltr._nulls.zstat`` (pure); this module is the glue.

* The 99 label-shuffled models of a VERIFIED ensemble and the 99 random orderings are scored by
  the evaluator on the candidate's own pools (same default filters, NMS, MMR and top-K) under the
  ranker names ``null_s_000`` ... and ``null_r_000`` ... (:func:`null_request_parts`).
* The null lists are NEVER part of the stage-B judging, of coverage, of the quality blocks or of
  ``lists.parquet``: :func:`strip_null_lists` removes them from the records right after the
  evaluation; Z reads them only over Tier 1 (whose labels are total, so no judge call is needed).
* :func:`compute_z` builds the per-query NDCG@10 / MRR dictionaries, decides degeneracy with
  ``identical_to_rrf`` / ``ensemble_is_degenerate`` (more than half of the shuffled members equal
  to the RRF list on every Tier 1 query: ``not_evaluable``) and calls ``evaluate_condition_z``.

Z is part of the candidate decision only; it is never an input of the served verdict, of the
verdict of record or of a demotion.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.scoring import QueryRecord, score_tier1_query
from robosearch.ltr._nulls import (
    METRICS,
    NullSpec,
    VerifiedNullEnsemble,
    ZResult,
    ensemble_is_degenerate,
    evaluate_condition_z,
    identical_to_rrf,
    load_shuffled_models,
    random_scores,
)
from robosearch.ltr._nulls.spec import N_BOOT
from robosearch.ltr._promotion.config import NullModelsConfig
from robosearch.ltr.trainer import TrainedModel
from robosearch.schemas import RankingProfile

__all__ = [
    "NULL_RANDOM_PREFIX",
    "NULL_SHUFFLED_PREFIX",
    "ZOutcome",
    "compute_z",
    "is_null_name",
    "null_request_parts",
    "null_spec_of",
    "random_name",
    "random_pair_scores",
    "shuffled_name",
    "strip_null_lists",
]

NULL_SHUFFLED_PREFIX: Final[str] = "null_s_"
NULL_RANDOM_PREFIX: Final[str] = "null_r_"
ZStatus = Literal["pass", "fail", "not_evaluable"]
_CANDIDATE: Final[str] = "candidate"


def shuffled_name(k: int) -> str:
    return f"{NULL_SHUFFLED_PREFIX}{k:03d}"


def random_name(k: int) -> str:
    return f"{NULL_RANDOM_PREFIX}{k:03d}"


def is_null_name(name: str) -> bool:
    return name.startswith((NULL_SHUFFLED_PREFIX, NULL_RANDOM_PREFIX))


def null_spec_of(config: NullModelsConfig) -> NullSpec:
    """The sizes and seeds of ``promotion.yaml`` as the spec the null modules take."""
    return NullSpec(
        n_shuffled=config.n_shuffled,
        shuffled_seed_base=config.shuffled_seed_base,
        n_random=config.n_random,
        random_seed_base=config.random_seed_base,
    )


def null_request_parts(
    verified: VerifiedNullEnsemble,
) -> tuple[dict[str, TrainedModel], dict[str, int]]:
    """``({name: shuffled model}, {name: random seed})`` for an evaluation request.

    The models come from the VERIFIED ensemble in member order (``k`` = 0 .. n - 1); the random
    seeds are ``random_seed_base + k``.
    """
    models = {shuffled_name(k): m for k, m in enumerate(load_shuffled_models(verified))}
    seeds = {random_name(k): seed for k, seed in enumerate(verified.random_seeds)}
    return models, seeds


def random_pair_scores(seed: int, query_id: str, segment_ids: Sequence[str]) -> dict[str, float]:
    """Scores of the random ranker of ``seed`` for ``segment_ids`` of one query."""
    values = random_scores(seed, [(query_id, s) for s in segment_ids])
    return {s: float(v) for s, v in zip(segment_ids, values, strict=True)}


def strip_null_lists(records: Sequence[QueryRecord]) -> list[QueryRecord]:
    """The records without the lists of the null rankers (what judging, coverage, the quality
    blocks and ``lists.parquet`` see)."""
    out: list[QueryRecord] = []
    for r in records:
        if any(is_null_name(n) for n in r.lists):
            out.append(replace(r, lists={n: v for n, v in r.lists.items() if not is_null_name(n)}))
        else:
            out.append(r)
    return out


@dataclass(frozen=True, slots=True)
class ZOutcome:
    """Condition Z of one run: ``pass`` iff all four comparisons pass, ``fail`` if any fails,
    ``not_evaluable`` otherwise (degenerate ensemble, undefined metric, wrong member count).

    ``ci_lower_bound_gt`` is the interval bound Z was decided with (the settings of the run, the
    STORED ones on a replay); the condition texts quote it, so a replay under a stricter
    ``promotion.yaml`` reproduces the digest. It is not part of :meth:`to_json` (the stored
    settings already hold it)."""

    status: ZStatus
    result: ZResult | None
    degenerate: bool
    n_identical_to_rrf: int
    n_queries: int
    reason: str | None
    candidate_means: Mapping[str, float | None]
    null_means: Mapping[str, Mapping[str, Sequence[float | None]]]  # family -> metric -> per member
    ci_lower_bound_gt: float

    def to_json(self) -> dict[str, Any]:
        """Everything of Z, inside ``quality_digest`` (D-3: the null per-ranker means too)."""
        return {
            "status": self.status,
            "degenerate": self.degenerate,
            "n_shuffled_identical_to_rrf": self.n_identical_to_rrf,
            "n_queries": self.n_queries,
            "reason": self.reason,
            "candidate_means": dict(self.candidate_means),
            "null_means": {
                f: {m: list(v) for m, v in by.items()} for f, by in self.null_means.items()
            },
            "comparisons": None if self.result is None else self.result.to_json()["comparisons"],
        }


def _defined_ids(values: Mapping[str, float | None]) -> list[str]:
    return sorted(q for q, v in values.items() if v is not None and math.isfinite(v))


def _mean(values: Mapping[str, float | None], order: Sequence[str]) -> float | None:
    got = [values.get(q) for q in order]
    if not order or any(v is None or not math.isfinite(v) for v in got):
        return None
    return math.fsum(float(v) for v in got if v is not None) / len(order)


def compute_z(
    records: Sequence[QueryRecord],
    *,
    profile: RankingProfile,
    spec: NullSpec,
    config: NullModelsConfig,
    cfg: EvalConfig,
    candidate: str = _CANDIDATE,
) -> ZOutcome:
    """Condition Z on the Tier 1 records of ``records`` (which still hold the null lists).

    ``spec`` is the verified ensemble's spec (the configured sizes); ``config`` supplies the
    bootstrap prefix and the interval bound; ``cfg`` is the gate's evaluation config (NDCG@10
    and MRR as ADR-0009).

    Degeneracy (ADR-0019 D-3: "more than half of the S members return exactly the RRF list on
    every query") is decided on the TIER 1 queries with a pool ONLY, the same query set as the
    statistic: Tier 2 lists are never compared (the null lists are stripped before judging, and
    Z is a Tier 1 condition). A member that equals RRF on every Tier 1 query counts as identical
    whatever it would return on Tier 2.
    """
    live = [r for r in records if r.tier == 1 and not r.empty_pool]
    shuffled = [shuffled_name(k) for k in range(spec.n_shuffled)]
    randoms = [random_name(k) for k in range(spec.n_random)]
    clusters = {r.query_id: r.cluster for r in live}
    values: dict[str, dict[str, dict[str, float | None]]] = {
        m: {n: {} for n in (candidate, *shuffled, *randoms)} for m in METRICS
    }
    for record in live:
        scored = score_tier1_query(record, cfg)
        for name in (candidate, *shuffled, *randoms):
            values["ndcg@10"][name][record.query_id] = scored.ndcg.get(name)
            values["mrr"][name][record.query_id] = scored.mrr.get(name)

    rrf_lists = {r.query_id: r.lists["rrf"].ids for r in live if "rrf" in r.lists}
    flags = [
        identical_to_rrf(
            {r.query_id: r.lists[n].ids for r in live if n in r.lists},
            rrf_lists,
        )
        for n in shuffled
    ]
    # V_m(r) over the queries for which m is defined (a ranker-independent set: the candidate's)
    order = {m: _defined_ids(values[m][candidate]) for m in METRICS}
    candidate_means = {m: _mean(values[m][candidate], order[m]) for m in METRICS}
    null_means = {
        family: {m: [_mean(values[m][n], order[m]) for n in names] for m in METRICS}
        for family, names in (("shuffled", shuffled), ("random", randoms))
    }
    n_identical = sum(flags)
    degenerate = bool(flags) and ensemble_is_degenerate(flags)
    if degenerate:
        return ZOutcome(
            "not_evaluable",
            None,
            True,
            n_identical,
            len(live),
            f"the shuffled ensemble is degenerate: {n_identical} of {len(flags)} members return "
            "exactly the RRF list on every Tier 1 query",
            candidate_means,
            null_means,
            config.ci_lower_bound_gt,
        )
    if not live:
        return ZOutcome(
            "not_evaluable", None, False, n_identical, 0, "no Tier 1 query with a pool",
            candidate_means, null_means, config.ci_lower_bound_gt,
        )  # fmt: skip
    result = evaluate_condition_z(
        profile=profile,
        candidate={m: values[m][candidate] for m in METRICS},
        nulls={
            family: {m: [values[m][n] for n in names] for m in METRICS}
            for family, names in (("shuffled", shuffled), ("random", randoms))
        },
        clusters=clusters,
        expected_members=None,  # the sizes are the verified ensemble's (checked before the look)
        n_boot=N_BOOT,
        seed_prefix=config.bootstrap_seed_prefix,
        ci_lower_bound_gt=config.ci_lower_bound_gt,
    )
    reason = None
    if result.status == "not_evaluable":
        reason = "; ".join(
            f"{c.name}: {c.reason}" for c in result.comparisons if c.status == "not_evaluable"
        )
    return ZOutcome(
        result.status,
        result,
        False,
        n_identical,
        len(live),
        reason,
        candidate_means,
        null_means,
        config.ci_lower_bound_gt,
    )
