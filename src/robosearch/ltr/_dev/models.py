"""Commands that score model candidates on the val fold: ``criteria``, ``augment-adopt``,
``breakdown`` (ADR-0019 D-6, D-9).

Every val evaluation appends its ledger entry BEFORE anything is scored and a ``finish`` entry
afterwards (``failed`` on any exception). The candidate scorers are injected
(:class:`CandidateScorers`); the CLI builds them from model directories (``dev_eval``), the tests
from planted scorers.

* **criteria** (D-9; anomaly): one pass over the val queries of the profile with the production
  configuration (C0): S1 on the base queries (kind != ``description``), S2 = condition Z (all four
  comparisons; the pure functions of ``_nulls``) on the same base queries against the shuffled
  members and the random family, S3 on the ``description`` queries; S4 is not checked here.
  Intervals as ADR-0009 D6 (``default_rng([0, 1, profile_idx, metric_idx])``, B = 10,000).
* **augment-adopt** (D-6): augmented against without-augmentation candidate on the val
  ``description`` queries, paired NDCG@10, ``default_rng([4, metric_idx])``; plus S1 of the
  augmented candidate.
* **breakdown**: per profile, language and kind means and deltas against RRF, on train (no ledger)
  or val (a counted evaluation).
* **null-pass-share** (report only, a counted val evaluation; negative-control risk disclosure):
  for a candidate's verified shuffled null ensemble, the share of its members whose OWN Tier 1
  deltas against RRF satisfy ``T1_strict`` (NDCG@10 and MRR: mean ``> 0`` and 95 % interval lower
  bound ``> 0``, the ADR-0009 D6 streams ``default_rng([seed_prefix, 1, profile_idx,
  metric_idx])`` that ``criteria`` uses for S1) on the same base val queries, with each member's
  two deltas. It decides nothing.

S2 mirrors the gate (``_promotion/nullz.compute_z``): a degenerate shuffled ensemble (more than
half of the members return exactly the RRF list on every base query) makes S2 ``not_evaluable``
whatever the comparisons say, and every family is checked against ITS configured size (a family
with another number of members is ``not_evaluable``), also when the two sizes differ.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np

from robosearch.ltr._dev.fold import FoldRun, Meta, RankerValues, ranker_values, run_fold
from robosearch.ltr._dev.guards import DevInputError, Fold, check_fold, check_profile
from robosearch.ltr._dev.ledger import DevLedger
from robosearch.ltr._dev.report import sha256_json
from robosearch.ltr._dev.rules import (
    METRICS,
    CriterionResult,
    decide_augmentation,
    evaluate_s1,
    evaluate_s3,
)
from robosearch.ltr._dev.stacks import StackProvider
from robosearch.ltr._dev.stats import breakdown_by, paired_bootstrap
from robosearch.ltr._dev.variants import VARIANTS
from robosearch.ltr._eval.bootstrap import METRIC_INDEX, BootstrapResult, deltas, make_rng
from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.runner import ScorerLike
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._nulls.random_family import random_score
from robosearch.ltr._nulls.spec import DEFAULT_SPEC, N_BOOT, NullSpec
from robosearch.ltr._nulls.zstat import (
    FAMILIES,
    ZComparison,
    ZResult,
    ensemble_is_degenerate,
    identical_to_rrf,
    z_compare,
)
from robosearch.schemas import CandidatePayload, RankingProfile
from robosearch.search.ranker import QueryContext

__all__ = [
    "ADOPT_SEED_PREFIX",
    "CandidateScorers",
    "RandomScorer",
    "augment_adopt",
    "breakdown",
    "criteria",
    "null_pass_share",
]

Progress = Callable[[int, int, str], None]
ADOPT_SEED_PREFIX: Final[int] = 4
DESCRIPTION: Final[str] = "description"
CRITERIA_SCHEMA: Final[str] = "robosearch-dev-criteria-v1"
ADOPT_SCHEMA: Final[str] = "robosearch-dev-augment-adopt-v1"
BREAKDOWN_SCHEMA: Final[str] = "robosearch-dev-breakdown-v1"
NULL_SHARE_SCHEMA: Final[str] = "robosearch-dev-null-pass-share-v1"


class RandomScorer:
    """Member of the random null family: ``random_score(seed, query_id, segment_id)`` (D-3)."""

    profile: RankingProfile | None = None

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def scores(self, ctx: QueryContext, candidates: Sequence[CandidatePayload]) -> dict[str, float]:
        return {
            c.segment_id: random_score(self.seed, ctx.query_id, c.segment_id) for c in candidates
        }

    def close(self) -> None:
        return None


@dataclass(frozen=True, eq=False)
class CandidateScorers:
    """A model candidate: full model, masked twin (optional), shuffled null members, identity."""

    model: ScorerLike
    masked: ScorerLike | None = None
    shuffled: Sequence[ScorerLike] = ()
    identity: Mapping[str, Any] = field(default_factory=lambda: {})


# ------------------------------------------------------------------------------------ helpers
def _val_queries(qrels: Qrels, profile: RankingProfile) -> list[LabeledQuery]:
    return sorted(
        (q for q in qrels.queries if q.split == "val" and q.profile is profile),
        key=lambda q: q.query_id,
    )


def _split(queries: Sequence[LabeledQuery]) -> tuple[list[str], list[str]]:
    base = sorted(q.query_id for q in queries if q.kind != DESCRIPTION)
    desc = sorted(q.query_id for q in queries if q.kind == DESCRIPTION)
    return base, desc


def _clusters(values: RankerValues) -> dict[str, str]:
    return {q: m.cluster for q, m in values.meta.items()}


def _vs_rrf(
    values: RankerValues,
    ranker: str,
    ids: Sequence[str],
    profile: RankingProfile,
    cfg: EvalConfig,
    n_boot: int,
) -> dict[str, BootstrapResult | None]:
    """Paired ``ranker`` minus RRF on ``ids`` per metric, ADR-0009 D6 streams."""
    out: dict[str, BootstrapResult | None] = {}
    clusters = _clusters(values)
    for metric in METRICS:
        per = values.metric(metric)
        delta = deltas(per.get(ranker, {}), per.get("rrf", {}), ids)
        rng = make_rng(cfg.bootstrap.seed_prefix, 1, profile, metric)
        out[metric] = paired_bootstrap(delta, clusters, rng, n_boot, cfg.bootstrap.ci)
    return out


def _stat_json(stats: Mapping[str, BootstrapResult | None]) -> dict[str, Any]:
    return {
        m: (r.to_json() if r is not None else {"mean": None, "ci95": None})
        for m, r in stats.items()
    }


def _tables(
    values: RankerValues, rankers: Sequence[str], ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Language and kind tables (report only): per group ``n`` and, per metric, the mean of every
    ranker and its delta against RRF."""
    out: dict[str, dict[str, Any]] = {}
    keys: tuple[tuple[str, Callable[[Meta], str | None]], ...] = (
        ("by_lang", lambda m: m.lang),
        ("by_kind", lambda m: m.kind),
    )
    for name, key in keys:
        groups: dict[str, str | None] = {q: key(values.meta[q]) for q in ids if q in values.meta}
        merged: dict[str, dict[str, Any]] = {}
        for metric in METRICS:
            per = {r: values.metric(metric).get(r, {}) for r in rankers}
            for group, row in breakdown_by(per, ids, groups, baseline="rrf").items():
                slot = merged.setdefault(group, {"n": row["n"]})
                slot[metric] = {"means": row["means"], "delta_vs_rrf": row["delta_vs_rrf"]}
        out[name] = merged
    return out


def _wrap(
    ledger: DevLedger,
    kind: str,
    details: Mapping[str, Any],
    build: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Write the ``start`` record, run ``build``, write ``finish`` (``failed`` on any error)."""
    ticket = ledger.begin(kind, details)  # BEFORE anything is scored
    try:
        body = build()
    except BaseException:
        ledger.finish(ticket, status="failed", digest=None)
        raise
    ledger.finish(ticket, status="ok", digest=sha256_json(body))
    return body


def _base_inputs(
    inputs: Mapping[str, Any],
    provider: StackProvider,
    queries: Sequence[LabeledQuery],
    identity: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        **dict(inputs),
        "index_manifest_sha256": provider.index_manifest_sha256,
        "query_ids_sha256": sha256_json(sorted(q.query_id for q in queries)),
        "candidate": dict(identity),
    }


def _score_val(
    provider: StackProvider,
    qrels: Qrels,
    queries: Sequence[LabeledQuery],
    cfg: EvalConfig,
    profile: RankingProfile,
    scorers: Mapping[str, ScorerLike],
    progress: Progress | None,
) -> tuple[FoldRun, RankerValues]:
    """The val scoring of ``criteria`` and ``null-pass-share``: one C0 search per query, every
    scorer displayed from the same captured pool."""
    run = run_fold(
        provider.stack_for(VARIANTS["C0"]),
        qrels=qrels,
        queries=queries,
        fold="val",
        cfg=cfg,
        scorers=scorers,
        scorer_profile=profile,
        progress=progress,
    )
    return run, ranker_values(run, cfg)


def _check_shuffled(cand: CandidateScorers, spec: NullSpec) -> None:
    if len(cand.shuffled) != spec.n_shuffled:
        raise DevInputError(
            f"the shuffled null ensemble must have exactly {spec.n_shuffled} members, "
            f"got {len(cand.shuffled)}"
        )


def _shuffled_names(n: int) -> list[str]:
    return [f"s-{k:03d}" for k in range(n)]


# ----------------------------------------------------------------------------------- criteria
def criteria(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    profile: RankingProfile,
    cand: CandidateScorers,
    inputs: Mapping[str, Any],
    ledger: DevLedger,
    null_spec: NullSpec = DEFAULT_SPEC,
    n_boot: int = N_BOOT,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """S1, S2 and S3 of D-9 for ``cand`` on the val fold (one counted val evaluation)."""
    check_profile(profile.value)
    _check_shuffled(cand, null_spec)
    queries = _val_queries(qrels, profile)
    base_ids, desc_ids = _split(queries)
    if not base_ids:
        raise DevInputError(f"the val fold holds no base query of {profile.value}")
    in_body = _base_inputs(inputs, provider, queries, cand.identity)

    def build() -> dict[str, Any]:
        scorers: dict[str, ScorerLike] = {"model": cand.model}
        if cand.masked is not None:
            scorers["masked"] = cand.masked
        shuffled_names = _shuffled_names(len(cand.shuffled))
        random_names = [f"r-{k:03d}" for k in range(null_spec.n_random)]
        scorers |= dict(zip(shuffled_names, cand.shuffled, strict=True))
        scorers |= {
            name: RandomScorer(seed)
            for name, seed in zip(random_names, null_spec.random_seeds, strict=True)
        }
        run, values = _score_val(provider, qrels, queries, cfg, profile, scorers, progress)
        s1_inputs = _vs_rrf(values, "model", base_ids, profile, cfg, n_boot)
        twin = _vs_rrf(values, "masked", base_ids, profile, cfg, n_boot) if cand.masked else None
        s1 = evaluate_s1(s1_inputs, twin)
        s3_inputs = _vs_rrf(values, "model", desc_ids, profile, cfg, n_boot) if desc_ids else {}
        s3 = evaluate_s3(s3_inputs)
        s2 = _s2(run, values, base_ids, profile, null_spec, shuffled_names, random_names, n_boot)
        all_ids = [*base_ids, *desc_ids]
        rankers = ["rrf", "model", *(["masked"] if cand.masked else [])]
        verdict = {"S1": s1.status, "S2": s2["status"], "S3": s3.status}
        return {
            "schema": CRITERIA_SCHEMA,
            "fold": "val",
            "profile": profile.value,
            "inputs": in_body,
            "settings": {
                "n_boot": n_boot,
                "ci": cfg.bootstrap.ci,
                "seed_prefix": cfg.bootstrap.seed_prefix,
                "z_seed_prefix": 2,
                "n_shuffled": null_spec.n_shuffled,
                "n_random": null_spec.n_random,
            },
            "n_queries": {"base": len(base_ids), "description": len(desc_ids)},
            "s1": {
                **s1.to_json(),
                "candidate": _stat_json(s1_inputs),
                "twin": None if twin is None else _stat_json(twin),
            },
            "s2": s2,
            "s3": {**s3.to_json(), "candidate": _stat_json(s3_inputs)},
            "s4": {"status": "not_checked_by_this_tool"},
            "breakdown": _tables(values, rankers, all_ids),
            "verdict": {**verdict, "all_met": all(v == "pass" for v in verdict.values())},
        }

    return _wrap(ledger, "criteria", in_body, build)


def _s2(
    run: FoldRun,
    values: RankerValues,
    base_ids: Sequence[str],
    profile: RankingProfile,
    spec: NullSpec,
    shuffled: Sequence[str],
    random: Sequence[str],
    n_boot: int,
) -> dict[str, Any]:
    def restrict(ranker: str, metric: str) -> dict[str, float | None]:
        per = values.metric(metric).get(ranker, {})
        return {q: per.get(q) for q in base_ids}

    candidate = {m: restrict("model", m) for m in METRICS}
    members = {"shuffled": (shuffled, spec.n_shuffled), "random": (random, spec.n_random)}
    clusters = {q: values.meta[q].cluster for q in base_ids if q in values.meta}
    # every family against ITS configured size (D-3: exactly n members per family), in the order
    # of evaluate_condition_z (family, then metric)
    comparisons: list[ZComparison] = [
        z_compare(
            candidate[metric],
            [restrict(r, metric) for r in members[family][0]],
            clusters,
            profile=profile,
            family=family,
            metric=metric,
            expected_members=members[family][1],
            n_boot=n_boot,
        )
        for family in FAMILIES
        for metric in METRICS
    ]
    statuses = {c.status for c in comparisons}
    combined = "not_evaluable" if "not_evaluable" in statuses else "pass"
    z = ZResult("fail" if "fail" in statuses else combined, tuple(comparisons))
    base_set = set(base_ids)
    rrf_lists = {
        r.query_id: r.lists["rrf"].ids
        for r in run.records
        if r.query_id in base_set and not r.empty_pool
    }
    flags = [
        identical_to_rrf(
            {
                r.query_id: r.lists[name].ids
                for r in run.records
                if r.query_id in base_set and not r.empty_pool and name in r.lists
            },
            rrf_lists,
        )
        for name in shuffled
    ]
    degenerate = bool(flags) and ensemble_is_degenerate(flags)
    # as the gate (nullz.compute_z): a degenerate ensemble is not_evaluable, never pass or fail
    status = "not_evaluable" if degenerate else z.status
    return {"status": status, "degenerate": degenerate, "z": z.to_json()}


# ---------------------------------------------------------------------------- null-pass-share
def _t1_strict(stats: Mapping[str, BootstrapResult | None]) -> bool:
    """ADR-0009 ``T1_strict``: both metrics mean ``> 0`` and interval lower bound ``> 0`` (an
    undefined statistic never satisfies it)."""
    return all((r := stats.get(m)) is not None and r.mean > 0.0 and r.ci_lo > 0.0 for m in METRICS)


def null_pass_share(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    profile: RankingProfile,
    cand: CandidateScorers,
    inputs: Mapping[str, Any],
    ledger: DevLedger,
    null_spec: NullSpec = DEFAULT_SPEC,
    n_boot: int = N_BOOT,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Share of the shuffled null members meeting ``T1_strict`` against RRF on the base val
    queries of ``criteria`` (one counted val evaluation; REPORT ONLY, it decides nothing).

    The scoring is ``criteria``'s (:func:`_score_val`, :func:`_vs_rrf`: the same queries, pools,
    display and bootstrap streams), so a member's deltas are what S1 would give that member as a
    candidate. The candidate's own deltas are carried as a reference.
    """
    check_profile(profile.value)
    _check_shuffled(cand, null_spec)
    queries = _val_queries(qrels, profile)
    base_ids, desc_ids = _split(queries)
    if not base_ids:
        raise DevInputError(f"the val fold holds no base query of {profile.value}")
    in_body = _base_inputs(inputs, provider, queries, cand.identity)

    def build() -> dict[str, Any]:
        names = _shuffled_names(len(cand.shuffled))
        scorers: dict[str, ScorerLike] = {"model": cand.model}
        scorers |= dict(zip(names, cand.shuffled, strict=True))
        _, values = _score_val(provider, qrels, queries, cfg, profile, scorers, progress)
        members: list[dict[str, Any]] = []
        for k, (name, seed) in enumerate(zip(names, null_spec.shuffled_seeds, strict=True)):
            stats = _vs_rrf(values, name, base_ids, profile, cfg, n_boot)
            members.append(
                {
                    "name": name,
                    "k": k,
                    "seed": seed,
                    "deltas": _stat_json(stats),
                    "t1_strict": _t1_strict(stats),
                }
            )
        reference = _vs_rrf(values, "model", base_ids, profile, cfg, n_boot)
        n_passing = sum(1 for m in members if m["t1_strict"])
        return {
            "schema": NULL_SHARE_SCHEMA,
            "kind": "null-pass-share",
            "fold": "val",
            "profile": profile.value,
            "decides": "nothing",
            "inputs": in_body,
            "settings": {
                "n_boot": n_boot,
                "ci": cfg.bootstrap.ci,
                "seed_prefix": cfg.bootstrap.seed_prefix,
                "rule": "T1_strict: NDCG@10 and MRR mean > 0 and interval lower bound > 0",
                "queries": "base val queries of the profile (kind != description), as criteria",
                "n_shuffled": null_spec.n_shuffled,
            },
            "n_queries": {"base": len(base_ids), "description": len(desc_ids)},
            "candidate": {"deltas": _stat_json(reference), "t1_strict": _t1_strict(reference)},
            "n_members": len(members),
            "n_passing": n_passing,
            "share": n_passing / len(members),
            "members": members,
        }

    return _wrap(ledger, "null-pass-share", in_body, build)


# ------------------------------------------------------------------------------ augment-adopt
def augment_adopt(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    profile: RankingProfile,
    aug_model: ScorerLike,
    aug_masked: ScorerLike | None,
    without_model: ScorerLike,
    inputs: Mapping[str, Any],
    ledger: DevLedger,
    identity: Mapping[str, Any] | None = None,
    n_boot: int = N_BOOT,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """D-6 adoption on the val fold (one counted val evaluation)."""
    check_profile(profile.value)
    queries = _val_queries(qrels, profile)
    base_ids, desc_ids = _split(queries)
    if not base_ids or not desc_ids:
        raise DevInputError(
            f"the val fold needs base and {DESCRIPTION} queries of {profile.value} "
            f"(got {len(base_ids)} and {len(desc_ids)}); is the Tier 1 version an augmented one?"
        )
    in_body = _base_inputs(inputs, provider, queries, identity or {})

    def build() -> dict[str, Any]:
        scorers: dict[str, ScorerLike] = {"model": aug_model, "without": without_model}
        if aug_masked is not None:
            scorers["masked"] = aug_masked
        run = run_fold(
            provider.stack_for(VARIANTS["C0"]),
            qrels=qrels,
            queries=queries,
            fold="val",
            cfg=cfg,
            scorers=scorers,
            scorer_profile=profile,
            progress=progress,
        )
        values = ranker_values(run, cfg)
        clusters = _clusters(values)
        desc: dict[str, BootstrapResult | None] = {}
        for metric in METRICS:
            per = values.metric(metric)
            delta = deltas(per.get("model", {}), per.get("without", {}), desc_ids)
            rng = np.random.default_rng([ADOPT_SEED_PREFIX, METRIC_INDEX[metric]])
            desc[metric] = paired_bootstrap(delta, clusters, rng, n_boot, cfg.bootstrap.ci)
        s1_inputs = _vs_rrf(values, "model", base_ids, profile, cfg, n_boot)
        twin = _vs_rrf(values, "masked", base_ids, profile, cfg, n_boot) if aug_masked else None
        s1: CriterionResult = evaluate_s1(s1_inputs, twin)
        adoption = decide_augmentation(desc["ndcg@10"], s1)
        return {
            "schema": ADOPT_SCHEMA,
            "fold": "val",
            "profile": profile.value,
            "inputs": in_body,
            "settings": {
                "n_boot": n_boot,
                "ci": cfg.bootstrap.ci,
                "seed_prefix_description": ADOPT_SEED_PREFIX,
                "seed_prefix": cfg.bootstrap.seed_prefix,
            },
            "n_queries": {"base": len(base_ids), "description": len(desc_ids)},
            "description": _stat_json(desc),
            "s1": {
                **s1.to_json(),
                "candidate": _stat_json(s1_inputs),
                "twin": None if twin is None else _stat_json(twin),
            },
            "adoption": adoption.to_json(),
            "verdict": "adopt" if adoption.adopted else "no_augmentation",
        }

    return _wrap(ledger, "augment-adopt", in_body, build)


# -------------------------------------------------------------------------------- breakdown
def breakdown(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    fold: str,
    candidate: ScorerLike | None,
    candidate_profile: RankingProfile | None,
    inputs: Mapping[str, Any],
    ledger: DevLedger | None,
    limit_per_profile: int | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Per profile, language and kind means (RRF and an optional candidate) on ``fold``.

    ``train`` writes no ledger entry; ``val`` is a counted evaluation and refuses a limit.
    """
    checked: Fold = check_fold(fold)
    if checked == "val":
        if limit_per_profile is not None:
            raise DevInputError("a val breakdown takes no per-profile limit (smoke runs are train)")
        if ledger is None:
            raise DevInputError("a val breakdown needs the dev ledger")
    queries = sorted((q for q in qrels.queries if q.split == checked), key=lambda q: q.query_id)
    if limit_per_profile is not None:
        seen: dict[RankingProfile, int] = {}
        kept: list[LabeledQuery] = []
        for q in queries:
            if seen.get(q.profile, 0) < limit_per_profile:
                seen[q.profile] = seen.get(q.profile, 0) + 1
                kept.append(q)
        queries = kept
    in_body = _base_inputs(inputs, provider, queries, {})

    def build() -> dict[str, Any]:
        scorers = {"model": candidate} if candidate is not None else {}
        run = run_fold(
            provider.stack_for(VARIANTS["C0"]),
            qrels=qrels,
            queries=queries,
            fold=checked,
            cfg=cfg,
            scorers=scorers,
            scorer_profile=candidate_profile,
            progress=progress,
        )
        values = ranker_values(run, cfg)
        rankers = ["rrf", *(["model"] if candidate is not None else [])]
        by_profile: dict[str, Any] = {}
        for p in RankingProfile:
            ids = sorted(q.query_id for q in queries if q.profile is p)
            by_profile[p.value] = {"n_queries": len(ids), **_tables(values, rankers, ids)}
        return {
            "schema": BREAKDOWN_SCHEMA,
            "fold": checked,
            "smoke": limit_per_profile is not None,
            "inputs": in_body,
            "rankers": rankers,
            "by_profile": by_profile,
        }

    if checked == "val":
        assert ledger is not None
        return _wrap(ledger, "breakdown", in_body, build)
    return build()
