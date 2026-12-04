"""``ja-select`` (D-5 train-fold selection) and ``ja-confirm`` (D-5 val confirmation, once).

Both measure RRF only: production recall, default filters, NMS and MMR, on the Japanese text
queries of a PINNED base Tier 1 version, on an index clone. ``ja-select`` scores the TRAIN fold
with candidates C0 (current), J1, J2, J3 and applies the eligibility and choice rule;
``ja-confirm`` scores the VAL fold ONCE with C0 and the chosen candidate and applies conditions
(a) to (c) with ``default_rng([3, profile_idx, metric_idx])``, ``B = 10,000``, cluster = seed
episode. The ledger entry of a confirmation is written BEFORE anything is scored.

**Pairing across configurations (report rule, RV-5 F2 finding 4).** C0 and a candidate recall
different pools, so a query's metric may be defined under one configuration only. The decision
statistic (the selection's mean deltas, the confirmation's bootstrap) is the paired delta over the
queries defined under BOTH, as recorded for the D-5 decision. Beside it every report carries, per
profile and metric, ``n_dropped`` split into ``n_base_only`` (defined under C0 only),
``n_candidate_only`` (defined under the candidate only) and ``n_neither``, and
``mean_zero_filled`` (an undefined value counted as 0.0, over every query), so the reader sees
what the paired statistic leaves out. These numbers are diagnostics; they decide nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import numpy as np

from robosearch.ltr._dev.fold import RankerValues, ranker_values, run_fold
from robosearch.ltr._dev.guards import DevInputError, Fold, check_fold
from robosearch.ltr._dev.ledger import DevLedger
from robosearch.ltr._dev.report import sha256_json, verify_report
from robosearch.ltr._dev.rules import (
    CANDIDATE_ORDER,
    METRICS,
    confirm_ja_candidate,
    select_ja_candidate,
)
from robosearch.ltr._dev.stacks import StackProvider
from robosearch.ltr._dev.stats import PairedDelta, cross_config_delta, paired_bootstrap
from robosearch.ltr._dev.variants import (
    ALL_VARIANTS,
    VARIANTS,
    profiles_config_for,
    router_config_for,
    variant_digest,
)
from robosearch.ltr._eval.bootstrap import METRIC_INDEX, BootstrapResult, profile_index
from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_qrels import Qrels
from robosearch.ltr._nulls.spec import N_BOOT
from robosearch.schemas import RankingProfile
from robosearch.search._orchestrator.config import ProfilesConfig
from robosearch.search._router.config import RouterConfig
from robosearch.search._router.embed_text import has_cjk

__all__ = ["CONFIRM_SEED_PREFIX", "ja_confirm", "ja_queries", "ja_select"]

_log = logging.getLogger(__name__)
CONFIRM_SEED_PREFIX: Final[int] = 3
_CI: Final[float] = 0.95
Progress = Callable[[int, int, str], None]
SELECT_SCHEMA: Final[str] = "robosearch-dev-ja-select-v1"
CONFIRM_SCHEMA: Final[str] = "robosearch-dev-ja-confirm-v1"


def ja_queries(
    qrels: Qrels, fold: str, *, limit_per_profile: int | None = None
) -> list[LabeledQuery]:
    """The Japanese text queries of ``fold``: text containing a CJK character (the router's CJK
    pattern, the domain the candidates act on), sorted by id; ``limit_per_profile`` keeps the
    first N of each profile (smoke runs)."""
    checked: Fold = check_fold(fold)
    found = sorted(
        (q for q in qrels.queries if q.split == checked and q.text and has_cjk(q.text)),
        key=lambda q: q.query_id,
    )
    if limit_per_profile is None:
        return found
    counts: dict[RankingProfile, int] = {}
    kept: list[LabeledQuery] = []
    for q in found:
        if counts.get(q.profile, 0) < limit_per_profile:
            counts[q.profile] = counts.get(q.profile, 0) + 1
            kept.append(q)
    return kept


def _hashes(ids: Sequence[str], router: RouterConfig, profiles: ProfilesConfig) -> dict[str, str]:
    return {
        vid: variant_digest(
            VARIANTS[vid],
            router_config_for(router, VARIANTS[vid]),
            profiles_config_for(profiles, VARIANTS[vid]),
        )
        for vid in ids
    }


def _rrf(vals: RankerValues) -> tuple[dict[str, float | None], dict[str, float | None]]:
    return vals.ndcg.get("rrf", {}), vals.mrr.get("rrf", {})


def _prefixed(progress: Progress | None, label: str) -> Progress | None:
    if progress is None:
        return None

    def wrapped(i: int, n: int, what: str) -> None:
        progress(i, n, f"{label} {what}")

    return wrapped


def _score(
    provider: StackProvider,
    vid: str,
    qrels: Qrels,
    queries: Sequence[LabeledQuery],
    fold: Fold,
    cfg: EvalConfig,
    progress: Progress | None,
) -> tuple[RankerValues, int]:
    stack = provider.stack_for(VARIANTS[vid])
    prog: Progress | None = _prefixed(progress, vid)
    run = run_fold(stack, qrels=qrels, queries=queries, fold=fold, cfg=cfg, progress=prog)
    return ranker_values(run, cfg), len(run.dropped)


def _profile_ids(queries: Sequence[LabeledQuery]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {p.value: [] for p in RankingProfile}
    for q in queries:
        out[q.profile.value].append(q.query_id)
    return {p: sorted(ids) for p, ids in out.items()}


def _mean(values: Mapping[str, float | None], ids: Sequence[str]) -> float | None:
    got = [v for q in ids if (v := values.get(q)) is not None]
    return sum(got) / len(got) if got else None


def _inputs(
    inputs: Mapping[str, Any],
    provider: StackProvider,
    queries: Sequence[LabeledQuery],
    variants: Sequence[str],
    router: RouterConfig,
    profiles: ProfilesConfig,
) -> dict[str, Any]:
    return {
        **dict(inputs),
        "index_manifest_sha256": provider.index_manifest_sha256,
        "candidates": _hashes(variants, router, profiles),
        "query_ids_sha256": sha256_json(sorted(q.query_id for q in queries)),
    }


# ------------------------------------------------------------------------------- ja-select
def ja_select(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    inputs: Mapping[str, Any],
    base_router: RouterConfig,
    base_profiles: ProfilesConfig,
    variants: Sequence[str] = ALL_VARIANTS,
    limit_per_profile: int | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Score the TRAIN fold with C0 and the candidates and apply the D-5 selection rule."""
    if "C0" not in variants:
        raise DevInputError("C0 (the current behaviour) is the comparator and must be scored")
    queries = ja_queries(qrels, "train", limit_per_profile=limit_per_profile)
    by_profile = _profile_ids(queries)
    values: dict[str, RankerValues] = {}
    dropped: dict[str, int] = {}
    for vid in variants:
        values[vid], dropped[vid] = _score(provider, vid, qrels, queries, "train", cfg, progress)
    metric_values = {vid: {"ndcg@10": _rrf(v)[0], "mrr": _rrf(v)[1]} for vid, v in values.items()}
    base = metric_values["C0"]
    absolute: dict[str, Any] = {
        vid: {p: {m: _mean(mv[m], ids) for m in METRICS} for p, ids in by_profile.items()}
        for vid, mv in metric_values.items()
    }
    deltas: dict[str, dict[str, dict[str, PairedDelta]]] = {}
    for vid in variants:
        if vid == "C0":
            continue
        deltas[vid] = {
            p: {m: cross_config_delta(metric_values[vid][m], base[m], ids) for m in METRICS}
            for p, ids in by_profile.items()
        }
    selection = select_ja_candidate(
        {
            vid: {p: {m: pd.mean for m, pd in per.items()} for p, per in by_p.items()}
            for vid, by_p in deltas.items()
        }
    )
    return {
        "schema": SELECT_SCHEMA,
        "fold": "train",
        "smoke": limit_per_profile is not None,
        "rankers": ["rrf"],
        "inputs": _inputs(inputs, provider, queries, variants, base_router, base_profiles),
        "n_queries": {p: len(ids) for p, ids in by_profile.items()},
        "dropped": dropped,
        "absolute": absolute,
        "deltas": {
            vid: {p: {m: pd.to_json() for m, pd in per.items()} for p, per in by_p.items()}
            for vid, by_p in deltas.items()
        },
        "selection": selection.to_json(),
    }


# ------------------------------------------------------------------------------ ja-confirm
def _check_selection(
    selection: Mapping[str, Any],
    inputs: Mapping[str, Any],
    provider: StackProvider,
) -> str:
    """The chosen candidate id of a usable selection report (else :class:`DevInputError`)."""
    if not verify_report(selection) or selection.get("kind") != "ja-select":
        raise DevInputError("the selection report is not an untampered ja-select report")
    body: Mapping[str, Any] = selection["body"]
    if body.get("fold") != "train":
        raise DevInputError("the selection report is not a train-fold selection")
    if body.get("smoke"):
        raise DevInputError("the selection report is a smoke run (--limit-per-profile)")
    chosen = body.get("selection", {}).get("chosen")
    if chosen is None:
        raise DevInputError("the selection report chose no candidate: there is nothing to confirm")
    if chosen not in CANDIDATE_ORDER:
        raise DevInputError(f"the selection report chose {chosen!r}, not one of {CANDIDATE_ORDER}")
    rec = body.get("inputs", {})
    for key in ("tier1_version", "index_name"):
        if rec.get(key) != inputs.get(key):
            raise DevInputError(f"the selection report was made with another {key}")
    if rec.get("index_manifest_sha256") != provider.index_manifest_sha256:
        raise DevInputError("the selection report was made on another index (manifest differs)")
    return str(chosen)


def ja_confirm(
    provider: StackProvider,
    *,
    qrels: Qrels,
    cfg: EvalConfig,
    inputs: Mapping[str, Any],
    selection: Mapping[str, Any],
    ledger: DevLedger,
    base_router: RouterConfig,
    base_profiles: ProfilesConfig,
    n_boot: int = N_BOOT,
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Score the VAL fold ONCE with C0 and the chosen candidate; conditions (a) to (c)."""
    chosen = _check_selection(selection, inputs, provider)
    queries = ja_queries(qrels, "val")
    if not queries:
        raise DevInputError("the val fold holds no Japanese text query")
    variants = ("C0", chosen)
    in_body = _inputs(inputs, provider, queries, variants, base_router, base_profiles)
    in_body["selection_report_digest"] = str(selection["digest"])
    ticket = ledger.begin("ja-confirm", in_body)  # BEFORE anything is scored
    try:
        by_profile = _profile_ids(queries)
        c0, _ = _score(provider, "C0", qrels, queries, "val", cfg, progress)
        cand, _ = _score(provider, chosen, qrels, queries, "val", cfg, progress)
        clusters = {q: m.cluster for q, m in {**c0.meta, **cand.meta}.items()}
        stats: dict[str, dict[str, BootstrapResult | None]] = {}
        out_stats: dict[str, Any] = {}
        for p, ids in by_profile.items():
            stats[p], out_stats[p] = {}, {}
            for metric in METRICS:
                pd = cross_config_delta(
                    cand.metric(metric).get("rrf", {}), c0.metric(metric).get("rrf", {}), ids
                )
                rng = np.random.default_rng(
                    [CONFIRM_SEED_PREFIX, profile_index(p), METRIC_INDEX[metric]]
                )
                res = paired_bootstrap(pd.delta, clusters, rng, n_boot, _CI)
                stats[p][metric] = res
                out_stats[p][metric] = {
                    **(res.to_json() if res is not None else {"mean": None, "ci95": None}),
                    "n_dropped": pd.n_dropped,
                    "n_base_only": pd.n_base_only,
                    "n_candidate_only": pd.n_candidate_only,
                    "n_neither": pd.n_neither,
                    "mean_zero_filled": pd.mean_zero_filled,
                }
        confirmation = confirm_ja_candidate(stats)
        body: dict[str, Any] = {
            "schema": CONFIRM_SCHEMA,
            "fold": "val",
            "candidate": chosen,
            "rankers": ["rrf"],
            "inputs": in_body,
            "settings": {"n_boot": n_boot, "ci": _CI, "seed_prefix": CONFIRM_SEED_PREFIX},
            "n_queries": {p: len(ids) for p, ids in by_profile.items()},
            "stats": out_stats,
            "confirmation": confirmation.to_json(),
            "verdict": "confirmed" if confirmation.confirmed else "no_fix",
        }
    except BaseException:
        ledger.finish(ticket, status="failed", digest=None)
        raise
    ledger.finish(ticket, status="ok", digest=sha256_json(body))
    return body
