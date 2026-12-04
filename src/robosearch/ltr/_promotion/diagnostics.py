"""The report-only ``diagnostics`` block of a gate report (ADR-0019 D-4).

Everything here is a description of what the rankers did, to be read by a human after the fact.
It is written into the report OUTSIDE ``quality_digest`` (``report.DIGEST_KEYS`` does not name it),
no decision, selection rule or stop criterion reads it, and a failure to compute it (which must
never break a gate run) is recorded as ``{"error": ...}`` instead of raised.

Contents:

* ``tier1.by_language`` / ``tier1.by_kind``: per ranker, the mean of ``metric(ranker) -
  metric(rrf)`` over the Tier 1 queries of the group (languages ``en`` and ``ja``; query kinds
  ``event``, ``waveform``, ``event_waveform`` and ``description``, others as found), plus the two
  null families as the mean over their members and ``rrf`` against the random family
  (``rrf_minus_random``) per language;
* ``tier1.null_distribution``: per family and metric the minimum, median, maximum of the null
  members' means and the share of members at or above the candidate;
* ``tier1.top_score_tied_share``: per ranker the share of Tier 1 queries whose displayed list
  starts with two equal scores;
* ``models``: tree count, used features and the share of the total split gain that the
  render-status-dependent features (video cosines and ``has_video_emb``, which are 0 for
  unrendered segments) carry;
* ``tier2``: per ranker the number of queries on which it is better / equal / worse than RRF, and
  the deltas split by whether the routed plan has an event query (``plan:event_query`` note).
  Only judged pairs exist on Tier 2 (the null rankers are not judged and take no part in it).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Final

import numpy as np

from robosearch.ltr._eval.config import EvalConfig
from robosearch.ltr._eval.runner import EVENT_QUERY_NOTE
from robosearch.ltr._eval.scoring import QueryRecord, score_tier1_query, score_tier2_record
from robosearch.ltr._promotion.nullz import (
    NULL_RANDOM_PREFIX,
    NULL_SHUFFLED_PREFIX,
    ZOutcome,
    is_null_name,
)
from robosearch.ltr.trainer import TrainedModel

__all__ = [
    "DIAGNOSTICS_SCHEMA",
    "KINDS",
    "LANGUAGES",
    "RENDER_STATUS_FEATURES",
    "build_diagnostics",
    "safe_diagnostics",
]

DIAGNOSTICS_SCHEMA: Final[str] = "robosearch-gate-diagnostics-v1"
LANGUAGES: Final[tuple[str, ...]] = ("en", "ja")
KINDS: Final[tuple[str, ...]] = ("event", "waveform", "event_waveform", "description")
RENDER_STATUS_FEATURES: Final[tuple[str, ...]] = (
    "has_video_emb",
    "cos_text_video_wrist",
    "cos_text_video_third",
    "cos_video_video_wrist",
)
_METRICS: Final[tuple[str, ...]] = ("ndcg@10", "mrr")
_BASELINES: Final[frozenset[str]] = frozenset({"rrf", "rrf_nms_only"})

Value = float | None
PerQuery = dict[str, dict[str, dict[str, Value]]]  # metric -> ranker -> query id -> value


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def _deltas(per: Mapping[str, Value], base: Mapping[str, Value], ids: Sequence[str]) -> list[float]:
    out: list[float] = []
    for q in ids:
        a, b = per.get(q), base.get(q)
        if a is not None and b is not None and math.isfinite(a) and math.isfinite(b):
            out.append(float(a) - float(b))
    return out


def _tier1_values(records: Sequence[QueryRecord], cfg: EvalConfig) -> PerQuery:
    values: PerQuery = {m: {} for m in _METRICS}
    for record in records:
        if record.tier != 1 or record.empty_pool:
            continue
        scored = score_tier1_query(record, cfg)
        for name in record.lists:
            values["ndcg@10"].setdefault(name, {})[record.query_id] = scored.ndcg.get(name)
            values["mrr"].setdefault(name, {})[record.query_id] = scored.mrr.get(name)
    return values


def _family(values: PerQuery, metric: str, prefix: str) -> list[dict[str, Value]]:
    return [v for name, v in sorted(values[metric].items()) if name.startswith(prefix)]


def _group_block(
    ids: Sequence[str],
    values: PerQuery,
    rankers: Sequence[str],
) -> dict[str, Any]:
    """Per ranker and metric: ``{"n", "mean_delta_vs_rrf"}`` over the queries ``ids``."""
    rrf = {m: values[m].get("rrf", {}) for m in _METRICS}
    out: dict[str, Any] = {"n_queries": len(ids), "rankers": {}}
    for name in rankers:
        entry: dict[str, Any] = {}
        for m in _METRICS:
            d = _deltas(values[m].get(name, {}), rrf[m], ids)
            entry[m] = {"n": len(d), "mean_delta_vs_rrf": _mean(d)}
        out["rankers"][name] = entry
    for family, prefix in (
        ("null_shuffled", NULL_SHUFFLED_PREFIX),
        ("null_random", NULL_RANDOM_PREFIX),
    ):
        members = {m: _family(values, m, prefix) for m in _METRICS}
        if not members["ndcg@10"]:
            continue
        fam: dict[str, Any] = {}
        for m in _METRICS:
            per_member = [_mean(_deltas(v, rrf[m], ids)) for v in members[m]]
            defined = [x for x in per_member if x is not None]
            fam[m] = {"n_members": len(per_member), "mean_delta_vs_rrf": _mean(defined)}
        out["rankers"][family] = fam
    random_members = {m: _family(values, m, NULL_RANDOM_PREFIX) for m in _METRICS}
    if random_members["ndcg@10"]:
        gap: dict[str, Any] = {}
        for m in _METRICS:
            rows: list[float] = []
            for q in ids:
                base = rrf[m].get(q)
                got = [v.get(q) for v in random_members[m]]
                if base is None or any(x is None for x in got):
                    continue
                rows.append(
                    float(base) - math.fsum(float(x) for x in got if x is not None) / len(got)
                )
            gap[m] = {"n": len(rows), "mean": _mean(rows)}
        out["rrf_minus_random"] = gap
    return out


def _null_distribution(z: ZOutcome | None) -> dict[str, Any] | None:
    if z is None:
        return None
    out: dict[str, Any] = {}
    for family, by_metric in z.null_means.items():
        entry: dict[str, Any] = {}
        for metric, means in by_metric.items():
            clean = [float(x) for x in means if x is not None]
            cand = z.candidate_means.get(metric)
            entry[metric] = (
                {"n_members": len(means), "min": None, "median": None, "max": None,
                 "share_at_or_above_candidate": None}
                if not clean
                else {
                    "n_members": len(means),
                    "min": min(clean),
                    "median": float(np.median(clean)),
                    "max": max(clean),
                    "share_at_or_above_candidate": None
                    if cand is None
                    else sum(x >= cand for x in clean) / len(clean),
                }
            )  # fmt: skip
        out[family] = entry
    return out


def _tied_share(
    records: Sequence[QueryRecord], rankers: Sequence[str], tier: int
) -> dict[str, Any]:
    live = [r for r in records if r.tier == tier and not r.empty_pool]
    out: dict[str, Any] = {}
    for name in rankers:
        have = [r.lists[name] for r in live if name in r.lists and len(r.lists[name].scores) >= 2]
        out[name] = (
            {"n_queries": len(have), "share": None}
            if not have
            else {
                "n_queries": len(have),
                "share": sum(1 for lst in have if float(lst.scores[0]) == float(lst.scores[1]))
                / len(have),
            }
        )
    return out


def _model_block(model: TrainedModel) -> dict[str, Any]:
    gain = model.feature_importance()
    total = math.fsum(gain.values())
    render = [f for f in RENDER_STATUS_FEATURES if f in gain]
    return {
        "n_trees": int(model.booster.num_trees()),  # pyright: ignore[reportUnknownMemberType]
        "used_features": list(model.used_features),
        "render_status_features_used": render,
        "render_status_gain_share": None
        if total <= 0.0
        else math.fsum(gain[f] for f in render) / total,
    }


def _tier2(
    records: Sequence[QueryRecord], rankers: Sequence[str], cfg: EvalConfig
) -> dict[str, Any]:
    live = [r for r in records if r.tier == 2 and not r.empty_pool]
    scored = {r.query_id: score_tier2_record(r, cfg) for r in live}
    event = {r.query_id: EVENT_QUERY_NOTE in r.notes for r in live}
    out: dict[str, Any] = {"n_queries": len(live), "rankers": {}}

    def pick(name: str, metric: str) -> dict[str, Value]:
        got: dict[str, Value] = {}
        for q, by in scored.items():
            if name in by:
                s = by[name]
                got[q] = s.ndcg if metric == "ndcg@10" else s.mrr
        return got

    for name in rankers:
        entry: dict[str, Any] = {}
        for m in _METRICS:
            mine, base = pick(name, m), pick("rrf", m)
            d = _deltas(mine, base, sorted(scored))
            entry[m] = {
                "better": sum(x > 0 for x in d),
                "equal": sum(x == 0 for x in d),
                "worse": sum(x < 0 for x in d),
                "n": len(d),
                "mean_delta_vs_rrf": _mean(d),
            }
            for label, flag in (("with_event_query", True), ("without_event_query", False)):
                ids = sorted(q for q in scored if event[q] is flag)
                dd = _deltas(mine, base, ids)
                entry[m][label] = {"n": len(dd), "mean_delta_vs_rrf": _mean(dd)}
        out["rankers"][name] = entry
    out["queries_with_event_query"] = sum(event.values())
    return out


def build_diagnostics(
    *,
    all_records: Sequence[QueryRecord],
    records: Sequence[QueryRecord],
    models: Mapping[str, TrainedModel],
    z: ZOutcome | None,
    cfg: EvalConfig,
) -> dict[str, Any]:
    """The diagnostics block.

    ``all_records`` still hold the null lists (Tier 1 only is read from them); ``records`` are the
    gate's own (null lists removed, Tier 2 grades attached); ``models`` the ranker name -> model of
    the run (null models excluded by the caller).
    """
    rankers = sorted(
        {n for r in records for n in r.lists if n not in _BASELINES and not is_null_name(n)}
    )
    t1 = [r for r in all_records if r.tier == 1 and not r.empty_pool]
    values = _tier1_values(all_records, cfg)
    all_ids = sorted(r.query_id for r in t1)

    def ids_where(pred: Callable[[QueryRecord], bool]) -> list[str]:
        return sorted(r.query_id for r in t1 if pred(r))

    kinds = [*KINDS, *sorted({r.kind for r in t1 if r.kind and r.kind not in KINDS})]
    return {
        "schema": DIAGNOSTICS_SCHEMA,
        "report_only": True,
        "tier1": {
            "overall": _group_block(all_ids, values, rankers),
            "by_language": {
                lang: _group_block(ids_where(lambda r, lang=lang: r.lang == lang), values, rankers)
                for lang in LANGUAGES
            },
            "by_kind": {
                kind: _group_block(ids_where(lambda r, kind=kind: r.kind == kind), values, rankers)
                for kind in kinds
            },
            "null_distribution": _null_distribution(z),
            "top_score_tied_share": _tied_share([*all_records], ["rrf", *rankers], 1),
        },
        "models": {name: _model_block(model) for name, model in sorted(models.items())},
        "tier2": _tier2(records, rankers, cfg),
    }


def safe_diagnostics(**kwargs: Any) -> dict[str, Any]:
    """:func:`build_diagnostics`, but a failure is recorded instead of raised (the block is
    report-only: it must never break or alter a gate run)."""
    try:
        return build_diagnostics(**kwargs)
    except Exception as exc:
        return {"schema": DIAGNOSTICS_SCHEMA, "report_only": True, "error": type(exc).__name__}
