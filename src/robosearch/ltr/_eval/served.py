"""The absolute targets (ADR-0009 D4) on the list that is SERVED (ADR-0012 D-3, D-7.6).

A shipped profile serves its model, so its targets are measured on the model list (``ranker:
"model"``). An ``rrf_fallback`` profile serves the RRF order: its targets are measured on the RRF
list (``ranker: "rrf"``), and the model value stays next to it as ``model_value`` (a reference,
never the evidence). Everything here is a RE-PRESENTATION of numbers the harness already holds in
``report.json`` (the RRF value of every target is stored, as are the oracle values and the baseline
corruption counts): no list is scored again and the test fold is not touched.

:func:`rebase_targets` is idempotent (entries that already carry ``ranker`` are returned as they
are), so it serves both a new run (``quality.build_profile_quality``) and a stored report
(``eval verdict``).
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Final, cast

__all__ = ["rebase_targets", "served_targets_for_report"]

_HIGHER_IS_BETTER: Final[frozenset[str]] = frozenset({"ndcg@10", "recall_episode@50", "mrr"})
_NOTE_DIVERSITY: Final[str] = (
    "the diversity gain of the served RRF list against rrf_nms_only has no stored bootstrap CI; "
    "not evaluable without a new scoring pass"
)


def _as_map(obj: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", obj) if isinstance(obj, Mapping) else {}


def _met(value: float, threshold: float, name: str) -> bool:
    return value >= threshold if name in _HIGHER_IS_BETTER else value <= threshold


def _rrf_entry(name: str, entry: Mapping[str, Any], quality: Mapping[str, Any]) -> dict[str, Any]:
    """One target re-evaluated on the RRF list (the model fields are kept as ``model_*``)."""
    out: dict[str, Any] = {
        k: v
        for k, v in entry.items()
        if k not in ("value", "status", "rrf_value", "masked_value", "tier2_value", "ci95")
    }
    out["model_value"] = entry.get("value")
    out["model_status"] = entry.get("status")
    out["ranker"] = "rrf"
    out["model_masked_value"] = entry.get("masked_value")
    if "tier2_value" in entry:
        out["model_tier2_value"] = entry["tier2_value"]
    if "ci95" in entry:
        out["model_ci95"] = entry["ci95"]
    threshold = float(entry["threshold"])

    if name == "diversity_gain":
        out.update(value=None, rrf_value=None, status="not_evaluable", note=_NOTE_DIVERSITY)
        return out
    if name == "corrupted_rate":
        corr = _as_map(quality.get("corrupted"))
        t1, t2 = _as_map(corr.get("tier1")), _as_map(corr.get("tier2"))
        c1, c2 = t1.get("baseline_count"), t2.get("baseline_count")
        value = t1.get("baseline_rate")
        out.update(
            value=value,
            rrf_value=value,
            tier2_value=t2.get("baseline_rate"),
            count_tier1=c1,
            count_tier2=c2,
            status=(
                "not_evaluable"
                if value is None or c1 is None or c2 is None
                else ("met" if c1 == 0 and c2 == 0 else "not_met")
            ),
        )
        return out

    raw = entry.get("rrf_value")
    value_ = None if raw is None else float(raw)
    out["value"] = value_
    out["rrf_value"] = value_
    if name == "ndcg@10":
        out["tier2_value"] = _as_map(_as_map(quality.get("tier2")).get("rrf")).get("ndcg@10")
    if value_ is None:
        out["status"] = "not_evaluable"
        return out
    # a target no ranker can reach stays "unattainable_on_corpus" (ranker-independent oracle)
    oracle = entry.get("oracle_value", entry.get("pe_oracle"))
    unattainable = oracle is not None and not _met(float(oracle), threshold, name)
    if name in ("recall_episode@50", "param_error") and unattainable:
        out["status"] = "unattainable_on_corpus"
    else:
        out["status"] = "met" if _met(value_, threshold, name) else "not_met"
    return out


def rebase_targets(
    targets: Mapping[str, Any], quality: Mapping[str, Any], *, fallback: bool
) -> dict[str, Any]:
    """The targets of one profile on the list it serves (see the module docstring).

    ``targets`` is ``quality[<profile>]["targets"]``, ``quality`` the whole profile block (read for
    the Tier 2 RRF value and the baseline corruption counts). Entries that already carry a
    ``ranker`` key are kept unchanged.
    """
    out: dict[str, Any] = {}
    for name, raw in targets.items():
        entry = cast("Mapping[str, Any]", raw)
        if "ranker" in entry:
            out[name] = copy.deepcopy(dict(entry))
        elif fallback:
            out[name] = _rrf_entry(name, entry, quality)
        else:
            out[name] = {**copy.deepcopy(dict(entry)), "ranker": "model"}
    return out


def served_targets_for_report(
    report: Mapping[str, Any], fallback_profiles: frozenset[str]
) -> dict[str, dict[str, Any]]:
    """``{profile: targets}`` of a stored report on the list each profile serves."""
    quality = _as_map(report.get("quality"))
    return {
        name: rebase_targets(
            _as_map(_as_map(block).get("targets")),
            _as_map(block),
            fallback=name in fallback_profiles,
        )
        for name, block in quality.items()
    }
