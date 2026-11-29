"""Planted latency blocks that ARE evidence for a report, and ship configs bound to a report."""

from __future__ import annotations

import copy
import math
from typing import Any

from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.latency_gate import (
    DTW_PROFILE,
    FALLBACK_RERANKER_LABEL,
    MODEL_RERANKER_LABEL,
    expected_query_count,
)
from robosearch.ltr._eval.report import quality_digest
from robosearch.ltr._eval.verdict import RULE_REV1
from robosearch.ltr.ship import ShipConfig, load_ship_config, ship_config_sha256
from robosearch.schemas import RankingProfile

CFG = load_eval_config()
SHIP = load_ship_config()
ALL_PROFILES = tuple(p.value for p in RankingProfile)


def model_sha(profile: str) -> str:
    """The planted sha256 of the evaluated model of ``profile``."""
    return f"{ALL_PROFILES.index(profile):x}" * 64


def with_model_shas(report: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``report`` whose inputs record a model per profile (outside the digest)."""
    out = copy.deepcopy(report)
    models = out.setdefault("inputs", {}).setdefault("models", {})
    for name in ALL_PROFILES:
        models.setdefault(name, {})["sha256"] = model_sha(name)
    return out


def good_block(
    report: dict[str, Any], profile: str, *, rule: str = RULE_REV1, **over: Any
) -> dict[str, Any]:
    """A valid block that timed exactly what ``report`` evaluated; ``over`` replaces keys."""
    expected = expected_query_count(report, profile)
    assert expected is not None
    n = expected[0]
    passes = max(CFG.latency.min_passes, math.ceil(CFG.latency.min_samples / n))
    fallback = rule == RULE_REV1 and SHIP.is_fallback(profile)
    target = CFG.targets.latency_p95_ms[profile]
    block: dict[str, Any] = {
        "n_queries": n,
        "n_passes": passes,
        "n_samples": n * passes,
        "p95": 50.0,
        "status": "reported" if target is None else "met",
        "target_ms": target,
        "latency_valid": True,
        "load_avg_start": 1.0,
        "reranker": FALLBACK_RERANKER_LABEL if fallback else MODEL_RERANKER_LABEL,
        "served_model_sha256": None if fallback else model_sha(profile),
        "ship_config_sha256": ship_config_sha256(SHIP) if rule == RULE_REV1 else None,
        "limit_per_profile": None,
    }
    if profile == DTW_PROFILE:
        block |= {
            "dtw_target_ms": CFG.targets.dtw_p95_ms,
            "dtw_p95_ms": 100.0,
            "dtw_status": "met",
            "n_dtw_samples": 200,
        }
    return block | over


def with_good_latency(report: dict[str, Any], *, rule: str = RULE_REV1) -> dict[str, Any]:
    """``report`` with model shas and an evidential latency block per profile."""
    out = with_model_shas(report)
    out["latency"] = {name: good_block(out, name, rule=rule) for name in ALL_PROFILES}
    return out


def bound_ship(report: dict[str, Any], ship: ShipConfig = SHIP) -> ShipConfig:
    """``ship`` with its approvals bound to ``report`` as the evidence run."""
    raw = ship.model_dump(mode="json")
    raw["evidence_quality_digest"] = quality_digest(report["quality"], report["decisions"])
    return ShipConfig.model_validate(raw)
