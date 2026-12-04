"""What makes a latency block EVIDENCE for a report (ADR-0009 D3, ADR-0012 D-4 and D-7.7).

Pure functions shared by the producer (``latency_run``: may this run be attached to a report?) and
the consumer (``gate``: may this block close a G3 latency item?), so the two cannot disagree. A
block's own ``latency_valid`` / ``status`` / ``dtw_status`` are never trusted alone:

* **provenance**: it timed the whole query set of the report (``n_queries`` = Tier 1 + Tier 2
  queries of the profile minus the Tier 1 ``plan_error`` drops; ``n_passes`` full passes, at least
  the protocol minimum; no ``--limit-per-profile``), on the path the profile serves (reranker label
  and served model sha256: the report's model for a served profile, no model for an
  ``rrf_fallback`` one; ship config sha256 under rev1), against the committed budgets;
* **validity** (:func:`validity_problems`, dispatching on the block's ``validity_rule``, ADR-0020
  item 7): a block without ``validity_rule`` is an ``adr-0009-load`` block and needs
  ``latency_valid`` and a finite ``load_avg_start`` within the committed limit, exactly as before;
  an ``adr-0020-v1`` block needs ``latency_valid`` AND its stored preconditions re-checked against
  the committed values (own heavy lock, no excluded process seen, pre-window host CPU mean, sample
  count and covered wall time, ``settled``), and the window settings it was measured with
  (:func:`host_cpu_settings`, stamped into ``host_cpu``) must EQUAL the committed ones; a rule
  outside the committed ``accepted_validity_rules`` is invalid;
* **consistency**: ``met`` / ``not_met`` agrees with the stored p95 and the committed budget.

Missing keys are problems (a block that does not say what it measured is not evidence).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Final, cast

from robosearch.ltr._eval.config import EvalConfig, HostCpuConfig
from robosearch.ltr._eval.report import ReportSchemaError, validate_report
from robosearch.ltr._eval.verdict import RULE_REV1
from robosearch.ltr.ship import ShipConfig, ship_config_sha256
from robosearch.schemas import RankingProfile

__all__ = [
    "DTW_PROFILE",
    "FALLBACK_RERANKER_LABEL",
    "GATED_LATENCY_PROFILES",
    "MODEL_RERANKER_LABEL",
    "NO_MODEL_RERANKER_LABEL",
    "VALIDITY_LEGACY",
    "VALIDITY_V1",
    "attach_problems",
    "block_validity_rule",
    "dtw_consistency_problems",
    "expected_query_count",
    "host_cpu_settings",
    "latency_consistency_problems",
    "provenance_problems",
    "reranker_label",
    "validity_problems",
]

GATED_LATENCY_PROFILES: Final[tuple[str, ...]] = (
    "scene_discovery",
    "sensor_anomaly_debug",
    "sim_config_match",
)
"""The profiles with a p95 target (``training_data_mining`` is timed and only reported)."""
DTW_PROFILE: Final[str] = "sensor_anomaly_debug"
MODEL_RERANKER_LABEL: Final[str] = "ltr (model)"
FALLBACK_RERANKER_LABEL: Final[str] = "rrf (fallback: not served)"
NO_MODEL_RERANKER_LABEL: Final[str] = "ltr (rrf mode: no model)"
VALIDITY_LEGACY: Final[str] = "adr-0009-load"
"""ADR-0009 D3: the 1-minute load average at the start ``<= max_load_avg_start``."""
VALIDITY_V1: Final[str] = "adr-0020-v1"
"""ADR-0020 option B: own heavy lock, no excluded process, quiet host CPU before each profile."""


def reranker_label(profile: RankingProfile, has_model: bool, fallback: frozenset[str]) -> str:
    """The ``reranker`` field of a latency block."""
    if profile.value in fallback:
        return FALLBACK_RERANKER_LABEL
    return MODEL_RERANKER_LABEL if has_model else NO_MODEL_RERANKER_LABEL


def _as_map(obj: object) -> Mapping[str, Any]:
    return cast("Mapping[str, Any]", obj) if isinstance(obj, Mapping) else {}


def _count(obj: object) -> int | None:
    return obj if isinstance(obj, int) and not isinstance(obj, bool) and obj >= 0 else None


def _number(obj: object) -> float | None:
    """A finite, non-negative number (``None`` for anything else, booleans included)."""
    if not isinstance(obj, int | float) or isinstance(obj, bool):
        return None
    value = float(obj)
    return value if math.isfinite(value) and value >= 0.0 else None


def expected_query_count(report: Mapping[str, Any], profile: str) -> tuple[int, str] | None:
    """``(queries the latency set of profile must hold, how that number arises)``.

    Tier 1 test queries plus Tier 2 queries of the quality run, minus its recorded Tier 1
    ``plan_error`` drops (the only queries the latency run cannot time; empty pools and undefined
    metrics are timed like any other query). ``None`` when the report does not record the counts.
    """
    quality = _as_map(_as_map(report.get("quality")).get(profile))
    n = _as_map(quality.get("n"))
    tier1, tier2 = _count(n.get("tier1_test")), _count(n.get("tier2"))
    dropped = quality.get("dropped_queries")
    if tier1 is None or tier2 is None or not isinstance(dropped, list):
        return None
    plan_errors = 0
    for item in cast("list[object]", dropped):
        entry = _as_map(item)
        if entry.get("tier") == 1 and str(entry.get("reason", "")).startswith("plan_error"):
            plan_errors += 1
    how = f"Tier 1 {tier1} + Tier 2 {tier2} - {plan_errors} plan errors"
    return tier1 + tier2 - plan_errors, how


def provenance_problems(
    report: Mapping[str, Any],
    profile: str,
    block: Mapping[str, Any],
    *,
    rule: str,
    ship: ShipConfig | None,
    cfg: EvalConfig,
) -> list[str]:
    """Why ``block`` is not a measurement of what ``report`` evaluated (empty list: it is).

    ``cfg`` and ``ship`` are the COMMITTED configs; ``ship`` is required under the rev1 rule.
    """
    problems: list[str] = []
    expected = expected_query_count(report, profile)
    n_queries = _count(block.get("n_queries"))
    if expected is None:
        problems.append("the report records no query counts to compare n_queries with")
    elif n_queries != expected[0]:
        problems.append(
            f"n_queries is {block.get('n_queries')!r} but the report has {expected[0]} "
            f"latency queries ({expected[1]})"
        )
    lat = cfg.latency
    passes, samples = _count(block.get("n_passes")), _count(block.get("n_samples"))
    if (
        n_queries is None
        or passes is None
        or samples is None
        or passes < lat.min_passes
        or samples != n_queries * passes
        or samples < lat.min_samples
    ):
        problems.append(
            f"n_samples {block.get('n_samples')!r} / n_passes {block.get('n_passes')!r} are not "
            f">= {lat.min_passes} full passes with >= {lat.min_samples} samples"
        )
    if block.get("limit_per_profile") is not None:
        problems.append(
            f"it is a limited run (limit_per_profile {block.get('limit_per_profile')!r})"
        )

    fallback = False
    if rule == RULE_REV1:
        if ship is None:
            return [*problems, "the rev1 rule needs the ship config"]
        fallback = ship.is_fallback(profile)
        if block.get("ship_config_sha256") != ship_config_sha256(ship):
            problems.append("ship_config_sha256 is not that of the committed ship config")
    label = FALLBACK_RERANKER_LABEL if fallback else MODEL_RERANKER_LABEL
    if block.get("reranker") != label:
        problems.append(f"reranker is {block.get('reranker')!r}, expected {label!r}")
    served = block.get("served_model_sha256")
    if "served_model_sha256" not in block:
        problems.append("served_model_sha256 is not recorded")
    elif fallback:
        if served is not None:
            problems.append("an rrf_fallback profile was timed with a served model")
    else:
        models = _as_map(_as_map(report.get("inputs")).get("models"))
        evaluated = _as_map(models.get(profile)).get("sha256")
        if not isinstance(evaluated, str) or not evaluated:
            problems.append("the report records no model sha256 for this served profile")
        elif served != evaluated:
            problems.append("served_model_sha256 is not the model the report evaluated")

    target = cfg.targets.latency_p95_ms.get(profile)
    if "target_ms" not in block or block.get("target_ms") != target:
        problems.append(
            f"target_ms is {block.get('target_ms')!r}, the committed target is {target!r}"
        )
    if profile == DTW_PROFILE and block.get("dtw_target_ms") != cfg.targets.dtw_p95_ms:
        problems.append(
            f"dtw_target_ms is {block.get('dtw_target_ms')!r}, the committed budget is "
            f"{cfg.targets.dtw_p95_ms!r}"
        )
    return problems


def block_validity_rule(block: Mapping[str, Any]) -> object:
    """The validity rule ``block`` was stamped under (no ``validity_rule``: ``adr-0009-load``)."""
    return block.get("validity_rule", VALIDITY_LEGACY)


def validity_problems(
    block: Mapping[str, Any], cfg: EvalConfig, *, force_rule: str | None = None
) -> list[str]:
    """Why ``block`` is not a valid measurement (empty list: it is valid).

    Judged under ``force_rule`` when given (``ROBOSEARCH_G3_LATENCY_VALIDITY``), else under the
    block's own rule (:func:`block_validity_rule`). The rule must be one the committed ``cfg``
    accepts (``latency.accepted_validity_rules``); an unknown or unaccepted rule is invalid. The
    stored ``latency_valid`` is required under every rule but never trusted alone. The producer
    computes ``latency_valid`` with this function too (``latency.stamp_validity``).
    """
    rule = force_rule if force_rule is not None else block_validity_rule(block)
    accepted: tuple[str, ...] = tuple(cfg.latency.accepted_validity_rules)
    if not isinstance(rule, str) or rule not in accepted:
        return [f"validity rule {rule!r} is not an accepted rule (accepted: {list(accepted)})"]
    problems: list[str] = []
    if block.get("latency_valid") is not True:
        problems.append("latency_valid is not true")
    if rule == VALIDITY_LEGACY:
        return problems + _load_problems(block, cfg)
    if rule == VALIDITY_V1:
        return problems + _host_cpu_problems(block, cfg)
    return [f"validity rule {rule!r} is not implemented"]


def _load_problems(block: Mapping[str, Any], cfg: EvalConfig) -> list[str]:
    """``adr-0009-load`` (ADR-0009 D3): a finite 1-minute load at the start within the limit."""
    limit = cfg.latency.max_load_avg_start
    load = _number(block.get("load_avg_start"))
    if load is None or load > limit:
        return [
            f"load_avg_start is {block.get('load_avg_start')!r}, the committed limit is {limit}"
        ]
    return []


def host_cpu_settings(hc: HostCpuConfig) -> dict[str, Any]:
    """The window settings an ``adr-0020-v1`` block is stamped with (``host_cpu.<key>``).

    The gate requires each to equal the committed value, so a run with a smaller window, a coarser
    or finer interval, a looser limit or other process patterns (e.g. ``eval latency --config``)
    is never valid evidence.
    """
    return {
        "pre_window_sec": hc.pre_window_sec,
        "sample_interval_sec": hc.sample_interval_sec,
        "min_sample_coverage": hc.min_sample_coverage,
        "max_host_busy_mean": hc.max_host_busy_mean,
        "excluded_process_patterns": list(hc.excluded_process_patterns),
    }


def _settings_problems(host: Mapping[str, Any], hc: HostCpuConfig) -> list[str]:
    problems: list[str] = []
    for key, committed in host_cpu_settings(hc).items():
        stored = host.get(key)
        if isinstance(committed, list):
            same = isinstance(stored, list) and stored == committed
        else:
            number = _number(stored)
            same = number is not None and number == float(cast("float", committed))
        if not same:
            problems.append(f"host_cpu.{key} is {stored!r}, the committed value is {committed!r}")
    return problems


def _host_cpu_problems(block: Mapping[str, Any], cfg: EvalConfig) -> list[str]:
    """``adr-0020-v1`` (ADR-0020 items 1 and 8), re-checked from the stored fields."""
    hc = cfg.latency.host_cpu
    problems: list[str] = []
    if block.get("heavy_lock_holder_ok") is not True:
        problems.append(
            "heavy_lock_holder_ok is not true: the run did not hold its own heavy lock before the "
            "profile"
        )
    if block.get("pytest_seen") is not False:
        problems.append(
            f"pytest_seen is {block.get('pytest_seen')!r}: an excluded process "
            f"({list(hc.excluded_process_patterns)}) ran, or was not checked, when the profile "
            "started"
        )
    host = _as_map(block.get("host_cpu"))
    window = _as_map(host.get("pre_window"))
    problems += _settings_problems(host, hc)
    source = host.get("source")
    if not isinstance(source, str) or not source:
        problems.append(f"host_cpu.source is {source!r}: no host CPU sampler")
    mean = _number(window.get("mean"))
    if mean is None or mean > 1.0 or mean > hc.max_host_busy_mean:
        problems.append(
            f"host_cpu.pre_window.mean is {window.get('mean')!r}, the committed limit is "
            f"{hc.max_host_busy_mean}"
        )
    n = _count(window.get("n_samples"))
    need, most = hc.min_samples(), hc.expected_samples() + 1
    if n is None or n < need or n > most:
        problems.append(
            f"host_cpu.pre_window.n_samples is {window.get('n_samples')!r}, {need} to {most} of "
            f"{hc.expected_samples()} expected are required"
        )
    wall = _number(window.get("wall_sec"))
    min_wall = hc.min_sample_coverage * hc.pre_window_sec
    if wall is None or wall < min_wall - 1e-9:
        problems.append(
            f"host_cpu.pre_window.wall_sec is {window.get('wall_sec')!r}, at least {min_wall} s of "
            "the pre-window must be covered"
        )
    if window.get("settled") is not True:
        problems.append(
            "host_cpu.pre_window.settled is not true: the preconditions did not hold within the "
            "bounded wait"
        )
    return problems


def _budget_problems(
    block: Mapping[str, Any], value_key: str, status_key: str, budget: float
) -> list[str]:
    value = _number(block.get(value_key))
    status = block.get(status_key)
    if value is None:
        return [f"{value_key} is {block.get(value_key)!r}: nothing was measured"]
    expected = "met" if value < budget else "not_met"
    if status != expected:
        return [f"{status_key} is {status!r} but {value_key} {value} vs {budget} is {expected!r}"]
    return []


def latency_consistency_problems(
    profile: str, block: Mapping[str, Any], cfg: EvalConfig
) -> list[str]:
    """``status`` must follow from the stored ``p95`` and the committed target."""
    target = cfg.targets.latency_p95_ms.get(profile)
    if target is None:
        return []
    return _budget_problems(block, "p95", "status", target)


def dtw_consistency_problems(block: Mapping[str, Any], cfg: EvalConfig) -> list[str]:
    """``dtw_status`` must follow from ``dtw_p95_ms`` over at least one DTW sample."""
    problems = _budget_problems(block, "dtw_p95_ms", "dtw_status", cfg.targets.dtw_p95_ms)
    if not _count(block.get("n_dtw_samples")):
        problems.append("n_dtw_samples is 0 or missing: no DTW query was timed")
    return problems


def attach_problems(
    report: Mapping[str, Any] | None,
    result: Mapping[str, Any],
    *,
    limit: int | None,
    rule: str,
    ship: ShipConfig | None,
    cfg: EvalConfig,
) -> list[str]:
    """Why the blocks of a latency run must NOT be attached to ``report`` (empty list: attach).

    The criteria are those the gate applies, so a refused run is one the gate would reject. A VALID
    measurement that misses its budget is fit (it is evidence and must not be hidden). ``report``
    ``None`` (no report in the output directory) checks the run alone. ``rule`` is the one the
    report stores, else the committed one.
    """
    problems: list[str] = []
    if limit is not None:
        problems.append(
            f"--limit-per-profile {limit}: a limited run is a smoke run, never gate evidence"
        )
    if report is not None:
        try:
            validate_report(report)
        except ReportSchemaError as exc:
            return [*problems, f"the stored report is invalid: {exc}"]
        if report.get("split", "test") != "test":
            return [*problems, "a val-split report carries no verdict and takes no latency block"]
    for profile in (p.value for p in RankingProfile):
        block = _as_map(result.get(profile))
        if not block:
            problems.append(f"{profile}: the run produced no block")
            continue
        found: list[str] = []
        if profile in GATED_LATENCY_PROFILES:
            found += validity_problems(block, cfg)
            if not found:  # an invalid run has no status to compare
                found += latency_consistency_problems(profile, block, cfg)
                if profile == DTW_PROFILE:
                    found += dtw_consistency_problems(block, cfg)
        if report is not None:
            found += provenance_problems(report, profile, block, rule=rule, ship=ship, cfg=cfg)
        problems += [f"{profile}: {p}" for p in found]
    return problems
