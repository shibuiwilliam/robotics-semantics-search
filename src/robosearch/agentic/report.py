"""Offline deterministic report of an E1 run (ADR-0023 addendum A-21 "Metrics", "Statistics").

Built ONLY from stored artefacts: the trace records of one partition (with their revealed
outcomes), ``tasks.jsonl``, ``reference.jsonl`` (arm S, revealed), ``costs.jsonl``,
``excluded.jsonl``, ``manifest.json`` and the recorded request streams of the run directory. It
constructs no provider and never calls an API, so re-running it on the same files gives the same
bytes and the same digest (G7-3 style); a test runs it with ``ROBOSEARCH_ALLOW_API`` unset.

Contents: success rate of every arm with a Wilson 95 % interval; the primary estimand
``Delta = P(success | T) - P(success | N)`` with the exact McNemar ``b``, ``c``, p-value and the
pair-bootstrap interval; S versus N and S versus T (paired); first-attempt success; attempts used;
selection accuracy; model turns; tool calls per tool and the share of arm-T episodes that used a
tool; invalid-call rate; step-cap and attempt-cap endings; USD and calls per episode and cost per
success with a bootstrap interval; rows per scenario and per robot (``insufficient`` below
``insufficient_n``); the excluded pairs (``underpowered`` above the limit); and the leakage audit
count (the expected value is 0; any other value invalidates the run).

**No effect peeking:** :func:`build_report` refuses to compute success rates unless the run is
``complete`` or ended on a PRE-REGISTERED stop (``invalid_call_rate``, ``cost_multiple``; A-36).
Every other incomplete status (STOP file, ``max_usd``, ``max_total_calls``, ``budget_exceeded``,
``provider_unavailable``, a leakage stop, a run still going) is operational and the report is
labelled ``interim, not for decision`` (it needs ``allow_partial=True``, and carries the label).
The secondary quantities are exploratory and carry no multiplicity correction (labelled so).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

import numpy as np
from pydantic import JsonValue

from robosearch.agentic.audit import audit_run_dir
from robosearch.agentic.base import AgentTask
from robosearch.agentic.config import PRE_REGISTERED_STOPS, AgentConfig
from robosearch.agentic.stats import (
    bootstrap_cost_per_success,
    bootstrap_mean_difference,
    paired_table,
    rng_for,
    wilson_interval,
)
from robosearch.schemas.er import (
    AGENT_SEARCH_TOOL_NAMES,
    ERAgentTraceRecord,
    canonical_json_bytes,
)
from robosearch.storage.agent_store import LakeRoot, iter_agent_traces

__all__ = ["REPORT_SCHEMA", "ReportRefusedError", "build_report", "render_report", "report_digest"]

REPORT_SCHEMA: Final[str] = "er-agent-report-v1"
_ARMS: Final[tuple[str, str]] = ("n", "t")
_ROUND: Final[int] = 6


class ReportRefusedError(RuntimeError):
    """The run is neither complete nor stopped: success rates are not computed (no peeking)."""


# ------------------------------------------------------------------------------------ outcomes
def _counted_success(trace: ERAgentTraceRecord) -> bool:
    chosen = trace.final.finish_attempt_index
    if chosen is None or trace.reveal is None:
        return False
    return any(r.task_success for r in trace.reveal if r.attempt_index == chosen)


def _first_success(trace: ERAgentTraceRecord) -> bool:
    return trace.reveal is not None and len(trace.reveal) > 0 and trace.reveal[0].task_success


def _selection(trace: ERAgentTraceRecord) -> bool | None:
    """Among episodes where an attempt succeeded: did ``finish`` count a successful one?"""
    if trace.reveal is None or not any(r.task_success for r in trace.reveal):
        return None
    return _counted_success(trace)


def _r(value: float | None) -> float | None:
    return None if value is None else round(value, _ROUND)


def _interval(value: tuple[float, float] | None) -> list[JsonValue] | None:
    return None if value is None else [_r(value[0]), _r(value[1])]


def _mean(values: Sequence[float]) -> float | None:
    return None if not values else sum(values) / len(values)


def _rate(successes: int, n: int) -> JsonValue:
    low, high = wilson_interval(successes, n)
    return {
        "n": n,
        "successes": successes,
        "rate": _r(None if n == 0 else successes / n),
        "wilson95": [_r(low), _r(high)],
    }


# -------------------------------------------------------------------------------------- loading
def _lines(path: Path) -> list[dict[str, JsonValue]]:
    if not path.is_file():
        return []
    return [
        cast("dict[str, JsonValue]", json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _load_tasks(run_dir: Path) -> dict[str, AgentTask]:
    path = run_dir / "tasks.jsonl"
    if not path.is_file():
        return {}
    return {
        t.task_id: t
        for t in (
            AgentTask.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        )
    }


# --------------------------------------------------------------------------------------- report
def build_report(
    *,
    config: AgentConfig,
    lake: LakeRoot,
    partition_id: str,
    run_dir: Path,
    allow_partial: bool = False,
) -> dict[str, JsonValue]:
    """The report as a JSON-able mapping with its ``digest`` (see the module docstring)."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ReportRefusedError("the run has no manifest")
    manifest = cast("dict[str, JsonValue]", json.loads(manifest_path.read_text(encoding="utf-8")))
    status = str(manifest.get("status"))
    reason = manifest.get("stop_reason")
    pre_registered = (
        status == "stopped" and isinstance(reason, str) and reason in PRE_REGISTERED_STOPS
    )
    interim = not (status == "complete" or pre_registered)
    if interim and not allow_partial:
        shown = f"{status} ({reason})" if isinstance(reason, str) else status
        raise ReportRefusedError(
            f"the run is {shown}: success rates are not computed until every pair is done or a "
            "pre-registered stop fired (pass allow_partial for an interim view, not for decision)"
        )
    if manifest.get("partition_id") != partition_id:
        raise ReportRefusedError("the manifest names another partition")

    tasks = _load_tasks(run_dir)
    traces = list(iter_agent_traces(lake, partition_id))
    by_key = {(t.task_id, t.arm): t for t in traces}
    excluded = sorted({str(x["task_id"]) for x in _lines(run_dir / "excluded.jsonl")})
    reference = {str(x["task_id"]): x for x in _lines(run_dir / "reference.jsonl")}
    costs: dict[tuple[str, str], dict[str, JsonValue]] = {}
    for line in _lines(run_dir / "costs.jsonl"):
        costs[(str(line["task_id"]), str(line["arm"]))] = line

    pair_ids = sorted(
        task_id
        for task_id in tasks
        if task_id not in excluded
        and all(
            (task_id, arm) in by_key and by_key[(task_id, arm)].reveal is not None for arm in _ARMS
        )
    )
    n_won = [_counted_success(by_key[(i, "n")]) for i in pair_ids]
    t_won = [_counted_success(by_key[(i, "t")]) for i in pair_ids]
    s_ids = [i for i in pair_ids if i in reference]
    s_won_all = {i: bool(reference[i]["task_success"]) for i in s_ids}

    stats = config.statistics
    resamples = stats.bootstrap_resamples
    base_key = tuple(stats.bootstrap_spawn_key)

    def rng(extra: int | None = None) -> np.random.Generator:
        key = base_key if extra is None else (*base_key, extra)
        return rng_for(stats.bootstrap_seed, key)

    primary = paired_table(t_won, n_won)
    arms: dict[str, JsonValue] = {
        "n": _rate(sum(n_won), len(n_won)),
        "t": _rate(sum(t_won), len(t_won)),
        "s": _rate(sum(s_won_all.values()), len(s_ids)),
    }
    delta = None if not pair_ids else (sum(t_won) - sum(n_won)) / len(pair_ids)
    primary_block: dict[str, JsonValue] = {
        "pairs": len(pair_ids),
        "delta_t_minus_n": _r(delta),
        "b_t_only": primary.b,
        "c_n_only": primary.c,
        "both": primary.both,
        "neither": primary.neither,
        "mcnemar_exact_p": _r(primary.p_value()),
        "bootstrap_interval": _interval(
            bootstrap_mean_difference(
                [float(v) for v in t_won],
                [float(v) for v in n_won],
                resamples=resamples,
                rng=rng(),
                alpha=stats.alpha,
            )
        ),
        "alpha": stats.alpha,
        "resamples": resamples,
    }

    secondary: dict[str, JsonValue] = {
        "label": "exploratory, no multiplicity correction",
        "s_vs_n": _paired_vs_s(s_ids, s_won_all, by_key, "n", stats.alpha, resamples, rng(1)),
        "s_vs_t": _paired_vs_s(s_ids, s_won_all, by_key, "t", stats.alpha, resamples, rng(2)),
        "arms": {
            arm: _arm_block(arm, pair_ids, by_key, costs, resamples, stats.alpha, rng)
            for arm in _ARMS
        },
        "per_scenario": _strata(
            pair_ids, tasks, by_key, lambda t: t.task_type, stats.insufficient_n
        ),
        "per_robot": _strata(
            pair_ids, tasks, by_key, lambda t: t.robot_model, stats.insufficient_n
        ),
    }
    infra = _lines(run_dir / "infra_failures.jsonl")
    audit = audit_run_dir(run_dir, traces, tasks, stems=config.audit.stems)
    report: dict[str, JsonValue] = {
        "schema": REPORT_SCHEMA,
        "partition_id": partition_id,
        "prompt_version": config.version,
        "run_id": manifest.get("run_id"),
        "tasks_sha256": manifest.get("tasks_sha256"),
        "status": status,
        "stop_reason": manifest.get("stop_reason"),
        "interim": "interim, not for decision" if interim else None,
        "pairs_planned": len(tasks),
        "pairs_analysed": len(pair_ids),
        "excluded_pairs": cast("JsonValue", excluded),
        "underpowered": len(excluded) > stats.max_excluded_pairs,
        "infrastructure_failures": len(infra),
        "arm_success": arms,
        "primary": primary_block,
        "secondary": secondary,
        "leakage_audit": {
            "traces_revealed": audit.traces_revealed,
            "streams_read": audit.streams_read,
            "count": audit.count,
            "valid": audit.count == 0 and audit.streams_read == audit.traces_revealed,
            "stems": cast("JsonValue", list(config.audit.stems)),
        },
    }
    report["digest"] = report_digest(report)
    return report


def _paired_vs_s(
    ids: Sequence[str],
    s_won: Mapping[str, bool],
    by_key: Mapping[tuple[str, str], ERAgentTraceRecord],
    arm: str,
    alpha: float,
    resamples: int,
    rng: np.random.Generator,
) -> JsonValue:
    s = [s_won[i] for i in ids]
    a = [_counted_success(by_key[(i, arm)]) for i in ids]
    table = paired_table(s, a)
    delta = None if not ids else (sum(s) - sum(a)) / len(ids)
    return {
        "pairs": len(ids),
        "delta_s_minus_arm": _r(delta),
        "b_s_only": table.b,
        "c_arm_only": table.c,
        "mcnemar_exact_p": _r(table.p_value()),
        "bootstrap_interval": _interval(
            bootstrap_mean_difference(
                [float(v) for v in s],
                [float(v) for v in a],
                resamples=resamples,
                rng=rng,
                alpha=alpha,
            )
        ),
    }


def _arm_block(
    arm: str,
    pair_ids: Sequence[str],
    by_key: Mapping[tuple[str, str], ERAgentTraceRecord],
    costs: Mapping[tuple[str, str], Mapping[str, JsonValue]],
    resamples: int,
    alpha: float,
    rng_factory: Callable[[int | None], np.random.Generator],
) -> JsonValue:
    traces = [by_key[(i, arm)] for i in pair_ids]
    n = len(traces)
    selection = [s for s in (_selection(t) for t in traces) if s is not None]
    tool_counts: dict[str, int] = {}
    used_tool = 0
    invalid = turns = 0
    for trace in traces:
        used = False
        for turn in trace.turns:
            turns += 1
            if turn.status == "failed":
                invalid += 1
            if turn.tool_call is not None and turn.status == "ok":
                name = turn.tool_call.name
                tool_counts[name] = tool_counts.get(name, 0) + 1
                used = used or name in AGENT_SEARCH_TOOL_NAMES
        used_tool += int(used)
    endings: dict[str, int] = {}
    for trace in traces:
        endings[trace.final.ended_by] = endings.get(trace.final.ended_by, 0) + 1
    usd = [float(cast("float", costs[(i, arm)]["usd"])) for i in pair_ids if (i, arm) in costs]
    calls = [int(cast("int", costs[(i, arm)]["calls"])) for i in pair_ids if (i, arm) in costs]
    won = [_counted_success(t) for t in traces]
    paid = [float(cast("float", costs[(i, arm)]["usd"])) for i in pair_ids if (i, arm) in costs]
    cost_interval = None
    if len(paid) == len(pair_ids) and pair_ids:
        index = 3 if arm == "n" else 4
        cost_interval = bootstrap_cost_per_success(
            paid, won, resamples=resamples, rng=rng_factory(index), alpha=alpha
        )
    total_usd = sum(usd) if usd else None
    return {
        "first_attempt_success": _rate(sum(_first_success(t) for t in traces), n),
        "attempts_mean": _r(_mean([float(len(t.attempts)) for t in traces])),
        "selection_accuracy": _rate(sum(selection), len(selection)),
        "model_turns_mean": _r(None if n == 0 else turns / n),
        "tool_calls": dict(sorted(tool_counts.items())),
        "episodes_using_a_search_tool": _rate(used_tool, n),
        "invalid_call_rate": _r(None if turns == 0 else invalid / turns),  # failed / model turns
        "refused_calls": sum(
            int(cast("int", costs[(i, arm)].get("refused_calls", 0)))
            for i in pair_ids
            if (i, arm) in costs
        ),  # counted apart: a call refused by a limit is not a failed turn
        "endings": dict(sorted(endings.items())),
        "usd_per_episode": _r(_mean(usd)),
        "calls_per_episode": _r(_mean([float(c) for c in calls])),
        "usd_total": _r(total_usd),
        "cost_per_success": _r(
            None if total_usd is None or sum(won) == 0 else total_usd / sum(won)
        ),
        "cost_per_success_interval": _interval(cost_interval),
    }


def _strata(
    pair_ids: Sequence[str],
    tasks: Mapping[str, AgentTask],
    by_key: Mapping[tuple[str, str], ERAgentTraceRecord],
    key_fn: Callable[[AgentTask], str],
    insufficient_n: int,
) -> JsonValue:
    groups: dict[str, list[str]] = {}
    for task_id in pair_ids:
        groups.setdefault(key_fn(tasks[task_id]), []).append(task_id)
    rows: dict[str, JsonValue] = {}
    for name in sorted(groups):
        ids = groups[name]
        n_won = [_counted_success(by_key[(i, "n")]) for i in ids]
        t_won = [_counted_success(by_key[(i, "t")]) for i in ids]
        table = paired_table(t_won, n_won)
        rows[name] = {
            "pairs": len(ids),
            "insufficient": len(ids) < insufficient_n,
            "n_successes": sum(n_won),
            "t_successes": sum(t_won),
            "b_t_only": table.b,
            "c_n_only": table.c,
        }
    return rows


# ------------------------------------------------------------------------------------ rendering
def report_digest(report: Mapping[str, JsonValue]) -> str:
    """sha256 of the canonical JSON of ``report`` without its ``digest`` key."""
    body = {k: v for k, v in report.items() if k != "digest"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def render_report(report: Mapping[str, JsonValue]) -> str:
    """The deterministic text form: sorted, indented JSON of the report, one newline at the end."""
    return json.dumps(dict(report), sort_keys=True, indent=2, ensure_ascii=False) + "\n"
