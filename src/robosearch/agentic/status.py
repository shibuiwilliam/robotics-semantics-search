"""Offline status of an E1 run: progress, cost and mechanics, never an outcome (ADR-0023 A-38).

``er agent status`` reads only the run directory (``manifest.json``, ``costs.jsonl``,
``excluded.jsonl``, ``reference.jsonl``, ``infra_failures.jsonl`` and the journals of the episodes
that have not finished): no provider, no lake, no sealed file. It prints pairs done and excluded,
calls and USD so far, the cost per pair, the invalid-call rate (failed turns / model turns), the
tool-use counts and the state of the pre-registered stop rule. It holds no success rate, no
outcome and no efficacy number (A-21 "No effect peeking"); the keys carry no such word.

The mechanics numbers of the pilot are the same function (:func:`mechanics`): reported at the end of
a pilot, NOT an automatic stop (the automatic pre-registered stop stays at the first
``check_after_pairs`` pairs).

The invalid-call rate is **failed turns / model turns** (A-33 item 1; A-21 said "of attempts" and is
amended). A call refused by a limit is counted apart (``refused_calls``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from pydantic import JsonValue

from robosearch.agentic.config import PRE_REGISTERED_STOPS, AgentConfig, StopSettings
from robosearch.agentic.journal import JournalMismatchError, JsonlTurnJournal

__all__ = ["StatusError", "mechanics", "mechanics_lines", "run_status", "status_lines"]


class StatusError(RuntimeError):
    """The run directory has no readable manifest."""


def _lines(path: Path) -> list[dict[str, JsonValue]]:
    if not path.is_file():
        return []
    out: list[dict[str, JsonValue]] = []
    for line in path.read_text(encoding="utf-8").split("\n")[:-1]:  # a torn tail is no record
        if line.strip():
            out.append(cast("dict[str, JsonValue]", json.loads(line)))
    return out


def _num(value: JsonValue | None) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0.0


def mechanics(
    *,
    turns: int,
    invalid_turns: int,
    usd: float,
    pairs: int,
    estimate_usd_per_pair: float,
    stops: StopSettings,
) -> dict[str, JsonValue]:
    """The A-21 mechanics numbers over ``pairs`` pairs: invalid-call rate and cost per pair.

    ``within_limit`` is a report, never a stop; ``None`` when there is nothing to compare yet.
    """
    rate = None if turns == 0 else invalid_turns / turns
    per_pair = None if pairs == 0 else usd / pairs
    cost_limit = stops.max_cost_multiple * estimate_usd_per_pair
    return {
        "pairs": pairs,
        "model_turns": turns,
        "failed_turns": invalid_turns,
        "invalid_call_rate": None if rate is None else round(rate, 6),
        "invalid_call_rate_limit": stops.max_invalid_call_rate,
        "invalid_call_rate_within_limit": None
        if rate is None
        else rate <= stops.max_invalid_call_rate,
        "usd_per_pair": None if per_pair is None else round(per_pair, 6),
        "usd_per_pair_limit": round(cost_limit, 6),
        "estimate_usd_per_pair": estimate_usd_per_pair,
        "usd_per_pair_within_limit": None if per_pair is None else per_pair <= cost_limit,
    }


def run_status(run_dir: Path, config: AgentConfig) -> dict[str, JsonValue]:
    """The status of the run in ``run_dir`` (see the module docstring)."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise StatusError(f"no run in {run_dir.name} (no manifest)")
    manifest = cast("dict[str, JsonValue]", json.loads(manifest_path.read_text(encoding="utf-8")))
    costs: dict[tuple[str, str], dict[str, JsonValue]] = {}
    for line in _lines(run_dir / "costs.jsonl"):
        costs[(str(line["task_id"]), str(line["arm"]))] = line
    excluded = sorted({str(x["task_id"]) for x in _lines(run_dir / "excluded.jsonl")})
    reference = {str(x["task_id"]) for x in _lines(run_dir / "reference.jsonl")}
    infra = _lines(run_dir / "infra_failures.jsonl")
    n_tasks = int(_num(manifest.get("n_tasks")))
    task_ids = {t for t, _ in costs} | reference
    done = sorted(
        t
        for t in task_ids
        if t not in excluded and (t, "n") in costs and (t, "t") in costs and t in reference
    )
    counted = [v for (t, _), v in costs.items() if t not in excluded]
    turns = sum(int(_num(v.get("turns"))) for v in counted)
    invalid = sum(int(_num(v.get("invalid_turns"))) for v in counted)
    refused = sum(int(_num(v.get("refused_calls"))) for v in counted)
    usd = sum(_num(v.get("usd")) for v in counted)
    calls = sum(int(_num(v.get("calls"))) for v in counted)
    tool_use: dict[str, dict[str, int]] = {"n": {}, "t": {}}
    for (t, arm), v in costs.items():
        if t in excluded:
            continue
        counts = v.get("tool_calls")
        if isinstance(counts, dict):
            for name, count in cast("Mapping[str, JsonValue]", counts).items():
                bucket = tool_use.setdefault(arm, {})
                bucket[name] = bucket.get(name, 0) + int(_num(count))
    in_flight = _in_flight(run_dir, set(costs))
    estimate = manifest.get("estimate_usd_per_pair")
    estimate_usd = (
        float(estimate)
        if isinstance(estimate, (int, float)) and not isinstance(estimate, bool)
        else config.budget.expected_usd_per_pair
    )
    done_usd = sum(_num(costs[(t, a)].get("usd")) for t in done for a in ("n", "t"))
    done_turns = sum(int(_num(costs[(t, a)].get("turns"))) for t in done for a in ("n", "t"))
    done_invalid = sum(
        int(_num(costs[(t, a)].get("invalid_turns"))) for t in done for a in ("n", "t")
    )
    status = str(manifest.get("status", "prepared"))
    reason = manifest.get("stop_reason")
    return {
        "run_id": manifest.get("run_id"),
        "partition_id": manifest.get("partition_id"),
        "prompt_version": manifest.get("prompt_version"),
        "status": status,
        "stop_reason": reason if isinstance(reason, str) else None,
        "pairs": {
            "total": n_tasks,
            "done": len(done),
            "excluded": len(excluded),
            "remaining": max(n_tasks - len(done) - len(excluded), 0),
            "excluded_ids": cast("JsonValue", excluded),
            "infrastructure_failures": len(infra),
        },
        "spend": {
            "episodes": len(counted),
            "live_calls": calls,
            "usd": round(usd, 6),
            "usd_per_pair": None if not done else round(done_usd / len(done), 6),
            "in_flight": in_flight,
        },
        "turns": {
            "model_turns": turns,
            "failed_turns": invalid,
            "invalid_call_rate": None if turns == 0 else round(invalid / turns, 6),
            "refused_calls": refused,
        },
        "tool_use": cast("JsonValue", {a: dict(sorted(c.items())) for a, c in tool_use.items()}),
        "stop_rule": _stop_rule(manifest, config, len(done)),
        "mechanics": mechanics(
            turns=done_turns,
            invalid_turns=done_invalid,
            usd=done_usd,
            pairs=len(done),
            estimate_usd_per_pair=estimate_usd,
            stops=config.stops,
        ),
    }


def _in_flight(run_dir: Path, finished: set[tuple[str, str]]) -> dict[str, JsonValue]:
    """Spend of episodes that have a journal but no cost line (running or killed)."""
    usd, calls, episodes = 0.0, 0, 0
    for path in sorted((run_dir / "journal").glob("*__*.jsonl")):
        task_id, _, arm = path.stem.rpartition("__")
        if (task_id, arm) in finished:
            continue
        try:
            entries = JsonlTurnJournal(path).entries()
        except (JournalMismatchError, ValueError):
            continue
        episodes += 1
        for entry in entries:
            if entry.usage is not None:
                usd += entry.usage.cost_usd
            if entry.usage is None or not entry.usage.cached:
                calls += 1
    return {"episodes": episodes, "usd": round(usd, 6), "live_calls": calls}


def _stop_rule(
    manifest: Mapping[str, JsonValue], config: AgentConfig, done: int
) -> dict[str, JsonValue]:
    stops = config.stops
    reason = manifest.get("stop_reason")
    fired = (
        manifest.get("status") == "stopped"
        and isinstance(reason, str)
        and reason in PRE_REGISTERED_STOPS
    )
    checked = manifest.get("stop_rules_checked") is True
    state = f"fired: {reason}" if fired else "passed" if checked else "pending"
    return {
        "state": state,
        "check_after_pairs": stops.check_after_pairs,
        "pairs_until_check": 0 if checked else max(stops.check_after_pairs - done, 0),
        "max_invalid_call_rate": stops.max_invalid_call_rate,
        "max_cost_multiple": stops.max_cost_multiple,
    }


# ------------------------------------------------------------------------------------ rendering
def _pct(value: JsonValue | None) -> str:
    return "n/a" if not isinstance(value, (int, float)) else f"{float(value):.1%}"


def _usd(value: JsonValue | None) -> str:
    return "n/a" if not isinstance(value, (int, float)) else f"${float(value):.4f}"


def mechanics_lines(block: Mapping[str, JsonValue]) -> list[str]:
    """The mechanics numbers as text (reported, not an automatic stop)."""

    def verdict(flag: JsonValue | None) -> str:
        return "n/a" if flag is None else "within the limit" if flag else "ABOVE the limit"

    return [
        f"mechanics over {block['pairs']} pair(s) (a report, not an automatic stop):",
        f"  invalid-call rate {_pct(block['invalid_call_rate'])} of {block['model_turns']} model "
        f"turn(s) ({block['failed_turns']} failed), "
        f"limit {_pct(block['invalid_call_rate_limit'])}: "
        f"{verdict(block['invalid_call_rate_within_limit'])}",
        f"  cost per pair {_usd(block['usd_per_pair'])}, limit {_usd(block['usd_per_pair_limit'])} "
        f"(estimate {_usd(block['estimate_usd_per_pair'])}): "
        f"{verdict(block['usd_per_pair_within_limit'])}",
    ]


def status_lines(status: Mapping[str, JsonValue]) -> list[str]:
    """The status as text for ``er agent status`` (no outcome, no efficacy number)."""
    pairs = cast("Mapping[str, JsonValue]", status["pairs"])
    spend = cast("Mapping[str, JsonValue]", status["spend"])
    turns = cast("Mapping[str, JsonValue]", status["turns"])
    rule = cast("Mapping[str, JsonValue]", status["stop_rule"])
    flight = cast("Mapping[str, JsonValue]", spend["in_flight"])
    tools = cast("Mapping[str, Mapping[str, JsonValue]]", status["tool_use"])
    reason = status["stop_reason"]
    lines = [
        f"run {status['run_id']}: status {status['status']}"
        + (f" ({reason})" if isinstance(reason, str) else "")
        + f", prompt {status['prompt_version']}, partition {status['partition_id']}",
        f"  pairs: done {pairs['done']}/{pairs['total']}, excluded {pairs['excluded']}, "
        f"remaining {pairs['remaining']}, "
        f"infrastructure failures {pairs['infrastructure_failures']}",
        f"  spend: {_usd(spend['usd'])} on {spend['live_calls']} live call(s) over "
        f"{spend['episodes']} episode(s); per finished pair {_usd(spend['usd_per_pair'])}; "
        f"in flight {_usd(flight['usd'])} / {flight['live_calls']} call(s) "
        f"({flight['episodes']} episode(s))",
        f"  turns: {turns['model_turns']} model turn(s), {turns['failed_turns']} failed "
        f"(invalid-call rate {_pct(turns['invalid_call_rate'])} = failed / model turns), "
        f"{turns['refused_calls']} call(s) refused by a limit (counted apart)",
    ]
    for arm in ("n", "t"):
        counts = tools.get(arm, {})
        text = ", ".join(f"{k} {v}" for k, v in counts.items()) or "none"
        lines.append(f"  tool use, arm {arm.upper()}: {text}")
    lines.append(
        f"  pre-registered stop (after {rule['check_after_pairs']} pair(s)): {rule['state']}; "
        f"{rule['pairs_until_check']} pair(s) until the check; limits invalid-call rate "
        f"{_pct(rule['max_invalid_call_rate'])}, cost per pair "
        f"{rule['max_cost_multiple']} x estimate"
    )
    lines += mechanics_lines(cast("Mapping[str, JsonValue]", status["mechanics"]))
    lines.append("  no outcome and no success rate is shown here (A-21 no effect peeking)")
    return lines
