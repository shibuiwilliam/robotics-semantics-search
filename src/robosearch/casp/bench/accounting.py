"""Accounting of a finished run: calls, tokens shown and seconds per task (task P8-B3a).

Plain records read back from the run directory only (``costs.jsonl`` written by the meter and
the trace journals): the same files give the same records, whatever system produced them. The
records feed the score report; they hold no result content, no gold and no absolute path.

Definitions (descriptive measurements, ADR-0024 D-13: H2, H9 and the call counts have no
pass/fail rule):

* ``primitive_calls`` and ``calls_by_class``: what the meter charged (a set-level call counts once);
* ``generation_calls``, ``prompt_tokens``, ``generated_tokens`` and ``generation_sec``: the
  ``generate`` trace events that succeeded (a failed provider call is counted in
  ``generation_errors``);
* ``tokens_shown``: the estimated tokens of every ``observe`` event, i.e. what the model was
  SHOWN of the data after a cell or a tool call (the numerator of H2; the prompt itself is
  ``prompt_tokens``);
* ``repair_rounds``: ``repair`` events; ``fell_back``: the stored result is a fallback answer;
* ``wall_sec``: the meter's seconds of the whole task (generation and execution, one clock).

:meth:`TaskAccount.digest` hashes only the integer and boolean fields (never a second), so two
runs with the same replies have equal digests.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field

from pydantic import JsonValue

from robosearch.casp.lang import canonical_value_bytes
from robosearch.casp.runtime_dir import RunDirectory

__all__ = ["TaskAccount", "account_run", "account_task"]

_CLASSES = ("free", "cheap", "moderate", "expensive")


def _int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0
    return int(value)


def _float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


@dataclass(frozen=True)
class TaskAccount:
    """Calls, tokens and seconds of one task (see the module docstring)."""

    task_id: str
    has_result: bool
    termination_reason: str | None
    error_class: str | None
    primitive_calls: int
    calls_by_class: Mapping[str, int]
    generation_calls: int
    generation_errors: int
    prompt_tokens: int
    generated_tokens: int
    tokens_shown: int
    repair_rounds: int
    fell_back: bool
    wall_sec: float
    generation_sec: float
    notes: tuple[str, ...] = field(default=())

    def to_record(self) -> dict[str, JsonValue]:
        """The record as plain JSON values (floats rounded to 6 decimals)."""
        return {
            "task_id": self.task_id,
            "has_result": self.has_result,
            "termination_reason": self.termination_reason,
            "error_class": self.error_class,
            "primitive_calls": self.primitive_calls,
            "calls_by_class": dict(self.calls_by_class),
            "generation_calls": self.generation_calls,
            "generation_errors": self.generation_errors,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "tokens_shown": self.tokens_shown,
            "repair_rounds": self.repair_rounds,
            "fell_back": self.fell_back,
            "wall_sec": round(self.wall_sec, 6),
            "generation_sec": round(self.generation_sec, 6),
        }

    def digest(self) -> str:
        """sha256 of the deterministic fields (no seconds)."""
        view: dict[str, JsonValue] = {
            "task_id": self.task_id,
            "has_result": self.has_result,
            "termination_reason": self.termination_reason,
            "error_class": self.error_class,
            "primitive_calls": self.primitive_calls,
            "calls_by_class": dict(self.calls_by_class),
            "generation_calls": self.generation_calls,
            "generation_errors": self.generation_errors,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "tokens_shown": self.tokens_shown,
            "repair_rounds": self.repair_rounds,
            "fell_back": self.fell_back,
        }
        return hashlib.sha256(canonical_value_bytes(view)).hexdigest()


def account_task(
    directory: RunDirectory, task_id: str, costs: Mapping[str, Mapping[str, JsonValue]]
) -> TaskAccount:
    """The account of ``task_id`` (``costs``: task id to its last ``costs.jsonl`` record)."""
    result = directory.read_result(task_id)
    events = directory.read_trace(task_id)
    gen_calls = gen_errors = prompt = generated = shown = repairs = 0
    gen_sec = 0.0
    error_class: str | None = None
    for event in events:
        data = event.data
        if event.event == "generate":
            if data.get("ok") is False:
                gen_errors += 1
                continue
            gen_calls += 1
            prompt += _int(data.get("prompt_tokens"))
            generated += _int(data.get("generated_tokens"))
            gen_sec += _float(data.get("seconds"))
        elif event.event == "observe":
            shown += _int(data.get("estimated_tokens"))
        elif event.event == "repair":
            repairs += 1
        elif event.event == "execute" and data.get("phase") == "end":
            cls = data.get("error_class")
            error_class = cls if isinstance(cls, str) else None
    cost = costs.get(task_id, {})
    return TaskAccount(
        task_id=task_id,
        has_result=result is not None,
        termination_reason=None if result is None else result.termination_reason,
        error_class=error_class,
        primitive_calls=_int(cost.get("primitive_calls")),
        calls_by_class={c: _int(cost.get(f"calls_{c}")) for c in _CLASSES},
        generation_calls=gen_calls,
        generation_errors=gen_errors,
        prompt_tokens=prompt,
        generated_tokens=generated,
        tokens_shown=shown,
        repair_rounds=repairs,
        fell_back=False if result is None else result.fell_back,
        wall_sec=_float(cost.get("wall_sec")),
        generation_sec=gen_sec,
    )


def account_run(directory: RunDirectory) -> dict[str, TaskAccount]:
    """The account of every task of the run, by task id (a task without a result has zeros)."""
    latest: dict[str, dict[str, JsonValue]] = {}
    for record in directory.read_costs():
        task_id = record.get("task_id")
        if isinstance(task_id, str):
            latest[task_id] = record
    return {
        task.task_id: account_task(directory, task.task_id, latest)
        for task in directory.read_tasks()
    }
