"""Score a finished run directory against the gold (task P8-B3a): table, summary, digests.

:func:`score_run` joins three things: the frozen tasks (``tasks.py``: scorer options and the raw
budget request), the stored results of the run directory and the gold of a directory the CALLER
names (``gold.py``; read at run time, never embedded). The output is a :class:`ScoreReport`:

* one :class:`TaskScore` row per task of the run (``passed``, ``score``, counts-only diagnostics,
  the accounting of ``accounting.py`` and the result digest);
* a ``summary``: pass rate and mean score overall, per task class, over the compositional pool
  T3 to T7 of H1, per ``seen_template`` group (``casp-v1``), and the totals of calls, tokens shown,
  generated tokens and seconds;
* ``digest``: sha256 of the canonical bytes of the deterministic part (task ids, verdicts, scores,
  diagnostics, result digests and the integer accounting; no second, no path), 12 significant
  digits for floats like every casp digest.

The same run directory, tasks and gold always give the same report. A task of the run that the
frozen set does not know, or whose stored record differs from the frozen one, is refused (the run
was made with another task set). A task without a stored result scores 0 and is listed.
``primitive_calls_over_request`` flags a task whose meter charged more primitive calls than the
frozen request (``budget.primitive_calls``); it is reported, not enforced at run time (enforcing it
would change the behaviour of runs that already exist).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from robosearch.casp.bench.accounting import TaskAccount, account_run
from robosearch.casp.bench.gold import GoldReader
from robosearch.casp.bench.scorers import ScoreResult, score_task
from robosearch.casp.bench.tasks import FrozenTask, LoadedTaskSet
from robosearch.casp.lang import canonical_value_bytes
from robosearch.casp.runtime_dir import RunDirectory
from robosearch.schemas import PolicyResult

__all__ = [
    "SCORE_FORMAT",
    "ScoreReport",
    "ScoreRunError",
    "TaskScore",
    "score_run",
    "score_tasks",
]

SCORE_FORMAT: Final[str] = "casp-score-v1"
H1_CLASSES: Final[tuple[str, ...]] = ("T3", "T4", "T5", "T6", "T7")
"""The compositional pool of the primary hypothesis H1 (ADR-0024 D-13)."""


class ScoreRunError(ValueError):
    """The run cannot be scored against these tasks (another task set, a changed record)."""


@dataclass(frozen=True)
class TaskScore:
    """One row of the score table."""

    task_id: str
    task_class: str
    template_id: str
    seen_template: bool | None
    scorer_id: str
    passed: bool
    score: float
    diagnostics: Mapping[str, JsonValue]
    result_digest: str | None
    account: TaskAccount
    primitive_calls_over_request: bool

    def to_record(self) -> dict[str, JsonValue]:
        return {
            "task_id": self.task_id,
            "class": self.task_class,
            "template_id": self.template_id,
            "seen_template": self.seen_template,
            "scorer": self.scorer_id,
            "passed": self.passed,
            "score": round(self.score, 6),
            "diagnostics": dict(self.diagnostics),
            "result_digest": self.result_digest,
            "primitive_calls_over_request": self.primitive_calls_over_request,
            "account": self.account.to_record(),
        }

    def _deterministic(self) -> dict[str, JsonValue]:
        return {
            "task_id": self.task_id,
            "passed": self.passed,
            "score": self.score,
            "diagnostics": dict(self.diagnostics),
            "result_digest": self.result_digest,
            "account": self.account.digest(),
            "over_request": self.primitive_calls_over_request,
        }


@dataclass(frozen=True)
class ScoreReport:
    """The per-task table, the summary and the digest of one scored run."""

    run_id: str
    system: str | None
    tasks_set: str
    partition_id: str
    gold_manifest_sha256: str
    rows: tuple[TaskScore, ...]
    summary: Mapping[str, JsonValue]
    digest: str

    def to_record(self) -> dict[str, JsonValue]:
        return {
            "format": SCORE_FORMAT,
            "run_id": self.run_id,
            "system": self.system,
            "tasks_set": self.tasks_set,
            "partition_id": self.partition_id,
            "gold_manifest_sha256": self.gold_manifest_sha256,
            "summary": dict(self.summary),
            "rows": [r.to_record() for r in self.rows],
            "digest": self.digest,
        }


def _rate(passed: int, total: int) -> float:
    return round(passed / total, 6) if total else 0.0


def _group(rows: Sequence[TaskScore]) -> dict[str, JsonValue]:
    passed = sum(1 for r in rows if r.passed)
    return {
        "n": len(rows),
        "passed": passed,
        "pass_rate": _rate(passed, len(rows)),
        "mean_score": round(sum(r.score for r in rows) / len(rows), 6) if rows else 0.0,
    }


def _summary(rows: Sequence[TaskScore]) -> dict[str, JsonValue]:
    by_class: dict[str, JsonValue] = {}
    for task_class in sorted({r.task_class for r in rows}):
        by_class[task_class] = _group([r for r in rows if r.task_class == task_class])
    seen: dict[str, JsonValue] = {}
    for label, flag in (("seen_template", True), ("unseen_template", False)):
        group = [r for r in rows if r.seen_template is flag]
        if group:
            seen[label] = _group(group)
    accounts = [r.account for r in rows]
    totals: dict[str, JsonValue] = {
        "primitive_calls": sum(a.primitive_calls for a in accounts),
        "generation_calls": sum(a.generation_calls for a in accounts),
        "prompt_tokens": sum(a.prompt_tokens for a in accounts),
        "generated_tokens": sum(a.generated_tokens for a in accounts),
        "tokens_shown": sum(a.tokens_shown for a in accounts),
        "repair_rounds": sum(a.repair_rounds for a in accounts),
        "fell_back": sum(1 for a in accounts if a.fell_back),
        "wall_sec": round(sum(a.wall_sec for a in accounts), 6),
        "generation_sec": round(sum(a.generation_sec for a in accounts), 6),
        "primitive_calls_over_request": sum(1 for r in rows if r.primitive_calls_over_request),
    }
    return {
        "overall": _group(rows),
        "no_result": sum(1 for r in rows if not r.account.has_result),
        "by_class": by_class,
        "h1_pool_t3_to_t7": _group([r for r in rows if r.task_class in H1_CLASSES]),
        "by_seen": seen,
        "totals": totals,
    }


def _digest(rows: Sequence[TaskScore], summary: Mapping[str, JsonValue]) -> str:
    deterministic_summary = {k: v for k, v in summary.items() if k != "totals"}
    totals = summary.get("totals")
    if isinstance(totals, dict):
        deterministic_summary["totals"] = {
            k: v for k, v in totals.items() if k not in ("wall_sec", "generation_sec")
        }
    view: dict[str, JsonValue] = {
        "format": SCORE_FORMAT,
        "rows": [r._deterministic() for r in rows],  # pyright: ignore[reportPrivateUsage]
        "summary": deterministic_summary,
    }
    return hashlib.sha256(canonical_value_bytes(view)).hexdigest()


def score_tasks(
    tasks: Sequence[FrozenTask],
    results: Mapping[str, PolicyResult],
    accounts: Mapping[str, TaskAccount],
    gold: GoldReader,
    *,
    duplicates_violate_unique: bool = True,
) -> tuple[TaskScore, ...]:
    """Score ``tasks`` (in the given order) against ``results`` (task id to ``PolicyResult`` or
    absent). The gold is read through ``gold`` when a task is scored."""
    rows: list[TaskScore] = []
    for task in tasks:
        result = results.get(task.task_id)
        record = gold.record(task.record)
        verdict: ScoreResult = score_task(
            task, record.gold, result, duplicates_violate_unique=duplicates_violate_unique
        )
        account = accounts[task.task_id]
        rows.append(
            TaskScore(
                task_id=task.task_id,
                task_class=task.task_class,
                template_id=task.record.template_id,
                seen_template=task.seen_template,
                scorer_id=task.scorer_id,
                passed=verdict.passed,
                score=verdict.score,
                diagnostics=dict(verdict.diagnostics),
                result_digest=None if result is None else result.result_digest(),
                account=account,
                primitive_calls_over_request=account.primitive_calls > task.request.primitive_calls,
            )
        )
    return tuple(rows)


def score_run(
    directory: RunDirectory,
    loaded: LoadedTaskSet,
    gold: GoldReader,
    *,
    system: str | None = None,
    duplicates_violate_unique: bool = True,
) -> ScoreReport:
    """Score every task of ``directory`` (see the module docstring)."""
    frozen = {t.task_id: t for t in loaded.tasks}
    stored = directory.read_tasks()
    selected: list[FrozenTask] = []
    for record in stored:
        task = frozen.get(record.task_id)
        if task is None:
            raise ScoreRunError(f"task {record.task_id} of the run is not in {loaded.name}")
        if task.record != record:
            raise ScoreRunError(f"task {record.task_id} of the run differs from the frozen task")
        selected.append(task)
    results = {t.task_id: directory.read_result(t.task_id) for t in selected}
    accounts = account_run(directory)
    rows = tuple(
        sorted(
            score_tasks(
                selected,
                {k: v for k, v in results.items() if v is not None},
                accounts,
                gold,
                duplicates_violate_unique=duplicates_violate_unique,
            ),
            key=lambda r: r.task_id,
        )
    )
    summary = _summary(rows)
    return ScoreReport(
        run_id=directory.run_id,
        system=system,
        tasks_set=loaded.name,
        partition_id=directory.manifest.pins.partition_id,
        gold_manifest_sha256=gold.manifest_sha256(),
        rows=rows,
        summary=summary,
        digest=_digest(rows, summary),
    )
