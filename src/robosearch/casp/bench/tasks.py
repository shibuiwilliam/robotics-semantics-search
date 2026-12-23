"""The frozen task files of CaSP-Bench: a strict loader (ADR-0024 D-9, D-13; task P8-B3a).

``data/reports/p8/tasks/<set>.jsonl`` is frozen by ``tasks/manifest.json`` (the sha256 of every
file). :func:`load_task_set` reads one set and returns :class:`FrozenTask` records that carry
BOTH the :class:`~robosearch.schemas.TaskRecord` the runtime needs and the parts of the frozen
line it does not store (scorer options, answer shape, the raw budget request, ``seen_template``).

It fails closed:

* an unknown or a missing field of a task line is an error (a field that the loader does not know
  would otherwise be dropped silently, and the scorer or the budget would then differ from what
  was frozen);
* the file must equal its pin in ``tasks/manifest.json``; when ``tasks/manifest.json.sha256``
  exists the manifest must equal it, and when ``gold/manifest.json`` carries ``tasks_pins`` the
  task file and the task manifest must equal those pins too;
* every task needs a gold pin in ``gold/manifest.json`` (``gold_by_task[task_id].gold_sha256``,
  which becomes ``TaskRecord.gold_ref``). Only these pins are read here, never a gold record.

Budget mapping: the budget of a task is the tightened class budget of ``budgets.yaml``
(:meth:`BudgetProfile.for_class`) with ``wall_sec = min(class wall_sec, exec_wall_sec)`` (a task
request may only tighten). ``primitive_calls`` and ``llm_calls_max`` of the file are requests the
harness reads (:class:`TaskRequest`); ``exec_wall_sec`` is policy execution, not generation.

Error messages name files by base name only (no absolute path).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, cast

from pydantic import JsonValue, ValidationError

from robosearch.casp.registry import BudgetProfile
from robosearch.schemas import TASK_CLASSES, TaskRecord

__all__ = [
    "FROZEN_OPTIONAL_FIELDS",
    "FROZEN_REQUIRED_FIELDS",
    "FrozenTask",
    "LoadedTaskSet",
    "TaskFileError",
    "TaskRequest",
    "load_task_set",
]

FROZEN_REQUIRED_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "task_id",
        "set",
        "template_id",
        "class",
        "text_en",
        "text_ja",
        "params",
        "answer_shape",
        "scorer",
        "budget",
    }
)
"""Fields every frozen task line has (``casp-dev``, ``casp-v1`` and ``casp-examples``)."""

FROZEN_OPTIONAL_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "difficulty",
        "gold_ref",
        "labels_as_stored",
        "seen_template",
        # the six prompt examples only (no program text reaches a task record)
        "expected_result_shape",
        "note",
        "program_code",
    }
)
_BUDGET_KEYS: Final[frozenset[str]] = frozenset(
    {"exec_wall_sec", "llm_calls_max", "primitive_calls"}
)
_SCORER_KEYS: Final[frozenset[str]] = frozenset({"id", "options"})


class TaskFileError(ValueError):
    """A task file, a manifest or a pin is missing, malformed or does not match (fail closed)."""


@dataclass(frozen=True, slots=True)
class TaskRequest:
    """The per-task limits the frozen line requests (identical for every system, D-9 rule 1).

    ``exec_wall_sec`` is policy execution seconds (generation excluded), ``primitive_calls`` the
    total of primitive calls (a set-level call counts once) and ``llm_calls_max`` the generation
    calls a system may use on the task.
    """

    exec_wall_sec: float
    llm_calls_max: int
    primitive_calls: int


@dataclass(frozen=True)
class FrozenTask:
    """One frozen task: the runtime record plus what the scorer and the harness read.

    ``scorer_options`` is the ``scorer.options`` object of the line as frozen (the scorers resolve
    and validate it); ``answer_shape`` is the declared shape; ``seen_template`` is ``None`` outside
    ``casp-v1``.
    """

    record: TaskRecord
    set_name: str
    scorer_options: Mapping[str, JsonValue]
    answer_shape: Mapping[str, JsonValue]
    request: TaskRequest
    seen_template: bool | None
    labels_as_stored: bool | None

    @property
    def task_id(self) -> str:
        return self.record.task_id

    @property
    def task_class(self) -> str:
        return self.record.task_class

    @property
    def scorer_id(self) -> str:
        return self.record.scorer


@dataclass(frozen=True)
class LoadedTaskSet:
    """A verified task set with the digests of the files it was read from."""

    name: str
    tasks: tuple[FrozenTask, ...]
    file_sha256: str
    manifest_sha256: str
    gold_manifest_sha256: str

    @property
    def records(self) -> tuple[TaskRecord, ...]:
        return tuple(t.record for t in self.tasks)

    @property
    def raw_budgets(self) -> dict[str, dict[str, float]]:
        """``task_id -> {exec_wall_sec, llm_calls_max, primitive_calls}`` as frozen."""
        return {
            t.task_id: {
                "exec_wall_sec": float(t.request.exec_wall_sec),
                "llm_calls_max": float(t.request.llm_calls_max),
                "primitive_calls": float(t.request.primitive_calls),
            }
            for t in self.tasks
        }


# ------------------------------------------------------------------------------------ helpers
def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_object(path: Path, what: str) -> dict[str, Any]:
    try:
        raw = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise TaskFileError(f"cannot read the {what} ({path.name})") from exc
    if not isinstance(raw, dict):
        raise TaskFileError(f"the {what} ({path.name}) is not a JSON object")
    return cast("dict[str, Any]", raw)


def _mapping(value: object, what: str, task_id: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TaskFileError(f"task {task_id}: {what} is not an object")
    return cast("dict[str, Any]", value)


def _positive_number(value: object, what: str, task_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise TaskFileError(f"task {task_id}: {what} must be a positive number")
    return float(value)


def _check_pins(tasks_dir: Path, path: Path, manifest_path: Path, file_sha: str) -> str:
    """Verify the task file against the manifests; returns the sha256 of the task manifest."""
    manifest = _json_object(manifest_path, "task manifest")
    manifest_sha = _sha256_file(manifest_path)
    files = manifest.get("files", {})
    pinned = cast("dict[str, Any]", files).get(path.name) if isinstance(files, dict) else None
    pinned_sha = cast("dict[str, Any]", pinned).get("sha256") if isinstance(pinned, dict) else None
    if pinned_sha != file_sha:
        raise TaskFileError(f"{path.name} differs from its pin in tasks/manifest.json")
    sidecar = tasks_dir / "manifest.json.sha256"
    if sidecar.is_file():
        stated = sidecar.read_text(encoding="utf-8").split()
        if not stated or stated[0] != manifest_sha:
            raise TaskFileError("tasks/manifest.json differs from its pin manifest.json.sha256")
    return manifest_sha


def _check_gold_pins(
    gold_manifest: Mapping[str, Any], path: Path, file_sha: str, manifest_sha: str
) -> None:
    """When the gold manifest pins the task files, they must equal what was read."""
    pins = gold_manifest.get("tasks_pins")
    if not isinstance(pins, dict):
        return
    typed = cast("dict[str, Any]", pins)
    stated_manifest = typed.get("manifest_json_sha256")
    if stated_manifest is not None and stated_manifest != manifest_sha:
        raise TaskFileError("tasks/manifest.json differs from the pin of gold/manifest.json")
    files = typed.get("files")
    if isinstance(files, dict):
        stated = cast("dict[str, Any]", files).get(path.name)
        if stated is not None and stated != file_sha:
            raise TaskFileError(f"{path.name} differs from the pin of gold/manifest.json")


def _parse_line(
    raw: object,
    *,
    index: int,
    gold_by_task: Mapping[str, Any],
    budgets: BudgetProfile,
    set_name: str,
) -> FrozenTask:
    if not isinstance(raw, dict):
        raise TaskFileError(f"line {index}: a task line is not a JSON object")
    line = cast("dict[str, Any]", raw)
    task_id = str(line.get("task_id", f"<line {index}>"))
    unknown = sorted(set(line) - FROZEN_REQUIRED_FIELDS - FROZEN_OPTIONAL_FIELDS)
    if unknown:
        raise TaskFileError(f"task {task_id}: unknown field(s) {', '.join(unknown)}")
    missing = sorted(FROZEN_REQUIRED_FIELDS - set(line))
    if missing:
        raise TaskFileError(f"task {task_id}: missing field(s) {', '.join(missing)}")
    if line["set"] != set_name:
        raise TaskFileError(f"task {task_id}: it belongs to set {line['set']!r}, not {set_name!r}")
    task_class = line["class"]
    if task_class not in TASK_CLASSES:
        raise TaskFileError(f"task {task_id}: unknown class {task_class!r}")
    gold = gold_by_task.get(task_id)
    if not isinstance(gold, dict) or not isinstance(
        cast("dict[str, Any]", gold).get("gold_sha256"), str
    ):
        raise TaskFileError(f"task {task_id} has no gold pin in gold/manifest.json")
    scorer = _mapping(line["scorer"], "scorer", task_id)
    if set(scorer) - _SCORER_KEYS or "id" not in scorer:
        raise TaskFileError(f"task {task_id}: scorer must be an object with id and options only")
    options_raw = scorer.get("options", {})
    if not isinstance(options_raw, dict):
        raise TaskFileError(f"task {task_id}: scorer.options is not an object")
    options = cast("dict[str, JsonValue]", options_raw)
    request_raw = _mapping(line["budget"], "budget", task_id)
    bad_budget = sorted(set(request_raw) - _BUDGET_KEYS)
    if bad_budget or frozenset(request_raw) != _BUDGET_KEYS:
        raise TaskFileError(
            f"task {task_id}: budget must hold exactly {', '.join(sorted(_BUDGET_KEYS))}"
        )
    request = TaskRequest(
        exec_wall_sec=_positive_number(request_raw["exec_wall_sec"], "exec_wall_sec", task_id),
        llm_calls_max=int(_positive_number(request_raw["llm_calls_max"], "llm_calls_max", task_id)),
        primitive_calls=int(
            _positive_number(request_raw["primitive_calls"], "primitive_calls", task_id)
        ),
    )
    class_budget = budgets.for_class(str(task_class))
    budget = class_budget.model_copy(
        update={"wall_sec": min(float(class_budget.wall_sec), request.exec_wall_sec)}
    )
    shape_raw = line["answer_shape"]
    if not isinstance(shape_raw, dict):
        raise TaskFileError(f"task {task_id}: answer_shape is not an object")
    answer_shape = cast("dict[str, JsonValue]", shape_raw)
    seen = line.get("seen_template")
    labels = line.get("labels_as_stored")
    if seen is not None and not isinstance(seen, bool):
        raise TaskFileError(f"task {task_id}: seen_template must be a boolean or null")
    if labels is not None and not isinstance(labels, bool):
        raise TaskFileError(f"task {task_id}: labels_as_stored must be a boolean or null")
    try:
        record = TaskRecord.model_validate(
            {
                "task_id": task_id,
                "template_id": line["template_id"],
                "task_class": task_class,
                "text_en": line["text_en"],
                "text_ja": line["text_ja"],
                "params": line["params"],
                "gold_ref": cast("dict[str, Any]", gold)["gold_sha256"],
                "scorer": scorer["id"],
                "budget": budget.model_dump(mode="json"),
                "difficulty": line.get("difficulty"),
            }
        )
    except ValidationError as exc:
        raise TaskFileError(
            f"task {task_id}: not a valid task record ({exc.error_count()} errors)"
        ) from exc
    return FrozenTask(
        record=record,
        set_name=set_name,
        scorer_options=dict(options),
        answer_shape=dict(answer_shape),
        request=request,
        seen_template=seen,
        labels_as_stored=labels,
    )


# ------------------------------------------------------------------------------------ the API
def load_task_set(name: str, p8_dir: Path, budgets: BudgetProfile) -> LoadedTaskSet:
    """Load ``<p8_dir>/tasks/<name>.jsonl`` (verified, strict; see the module docstring).

    Raises :class:`TaskFileError` for a missing file, a digest mismatch, an unknown or missing
    field, a missing gold pin, a class that does not exist or a duplicate task id.
    """
    tasks_dir = p8_dir / "tasks"
    path = tasks_dir / f"{name}.jsonl"
    if not path.is_file():
        raise TaskFileError(f"no task file {path.name} (expected under data/reports/p8/tasks)")
    file_sha = _sha256_file(path)
    manifest_path = tasks_dir / "manifest.json"
    manifest_sha = _check_pins(tasks_dir, path, manifest_path, file_sha)
    gold_manifest_path = p8_dir / "gold" / "manifest.json"
    gold_manifest = _json_object(gold_manifest_path, "gold manifest")
    _check_gold_pins(gold_manifest, path, file_sha, manifest_sha)
    by_task = gold_manifest.get("gold_by_task", {})
    if not isinstance(by_task, dict):
        raise TaskFileError("gold/manifest.json has no gold_by_task object")
    tasks: list[FrozenTask] = []
    seen_ids: set[str] = set()
    for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not text.strip():
            continue
        try:
            raw = cast("object", json.loads(text))
        except ValueError as exc:
            raise TaskFileError(f"line {number} of {path.name} is not valid JSON") from exc
        task = _parse_line(
            raw,
            index=number,
            gold_by_task=cast("dict[str, Any]", by_task),
            budgets=budgets,
            set_name=name,
        )
        if task.task_id in seen_ids:
            raise TaskFileError(f"task id {task.task_id} appears twice in {path.name}")
        seen_ids.add(task.task_id)
        tasks.append(task)
    if not tasks:
        raise TaskFileError(f"{path.name} holds no task")
    return LoadedTaskSet(
        name=name,
        tasks=tuple(tasks),
        file_sha256=file_sha,
        manifest_sha256=manifest_sha,
        gold_manifest_sha256=_sha256_file(gold_manifest_path),
    )
