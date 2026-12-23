"""The run directory of a CaSP run and the replay of its stored policies (ADR-0024 D-5, D-13).

``<runs_dir>/casp-<run_id>/`` (``Settings.runs_dir`` is ``data/runs``) holds local operational
files, the class that invariant 14 exempts from the URI rule: **no absolute path and no secret in
any record the runtime writes** (policy sources are model text and are stored verbatim, because
the ``policy_id`` is the sha256 of the source).

::

    manifest.json              pins (ManifestPins) and the execution config (a resume must match)
    tasks.jsonl                the TaskRecord lines of the run
    cells/<task>__c<n>.policy  the generated programs (suffix .policy: never importable)
    traces/<task>.jsonl        append-only, fsynced TraceEvent journal (JsonlTraceSink)
    results/<task>.json        the PolicyResult as canonical JSON bytes (immutable once written)
    costs.jsonl                one usage record per task (append-only)
    STOP                       the kill switch: checked before every primitive call

:func:`replay_run` re-executes every stored cell against the pinned environment with NO model call
and compares ``PolicyResult.result_digest()`` with the stored result; a differing pin refuses the
replay and names the pin. Results that depend on the clock (a STOP, a wall-clock deadline) are
skipped with a reason.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from robosearch.casp.lang import RunLimits, ValidatorLimits
from robosearch.casp.runtime import RunSummary, execute_policy, interpreter_version
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_trace import JsonlTraceSink, TraceRecorder, read_trace
from robosearch.casp.sdk import SdkEnv
from robosearch.schemas import (
    TASK_ID_PATTERN,
    Budget,
    ManifestPins,
    ObjectiveIntent,
    PolicyResult,
    SearchObjective,
    TaskRecord,
    TraceEvent,
    canonical_json_bytes,
)

__all__ = [
    "EnvFactory",
    "ExecutionConfig",
    "ReplayEnv",
    "ReplayOutcome",
    "ReplayRefusedError",
    "ReplayReport",
    "ResumeMismatchError",
    "RunDirError",
    "RunDirectory",
    "RunManifest",
    "build_pins",
    "diff_pins",
    "objective_event_data",
    "objective_from_task",
    "objective_from_trace",
    "replay_run",
]

_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$")
_TASK_ID_RE: Final[re.Pattern[str]] = re.compile(TASK_ID_PATTERN)
MANIFEST_FORMAT: Final[str] = "casp-run-manifest-v1"
_INTENT_OF_CLASS: Final[Mapping[str, ObjectiveIntent]] = {
    "T1": "lookup",
    "T2": "aggregate",
    "T3": "compare",
    "T4": "counterfactual",
    "T5": "curate",
    "T6": "multi_hop",
    "T7": "coverage",
    "T8": "other",
}


class RunDirError(RuntimeError):
    """A run directory operation was refused (bad id, immutable file, missing record)."""


class ResumeMismatchError(RunDirError):
    """The run directory was created with another pin (or task set); ``pin`` names it."""

    def __init__(self, pin: str, message: str | None = None) -> None:
        super().__init__(message or f"the stored manifest has another {pin}")
        self.pin = pin


class ReplayRefusedError(RunDirError):
    """A replay was refused because a pin of the environment differs; ``pin`` names it."""

    def __init__(self, pin: str, stored: object, actual: object) -> None:
        super().__init__(f"replay refused: pin {pin} differs (stored {stored!r}, now {actual!r})")
        self.pin = pin
        self.stored = stored
        self.actual = actual


# ------------------------------------------------------------------------------------ manifest
class ExecutionConfig(BaseModel):
    """The limits a replay must reuse (validator limits, interpreter limits, default budget)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    validator: dict[str, int]
    run_limits: dict[str, int | float]
    default_budget: Budget

    @classmethod
    def of(
        cls, validator: ValidatorLimits, run_limits: RunLimits, default_budget: Budget
    ) -> ExecutionConfig:
        return cls(
            validator=asdict(validator),
            run_limits=asdict(run_limits),
            default_budget=default_budget,
        )

    def validator_limits(self) -> ValidatorLimits:
        return ValidatorLimits(**self.validator)

    def interpreter_limits(self) -> RunLimits:
        values: dict[str, int | float] = {**asdict(RunLimits()), **self.run_limits}
        return RunLimits(**values)  # type: ignore[arg-type]


class RunManifest(BaseModel):
    """``manifest.json``: no paths, no secrets, no wall-clock time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format: Literal["casp-run-manifest-v1"] = "casp-run-manifest-v1"
    run_id: str
    pins: ManifestPins
    execution: ExecutionConfig


def diff_pins(stored: ManifestPins, actual: ManifestPins) -> str | None:
    """The name of the first pin (in schema order) that differs, or ``None``."""
    for name in ManifestPins.model_fields:
        if getattr(stored, name) != getattr(actual, name):
            return name
    return None


def build_pins(
    env: SdkEnv,
    *,
    registry_sha256: str,
    prompt_version: str,
    model_id: str,
    options_sha256: str,
    partition_id: str,
    embedder_device: str = "cpu",
    model_revision: str | None = None,
    seed: int | None = None,
) -> ManifestPins:
    """The pins of ``env``'s corpus plus the generator-side pins the caller supplies.

    The episode snapshot count and digest come from the env, the interpreter pin from the sources
    of ``casp/lang``; ``seed`` defaults to the env seed.
    """
    return ManifestPins(
        index_manifest_hash=env.pins.index_manifest_hash,
        catalog_run_id=env.pins.catalog_run_id,
        corpus_fingerprint=env.pins.corpus_fingerprint,
        episode_snapshot_count=env.snapshot.count,
        episode_snapshot_sha256=env.snapshot.sha256,
        registry_sha256=registry_sha256,
        interpreter_version=interpreter_version(),
        prompt_version=prompt_version,
        model_id=model_id,
        model_revision=model_revision,
        options_sha256=options_sha256,
        embedder_device=embedder_device,
        seed=env.seed if seed is None else seed,
        partition_id=partition_id,
    )


# ----------------------------------------------------------------------------- objective records
def objective_event_data(objective: SearchObjective) -> dict[str, JsonValue]:
    """The ``data`` of the ``objective`` trace event: everything a replay needs."""
    return {
        "question": objective.question,
        "intent": objective.intent,
        "params": dict(objective.params),
    }


def objective_from_trace(events: Sequence[TraceEvent]) -> SearchObjective | None:
    """The objective recorded by the first ``objective`` event, if any."""
    for event in events:
        if event.event == "objective":
            try:
                return SearchObjective.model_validate(event.data)
            except ValidationError:
                return None
    return None


def objective_from_task(task: TaskRecord, language: Literal["en", "ja"] = "en") -> SearchObjective:
    """The objective of a task record in ``language``."""
    return SearchObjective(
        question=task.text_en if language == "en" else task.text_ja,
        intent=_INTENT_OF_CLASS[task.task_class],
        params=dict(task.params),
    )


# --------------------------------------------------------------------------------------- files
def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _cut_torn_line(path: Path) -> None:
    if not path.is_file():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    with path.open("r+b") as handle:
        handle.truncate(data.rfind(b"\n") + 1)
        handle.flush()
        os.fsync(handle.fileno())


def _append_jsonl(path: Path, obj: Mapping[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _cut_torn_line(path)
    with path.open("ab") as handle:
        handle.write(canonical_json_bytes(dict(obj)) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, JsonValue]]:
    if not path.is_file():
        return []
    out: list[dict[str, JsonValue]] = []
    for line in path.read_text(encoding="utf-8").split("\n")[:-1]:  # the last piece is torn/empty
        if line.strip():
            out.append(json.loads(line))
    return out


def _check_task_id(task_id: str) -> str:
    if not _TASK_ID_RE.match(task_id):
        raise RunDirError(f"invalid task id {task_id[:40]!r}")
    return task_id


class RunDirectory:
    """``<runs_dir>/casp-<run_id>/``: create or resume, and every record of a run."""

    def __init__(self, path: Path, manifest: RunManifest) -> None:
        self._path = path
        self._manifest = manifest

    # ------------------------------------------------------------------ open and create
    @staticmethod
    def path_of(runs_dir: Path, run_id: str) -> Path:
        if not _RUN_ID_RE.match(run_id):
            raise RunDirError(f"invalid run id {run_id[:40]!r}")
        return runs_dir / f"casp-{run_id}"

    @classmethod
    def create(
        cls, runs_dir: Path, run_id: str, *, pins: ManifestPins, execution: ExecutionConfig
    ) -> RunDirectory:
        """Create the directory and ``manifest.json``, or resume an existing run.

        A resume with other pins or another execution config raises ``ResumeMismatchError`` naming
        the first differing pin (nothing is changed).
        """
        path = cls.path_of(runs_dir, run_id)
        manifest = RunManifest(run_id=run_id, pins=pins, execution=execution)
        manifest_path = path / "manifest.json"
        if manifest_path.is_file():
            stored = cls._read_manifest(manifest_path)
            if stored.run_id != run_id:
                raise ResumeMismatchError("run_id")
            pin = diff_pins(stored.pins, pins)
            if pin is not None:
                raise ResumeMismatchError(pin)
            if stored.execution != execution:
                raise ResumeMismatchError("execution")
            return cls(path, stored)
        for sub in ("cells", "traces", "results"):
            (path / sub).mkdir(parents=True, exist_ok=True)
        _write_atomic(manifest_path, canonical_json_bytes(manifest.model_dump(mode="json")) + b"\n")
        return cls(path, manifest)

    @classmethod
    def open(cls, runs_dir_or_path: Path, run_id: str | None = None) -> RunDirectory:
        """Open an existing run directory (by its path, or by ``runs_dir`` and ``run_id``)."""
        path = runs_dir_or_path if run_id is None else cls.path_of(runs_dir_or_path, run_id)
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            raise RunDirError("this directory holds no CaSP run manifest")
        return cls(path, cls._read_manifest(manifest_path))

    @staticmethod
    def _read_manifest(path: Path) -> RunManifest:
        try:
            return RunManifest.model_validate_json(path.read_bytes())
        except ValidationError as exc:
            raise RunDirError("the run manifest is not valid") from exc

    # ------------------------------------------------------------------ identity
    @property
    def path(self) -> Path:
        return self._path

    @property
    def manifest(self) -> RunManifest:
        return self._manifest

    @property
    def run_id(self) -> str:
        return self._manifest.run_id

    # ------------------------------------------------------------------ STOP
    @property
    def stop_path(self) -> Path:
        return self._path / "STOP"

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def request_stop(self) -> None:
        _write_atomic(self.stop_path, b"stop\n")

    def clear_stop(self) -> None:
        self.stop_path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ tasks
    def write_tasks(self, tasks: Sequence[TaskRecord]) -> None:
        """Write ``tasks.jsonl`` once; other tasks later raise ``ResumeMismatchError``."""
        data = b"".join(canonical_json_bytes(t.model_dump(mode="json")) + b"\n" for t in tasks)
        target = self._path / "tasks.jsonl"
        if target.is_file():
            if target.read_bytes() != data:
                raise ResumeMismatchError("tasks", "the stored task set differs")
            return
        _write_atomic(target, data)

    def read_tasks(self) -> tuple[TaskRecord, ...]:
        return tuple(
            TaskRecord.model_validate(line) for line in _read_jsonl(self._path / "tasks.jsonl")
        )

    # ------------------------------------------------------------------ cells
    def _cell_path(self, task_id: str, cell: int) -> Path:
        return self._path / "cells" / f"{_check_task_id(task_id)}__c{cell}.policy"

    def write_cell(self, task_id: str, cell: int, source: str) -> str:
        """Store the program of a cell (immutable) and return its ``policy_id`` (sha256)."""
        data = source.encode("utf-8")
        path = self._cell_path(task_id, cell)
        if path.is_file():
            if path.read_bytes() != data:
                raise RunDirError("a stored cell is immutable")
        else:
            _write_atomic(path, data)
        return hashlib.sha256(data).hexdigest()

    def read_cell(self, task_id: str, cell: int) -> str:
        path = self._cell_path(task_id, cell)
        if not path.is_file():
            raise RunDirError("no such cell")
        return path.read_text(encoding="utf-8")

    def cells_of(self, task_id: str) -> tuple[tuple[int, str], ...]:
        """``(cell, source)`` of the stored cells of a task, by cell number."""
        found: list[tuple[int, str]] = []
        prefix = f"{_check_task_id(task_id)}__c"
        for path in (self._path / "cells").glob(f"{prefix}*.policy"):
            number = path.name[len(prefix) : -len(".policy")]
            if number.isdigit():
                found.append((int(number), path.read_text(encoding="utf-8")))
        return tuple(sorted(found))

    # ------------------------------------------------------------------ traces
    def trace_sink(self, task_id: str) -> JsonlTraceSink:
        return JsonlTraceSink(self._path / "traces" / f"{_check_task_id(task_id)}.jsonl")

    def recorder(
        self, task_id: str, *, trace_id: str, clock: Callable[[], float] = time.monotonic
    ) -> TraceRecorder:
        """A recorder over the task's journal (``seq`` continues after the lines already there)."""
        return TraceRecorder(self.trace_sink(task_id), trace_id=trace_id, clock=clock)

    def read_trace(self, task_id: str) -> tuple[TraceEvent, ...]:
        return read_trace(self._path / "traces" / f"{_check_task_id(task_id)}.jsonl")

    # ------------------------------------------------------------------ results and costs
    def _result_path(self, task_id: str) -> Path:
        return self._path / "results" / f"{_check_task_id(task_id)}.json"

    def write_result(self, task_id: str, result: PolicyResult) -> None:
        """Store the final result of a task as canonical JSON bytes (immutable once written)."""
        data = canonical_json_bytes(result.model_dump(mode="json")) + b"\n"
        path = self._result_path(task_id)
        if path.is_file():
            if path.read_bytes() != data:
                raise RunDirError("a stored result is immutable")
            return
        _write_atomic(path, data)

    def read_result(self, task_id: str) -> PolicyResult | None:
        path = self._result_path(task_id)
        if not path.is_file():
            return None
        return PolicyResult.model_validate_json(path.read_bytes())

    def result_task_ids(self) -> tuple[str, ...]:
        return tuple(sorted(p.stem for p in (self._path / "results").glob("*.json")))

    def append_cost(self, task_id: str, usage: Mapping[str, int | float]) -> None:
        """Append one usage record (``costs.jsonl``)."""
        record: dict[str, JsonValue] = {"task_id": _check_task_id(task_id)}
        record.update(usage)
        _append_jsonl(self._path / "costs.jsonl", record)

    def read_costs(self) -> list[dict[str, JsonValue]]:
        return _read_jsonl(self._path / "costs.jsonl")

    def files(self) -> tuple[Path, ...]:
        """Every file under the directory (for scans in tests and the report)."""
        return tuple(sorted(p for p in self._path.rglob("*") if p.is_file()))


# ------------------------------------------------------------------------------------- replay
@dataclass(frozen=True)
class ReplayEnv:
    """What an environment factory returns: the env, its ACTUAL pins and extra primitives."""

    env: SdkEnv
    pins: ManifestPins
    primitives_extra: Mapping[str, Callable[..., object]] = field(default_factory=lambda: {})


EnvFactory = Callable[[ManifestPins, BudgetMeter], ReplayEnv]
"""``factory(stored_pins, meter)``: open the pinned environment with ``meter`` as the env's meter
and report the pins it actually has (the stored model-side pins may be copied)."""


@dataclass(frozen=True)
class ReplayOutcome:
    task_id: str
    status: Literal["match", "mismatch", "skipped"]
    stored_digest: str | None
    replay_digest: str | None
    reason: str | None = None
    stats: RunSummary | None = None


@dataclass(frozen=True)
class ReplayReport:
    outcomes: tuple[ReplayOutcome, ...]

    @property
    def matches(self) -> int:
        return sum(1 for o in self.outcomes if o.status == "match")

    @property
    def mismatches(self) -> tuple[ReplayOutcome, ...]:
        return tuple(o for o in self.outcomes if o.status == "mismatch")

    @property
    def skipped(self) -> tuple[ReplayOutcome, ...]:
        return tuple(o for o in self.outcomes if o.status == "skipped")

    @property
    def ok(self) -> bool:
        """Every replayable result reproduced its digest (and at least one was compared)."""
        return self.matches > 0 and not self.mismatches


def _skip_reason(result: PolicyResult, events: Sequence[TraceEvent]) -> str | None:
    if result.policy_id is None or result.fell_back:
        return "the result is a fallback answer: there is no policy to replay"
    if result.termination_reason == "stopped":
        return "the run was stopped by a STOP file: the stop point is not replayable"
    if result.abandoned_calls:
        return "a primitive was abandoned at the deadline: the outcome depends on the clock"
    for event in events:
        if event.event == "stop" and event.data.get("budget_kind") == "wall_sec":
            return "the run ended at the wall-clock deadline: the outcome depends on the clock"
    return None


def replay_run(
    run_dir: RunDirectory | Path,
    *,
    env_factory: EnvFactory,
    clock: Callable[[], float] = time.monotonic,
) -> ReplayReport:
    """Re-execute every stored cell against the pinned environment and compare result digests.

    No model is called. The first environment the factory builds is checked against the stored
    manifest BEFORE any policy runs: a differing pin raises ``ReplayRefusedError`` naming it.
    """
    directory = run_dir if isinstance(run_dir, RunDirectory) else RunDirectory.open(run_dir)
    manifest = directory.manifest
    execution = manifest.execution
    tasks = {t.task_id: t for t in directory.read_tasks()}
    outcomes: list[ReplayOutcome] = []
    checked = False
    for task_id in directory.result_task_ids():
        stored = directory.read_result(task_id)
        if stored is None:
            continue
        events = directory.read_trace(task_id)
        reason = _skip_reason(stored, events)
        if reason is not None:
            outcomes.append(ReplayOutcome(task_id, "skipped", stored.result_digest(), None, reason))
            continue
        source = next(
            (s for _, s in directory.cells_of(task_id) if _sha(s) == stored.policy_id), None
        )
        if source is None:
            outcomes.append(
                ReplayOutcome(
                    task_id, "skipped", stored.result_digest(), None, "the stored cell is missing"
                )
            )
            continue
        task = tasks.get(task_id)
        objective = objective_from_trace(events) or (
            objective_from_task(task) if task is not None else None
        )
        if objective is None:
            outcomes.append(
                ReplayOutcome(task_id, "skipped", stored.result_digest(), None, "no objective")
            )
            continue
        budget = task.budget if task is not None else execution.default_budget
        meter = BudgetMeter(budget, clock=clock)
        replay_env = env_factory(manifest.pins, meter)
        if not checked:
            pin = diff_pins(manifest.pins, replay_env.pins)
            if pin is not None:
                raise ReplayRefusedError(
                    pin, getattr(manifest.pins, pin), getattr(replay_env.pins, pin)
                )
            checked = True
        elif diff_pins(manifest.pins, replay_env.pins) is not None:
            pin = diff_pins(manifest.pins, replay_env.pins) or "pins"
            raise ReplayRefusedError(pin, getattr(manifest.pins, pin), None)
        run = execute_policy(
            source,
            objective,
            env=replay_env.env,
            budget=budget,
            limits=execution.interpreter_limits(),
            validator_limits=execution.validator_limits(),
            primitives_extra=replay_env.primitives_extra,
        )
        digest = run.result.result_digest()
        same = digest == stored.result_digest()
        outcomes.append(
            ReplayOutcome(
                task_id,
                "match" if same else "mismatch",
                stored.result_digest(),
                digest,
                None if same else "the result digest differs",
                run.stats,
            )
        )
    return ReplayReport(tuple(outcomes))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
