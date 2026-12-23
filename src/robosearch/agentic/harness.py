"""The paired experiment harness of E1 (ADR-0023 addendum A-21): tasks, arms, pairing, reveal.

For each of the N task instances (a fresh scene from the Phase 6 sampler):

1. **tasks.jsonl** (scene specification, ``params_sha256``, instance id) is written and its sha256
   recorded in the run manifest BEFORE any model call; the scene of instance ``i`` is drawn with
   ``SeedSequence(7001, spawn_key=(10, i))`` and redrawn on a collision with a corpus digest
   (guard 1; the draw count is recorded);
2. arms **N** and **T** run in the order drawn with ``SeedSequence(7001, spawn_key=(11, i))``, each
   from an empty history (no memory crosses instances), through ``agentic.loop`` with a per-turn
   journal (a killed run resumes) and a request recorder (the leakage audit's input);
3. the harness publishes the trace record (atomic, ``storage.agent_store``) and ONLY THEN reveals
   the sealed outcomes of its attempts through the injected ``OutcomeVault`` (A-18 rule 2), adding
   the ``reveal`` block; the loop and the toolbox never get the vault;
4. arm **S** (the scene's scripted controller, physics only) is run and revealed after both agent
   arms of the pair.

Infrastructure failures are failures of the attempt WORKER only (crash, deadline, unreadable result,
a missing sealed outcome; A-37 item 3). They are re-run once; a ``(task, arm)`` that fails again
excludes the pair from all three arms (``excluded.jsonl``). Arm S is a physics-only worker and
follows the same rule. A **provider** error is never an exclusion: one that must stop the run
(ledger down, key missing, retired model, a rate limit or transient failure after the provider's
retries; :func:`robosearch.agentic.failures.stops_run`) raises
``RunStopped("provider_unavailable")`` (resumable, exit 6, nothing excluded and nothing recorded);
a paid error that does not stop the run becomes a failed turn inside the loop. Model-behaviour
failures are not infrastructure failures.

A resume (``--resume`` or a second harness over the same run directory) refuses a run whose
manifest holds another ``prompt_set_sha256`` or ``partition_id``
(:class:`ResumeMismatchError`, A-36).
The manifest is written BEFORE ``tasks.jsonl`` (both atomic): a crash between them leaves a manifest
that froze the digest, and the next call finishes the write or refuses a task set that differs.

Kill switches (all before a live model turn, all resumable): the ``STOP`` file of the run
directory, ``max_usd``, ``max_total_calls``; and the pre-registered stop after the first
``check_after_pairs`` completed pairs (invalid-call rate, cost multiple). **No effect peeking**:
nothing here computes a success rate; the summary holds counts, cost and invalid-call rates only.

Operational files under ``run_dir`` (local-only, no absolute paths or secrets, invariant 14):
``manifest.json``, ``tasks.jsonl``, ``journal/``, ``requests/``, ``costs.jsonl``,
``reference.jsonl``, ``infra_failures.jsonl``, ``excluded.jsonl``, ``audit.jsonl``, ``STOP``. The
``.jsonl`` files are append-only and repaired on append (a torn final line is cut) and read
tolerantly (a torn final line is ignored).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, cast, runtime_checkable

import numpy as np
from pydantic import JsonValue

from robosearch.agentic.audit import AuditFinding, audit_stream, outcome_terms
from robosearch.agentic.base import (
    AgentTask,
    AgentToolbox,
    AttemptInfrastructureError,
    AttemptRunner,
    OutcomeVault,
)
from robosearch.agentic.config import PRE_REGISTERED_STOPS, AgentConfig, prompt_set_sha256
from robosearch.agentic.journal import (
    JsonlRequestRecorder,
    JsonlTurnJournal,
    read_request_stream,
)
from robosearch.agentic.loop import (
    EpisodeStats,
    InitialFrameSource,
    RunStopped,
    run_agent_episode,
)
from robosearch.agentic.stats import rng_for
from robosearch.providers.base import ERAgentReasoner
from robosearch.schemas.er import (
    AgentArm,
    ERAgentTraceRecord,
    ERPartition,
    canonical_json_bytes,
)
from robosearch.schemas.errors import BudgetExceededError, ProviderError
from robosearch.sim.attempt import AttemptScene, draw_scene
from robosearch.storage.agent_store import (
    LakeRoot,
    read_agent_trace,
    reveal_trace,
    write_agent_trace,
)

__all__ = [
    "MANIFEST_SCHEMA",
    "PRE_REGISTERED_STOPS",
    "AgentExperiment",
    "ReferenceRunner",
    "ResumeMismatchError",
    "RunSummary",
    "SceneDrawer",
    "check_run_manifest",
    "pre_registered_stop",
]

MANIFEST_SCHEMA: Final[str] = "er-agent-run-v1"
SceneDrawer = Callable[[str, str, np.random.Generator], AttemptScene]
ToolboxFactory = Callable[[AgentTask, AgentArm], AgentToolbox]


class DrawExhaustedError(RuntimeError):
    """No fresh scene after ``max_scene_redraws`` redraws (the sampler keeps hitting the corpus)."""


class ResumeMismatchError(ValueError):
    """A resume with another prompt set or partition than the run's manifest records (A-36)."""


@runtime_checkable
class ReferenceRunner(Protocol):
    """Arm S: runs the scene's scripted controller (physics only) and returns its attempt key."""

    def run_reference(self, task: AgentTask) -> str: ...


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Counts, cost and invalid-call rates of a run (never a success rate: no effect peeking)."""

    status: Literal["prepared", "running", "complete", "stopped"]
    stop_reason: str | None
    pairs_total: int
    pairs_done: int
    pairs_excluded: int
    episodes: int
    turns: int
    invalid_turns: int
    usd: float
    calls: int

    @property
    def invalid_call_rate(self) -> float | None:
        return None if self.turns == 0 else self.invalid_turns / self.turns


def check_run_manifest(
    manifest: Mapping[str, JsonValue], config: AgentConfig, partition_id: str
) -> None:
    """Refuse a manifest of another prompt set or partition (A-36 item 1).

    Raises:
        ResumeMismatchError: ``prompt_set_sha256`` or ``partition_id`` differ from the current ones.
    """
    if manifest.get("prompt_set_sha256") != prompt_set_sha256(config):
        raise ResumeMismatchError(
            "the run's manifest holds another prompt set (prompt_set_sha256): a changed prompt is "
            "a new run id and a new partition (A-36)"
        )
    if manifest.get("partition_id") != partition_id:
        raise ResumeMismatchError(
            "the run's manifest holds another partition_id: a changed model or option set is a "
            "new run id (A-36)"
        )


def pre_registered_stop(
    *,
    turns: int,
    invalid_turns: int,
    usd: float,
    pairs: int,
    estimate_usd_per_pair: float,
    max_invalid_call_rate: float,
    max_cost_multiple: float,
) -> str | None:
    """The reason of the pre-registered stop after the first pairs, else ``None`` (A-21 (a)).

    ``invalid_call_rate`` when invalid turns exceed ``max_invalid_call_rate`` of all model turns,
    ``cost_multiple`` when the mean cost per pair exceeds ``max_cost_multiple`` times the dry-run
    estimate. There is no stopping on efficacy.
    """
    if turns > 0 and invalid_turns / turns > max_invalid_call_rate:
        return "invalid_call_rate"
    if pairs > 0 and usd / pairs > max_cost_multiple * estimate_usd_per_pair:
        return "cost_multiple"
    return None


def _canonical(obj: Mapping[str, JsonValue]) -> bytes:
    return canonical_json_bytes(dict(obj)) + b"\n"


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _cut_torn_line(path: Path) -> None:
    """Truncate ``path`` to its last complete line (a kill mid-write leaves a partial one)."""
    if not path.is_file():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    with path.open("r+b") as handle:
        handle.truncate(data.rfind(b"\n") + 1)
        handle.flush()
        os.fsync(handle.fileno())


def _append_line(path: Path, obj: Mapping[str, JsonValue]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _cut_torn_line(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(obj), sort_keys=True, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_lines(path: Path) -> list[dict[str, JsonValue]]:
    if not path.is_file():
        return []
    out: list[dict[str, JsonValue]] = []
    # the part after the last line end is a torn write (never a record)
    for line in path.read_text(encoding="utf-8").split("\n")[:-1]:
        if line.strip():
            out.append(cast("dict[str, JsonValue]", json.loads(line)))
    return out


class _Gate:
    """The kill switch asked before every live model turn."""

    def __init__(self, run: AgentExperiment) -> None:
        self._run = run

    def check(self) -> str | None:
        return self._run.stop_reason_now()


class AgentExperiment:
    """One run of the paired E1 experiment over injected ports (see the module docstring)."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        run_id: str,
        run_dir: Path,
        lake: LakeRoot,
        partition: ERPartition,
        reasoner: ERAgentReasoner,
        runner: AttemptRunner,
        reference_runner: ReferenceRunner,
        vault: OutcomeVault,
        initial_frames: InitialFrameSource,
        toolbox_factory: ToolboxFactory,
        corpus_digests: Collection[str] = (),
        corpus_info: Mapping[str, JsonValue] | None = None,
        estimate_usd_per_pair: float | None = None,
        max_usd: float | None = None,
        max_total_calls: int | None = None,
        spent_usd: Callable[[], float] | None = None,
        draw: SceneDrawer = draw_scene,
    ) -> None:
        self._config = config
        self._run_id = run_id
        self._dir = run_dir
        self._lake = lake
        self._partition = partition
        self._reasoner = reasoner
        self._runner = runner
        self._reference = reference_runner
        self._vault = vault
        self._initial = initial_frames
        self._toolboxes = toolbox_factory
        self._corpus = frozenset(corpus_digests)
        self._corpus_info: dict[str, JsonValue] = dict(corpus_info or {})
        self._estimate = (
            estimate_usd_per_pair
            if estimate_usd_per_pair is not None
            else config.budget.expected_usd_per_pair
        )
        self._max_usd = max_usd
        self._max_calls = max_total_calls
        self._ledger = spent_usd
        self._draw = draw
        self._current: tuple[str, str] | None = None  # (task_id, arm) of the running episode
        self._tasks: list[AgentTask] | None = None

    # ------------------------------------------------------------------------------- paths
    @property
    def run_dir(self) -> Path:
        return self._dir

    @property
    def stop_file(self) -> Path:
        return self._dir / "STOP"

    def _journal_path(self, task_id: str, arm: str) -> Path:
        return self._dir / "journal" / f"{task_id}__{arm}.jsonl"

    def _requests_path(self, task_id: str, arm: str) -> Path:
        return self._dir / "requests" / f"{task_id}__{arm}.jsonl"

    # ------------------------------------------------------------------------------- tasks
    def prepare_tasks(self) -> list[AgentTask]:
        """Write the manifest and ``tasks.jsonl`` (before any model call), or load them.

        A second call (a resume) re-reads the file, refuses it when its sha256 differs from the
        manifest's (the task set is frozen before the first paid call) and refuses a manifest of
        another prompt set or partition (:class:`ResumeMismatchError`). The manifest is written
        first; a crash before ``tasks.jsonl`` is finished by the next call.
        """
        if self._tasks is not None:
            return self._tasks
        path = self._dir / "tasks.jsonl"
        manifest = self._read_manifest()
        if manifest is not None:
            self._check_resume(manifest)
        if path.is_file():
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if manifest is None:
                self._recover_manifest(data, digest)
            elif manifest.get("tasks_sha256") != digest:
                raise ValueError("tasks.jsonl differs from the digest recorded in the manifest")
            self._tasks = [
                AgentTask.model_validate_json(line) for line in data.decode().splitlines() if line
            ]
            return self._tasks
        tasks, redraws = self._draw_tasks()
        data = b"".join(t.model_dump_json().encode("utf-8") + b"\n" for t in tasks)
        digest = hashlib.sha256(data).hexdigest()
        if manifest is None:
            self._write_manifest(self._new_manifest(digest, len(tasks), redraws))
        elif manifest.get("tasks_sha256") != digest:
            raise ValueError("the task set differs from the digest recorded in the manifest")
        _write_atomic(path, data)
        self._tasks = tasks
        return tasks

    def _new_manifest(
        self, tasks_sha256: str, n_tasks: int, redraws: Mapping[str, JsonValue]
    ) -> dict[str, JsonValue]:
        return {
            "schema": MANIFEST_SCHEMA,
            "run_id": self._run_id,
            "partition_id": self._partition.partition_id,
            "prompt_version": self._config.version,
            "prompt_set_sha256": prompt_set_sha256(self._config),
            "tasks_sha256": tasks_sha256,
            "n_tasks": n_tasks,
            "redraws": cast("JsonValue", dict(redraws)),
            "corpus": cast("JsonValue", self._corpus_info),
            "status": "prepared",
            "stop_reason": None,
            "stop_rules_checked": False,
        }

    def _recover_manifest(self, data: bytes, digest: str) -> None:
        """``tasks.jsonl`` without a manifest (a crash of an older write order): restartable only
        while nothing ran, else the run cannot be trusted and is refused."""
        ran = (self._dir / "costs.jsonl").is_file() or any((self._dir / "journal").glob("*.jsonl"))
        if ran:
            raise RuntimeError("the run directory has results but no manifest: refusing to resume")
        count = sum(1 for line in data.decode().splitlines() if line)
        redraws: dict[str, JsonValue] = {}
        try:
            drawn, found = self._draw_tasks()
            if b"".join(t.model_dump_json().encode("utf-8") + b"\n" for t in drawn) == data:
                redraws = found
        except DrawExhaustedError:
            pass
        self._write_manifest(self._new_manifest(digest, count, redraws))

    def _check_resume(self, manifest: Mapping[str, JsonValue]) -> None:
        check_run_manifest(manifest, self._config, self._partition.partition_id)

    def _draw_tasks(self) -> tuple[list[AgentTask], dict[str, JsonValue]]:
        exp = self._config.experiment
        tasks: list[AgentTask] = []
        redraws: dict[str, JsonValue] = {}
        for i in range(exp.n_tasks):
            scenario = exp.scenarios[i % len(exp.scenarios)]
            robot = exp.robots[i % len(exp.robots)]
            rng = rng_for(exp.scene_seed, (exp.scene_tag, i))
            attempt = 0
            while True:
                scene = self._draw(scenario, robot, rng)
                if (
                    scene.params_sha256() not in self._corpus
                    and scene.sampled_params_sha256() not in self._corpus
                ):
                    break
                attempt += 1
                if attempt > exp.max_scene_redraws:
                    raise DrawExhaustedError(f"instance {i}: every redraw collides with the corpus")
            task_id = f"t{i:03d}"
            if attempt:
                redraws[task_id] = attempt
            tasks.append(
                AgentTask.model_validate(
                    {
                        "task_id": task_id,
                        "instance_index": i,
                        "robot_model": scene.robot_model,
                        "task_type": scene.task_type,
                        "target_shape": scene.target_shape,
                        "goal_sentence": self._config.goal_sentence(
                            scene.task_type, scene.target_shape
                        ),
                        "params_sha256": scene.params_sha256(),
                        "scene": scene.to_json_object(),
                    }
                )
            )
        return tasks, redraws

    def arm_order(self, instance_index: int) -> tuple[AgentArm, AgentArm]:
        """``(first, second)``: N then T or T then N, drawn with tag 11 (A-24)."""
        exp = self._config.experiment
        draw = int(rng_for(exp.scene_seed, (exp.order_tag, instance_index)).integers(0, 2))
        return ("n", "t") if draw == 0 else ("t", "n")

    # ---------------------------------------------------------------------------- manifest
    def _manifest_path(self) -> Path:
        return self._dir / "manifest.json"

    def _read_manifest(self) -> dict[str, JsonValue] | None:
        path = self._manifest_path()
        if not path.is_file():
            return None
        return cast("dict[str, JsonValue]", json.loads(path.read_text(encoding="utf-8")))

    def _write_manifest(self, manifest: Mapping[str, JsonValue]) -> None:
        _write_atomic(self._manifest_path(), _canonical(manifest))

    def _update_manifest(self, **changes: JsonValue) -> None:
        manifest = self._read_manifest()
        if manifest is None:
            raise RuntimeError("the manifest is written by prepare_tasks first")
        manifest.update(changes)
        self._write_manifest(manifest)

    # ------------------------------------------------------------------------ bookkeeping
    def _costs(self) -> dict[tuple[str, str], dict[str, JsonValue]]:
        """The last cost line of every completed ``(task, arm)`` episode."""
        out: dict[tuple[str, str], dict[str, JsonValue]] = {}
        for line in _read_lines(self._dir / "costs.jsonl"):
            out[(str(line["task_id"]), str(line["arm"]))] = line
        return out

    def _current_journal_spend(self) -> tuple[float, int]:
        if self._current is None:
            return 0.0, 0
        usd, calls = 0.0, 0
        for entry in JsonlTurnJournal(self._journal_path(*self._current)).entries():
            if entry.usage is not None:
                usd += entry.usage.cost_usd
            if entry.usage is None or not entry.usage.cached:
                calls += 1
        return usd, calls

    def spent(self) -> tuple[float, int]:
        """``(usd, calls)`` of this run so far: finished episodes plus the running one."""
        done = self._costs()
        usd = sum(float(cast("float", v["usd"])) for v in done.values())
        calls = sum(int(cast("int", v["calls"])) for v in done.values())
        extra_usd, extra_calls = self._current_journal_spend()
        if self._current is not None and self._current in done:
            extra_usd, extra_calls = 0.0, 0
        return usd + extra_usd, calls + extra_calls

    def stop_reason_now(self) -> str | None:
        """Why the run must stop before the next model turn, else ``None``."""
        if self.stop_file.exists():
            return "stop_file"
        usd, calls = self.spent()
        if self._ledger is not None:
            usd = max(usd, self._ledger())
        if self._max_usd is not None and usd >= self._max_usd:
            return "max_usd"
        if self._max_calls is not None and calls >= self._max_calls:
            return "max_total_calls"
        return None

    def _failures(self, task_id: str, arm: str) -> int:
        return sum(
            1
            for line in _read_lines(self._dir / "infra_failures.jsonl")
            if line.get("task_id") == task_id and line.get("arm") == arm
        )

    def _excluded(self) -> set[str]:
        return {str(line["task_id"]) for line in _read_lines(self._dir / "excluded.jsonl")}

    def reference_outcomes(self) -> dict[str, dict[str, JsonValue]]:
        """Arm S: the revealed reference outcome of every finished task (by task id)."""
        return {str(line["task_id"]): line for line in _read_lines(self._dir / "reference.jsonl")}

    # ------------------------------------------------------------------------------- run
    def run(self, *, pairs: int | None = None, override_stop: bool = False) -> RunSummary:
        """Run (or resume) the first ``pairs`` pairs (all when ``None``) and return the counts.

        A stop is returned as a ``stopped`` summary (never raised) and is resumable, except the
        pre-registered stops (``invalid_call_rate``, ``cost_multiple``), which refuse to resume
        unless ``override_stop`` is given.
        """
        tasks = self.prepare_tasks()
        manifest = self._read_manifest() or {}
        previous = manifest.get("stop_reason")
        if (
            manifest.get("status") == "stopped"
            and isinstance(previous, str)
            and previous in PRE_REGISTERED_STOPS
            and not override_stop
        ):
            return self.summary()
        limit = len(tasks) if pairs is None else min(pairs, len(tasks))
        self._update_manifest(
            status="running", stop_reason=None, estimate_usd_per_pair=self._estimate
        )
        try:
            for task in tasks[:limit]:
                reason = self.stop_reason_now()
                if reason is not None:
                    raise RunStopped(reason)
                self._run_pair(task)
                self._check_pre_registered(tasks)
        except RunStopped as stop:
            self._update_manifest(status="stopped", stop_reason=stop.reason)
            return self.summary()
        done = self.summary()
        status = "complete" if done.pairs_done + done.pairs_excluded >= len(tasks) else "running"
        self._update_manifest(status=status, stop_reason=None)
        return self.summary()

    def _run_pair(self, task: AgentTask) -> None:
        if task.task_id in self._excluded():
            return
        for arm in self.arm_order(task.instance_index):
            if not self._run_arm(task, arm):
                self._exclude(task, arm)
                return
        if not self._run_reference(task):
            self._exclude(task, "s")

    def _exclude(self, task: AgentTask, arm: str) -> None:
        _append_line(
            self._dir / "excluded.jsonl",
            {"task_id": task.task_id, "arm": arm, "reason": "infrastructure"},
        )

    def _log_infra(self, task: AgentTask, arm: str, exc: BaseException) -> None:
        _append_line(
            self._dir / "infra_failures.jsonl",
            {"task_id": task.task_id, "arm": arm, "error_class": type(exc).__name__},
        )

    def _run_arm(self, task: AgentTask, arm: AgentArm) -> bool:
        """Run (or finish) one arm; ``False`` when its attempt worker failed once too often.

        Only an :class:`AttemptInfrastructureError` leads to an exclusion. A provider error that
        stops the run raises ``RunStopped("provider_unavailable")`` (resumable, nothing excluded);
        the non-stopping paid errors were already turned into failed turns by the loop.
        """
        limit = self._config.stops.max_infrastructure_failures
        while self._failures(task.task_id, arm) < limit:
            try:
                self._episode(task, arm)
            except AttemptInfrastructureError as exc:
                self._log_infra(task, arm, exc)
                continue
            except BudgetExceededError:
                raise RunStopped("budget_exceeded") from None
            except ProviderError:
                raise RunStopped("provider_unavailable") from None
            return True
        return False

    def _run_reference(self, task: AgentTask) -> bool:
        """Arm S, with the rule of the agent arms: one retry, then ``False`` (pair excluded)."""
        limit = self._config.stops.max_infrastructure_failures
        while self._failures(task.task_id, "s") < limit:
            try:
                self._finish_reference(task)
            except AttemptInfrastructureError as exc:
                self._log_infra(task, "s", exc)
                continue
            return True
        return False

    def _episode(self, task: AgentTask, arm: AgentArm) -> None:
        pid = self._partition.partition_id
        record = read_agent_trace(self._lake, pid, task.task_id, arm)
        if record is None:
            self._current = (task.task_id, arm)
            try:
                result = run_agent_episode(
                    task=task,
                    arm=arm,
                    config=self._config,
                    reasoner=self._reasoner,
                    toolbox=self._toolboxes(task, arm),
                    runner=self._runner,
                    initial_frames=self._initial,
                    partition=self._partition,
                    journal=JsonlTurnJournal(self._journal_path(task.task_id, arm)),
                    recorder=JsonlRequestRecorder(self._requests_path(task.task_id, arm)),
                    gate=_Gate(self),
                )
            finally:
                self._current = None
            # costs first: a kill between the two writes replays the journal and rewrites both
            self._write_costs(task.task_id, arm, result.stats)
            write_agent_trace(self._lake, result.record)
            record = result.record
        if record.reveal is None:
            try:
                record = reveal_trace(self._lake, record, self._vault)  # only after finish
            except KeyError:
                raise AttemptInfrastructureError("an attempt left no sealed outcome") from None
        self._audit(task, record)

    def _write_costs(self, task_id: str, arm: str, stats: EpisodeStats) -> None:
        calls = sum(1 for _ in self._paid_entries(task_id, arm))
        _append_line(
            self._dir / "costs.jsonl",
            {
                "task_id": task_id,
                "arm": arm,
                "usd": stats.usd,
                "calls": calls,
                "turns": stats.turns,
                "invalid_turns": stats.invalid_turns,
                "attempts": stats.attempts,
                "refused_calls": stats.refused_calls,
                "input_tokens": stats.input_tokens,
                "output_tokens": stats.output_tokens,
                "tool_calls": dict(stats.tool_calls),
            },
        )

    def _paid_entries(self, task_id: str, arm: str) -> Iterable[object]:
        for entry in JsonlTurnJournal(self._journal_path(task_id, arm)).entries():
            if entry.usage is None or not entry.usage.cached:
                yield entry

    def _finish_reference(self, task: AgentTask) -> None:
        """Arm S after both agent arms: run the scripted controller and reveal its outcome."""
        if task.task_id in self.reference_outcomes():
            return
        key = self._reference.run_reference(task)
        try:
            outcome = self._vault.reveal(key)
        except KeyError:
            raise AttemptInfrastructureError("the reference run left no sealed outcome") from None
        _append_line(
            self._dir / "reference.jsonl",
            {
                "task_id": task.task_id,
                "attempt_key": key,
                "task_success": outcome.task_success,
                "failure_mode": outcome.failure_mode.value,
                "duration_sec": outcome.duration_sec,
            },
        )

    # --------------------------------------------------------------------------- the audit
    def _audit(self, task: AgentTask, record: ERAgentTraceRecord) -> None:
        if record.reveal is None:
            return
        lines = read_request_stream(self._requests_path(task.task_id, record.arm))
        findings = audit_stream(
            lines,
            task_id=task.task_id,
            arm=record.arm,
            identity_terms={task.params_sha256, *(a.attempt_key for a in record.attempts)},
            outcome_term_set=outcome_terms(r.failure_mode.value for r in record.reveal),
            stems=self._config.audit.stems,
        )
        if findings:
            self._log_findings(findings)
            raise RunStopped("leakage_audit")  # the first violation stops the run (A-21)

    def _log_findings(self, findings: Sequence[AuditFinding]) -> None:
        for f in findings:
            _append_line(
                self._dir / "audit.jsonl",
                {
                    "task_id": f.task_id,
                    "arm": f.arm,
                    "turn": f.turn,
                    "kind": f.kind,
                    "term": f.term,
                },
            )

    # ------------------------------------------------------------------ pre-registered stop
    def _pairs_done(self, tasks: Sequence[AgentTask]) -> list[AgentTask]:
        costs = self._costs()
        excluded = self._excluded()
        reference = self.reference_outcomes()
        return [
            t
            for t in tasks
            if t.task_id not in excluded
            and (t.task_id, "n") in costs
            and (t.task_id, "t") in costs
            and t.task_id in reference
        ]

    def _check_pre_registered(self, tasks: Sequence[AgentTask]) -> None:
        manifest = self._read_manifest() or {}
        stops = self._config.stops
        if manifest.get("stop_rules_checked") is True:
            return
        done = self._pairs_done(tasks)
        if len(done) < stops.check_after_pairs:
            return
        first = done[: stops.check_after_pairs]
        costs = self._costs()
        turns = invalid = 0
        usd = 0.0
        for task in first:
            for arm in ("n", "t"):
                line = costs[(task.task_id, arm)]
                turns += int(cast("int", line["turns"]))
                invalid += int(cast("int", line["invalid_turns"]))
                usd += float(cast("float", line["usd"]))
        self._update_manifest(stop_rules_checked=True)
        reason = pre_registered_stop(
            turns=turns,
            invalid_turns=invalid,
            usd=usd,
            pairs=len(first),
            estimate_usd_per_pair=self._estimate,
            max_invalid_call_rate=stops.max_invalid_call_rate,
            max_cost_multiple=stops.max_cost_multiple,
        )
        if reason is not None:
            raise RunStopped(reason)

    # ------------------------------------------------------------------------------ summary
    def summary(self) -> RunSummary:
        """Counts, cost and invalid-call rates so far (no success rate)."""
        manifest = self._read_manifest() or {}
        tasks = self.prepare_tasks()
        costs = self._costs()
        excluded = self._excluded()
        counted = [v for (task_id, _), v in costs.items() if task_id not in excluded]
        status = str(manifest.get("status", "prepared"))
        reason = manifest.get("stop_reason")
        return RunSummary(
            status=cast("Literal['prepared', 'running', 'complete', 'stopped']", status),
            stop_reason=reason if isinstance(reason, str) else None,
            pairs_total=len(tasks),
            pairs_done=len(self._pairs_done(tasks)),
            pairs_excluded=len(excluded),
            episodes=len(counted),
            turns=sum(int(cast("int", v["turns"])) for v in counted),
            invalid_turns=sum(int(cast("int", v["invalid_turns"])) for v in counted),
            usd=sum(float(cast("float", v["usd"])) for v in counted),
            calls=sum(int(cast("int", v["calls"])) for v in counted),
        )
