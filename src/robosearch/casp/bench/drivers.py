"""The system drivers B1, B4 and P of the evaluation (ADR-0024 D-9, D-13; task P8-B3a, P8-G1a glue).

Each system is a pair of callables that ``cli_casp`` registers in ``SYSTEM_PREPARE`` and
``SYSTEM_DRIVERS`` (the interface of ``casp/session.py``): a ``prepare_*`` that validates the
inputs of the system and names its generator-side identity (:class:`GeneratorPins`) BEFORE the
corpus opens, and a ``run_*`` that executes the tasks of the :class:`DriverContext` that have no
stored result yet. System O stays in ``cli_casp``.

One shared harness (:func:`drive`) does everything the systems have in common, so that no system
gets a different loop: resume per task (a stored result is skipped), the STOP file between tasks,
one :class:`BudgetMeter` per task (the wall clock covers generation and execution), the trace
journal, the stored result and cost record, and the stop of the WHOLE run when a worker thread of
a primitive abandoned at its deadline still runs (the orchestrator and the index are not
thread-safe): the run then ends with ``DriverReport(stopped=True, abandoned_threads=n)`` and
``cli_casp`` exits with the resumable ``EXIT_INCOMPLETE``, exactly as for the oracle driver.

* **B1** answers with the existing path (``b1.py``). No model.
* **B4** runs the same primitives as one-call-per-turn tools (``b4.py``) through a
  ``StructuredLLM`` (the ``structured_llm`` of the context, or the ``policy_generator`` wrapped by
  :class:`~robosearch.casp.bench.b4.PolicyJsonLLM`: the same weights as P).
* **P** runs the generator loop of ``casp/generate.py`` (mode M1, at most two repair rounds); a
  task that ends without a usable result is answered by B1 and marked ``fell_back``. The ablations
  ``A1`` (workspace off: the observation carries full rows instead of summaries) and ``A8`` (repair
  off: no repair round) are options of P; they are part of the generation options that go into the
  options hash, so a run with an ablation has another partition id (the CaSP rule), and they are
  accepted on ``casp-dev`` only (checked by ``cli_casp``).

The orchestrator, reranker and embedders come from the one session of the run, so B1, B4 and P
search through the same configuration (D-13). What is only exercised with the mock tier in the
tests: the real local generator (``MlxPolicyGenerator``) and the real corpus; nothing here knows
which tier a provider is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal

from pydantic import JsonValue

from robosearch.casp.bench.b1 import b1_answer
from robosearch.casp.bench.b4 import (
    B4_PROMPT_VERSION,
    B4Options,
    PolicyJsonLLM,
    b4_pins,
    load_b4_prompt,
    solve_task_b4,
)
from robosearch.casp.generate import REPAIR_TEXT_VERSION, LoopOptions, solve_task
from robosearch.casp.registry import RegistryError, load_prompt, load_registry
from robosearch.casp.repair import RepairAdvisor
from robosearch.casp.runtime import wait_for_abandoned
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_result import failure_result
from robosearch.casp.runtime_trace import TraceRecorder
from robosearch.casp.sdk import SdkEnv
from robosearch.casp.session import DriverContext, DriverReport, GeneratorPins, PrepareRequest
from robosearch.casp.workspace import Workspace
from robosearch.schemas import Budget, PolicyResult, TaskRecord

__all__ = [
    "ABLATIONS",
    "PrepareError",
    "model_slug",
    "prepare_b1",
    "prepare_b4",
    "prepare_p",
    "run_b1",
    "run_b4",
    "run_p",
]

ABLATIONS: Final[tuple[str, ...]] = ("A1", "A8")
"""The ablation switches of the lite iteration (ADR-0024 D-13): A1 workspace off, A8 repair off."""

B1_PROMPT_VERSION: Final[str] = "b1-existing-path"
DEFAULT_LLM_CALLS: Final[int] = 8
_SLUG_BAD: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9.-]+")


class PrepareError(ValueError):
    """A system cannot start: a missing generator, an unknown ablation (``cli_casp`` exits 2)."""


def model_slug(model_id: str) -> str:
    """The partition slug of a model id: lower case, ``[a-z0-9.-]`` only, at most 60 characters."""
    slug = _SLUG_BAD.sub("-", model_id.lower()).strip("-.")
    return (slug or "model")[:60].strip("-.") or "model"


def _check_ablations(request: PrepareRequest, *, allowed: bool) -> tuple[str, ...]:
    unknown = sorted(set(request.ablations) - set(ABLATIONS))
    if unknown:
        raise PrepareError(
            f"unknown ablation(s) {', '.join(unknown)}; known: {', '.join(ABLATIONS)}"
        )
    if request.ablations and not allowed:
        raise PrepareError(f"ablations apply to system P only, not to {request.system}")
    return tuple(sorted(set(request.ablations)))


def _check_task_params(request: PrepareRequest, *, allowed: bool) -> None:
    if request.task_params and not allowed:
        raise PrepareError(f"task params apply to system B4 only, not to {request.system}")


# ----------------------------------------------------------------------------------- prepare
def prepare_b1(request: PrepareRequest) -> GeneratorPins:
    """B1: no model, no ablation. Its options pin the answer shape."""
    _check_ablations(request, allowed=False)
    _check_task_params(request, allowed=False)
    return GeneratorPins(
        model_slug="b1",
        model_id="b1-existing-search-path",
        prompt_version=B1_PROMPT_VERSION,
        options={
            "system": "B1",
            "router": "the orchestrator's own router",
            "answer": "displayed segments after NMS, top_k 200",
        },
    )


def _require_generator(request: PrepareRequest) -> None:
    if request.policy_generator is None:
        raise PrepareError(f"system {request.system} needs a generator (the casp_gen provider)")


def prepare_p(request: PrepareRequest) -> GeneratorPins:
    """P: the policy generator loop. Ablations ``A1`` and ``A8`` change the options (partition)."""
    ablations = _check_ablations(request, allowed=True)
    _check_task_params(request, allowed=False)
    _require_generator(request)
    assert request.policy_generator is not None
    info = request.policy_generator.info
    gen = request.generator
    options: dict[str, JsonValue] = {
        "system": "P",
        "mode": "M1",
        "decoding": gen.decoding,
        "temperature": gen.temperature,
        "max_new_tokens": gen.max_new_tokens,
        "repair_rounds": 0 if "A8" in ablations else gen.repair_rounds,
        "observation_token_cap": gen.observation_token_cap,
        "repair_text": REPAIR_TEXT_VERSION,
        "workspace": "off" if "A1" in ablations else "on",
        "ablations": [*ablations],
    }
    return GeneratorPins(
        model_slug=model_slug(info.model),
        model_id=info.model,
        prompt_version=gen.prompt_version,
        options=options,
        model_revision=info.revision,
    )


def prepare_b4(request: PrepareRequest) -> GeneratorPins:
    """B4: tool calls through ``generate_json`` over the same generator as P."""
    _check_ablations(request, allowed=False)
    _check_task_params(request, allowed=True)
    if request.policy_generator is None:
        raise PrepareError("system B4 needs a generator (the casp_gen provider)")
    info = request.policy_generator.info
    try:
        registry = load_registry(request.config_dir / "sdk.yaml")
        index_name = request.index_name or request.generator.index_name
        prompt = load_b4_prompt(request.config_dir, registry, index_name=index_name)
    except RegistryError as exc:
        raise PrepareError(f"cannot render the B4 prompt: {exc}") from exc
    options = b4_pins(
        prompt,
        max_new_tokens=request.generator.max_new_tokens,
        observation_token_cap=request.generator.observation_token_cap,
        task_params=request.task_params,
    )
    return GeneratorPins(
        model_slug=model_slug(info.model),
        model_id=info.model,
        prompt_version=B4_PROMPT_VERSION,
        options=options,
        model_revision=info.revision,
    )


# ----------------------------------------------------------------------------------- the harness
@dataclass
class Solved:
    """What a system returns for one task to the shared harness."""

    result: PolicyResult
    extra_usage: Mapping[str, int | float] = field(default_factory=lambda: {})
    alive_threads: int = 0
    note: str | None = None


Solver = Callable[[TaskRecord, BudgetMeter, TraceRecorder, str], Solved]
MeterBudget = Callable[[TaskRecord], Budget]


def drive(
    ctx: DriverContext, solve: Solver, *, budget_of: MeterBudget | None = None
) -> DriverReport:
    """Run every task of ``ctx`` that has no stored result through ``solve`` (see the module
    docstring for what the harness guarantees)."""
    run_dir = ctx.run_dir
    executed = skipped = 0
    stopped = False
    for task in ctx.tasks:
        if run_dir.read_result(task.task_id) is not None:
            skipped += 1
            continue
        if run_dir.stop_requested():
            stopped = True
            break
        budget = task.budget if budget_of is None else budget_of(task)
        meter = BudgetMeter(budget, stop_requested=run_dir.stop_requested)
        trace_id = f"{run_dir.run_id}:{task.task_id}"
        sink = run_dir.trace_sink(task.task_id)
        try:
            recorder = TraceRecorder(sink, trace_id=trace_id, clock=meter.clock)
            solved = solve(task, meter, recorder, trace_id)
        finally:
            sink.close()
        run_dir.write_result(task.task_id, solved.result)
        usage: dict[str, int | float] = {**meter.usage(), **solved.extra_usage}
        run_dir.append_cost(task.task_id, usage)
        executed += 1
        note = f" ({solved.note})" if solved.note else ""
        ctx.progress(f"{task.task_id}: {solved.result.termination_reason}{note}")
        if solved.alive_threads > 0:
            return DriverReport(
                executed=executed,
                skipped_resumed=skipped,
                stopped=True,
                abandoned_threads=solved.alive_threads,
            )
        if solved.result.termination_reason == "stopped":
            stopped = True
            break
    return DriverReport(executed=executed, skipped_resumed=skipped, stopped=stopped)


# ----------------------------------------------------------------------------------- B1
def run_b1(ctx: DriverContext) -> DriverReport:
    """System B1: every task is answered by the existing orchestrator path."""

    def solve(
        task: TaskRecord, meter: BudgetMeter, recorder: TraceRecorder, trace_id: str
    ) -> Solved:
        del meter
        result = b1_answer(ctx.session.orchestrator, task, language=ctx.language, trace_id=trace_id)
        recorder.emit("stop", {"termination_reason": result.termination_reason, "system": "B1"})
        return Solved(result)

    return drive(ctx, solve)


# ----------------------------------------------------------------------------------- P
class _PSession:
    """The ``TaskSession`` of one task of system P (see ``casp.generate.TaskSession``)."""

    def __init__(
        self,
        ctx: DriverContext,
        task: TaskRecord,
        meter: BudgetMeter,
        recorder: TraceRecorder,
        workspace: Workspace,
        trace_id: str,
    ) -> None:
        self._ctx = ctx
        self._task = task
        self._trace_id = trace_id
        self.budget = task.budget
        self.meter = meter
        self.trace = recorder
        self.workspace: Workspace | None = workspace

    def new_env(self, meter: BudgetMeter) -> SdkEnv:
        return self._ctx.session.new_env(meter, trace_id=self._trace_id)

    def store_cell(self, cell: int, source: str) -> None:
        self._ctx.run_dir.write_cell(self._task.task_id, cell, source)


def run_p(ctx: DriverContext) -> DriverReport:
    """System P: the generator loop with a B1 fallback (``fell_back``); see the module docstring.

    Raises :class:`PrepareError` when the context has no generator (``prepare_p`` checks first).
    """
    generator = ctx.policy_generator
    if generator is None:
        raise PrepareError("system P needs a generator (the casp_gen provider)")
    ablations = set(ctx.ablations)
    config = ctx.generator.model_copy(update={"repair_rounds": 0} if "A8" in ablations else {})
    prompt = load_prompt(ctx.config_dir, index_name=ctx.session.index_name)
    advisor = RepairAdvisor.from_registry(
        load_registry(ctx.config_dir / "sdk.yaml"), index_name=ctx.session.index_name
    )
    options = LoopOptions(
        limits=ctx.execution.interpreter_limits(),
        validator_limits=ctx.execution.validator_limits(),
        abandoned_wait_sec=ctx.abandoned_wait_sec,
        advisor=advisor,
    )

    def solve(
        task: TaskRecord, meter: BudgetMeter, recorder: TraceRecorder, trace_id: str
    ) -> Solved:
        workspace = Workspace(
            f"{ctx.run_dir.run_id}:{task.task_id}",
            token_cap=ctx.session.observation_token_cap,
            workspace_off="A1" in ablations,
        )
        session = _PSession(ctx, task, meter, recorder, workspace, trace_id)
        outcome = solve_task(
            task,
            generator=generator,
            prompt=prompt,
            session=session,
            config=config,
            system="P",
            language=ctx.language,
            options=options,
        )
        extra: dict[str, int | float] = {
            "prompt_tokens": outcome.prompt_tokens,
            "generation_sec": outcome.generation_sec,
            "repair_rounds": max(0, len(outcome.attempts) - 1),
        }
        final = outcome.final_run
        if outcome.end_reason == "abandoned_threads":
            last = outcome.attempts[-1].run if outcome.attempts else None
            alive = 1 if last is None else max(1, wait_for_abandoned(last, 0.0))
            result = final.result if final is not None else _failure(trace_id)
            return Solved(result, extra, alive_threads=alive, note="abandoned threads")
        if outcome.ok and final is not None:
            return Solved(final.result, extra)
        if outcome.end_reason == "stopped":
            result = final.result if final is not None else _stopped(trace_id)
            return Solved(result, extra)
        fallback = b1_answer(
            ctx.session.orchestrator,
            task,
            language=ctx.language,
            trace_id=trace_id,
            fell_back=True,
        )
        return Solved(fallback, extra, note=f"fell back to B1: {outcome.end_reason}")

    return drive(ctx, solve)


def _failure(trace_id: str) -> PolicyResult:
    return failure_result(
        termination="error",
        reason="the run stopped on abandoned worker threads",
        caveats=(),
        trace_id=trace_id,
        policy_id=None,
    )


def _stopped(trace_id: str) -> PolicyResult:
    return failure_result(
        termination="stopped",
        reason="a STOP was requested for this run",
        caveats=(),
        trace_id=trace_id,
        policy_id=None,
    )


# ----------------------------------------------------------------------------------- B4
def _llm_calls(ctx: DriverContext, task: TaskRecord) -> int:
    value = ctx.raw_budgets.get(task.task_id, {}).get("llm_calls_max", DEFAULT_LLM_CALLS)
    return max(1, int(value))


def run_b4(ctx: DriverContext) -> DriverReport:
    """System B4: one tool call per turn; the turn cap is the frozen ``llm_calls_max`` of the task.

    The meter of a B4 task is the budget of the task with ``generation_attempts`` and
    ``generated_tokens`` raised to the turn cap (see ``b4.py``: equal limits, D-9 rule 1).
    """
    llm = ctx.structured_llm
    if llm is None:
        if ctx.policy_generator is None:
            raise PrepareError("system B4 needs a generator (the casp_gen provider)")
        llm = PolicyJsonLLM(
            ctx.policy_generator,
            prompt_version=ctx.generator.prompt_version,
            max_new_tokens=ctx.generator.max_new_tokens,
        )
    prompt = load_b4_prompt(ctx.config_dir, ctx.registry, index_name=ctx.session.index_name)

    def budget_of(task: TaskRecord) -> Budget:
        turns = _llm_calls(ctx, task)
        return task.budget.model_copy(
            update={
                "generation_attempts": turns,
                "generated_tokens": turns * ctx.generator.max_new_tokens,
            }
        )

    def solve(
        task: TaskRecord, meter: BudgetMeter, recorder: TraceRecorder, trace_id: str
    ) -> Solved:
        env = ctx.session.new_env(meter, trace_id=trace_id)
        language: Literal["en", "ja"] = ctx.language
        outcome = solve_task_b4(
            task,
            llm=llm,
            prompt=prompt,
            env=env,
            meter=meter,
            recorder=recorder,
            language=language,
            options=B4Options(
                max_turns=_llm_calls(ctx, task),
                max_new_tokens=ctx.generator.max_new_tokens,
                observation_token_cap=ctx.session.observation_token_cap,
                task_params=ctx.task_params,
            ),
        )
        extra: dict[str, int | float] = {
            "prompt_tokens": outcome.prompt_tokens,
            "tokens_shown": outcome.tokens_shown,
            "turns": outcome.turns,
            "tool_errors": outcome.tool_errors,
            "format_errors": outcome.format_errors,
        }
        return Solved(outcome.result, extra, note=outcome.end_reason)

    return drive(ctx, solve, budget_of=budget_of)
