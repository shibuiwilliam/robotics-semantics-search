"""The CaSP runtime: validate, run and account one policy cell (ADR-0024 D-3, D-4, D-5, D-8).

:func:`execute_policy` is the one place where the self-contained PolicyPy validator and
interpreter (``casp/lang``, which imports no schema and no SDK) meet the SDK (``casp/sdk``) and
the schemas. It never lets a bare Python exception escape: whatever happens, a :class:`PolicyRun`
comes back with a ``PolicyResult``, an error class of the repair loop (``SyntaxError``,
``ValidationError``, ``PrimitiveError``, ``BudgetExceeded`` (final), ``EmptyResult`` (soft),
``RuntimeError``), the budget kind, the stats and the abandoned calls.

* **Budget.** The ``BudgetMeter`` (``runtime_meter.py``) is the ``Meter`` of the SDK env and the
  ``Hooks.on_primitive_call`` of the interpreter; the immutable ``Budget`` is the only source of
  limits. The overshoot is at most one primitive call.
* **Deadline watcher.** A primitive that can be slow (``search``, ``similar`` and the primitives
  that read the structure) runs on a worker thread that the runtime waits on. If the deadline
  expires during it, the late result is discarded, NO further primitive is called, the run ends
  with ``budget_exhausted`` and an ``AbandonedCall`` is recorded; a Python thread cannot be
  killed, so the runtime waits a bounded time at the end and reports ``abandoned_threads_alive``.
* **STOP.** The injected ``stop_requested`` callable of the meter is read before every primitive
  call and before the run starts: the run ends with ``stopped``.
* **Errors.** ``SdkError`` becomes ``lang.PrimitiveFailure`` (class ``PrimitiveError``); a trace
  write failure ends the run with ``error``; the runtime, not the policy, sets
  ``budget_exhausted``, ``error`` and ``stopped``.
* **Result.** ``ctx.result`` is the runtime's own primitive (``runtime_result.py``).
"""

from __future__ import annotations

import hashlib
import inspect
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Final

from pydantic import JsonValue

from robosearch.casp import lang as _lang_package
from robosearch.casp.base import TraceSink
from robosearch.casp.lang import (
    BudgetExceeded,
    Hooks,
    Interpreter,
    PolicyRuntimeError,
    PolicyValidationError,
    PrimitiveFailure,
    RunLimits,
    ValidatorLimits,
    scrub_text,
    validate,
)
from robosearch.casp.runtime_meter import STOP_KIND, BudgetMeter
from robosearch.casp.runtime_result import (
    ResultHandle,
    SegmentLedger,
    failure_result,
    finalize_result,
    make_result_primitive,
)
from robosearch.casp.runtime_trace import (
    JsonlTraceSink,
    MemoryTraceSink,
    TraceRecorder,
    args_fingerprint,
    read_trace,
    value_rows,
)
from robosearch.casp.sdk import (
    ATTRIBUTES,
    ITERABLE_TYPES,
    PRIMITIVE_COST_CLASS,
    SdkEnv,
    SdkError,
    build_primitives,
    read_attribute,
)
from robosearch.casp.workspace import Workspace
from robosearch.schemas import (
    PRIMITIVE_NAMES,
    AbandonedCall,
    Budget,
    Observation,
    ObservationError,
    PolicyResult,
    RepairErrorClass,
    SearchObjective,
    TerminationReason,
    TraceEventKind,
    ValidationErrorInfo,
)

__all__ = [
    "INTERPRETER_VERSION_PREFIX",
    "RUNTIME_VERSION",
    "SLOW_PRIMITIVES",
    "BudgetMeter",
    "JsonlTraceSink",
    "MemoryTraceSink",
    "PolicyRun",
    "RunSummary",
    "TraceRecorder",
    "Workspace",
    "execute_policy",
    "interpreter_version",
    "read_trace",
    "wait_for_abandoned",
]

INTERPRETER_VERSION_PREFIX: Final[str] = "policypy-1"
RUNTIME_VERSION: Final[str] = "casp-runtime-1"

SLOW_PRIMITIVES: Final[frozenset[str]] = frozenset(
    {"search", "similar", "segments_of", "facts", "check"}
)
"""Primitives that can be slow (the orchestrator, or one structure read per episode): they run
under the deadline watcher."""

_COST_CLASS: Final[Mapping[str, str]] = {
    **PRIMITIVE_COST_CLASS,
    "search": "expensive",
    "similar": "expensive",
    "result": "free",
}
_STOP_REASON: Final[str] = "the run was stopped (STOP file) before it finished"


@lru_cache(maxsize=1)
def interpreter_version() -> str:
    """``policypy-1+<sha256 of the casp/lang sources>``: any change of the interpreter or the
    validator changes the pin, so a replay on another interpreter is refused."""
    init = getattr(_lang_package, "__file__", None)
    digest = hashlib.sha256()
    if isinstance(init, str):
        for path in sorted(Path(init).parent.glob("*.py")):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return f"{INTERPRETER_VERSION_PREFIX}+{digest.hexdigest()[:16]}"


# ------------------------------------------------------------------------------------ outcome
@dataclass(frozen=True)
class RunSummary:
    """What a cell consumed."""

    steps: int
    primitive_calls: int
    calls: Mapping[str, int]
    rows: int
    wall_sec: float
    output_rows: int
    output_bytes: int


@dataclass(frozen=True)
class PolicyRun:
    """The outcome of one cell: always a ``PolicyResult``, never an exception.

    ``error_class`` is ``None`` for a clean result, ``"EmptyResult"`` (soft) for an answer without
    items or table rows, and otherwise the class of the repair loop; a run that ended with
    ``stopped`` has no class (it is final, nothing to repair). ``budget_kind`` names the budget
    that ended the run (``wall_sec``, ``calls``, ``rows``, ``steps``, ``stop_file`` ...).
    """

    result: PolicyResult
    error_class: RepairErrorClass | None
    errors: tuple[ValidationErrorInfo, ...]
    budget_kind: str | None
    policy_id: str
    stats: RunSummary
    abandoned_calls: tuple[AbandonedCall, ...] = ()
    abandoned_threads_alive: int = 0
    abandoned_threads: tuple[threading.Thread, ...] = field(default=(), repr=False, compare=False)
    observation: Observation | None = None
    declared_stop: str | None = None
    trace_failed: bool = False
    executed: bool = False

    @property
    def termination_reason(self) -> TerminationReason:
        return self.result.termination_reason

    @property
    def ok(self) -> bool:
        """A usable result (clean or soft-empty)."""
        return self.error_class in (None, "EmptyResult") and self.termination_reason != "stopped"

    @property
    def soft(self) -> bool:
        return self.error_class == "EmptyResult"

    @property
    def final(self) -> bool:
        """No repair round follows: a spent budget or a STOP."""
        return self.error_class == "BudgetExceeded" or self.termination_reason == "stopped"


# ---------------------------------------------------------------------------------- run state
@dataclass
class _State:
    owner: object = field(default_factory=object)
    ledger: SegmentLedger = field(default_factory=SegmentLedger)
    abandoned: list[AbandonedCall] = field(default_factory=lambda: [])
    threads: list[threading.Thread] = field(default_factory=lambda: [])
    primitive_failure_code: str | None = None
    trace_failed: bool = False


@dataclass
class _Box:
    value: object = None
    error: Exception | None = None
    done: threading.Event = field(default_factory=threading.Event)


class _Runner:
    """Wraps the primitives of one cell: accounting, trace, the deadline watcher, handles."""

    def __init__(
        self,
        *,
        meter: BudgetMeter,
        recorder: TraceRecorder,
        state: _State,
        cell: int,
        slow: frozenset[str],
        poll_sec: float,
        workspace: Workspace | None,
    ) -> None:
        self.meter = meter
        self.recorder = recorder
        self.state = state
        self.cell = cell
        self.slow = slow
        self.poll_sec = poll_sec
        self.workspace = workspace

    # ---- trace
    def emit(self, kind: TraceEventKind, data: Mapping[str, JsonValue]) -> None:
        """Write a trace event; a sink failure ends the run with ``error`` (``trace_io``)."""
        try:
            self.recorder.emit(kind, data, cell=self.cell)
        except OSError:
            self.state.trace_failed = True
            raise BudgetExceeded("trace_io", "the trace journal cannot be written") from None

    def _emit_primitive(
        self,
        name: str,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        value: object,
        started: float,
        cost: str,
    ) -> None:
        rows_in = sum(value_rows(a) for a in args) + sum(value_rows(v) for v in kwargs.values())
        self.emit(
            "primitive",
            {
                "name": name,
                "args_sha256": args_fingerprint(args, kwargs),
                "rows_in": rows_in,
                "rows_out": value_rows(value),
                "ms": round(max(0.0, self.recorder.clock() - started) * 1000.0, 3),
                "cost_class": cost,
            },
        )

    # ---- the deadline watcher
    def _abandon(
        self,
        name: str,
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        started: float,
        thread: threading.Thread | None,
    ) -> BudgetExceeded:
        self.state.abandoned.append(
            AbandonedCall(
                primitive=name,
                args_sha256=args_fingerprint(args, kwargs),
                elapsed_ms=round(max(0.0, self.meter.clock() - started) * 1000.0, 3),
            )
        )
        self.meter.abort("wall_sec")
        if thread is not None and thread.is_alive():
            self.state.threads.append(thread)
        return BudgetExceeded(
            "wall_sec", f"the deadline expired during {name}; its late result was discarded"
        )

    def run_slow(
        self,
        name: str,
        fn: Callable[..., object],
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
        started: float,
    ) -> object:
        box = _Box()

        def target() -> None:
            try:
                box.value = fn(*args, **kwargs)
            except Exception as exc:  # re-raised on the calling thread
                box.error = exc
            finally:
                box.done.set()

        thread = threading.Thread(target=target, name=f"casp-{name}", daemon=True)
        thread.start()
        deadline = self.meter.deadline
        while not box.done.wait(self.poll_sec):
            if self.meter.clock() > deadline:
                raise self._abandon(name, args, kwargs, started, thread)
        if box.error is not None:
            raise box.error
        if self.meter.clock() > deadline:  # finished, but late: the result is discarded
            raise self._abandon(name, args, kwargs, started, None)
        return box.value

    # ---- the wrapper
    def note_failure(self, code: str) -> None:
        self.state.primitive_failure_code = code

    def wrap(self, name: str, fn: Callable[..., object]) -> Callable[..., object]:
        slow = name in self.slow
        cost = _COST_CLASS.get(name, "cheap")

        def call(*args: object, **kwargs: object) -> object:
            started = self.recorder.clock()
            charged_before = self.meter.total_calls
            value: object = None
            try:
                if slow:
                    value = self.run_slow(name, fn, args, kwargs, self.meter.clock())
                else:
                    value = fn(*args, **kwargs)
            except SdkError as exc:
                self.note_failure(exc.code)
                self._emit_primitive(name, args, kwargs, None, started, cost)
                raise PrimitiveFailure(exc.code, exc.message, exc.hint) from None
            except PrimitiveFailure as exc:
                self.note_failure(exc.code)
                self._emit_primitive(name, args, kwargs, None, started, cost)
                raise
            except Exception:
                self._emit_primitive(name, args, kwargs, None, started, cost)
                raise
            if self.meter.total_calls == charged_before:  # the primitive did not charge itself
                self.meter.charge_call(cost)
            self.state.ledger.harvest(value)
            if self.workspace is not None:
                self.workspace.register(value, cell=self.cell)
            self._emit_primitive(name, args, kwargs, value, started, cost)
            return value

        return call

    def reader(self, obj: object, name: str) -> object:
        try:
            return read_attribute(obj, name)
        except SdkError as exc:
            self.note_failure(exc.code)
            raise PrimitiveFailure(exc.code, exc.message, exc.hint) from None


# ------------------------------------------------------------------------------------ helpers
def _error_code(code: str, fallback: str = "RuntimeFailure") -> str:
    ok = bool(code) and code[0].isupper() and code.isalnum() and 2 <= len(code) <= 48
    return code if ok else fallback


def _info(
    code: str, line: int | None, message: str, hint: str | None = None
) -> ValidationErrorInfo:
    text = scrub_text(message, 1000) or "the policy failed"
    clue = scrub_text(hint, 500) if hint else None
    return ValidationErrorInfo(
        code=_error_code(code),
        line=line if line is not None and line >= 1 else None,
        message=text,
        hint=clue or None,
    )


def _param_names(fn: Callable[..., object]) -> frozenset[str] | None:
    """The keyword names a primitive accepts, or ``None`` when it takes ``**kwargs`` (unchecked)."""
    try:
        parameters = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None
    return frozenset(
        p.name for p in parameters if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def _objective_value(objective: SearchObjective | Mapping[str, object] | None) -> object:
    if objective is None:
        return {}
    if isinstance(objective, SearchObjective):
        return objective.model_dump(mode="json")
    return dict(objective)


def _termination_of(kind: str) -> TerminationReason:
    if kind == STOP_KIND:
        return "stopped"
    if kind == "trace_io":
        return "error"
    return "budget_exhausted"


def _meter_of(env: SdkEnv, budget: Budget) -> BudgetMeter:
    meter = env.meter
    if not isinstance(meter, BudgetMeter):
        raise ValueError("the SdkEnv must be opened with a BudgetMeter (meter=BudgetMeter(...))")
    if meter.budget != budget:
        raise ValueError("the budget differs from the budget of the env's BudgetMeter")
    return meter


def _recorder_of(
    trace: TraceRecorder | TraceSink | None, env: SdkEnv, meter: BudgetMeter
) -> TraceRecorder:
    if isinstance(trace, TraceRecorder):
        return trace
    return TraceRecorder(trace, trace_id=env.trace_id, clock=meter.clock)


def _summary(meter: BudgetMeter, steps: int) -> RunSummary:
    return RunSummary(
        steps=steps,
        primitive_calls=meter.primitive_calls,
        calls=meter.calls_by_class(),
        rows=meter.rows,
        wall_sec=round(meter.elapsed(), 6),
        output_rows=meter.output_rows,
        output_bytes=meter.output_bytes,
    )


# ----------------------------------------------------------------------------- execute_policy
def execute_policy(
    source: str,
    objective: SearchObjective | Mapping[str, object] | None,
    *,
    env: SdkEnv,
    budget: Budget,
    limits: RunLimits | None = None,
    trace: TraceRecorder | TraceSink | None = None,
    clock: Callable[[], float] | None = None,
    primitives_extra: Mapping[str, Callable[..., object]] | None = None,
    cell: int = 0,
    workspace: Workspace | None = None,
    validator_limits: ValidatorLimits | None = None,
    slow_primitives: frozenset[str] = SLOW_PRIMITIVES,
    join_timeout_sec: float = 1.0,
    poll_sec: float = 0.02,
) -> PolicyRun:
    """Validate and run ``source`` (a PolicyPy program) against ``env`` under ``budget``.

    ``env`` must have been opened with a :class:`BudgetMeter` built from ``budget`` (the SDK
    charges it); ``primitives_extra`` adds or replaces SDK primitives (a name of the registry;
    ``result`` is reserved); ``trace`` is a recorder or a sink; ``workspace`` collects handles and
    builds the observation. Returns a :class:`PolicyRun`; raises only ``ValueError`` for a
    mis-wired call (the env does not carry a ``BudgetMeter`` of ``budget``).
    """
    meter = _meter_of(env, budget)
    extra = dict(primitives_extra or {})
    for name in extra:
        if name == "result" or name not in PRIMITIVE_NAMES:
            raise ValueError(f"primitives_extra cannot define {name!r}")
    recorder = _recorder_of(trace, env, meter)
    if clock is not None and trace is not None and not isinstance(trace, TraceRecorder):
        recorder = TraceRecorder(trace, trace_id=env.trace_id, clock=clock)
    policy_id = (
        hashlib.sha256(source.encode("utf-8")).hexdigest()
        if isinstance(source, str)  # pyright: ignore[reportUnnecessaryIsInstance]
        else "0" * 64
    )
    state = _State()
    try:
        return _execute(
            source,
            policy_id,
            objective,
            env=env,
            meter=meter,
            recorder=recorder,
            state=state,
            limits=limits or RunLimits(),
            validator_limits=validator_limits or ValidatorLimits(),
            primitives_extra=extra,
            cell=cell,
            workspace=workspace,
            slow=slow_primitives,
            join_timeout_sec=join_timeout_sec,
            poll_sec=poll_sec,
        )
    except Exception as exc:  # the last guard: nothing escapes as a bare exception
        info = _info("InternalError", None, f"the runtime failed ({type(exc).__name__})")
        return _terminal(
            policy_id,
            env=env,
            meter=meter,
            recorder=recorder,
            state=state,
            cell=cell,
            workspace=workspace,
            error_class="RuntimeError",
            errors=(info,),
            termination="error",
            reason="the runtime failed while running the policy",
            budget_kind=None,
            steps=0,
            executed=False,
            join_timeout_sec=join_timeout_sec,
        )


def _terminal(
    policy_id: str,
    *,
    env: SdkEnv,
    meter: BudgetMeter,
    recorder: TraceRecorder,
    state: _State,
    cell: int,
    workspace: Workspace | None,
    error_class: RepairErrorClass | None,
    errors: tuple[ValidationErrorInfo, ...],
    termination: TerminationReason,
    reason: str,
    budget_kind: str | None,
    steps: int,
    executed: bool,
    join_timeout_sec: float,
    declared_stop: str | None = None,
) -> PolicyRun:
    """A run that did not reach a result: no items, an honest unresolved entry."""
    alive = _join_threads(state, join_timeout_sec)
    abandoned = tuple(state.abandoned)
    result = failure_result(
        termination=termination,
        reason=reason,
        caveats=env.provenance.caveats(),
        trace_id=env.trace_id,
        policy_id=policy_id,
        abandoned=abandoned if termination in ("budget_exhausted", "stopped") else (),
    )
    return _conclude(
        result,
        error_class=error_class,
        errors=errors,
        budget_kind=budget_kind,
        policy_id=policy_id,
        env=env,
        meter=meter,
        recorder=recorder,
        state=state,
        cell=cell,
        workspace=workspace,
        steps=steps,
        alive=alive,
        executed=executed,
        declared_stop=declared_stop,
    )


def _conclude(
    result: PolicyResult,
    *,
    error_class: RepairErrorClass | None,
    errors: tuple[ValidationErrorInfo, ...],
    budget_kind: str | None,
    policy_id: str,
    env: SdkEnv,
    meter: BudgetMeter,
    recorder: TraceRecorder,
    state: _State,
    cell: int,
    workspace: Workspace | None,
    steps: int,
    alive: int,
    executed: bool,
    declared_stop: str | None,
) -> PolicyRun:
    observation: Observation | None = None
    if workspace is not None:
        observation = workspace.observe(
            env=env,
            meter=meter,
            cell=cell,
            errors=tuple(
                ObservationError(error_class=error_class, error=info)
                for info in errors
                if error_class is not None
            ),
            trace_digest=recorder.cell_digest(cell),
        )
    trace_failed = state.trace_failed
    try:
        recorder.emit(
            "execute",
            {
                "phase": "end",
                "ok": error_class in (None, "EmptyResult"),
                "error_class": error_class,
                "budget_kind": budget_kind,
                "termination_reason": result.termination_reason,
                "steps": steps,
                "primitive_calls": meter.primitive_calls,
            },
            cell=cell,
        )
        if observation is not None:
            recorder.emit(
                "observe",
                {
                    "estimated_tokens": observation.estimated_tokens,
                    "n_handles": len(observation.handles),
                    "n_samples": len(observation.samples),
                    "n_errors": len(observation.errors),
                },
                cell=cell,
            )
        if result.termination_reason in ("budget_exhausted", "stopped"):
            recorder.emit(
                "stop",
                {"termination_reason": result.termination_reason, "budget_kind": budget_kind},
                cell=cell,
            )
    except OSError:
        trace_failed = True
    return PolicyRun(
        result=result,
        error_class=error_class,
        errors=errors,
        budget_kind=budget_kind,
        policy_id=policy_id,
        stats=_summary(meter, steps),
        abandoned_calls=result.abandoned_calls,
        abandoned_threads_alive=alive,
        abandoned_threads=tuple(t for t in state.threads if t.is_alive()),
        observation=observation,
        declared_stop=declared_stop,
        trace_failed=trace_failed,
        executed=executed,
    )


def wait_for_abandoned(run: PolicyRun, timeout_sec: float) -> int:
    """Wait up to ``timeout_sec`` in total for the worker threads ``run`` abandoned at its deadline
    and return how many still run (0: the orchestrator and the index are quiet again).

    A Python thread cannot be killed, and the orchestrator and the index are not thread-safe: a
    driver that would start another search while this returns more than 0 must stop instead.
    """
    end = time.monotonic() + max(0.0, timeout_sec)
    for thread in run.abandoned_threads:
        thread.join(timeout=max(0.0, end - time.monotonic()))
    return sum(1 for t in run.abandoned_threads if t.is_alive())


def _join_threads(state: _State, timeout: float) -> int:
    """Wait a bounded time for the abandoned worker threads; return how many are still alive."""
    for thread in state.threads:
        thread.join(timeout=max(0.0, timeout))
    return sum(1 for t in state.threads if t.is_alive())


def _classify(exc: PolicyRuntimeError, state: _State) -> RepairErrorClass:
    if state.primitive_failure_code is not None and exc.code == state.primitive_failure_code:
        return "PrimitiveError"
    return "RuntimeError"


def _validation_error_class(exc: PolicyValidationError) -> RepairErrorClass:
    codes = {issue.code for issue in exc.errors}
    return "SyntaxError" if codes == {"SyntaxError"} else "ValidationError"


def _execute(
    source: str,
    policy_id: str,
    objective: SearchObjective | Mapping[str, object] | None,
    *,
    env: SdkEnv,
    meter: BudgetMeter,
    recorder: TraceRecorder,
    state: _State,
    limits: RunLimits,
    validator_limits: ValidatorLimits,
    primitives_extra: Mapping[str, Callable[..., object]],
    cell: int,
    workspace: Workspace | None,
    slow: frozenset[str],
    join_timeout_sec: float,
    poll_sec: float,
) -> PolicyRun:
    def terminal(
        *,
        error_class: RepairErrorClass | None,
        errors: tuple[ValidationErrorInfo, ...],
        termination: TerminationReason,
        reason: str,
        budget_kind: str | None = None,
        steps: int = 0,
        executed: bool = False,
    ) -> PolicyRun:
        return _terminal(
            policy_id,
            env=env,
            meter=meter,
            recorder=recorder,
            state=state,
            cell=cell,
            workspace=workspace,
            error_class=error_class,
            errors=errors,
            termination=termination,
            reason=reason,
            budget_kind=budget_kind,
            steps=steps,
            executed=executed,
            join_timeout_sec=join_timeout_sec,
        )

    env.observations.clear()
    if workspace is not None:
        workspace.begin_cell(cell)
    runner = _Runner(
        meter=meter,
        recorder=recorder,
        state=state,
        cell=cell,
        slow=slow,
        poll_sec=poll_sec,
        workspace=workspace,
    )

    # ---- the primitives of this cell
    primitives: dict[str, Callable[..., object]] = dict(build_primitives(env))
    primitives.update(primitives_extra)
    primitives["result"] = make_result_primitive(env, meter, state.ledger, state.owner)
    params = {name: names for name, fn in primitives.items() if (names := _param_names(fn))}

    # ---- validate
    try:
        module = validate(
            source,
            primitive_names=frozenset(primitives),
            limits=validator_limits,
            primitive_params=params,
        )
    except PolicyValidationError as exc:
        infos = tuple(_info(i.code, i.line, i.message, i.hint) for i in exc.errors)
        codes: list[JsonValue] = [str(i.code) for i in infos[:10]]
        _safe_emit(runner, "validate", {"ok": False, "source_sha256": policy_id, "codes": codes})
        return terminal(
            error_class=_validation_error_class(exc),
            errors=infos,
            termination="error",
            reason="the policy was refused by the validator",
        )
    except TypeError:
        info = _info("BadSource", None, "the policy source must be text")
        return terminal(
            error_class="ValidationError",
            errors=(info,),
            termination="error",
            reason="the policy was refused by the validator",
        )
    try:
        runner.emit(
            "validate",
            {"ok": True, "source_sha256": policy_id, "source_bytes": module.source_bytes},
        )
    except BudgetExceeded as exc:
        return terminal(
            error_class="RuntimeError",
            errors=(_info("TraceWriteFailed", None, exc.message),),
            termination="error",
            reason="the trace journal could not be written",
            budget_kind=exc.kind,
        )

    # ---- STOP before anything runs
    try:
        meter.check_stop()
    except BudgetExceeded as exc:
        return terminal(
            error_class=None,
            errors=(),
            termination=_termination_of(exc.kind),
            reason=_STOP_REASON,
            budget_kind=exc.kind,
        )

    # ---- run
    wrapped = {name: runner.wrap(name, fn) for name, fn in primitives.items()}
    attributes = {**ATTRIBUTES, ResultHandle: frozenset[str]()}
    # the Budget is the only source of the wall and step limits; ``limits`` supplies the structural
    # caps (call depth, container and range sizes, integer magnitude)
    wall = max(0.0, meter.deadline - meter.clock())
    run_limits = replace(limits, max_steps=meter.steps_left(), wall_sec=wall)
    interpreter = Interpreter(
        wrapped,
        attributes,
        run_limits,
        meter.clock,
        Hooks(on_primitive_call=meter.on_primitive_call),
        attribute_reader=runner.reader,
        iterable_types=ITERABLE_TYPES,
    )
    _safe_emit(runner, "execute", {"phase": "start", "policy_id": policy_id})
    steps = 0
    try:
        try:
            value = interpreter.run(module, _objective_value(objective))
        finally:
            steps = interpreter.last_stats.steps if interpreter.last_stats is not None else 0
            meter.note_steps(steps)
    except BudgetExceeded as exc:
        termination = _termination_of(exc.kind)
        if termination == "error":
            return terminal(
                error_class="RuntimeError",
                errors=(_info("TraceWriteFailed", exc.line, exc.message),),
                termination="error",
                reason="the trace journal could not be written",
                budget_kind=exc.kind,
                steps=steps,
                executed=True,
            )
        if termination == "stopped":
            return terminal(
                error_class=None,
                errors=(),
                termination="stopped",
                reason=_STOP_REASON,
                budget_kind=exc.kind,
                steps=steps,
                executed=True,
            )
        return terminal(
            error_class="BudgetExceeded",
            errors=(_info("BudgetExceeded", exc.line, f"{exc.kind}: {exc.message}"),),
            termination="budget_exhausted",
            reason=f"the run ended: the {exc.kind} budget is spent",
            budget_kind=exc.kind,
            steps=steps,
            executed=True,
        )
    except PolicyRuntimeError as exc:
        return terminal(
            error_class=_classify(exc, state),
            errors=(_info(exc.code, exc.line, exc.message, exc.hint),),
            termination="error",
            reason=f"the policy failed with {exc.code}",
            steps=steps,
            executed=True,
        )

    # ---- the value must be the handle of this run's ctx.result
    if not isinstance(value, ResultHandle) or value.owner is not state.owner:
        shown = type(value).__name__ if value is not None else "nothing"
        return terminal(
            error_class="RuntimeError",
            errors=(
                _info(
                    "NotAResult",
                    None,
                    f"the policy returned {shown}, not the value of ctx.result(...)",
                    "end the policy with: return ctx.result(items=..., table=..., stop=...)",
                ),
            ),
            termination="error",
            reason="the policy did not return a result",
            steps=steps,
            executed=True,
        )
    alive = _join_threads(state, join_timeout_sec)
    result = finalize_result(
        value.draft,
        caveats=env.provenance.caveats(),
        trace_id=env.trace_id,
        policy_id=policy_id,
    )
    empty = not result.items and (result.table is None or not result.table.rows)
    errors: tuple[ValidationErrorInfo, ...] = ()
    error_class: RepairErrorClass | None = None
    if empty:
        error_class = "EmptyResult"
        errors = (
            _info(
                "EmptyResult",
                None,
                "the policy returned no items and no table rows",
                "relax a filter, or declare stop='no_results' if nothing can match",
            ),
        )
    return _conclude(
        result,
        error_class=error_class,
        errors=errors,
        budget_kind=None,
        policy_id=policy_id,
        env=env,
        meter=meter,
        recorder=recorder,
        state=state,
        cell=cell,
        workspace=workspace,
        steps=steps,
        alive=alive,
        executed=True,
        declared_stop=value.draft.declared_stop,
    )


def _safe_emit(runner: _Runner, kind: TraceEventKind, data: Mapping[str, JsonValue]) -> None:
    """Emit an informational event; a failing sink is remembered, not fatal here."""
    try:
        runner.emit(kind, data)
    except BudgetExceeded:
        return
