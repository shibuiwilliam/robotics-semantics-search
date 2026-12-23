"""System B4: the SAME SDK primitives as one-call-per-turn tools (ADR-0024 D-9, D-13; P8-B3a).

B4 isolates "code" from "finer API": the model gets exactly the primitives of the registry (the
same documentation text, the same set-level forms, the same budgets meter, the same orchestrator
and NMS) but may emit ONE tool call per turn as a JSON object, sees an observation, and ends with
the ``result`` tool. It is driven through ``StructuredLLM.generate_json`` (no local native tool
calling exists); :class:`PolicyJsonLLM` gives the pinned local ``casp_gen`` model that interface,
so P and B4 run the same weights (equal tuning effort, D-9 rule 5).

A call is ``{"tool": name, "args": [...], "kwargs": {...}}``. Every call that returns a value
stores it under the handle ``h<turn>`` (``h1`` after the first call). A value may be written as

* ``"$h3"``: the handle h3; ``"$h3.rows"``: an allow-listed attribute of it (the attribute list of
  the SDK: ``rows``, ``ids``, ``missing``, ...); ``"$h3[col]"``: the list of the cells of column
  ``col`` of a set or table (what a policy writes as ``[row.col for row in x]``);
* ``{"call": "rate", "args": ["task_success"]}``: an aggregate constructor (``count``,
  ``count_where``, ``rate``, ``mean``, ``median``) used as an argument of ``table``. It is the only
  nesting: without it a table of five columns would need five extra turns, which would measure
  the turn cap, not the API.

Equal limits (D-9 rule 1): the wall clock, the cost-class call budgets, rows and output caps are
the task's ``Budget`` of the SAME meter that P uses; the generation limit is the frozen
``llm_calls_max`` of the task (8 turns; P has 1 + 2 repair rounds), with ``max_new_tokens`` per
turn from ``generator.yaml``. A reply that is not a valid call wastes the turn (no hidden retry:
``max_retries=0``). The result goes through the SAME ``ctx.result`` primitive (NMS, output caps,
run-level caveats). Not replayable: there is no policy (``policy_id`` is ``None``).

What B4 does NOT have, by design of the comparison: loops and conditionals over rows (that is what
the program form buys) and a deadline watcher inside a single primitive call (a call is not
interrupted; the wall clock is checked between turns).

The observation is data: it holds counts, columns and at most ``sample_rows`` rows (the same
presentation helper ``show`` as P's workspace), cut to the observation token cap, with every
string scrubbed. Its estimated tokens are the ``tokens_shown`` of the accounting.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from robosearch.casp.bench.b4_hints import (
    B4_HINT_VERSION,
    B4Advisor,
    Fix,
    bad_reply_fix,
    call_text,
    error_fix,
    handle_note,
)
from robosearch.casp.generate import params_block
from robosearch.casp.lang import BudgetExceeded, PrimitiveFailure, scrub_text
from robosearch.casp.registry import (
    RegistryError,
    estimate_tokens,
    render_reference,
    sha256_text,
)
from robosearch.casp.runtime_dir import objective_event_data, objective_from_task
from robosearch.casp.runtime_meter import STOP_KIND, BudgetMeter
from robosearch.casp.runtime_result import (
    ResultHandle,
    SegmentLedger,
    failure_result,
    finalize_result,
    make_result_primitive,
)
from robosearch.casp.runtime_trace import TraceRecorder
from robosearch.casp.sdk import (
    EpisodeSet,
    NullMeter,
    SdkEnv,
    SdkError,
    SegmentSet,
    Table,
    build_primitives,
)
from robosearch.casp.sdk.present import show
from robosearch.casp.sdk.values import Row, read_attribute
from robosearch.providers.base import (
    ClosableProviderMixin,
    PolicyGenerator,
    PolicyMessage,
    PolicyRequest,
    ProviderInfo,
    StructuredLLM,
    StructuredResult,
    Usage,
)
from robosearch.schemas import CapabilityRegistry, PolicyResult, TaskRecord
from robosearch.schemas.errors import ProviderError, StructuredOutputError

__all__ = [
    "AGGREGATE_TOOLS",
    "B4_HINT_VERSION",
    "B4_PROMPT_VERSION",
    "TASK_PARAMS_HEADING",
    "B4Call",
    "B4Options",
    "B4Outcome",
    "B4Prompt",
    "PolicyJsonLLM",
    "b4_pins",
    "load_b4_prompt",
    "solve_task_b4",
]

B4_PROMPT_VERSION: Final[str] = "casp-b4-v3"
AGGREGATE_TOOLS: Final[frozenset[str]] = frozenset(
    {"count", "count_where", "rate", "mean", "median"}
)
"""Constructors that may be written inline as ``{"call": name, "args": [...]}``."""

_PROMPT_FILE: Final[str] = "prompt_casp_b4_v3.md"
_EXAMPLES_FILE: Final[str] = "examples.yaml"
_REFERENCE_PLACEHOLDER: Final[str] = "{{SDK_REFERENCE}}"
_EXAMPLES_PLACEHOLDER: Final[str] = "{{EXAMPLES}}"
_REF: Final[re.Pattern[str]] = re.compile(
    r"^\$(h[0-9]{1,3})(?:\.([A-Za-z][A-Za-z0-9_]{0,40})|\[([A-Za-z][A-Za-z0-9_]{0,40})\])?$"
)
_MAX_DEPTH: Final[int] = 8
_OBS_CHARS: Final[int] = 400
_FIX_OBS_CHARS: Final[int] = 760
_CALL_TRACE_CHARS: Final[int] = 400
_JSON_SYSTEM: Final[str] = (
    "You answer with one JSON object and nothing else: no code fence, no explanation."
)


# ------------------------------------------------------------------------------------ the call
class B4Call(BaseModel):
    """One tool call of one turn (the schema of ``generate_json``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tool: str = Field(min_length=1, max_length=40)
    args: list[JsonValue] = Field(default_factory=lambda: [], max_length=32)
    kwargs: dict[str, JsonValue] = Field(default_factory=lambda: {})


@dataclass(frozen=True)
class B4Options:
    """Knobs of the loop; they are part of the partition options of system B4."""

    max_turns: int
    max_new_tokens: int
    observation_token_cap: int
    sample_rows: int = 5
    generation_timeout_sec: float | None = None
    task_params: bool = False
    """Supplementary variant (D-099): append the structured ``params`` of the task to the task
    block, with the wording and text P sees. ``False`` is the frozen counted B4 (byte-identical
    task block, same partition); ``True`` enters the partition options (``b4_pins``)."""


@dataclass(frozen=True)
class B4Outcome:
    """What :func:`solve_task_b4` returns (the result is always a ``PolicyResult``)."""

    task_id: str
    result: PolicyResult
    turns: int
    end_reason: Literal[
        "result",
        "turns_exhausted",
        "budget_exhausted",
        "stopped",
        "generator_error",
        "trace_failed",
    ]
    tool_errors: int
    format_errors: int
    prompt_tokens: int
    generated_tokens: int
    tokens_shown: int
    calls: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return self.end_reason == "result"


# ------------------------------------------------------------------------------------ the prompt
@dataclass(frozen=True)
class B4Prompt:
    """The static part of every B4 request and its pins."""

    text: str
    prompt_version: str
    prompt_sha256: str
    example_ids: tuple[str, ...]
    advisor: B4Advisor | None = field(default=None, compare=False)
    """The registry facts of the fix instructions of the error observations (``None``: bare
    errors, as in the first dev run)."""


def _example_text(example: Mapping[str, object]) -> str:
    calls = cast("list[dict[str, Any]]", example["calls"])
    lines = [f"### Example {example['example_id']}", f"Question: {example['question']}"]
    for number, call in enumerate(calls, 1):
        body = json.dumps(
            {k: v for k, v in call.items() if v not in ({}, [])}, ensure_ascii=False, sort_keys=True
        )
        lines.append(f"Call {number}: {body}")
    return "\n".join(lines)


def load_b4_prompt(
    config_dir: Path,
    registry: CapabilityRegistry,
    *,
    index_name: str,
    prompt_file: str = _PROMPT_FILE,
    prompt_version: str = B4_PROMPT_VERSION,
) -> B4Prompt:
    """Render the B4 system text: rules, the SAME SDK reference as P and the tool-call examples.

    ``<config_dir>/b4/prompt_casp_b4_v3.md`` holds the two placeholders; ``examples.yaml`` holds
    one tool-call sequence per ``casp-examples`` task. Every example call is validated against
    :class:`B4Call`; a malformed file is a :class:`RegistryError`. ``prompt_file`` and
    ``prompt_version`` name an older prompt (the tests re-render ``casp-b4-v2`` to pin it).
    """
    base = config_dir / "b4"
    try:
        template = (base / prompt_file).read_text(encoding="utf-8")
        raw = cast("object", yaml.safe_load((base / _EXAMPLES_FILE).read_text(encoding="utf-8")))
    except (OSError, yaml.YAMLError) as exc:
        raise RegistryError(f"cannot read the B4 prompt files ({type(exc).__name__})") from None
    for placeholder in (_REFERENCE_PLACEHOLDER, _EXAMPLES_PLACEHOLDER):
        if template.count(placeholder) != 1:
            raise RegistryError(f"{prompt_file}: {placeholder} must occur exactly once")
    if not isinstance(raw, dict) or not isinstance(
        cast("dict[str, object]", raw).get("examples"), list
    ):
        raise RegistryError(f"{_EXAMPLES_FILE}: expected an 'examples' list")
    examples = cast("list[dict[str, Any]]", cast("dict[str, object]", raw)["examples"])
    ids: list[str] = []
    for example in examples:
        ids.append(str(example.get("example_id")))
        calls = example.get("calls")
        if not isinstance(calls, list) or not calls:
            raise RegistryError(f"{_EXAMPLES_FILE}: example {ids[-1]} has no calls")
        for call in cast("list[object]", calls):
            try:
                B4Call.model_validate(call)
            except ValidationError:
                raise RegistryError(
                    f"{_EXAMPLES_FILE}: example {ids[-1]} has a malformed call"
                ) from None
    reference = render_reference(registry, index_name=index_name)
    text = template.replace(_REFERENCE_PLACEHOLDER, reference).replace(
        _EXAMPLES_PLACEHOLDER, "\n\n".join(_example_text(e) for e in examples)
    )
    return B4Prompt(
        text=text,
        prompt_version=prompt_version,
        prompt_sha256=sha256_text(text),
        example_ids=tuple(ids),
        advisor=B4Advisor.from_registry(registry, index_name=index_name),
    )


# ------------------------------------------------------------------------------------ the LLM
def _first_object(text: str) -> object:
    """The first JSON object found in ``text`` (a fenced or prose-wrapped reply is accepted)."""
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start != -1:
        try:
            value, _end = decoder.raw_decode(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(value, dict):
            return cast("object", value)
        start = text.find("{", start + 1)
    raise ValueError("no JSON object in the reply")


class PolicyJsonLLM(ClosableProviderMixin):
    """``StructuredLLM`` over a ``PolicyGenerator``: the same local weights as system P.

    One generation per attempt; the first JSON object of the raw text is validated against the
    schema. ``usage`` of the result adds the tokens of every attempt. ``max_retries`` follows the
    protocol; B4 passes 0 so that a malformed reply costs a turn (as it costs P a repair round).
    """

    def __init__(
        self, generator: PolicyGenerator, *, prompt_version: str, max_new_tokens: int
    ) -> None:
        self._generator = generator
        self._prompt_version = prompt_version
        self._max_new_tokens = max_new_tokens

    @property
    def info(self) -> ProviderInfo:
        return self._generator.info

    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        usage = Usage.zero()
        errors: list[str] = []
        last_raw: str | None = None
        for attempt in range(1 + max(0, max_retries)):
            note = "" if attempt == 0 else "\n\nYour previous reply was not a valid call. "
            request = PolicyRequest(
                system=_JSON_SYSTEM,
                messages=(PolicyMessage("user", prompt + note),),
                prompt_version=self._prompt_version,
                max_new_tokens=self._max_new_tokens,
            )
            reply = self._generator.generate(request, timeout_sec=timeout_sec)
            usage = usage + reply.usage
            last_raw = reply.text
            try:
                value = schema.model_validate(_first_object(reply.text))
            except (ValueError, ValidationError) as exc:
                errors.append(type(exc).__name__)
                continue
            return StructuredResult(value=value, usage=usage)
        raise StructuredOutputError(
            f"no valid {schema.__name__} after {1 + max(0, max_retries)} attempt(s)",
            attempts=1 + max(0, max_retries),
            last_raw_output=last_raw,
            validation_errors=errors,
        )


# ------------------------------------------------------------------------------------ references
class _RefError(SdkError):
    """A reference to a handle that does not exist or cannot be read."""


def _column_values(value: object, column: str) -> list[JsonValue]:
    if not isinstance(value, EpisodeSet | SegmentSet | Table):
        raise _RefError("WrongType", "[column] needs a set or a table")
    out: list[JsonValue] = []
    for row in value:
        if not row.has(column):
            raise _RefError(
                "UnknownColumn",
                f"no column {column!r} in this value",
                f"columns: {', '.join(row.columns)}",
            )
        out.append(row.get(column))
    return out


def _resolve(
    value: JsonValue,
    handles: Mapping[str, object],
    primitives: Mapping[str, Callable[..., object]],
    depth: int = 0,
) -> object:
    """JSON argument to a Python value (references and inline aggregate constructors)."""
    if depth > _MAX_DEPTH:
        raise _RefError("TooDeep", "arguments are nested too deeply")
    if isinstance(value, str):
        match = _REF.match(value)
        if match is None:
            if value.startswith("$"):
                raise _RefError(
                    "BadReference",
                    f"{scrub_text(value, 60)!r} is not a reference",
                    'a reference is the whole string "$h3", "$h3.rows" or "$h3[column]"',
                )
            return value
        name, attribute, column = match.groups()
        if name not in handles:
            raise _RefError("UnknownHandle", f"there is no handle {name} yet")
        target = handles[name]
        if attribute is not None:
            return read_attribute(target, attribute)
        if column is not None:
            return _column_values(target, column)
        return target
    if isinstance(value, list):
        return [_resolve(v, handles, primitives, depth + 1) for v in value]
    if isinstance(value, dict):
        if "call" in value:
            if set(value) - {"call", "args"} or not isinstance(value["call"], str):
                raise _RefError("BadCall", 'an inline call is {"call": name, "args": [...]}')
            name = value["call"]
            if name not in AGGREGATE_TOOLS:
                raise _RefError(
                    "BadCall", f"only {', '.join(sorted(AGGREGATE_TOOLS))} may be written inline"
                )
            args = value.get("args", [])
            if not isinstance(args, list):
                raise _RefError("BadCall", "args of an inline call must be a list")
            return primitives[name](*[_resolve(a, handles, primitives, depth + 1) for a in args])
        return {k: _resolve(v, handles, primitives, depth + 1) for k, v in value.items()}
    return value


# ------------------------------------------------------------------------------------ observation
def _describe(
    value: object,
    handle: str,
    quiet: SdkEnv,
    *,
    rows: int,
    cap: int,
) -> str:
    """The observation text of a value: JSON data, cut until it fits ``cap`` estimated tokens."""
    if isinstance(value, EpisodeSet | SegmentSet | Table | Row):
        kind = (
            "episode_set"
            if isinstance(value, EpisodeSet)
            else "segment_set"
            if isinstance(value, SegmentSet)
            else "table"
            if isinstance(value, Table)
            else "row"
        )
        for n in range(rows, -1, -1):
            body: dict[str, JsonValue] = {"handle": handle, "kind": kind}
            if not isinstance(value, Row):
                body["count"] = len(value)
            if n > 0:
                try:
                    shown = cast("object", json.loads(show(quiet, value, n)))
                except (SdkError, ValueError):
                    shown = None
                if isinstance(shown, dict):
                    body["data"] = cast("JsonValue", shown)
            text = json.dumps(body, ensure_ascii=False, sort_keys=True)
            if estimate_tokens(text) <= cap:
                return text
        return json.dumps({"handle": handle, "kind": kind}, sort_keys=True)
    text = scrub_text(repr(value), _OBS_CHARS)
    return json.dumps({"handle": handle, "value": text, "is_data": True}, ensure_ascii=False)


def _error_text(
    code: str,
    message: str,
    hint: str | None,
    *,
    fix: Fix | None = None,
    echo: str | None = None,
    no_handle: str | None = None,
    calls_left: int | None = None,
) -> str:
    """The observation of a failed turn: the error, the nearest valid form (``fix``), the start of
    the reply when it was not a call, the handle that does NOT exist and the calls left."""
    body: dict[str, JsonValue] = {"error": code, "message": scrub_text(message, _OBS_CHARS)}
    if hint:
        body["hint"] = scrub_text(hint, _OBS_CHARS)
    if fix is not None:
        body["fix"] = scrub_text(fix.text, _FIX_OBS_CHARS)
        if fix.send:
            body["send"] = [*fix.send]
        if fix.example is not None:
            body["example"] = fix.example
    if echo:
        body["your_reply"] = echo
    if no_handle is not None:
        body["no_handle"] = no_handle
    if calls_left is not None:
        body["calls_left"] = calls_left
    return json.dumps(body, ensure_ascii=False, sort_keys=True)


# ------------------------------------------------------------------------------------ the loop
TASK_PARAMS_HEADING: Final[str] = (
    "Parameters of the request (data, JSON; copy exact column names, filter values, thresholds "
    "and event names from it):"
)
"""The heading of the optional params block (the variant ``task_params``)."""


def _task_block(task: TaskRecord, language: str, turns: int, *, task_params: bool = False) -> str:
    question = task.text_en if language == "en" else task.text_ja
    params = f"\n{TASK_PARAMS_HEADING}\n{params_block(task.params)}\n\n" if task_params else ""
    return (
        f"## Task\nTASK_ID: {task.task_id}\n{question}\n{params}"
        f"You have at most {turns} tool calls in total, the final `result` call included. A call "
        "that fails, or a reply that is not a valid call, still uses one of them; the last call "
        "must be `result`."
    )


def _call_line(turn: int, turns: int) -> str:
    """The line that asks for the next call (it names the call number and the cap)."""
    if turn >= turns:
        return (
            f"\nCall {turn} of {turns}, your LAST call, so it must be `result` (one JSON object):"
        )
    return f"\nCall {turn} of {turns} ({turns - turn} left after it; one JSON object):"


def solve_task_b4(
    task: TaskRecord,
    *,
    llm: StructuredLLM,
    prompt: B4Prompt,
    env: SdkEnv,
    meter: BudgetMeter,
    recorder: TraceRecorder,
    language: Literal["en", "ja"] = "en",
    options: B4Options,
) -> B4Outcome:
    """Run one task of system B4 (see the module docstring); never raises for a model, a tool or
    a budget failure: the outcome holds an honest ``PolicyResult``."""
    primitives = build_primitives(env)
    ledger = SegmentLedger()
    owner = object()
    primitives["result"] = make_result_primitive(env, meter, ledger, owner)
    quiet = replace(
        env, meter=NullMeter(), observations=[], observation_token_cap=options.observation_token_cap
    )
    handles: dict[str, object] = {}
    handle_notes: dict[str, str] = {}
    advisor = prompt.advisor
    previous_failed: str | None = None
    transcript: list[str] = []
    calls: list[str] = []
    counters = {"tool_errors": 0, "format_errors": 0, "prompt": 0, "generated": 0, "shown": 0}
    clock = meter.clock
    block = _task_block(task, language, options.max_turns, task_params=options.task_params)
    head = f"{prompt.text}\n\n{block}"
    trace_ok = True

    def emit(
        kind: Literal["objective", "generate", "observe", "stop"],
        data: dict[str, JsonValue],
        cell: int | None = None,
    ) -> None:
        nonlocal trace_ok
        try:
            recorder.emit(kind, data, cell=cell)
        except OSError:
            trace_ok = False

    emit("objective", objective_event_data(objective_from_task(task, language)))

    def finish(result: PolicyResult, end_reason: str, turns: int) -> B4Outcome:
        emit(
            "stop",
            {
                "termination_reason": result.termination_reason,
                "end_reason": end_reason,
                "ok": end_reason == "result",
                "fell_back": False,
                "attempts": turns,
            },
        )
        return B4Outcome(
            task_id=task.task_id,
            result=result,
            turns=turns,
            end_reason=cast("Any", end_reason if trace_ok else "trace_failed"),
            tool_errors=counters["tool_errors"],
            format_errors=counters["format_errors"],
            prompt_tokens=counters["prompt"],
            generated_tokens=counters["generated"],
            tokens_shown=counters["shown"],
            calls=tuple(calls),
        )

    def failed(
        termination: Literal["error", "budget_exhausted", "stopped"], reason: str
    ) -> PolicyResult:
        return failure_result(
            termination=termination,
            reason=reason,
            caveats=env.provenance.caveats(),
            trace_id=env.trace_id,
            policy_id=None,
        )

    turn = 0
    while turn < options.max_turns:
        turn += 1
        try:
            meter.check_stop()
            meter.check_deadline()
        except BudgetExceeded as exc:
            stopped = exc.kind == STOP_KIND
            return finish(
                failed("stopped" if stopped else "budget_exhausted", f"{exc.kind}: {exc.message}"),
                "stopped" if stopped else "budget_exhausted",
                turn - 1,
            )
        request_text = (
            head
            + "\n\n## Transcript\n"
            + "\n".join(transcript)
            + _call_line(turn, options.max_turns)
        )
        t0 = clock()
        call: B4Call | None = None
        usage: Usage | None = None
        raw_estimate = 0
        error_obs: str | None = None
        error_code: str | None = None
        bad_reply: tuple[Fix, str] | None = None
        try:
            reply = llm.generate_json(
                request_text, B4Call, max_retries=0, timeout_sec=options.generation_timeout_sec
            )
            call, usage = reply.value, reply.usage
        except StructuredOutputError as exc:
            counters["format_errors"] += 1
            error_code = "BadReply"
            raw_estimate = estimate_tokens(exc.last_raw_output or "")
            bad_reply = bad_reply_fix(exc.last_raw_output) if advisor is not None else None
            error_obs = _error_text(
                "BadReply",
                "the reply was not one valid call object",
                'reply {"tool": ..., "args": [...], "kwargs": {...}}',
                fix=None if bad_reply is None else bad_reply[0],
                echo=None if bad_reply is None else bad_reply[1],
                no_handle=None if advisor is None else f"h{turn}",
                calls_left=None if advisor is None else options.max_turns - turn,
            )
        except ProviderError as exc:
            seconds = round(max(0.0, clock() - t0), 6)
            emit(
                "generate",
                {
                    "attempt": turn - 1,
                    "ok": False,
                    "error": scrub_text(f"{type(exc).__name__}: {exc}", 300),
                    "seconds": seconds,
                },
                turn - 1,
            )
            return finish(failed("error", "the generator failed"), "generator_error", turn)
        seconds = round(max(0.0, clock() - t0), 6)
        prompt_tokens = (
            usage.input_tokens
            if usage is not None and usage.input_tokens
            else estimate_tokens(request_text)
        )
        if usage is not None and usage.output_tokens:
            generated = usage.output_tokens
        elif call is not None:
            generated = estimate_tokens(call.model_dump_json())
        else:
            generated = raw_estimate
        counters["prompt"] += prompt_tokens
        counters["generated"] += generated
        emit(
            "generate",
            {
                "attempt": turn - 1,
                "ok": True,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated,
                "max_new_tokens": options.max_new_tokens,
                "seconds": seconds,
                "tool": None if call is None else call.tool,
                "call": None
                if call is None
                else scrub_text(call_text(call.tool, call.args, call.kwargs), _CALL_TRACE_CHARS),
            },
            turn - 1,
        )
        try:
            meter.charge_generation(tokens=generated)
        except BudgetExceeded as exc:
            return finish(
                failed("budget_exhausted", f"{exc.kind}: {exc.message}"), "budget_exhausted", turn
            )
        value: object = None
        have_value = False
        done: PolicyResult | None = None
        if call is not None:
            calls.append(call.tool)
            try:
                if call.tool not in primitives:
                    raise SdkError(
                        "UnknownPrimitive",
                        f"there is no tool {call.tool!r}",
                        "use a tool of the reference",
                    )
                meter.on_primitive_call(call.tool)
                args = [_resolve(a, handles, primitives) for a in call.args]
                kwargs = {k: _resolve(v, handles, primitives) for k, v in call.kwargs.items()}
                value = primitives[call.tool](*args, **kwargs)
                have_value = True
                ledger.harvest(value)
                if isinstance(value, ResultHandle):
                    if value.owner is not owner:
                        raise SdkError("ForeignHandle", "a result of another run")
                    final = finalize_result(
                        value.draft,
                        caveats=env.provenance.caveats(),
                        trace_id=env.trace_id,
                        policy_id="0" * 64,
                    )
                    done = final.model_copy(update={"policy_id": None})
            except BudgetExceeded as exc:
                stopped = exc.kind == STOP_KIND
                return finish(
                    failed(
                        "stopped" if stopped else "budget_exhausted", f"{exc.kind}: {exc.message}"
                    ),
                    "stopped" if stopped else "budget_exhausted",
                    turn,
                )
            except (SdkError, PrimitiveFailure) as exc:
                counters["tool_errors"] += 1
                error_code = exc.code
                fix = (
                    None
                    if advisor is None
                    else error_fix(
                        advisor,
                        code=exc.code,
                        message=exc.message,
                        tool=call.tool,
                        args=call.args,
                        kwargs=call.kwargs,
                        turn=turn,
                        max_turns=options.max_turns,
                        handle_notes=handle_notes,
                        repeated=previous_failed == call.model_dump_json(),
                    )
                )
                error_obs = _error_text(
                    exc.code,
                    exc.message,
                    exc.hint,
                    fix=fix,
                    no_handle=None if advisor is None else f"h{turn}",
                    calls_left=None if advisor is None else options.max_turns - turn,
                )
            except Exception as exc:  # a tool must never abort the loop with a bare exception
                counters["tool_errors"] += 1
                error_code = "InternalError"
                error_obs = _error_text(
                    "InternalError",
                    f"the tool failed ({type(exc).__name__})",
                    None,
                    no_handle=None if advisor is None else f"h{turn}",
                    calls_left=None if advisor is None else options.max_turns - turn,
                )
        if done is not None:
            return finish(done, "result", turn)
        handle = f"h{turn}"
        previous_failed = (
            call.model_dump_json() if error_obs is not None and call is not None else None
        )
        if error_obs is not None:
            observation = error_obs
        elif have_value:
            handles[handle] = value
            handle_notes[handle] = handle_note(value)
            observation = _describe(
                value, handle, quiet, rows=options.sample_rows, cap=options.observation_token_cap
            )
        else:
            observation = _error_text("NoCall", "no call was made", None)
        shown = estimate_tokens(observation)
        counters["shown"] += shown
        emit(
            "observe",
            {
                "estimated_tokens": shown,
                "n_handles": len(handles),
                "n_samples": 0,
                "n_errors": int(error_obs is not None),
                "error": error_code,
            },
            turn - 1,
        )
        shown_call = (
            "(no valid call)" if call is None else call.model_dump_json(exclude_defaults=True)
        )
        transcript.append(f"Call {turn}: {shown_call}\nObservation {turn}: {observation}")
    return finish(
        failed(
            "budget_exhausted",
            f"the budget of {options.max_turns} tool calls is spent without a result",
        ),
        "turns_exhausted",
        turn,
    )


def b4_pins(
    prompt: B4Prompt,
    *,
    max_new_tokens: int,
    observation_token_cap: int,
    sample_rows: int = 5,
    task_params: bool = False,
) -> dict[str, JsonValue]:
    """The generation options of system B4 that go into the options hash (a new value is a new
    partition: the CaSP rule). The turn cap is the frozen ``llm_calls_max`` of each task.

    ``task_params`` adds the key ``task_params: true`` ONLY when set: the default dict (hence the
    options digest and the partition of the counted run ``p8-v1-B4``) is unchanged."""
    pins: dict[str, JsonValue] = {
        "system": "B4",
        "protocol": "one JSON tool call per turn through generate_json, max_retries 0",
        "hint_text": B4_HINT_VERSION,
        "nested_aggregates": [*sorted(AGGREGATE_TOOLS)],
        "references": ["$h", "$h.attr", "$h[col]"],
        "max_turns": "llm_calls_max of the frozen task",
        "max_new_tokens": max_new_tokens,
        "observation_token_cap": observation_token_cap,
        "sample_rows": sample_rows,
        "prompt_sha256": prompt.prompt_sha256,
        "examples": [*prompt.example_ids],
    }
    if task_params:
        pins["task_params"] = True
    return pins
