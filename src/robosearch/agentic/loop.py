"""The ER agent loop: one episode of one arm of one task (ADR-0023 addendum A-20, A-21).

Rules (all tested on the mock policy):

* **Stateless, blocking.** The whole history is resent every turn (``ERAgentRequest.messages``); a
  model's ``thought_signature`` goes back unchanged in its own message. At most ONE call per turn
  counts: a further call receives the result ``ignored: one call per turn`` because every call id
  needs a result. The loop executes the call and answers before the next turn.
* **Limits.** 3 attempts, 12 model turns (every turn counts, an invalid call included), 6 tool calls
  (arm ``t``; a further call is the error ``tool budget exhausted`` and still costs a turn). After
  the last allowed attempt, and before the last allowed turn, the loop adds the user message
  ``No attempts left. Call finish.`` and gives that one last turn; ``run_attempt`` is refused from
  then on. An episode that ends without an attempt scores as a failure (``no_attempt``).
* **Invalid calls** (``ERAgentTurn.invalid_reason``): answered with an error result (a reminder
  when the model made no call at all); no physics runs; the turn still counts.
* **Arms N and T** differ only in the toolbox (arm ``n`` has none) and in the one sentence of the
  task prompt (``AgentConfig.task_prompt``).
* **Sealed outcomes** (A-18 rule 2): this module sees frames, times, an attempt key and validation
  errors, never an outcome. It imports neither ``storage.agent_store`` nor anything that can open a
  sealed file (a unit test scans its imports). Revealing is the harness's job, after ``finish``.
* **Resume.** With a journal the turns already answered are replayed without a model call.

Attempt numbers are 1-based and are the ``k`` of the frame labels ``A<k>F<j>-<phase>``; the loop
relabels the frames of an observation, so the numbering is the loop's.

**No realised time reaches the model** (A-34). An attempt that diverges ends early, so its realised
duration, shown as a time, would reveal the outcome. The labels carry the phase word (``start``,
``third``, ``two-thirds``, ``end``) instead, and the model-facing ``ERFrame.t_sec`` is the constant
:data:`FRAME_TIME_PLACEHOLDER_SEC` (the provider prints ``t=`` beside a frame; the system
instruction says that the value is a placeholder). The realised stored frame times stay in the
trace record (``ERAgentAttemptRecord.frame_times_sec``, invariant 2) and never enter a prompt.

**Provider failures** (A-37): a turn whose ``invalid_reason`` starts with
``provider_error: <class>`` (the adapter's form of a paid error that does not stop the run) and a
``ProviderError`` of that kind that still escapes ``agent_turn`` are failed turns with that
``error_class``; the turn counts, the journal keeps it (a resume does not ask it again). Errors
that stop the run (:func:`robosearch.agentic.failures.stops_run`) propagate.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol, runtime_checkable

from pydantic import JsonValue, ValidationError

from robosearch.agentic.base import (
    AgentRunState,
    AgentTask,
    AgentToolbox,
    AttemptObservation,
    AttemptRunner,
)
from robosearch.agentic.config import AgentConfig
from robosearch.agentic.failures import (
    failed_turn_reason,
    is_failed_turn_error,
    parse_provider_error_class,
)
from robosearch.agentic.journal import (
    JournalMismatchError,
    RequestRecorder,
    TurnJournal,
    entry_from_turn,
    turn_from_entry,
)
from robosearch.providers.base import (
    ERAgentMessage,
    ERAgentReasoner,
    ERAgentRequest,
    ERAgentTurn,
    ERFrame,
    ERToolCall,
    ERToolResult,
    Usage,
)
from robosearch.schemas.er import (
    AGENT_SEARCH_TOOL_NAMES,
    AgentArm,
    AgentEndedBy,
    ERAgentAttemptRecord,
    ERAgentToolCallRecord,
    ERAgentTraceRecord,
    ERAgentTurnRecord,
    ERErrorClass,
    ERPartition,
    ERUsage,
    FinishArgs,
    RunAttemptArgs,
)
from robosearch.schemas.errors import ProviderError

__all__ = [
    "FRAME_PHASES",
    "FRAME_TIME_PLACEHOLDER_SEC",
    "INITIAL_LABEL",
    "EpisodeResult",
    "EpisodeStats",
    "InitialFrameSource",
    "RunStopped",
    "TurnGate",
    "run_agent_episode",
]

INITIAL_LABEL: Final[str] = "I0-initial-scene"
FRAME_PHASES: Final[tuple[str, ...]] = ("start", "third", "two-thirds", "end")
"""The phase word of frame ``j`` of an attempt (frames at 0, T/3, 2T/3 and T; A-34)."""
FRAME_TIME_PLACEHOLDER_SEC: Final[float] = 0.0
_ERROR_CAP: Final[int] = 400


class RunStopped(RuntimeError):
    """A kill switch fired before a model turn (STOP file, budget, call cap); resumable."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@runtime_checkable
class TurnGate(Protocol):
    """Asked before every live model turn; a non-``None`` answer stops the run cleanly."""

    def check(self) -> str | None: ...


@runtime_checkable
class InitialFrameSource(Protocol):
    """The initial frame ``I0`` of a task (third person, 320 x 240, the scene before any motion)."""

    def initial_frame(self, task: AgentTask) -> ERFrame: ...


@dataclass(frozen=True, slots=True)
class EpisodeStats:
    """Counters of one episode (no outcome information)."""

    turns: int
    invalid_turns: int
    attempts: int
    tool_calls: Mapping[str, int]  # executed calls by tool name (search tools, run_attempt, finish)
    refused_calls: int  # valid calls refused by a limit (tool budget, no attempts left)
    usd: float  # summed usage, replayed turns included
    live_calls: int  # model requests that were actually sent (not replayed, not cache hits)
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """The trace record (no ``reveal`` yet) and the counters of one finished episode."""

    record: ERAgentTraceRecord
    stats: EpisodeStats


@dataclass(slots=True)
class _Reaction:
    """What the loop answered to one turn."""

    results: list[ERToolResult] = field(default_factory=lambda: [])
    user_text: str | None = None  # reminder (no call at all)
    frames: tuple[ERFrame, ...] = ()
    message_text: str = ""
    status: Literal["ok", "failed"] = "ok"
    result_text: str = ""
    finished: bool = False
    chosen: int | None = None
    executed: str | None = None  # tool name actually executed
    refused: bool = False
    error_class: ERErrorClass | None = None  # of a failed turn (default: invalid_output)


def _clip(text: str) -> str:
    return text if len(text) <= _ERROR_CAP else text[: _ERROR_CAP - 1] + "…"


def _notice(messages: list[ERAgentMessage], text: str) -> None:
    """Add ``text`` as the last user message (joined into a trailing user message)."""
    last = messages[-1]
    if last.role == "user":
        messages[-1] = ERAgentMessage(
            role="user", text=f"{last.text} {text}".strip(), frames=last.frames
        )
    else:
        messages.append(ERAgentMessage(role="user", text=text))


def _phase(j: int, count: int) -> str:
    if count == len(FRAME_PHASES):
        return FRAME_PHASES[j]
    return "start" if j == 0 else "end" if j == count - 1 else f"p{j}"


def _relabel(frames: Sequence[ERFrame], attempt_index: int) -> tuple[ERFrame, ...]:
    """The frames as the model sees them: ``A<k>F<j>-<phase>``, no realised time (A-34)."""
    return tuple(
        ERFrame(
            image=f.image,
            t_sec=FRAME_TIME_PLACEHOLDER_SEC,
            camera=f.camera,
            label=f"A{attempt_index}F{j}-{_phase(j, len(frames))}",
        )
        for j, f in enumerate(frames)
    )


def _failed_provider_turn(exc: ProviderError, request_sha256: str) -> ERAgentTurn:
    """The failed turn made from a provider error that does not stop the run (A-37)."""
    usage_value: object = getattr(exc, "usage", None)
    return ERAgentTurn(
        text="",
        tool_calls=(),
        thought_signature=None,
        usage=usage_value if isinstance(usage_value, Usage) else None,
        request_sha256=request_sha256,
        response_text="",
        served_model_version=None,
        invalid_reason=failed_turn_reason(exc),
    )


def _usage_of(turn: ERAgentTurn) -> ERUsage | None:
    if turn.usage is None:
        return None
    return ERUsage(input_tokens=turn.usage.input_tokens, output_tokens=turn.usage.output_tokens)


def run_agent_episode(
    *,
    task: AgentTask,
    arm: AgentArm,
    config: AgentConfig,
    reasoner: ERAgentReasoner,
    toolbox: AgentToolbox,
    runner: AttemptRunner,
    initial_frames: InitialFrameSource,
    partition: ERPartition,
    journal: TurnJournal | None = None,
    recorder: RequestRecorder | None = None,
    gate: TurnGate | None = None,
) -> EpisodeResult:
    """Run one episode and return its trace record (without ``reveal``) and counters.

    Raises:
        RunStopped: ``gate`` asked to stop before a live turn (journal and attempts are kept).
        JournalMismatchError: a journaled turn answers a different request than the one built now.
        AttemptInfrastructureError: the attempt worker failed (the harness re-runs the pair once).
        ProviderError: the model call failed (budget, unavailable, ...); propagated as is.
    """
    if arm == "n" and toolbox.declarations:
        raise ValueError("arm n has no tools: pass a toolbox without declarations")
    if arm == "t" and not toolbox.declarations:
        raise ValueError("arm t needs a toolbox with declarations")
    limits, prompts = config.limits, config.prompts
    declarations = (*toolbox.declarations, *config.action_declarations())
    initial = initial_frames.initial_frame(task)
    first = ERFrame(
        image=initial.image,
        t_sec=FRAME_TIME_PLACEHOLDER_SEC,
        camera=initial.camera,
        label=INITIAL_LABEL,
    )
    prompt = config.task_prompt(
        arm=arm,
        robot_model=task.robot_model,
        task_type=task.task_type,
        target_shape=task.target_shape,
        goal_sentence=task.goal_sentence,
    )
    messages: list[ERAgentMessage] = [ERAgentMessage(role="user", text=prompt, frames=(first,))]
    state = AgentRunState(task_id=task.task_id)
    attempts: list[ERAgentAttemptRecord] = []
    ctx = _Ctx(
        task=task,
        config=config,
        toolbox=toolbox,
        runner=runner,
        state=state,
        attempts=attempts,
    )
    replay = list(journal.entries()) if journal is not None else []
    if recorder is not None:
        recorder.begin()

    turn_records: list[ERAgentTurnRecord] = []
    executed: dict[str, int] = {}
    refused = 0
    forced: Literal["attempts", "turns"] | None = None
    forced_before_turn: Literal["attempts", "turns"] | None = None
    attempt_cap_message_sent = False
    chosen: int | None = None
    finished = False
    recorded = 0
    usd = 0.0
    live_calls = in_tokens = out_tokens = 0

    for index in range(limits.max_turns):
        if index == limits.max_turns - 1 and forced is None:
            forced = "turns"
            _notice(messages, prompts.forced_finish)
        forced_before_turn = forced
        if forced == "attempts":
            attempt_cap_message_sent = True  # this request carries the forced-finish message
        request = ERAgentRequest(
            system_instruction=prompts.system_instruction,
            messages=tuple(messages),
            tools=declarations,
            max_output_tokens=config.generation.max_output_tokens,
            thinking_level=config.generation.thinking_level,
        )
        if recorder is not None:
            recorder.record(index, request, recorded)
        recorded = len(messages)
        content = request.content_sha256
        if index < len(replay):
            entry = replay[index]
            if entry.content_sha256 != content:
                raise JournalMismatchError(
                    f"journaled turn {index} of {task.task_id} answers a different request"
                )
            turn = turn_from_entry(entry)
        else:
            if gate is not None:
                reason = gate.check()
                if reason is not None:
                    raise RunStopped(reason)
            try:
                turn = reasoner.agent_turn(request)
            except ProviderError as exc:
                if not is_failed_turn_error(exc):
                    raise  # stops the run: the harness stops it, resumable, nothing excluded
                turn = _failed_provider_turn(exc, content)
            if journal is not None:
                journal.append(entry_from_turn(index, content, turn))
            if turn.usage is None or not turn.usage.cached:
                live_calls += 1
        if turn.usage is not None:
            usd += turn.usage.cost_usd
            in_tokens += turn.usage.input_tokens
            out_tokens += turn.usage.output_tokens

        reaction = _react(turn, ctx, forced)
        if reaction.executed is not None:
            executed[reaction.executed] = executed.get(reaction.executed, 0) + 1
        if reaction.refused:
            refused += 1

        calls = turn.tool_calls
        model_text = turn.text if (turn.text.strip() or calls) else prompts.empty_model_text
        messages.append(
            ERAgentMessage(
                role="model",
                text=model_text,
                tool_calls=calls,
                thought_signature=turn.thought_signature,
            )
        )
        if calls:
            messages.append(
                ERAgentMessage(
                    role="tool",
                    text=reaction.message_text,
                    frames=reaction.frames,
                    tool_results=tuple(reaction.results),
                )
            )
        elif reaction.user_text is not None:
            messages.append(ERAgentMessage(role="user", text=reaction.user_text))

        turn_records.append(_turn_record(index, turn, reaction))
        if reaction.finished:
            finished = True
            chosen = reaction.chosen
            break
        if forced is not None:
            break  # that was the one last turn
        if len(attempts) >= limits.max_attempts:
            forced = "attempts"
            _notice(messages, prompts.forced_finish)

    ended_by: AgentEndedBy
    if not attempts:
        ended_by = "no_attempt"
    elif finished and forced_before_turn is None:
        ended_by = "finish"
    elif attempt_cap_message_sent:
        ended_by = "attempt_cap_forced"
    else:
        ended_by = "step_cap"
    counted: int | None = None
    if attempts:
        counted = chosen if chosen is not None else attempts[-1].index
    record = ERAgentTraceRecord.model_validate(
        {
            "task_id": task.task_id,
            "arm": arm,
            "partition": partition.model_dump(mode="json"),
            "turns": [t.model_dump(mode="json") for t in turn_records],
            "attempts": [a.model_dump(mode="json") for a in attempts],
            "final": {"finish_attempt_index": counted, "ended_by": ended_by},
        }
    )
    stats = EpisodeStats(
        turns=len(turn_records),
        invalid_turns=sum(1 for t in turn_records if t.status == "failed"),
        attempts=len(attempts),
        tool_calls=dict(sorted(executed.items())),
        refused_calls=refused,
        usd=usd,
        live_calls=live_calls,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
    )
    return EpisodeResult(record=record, stats=stats)


# ---------------------------------------------------------------------------------- one turn
@dataclass(slots=True)
class _Ctx:
    task: AgentTask
    config: AgentConfig
    toolbox: AgentToolbox
    runner: AttemptRunner
    state: AgentRunState
    attempts: list[ERAgentAttemptRecord]


def _react(turn: ERAgentTurn, ctx: _Ctx, forced: Literal["attempts", "turns"] | None) -> _Reaction:
    prompts = ctx.config.prompts
    reaction = _Reaction()
    reaction.error_class = parse_provider_error_class(turn.invalid_reason)
    if not turn.tool_calls:
        reaction.status = "failed"
        reaction.user_text = prompts.no_call_reminder
        reaction.result_text = prompts.no_call_reminder
        return reaction
    first, *extras = turn.tool_calls
    reaction.results.append(_first_result(first, reaction, turn, ctx, forced))
    for extra in extras:
        reaction.results.append(
            ERToolResult(
                call_id=extra.call_id,
                name=extra.name,
                text=prompts.extra_call_ignored,
                is_error=True,
            )
        )
    return reaction


def _first_result(
    call: ERToolCall,
    reaction: _Reaction,
    turn: ERAgentTurn,
    ctx: _Ctx,
    forced: Literal["attempts", "turns"] | None,
) -> ERToolResult:
    prompts, limits, attempts = ctx.config.prompts, ctx.config.limits, ctx.attempts

    def result(text: str, *, error: bool) -> ERToolResult:
        reaction.result_text = text
        return ERToolResult(call_id=call.call_id, name=call.name, text=text, is_error=error)

    if turn.invalid_reason is not None:
        reaction.status = "failed"
        return result(_clip(f"Error: {turn.invalid_reason}"), error=True)
    if call.name == "finish":
        try:
            finish = FinishArgs.model_validate(call.arguments)
        except ValidationError:
            reaction.status = "failed"
            return result("Error: invalid arguments for finish.", error=True)
        made = len(attempts)
        index = finish.attempt_index
        if index is not None and not 1 <= index <= made:
            reaction.status = "failed"
            listed = ", ".join(str(a.index) for a in attempts) or "none"
            return result(
                _clip(prompts.bad_attempt_index.format(attempt_index=index, made=listed)),
                error=True,
            )
        reaction.finished = True
        reaction.executed = "finish"
        reaction.chosen = index if index is not None else (made if made else None)
        if reaction.chosen is None:
            return result(prompts.finish_no_attempt, error=False)
        return result(prompts.finish_result.format(attempt_index=reaction.chosen), error=False)
    if call.name == "run_attempt":
        if forced is not None or len(attempts) >= limits.max_attempts:
            reaction.refused = True
            return result(prompts.no_attempts_left, error=True)
        try:
            args = RunAttemptArgs.model_validate(call.arguments)
        except ValidationError:
            reaction.status = "failed"
            return result("Error: invalid arguments for run_attempt.", error=True)
        observation = ctx.runner.run(ctx.task, args)
        number = len(attempts) + 1
        reaction.frames = _relabel(observation.frames, number)
        attempts.append(_attempt_record(number, args, observation))
        reaction.executed = "run_attempt"
        return result(prompts.attempt_result.format(attempt_index=number), error=False)
    if call.name in AGENT_SEARCH_TOOL_NAMES:
        if ctx.state.tool_calls_used >= limits.max_tool_calls:
            reaction.refused = True
            return result(prompts.tool_budget_exhausted, error=True)
        tool_result = ctx.toolbox.execute(call, ctx.state)
        reaction.executed = call.name
        reaction.result_text = tool_result.text
        return tool_result
    reaction.status = "failed"
    return result(_clip(f"Error: unknown tool {call.name!r}."), error=True)


def _attempt_record(
    number: int, args: RunAttemptArgs, observation: AttemptObservation
) -> ERAgentAttemptRecord:
    return ERAgentAttemptRecord(
        index=number,
        args=args,
        attempt_key=observation.attempt_key,
        frame_times_sec=observation.frame_times_sec,
        frame_sha256s=observation.frame_sha256s,
    )


def _turn_record(index: int, turn: ERAgentTurn, reaction: _Reaction) -> ERAgentTurnRecord:
    call = turn.tool_calls[0] if turn.tool_calls else None
    payload: dict[str, JsonValue] = {
        "index": index,
        "request_sha256": turn.request_sha256,
        "response_sha256": hashlib.sha256(turn.response_text.encode("utf-8")).hexdigest(),
        "response_text": turn.response_text,
        "thought_signature": turn.thought_signature,
        "tool_call": (
            None
            if call is None
            else ERAgentToolCallRecord(
                name=call.name, arguments_json=call.arguments_json
            ).model_dump(mode="json")
        ),
        "tool_result_text": reaction.result_text,
        "status": reaction.status,
        "error_class": (
            (reaction.error_class or ERErrorClass.invalid_output).value
            if reaction.status == "failed"
            else None
        ),
        "usage": (
            usage.model_dump(mode="json") if (usage := _usage_of(turn)) is not None else None
        ),
        "served_model_version": turn.served_model_version,
    }
    return ERAgentTurnRecord.model_validate(payload)
