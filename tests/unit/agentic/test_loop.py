"""The agent loop on the mock policy and on scripted turns (ADR-0023 A-20, A-21)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from robosearch.agentic.base import AgentRunState, AgentTask, AttemptInfrastructureError
from robosearch.agentic.config import AgentConfig, build_partition, load_agent_config
from robosearch.agentic.journal import (
    JournalMismatchError,
    MemoryRequestRecorder,
    MemoryTurnJournal,
)
from robosearch.agentic.loop import EpisodeResult, RunStopped, run_agent_episode
from robosearch.agentic.tools import EmptyToolbox, RoboSearchToolbox, ToolLimits
from robosearch.providers.base import ERAgentTurn, ERToolCall, ERToolResult, Usage
from robosearch.providers.mock_er import MockERAgent
from robosearch.schemas.er import ERPartition
from tests.unit.agentic._fakes import (
    FakeCatalog,
    FakePhysics,
    FakeSearcher,
    FakeSim,
    ScriptedReasoner,
    ScriptedTurn,
    attempt_turn,
    finish_turn,
    make_episode,
    make_segment_doc,
    make_task,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def config() -> AgentConfig:
    return load_agent_config()


@pytest.fixture(scope="module")
def partition(config: AgentConfig) -> ERPartition:
    return build_partition(config, provider="mock", model="mock-er-agent")


def _t_toolbox(config: AgentConfig) -> RoboSearchToolbox:
    segments = [make_segment_doc(i, task_success=False) for i in range(3)]
    episodes = [make_episode(i, success=False, mode="slip") for i in range(3)]
    return RoboSearchToolbox(
        searcher=FakeSearcher(segments),
        catalog=FakeCatalog(episodes),
        declarations=config.search_declarations(),
        limits=ToolLimits(),
    )


def _run(
    config: AgentConfig,
    partition: ERPartition,
    reasoner: Any,
    *,
    arm: str = "n",
    sim: FakeSim | None = None,
    toolbox: Any = None,
    task: AgentTask | None = None,
    **kwargs: Any,
) -> tuple[EpisodeResult, FakeSim]:
    sim = sim or FakeSim(FakePhysics())
    if toolbox is None:
        toolbox = EmptyToolbox() if arm == "n" else _t_toolbox(config)
    result = run_agent_episode(
        task=task or make_task(),
        arm=arm,  # type: ignore[arg-type]
        config=config,
        reasoner=reasoner,
        toolbox=toolbox,
        runner=sim,
        initial_frames=sim,
        partition=partition,
        **kwargs,
    )
    return result, sim


def _names(result: EpisodeResult) -> list[str | None]:
    return [t.tool_call.name if t.tool_call else None for t in result.record.turns]


# ------------------------------------------------------------------------------- arm N and T
def test_arm_n_never_calls_a_search_tool_and_never_declares_one(
    config: AgentConfig, partition: ERPartition
) -> None:
    agent = MockERAgent(max_attempts=2, search_calls=6)
    spy = ScriptedSpy(agent)
    result, sim = _run(config, partition, spy, arm="n")
    assert set(_names(result)) <= {"run_attempt", "finish"}
    for request in spy.requests:
        assert [t.name for t in request.tools] == ["run_attempt", "finish"]
    assert result.record.arm == "n"
    assert result.record.final.ended_by == "finish"
    assert len(result.record.attempts) == 2 == len(sim.calls)
    assert result.stats.tool_calls == {"run_attempt": 2, "finish": 1}


class ScriptedSpy:
    """Wraps a reasoner and records the requests (the mock keeps no history)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.requests: list[Any] = []

    @property
    def info(self) -> Any:
        return self._inner.info

    def close(self) -> None:
        return None

    def agent_turn(self, request: Any, *, timeout_sec: float | None = None) -> ERAgentTurn:
        self.requests.append(request)
        return self._inner.agent_turn(request, timeout_sec=timeout_sec)


def test_arm_t_uses_the_tools_and_declares_all_six(
    config: AgentConfig, partition: ERPartition
) -> None:
    spy = ScriptedSpy(MockERAgent(max_attempts=2, search_calls=2))
    result, _ = _run(config, partition, spy, arm="t")
    names = _names(result)
    assert names[0] == "search_past_cases" and "similar_to_current" in names
    assert [t.name for t in spy.requests[0].tools] == [
        "search_past_cases",
        "similar_to_current",
        "outcome_stats",
        "get_episode_facts",
        "run_attempt",
        "finish",
    ]
    assert result.stats.tool_calls["search_past_cases"] == 1
    assert result.stats.tool_calls["similar_to_current"] == 1


def test_n_and_t_requests_differ_only_by_tools_and_one_sentence(
    config: AgentConfig, partition: ERPartition
) -> None:
    n_spy, t_spy = (
        ScriptedSpy(MockERAgent(search_calls=0)),
        ScriptedSpy(MockERAgent(search_calls=0)),
    )
    _run(config, partition, n_spy, arm="n")
    _run(config, partition, t_spy, arm="t")
    first_n, first_t = n_spy.requests[0], t_spy.requests[0]
    assert first_n.system_instruction == first_t.system_instruction
    assert first_n.max_output_tokens == first_t.max_output_tokens == 2048
    assert first_n.thinking_level == first_t.thinking_level == "low"
    text_n, text_t = first_n.messages[0].text, first_t.messages[0].text
    assert text_t == f"{text_n} {config.prompts.tool_sentence}"
    assert first_n.messages[0].frames[0].label == "I0-initial-scene"
    assert first_n.messages[0].frames[0].image_sha256 == first_t.messages[0].frames[0].image_sha256


def test_an_arm_must_match_its_toolbox(config: AgentConfig, partition: ERPartition) -> None:
    with pytest.raises(ValueError, match="arm n has no tools"):
        _run(config, partition, MockERAgent(), arm="n", toolbox=_t_toolbox(config))
    with pytest.raises(ValueError, match="arm t needs"):
        _run(config, partition, MockERAgent(), arm="t", toolbox=EmptyToolbox())


# ----------------------------------------------------------------------------------- limits
def test_tool_budget_exhausted_is_an_error_that_still_costs_a_turn(
    config: AgentConfig, partition: ERPartition
) -> None:
    tight = config.model_copy(
        update={"limits": config.limits.model_copy(update={"max_tool_calls": 1})}
    )
    toolbox = _t_toolbox(tight)
    result, _ = _run(
        tight, partition, MockERAgent(max_attempts=1, search_calls=2), arm="t", toolbox=toolbox
    )
    turns = result.record.turns
    assert [t.tool_call.name for t in turns if t.tool_call][:2] == [
        "search_past_cases",
        "similar_to_current",
    ]
    assert turns[1].tool_result_text == "Error: tool budget exhausted."
    assert turns[1].status == "ok"  # a valid call, refused by a limit
    assert result.stats.refused_calls == 1
    assert result.stats.tool_calls["search_past_cases"] == 1
    assert "similar_to_current" not in result.stats.tool_calls  # never executed
    # the refused call still used one of the 12 turns
    assert [t.index for t in turns] == list(range(len(turns)))
    state = AgentRunState(task_id="x")
    assert state.tool_calls_used == 0


def test_invalid_call_costs_a_turn_and_runs_no_physics(
    config: AgentConfig, partition: ERPartition
) -> None:
    agent = MockERAgent(max_attempts=2, search_calls=0, invalid_call_every=3)
    result, sim = _run(config, partition, agent, arm="n")
    failed = [t for t in result.record.turns if t.status == "failed"]
    assert failed and failed[0].index == 2  # the 3rd turn
    assert failed[0].error_class is not None and failed[0].error_class.value == "invalid_output"
    assert (failed[0].tool_result_text or "").startswith("Error: invalid arguments for run_attempt")
    assert result.stats.invalid_turns == len(failed)
    assert len(sim.calls) == len(result.record.attempts) == 2  # the invalid turn ran nothing
    assert result.stats.turns >= 2 + len(failed) + 1  # two attempts, the failures, a finish


def test_attempt_cap_adds_no_attempts_left_and_gives_one_last_turn(
    config: AgentConfig, partition: ERPartition
) -> None:
    capped = config.model_copy(
        update={"limits": config.limits.model_copy(update={"max_attempts": 2})}
    )
    recorder = MemoryRequestRecorder()
    result, sim = _run(
        capped, partition, MockERAgent(max_attempts=3, search_calls=0), arm="n", recorder=recorder
    )
    assert len(sim.calls) == 2
    assert result.record.final.ended_by == "attempt_cap_forced"
    assert result.record.final.finish_attempt_index == 2
    users = [ln["text"] for ln in recorder.lines if ln["role"] == "user"]
    assert users[-1] == "No attempts left. Call finish."
    assert result.record.turns[-1].tool_call is not None
    assert result.record.turns[-1].tool_call.name == "finish"


def test_run_attempt_after_the_forced_message_is_refused(
    config: AgentConfig, partition: ERPartition
) -> None:
    capped = config.model_copy(
        update={"limits": config.limits.model_copy(update={"max_attempts": 1})}
    )
    script = ScriptedReasoner([attempt_turn(), attempt_turn(lift_speed_mps=0.4)])
    result, sim = _run(capped, partition, script)
    assert len(sim.calls) == 1
    assert result.record.turns[1].tool_result_text == "Error: No attempts left. Call finish."
    assert result.record.final.ended_by == "attempt_cap_forced"
    assert result.record.final.finish_attempt_index == 1  # the last attempt counts
    assert result.stats.refused_calls == 1


def test_step_cap_forces_the_last_turn_and_an_empty_episode_is_no_attempt(
    config: AgentConfig, partition: ERPartition
) -> None:
    short = config.model_copy(update={"limits": config.limits.model_copy(update={"max_turns": 3})})
    result, sim = _run(
        short, partition, MockERAgent(search_calls=6), arm="t", toolbox=_t_toolbox(short)
    )
    assert len(result.record.turns) == 3  # never more than max_turns
    assert not sim.calls
    assert result.record.final.ended_by == "no_attempt"
    assert result.record.final.finish_attempt_index is None


def test_step_cap_with_an_attempt_counts_the_last_attempt(
    config: AgentConfig, partition: ERPartition
) -> None:
    short = config.model_copy(update={"limits": config.limits.model_copy(update={"max_turns": 3})})
    script = ScriptedReasoner(
        [attempt_turn(), ScriptedTurn(text="hmm"), ScriptedTurn(text="still thinking")]
    )
    result, _ = _run(short, partition, script)
    assert len(result.record.turns) == 3
    assert result.record.final.ended_by == "step_cap"
    assert result.record.final.finish_attempt_index == 1
    assert "No attempts left. Call finish." in script.requests[2].messages[-1].text


# ------------------------------------------------------------------------ call handling rules
def test_a_turn_without_a_call_gets_a_reminder_and_costs_a_turn(
    config: AgentConfig, partition: ERPartition
) -> None:
    script = ScriptedReasoner([ScriptedTurn(text="let me think"), attempt_turn(), finish_turn(1)])
    result, _ = _run(config, partition, script)
    first = result.record.turns[0]
    assert first.status == "failed" and first.tool_call is None
    assert first.tool_result_text == config.prompts.no_call_reminder
    history = script.requests[1].messages
    assert [m.role for m in history] == ["user", "model", "user"]
    assert history[2].text == config.prompts.no_call_reminder
    assert result.record.final.ended_by == "finish"


def test_a_second_call_in_one_turn_is_ignored_with_a_result(
    config: AgentConfig, partition: ERPartition
) -> None:
    two = ScriptedTurn(
        calls=[
            (
                "run_attempt",
                {
                    "grasp_strength": 0.8,
                    "approach_speed_mps": 0.3,
                    "lift_speed_mps": 0.2,
                    "ik_gain_per_sec": 8,
                },
            ),
            ("finish", {"attempt_index": None}),
        ]
    )
    script = ScriptedReasoner([two, finish_turn(1)])
    result, sim = _run(config, partition, script)
    assert len(sim.calls) == 1
    tool_message = script.requests[1].messages[2]
    texts = {r.name: (r.text, r.is_error) for r in tool_message.tool_results}
    assert texts["finish"] == ("ignored: one call per turn", True)
    assert texts["run_attempt"][1] is False
    assert result.record.final.ended_by == "finish"


def test_thought_signatures_are_returned_unchanged(
    config: AgentConfig, partition: ERPartition
) -> None:
    script = ScriptedReasoner(
        [
            ScriptedTurn(calls=attempt_turn().calls, signature="sig-A=="),
            ScriptedTurn(calls=finish_turn(1).calls, signature="sig-B=="),
        ]
    )
    result, _ = _run(config, partition, script)
    model_messages = [m for m in script.requests[1].messages if m.role == "model"]
    assert [m.thought_signature for m in model_messages] == ["sig-A=="]
    assert [t.thought_signature for t in result.record.turns] == ["sig-A==", "sig-B=="]
    # the whole history is resent: request 1 holds everything request 0 held
    assert script.requests[1].messages[0] == script.requests[0].messages[0]


def test_unknown_tool_and_bad_finish_index_are_errors_that_cost_a_turn(
    config: AgentConfig, partition: ERPartition
) -> None:
    script = ScriptedReasoner(
        [
            ScriptedTurn(calls=[("search_past_cases", {"top_k": 2})]),  # arm n: not declared
            attempt_turn(),
            finish_turn(3),  # no such attempt
            finish_turn(1),
        ]
    )
    result, _ = _run(config, partition, script)
    statuses = [t.status for t in result.record.turns]
    assert statuses == ["failed", "ok", "failed", "ok"]
    assert "unknown tool" in (result.record.turns[0].tool_result_text or "")
    assert "attempt_index 3 does not exist" in (result.record.turns[2].tool_result_text or "")
    assert result.record.final.finish_attempt_index == 1
    assert result.record.final.ended_by == "finish"


def test_finish_without_an_attempt_scores_as_no_attempt(
    config: AgentConfig, partition: ERPartition
) -> None:
    result, _ = _run(config, partition, ScriptedReasoner([finish_turn(None)]))
    assert result.record.final.ended_by == "no_attempt"
    assert result.record.final.finish_attempt_index is None
    assert result.record.turns[0].tool_result_text == config.prompts.finish_no_attempt


def test_finish_null_counts_the_last_attempt(config: AgentConfig, partition: ERPartition) -> None:
    script = ScriptedReasoner([attempt_turn(), attempt_turn(lift_speed_mps=0.4), finish_turn(None)])
    result, _ = _run(config, partition, script)
    assert result.record.final.finish_attempt_index == 2
    labels = [f.label for m in script.requests[2].messages for f in m.frames]
    assert labels == [
        "I0-initial-scene",
        *(
            f"A{k}F{j}-{p}"
            for k in (1, 2)
            for j, p in enumerate(("start", "third", "two-thirds", "end"))
        ),
    ]


def test_attempt_frame_times_are_recorded_and_the_record_has_no_outcome(
    config: AgentConfig, partition: ERPartition
) -> None:
    result, sim = _run(config, partition, MockERAgent(max_attempts=1, search_calls=0))
    attempt = result.record.attempts[0]
    assert attempt.frame_times_sec[0] == 0.0 and len(attempt.frame_sha256s) == 4
    assert attempt.frame_times_sec == tuple(sorted(attempt.frame_times_sec))
    assert result.record.reveal is None
    assert sim.physics.runs == 1


# ------------------------------------------------------------------- usage, journal, the gate
def test_usage_is_summed_and_cached_turns_are_not_live_calls(
    config: AgentConfig, partition: ERPartition
) -> None:
    paid = Usage(calls=1, input_tokens=100, output_tokens=20, cost_usd=0.01)
    hit = Usage(calls=1, input_tokens=100, output_tokens=20, cost_usd=0.0, cached=True)
    script = ScriptedReasoner(
        [
            ScriptedTurn(calls=attempt_turn().calls, usage=paid),
            ScriptedTurn(calls=finish_turn(1).calls, usage=hit),
        ]
    )
    result, _ = _run(config, partition, script)
    assert result.stats.usd == pytest.approx(0.01)
    assert result.stats.live_calls == 1
    assert (result.stats.input_tokens, result.stats.output_tokens) == (200, 40)
    assert result.record.turns[0].usage is not None
    assert result.record.turns[0].usage.input_tokens == 100


def test_the_journal_resumes_an_episode_without_a_model_call(
    config: AgentConfig, partition: ERPartition
) -> None:
    journal = MemoryTurnJournal()
    first, _ = _run(config, partition, MockERAgent(max_attempts=2, search_calls=0), journal=journal)
    assert len(journal.entries()) == len(first.record.turns)

    class Boom:
        info = None

        def agent_turn(self, request: Any, *, timeout_sec: float | None = None) -> ERAgentTurn:
            raise AssertionError("a journaled episode must not call the model")

    again, _sim = _run(config, partition, Boom(), journal=journal)
    assert again.record.canonical_bytes() == first.record.canonical_bytes()
    assert again.stats.live_calls == 0


def test_a_partial_journal_continues_to_the_same_record(
    config: AgentConfig, partition: ERPartition
) -> None:
    full = MemoryTurnJournal()
    reference, _ = _run(
        config, partition, MockERAgent(max_attempts=2, search_calls=0), journal=full
    )
    partial = MemoryTurnJournal(full.entries()[:2])  # the run was killed after two turns
    resumed, _ = _run(
        config, partition, MockERAgent(max_attempts=2, search_calls=0), journal=partial
    )
    assert resumed.record.canonical_bytes() == reference.record.canonical_bytes()
    assert len(partial.entries()) == len(reference.record.turns)


def test_a_journal_of_another_history_is_refused(
    config: AgentConfig, partition: ERPartition
) -> None:
    journal = MemoryTurnJournal()
    _run(config, partition, MockERAgent(max_attempts=1, search_calls=0), journal=journal)
    with pytest.raises(JournalMismatchError):
        _run(
            config,
            partition,
            MockERAgent(),
            journal=journal,
            task=make_task(1),  # another scene: other frames, another request
        )


class _Stop:
    def __init__(self, after: int) -> None:
        self.calls = 0
        self._after = after

    def check(self) -> str | None:
        self.calls += 1
        return "stop_file" if self.calls > self._after else None


def test_the_gate_stops_before_a_live_turn_and_keeps_the_journal(
    config: AgentConfig, partition: ERPartition
) -> None:
    journal = MemoryTurnJournal()
    with pytest.raises(RunStopped) as info:
        _run(
            config,
            partition,
            MockERAgent(max_attempts=2, search_calls=0),
            journal=journal,
            gate=_Stop(2),
        )
    assert info.value.reason == "stop_file"
    assert len(journal.entries()) == 2
    # a replayed turn never asks the gate
    gate = _Stop(10**6)
    _run(config, partition, MockERAgent(max_attempts=2, search_calls=0), journal=journal, gate=gate)
    assert gate.calls == 1  # three turns in all: only the third is live


def test_an_infrastructure_error_of_the_runner_propagates(
    config: AgentConfig, partition: ERPartition
) -> None:
    sim = FakeSim(FakePhysics(crash_next=1))
    with pytest.raises(AttemptInfrastructureError):
        _run(config, partition, MockERAgent(max_attempts=1, search_calls=0), sim=sim)


def test_tool_result_texts_name_the_call_that_they_answer(
    config: AgentConfig, partition: ERPartition
) -> None:
    spy = ScriptedSpy(MockERAgent(max_attempts=1, search_calls=1))
    _run(config, partition, spy, arm="t")
    for request in spy.requests:
        previous = None
        for message in request.messages:
            if message.role == "tool":
                assert previous is not None
                assert {(c.call_id, c.name) for c in previous.tool_calls} == {
                    (r.call_id, r.name) for r in message.tool_results
                }
            previous = message


_ = (Sequence, ERToolCall, ERToolResult)
