"""Regression tests of the P7-RV3f fix cycle (ADR-0023 A-33 to A-38) over the agent code."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import JsonValue

from robosearch.agentic import harness as harness_module
from robosearch.agentic.audit import audit_run_dir, audit_stream, outcome_terms
from robosearch.agentic.base import AgentTask, AttemptInfrastructureError
from robosearch.agentic.config import AgentConfig, build_partition, load_agent_config
from robosearch.agentic.failures import (
    failed_turn_reason,
    is_failed_turn_error,
    parse_provider_error_class,
    stops_run,
)
from robosearch.agentic.harness import AgentExperiment, ResumeMismatchError
from robosearch.agentic.journal import (
    JournalEntry,
    JsonlTurnJournal,
    MemoryRequestRecorder,
    MemoryTurnJournal,
)
from robosearch.agentic.loop import EpisodeResult, run_agent_episode
from robosearch.agentic.tools import EmptyToolbox, RoboSearchToolbox, ToolLimits
from robosearch.providers.base import ERAgentRequest, ERAgentTurn, ERToolCall, Usage
from robosearch.providers.gemini_robotics import (
    GeminiAuthError,
    GeminiBlockedError,
    GeminiIncompleteError,
    GeminiInvalidRequestError,
    GeminiModelRetiredError,
    GeminiPaidTransientError,
    GeminiRateLimitedError,
    GeminiTransientError,
)
from robosearch.providers.mock_er import MockERAgent
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome, ERErrorClass
from robosearch.schemas.errors import ApiNotAllowedError, ProviderUnavailableError
from robosearch.storage.agent_store import iter_agent_traces
from tests.unit.agentic._fakes import (
    FakeCatalog,
    FakePhysics,
    FakeSearcher,
    FakeSim,
    fake_draw,
    finish_turn,
    make_episode,
    make_segment_doc,
    make_task,
)
from tests.unit.agentic.test_harness import Rig, Spy, small

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def base_config() -> AgentConfig:
    return load_agent_config()


# ================================================================== helpers
def _kw(rig: Rig) -> dict[str, Any]:
    """The keyword arguments of ``rig.experiment()`` (so one of them can be replaced)."""
    return {
        "config": rig.config,
        "run_id": "test",
        "run_dir": rig.run_dir,
        "lake": rig.lake,
        "partition": rig.partition,
        "reasoner": Spy(MockERAgent(max_attempts=2, search_calls=0)),
        "runner": rig.sim,
        "reference_runner": rig.sim,
        "vault": rig.vault,
        "initial_frames": rig.sim,
        "toolbox_factory": rig.toolbox,
        "draw": fake_draw,
    }


class Flaky:
    """A reasoner that raises ``error`` on its next ``times`` calls, then behaves like the mock."""

    def __init__(self, error: Exception | None, *, times: int = 10**9, after: int = 0) -> None:
        self._inner = MockERAgent(max_attempts=2, search_calls=0)
        self._error = error
        self._times = times
        self._after = after
        self.calls = 0

    @property
    def info(self) -> Any:
        return self._inner.info

    def close(self) -> None:
        return None

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        self.calls += 1
        if self._error is not None and self.calls > self._after and self._times > 0:
            self._times -= 1
            raise self._error
        return self._inner.agent_turn(request, timeout_sec=timeout_sec)


def _usage() -> Usage:
    return Usage(calls=1, input_tokens=10, output_tokens=2, cost_usd=0.001)


def _failed_turn(request: ERAgentRequest, reason: str) -> ERAgentTurn:
    return ERAgentTurn(
        text="",
        tool_calls=(),
        thought_signature=None,
        usage=None,
        request_sha256=request.content_sha256,
        response_text="",
        invalid_reason=reason,
    )


def _finish_turn(request: ERAgentRequest) -> ERAgentTurn:
    call = ERToolCall(call_id="f", name="finish", arguments={"attempt_index": None})
    return ERAgentTurn(
        text="",
        tool_calls=(call,),
        thought_signature="sig",
        usage=None,
        request_sha256=request.content_sha256,
        response_text='[call finish] {"attempt_index":null}',
    )


class Script:
    """Turn ``i`` answers with ``steps[i]``: an exception to raise, a turn, or a callable."""

    def __init__(self, steps: Sequence[Any]) -> None:
        self._steps = list(steps)
        self.requests: list[ERAgentRequest] = []

    @property
    def info(self) -> Any:
        return MockERAgent().info

    def close(self) -> None:
        return None

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        del timeout_sec
        step: Any = self._steps[len(self.requests)]
        self.requests.append(request)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, str):
            return _failed_turn(request, step)
        if callable(step):
            return cast("ERAgentTurn", step(request))
        return cast("ERAgentTurn", step)


def _episode(
    config: AgentConfig, reasoner: Any, *, journal: Any = None, **kwargs: Any
) -> EpisodeResult:
    sim = FakeSim(FakePhysics())
    partition = build_partition(config, provider="mock", model="mock-er-agent")
    return run_agent_episode(
        task=make_task(),
        arm="n",
        config=config,
        reasoner=reasoner,
        toolbox=EmptyToolbox(),
        runner=sim,
        initial_frames=sim,
        partition=partition,
        journal=journal,
        **kwargs,
    )


# ============================================== 1. provider errors stop the run, nothing excluded
STOPPING: list[Callable[[], Exception]] = [
    lambda: ProviderUnavailableError("the ledger cannot be written"),  # ledger down
    lambda: ApiNotAllowedError("GEMINI_API_KEY is not set"),  # key missing
    lambda: GeminiModelRetiredError("404: the model is retired"),
    lambda: GeminiAuthError("403"),
    lambda: GeminiTransientError("503 after the provider's retries"),
    lambda: GeminiRateLimitedError("429 after the provider's retries"),
]


@pytest.mark.parametrize("make_error", STOPPING)
def test_a_provider_error_stops_the_run_resumably_and_excludes_nothing(
    tmp_path: Path, base_config: AgentConfig, make_error: Callable[[], Exception]
) -> None:
    rig = Rig(tmp_path, small(base_config, 3))
    down = Flaky(make_error())
    summary = rig.experiment(down).run()
    assert summary.status == "stopped" and summary.stop_reason == "provider_unavailable"
    assert (summary.pairs_excluded, summary.pairs_done) == (0, 0)
    assert not (rig.run_dir / "excluded.jsonl").exists()
    assert not (rig.run_dir / "infra_failures.jsonl").exists()  # not an infrastructure failure
    assert json.loads((rig.run_dir / "manifest.json").read_text())["status"] == "stopped"
    # the provider came back: the same run resumes, every pair counts
    up = Flaky(None)
    resumed = rig.experiment(up).run()
    assert resumed.status == "complete" and resumed.pairs_done == 3 and resumed.pairs_excluded == 0


def test_a_provider_error_in_the_middle_of_a_run_keeps_the_finished_pairs(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 4))
    flaky = Flaky(GeminiTransientError("503"), after=7, times=1)
    summary = rig.experiment(flaky).run()
    assert summary.stop_reason == "provider_unavailable" and summary.pairs_excluded == 0
    done_before = summary.pairs_done
    final = rig.experiment(Flaky(None)).run()
    assert final.status == "complete" and final.pairs_done == 4 and final.pairs_done >= done_before


def test_the_classification_follows_run_must_stop_over_attributes() -> None:
    usage = _usage()
    for make in STOPPING:
        assert stops_run(make()) is True  # type: ignore[arg-type]
    for failed in (
        GeminiIncompleteError("cap", usage=usage),
        GeminiBlockedError("blocked"),
        GeminiPaidTransientError("failed after usage", usage=usage),
        GeminiInvalidRequestError("400"),
    ):
        assert stops_run(failed) is False and is_failed_turn_error(failed)
    assert not is_failed_turn_error(RuntimeError("not a provider error"))
    reason = failed_turn_reason(GeminiIncompleteError("cap", usage=usage))
    assert reason == "provider_error: incomplete"
    assert parse_provider_error_class(reason) is ERErrorClass.incomplete
    assert parse_provider_error_class("provider_error: nonsense") is ERErrorClass.invalid_output
    assert parse_provider_error_class("unknown tool 'x'") is None


# ============================== 2. a non-stopping paid error is a failed turn, not a raise
@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ("provider_error: incomplete", ERErrorClass.incomplete),  # returned by the adapter
        ("provider_error: blocked", ERErrorClass.blocked),
        ("provider_error: transient", ERErrorClass.transient),
        (GeminiIncompleteError("cap hit", usage=_usage()), ERErrorClass.incomplete),  # escaped
        (GeminiBlockedError("blocked"), ERErrorClass.blocked),
        (GeminiPaidTransientError("failed", usage=_usage()), ERErrorClass.transient),
        (GeminiInvalidRequestError("400"), ERErrorClass.invalid_request),
    ],
)
def test_a_provider_failure_is_a_failed_turn_with_its_error_class_never_an_exception(
    base_config: AgentConfig, step: Any, expected: ERErrorClass
) -> None:
    script = Script([step, _finish_turn])
    result = _episode(base_config, script)
    first = result.record.turns[0]
    assert first.status == "failed" and first.error_class is expected
    assert result.stats.invalid_turns == 1 and result.stats.turns == 2  # it costs a turn
    # the next request carries the failed turn plus a reminder: the model is not asked the same
    # history again
    assert len(script.requests[1].messages) > len(script.requests[0].messages)
    assert result.record.turns[1].status == "ok"
    if isinstance(step, GeminiPaidTransientError | GeminiIncompleteError):
        assert result.stats.usd == pytest.approx(0.001)  # the paid usage of the error is counted


def test_the_journal_keeps_a_failed_provider_turn_so_a_resume_does_not_re_ask_it(
    base_config: AgentConfig,
) -> None:
    journal = MemoryTurnJournal()
    first = _episode(
        base_config,
        Script([GeminiIncompleteError("cap hit", usage=_usage()), _finish_turn]),
        journal=journal,
    )
    assert len(journal.entries()) == 2
    assert journal.entries()[0].invalid_reason == "provider_error: incomplete"

    class Forbidden:
        info = MockERAgent().info

        def close(self) -> None:
            return None

        def agent_turn(self, request: ERAgentRequest, *, timeout_sec: float | None = None) -> Any:
            raise AssertionError("a journaled turn must not be asked again")

    again = _episode(base_config, Forbidden(), journal=journal)
    assert again.record.canonical_bytes() == first.record.canonical_bytes()
    assert again.stats.live_calls == 0


def test_a_paid_incomplete_in_a_full_run_never_re_pays_on_resume(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 2))
    flaky = Flaky(GeminiIncompleteError("cap hit", usage=_usage()), after=2, times=1)
    summary = rig.experiment(flaky).run()
    assert summary.status == "complete" and summary.invalid_turns >= 1
    assert summary.pairs_excluded == 0 and not (rig.run_dir / "infra_failures.jsonl").exists()
    traces = list(iter_agent_traces(rig.lake, rig.partition.partition_id))
    failed = [t for tr in traces for t in tr.turns if t.status == "failed"]
    assert [t.error_class for t in failed] == [ERErrorClass.incomplete]
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0))
    assert rig.experiment(spy).run().status == "complete"
    assert spy.calls == 0  # nothing is asked again


# ================================================================ 3. the audit is not fail-open
def _revealed_rig(tmp_path: Path, config: AgentConfig, n: int = 2) -> Rig:
    rig = Rig(tmp_path, small(config, n))
    rig.experiment(Spy(MockERAgent(max_attempts=2, search_calls=2))).run()
    return rig


def _audit(rig: Rig) -> Any:
    traces = list(iter_agent_traces(rig.lake, rig.partition.partition_id))
    tasks = {t.task_id: t for t in rig.experiment().prepare_tasks()}
    return audit_run_dir(rig.run_dir, traces, tasks, stems=rig.config.audit.stems)


def test_the_audit_counts_the_streams_it_read_and_the_traces_it_checked(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    result = _audit(_revealed_rig(tmp_path, base_config))
    assert (result.traces_revealed, result.streams_read, result.count) == (4, 4, 0)


@pytest.mark.parametrize("damage", ["missing", "empty"])
def test_a_revealed_trace_without_a_stream_is_a_finding(
    tmp_path: Path, base_config: AgentConfig, damage: str
) -> None:
    rig = _revealed_rig(tmp_path, base_config)
    stream = rig.run_dir / "requests" / "t000__n.jsonl"
    if damage == "missing":
        stream.unlink()
    else:
        stream.write_text("")
    result = _audit(rig)
    assert result.traces_revealed == 4 and result.streams_read == 3
    assert [(f.kind, f.task_id, f.arm) for f in result.findings] == [
        ("missing_stream", "t000", "n")
    ]


def test_a_revealed_trace_whose_task_row_is_missing_is_a_finding(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = _revealed_rig(tmp_path, base_config)
    traces = list(iter_agent_traces(rig.lake, rig.partition.partition_id))
    result = audit_run_dir(rig.run_dir, traces, {}, stems=())
    assert result.count == 4 and {f.kind for f in result.findings} == {"missing_task"}


def _line(role: str, text: str = "", turn: int = 1, **extra: Any) -> dict[str, Any]:
    return {"turn": turn, "role": role, "text": text, "frames": [], "tool_results": [], **extra}


def _result(name: str, text: str, *, error: bool = False) -> dict[str, Any]:
    return {"name": name, "text": text, "is_error": error}


def _stems(lines: list[dict[str, Any]], config: AgentConfig) -> list[str]:
    found = audit_stream(
        lines,
        task_id="t",
        arm="n",
        identity_terms=set(),
        outcome_term_set=set(),
        stems=config.audit.stems,
    )
    return [f.term for f in found if f.kind == "stem"]


@pytest.mark.parametrize(
    "text",
    [
        "The attempt failed.",
        "It did not succeed",
        "the object slipped",
        "It was dropped",
        "A collision happened",
        "The run timed out",
        "The attempt diverged",
        "Task success: yes",
        "Duration 7 s",
        "The outcome is known",
        "an unstable grasp",
    ],
)
def test_the_stems_catch_outcome_words_in_harness_text(base_config: AgentConfig, text: str) -> None:
    lines = [_line("tool", "", tool_results=[_result("run_attempt", text)])]
    assert _stems(lines, base_config) != []
    assert _stems([_line("user", text)], base_config) != []  # a notice too


def test_the_stems_skip_the_model_the_search_rows_the_system_and_the_task_prompt(
    base_config: AgentConfig,
) -> None:
    word = "The robot failed and it slipped: outcome unstable"
    lines = [
        _line("system", word, turn=0),  # pinned by prompt_set_sha256
        _line("user", word, turn=0),  # the task prompt (a goal sentence may hold a stem)
        _line("model", word),
        _line("tool", "", tool_results=[_result("search_past_cases", word)]),
        _line("tool", "", tool_results=[_result("get_episode_facts", word)]),
    ]
    assert _stems(lines, base_config) == []


def test_an_error_result_echoing_a_model_chosen_name_or_a_tool_name_is_not_a_leak(
    base_config: AgentConfig,
) -> None:
    echo = "unknown tool 'check_failure'; declared: finish, outcome_stats, run_attempt"
    lines = [_line("tool", "", tool_results=[_result("check_failure", echo, error=True)])]
    assert _stems(lines, base_config) == []
    # but an error text that holds a stem of its own is
    bad = [_line("tool", "", tool_results=[_result("run_attempt", "Error: it failed", error=True)])]
    assert _stems(bad, base_config) == ["fail"]


def test_the_clean_prompt_set_passes_the_stem_and_word_audit(base_config: AgentConfig) -> None:
    """The false-positive check: every sentence the harness writes after the task prompt."""
    prompts = base_config.prompts
    texts = [
        prompts.forced_finish,
        prompts.no_call_reminder,
        prompts.attempt_result.format(attempt_index=2),
        prompts.tool_budget_exhausted,
        prompts.no_attempts_left,
        prompts.extra_call_ignored,
        prompts.bad_attempt_index.format(attempt_index=4, made="1, 2"),
        prompts.finish_result.format(attempt_index=2),
        prompts.finish_no_attempt,
        prompts.empty_model_text,
    ]
    lines = [_line("tool", t) for t in texts]
    lines += [_line("tool", "", tool_results=[_result("run_attempt", t)]) for t in texts]
    found = audit_stream(
        lines,
        task_id="t",
        arm="t",
        identity_terms={"ab" * 32},
        outcome_term_set=outcome_terms(m.value for m in FailureMode),
        stems=base_config.audit.stems,
    )
    assert found == []


def test_the_stems_of_the_adr_and_the_brief_are_all_in_the_config(base_config: AgentConfig) -> None:
    required = {
        "success", "succeed", "fail", "slip", "drop", "collid", "timeout", "timed out",
        "outcome", "unstable", "diverg", "succe", "task success", "duration", "collision",
    }  # fmt: skip
    assert required <= set(base_config.audit.stems)


def test_a_leaking_attempt_result_is_caught_by_a_stem_even_for_a_clean_instance(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    leaky = small(
        base_config,
        2,
        prompts=base_config.prompts.model_copy(
            update={"attempt_result": "Attempt {attempt_index} ran and did not succeed."}
        ),
    )
    rig = Rig(tmp_path, leaky)
    rig.physics.always = ERAttemptOutcome(
        task_success=True, failure_mode=FailureMode.none, duration_sec=7.0
    )
    summary = rig.experiment().run()
    assert summary.status == "stopped" and summary.stop_reason == "leakage_audit"
    kinds = {json.loads(x)["kind"] for x in (rig.run_dir / "audit.jsonl").read_text().splitlines()}
    assert kinds == {"stem"}


# ============================================================================= 4. resume refusals
def test_a_resume_with_another_prompt_set_or_partition_is_refused(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 3))
    rig.experiment().run(pairs=1)
    changed = base_config.model_copy(
        update={"prompts": base_config.prompts.model_copy(update={"forced_finish": "Finish now."})}
    )
    other = Rig(tmp_path, small(changed, 3))
    other.run_dir = rig.run_dir
    with pytest.raises(ResumeMismatchError, match="prompt_set_sha256"):
        other.experiment().prepare_tasks()
    with pytest.raises(ResumeMismatchError, match="prompt set"):
        other.experiment().run()
    # another partition (another model) is refused too
    info = MockERAgent().info
    wrong = build_partition(rig.config, provider=info.provider, model="another-model")
    mismatched = Rig(tmp_path, rig.config)
    mismatched.partition = wrong
    with pytest.raises(ResumeMismatchError, match="partition_id"):
        mismatched.experiment().prepare_tasks()
    # the matching configuration still resumes
    assert rig.experiment().run().status == "complete"


# ========================================================================= 6. a torn journal line
def _entry(index: int) -> JournalEntry:
    return JournalEntry(
        index=index,
        content_sha256="cd" * 32,
        text="hi",
        tool_calls=(ERToolCall(call_id="c", name="finish", arguments={"attempt_index": None}),),
        thought_signature="sig",
        usage=None,
        request_sha256="ef" * 32,
        response_text="hi",
        served_model_version="m",
        invalid_reason=None,
    )


@pytest.mark.parametrize("tail", ['{"index": 2, "conte', '{"index": 2, "conte\n', "{}\n"])
def test_a_crash_mid_write_then_two_resumes_leaves_a_readable_journal(
    tmp_path: Path, tail: str
) -> None:
    path = tmp_path / "j" / "a.jsonl"
    journal = JsonlTurnJournal(path)
    journal.append(_entry(0))
    journal.append(_entry(1))
    path.write_text(path.read_text() + tail)  # killed mid-write
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0, 1]
    JsonlTurnJournal(path).append(_entry(2))  # resume 1
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0, 1, 2]
    path.write_text(path.read_text() + '{"index": 3')  # killed again
    JsonlTurnJournal(path).append(_entry(3))  # resume 2
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0, 1, 2, 3]
    assert all(line.endswith("}") for line in path.read_text().splitlines())
    assert path.read_text().endswith("\n")


def test_a_valid_looking_line_without_its_line_end_is_not_an_entry(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    journal = JsonlTurnJournal(path)
    journal.append(_entry(0))
    path.write_text(path.read_text() + _entry(1).model_dump_json())  # no newline: torn
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0]
    JsonlTurnJournal(path).append(_entry(1))
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0, 1]


def test_a_torn_harness_line_is_cut_on_append_and_ignored_on_read(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 2))
    rig.experiment().run(pairs=1)
    costs = rig.run_dir / "costs.jsonl"
    costs.write_text(costs.read_text() + '{"task_id": "t001", "ar')  # killed mid-write
    again = rig.experiment()
    assert again.summary().episodes == 2  # the torn tail is no record
    assert again.run().status == "complete"
    assert all(json.loads(line) for line in costs.read_text().splitlines())


# ===================================================== 7. the manifest and tasks.jsonl write order
def test_a_crash_between_the_manifest_and_tasks_jsonl_is_finished_by_the_next_call(
    tmp_path: Path, base_config: AgentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(tmp_path, small(base_config, 3))
    real = harness_module._write_atomic  # pyright: ignore[reportPrivateUsage]

    def crash_on_tasks(path: Path, data: bytes) -> None:
        if path.name == "tasks.jsonl":
            raise KeyboardInterrupt("killed between the two writes")
        real(path, data)

    monkeypatch.setattr(harness_module, "_write_atomic", crash_on_tasks)
    with pytest.raises(KeyboardInterrupt):
        rig.experiment().prepare_tasks()
    monkeypatch.undo()
    assert (rig.run_dir / "manifest.json").is_file() and not (rig.run_dir / "tasks.jsonl").exists()
    assert rig.experiment().run().status == "complete"  # resumable, tasks identical to the manifest


def test_a_tasks_file_without_a_manifest_restarts_while_nothing_ran(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 3))
    rig.experiment().prepare_tasks()
    (rig.run_dir / "manifest.json").unlink()  # the older write order crashed here
    assert rig.experiment().run().status == "complete"
    manifest = json.loads((rig.run_dir / "manifest.json").read_text())
    assert manifest["n_tasks"] == 3 and manifest["partition_id"] == rig.partition.partition_id
    # with results on disk the same state is refused
    (rig.run_dir / "manifest.json").unlink()
    with pytest.raises(RuntimeError, match="no manifest"):
        rig.experiment().prepare_tasks()


# ======================================================================== 8. arm S failures
class FlakyReference:
    """Arm S that fails ``times`` times (a crash, or an outcome that never got sealed)."""

    def __init__(self, sim: FakeSim, *, times: int, sealed: bool = True) -> None:
        self._sim = sim
        self.times = times
        self.sealed = sealed

    def run_reference(self, task: AgentTask) -> str:
        if self.times > 0:
            self.times -= 1
            if self.sealed:
                raise AttemptInfrastructureError("the reference worker crashed")
            return "00" * 32  # a key with no sealed outcome: the vault raises KeyError
        return self._sim.run_reference(task)


@pytest.mark.parametrize("sealed", [True, False])
def test_arm_s_is_retried_once_then_excludes_the_pair(
    tmp_path: Path, base_config: AgentConfig, sealed: bool
) -> None:
    rig = Rig(tmp_path, small(base_config, 3))
    kwargs = _kw(rig)
    kwargs["reference_runner"] = FlakyReference(rig.sim, times=1, sealed=sealed)
    summary = AgentExperiment(**kwargs).run()
    assert summary.status == "complete" and summary.pairs_done == 3 and summary.pairs_excluded == 0
    failures = [
        json.loads(x) for x in (rig.run_dir / "infra_failures.jsonl").read_text().splitlines()
    ]
    assert [(f["task_id"], f["arm"]) for f in failures] == [("t000", "s")]
    # failing twice: the pair is excluded from all three arms and the run goes on
    other = Rig(tmp_path / "again", small(base_config, 3))
    kwargs = _kw(other)
    kwargs["reference_runner"] = FlakyReference(other.sim, times=2, sealed=sealed)
    done = AgentExperiment(**kwargs).run()
    assert done.status == "complete" and done.pairs_excluded == 1 and done.pairs_done == 2
    excluded = [json.loads(x) for x in (other.run_dir / "excluded.jsonl").read_text().splitlines()]
    assert [(e["task_id"], e["arm"]) for e in excluded] == [("t000", "s")]
    # a restart does not retry the excluded pair forever
    kwargs["reference_runner"] = FlakyReference(other.sim, times=0)
    assert AgentExperiment(**kwargs).run().pairs_excluded == 1


# ============================================================================ 9. no realised time
def test_the_model_sees_phase_labels_and_no_realised_time(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    del tmp_path
    script = Script(
        [
            _attempt_call,
            _attempt_call,
            _finish_turn,
        ]
    )
    recorder = MemoryRequestRecorder()
    sim = FakeSim(FakePhysics())
    result = run_agent_episode(
        task=make_task(),
        arm="n",
        config=base_config,
        reasoner=script,
        toolbox=EmptyToolbox(),
        runner=sim,
        initial_frames=sim,
        partition=build_partition(base_config, provider="mock", model="mock-er-agent"),
        recorder=recorder,
    )
    last = script.requests[-1]
    frames = [f for m in last.messages for f in m.frames]
    assert [f.label for f in frames] == [
        "I0-initial-scene",
        "A1F0-start",
        "A1F1-third",
        "A1F2-two-thirds",
        "A1F3-end",
        "A2F0-start",
        "A2F1-third",
        "A2F2-two-thirds",
        "A2F3-end",
    ]
    assert {f.t_sec for f in frames} == {0.0}  # a placeholder, never a realised time
    assert all("t=0.000s" in f.text for f in frames)
    # the realised stored times stay in the trace record (invariant 2)
    for attempt in result.record.attempts:
        assert attempt.frame_times_sec[0] == 0.0 and attempt.frame_times_sec[-1] > 1.0
    durations = {a.frame_times_sec[-1] for a in result.record.attempts}
    blob = json.dumps(recorder.lines) + json.dumps(
        [m.text for r in script.requests for m in r.messages]
    )
    for duration in durations:
        assert f"{duration:.3f}" not in blob and str(duration) not in blob
    assert "placeholder" in base_config.prompts.system_instruction


def _attempt_call(request: ERAgentRequest) -> ERAgentTurn:
    arguments: dict[str, JsonValue] = {
        "grasp_strength": 0.8,
        "approach_speed_mps": 0.3,
        "lift_speed_mps": 0.2,
        "ik_gain_per_sec": 8.0,
    }
    call = ERToolCall(call_id=f"a{len(request.messages)}", name="run_attempt", arguments=arguments)
    return ERAgentTurn(
        text="",
        tool_calls=(call,),
        thought_signature="s",
        usage=None,
        request_sha256=request.content_sha256,
        response_text="[call run_attempt]",
    )


# =============================================================================== 11. nits
def test_ended_by_attempt_cap_forced_needs_the_forced_message_and_no_voluntary_finish(
    base_config: AgentConfig,
) -> None:
    cap = base_config.limits.max_attempts
    # finish before the cap: voluntary
    early = _episode(base_config, Script([_attempt_call, _finish_turn]))
    assert early.record.final.ended_by == "finish"
    # the cap is reached, the harness forces finish: the model's finish is not voluntary
    forced = _episode(base_config, Script([*([_attempt_call] * cap), _finish_turn]))
    assert forced.record.final.ended_by == "attempt_cap_forced"
    assert forced.record.turns[-1].tool_result_text is not None
    # the cap is reached and the model never finishes (a refused attempt on the forced turn)
    never = _episode(base_config, Script([*([_attempt_call] * (cap + 1))]))
    assert never.record.final.ended_by == "attempt_cap_forced"
    # fewer attempts than the cap and no finish: the turn cap
    steps: list[Any] = [_attempt_call, *(["provider_error: blocked"] * 30)]
    stalled = _episode(base_config, Script(steps))
    assert stalled.record.final.ended_by == "step_cap"


def test_rows_dropped_by_the_token_cap_do_not_become_closed_references(
    base_config: AgentConfig,
) -> None:
    segments = [make_segment_doc(i, task_success=False) for i in range(3)]
    episodes = [make_episode(i, success=False, mode="slip") for i in range(3)]

    def box(limit: int) -> RoboSearchToolbox:
        return RoboSearchToolbox(
            searcher=FakeSearcher(segments),
            catalog=FakeCatalog(episodes),
            declarations=base_config.search_declarations(),
            limits=ToolLimits(result_max_tokens=limit),
        )

    from robosearch.agentic.base import AgentRunState
    from robosearch.agentic.tools import estimate_tokens

    full_state = AgentRunState(task_id="x")
    call = ERToolCall(
        call_id="c", name="search_past_cases", arguments={"outcome": "slip", "top_k": 3}
    )
    full = box(600).execute(call, full_state)
    assert full_state.returned_ids == {
        *(s.segment_id for s in segments),
        *(s.episode_id for s in segments),
    }
    row = full.text.splitlines()[1]
    limit = estimate_tokens(row) + estimate_tokens(full.text.splitlines()[0]) + 40
    state = AgentRunState(task_id="x")
    capped = box(limit).execute(call, state)
    assert "(showing 1 of 3 rows)" in capped.text
    assert state.returned_ids == {segments[0].segment_id, segments[0].episode_id}
    ref = ERToolCall(
        call_id="d",
        name="similar_to_current",
        arguments={"reference": segments[2].segment_id},
    )
    assert box(limit).execute(ref, state).is_error  # never shown, so not a usable reference


def test_the_unused_helpers_stay_importable() -> None:
    assert finish_turn(None).calls == [("finish", {"attempt_index": None})]


# ================================================================================ 10. the status
def test_status_counts_the_spend_of_an_episode_that_is_still_in_flight(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    from robosearch.agentic.status import run_status

    rig = Rig(tmp_path, small(base_config, 2))
    killed = Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.25, die_after=2)
    with pytest.raises(RuntimeError, match="killed"):
        rig.experiment(killed).run()
    status = run_status(rig.run_dir, base_config)
    spend = status["spend"]
    assert isinstance(spend, dict) and isinstance(spend["in_flight"], dict)
    assert spend["in_flight"]["episodes"] == 1 and spend["in_flight"]["usd"] == 0.5
    assert spend["in_flight"]["live_calls"] == 2
    assert spend["usd"] == 0.0  # no episode has finished yet
    assert status["pairs"] == {
        "total": 2,
        "done": 0,
        "excluded": 0,
        "remaining": 2,
        "excluded_ids": [],
        "infrastructure_failures": 0,
    }
