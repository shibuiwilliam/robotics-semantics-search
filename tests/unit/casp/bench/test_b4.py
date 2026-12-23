"""System B4: the same primitives as one JSON tool call per turn (scripted, no model)."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from robosearch.casp.bench.b4 import (
    AGGREGATE_TOOLS,
    TASK_PARAMS_HEADING,
    B4Call,
    B4Options,
    B4Outcome,
    PolicyJsonLLM,
    _task_block,  # pyright: ignore[reportPrivateUsage]
    b4_pins,
    load_b4_prompt,
    solve_task_b4,
)
from robosearch.casp.generate import build_user_message
from robosearch.casp.registry import RegistryError, load_generator_config, load_registry
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.runtime_trace import MemoryTraceSink, TraceRecorder
from robosearch.casp.session import options_digest
from robosearch.providers.base import ProviderInfo, StructuredResult, Usage
from robosearch.providers.mock_policy import MockPolicyGenerator, fenced
from robosearch.schemas.errors import ProviderError, StructuredOutputError
from robosearch.settings import Tier
from tests.unit.casp.bench._support import CONFIG_DIR
from tests.unit.casp.generate._support import make_task
from tests.unit.casp.runtime._support import default_budget, make_world

pytestmark = pytest.mark.unit

REGISTRY = load_registry(CONFIG_DIR / "sdk.yaml")
Reply = dict[str, Any] | str | Exception


class ScriptedLLM:
    """A ``StructuredLLM`` that replays one scripted reply per turn and records every prompt."""

    def __init__(self, replies: Sequence[Reply]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.info = ProviderInfo(provider="mock", model="scripted", tier=Tier.MOCK, task="casp_gen")

    def close(self) -> None:
        return None

    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        assert max_retries == 0, "B4 must not hide retries"
        self.prompts.append(prompt)
        reply = self.replies[min(len(self.prompts) - 1, len(self.replies) - 1)]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            raise StructuredOutputError("bad", attempts=1, last_raw_output=reply)
        return StructuredResult(value=schema.model_validate(reply), usage=None)


def call(tool: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"tool": tool, "args": list(args), "kwargs": kwargs}


def prompt_b4() -> Any:
    return load_b4_prompt(CONFIG_DIR, REGISTRY, index_name="bench-diverse")


def run_b4(
    replies: Sequence[Reply],
    *,
    task_params: bool = False,
    max_turns: int = 8,
    budget: Any = None,
    stop: threading.Event | None = None,
    sink: MemoryTraceSink | None = None,
    language: Any = "en",
) -> tuple[B4Outcome, ScriptedLLM, BudgetMeter, MemoryTraceSink]:
    used = budget or default_budget(
        generation_attempts=max_turns, generated_tokens=max_turns * 1024
    )
    meter = BudgetMeter(used, stop_requested=None if stop is None else stop.is_set)
    world = make_world(meter=meter)
    out = sink if sink is not None else MemoryTraceSink()
    recorder = TraceRecorder(out, trace_id="b4-trace", clock=meter.clock)
    llm = ScriptedLLM(replies)
    outcome = solve_task_b4(
        make_task("casp-t-01"),
        llm=llm,
        prompt=prompt_b4(),
        env=world.env,
        meter=meter,
        recorder=recorder,
        language=language,
        options=B4Options(
            max_turns=max_turns,
            max_new_tokens=256,
            observation_token_cap=1200,
            task_params=task_params,
        ),
    )
    return outcome, llm, meter, out


# ------------------------------------------------------------------------------------ the prompt
def test_the_prompt_has_the_same_reference_as_p_and_the_six_examples_in_tool_form() -> None:
    prompt = prompt_b4()
    from robosearch.casp.registry import render_reference

    assert render_reference(REGISTRY, index_name="bench-diverse") in prompt.text
    assert prompt.example_ids == tuple(f"casp-ex-0{i}" for i in range(1, 7))
    assert prompt.prompt_version == "casp-b4-v3" and len(prompt.prompt_sha256) == 64
    assert prompt.prompt_sha256 == prompt_b4().prompt_sha256  # deterministic
    assert '"tool": "quota_select"' in prompt.text and "{{" not in prompt.text


def test_the_examples_are_the_casp_examples_of_the_p_prompt() -> None:
    p_index = yaml.safe_load((CONFIG_DIR / "examples" / "index.yaml").read_text(encoding="utf-8"))
    b4 = yaml.safe_load((CONFIG_DIR / "b4" / "examples.yaml").read_text(encoding="utf-8"))
    assert [e["example_id"] for e in p_index["examples"]] == [
        e["example_id"] for e in b4["examples"]
    ]
    for p_example, b4_example in zip(p_index["examples"], b4["examples"], strict=True):
        assert " ".join(p_example["question"].split()) == " ".join(b4_example["question"].split())


def test_a_malformed_prompt_or_example_file_is_a_registry_error(tmp_path: Any) -> None:
    (tmp_path / "b4").mkdir()
    with pytest.raises(RegistryError, match="cannot read the B4 prompt files"):
        load_b4_prompt(tmp_path, REGISTRY, index_name="bench-diverse")
    (tmp_path / "b4" / "prompt_casp_b4_v3.md").write_text(
        "{{SDK_REFERENCE}} only", encoding="utf-8"
    )
    (tmp_path / "b4" / "examples.yaml").write_text("examples: []\n", encoding="utf-8")
    with pytest.raises(RegistryError, match="EXAMPLES"):
        load_b4_prompt(tmp_path, REGISTRY, index_name="bench-diverse")
    (tmp_path / "b4" / "prompt_casp_b4_v3.md").write_text(
        "{{SDK_REFERENCE}} {{EXAMPLES}}", encoding="utf-8"
    )
    (tmp_path / "b4" / "examples.yaml").write_text(
        "examples:\n- example_id: x\n  question: q\n  calls: [{tool: 3}]\n", encoding="utf-8"
    )
    with pytest.raises(RegistryError, match="malformed call"):
        load_b4_prompt(tmp_path, REGISTRY, index_name="bench-diverse")


def test_the_pins_name_the_prompt_the_protocol_and_the_turn_cap_source() -> None:
    pins = b4_pins(prompt_b4(), max_new_tokens=1024, observation_token_cap=1200)
    assert pins["system"] == "B4" and pins["max_turns"] == "llm_calls_max of the frozen task"
    assert pins["prompt_sha256"] == prompt_b4().prompt_sha256
    assert pins["nested_aggregates"] == sorted(AGGREGATE_TOOLS)
    other = b4_pins(prompt_b4(), max_new_tokens=512, observation_token_cap=1200)
    assert other != pins  # a changed option is a different partition


# ------------------------------------------------------------------------------------ the examples
def example_calls() -> list[tuple[str, list[dict[str, Any]]]]:
    raw = yaml.safe_load((CONFIG_DIR / "b4" / "examples.yaml").read_text(encoding="utf-8"))
    return [(e["example_id"], e["calls"]) for e in raw["examples"]]


@pytest.mark.parametrize(("example_id", "calls"), example_calls())
def test_every_example_runs_without_a_tool_error_on_the_fake_corpus(
    example_id: str, calls: list[dict[str, Any]]
) -> None:
    outcome, llm, _, _ = run_b4(calls)
    assert outcome.end_reason == "result", (example_id, llm.prompts[-1][-600:])
    assert outcome.tool_errors == 0 and outcome.format_errors == 0
    assert outcome.turns == len(calls)
    assert outcome.result.policy_id is None and not outcome.result.fell_back


# ------------------------------------------------------------------------------------ the loop
def test_a_table_answer_goes_through_handles_inline_aggregates_and_result() -> None:
    replies = [
        call("episodes", task_type="stack"),
        call("group_by", "$h1", keys=["robot_model"]),
        {
            "tool": "table",
            "args": ["$h2"],
            "kwargs": {"n": {"call": "count"}, "ok": {"call": "rate", "args": ["task_success"]}},
        },
        call("result", table="$h3"),
    ]
    outcome, llm, meter, sink = run_b4(replies)
    assert outcome.ok and outcome.turns == 4
    table = outcome.result.table
    assert table is not None and table.columns == ("robot_model", "n", "ok")
    assert sum(int(row[1] or 0) for row in table.rows) > 0
    assert outcome.result.termination_reason == "objective_satisfied" and outcome.result.satisfied
    # the model sees its own calls and the observations of the earlier turns, not the later ones
    assert "Observation 1:" in llm.prompts[1] and '"handle": "h1"' in llm.prompts[1]
    assert "Observation 3:" in llm.prompts[3] and "Observation 4" not in llm.prompts[3]
    assert "TASK_ID: casp-t-01" in llm.prompts[0]
    usage = meter.usage()
    assert usage["generation_attempts"] == 4 and usage["primitive_calls"] == 4
    kinds = [e.event for e in sink.events]
    assert kinds[0] == "objective" and kinds[-1] == "stop"
    assert kinds.count("generate") == 4 and kinds.count("observe") == 3  # no observe after result
    shown = [e.data["estimated_tokens"] for e in sink.events if e.event == "observe"]
    assert all(isinstance(n, int) for n in shown) and outcome.tokens_shown == sum(
        n for n in shown if isinstance(n, int)
    )
    stop = sink.events[-1].data
    assert stop["end_reason"] == "result" and stop["ok"] is True and stop["attempts"] == 4


def test_a_column_reference_turns_a_table_into_a_list_for_where_and_items() -> None:
    replies = [
        call("episodes", task_type="stack", outcome="failure"),
        call("where", "$h1", episode_id__in="$h1[episode_id]"),
        call("result", items="$h2"),
    ]
    outcome, _, _, _ = run_b4(replies)
    assert outcome.ok and outcome.tool_errors == 0
    assert len(outcome.result.items) > 0


def test_an_attribute_reference_reads_the_allow_listed_attributes_only() -> None:
    replies = [
        call("episodes", task_type="stack"),
        call("coverage", "$h1", by=["robot_model"], targets={"*": 0}),
        call("result", items="$h1", unresolved="$h2.missing"),
    ]
    assert run_b4(replies)[0].ok
    denied = [call("episodes"), call("where", "$h1.__class__", n__gte=1)]
    outcome, llm, _, _ = run_b4(
        [*denied, call("result", unresolved=["gave up"], stop="no_results")]
    )
    assert outcome.tool_errors == 1 and outcome.ok
    assert '"error"' in llm.prompts[2]


def test_bad_references_unknown_tools_and_non_aggregate_nesting_are_error_observations() -> None:
    replies = [
        call("where", "$h9", n__gte=1),  # no such handle yet
        call("rm_rf", "/"),  # no such tool
        call("table", "$h1", n={"call": "episodes"}),  # only aggregates may be inline
        call("episodes", task_type="stack", bogus=1),  # a keyword the SDK refuses
        call("result", unresolved=["nothing"], stop="no_results"),
    ]
    outcome, llm, _, _ = run_b4(replies)
    assert outcome.ok and outcome.tool_errors == 4 and outcome.turns == 5
    for i, code in enumerate(("UnknownHandle", "UnknownPrimitive"), start=2):
        assert code in llm.prompts[i]
    assert outcome.result.termination_reason == "no_results" and not outcome.result.items


def test_a_reply_that_is_not_a_call_wastes_the_turn_and_no_retry_is_hidden() -> None:
    outcome, llm, _, sink = run_b4(
        ["not json at all", call("result", unresolved=["x"], stop="no_results")]
    )
    assert outcome.ok and outcome.format_errors == 1 and outcome.turns == 2
    assert len(llm.prompts) == 2  # one generation per turn
    assert "(no valid call)" in llm.prompts[1] and "BadReply" in llm.prompts[1]
    assert sum(1 for e in sink.events if e.event == "generate") == 2


def test_the_turn_cap_ends_the_task_without_items_and_says_so() -> None:
    outcome, llm, _, _ = run_b4([call("episodes")], max_turns=3)
    assert outcome.end_reason == "turns_exhausted" and outcome.turns == 3 and len(llm.prompts) == 3
    result = outcome.result
    assert result.termination_reason == "budget_exhausted" and not result.items
    assert any("3 tool calls" in u for u in result.unresolved) and not result.satisfied


def test_a_spent_primitive_budget_and_a_stop_file_end_the_run_honestly() -> None:
    from robosearch.schemas import CallLimits

    tight = default_budget(
        calls=CallLimits(free=100, cheap=1, moderate=10, expensive=1),
        generation_attempts=8,
        generated_tokens=8192,
    )
    outcome, _, _, _ = run_b4([call("episodes"), call("episodes", task_type="stack")], budget=tight)
    assert outcome.end_reason == "budget_exhausted"
    assert outcome.result.termination_reason == "budget_exhausted"
    stop = threading.Event()
    stop.set()
    stopped, llm, _, _ = run_b4([call("episodes")], stop=stop)
    assert stopped.end_reason == "stopped" and stopped.result.termination_reason == "stopped"
    assert llm.prompts == []  # nothing was generated after the STOP


def test_the_generation_budget_is_charged_per_turn() -> None:
    small = default_budget(generation_attempts=2, generated_tokens=8192)
    outcome, _, _, _ = run_b4([call("episodes")], max_turns=8, budget=small)
    assert outcome.end_reason == "budget_exhausted" and outcome.turns == 3


def test_a_failing_provider_ends_the_task_with_an_error_result() -> None:
    outcome, _, _, sink = run_b4([call("episodes"), ProviderError("down")])
    assert outcome.end_reason == "generator_error" and outcome.result.termination_reason == "error"
    failed = [e for e in sink.events if e.event == "generate" and e.data.get("ok") is False]
    assert len(failed) == 1


def test_a_journal_that_cannot_be_written_is_reported_not_raised() -> None:
    class Failing(MemoryTraceSink):
        def emit(self, event: Any) -> None:
            if event.event == "observe":
                raise OSError("disk full")
            super().emit(event)

    outcome, _, _, _ = run_b4(
        [call("episodes"), call("result", unresolved=["x"], stop="no_results")], sink=Failing()
    )
    assert outcome.end_reason == "trace_failed"


def test_the_japanese_question_is_shown_when_asked() -> None:
    task = make_task("casp-t-01")
    _, llm, _, _ = run_b4([call("result", unresolved=["x"], stop="no_results")], language="ja")
    assert task.text_ja in llm.prompts[0] and task.text_en not in llm.prompts[0]


def test_observations_are_data_cut_to_the_cap() -> None:
    outcome, llm, _, _ = run_b4(
        [call("episodes"), call("result", unresolved=["x"], stop="no_results")]
    )
    assert outcome.ok
    first = llm.prompts[1].split("Observation 1: ", 1)[1].split("\n", 1)[0]
    body = json.loads(first)
    assert body["kind"] == "episode_set" and body["count"] == 72
    assert body["data"]["is_data"] is True and len(body["data"]["rows"]) <= 5


# ------------------------------------------------------------------------------------ the adapter
def test_the_json_adapter_extracts_the_first_object_from_fenced_or_wrapped_text() -> None:
    generator = MockPolicyGenerator(
        {"x": ['Sure!\n```json\n{"tool": "episodes", "kwargs": {"outcome": "failure"}}\n```']}
    )
    llm = PolicyJsonLLM(generator, prompt_version="casp-gen-v1", max_new_tokens=128)
    reply = llm.generate_json("TASK_ID: x\nask", B4Call, max_retries=0)
    assert reply.value.tool == "episodes" and reply.value.kwargs == {"outcome": "failure"}
    assert reply.usage is not None and reply.usage.calls == 1 and reply.usage.output_tokens > 0
    assert llm.info.model == "mock"


def test_the_json_adapter_retries_only_when_asked_and_aggregates_usage() -> None:
    generator = MockPolicyGenerator({"x": ["nope", '{"tool": "count"}']})
    llm = PolicyJsonLLM(generator, prompt_version="casp-gen-v1", max_new_tokens=128)
    with pytest.raises(StructuredOutputError) as info:
        llm.generate_json("TASK_ID: x\nask", B4Call, max_retries=0)
    assert info.value.attempts == 1 and info.value.last_raw_output == "nope"
    again = PolicyJsonLLM(
        MockPolicyGenerator({"x": ["nope", "still nope"]}),
        prompt_version="casp-gen-v1",
        max_new_tokens=64,
    )
    with pytest.raises(StructuredOutputError) as second:
        again.generate_json("TASK_ID: x\nask", B4Call, max_retries=1)
    assert second.value.attempts == 2


def test_the_json_adapter_rejects_a_reply_with_an_unknown_key() -> None:
    generator = MockPolicyGenerator(default=fenced('{"tool": "count", "oops": 1}'))
    llm = PolicyJsonLLM(generator, prompt_version="casp-gen-v1", max_new_tokens=64)
    with pytest.raises(StructuredOutputError):
        llm.generate_json("ask", B4Call, max_retries=0)
    zero = Usage.zero()
    assert zero.calls == 0


# ------------------------------------------------------------------------------------ task params
# The optional variant "B4 with task params" (D-099, post-hoc supplementary run). The counted B4
# (prompt casp-b4-v3, partition of the run p8-v1-B4) must stay byte-identical.
COUNTED_B4_PROMPT_SHA256 = "7a80690d203d1f46cf5836aa83d521d5646999cf4e8565fcccebd3ec86c1c414"
COUNTED_B4_OPTIONS_DIGEST = "38f810ed6a785fb4926862c1cddfc4ee067d4d7c3aed8a6965c2cf6ad4bd3d0f"
COUNTED_TASK_BLOCK = (
    "## Task\nTASK_ID: casp-t-01\nWhich robot has the most pick-and-place episodes?\n"
    "You have at most 8 tool calls in total, the final `result` call included. A call that "
    "fails, or a reply that is not a valid call, still uses one of them; the last call must be "
    "`result`."
)


def counted_pins(**extra: Any) -> dict[str, Any]:
    gen = load_generator_config(CONFIG_DIR / "generator.yaml")
    return dict(
        b4_pins(
            prompt_b4(),
            max_new_tokens=gen.max_new_tokens,
            observation_token_cap=gen.observation_token_cap,
            **extra,
        )
    )


def test_the_default_task_block_is_the_counted_text_byte_for_byte() -> None:
    assert B4Options(max_turns=8, max_new_tokens=1, observation_token_cap=1).task_params is False
    _outcome, llm, _meter, _sink = run_b4([call("result", items=[])])
    assert COUNTED_TASK_BLOCK in llm.prompts[0]
    assert "Parameters of the request" not in llm.prompts[0]
    assert "min_n" not in llm.prompts[0]  # the params of the task stay hidden by default


def test_the_default_options_digest_and_prompt_are_the_counted_ones() -> None:
    assert prompt_b4().prompt_sha256 == COUNTED_B4_PROMPT_SHA256
    pins = counted_pins()
    assert "task_params" not in pins  # the key exists ONLY for the variant
    assert options_digest(pins) == COUNTED_B4_OPTIONS_DIGEST
    assert b4_pins(prompt_b4(), max_new_tokens=1024, observation_token_cap=1200) == b4_pins(
        prompt_b4(), max_new_tokens=1024, observation_token_cap=1200, task_params=False
    )


def test_task_params_changes_the_options_digest_that_names_the_partition() -> None:
    pins = counted_pins(task_params=True)
    assert pins["task_params"] is True
    assert {k: v for k, v in pins.items() if k != "task_params"} == counted_pins()
    assert options_digest(pins) != COUNTED_B4_OPTIONS_DIGEST


def test_task_params_appends_the_block_before_the_turn_cap_and_nothing_else() -> None:
    _outcome, llm, _meter, _sink = run_b4([call("result", items=[])], task_params=True)
    block = (
        "## Task\nTASK_ID: casp-t-01\nWhich robot has the most pick-and-place episodes?\n\n"
        f"{TASK_PARAMS_HEADING}\n"
        '{"filters":{"robot":"franka_panda"},"min_n":5}\n\n'
        "You have at most 8 tool calls in total, the final `result` call included. A call that "
        "fails, or a reply that is not a valid call, still uses one of them; the last call "
        "must be `result`."
    )
    assert block in llm.prompts[0]
    assert TASK_PARAMS_HEADING == (
        "Parameters of the request (data, JSON; copy exact column names, filter values, "
        "thresholds and event names from it):"
    )
    # everything before the task block (rules, reference, examples) is the frozen prompt text
    assert llm.prompts[0].startswith(prompt_b4().text + "\n\n## Task\n")


def test_the_params_text_of_b4_equals_the_one_p_shows_byte_for_byte() -> None:
    params: dict[str, Any] = {
        "b": [1, 2, {"z": None}],
        "a": "電気",
        "nested": {"k": 1.5, "t": True},
    }
    task = make_task(params=params)
    p_message = build_user_message(task)
    p_line = next(row for row in p_message.splitlines() if row.startswith("{"))
    b4_block = _task_block(task, "en", 8, task_params=True)
    b4_line = next(row for row in b4_block.splitlines() if row.startswith("{"))
    assert b4_line == p_line
    assert b4_block.encode("utf-8").count(p_line.encode("utf-8")) == 1
