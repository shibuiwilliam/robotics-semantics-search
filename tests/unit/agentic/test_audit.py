"""The post-run leakage audit (ADR-0023 A-21 guard 6)."""

from __future__ import annotations

from typing import Any

import pytest

from robosearch.agentic.audit import audit_stream, outcome_terms
from robosearch.agentic.config import load_agent_config
from robosearch.agentic.journal import (
    JournalEntry,
    JournalMismatchError,
    JsonlRequestRecorder,
    JsonlTurnJournal,
    MemoryRequestRecorder,
    read_request_stream,
)
from robosearch.providers.base import ERAgentMessage, ERAgentRequest, ERToolCall, ERToolResult
from robosearch.schemas.episode import FailureMode

pytestmark = pytest.mark.unit

DIGEST = "ab" * 32


def _line(role: str, text: str = "", **extra: Any) -> dict[str, Any]:
    return {"turn": 1, "role": role, "text": text, "frames": [], "tool_results": [], **extra}


def test_outcome_terms_are_the_keys_and_the_failure_kinds_of_the_instance() -> None:
    assert outcome_terms(["none", "none"]) == {"task_success", "failure_mode"}
    assert outcome_terms(["slip", "none", "drop"]) == {
        "task_success",
        "failure_mode",
        "slip",
        "drop",
    }
    assert "divergence" in outcome_terms(m.value for m in FailureMode)


def test_identity_strings_are_found_anywhere_outcome_strings_only_in_harness_text() -> None:
    lines = [
        _line("system", "You control a robot."),
        _line("model", f"I think the scene {DIGEST} is odd and the object will slip."),
        _line(
            "tool",
            "",
            tool_results=[
                {
                    "name": "search_past_cases",
                    "text": "failure_mode=slip outcome=failure",
                    "is_error": False,
                }
            ],
        ),
        _line(
            "tool",
            "",
            tool_results=[{"name": "run_attempt", "text": "Attempt 1 ran.", "is_error": False}],
        ),
    ]
    found = audit_stream(
        lines,
        task_id="t000",
        arm="t",
        identity_terms={DIGEST},
        outcome_term_set=outcome_terms(["slip"]),
    )
    # the model's own words and the corpus rows of other episodes are not harness text
    assert [(f.kind, f.term) for f in found] == [("identity", DIGEST)]
    leaky = [
        *lines,
        _line("user", "No attempts left. The object did slip."),
        _line(
            "tool",
            "",
            tool_results=[{"name": "run_attempt", "text": "task_success=False", "is_error": False}],
        ),
    ]
    found = audit_stream(
        leaky,
        task_id="t000",
        arm="t",
        identity_terms=set(),
        outcome_term_set=outcome_terms(["slip"]),
    )
    assert sorted((f.kind, f.term) for f in found) == [
        ("outcome", "slip"),
        ("outcome", "task_success"),
    ]


def test_matching_is_by_whole_word_and_case_insensitive() -> None:
    lines = [_line("user", "Hold it steady and do not Slippery-slope"), _line("user", "SLIP now")]
    found = audit_stream(
        lines, task_id="t", arm="n", identity_terms=set(), outcome_term_set={"slip"}
    )
    assert [f.turn for f in found] == [1]  # only the second line holds the word "slip"
    assert found[0].term == "slip"


def test_the_clean_prompt_set_passes_the_audit() -> None:
    config = load_agent_config()
    text = " ".join(
        [
            config.prompts.system_instruction,
            config.prompts.forced_finish,
            config.prompts.attempt_result,
        ]
    )
    found = audit_stream(
        [_line("system", text)],
        task_id="t",
        arm="n",
        identity_terms={DIGEST},
        outcome_term_set=outcome_terms(m.value for m in FailureMode),
    )
    assert found == []


# ------------------------------------------------------------------------------ the journal
def _entry(index: int, content: str = "cd" * 32) -> JournalEntry:
    return JournalEntry(
        index=index,
        content_sha256=content,
        text="hi",
        tool_calls=(ERToolCall(call_id="c", name="finish", arguments={"attempt_index": None}),),
        thought_signature="sig",
        usage=None,
        request_sha256="ef" * 32,
        response_text="hi",
        served_model_version="m",
        invalid_reason=None,
    )


def test_jsonl_journal_round_trips_and_drops_a_torn_last_line(tmp_path: Any) -> None:
    journal = JsonlTurnJournal(tmp_path / "j" / "a.jsonl")
    assert journal.entries() == ()
    journal.append(_entry(0))
    journal.append(_entry(1))
    with pytest.raises(ValueError, match="expects turn 2"):
        journal.append(_entry(5))
    assert [e.index for e in journal.entries()] == [0, 1]
    assert journal.entries()[0].tool_calls[0].name == "finish"
    path = tmp_path / "j" / "a.jsonl"
    path.write_text(path.read_text() + '{"index": 2, "conte')  # killed mid-write
    assert [e.index for e in JsonlTurnJournal(path).entries()] == [0, 1]
    JsonlTurnJournal(path).append(_entry(2))  # the torn line is dropped on the next read
    assert JournalMismatchError is not None


def test_request_recorder_writes_only_new_messages_and_no_pixels(tmp_path: Any) -> None:
    config = load_agent_config()
    request = ERAgentRequest(
        system_instruction="sys",
        messages=(
            ERAgentMessage(role="user", text="go"),
            ERAgentMessage(
                role="model",
                text="",
                tool_calls=(ERToolCall(call_id="c", name="outcome_stats", arguments={}),),
                thought_signature="s",
            ),
            ERAgentMessage(
                role="tool",
                tool_results=(
                    ERToolResult(call_id="c", name="outcome_stats", text="n=9", is_error=False),
                ),
            ),
        ),
        tools=config.action_declarations(),
        max_output_tokens=10,
    )
    memory = MemoryRequestRecorder()
    memory.record(0, request, 0)
    memory.record(1, request, 2)
    assert [(ln["turn"], ln["role"]) for ln in memory.lines] == [
        (0, "system"),
        (0, "user"),
        (0, "model"),
        (0, "tool"),
        (1, "tool"),
    ]
    disk = JsonlRequestRecorder(tmp_path / "r" / "x.jsonl")
    disk.begin()
    disk.record(0, request, 0)
    lines = read_request_stream(tmp_path / "r" / "x.jsonl")
    assert len(lines) == 4 and lines[3]["tool_results"] == [
        {"name": "outcome_stats", "text": "n=9", "is_error": False}
    ]
    disk.begin()  # a re-run truncates
    assert read_request_stream(tmp_path / "r" / "x.jsonl") == []
