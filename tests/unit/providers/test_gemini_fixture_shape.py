"""The committed Interactions fixture is in the shape the live API returned (risk R-28).

``tests/fixtures/er/gemini/interactions.json`` holds ``steps`` responses (``thought``,
``model_output`` with ``content`` parts, ``function_call``) and ``usage.total_*_tokens``. Here it is
parsed through the real code path of ``gemini_robotics.py`` (``_normalise`` and the provider's
``reason_json`` / ``agent_turn`` over a fake client; no network), and, when ``google-genai`` is
installed, validated by the SDK's own ``Interaction`` model. ``tests/fixtures/er/gemini/README.md``
lists what was observed in stored live data and what is unverified.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.providers import gemini_robotics as gr
from robosearch.providers.gemini_robotics import GeminiBlockedError, GeminiIncompleteError
from robosearch.schemas.er import ERJudgeAnswer, ERPointList, ERTemporalAnswer
from tests.unit.providers import test_gemini_agent_turn as agent_tests
from tests.unit.providers import test_gemini_robotics as er_tests

pytestmark = pytest.mark.unit

JsonDict = dict[str, Any]
hermetic = er_tests.hermetic  # re-exported autouse fixture: no network, no ambient key

# case -> (status, text is None, input, output, thought, model)
EXPECTED: dict[str, tuple[str, bool, int, int, int, str | None]] = {
    "completed_points": ("completed", False, 300, 40, 120, "gemini-robotics-er-2-preview"),
    "completed_judge": ("completed", False, 3898, 15, 245, "gemini-robotics-er-2-preview"),
    "completed_temporal": ("completed", False, 24902, 35, 201, "gemini-robotics-er-2-preview"),
    "incomplete_at_cap": ("incomplete", False, 300, 0, 1024, "gemini-robotics-er-2-preview"),
    "agent_function_call_requires_action": (
        "requires_action",
        True,
        2765,
        39,
        42,
        "gemini-robotics-er-2-preview",
    ),
    "agent_function_call_completed": (
        "completed",
        True,
        2953,
        47,
        73,
        "gemini-robotics-er-2-preview",
    ),
    "agent_finish_call": (
        "requires_action",
        True,
        15656,
        14,
        147,
        "gemini-robotics-er-2-preview",
    ),
    "blocked_billed": ("failed", True, 300, 0, 0, None),
    "blocked_unbilled": ("failed", True, 0, 0, 0, None),
    "completed_empty": ("completed", True, 300, 0, 50, None),
    "failed_no_reason": ("failed", True, 0, 0, 0, None),
}


def raw_cases() -> JsonDict:
    return er_tests.fixture_json()["responses"]


def test_every_response_of_the_fixture_has_an_expectation_and_a_provenance() -> None:
    data = er_tests.fixture_json()
    assert set(raw_cases()) == set(EXPECTED)
    assert set(raw_cases()) <= set(data["provenance"])


def test_the_fixture_responses_use_the_steps_shape_not_the_legacy_outputs() -> None:
    for name, case in raw_cases().items():
        assert "steps" in case and "outputs" not in case, name
        assert "block_reason" not in case, name
        assert set(case["usage"]) == {
            "total_input_tokens",
            "total_output_tokens",
            "total_thought_tokens",
            "total_tokens",
        }, name
        assert {s["type"] for s in case["steps"]} <= {"thought", "model_output", "function_call"}


@pytest.mark.parametrize("case", sorted(EXPECTED))
def test_normalise_reads_status_text_and_usage(case: str) -> None:
    status, no_text, n_in, n_out, n_thought, model = EXPECTED[case]
    for response in (raw_cases()[case], er_tests.recorded_response(case)):  # dict and namespace
        parsed = gr._normalise(response, agent=case.startswith("agent_"))  # pyright: ignore[reportPrivateUsage]
        assert parsed.status == status
        assert (parsed.text is None) is no_text
        assert (parsed.input_tokens, parsed.output_tokens, parsed.thought_tokens) == (
            n_in,
            n_out,
            n_thought,
        )
        assert parsed.served_model_version == model


def test_thought_tokens_are_separate_from_output_tokens_as_observed_live() -> None:
    """Stored live calls had output < thought (14 against 147): the output total excludes thoughts,
    so the provider books ``output + thought`` as the output tokens."""
    parsed = gr._normalise(raw_cases()["agent_finish_call"], agent=True)  # pyright: ignore[reportPrivateUsage]
    assert parsed.output_tokens < parsed.thought_tokens


def test_function_call_steps_are_read_with_id_arguments_and_signature() -> None:
    parsed = gr._normalise(raw_cases()["agent_function_call_requires_action"], agent=True)  # pyright: ignore[reportPrivateUsage]
    (call,) = parsed.calls
    assert call.call_id == "call_4866976877829341193" and call.name == "outcome_stats"
    assert call.arguments == {
        "object_shape": "box",
        "robot_model": "franka_panda",
        "task_type": "bin_place",
    }
    assert parsed.thought_signature == "RW5jcnlwdGVkLXNpZ25hdHVyZS1maXh0dXJl"
    assert parsed.text is None


def test_block_marker_is_read_from_the_errors_of_the_interaction() -> None:
    blocked = gr._normalise(raw_cases()["blocked_billed"])  # pyright: ignore[reportPrivateUsage]
    assert blocked.block_marker is not None and "SAFETY" in blocked.block_marker
    assert gr._normalise(raw_cases()["failed_no_reason"]).block_marker is None  # pyright: ignore[reportPrivateUsage]


class TestProviderOverTheFixture:
    def test_a_json_schema_answer_is_parsed_with_usage_booked(self, tmp_path: Path) -> None:
        env = er_tests.make_env(tmp_path, [er_tests.recorded_response("completed_points")])
        result = env.provider.reason_json_detailed(er_tests.er_request(), ERPointList)
        assert result.value.items[0].label == "cylinder"
        assert (result.input_tokens, result.thought_tokens) == (300, 120)
        assert result.usage.input_tokens == 300 and result.usage.output_tokens == 40 + 120
        (row,) = er_tests.rows_of(env.guard, "usage")
        assert row["input_tokens"] == 300 and row["output_tokens"] == 160

    def test_a_judge_answer_with_the_observed_live_numbers(self, tmp_path: Path) -> None:
        env = er_tests.make_env(tmp_path, [er_tests.recorded_response("completed_judge")])
        result = env.provider.reason_json_detailed(er_tests.er_request(), ERJudgeAnswer)
        assert result.value.grade == 2 and "collision" in result.value.rationale
        assert (result.input_tokens, result.thought_tokens) == (3898, 245)
        assert result.usage.output_tokens == 15 + 245

    def test_a_temporal_answer_with_a_null_field(self, tmp_path: Path) -> None:
        env = er_tests.make_env(tmp_path, [er_tests.recorded_response("completed_temporal")])
        request = er_tests.er_request(frames=12)
        result = env.provider.reason_json_detailed(request, ERTemporalAnswer)
        assert result.value.completion_frame is None
        assert result.value.failure_frame == "F06"
        assert result.served_model_version == "gemini-robotics-er-2-preview"

    def test_the_cap_status_is_an_incomplete_paid_error(self, tmp_path: Path) -> None:
        env = er_tests.make_env(tmp_path, [er_tests.recorded_response("incomplete_at_cap")])
        with pytest.raises(GeminiIncompleteError) as info:
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert info.value.usage.output_tokens == 1024

    def test_a_safety_error_of_the_interaction_is_a_blocked_error(self, tmp_path: Path) -> None:
        env = er_tests.make_env(tmp_path, [er_tests.recorded_response("blocked_billed")])
        with pytest.raises(GeminiBlockedError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)

    @pytest.mark.parametrize(
        ("case", "args"),
        [
            (
                "agent_function_call_requires_action",
                {"object_shape": "box", "robot_model": "franka_panda", "task_type": "bin_place"},
            ),
            ("agent_function_call_completed", None),
        ],
    )
    def test_an_agent_turn_accepts_both_statuses_of_a_function_call(
        self, tmp_path: Path, case: str, args: JsonDict | None
    ) -> None:
        """The live status of a function-calling turn is unverified: both are accepted. The calls
        here are the analysis tools, not the run tool, so the turn is a recorded invalid one."""
        env = agent_tests.make_env(tmp_path, [er_tests.recorded_response(case)])
        turn = env.provider.agent_turn(agent_tests.first_request())
        assert turn.served_model_version == "gemini-robotics-er-2-preview"
        assert turn.usage is not None
        assert turn.usage.input_tokens in (2765, 2953)
        assert turn.thought_signature == "RW5jcnlwdGVkLXNpZ25hdHVyZS1maXh0dXJl"
        if args is not None:
            assert turn.tool_calls and turn.tool_calls[0].arguments == args
        assert turn.tool_calls[0].call_id.startswith("call_")


class TestAgainstTheSdkModels:
    @pytest.fixture
    def sdk(self) -> Any:
        pytest.importorskip("google.genai")
        return importlib.import_module("google.genai._gaos.types.interactions")

    @pytest.mark.parametrize("case", sorted(EXPECTED))
    def test_the_sdk_model_validates_and_reads_the_same(self, sdk: Any, case: str) -> None:
        interaction = sdk.Interaction.model_validate(raw_cases()[case])
        from_model = gr._normalise(interaction, agent=case.startswith("agent_"))  # pyright: ignore[reportPrivateUsage]
        from_dict = gr._normalise(raw_cases()[case], agent=case.startswith("agent_"))  # pyright: ignore[reportPrivateUsage]
        assert from_model == from_dict

    def test_the_sdk_dump_round_trips_the_steps(self, sdk: Any) -> None:
        for case, response in raw_cases().items():
            dumped = sdk.Interaction.model_validate(response).model_dump(
                by_alias=True, exclude_none=True, mode="json"
            )
            assert dumped["steps"] == response["steps"], case


class TestLegacyOutputsShape:
    """The pre-live ``outputs`` spelling is still supported by the parser (kept deliberately)."""

    def test_the_legacy_text_response_is_read(self) -> None:
        legacy = er_tests.fixture_json()["legacy_outputs"]["completed_points"]
        parsed = gr._normalise(legacy)  # pyright: ignore[reportPrivateUsage]
        new = gr._normalise(raw_cases()["completed_points"])  # pyright: ignore[reportPrivateUsage]
        assert parsed.text == new.text and parsed.status == new.status
        assert (parsed.input_tokens, parsed.output_tokens, parsed.thought_tokens) == (300, 40, 120)

    def test_the_legacy_block_reason_is_still_a_block_marker(self, tmp_path: Path) -> None:
        legacy = er_tests.to_ns(er_tests.fixture_json()["legacy_outputs"]["blocked_billed"])
        env = er_tests.make_env(tmp_path, [legacy])
        with pytest.raises(GeminiBlockedError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)

    def test_namespace_without_steps_or_outputs_has_no_text(self) -> None:
        parsed = gr._normalise(SimpleNamespace(status="completed", usage=None))  # pyright: ignore[reportPrivateUsage]
        assert parsed.text is None and parsed.input_tokens == 0
