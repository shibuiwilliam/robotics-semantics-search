"""The request this provider sends and the response it reads, against the real ``google-genai``
Interactions API surface (risk R-28; found by the first live check: ``create()`` raised
``TypeError: unexpected keyword argument(s): max_output_tokens``).

Two layers, both hermetic (no network, no key, no API call):

* ``TestWireKeysWithoutSdk`` pins the keys against a COPY of the SDK 3.6.1 field names and checks
  the cost-safety contract with the fake client: every ``interactions.create`` call carries
  ``automatic_continuation=False`` and ``max_output_tokens`` is never a top-level key. It runs
  whether or not ``google-genai`` is installed.
* ``TestRealSdkSurface`` drives the REAL SDK client over an ``httpx.MockTransport``: the body that
  would go on the wire is captured and checked key by key against the SDK's own ``TypedDict``
  parameter types, and hand-written ``Interaction`` JSON (``steps``, ``usage``) is parsed by the
  SDK models before the provider reads it. Skipped when ``google-genai`` is not installed.

The responses here are hand written from the SDK type definitions; nothing was returned by the
service.
"""

from __future__ import annotations

import importlib
import json
import socket
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robosearch.providers import gemini_robotics as gr
from robosearch.providers.api_guard import PaidCallError
from robosearch.providers.base import CaptionRequest, ERRequest, JudgeRequest, PhysicsFacts
from robosearch.providers.gemini_robotics import (
    GeminiIncompleteError,
    GeminiInvalidRequestError,
    GeminiModelRetiredError,
    GeminiPaidTransientError,
    GeminiRateLimitedError,
    GeminiRobotics,
    GeminiTransientError,
    GenAIClient,
    build_gemini_robotics,
    build_request,
)
from robosearch.schemas.er import ER_MODEL_ID, ERPointList, gemini_response_schema
from tests.unit.providers import test_gemini_agent_turn as agent_tests
from tests.unit.providers import test_gemini_robotics as er_tests

pytestmark = pytest.mark.unit

JsonDict = dict[str, Any]

# google-genai 3.6.1, ``CreateModelInteractionParam`` and ``GenerationConfigParam`` field names
# (copied so the check also runs where the SDK is not installed).
BODY_FIELDS = frozenset(
    {
        "model",
        "background",
        "cached_content",
        "continuation_token",
        "environment",
        "generation_config",
        "input",
        "labels",
        "previous_interaction_id",
        "response_format",
        "response_mime_type",
        "response_modalities",
        "safety_settings",
        "service_tier",
        "store",
        "stream",
        "system_instruction",
        "tools",
        "webhook_config",
    }
)
GENERATION_CONFIG_FIELDS = frozenset(
    {
        "image_config",
        "max_output_tokens",
        "seed",
        "speech_config",
        "stop_sequences",
        "temperature",
        "thinking_level",
        "thinking_summaries",
        "tool_choice",
        "top_p",
        "transcription_config",
        "video_config",
    }
)
CREATE_OPTIONS = frozenset({"automatic_continuation", "timeout"})  # create() options, not body


@pytest.fixture(autouse=True)
def hermetic(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No network, no ambient key (invariant 13)."""
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROBOSEARCH_ALLOW_API"):
        monkeypatch.delenv(name, raising=False)
    hits: list[object] = []

    def _refuse(self: socket.socket, address: object) -> None:
        hits.append(address)
        raise AssertionError(f"network access attempted: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    yield
    assert hits == []


def assert_create_kwargs(kwargs: JsonDict) -> None:
    """The contract of one ``client.interactions.create(**kwargs)`` call."""
    assert kwargs["automatic_continuation"] is False
    assert "max_output_tokens" not in kwargs and "thinking_level" not in kwargs
    assert set(kwargs) - CREATE_OPTIONS <= BODY_FIELDS, sorted(
        set(kwargs) - CREATE_OPTIONS - BODY_FIELDS
    )
    generation_config = kwargs["generation_config"]
    assert set(generation_config) <= GENERATION_CONFIG_FIELDS
    assert isinstance(generation_config["max_output_tokens"], int)
    assert generation_config["max_output_tokens"] > 0
    assert generation_config["thinking_level"] in {"minimal", "low", "medium", "high"}
    assert kwargs["store"] is False


# =========================================================================== without the SDK
class TestWireKeysWithoutSdk:
    def test_single_shot_kwargs_use_only_sdk_body_fields(self) -> None:
        for tools in ((), ("code_execution",)):
            req = er_tests.er_request(frames=2, system="Be precise.", tools=tools)
            kwargs = build_request(req, ERPointList, model=ER_MODEL_ID).interaction_kwargs()
            assert_create_kwargs(kwargs)
            assert kwargs["generation_config"] == {
                "thinking_level": "low",
                "max_output_tokens": 1024,
            }
            assert kwargs["response_format"]["schema"] == gemini_response_schema(ERPointList)
            assert ("tools" in kwargs) == bool(tools)

    def test_agent_kwargs_use_only_sdk_body_fields(self) -> None:
        kwargs = gr.agent_interaction_kwargs(agent_tests.second_request("sig-1"), model=ER_MODEL_ID)
        assert_create_kwargs(kwargs)
        assert "response_format" not in kwargs  # a structured answer is never mixed with calls
        assert {t["type"] for t in kwargs["tools"]} == {"function"}

    def test_every_create_call_of_every_request_kind_carries_automatic_continuation_off(
        self, tmp_path: Path
    ) -> None:
        points = er_tests.make_response(er_tests.POINTS_TEXT)
        verdict = er_tests.make_response('{"grade": 3, "rationale": "close match"}')
        caption = er_tests.make_response('{"caption": "The arm lifts the cube."}')
        env = er_tests.make_env(tmp_path, [points], task="er_bench")
        env.provider.reason_json(er_tests.er_request(), ERPointList)
        judge_env = er_tests.make_env(tmp_path / "j", [verdict], task="er_judge")
        judge_env.provider.judge(
            JudgeRequest(query="q", candidate_caption="c", frames=(er_tests.tiny_image(1),))
        )
        caption_env = er_tests.make_env(tmp_path / "c", [caption], task="er_annotate")
        caption_env.provider.caption(
            CaptionRequest(
                frames=(er_tests.tiny_image(1),),
                timestamps_sec=(0.0,),
                facts=PhysicsFacts(
                    robot_model="franka_panda", peak_contact_force_n=12.0, task_success=False
                ),
            )
        )
        agent_env = agent_tests.make_env(
            tmp_path / "a",
            [
                agent_tests.response(
                    agent_tests.call_item("run_attempt", agent_tests.GOOD_ARGS),
                    status="requires_action",
                )
            ],
        )
        agent_env.provider.agent_turn(agent_tests.first_request())
        calls = [*env.calls, *judge_env.calls, *caption_env.calls, *agent_env.calls]
        assert len(calls) == 4
        for call in calls:
            assert_create_kwargs(call)

    def test_every_retried_attempt_carries_it_too(self, tmp_path: Path) -> None:
        script = [
            er_tests.FakeAPIError("UNAVAILABLE", 503),
            er_tests.FakeAPIError("UNAVAILABLE", 503),
            er_tests.make_response(er_tests.POINTS_TEXT),
        ]
        env = er_tests.make_env(tmp_path, script)
        env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert len(env.calls) == 3
        for call in env.calls:
            assert_create_kwargs(call)

    def test_the_exchange_forces_it_even_if_a_builder_omits_or_enables_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real = gr.GeminiRequest.interaction_kwargs

        def omitted(self: gr.GeminiRequest) -> JsonDict:
            kwargs = real(self)
            del kwargs["automatic_continuation"]
            return kwargs

        monkeypatch.setattr(gr.GeminiRequest, "interaction_kwargs", omitted)
        env = er_tests.make_env(tmp_path, [er_tests.make_response(er_tests.POINTS_TEXT)])
        env.provider.reason_json(er_tests.er_request(), ERPointList)
        (call,) = env.calls
        assert call["automatic_continuation"] is False

        def enabled(self: gr.GeminiRequest) -> JsonDict:
            return {**real(self), "automatic_continuation": True}

        monkeypatch.setattr(gr.GeminiRequest, "interaction_kwargs", enabled)
        env2 = er_tests.make_env(
            tmp_path / "2", [er_tests.make_response(er_tests.POINTS_TEXT)], key=er_tests.CANARY
        )
        env2.provider.reason_json(er_tests.er_request(prompt="another"), ERPointList)
        (call2,) = env2.calls
        assert call2["automatic_continuation"] is False

    def test_requires_continuation_is_an_incomplete_outcome_and_is_never_continued(
        self, tmp_path: Path
    ) -> None:
        response = er_tests.make_response(
            '{"items":[{"y":4', status="requires_continuation", thought_tokens=900
        )
        env = er_tests.make_env(tmp_path, [response], repeat_last=True)
        with pytest.raises(GeminiIncompleteError) as info:
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert isinstance(info.value, PaidCallError)
        assert "requires_continuation" in str(info.value)
        assert len(env.calls) == 1  # not retried, not resumed: each hop would be billed again
        assert er_tests.cache_files(env.guard) == []
        (row,) = er_tests.rows_of(env.guard, "usage")
        assert row["input_tokens"] == 300

    def test_requires_action_with_a_call_is_a_normal_agent_turn(self, tmp_path: Path) -> None:
        env = agent_tests.make_env(
            tmp_path,
            [
                agent_tests.response(
                    agent_tests.call_item("run_attempt", agent_tests.GOOD_ARGS),
                    status="requires_action",
                )
            ],
        )
        turn = env.provider.agent_turn(agent_tests.first_request())
        assert turn.is_valid and [c.name for c in turn.tool_calls] == ["run_attempt"]

    def test_requires_action_without_a_call_is_a_paid_failed_attempt(self, tmp_path: Path) -> None:
        env = er_tests.make_env(
            tmp_path, [er_tests.make_response(er_tests.POINTS_TEXT, status="requires_action")]
        )
        with pytest.raises(GeminiPaidTransientError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert len(env.calls) == 1

    def test_the_default_client_options_disable_the_sdk_retry_layer(self) -> None:
        assert gr.sdk_http_options(120.0) == {
            "api_version": "v1beta",
            "timeout": 120_000,
            "retry_options": {"attempts": 1},
        }


# =========================================================================== with the real SDK
def sdk_types() -> Any:
    importlib.import_module("google.genai")
    return importlib.import_module("google.genai._gaos.types.interactions")


def typed_dict_keys(td: Any) -> tuple[frozenset[str], frozenset[str]]:
    """``(all keys, required keys)`` of an SDK ``TypedDict`` parameter type.

    The SDK modules use ``from __future__ import annotations``, which makes
    ``__required_keys__`` unreliable (``NotRequired[...]`` stays a string), so the required keys are
    the ones whose annotation text has no ``NotRequired``.
    """
    annotations: dict[str, Any] = td.__annotations__
    required = frozenset(k for k, a in annotations.items() if "NotRequired" not in str(a))
    return frozenset(annotations), required


def check_keys(value: JsonDict, td: Any, *, where: str, aliases: JsonDict | None = None) -> None:
    allowed, required = typed_dict_keys(td)
    wire = {(aliases or {}).get(k, k) for k in allowed}
    required_wire = {(aliases or {}).get(k, k) for k in required}
    assert set(value) <= wire, f"{where}: keys {sorted(set(value) - wire)} are not in {td.__name__}"
    assert required_wire <= set(value), f"{where}: missing {sorted(required_wire - set(value))}"


def check_content(blocks: Sequence[JsonDict], sdk: Any, *, where: str) -> None:
    by_type = {
        "text": sdk.TextContentParam,
        "image": sdk.ImageContentParam,
        "video": sdk.VideoContentParam,
    }
    for block in blocks:
        check_keys(block, by_type[block["type"]], where=f"{where}.{block['type']}")


def check_step(step: JsonDict, sdk: Any, *, where: str) -> None:
    by_type = {
        "user_input": sdk.UserInputStepParam,
        "thought": sdk.ThoughtStepParam,
        "model_output": sdk.ModelOutputStepParam,
        "function_call": sdk.FunctionCallStepParam,
        "function_result": sdk.FunctionResultStepParam,
    }
    check_keys(step, by_type[step["type"]], where=f"{where}.{step['type']}")
    if step["type"] in {"user_input", "model_output"}:
        check_content(step["content"], sdk, where=where)
    if step["type"] == "function_result":
        check_content(step["result"], sdk, where=where)


def check_body(body: JsonDict, sdk: Any) -> None:
    """A captured request body against the SDK's own parameter types."""
    check_keys(body, sdk.CreateModelInteractionParam, where="body")
    check_keys(body["generation_config"], sdk.GenerationConfigParam, where="generation_config")
    assert "automatic_continuation" not in body  # a create() option, never a body field
    assert "max_output_tokens" not in body
    for index, step in enumerate(body["input"]):
        check_step(step, sdk, where=f"input[{index}]")
    if "response_format" in body:
        # TextResponseFormatParam spells the JSON schema ``schema_``; its wire alias is ``schema``
        check_keys(
            body["response_format"],
            sdk.TextResponseFormatParam,
            where="response_format",
            aliases={"schema_": "schema"},
        )
    for tool in body.get("tools", []):
        td = {"function": sdk.FunctionParam, "code_execution": sdk.CodeExecutionParam}[tool["type"]]
        check_keys(tool, td, where=f"tools.{tool['type']}")


class Wire:
    """An ``httpx.MockTransport`` that records request bodies and replays scripted replies."""

    def __init__(self, replies: Sequence[tuple[int, JsonDict, JsonDict]]) -> None:
        self._replies = list(replies)
        self.bodies: list[JsonDict] = []
        self.urls: list[str] = []

    def __call__(self, request: Any) -> Any:
        httpx = importlib.import_module("httpx")
        self.urls.append(str(request.url))
        self.bodies.append(json.loads(request.content))
        status, body, headers = (
            self._replies[0] if len(self._replies) == 1 else self._replies.pop(0)
        )
        return httpx.Response(status, json=body, headers=headers)


def interaction_json(
    steps: Sequence[JsonDict],
    *,
    status: str = "completed",
    usage: tuple[int, int, int] = (300, 40, 120),
    **extra: Any,
) -> JsonDict:
    total_in, total_out, total_thought = usage
    return {
        "id": "interaction-1",
        "status": status,
        "model": ER_MODEL_ID,
        "steps": list(steps),
        "usage": {
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_thought_tokens": total_thought,
            "total_tokens": total_in + total_out + total_thought,
        },
        **extra,
    }


def text_steps(text: str, signature: str = "c2lnbmF0dXJl") -> list[JsonDict]:
    return [
        {"type": "thought", "signature": signature},
        {"type": "model_output", "content": [{"type": "text", "text": text}]},
    ]


def ok(body: JsonDict) -> tuple[int, JsonDict, JsonDict]:
    return 200, body, {}


def error(status: int, message: str, **headers: str) -> tuple[int, JsonDict, JsonDict]:
    return status, {"error": {"code": status, "message": message, "status": "ERR"}}, headers


class SdkEnv:
    def __init__(
        self, provider: GeminiRobotics, wire: Wire, env: er_tests.Env | agent_tests.Env
    ) -> None:
        self.provider = provider
        self.wire = wire
        self.env = env


def sdk_env(
    tmp_path: Path, replies: Sequence[tuple[int, JsonDict, JsonDict]], *, task: str
) -> SdkEnv:
    """A provider over the REAL SDK client whose transport is the fake ``Wire`` (no network)."""
    genai = importlib.import_module("google.genai")
    httpx = importlib.import_module("httpx")
    wire = Wire(replies)
    http_client = httpx.Client(transport=httpx.MockTransport(wire))
    client = genai.Client(
        api_key="test-key-not-a-secret",
        http_options={**gr.sdk_http_options(30.0), "httpx_client": http_client},
    )
    env: er_tests.Env | agent_tests.Env
    if task == "er_agent":
        env = agent_tests.make_env(tmp_path, [])
        providers = agent_tests.providers_config()
    else:
        env = er_tests.make_env(tmp_path, [], task=task)
        providers = er_tests.providers_config()
    provider = build_gemini_robotics(
        task,
        providers.tasks()[task],
        env.guard,
        env.settings,
        client_factory=lambda: client,  # pyright: ignore[reportUnknownLambdaType]
        sleep=env.sleeps.append,
    )
    return SdkEnv(provider, wire, env)


@pytest.fixture
def sdk() -> Any:
    pytest.importorskip("google.genai")
    pytest.importorskip("httpx")
    return sdk_types()


class TestRealSdkSurface:
    def test_single_shot_request_body_matches_the_sdk_parameter_types(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        reply = ok(interaction_json(text_steps(er_tests.POINTS_TEXT)))
        env = sdk_env(tmp_path, [reply], task="er_bench")
        result = env.provider.reason_json(
            er_tests.er_request(frames=2, system="Be precise."), ERPointList
        )
        assert result.value.model_dump(mode="json")  # the answer was read from ``steps``
        (body,) = env.wire.bodies
        assert env.wire.urls[0].endswith("/interactions")
        check_body(body, sdk)
        assert body["generation_config"] == {"thinking_level": "low", "max_output_tokens": 1024}
        assert body["store"] is False and body["system_instruction"] == "Be precise."
        assert body["response_format"] == {
            "type": "text",
            "mime_type": "application/json",
            "schema": gemini_response_schema(ERPointList),
        }
        (turn,) = body["input"]
        kinds = [(c["type"], c.get("mime_type")) for c in turn["content"]]
        assert kinds == [
            ("text", None),
            ("image", "image/png"),
            ("text", None),
            ("image", "image/png"),
            ("text", None),
        ]
        assert "tools" not in body
        # usage: input 300, output 40 + thought 120
        (row,) = er_tests.rows_of(env.env.guard, "usage")
        assert row["input_tokens"] == 300 and row["output_tokens"] == 160

    def test_video_and_code_execution_bodies_match_the_sdk_parameter_types(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        video = b"\x00\x00\x00\x18ftypmp42" + b"payload" * 10
        reply = ok(interaction_json(text_steps(er_tests.POINTS_TEXT)))
        env = sdk_env(tmp_path, [reply], task="er_bench")
        env.provider.reason_json(
            ERRequest(
                prompt="When is it done?",
                max_output_tokens=2048,
                video=video,
                tools=("code_execution",),
            ),
            ERPointList,
        )
        (body,) = env.wire.bodies
        check_body(body, sdk)
        assert body["tools"] == [{"type": "code_execution"}]
        (turn,) = body["input"]
        assert [c["type"] for c in turn["content"]] == ["video", "text"]
        assert turn["content"][0]["mime_type"] == "video/mp4"

    @pytest.mark.filterwarnings("ignore:Interaction stopped before completion:UserWarning")
    def test_requires_continuation_sends_exactly_one_http_request(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        """The SDK default would send a second (billed) hop with the continuation token."""
        partial = interaction_json(
            text_steps('{"items":[{"y":4'), status="requires_continuation", continuation_token="tok"
        )
        done = interaction_json(text_steps(er_tests.POINTS_TEXT))
        env = sdk_env(tmp_path, [ok(partial), ok(done)], task="er_bench")
        with pytest.raises(GeminiIncompleteError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert len(env.wire.bodies) == 1
        assert "continuation_token" not in env.wire.bodies[0]

    def test_control_the_sdk_default_would_send_a_second_hop(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        """Proves the test above is sensitive: without the flag the SDK resumes (one more hop)."""
        genai = importlib.import_module("google.genai")
        httpx = importlib.import_module("httpx")
        partial = interaction_json(
            text_steps("{"), status="requires_continuation", continuation_token="tok"
        )
        wire = Wire([ok(partial), ok(interaction_json(text_steps(er_tests.POINTS_TEXT)))])
        client = genai.Client(
            api_key="test-key-not-a-secret",
            http_options={"httpx_client": httpx.Client(transport=httpx.MockTransport(wire))},
        )
        client.interactions.create(model=ER_MODEL_ID, input="x", store=False)
        assert len(wire.bodies) == 2

    def test_incomplete_status_and_thought_tokens_are_read_from_the_sdk_models(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        reply = ok(
            interaction_json(text_steps('{"items":['), status="incomplete", usage=(300, 0, 1024))
        )
        env = sdk_env(tmp_path, [reply], task="er_bench")
        with pytest.raises(GeminiIncompleteError) as info:
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert info.value.usage.output_tokens == 1024  # type: ignore[attr-defined]
        assert len(env.wire.bodies) == 1

    def test_agent_turn_bodies_and_function_call_response_match_the_sdk(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        call_step = {
            "type": "function_call",
            "id": "fc-1",
            "name": "run_attempt",
            "arguments": dict(agent_tests.GOOD_ARGS),
        }
        first = interaction_json(
            [
                {"type": "thought", "signature": "c2lnLTE="},
                {"type": "model_output", "content": [{"type": "text", "text": "Trying."}]},
                call_step,
            ],
            status="requires_action",
        )
        second = interaction_json(
            [{"type": "model_output", "content": [{"type": "text", "text": "Done."}]}]
        )
        env = sdk_env(tmp_path, [ok(first), ok(second)], task="er_agent")
        turn = env.provider.agent_turn(agent_tests.first_request())
        assert turn.is_valid and turn.thought_signature == "c2lnLTE="
        (call,) = turn.tool_calls
        assert (call.call_id, call.name) == ("fc-1", "run_attempt")
        assert call.arguments == agent_tests.GOOD_ARGS
        assert turn.served_model_version == ER_MODEL_ID
        # the next request resends the whole history: thought signature, call and result
        env.provider.agent_turn(agent_tests.second_request("c2lnLTE="))
        assert len(env.wire.bodies) == 2
        for body in env.wire.bodies:
            check_body(body, sdk)
            assert "response_format" not in body
            assert body["generation_config"]["max_output_tokens"] == 2048
            assert {t["type"] for t in body["tools"]} == {"function"}
        steps = env.wire.bodies[1]["input"]
        assert [s["type"] for s in steps] == [
            "user_input",
            "thought",
            "model_output",
            "function_call",
            "function_result",
            "user_input",
        ]
        assert steps[1]["signature"] == "c2lnLTE="
        assert steps[3] == {
            "type": "function_call",
            "id": "fc-1",
            "name": "run_attempt",
            "arguments": agent_tests.GOOD_ARGS,
        }
        assert steps[4]["call_id"] == "fc-1" and steps[4]["name"] == "run_attempt"

    def test_the_sdk_models_round_trip_every_step_the_provider_sends(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        """Each sent step re-serialises unchanged through the SDK model (nothing is dropped)."""
        steps = gr.agent_interaction_kwargs(agent_tests.second_request("c2ln"), model=ER_MODEL_ID)[
            "input"
        ]
        models = {
            "user_input": sdk.UserInputStep,
            "thought": sdk.ThoughtStep,
            "model_output": sdk.ModelOutputStep,
            "function_call": sdk.FunctionCallStep,
            "function_result": sdk.FunctionResultStep,
        }
        for step in steps:
            dumped = (
                models[step["type"]]
                .model_validate(step)
                .model_dump(by_alias=True, exclude_none=True)
            )
            assert dumped == step

    def test_http_errors_are_classified_and_the_sdk_does_not_retry_underneath(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        """The SDK default (5 attempts) would multiply the provider's 4 attempts to 20 requests."""
        env = sdk_env(tmp_path, [error(500, "boom")], task="er_bench")
        with pytest.raises(GeminiTransientError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)
        assert len(env.wire.bodies) == gr.MAX_TRANSPORT_ATTEMPTS

        limited = sdk_env(
            tmp_path / "r", [error(429, "quota", **{"Retry-After": "12"})], task="er_bench"
        )
        with pytest.raises(GeminiRateLimitedError):
            limited.provider.reason_json(er_tests.er_request(), ERPointList)
        assert len(limited.wire.bodies) == gr.MAX_TRANSPORT_ATTEMPTS
        assert limited.env.sleeps and all(wait >= 12.0 for wait in limited.env.sleeps)

        for status, expected in ((400, GeminiInvalidRequestError), (404, GeminiModelRetiredError)):
            single = sdk_env(tmp_path / str(status), [error(status, "nope")], task="er_bench")
            with pytest.raises(expected):
                single.provider.reason_json(er_tests.er_request(), ERPointList)
            assert len(single.wire.bodies) == 1

    def test_a_safety_block_in_the_errors_of_the_interaction_is_a_blocked_error(
        self, tmp_path: Path, sdk: Any
    ) -> None:
        reply = ok(
            interaction_json(
                [],
                status="failed",
                usage=(0, 0, 0),
                errors=[{"code": "SAFETY", "message": "blocked"}],
            )
        )
        env = sdk_env(tmp_path, [reply], task="er_bench")
        with pytest.raises(gr.GeminiBlockedError):
            env.provider.reason_json(er_tests.er_request(), ERPointList)

    def test_the_real_client_type_satisfies_the_provider_protocol(self, sdk: Any) -> None:
        genai = importlib.import_module("google.genai")
        client = genai.Client(api_key="test-key-not-a-secret")
        assert isinstance(client, GenAIClient)
        assert callable(client.interactions.create)


def test_the_namespace_helpers_still_cover_the_legacy_outputs_shape() -> None:
    """The recorded fixtures use the older ``outputs`` list; it is still read."""
    response = SimpleNamespace(
        status="completed",
        model="m",
        outputs=[SimpleNamespace(type="text", text="hello")],
        usage=SimpleNamespace(total_input_tokens=1, total_output_tokens=2, total_thought_tokens=3),
    )
    parsed = gr._normalise(response)  # pyright: ignore[reportPrivateUsage]
    assert parsed.text == "hello" and parsed.thought_tokens == 3
