"""``GeminiRobotics.agent_turn`` (P7-E2p, ADR-0023 A-20, A-21, D-6) against a fake client only.

The request and response spellings were verified offline against google-genai 3.6.1 (R-28; see
``test_gemini_sdk_surface.py``); what only the service can confirm is left to the pilot P7-E5a.
Hermetic: no google-genai needed, no network, sleeping is injected.
"""

from __future__ import annotations

import json
import logging
import socket
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.providers._agent_checks import PROVIDER_ERROR_PREFIX
from robosearch.providers.api_guard import ApiGuard, DryRunEstimate
from robosearch.providers.base import (
    BudgetExceededError,
    ERAgentMessage,
    ERAgentReasoner,
    ERAgentRequest,
    ERAgentTurn,
    ERFrame,
    ERToolCall,
    ERToolDeclaration,
    ERToolResult,
    StructuredOutputError,
    Usage,
)
from robosearch.providers.gemini_robotics import (
    GEMINI_PROVIDER,
    GeminiAuthError,
    GeminiBlockedError,
    GeminiDryRunError,
    GeminiIncompleteError,
    GeminiInvalidRequestError,
    GeminiModelRetiredError,
    GeminiPaidTransientError,
    GeminiRateLimitedError,
    GeminiRobotics,
    TokenConfig,
    agent_cache_key_parts,
    agent_interaction_kwargs,
    agent_request_cache_key,
    build_gemini_robotics,
    error_class_of,
    load_token_config,
    run_must_stop,
)
from robosearch.providers.mock_er import agent_response_text
from robosearch.schemas.er import (
    AGENT_TOOL_ARG_MODELS,
    ER_MODEL_ID,
    ERErrorClass,
    gemini_response_schema,
)
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.settings import ProvidersConfig, Settings

pytestmark = pytest.mark.unit

CANARY = "AIzaSyCANARY-never-leak-this-key-0123456789"
PRICE_IN, PRICE_OUT = 1000.0, 3000.0  # USD per Mtok, test numbers only
JsonDict = dict[str, Any]
GOOD_ARGS: JsonDict = {
    "grasp_strength": 0.7,
    "approach_speed_mps": 0.3,
    "lift_speed_mps": 0.2,
    "ik_gain_per_sec": 8.0,
}


@pytest.fixture(autouse=True)
def hermetic(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ROBOSEARCH_ALLOW_API"):
        monkeypatch.delenv(name, raising=False)
    hits: list[object] = []

    def _refuse(self: socket.socket, address: object) -> None:
        hits.append(address)
        raise AssertionError(f"network access attempted: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    yield
    assert hits == []


# --------------------------------------------------------------------------- fakes
class FakeAPIError(Exception):
    def __init__(self, message: str, code: int, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


class FakeInteractions:
    def __init__(self, script: Sequence[object], *, repeat_last: bool) -> None:
        self._script = list(script)
        self._repeat_last = repeat_last
        self.calls: list[JsonDict] = []

    def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if not self._script:
            raise AssertionError("the fake client was called more often than scripted")
        item = self._script[0] if (self._repeat_last and len(self._script) == 1) else None
        if item is None:
            item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, script: Sequence[object], *, repeat_last: bool) -> None:
        self.interactions = FakeInteractions(script, repeat_last=repeat_last)


def call_item(name: str, arguments: object, *, call_id: str | None = "fc-1") -> SimpleNamespace:
    return SimpleNamespace(type="function_call", id=call_id, name=name, arguments=arguments)


def response(
    *items: object,
    signature: str | None = "sig-1",
    status: str = "completed",
    input_tokens: int = 500,
    output_tokens: int = 30,
    thought_tokens: int = 70,
) -> Any:
    steps: list[object] = []
    if signature is not None:
        steps.append(SimpleNamespace(type="thought", signature=signature))
    for item in items:
        if getattr(item, "type", None) == "text":  # the live shape: text lives in a model_output
            steps.append(SimpleNamespace(type="model_output", content=[item]))
        else:
            steps.append(item)
    return SimpleNamespace(
        status=status,
        model="gemini-robotics-er-2-preview-001",
        steps=steps,
        usage=SimpleNamespace(
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_thought_tokens=thought_tokens,
        ),
    )


def providers_config() -> ProvidersConfig:
    mock: JsonDict = {"tier": "mock", "provider": "mock"}
    api: JsonDict = {
        "tier": "api",
        "provider": GEMINI_PROVIDER,
        "model": ER_MODEL_ID,
        "budget_usd": 100.0,
    }
    return ProvidersConfig.model_validate(
        {
            "text_embed": {**mock, "dims": 8},
            "video_embed": {**mock, "dims": 8},
            "ts_embed": {**mock, "dims": 8},
            "captioner": mock,
            "router_llm": mock,
            "judge": mock,
            "er_bench": api,
            "er_agent": api,
        }
    )


@dataclass
class Env:
    settings: Settings
    guard: ApiGuard
    client: FakeClient
    provider: GeminiRobotics
    sleeps: list[float]
    factory_calls: list[int]

    @property
    def calls(self) -> list[JsonDict]:
        return self.client.interactions.calls


def make_env(
    tmp_path: Path,
    script: Sequence[object] = (),
    *,
    dry_run: bool = False,
    task: str = "er_agent",
    repeat_last: bool = False,
    key: str | None = CANARY,
) -> Env:
    values: JsonDict = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "workers": 1,
        "allow_api": True,
        "api_budget_usd": 100.0,
    }
    if key is not None:
        values["GEMINI_API_KEY"] = key
    settings = Settings(**values)
    providers = providers_config()
    tmp_path.mkdir(parents=True, exist_ok=True)
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        json.dumps(
            {
                "models": {
                    f"{GEMINI_PROVIDER}/{ER_MODEL_ID}": {
                        "input_usd_per_mtok": PRICE_IN,
                        "output_usd_per_mtok": PRICE_OUT,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    guard = ApiGuard(settings, providers, prices_path=prices, dry_run=dry_run, min_reserve_usd=0.01)
    client = FakeClient(script, repeat_last=repeat_last)
    sleeps: list[float] = []
    factory_calls: list[int] = []

    def factory() -> FakeClient:
        factory_calls.append(1)
        return client

    provider = build_gemini_robotics(
        task, providers.tasks()[task], guard, settings, client_factory=factory, sleep=sleeps.append
    )
    return Env(settings, guard, client, provider, sleeps, factory_calls)


def usage_rows(guard: ApiGuard) -> list[JsonDict]:
    path = guard.ledger_path
    if not path.is_file():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [r for r in rows if r.get("type", "usage") == "usage"]


def cache_files(guard: ApiGuard) -> list[Path]:
    root = guard.cache.directory
    return sorted(root.rglob("*.json")) if root.exists() else []


# --------------------------------------------------------------------------- request builders
def image(seed: int) -> NDArray[np.uint8]:
    return np.random.default_rng(seed).integers(0, 256, size=(24, 32, 3), dtype=np.uint8)


def frame(label: str, seed: int, t_sec: float = 0.0) -> ERFrame:
    return ERFrame(image=image(seed), t_sec=t_sec, camera="third_person_cam", label=label)


def declarations(*names: str, description_suffix: str = "") -> tuple[ERToolDeclaration, ...]:
    return tuple(
        ERToolDeclaration(
            name=name,
            description=f"Tool {name}.{description_suffix}",
            parameters_schema=gemini_response_schema(AGENT_TOOL_ARG_MODELS[name]),
        )
        for name in names
    )


def first_request(
    *, tools: Sequence[str] = ("run_attempt", "finish"), cap: int = 2048, thinking: Any = "low"
) -> ERAgentRequest:
    return ERAgentRequest(
        system_instruction="You control a robot in simulation.",
        messages=(ERAgentMessage(role="user", text="Pick the box.", frames=(frame("I0", 1),)),),
        tools=declarations(*tools),
        max_output_tokens=cap,
        thinking_level=thinking,
    )


def second_request(signature: str | None, *, observation_seed: int = 2) -> ERAgentRequest:
    first = first_request()
    call = ERToolCall(call_id="fc-1", name="run_attempt", arguments=dict(GOOD_ARGS))
    return ERAgentRequest(
        system_instruction=first.system_instruction,
        messages=(
            *first.messages,
            ERAgentMessage(
                role="model", text="Trying.", tool_calls=(call,), thought_signature=signature
            ),
            ERAgentMessage(
                role="tool",
                tool_results=(
                    ERToolResult(call_id="fc-1", name="run_attempt", text="Attempt 0 done."),
                ),
                text="Frames of attempt 0.",
                frames=(frame("A0F0", observation_seed, 0.0),),
            ),
        ),
        tools=first.tools,
        max_output_tokens=first.max_output_tokens,
    )


# --------------------------------------------------------------------------- request kwargs
class TestRequestKwargs:
    def test_store_false_caps_thinking_and_function_declarations(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response(call_item("run_attempt", GOOD_ARGS))])
        env.provider.agent_turn(first_request(cap=1536, thinking="medium"))
        (kwargs,) = env.calls
        assert kwargs["store"] is False
        assert "max_output_tokens" not in kwargs
        assert kwargs["generation_config"] == {
            "thinking_level": "medium",
            "max_output_tokens": 1536,
        }
        assert kwargs["automatic_continuation"] is False
        assert kwargs["model"] == ER_MODEL_ID
        assert kwargs["system_instruction"] == "You control a robot in simulation."
        assert [(t["type"], t["name"]) for t in kwargs["tools"]] == [
            ("function", "run_attempt"),
            ("function", "finish"),
        ]
        run_attempt = kwargs["tools"][0]
        assert run_attempt["parameters"] == gemini_response_schema(
            AGENT_TOOL_ARG_MODELS["run_attempt"]
        )
        # no structured output mixed with function calling, no grounding, no code execution
        assert "response_format" not in kwargs
        assert "google_search" not in json.dumps(kwargs["tools"]).lower()
        assert {t["type"] for t in kwargs["tools"]} == {"function"}

    def test_the_first_message_is_a_user_step_with_labelled_frames(self, tmp_path: Path) -> None:
        kwargs = agent_interaction_kwargs(first_request(), model=ER_MODEL_ID)
        (step,) = kwargs["input"]
        assert step["type"] == "user_input"
        kinds = [part["type"] for part in step["content"]]
        assert kinds == ["text", "image", "text"]
        assert step["content"][0]["text"] == "I0 t=0.000s"
        assert step["content"][2]["text"] == "Pick the box."

    def test_history_is_resent_whole_with_the_signature_unchanged(self, tmp_path: Path) -> None:
        opaque = "c2lnLTEvKz0="  # base64-looking, with characters that must not be touched
        env = make_env(tmp_path, [response(call_item("finish", {"attempt_index": 0}))])
        env.provider.agent_turn(second_request(opaque))
        (kwargs,) = env.calls
        types = [step["type"] for step in kwargs["input"]]
        assert types == [
            "user_input",
            "thought",
            "model_output",
            "function_call",
            "function_result",
            "user_input",
        ]
        thought = kwargs["input"][1]
        assert thought == {"type": "thought", "signature": opaque}  # byte for byte
        assert kwargs["input"][3]["id"] == "fc-1" and kwargs["input"][3]["name"] == "run_attempt"
        assert kwargs["input"][3]["arguments"] == GOOD_ARGS
        assert kwargs["input"][4]["call_id"] == "fc-1"
        observation = kwargs["input"][5]["content"]
        assert [p["type"] for p in observation] == ["text", "image", "text"]
        assert observation[0]["text"] == "A0F0 t=0.000s"

    def test_no_signature_step_when_the_previous_turn_had_none(self) -> None:
        kwargs = agent_interaction_kwargs(second_request(None), model=ER_MODEL_ID)
        assert "thought" not in [s["type"] for s in kwargs["input"]]

    def test_an_error_result_is_marked(self) -> None:
        first = first_request()
        call = ERToolCall(call_id="x1", name="run_attempt", arguments={})
        request = ERAgentRequest(
            system_instruction=first.system_instruction,
            messages=(
                *first.messages,
                ERAgentMessage(role="model", tool_calls=(call,)),
                ERAgentMessage(
                    role="tool",
                    tool_results=(
                        ERToolResult(call_id="x1", name="run_attempt", text="bad", is_error=True),
                    ),
                ),
            ),
            tools=first.tools,
            max_output_tokens=first.max_output_tokens,
        )
        steps = agent_interaction_kwargs(request, model=ER_MODEL_ID)["input"]
        assert steps[-1]["is_error"] is True


# --------------------------------------------------------------------------- parsing
class TestTurnParsing:
    def test_a_valid_call_is_parsed_and_the_signature_kept(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path,
            [response(call_item("run_attempt", GOOD_ARGS, call_id="abc"), signature="sg=")],
        )
        turn = env.provider.agent_turn(first_request())
        assert turn.invalid_reason is None and turn.is_valid
        assert turn.tool_calls == (
            ERToolCall(call_id="abc", name="run_attempt", arguments=GOOD_ARGS),
        )
        assert turn.thought_signature == "sg="
        assert turn.served_model_version == "gemini-robotics-er-2-preview-001"
        assert turn.response_text == agent_response_text("", turn.tool_calls)
        assert turn.request_sha256 == env.provider.agent_cache_key(first_request())
        assert turn.usage is not None and not turn.usage.cached
        assert turn.usage.input_tokens == 500 and turn.usage.output_tokens == 100

    def test_text_and_call_and_a_json_string_argument(self, tmp_path: Path) -> None:
        text_item = SimpleNamespace(type="text", text="  I will try. ")
        env = make_env(
            tmp_path,
            [response(text_item, call_item("run_attempt", json.dumps(GOOD_ARGS)))],
        )
        turn = env.provider.agent_turn(first_request())
        assert turn.text == "I will try."
        assert turn.tool_calls[0].arguments == GOOD_ARGS and turn.invalid_reason is None
        assert turn.response_text.startswith("I will try.\n[call run_attempt] {")

    def test_signature_falls_back_to_the_call_item(self, tmp_path: Path) -> None:
        item = call_item("finish", {"attempt_index": None})
        item.signature = "from-call"
        env = make_env(tmp_path, [response(item, signature=None)])
        assert env.provider.agent_turn(first_request()).thought_signature == "from-call"

    def test_model_output_content_and_the_legacy_outputs_spelling_are_read(
        self, tmp_path: Path
    ) -> None:
        step_text = SimpleNamespace(
            type="model_output", content=[SimpleNamespace(type="text", text="Done.")]
        )
        raw = response(step_text, call_item("finish", {"attempt_index": None}))
        turn = make_env(tmp_path / "steps", [raw]).provider.agent_turn(first_request())
        assert turn.text == "Done." and turn.tool_calls[0].name == "finish"
        raw.outputs, raw.steps = raw.steps, None  # the pre-live spelling is still read
        env = make_env(tmp_path, [raw])
        turn = env.provider.agent_turn(first_request())
        assert turn.text == "Done." and turn.tool_calls[0].name == "finish"

    def test_missing_call_id_and_duplicates_get_deterministic_unique_ids(
        self, tmp_path: Path
    ) -> None:
        raw = response(
            call_item("run_attempt", GOOD_ARGS, call_id=None),
            call_item("finish", {"attempt_index": None}, call_id=None),
        )
        env = make_env(tmp_path, [raw])
        turn = env.provider.agent_turn(first_request())
        assert [c.call_id for c in turn.tool_calls] == ["call_0_0", "call_0_1"]
        # an id the history already used is replaced, so the next request stays valid
        env2 = make_env(
            tmp_path / "b", [response(call_item("finish", {"attempt_index": 0}, call_id="fc-1"))]
        )
        later = env2.provider.agent_turn(second_request("s"))
        assert later.tool_calls[0].call_id == "call_1_0"

    def test_an_invalid_call_is_a_returned_turn_cached_and_billed_once(
        self, tmp_path: Path
    ) -> None:
        bad = {**GOOD_ARGS, "grasp_strength": 7.5}
        env = make_env(tmp_path, [response(call_item("run_attempt", bad))])
        turn = env.provider.agent_turn(first_request())  # does not raise
        assert turn.invalid_reason is not None
        assert "run_attempt" in turn.invalid_reason and "grasp_strength" in turn.invalid_reason
        assert turn.tool_calls[0].arguments == bad  # the raw call is kept for the record
        assert len(usage_rows(env.guard)) == 1 and len(cache_files(env.guard)) == 1
        again = env.provider.agent_turn(first_request())  # the failed turn is a cache hit
        assert again.invalid_reason == turn.invalid_reason
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1

    @pytest.mark.parametrize(
        ("item", "fragment"),
        [
            (call_item("search_past_cases", {}), "unknown tool"),  # not declared in this request
            (call_item("made_up", {}), "unknown tool"),
            (call_item("run_attempt", {"grasp_strength": 0.5}), "ik_gain_per_sec"),
            (call_item("run_attempt", {**GOOD_ARGS, "extra": 1}), "extra"),
            (call_item("run_attempt", [1, 2]), "not a JSON object"),
            (call_item("run_attempt", "{not json"), "not valid JSON"),
            (call_item("run_attempt", {**GOOD_ARGS, "grasp_strength": float("nan")}), "finite"),
            (SimpleNamespace(type="text", text="I refuse to call tools."), "no tool call"),
        ],
        ids=["undeclared", "unknown", "missing", "extra", "list", "bad-json", "nan", "no-call"],
    )
    def test_every_kind_of_bad_call_is_a_failed_turn_not_an_exception(
        self, tmp_path: Path, item: object, fragment: str
    ) -> None:
        env = make_env(tmp_path, [response(item)])
        turn = env.provider.agent_turn(first_request())
        assert turn.invalid_reason is not None and fragment in turn.invalid_reason
        assert not turn.is_valid
        assert error_class_of(RuntimeError()) is None  # nothing here stops or kills the run

    def test_a_completed_turn_with_nothing_is_an_invalid_turn(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response()])
        turn = env.provider.agent_turn(first_request())
        assert turn.tool_calls == () and turn.invalid_reason == "the model made no tool call"

    def test_extra_calls_are_returned_for_the_loop_to_answer(self, tmp_path: Path) -> None:
        raw = response(
            call_item("run_attempt", GOOD_ARGS, call_id="a"),
            call_item("finish", {"attempt_index": 0}, call_id="b"),
        )
        turn = make_env(tmp_path, [raw]).provider.agent_turn(first_request())
        assert [c.call_id for c in turn.tool_calls] == ["a", "b"] and turn.invalid_reason is None


# --------------------------------------------------------------------------- cache and cost
class TestCache:
    def test_a_cache_hit_costs_nothing_and_skips_the_client(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response(call_item("run_attempt", GOOD_ARGS))])
        first = env.provider.agent_turn(first_request())
        assert env.factory_calls == [1] and len(usage_rows(env.guard)) == 1
        spent = env.guard.spent_usd("er_agent")
        assert spent > 0
        again = env.provider.agent_turn(first_request())
        assert again.usage is not None and again.usage.cached and again.usage.cost_usd == 0.0
        assert again.usage.calls == 0
        assert again.tool_calls == first.tool_calls
        assert again.thought_signature == first.thought_signature
        assert again.request_sha256 == first.request_sha256
        assert again.response_text == first.response_text
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1
        assert env.guard.spent_usd("er_agent") == spent

    def test_the_key_covers_history_tools_signature_frames_and_options(self) -> None:
        base = agent_request_cache_key(second_request("s"), model=ER_MODEL_ID)
        assert agent_request_cache_key(second_request("s"), model=ER_MODEL_ID) == base
        assert agent_request_cache_key(second_request("t"), model=ER_MODEL_ID) != base
        assert agent_request_cache_key(second_request(None), model=ER_MODEL_ID) != base
        assert (
            agent_request_cache_key(second_request("s", observation_seed=9), model=ER_MODEL_ID)
            != base
        )
        assert agent_request_cache_key(second_request("s"), model="other-model") != base
        a, b = first_request(), first_request(tools=("run_attempt", "finish", "outcome_stats"))
        assert agent_request_cache_key(a, model=ER_MODEL_ID) != agent_request_cache_key(
            b, model=ER_MODEL_ID
        )
        described = ERAgentRequest(
            system_instruction=a.system_instruction,
            messages=a.messages,
            tools=declarations("run_attempt", "finish", description_suffix=" Changed."),
            max_output_tokens=a.max_output_tokens,
        )
        assert agent_request_cache_key(described, model=ER_MODEL_ID) != agent_request_cache_key(
            a, model=ER_MODEL_ID
        )
        for other in (first_request(cap=4096), first_request(thinking="high")):
            assert agent_request_cache_key(other, model=ER_MODEL_ID) != agent_request_cache_key(
                a, model=ER_MODEL_ID
            )

    def test_key_parts_hold_the_images_in_send_order_and_store_false(self) -> None:
        parts = agent_cache_key_parts(second_request("s"), model=ER_MODEL_ID)
        request = second_request("s")
        expected = tuple(f.image_sha256 for m in request.messages for f in m.frames)
        assert parts.image_sha256s == expected and len(expected) == 2
        assert parts.params is not None
        assert parts.params["store"] is False and parts.params["kind"] == "agent_turn"
        assert parts.params["max_output_tokens"] == 2048

    def test_the_agent_key_is_not_a_single_shot_key_and_has_no_secret(self, tmp_path: Path) -> None:
        a = make_env(tmp_path / "a", [], key="key-one").provider
        b = make_env(tmp_path / "b", [], key="key-two").provider
        assert a.agent_cache_key(first_request()) == b.agent_cache_key(first_request())


# --------------------------------------------------------------------------- errors
def assert_failed_turn(turn: ERAgentTurn, error_class: ERErrorClass) -> None:
    """A returned provider failure: no text, no calls, the exact ``provider_error: <class>``."""
    assert turn.invalid_reason == f"provider_error: {error_class.value}"
    assert turn.invalid_reason == f"{PROVIDER_ERROR_PREFIX}{error_class.value}"
    assert not turn.is_valid
    assert turn.text == "" and turn.tool_calls == () and turn.response_text == ""
    assert turn.thought_signature is None


class TestErrors:
    def test_400_is_invalid_request_and_the_run_continues(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [FakeAPIError("tool schema rejected", 400)])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.invalid_request)
        assert not run_must_stop(GeminiInvalidRequestError("x"))
        assert usage_rows(env.guard) == [] and cache_files(env.guard) == []

    @pytest.mark.parametrize("code", [401, 403])
    def test_auth_stops_the_run(self, tmp_path: Path, code: int) -> None:
        env = make_env(tmp_path, [FakeAPIError("denied", code)])
        with pytest.raises(GeminiAuthError, match="restrict the API key") as info:
            env.provider.agent_turn(first_request())
        assert run_must_stop(info.value) and usage_rows(env.guard) == []

    def test_404_is_a_retired_model_and_stops_the_run(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [FakeAPIError("not found", 404)])
        with pytest.raises(GeminiModelRetiredError, match="ER rule applies") as info:
            env.provider.agent_turn(first_request())
        assert run_must_stop(info.value)

    def test_429_is_retried_with_backoff_then_a_failed_item(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path, [FakeAPIError("slow down", 429, retry_after=30.0)], repeat_last=True
        )
        turn = env.provider.agent_turn(first_request())
        assert len(env.calls) == 4 and len(env.sleeps) == 3  # at most 4 attempts, one wait between
        assert env.sleeps[0] >= 30.0 and env.sleeps[1] >= 30.0
        assert_failed_turn(turn, ERErrorClass.rate_limited)
        assert not run_must_stop(GeminiRateLimitedError("x"))
        assert usage_rows(env.guard) == []  # nothing charged for failed attempts

    def test_5xx_is_retried_then_succeeds_without_a_double_charge(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path,
            [FakeAPIError("overloaded", 503), response(call_item("run_attempt", GOOD_ARGS))],
        )
        turn = env.provider.agent_turn(first_request())
        assert turn.invalid_reason is None
        assert len(env.calls) == 2 and len(env.sleeps) == 1 and 2.0 <= env.sleeps[0] <= 2.5
        assert len(usage_rows(env.guard)) == 1

    def test_5xx_after_the_last_attempt_is_transient(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [FakeAPIError("boom", 500)], repeat_last=True)
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.transient)
        assert len(env.calls) == 4 and cache_files(env.guard) == []

    def test_a_network_timeout_is_transient(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [TimeoutError("timed out")], repeat_last=True)
        assert_failed_turn(env.provider.agent_turn(first_request()), ERErrorClass.transient)

    def test_incomplete_is_a_cached_failed_turn_not_retried_not_repaid(
        self, tmp_path: Path
    ) -> None:
        env = make_env(tmp_path, [response(status="incomplete", signature=None)])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.incomplete)
        assert not run_must_stop(GeminiIncompleteError("x", usage=Usage(calls=1)))
        assert len(env.calls) == 1 and len(cache_files(env.guard)) == 1
        (row,) = usage_rows(env.guard)
        # the turn carries the usage that was paid (input 500, output 30 + thought 70)
        assert turn.usage is not None
        assert (turn.usage.input_tokens, turn.usage.output_tokens) == (500, 100)
        assert (row["input_tokens"], row["output_tokens"]) == (500, 100)
        assert row["cost_usd"] > 0
        # a resume with the same history: served from the cache at $0, the client is not called
        again = env.provider.agent_turn(first_request())
        assert_failed_turn(again, ERErrorClass.incomplete)
        assert again.usage is not None and again.usage.cached and again.usage.cost_usd == 0.0
        assert again.request_sha256 == turn.request_sha256
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1

    def test_a_safety_block_is_a_failed_item(self, tmp_path: Path) -> None:
        blocked = SimpleNamespace(
            status="completed", outputs=[], usage=None, block_reason="SAFETY", model=None
        )
        env = make_env(tmp_path, [blocked])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.blocked)
        assert not run_must_stop(GeminiBlockedError("x"))
        assert usage_rows(env.guard) == [] and cache_files(env.guard) == []

    def test_an_incomplete_with_no_reported_usage_is_charged_the_estimate_and_returned(
        self, tmp_path: Path
    ) -> None:
        env = make_env(
            tmp_path,
            [
                response(
                    status="incomplete",
                    signature=None,
                    input_tokens=0,
                    output_tokens=0,
                    thought_tokens=0,
                )
            ],
        )
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.incomplete)
        (row,) = usage_rows(env.guard)  # the guard booked the reserved estimate, not free
        assert row["cost_usd"] > 0 and cache_files(env.guard) == []

    def test_a_billed_safety_block_is_a_cached_failed_turn(self, tmp_path: Path) -> None:
        blocked = response(signature=None)
        blocked.block_reason = "SAFETY"
        blocked.outputs = []
        env = make_env(tmp_path, [blocked])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.blocked)
        assert len(usage_rows(env.guard)) == 1 and len(cache_files(env.guard)) == 1
        again = env.provider.agent_turn(first_request())
        assert_failed_turn(again, ERErrorClass.blocked)
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1

    def test_a_billed_failed_interaction_is_recorded_but_not_retried(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response(status="failed", signature=None)])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.transient)
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1
        assert not run_must_stop(GeminiPaidTransientError("x", usage=Usage(calls=1)))
        again = env.provider.agent_turn(first_request())  # cached: a resume does not pay again
        assert_failed_turn(again, ERErrorClass.transient)
        assert len(env.calls) == 1 and len(usage_rows(env.guard)) == 1

    def test_an_invalid_output_class_is_a_failed_turn_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = make_env(tmp_path, [])

        def invalid(*args: object, **kwargs: object) -> object:
            raise StructuredOutputError("not json", attempts=1)

        monkeypatch.setattr(env.provider, "_call_agent_once", invalid)
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.invalid_output)
        assert env.calls == []

    def test_a_cached_failed_turn_is_malformed_free_and_class_checked(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response(status="incomplete", signature=None)])
        env.provider.agent_turn(first_request())
        (path,) = cache_files(env.guard)
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["provider_error"] == "incomplete" and payload["calls"] == []
        payload["provider_error"] = "no_such_class"  # a corrupt entry is a miss: paid again
        path.write_text(json.dumps(payload), encoding="utf-8")
        env2 = make_env(tmp_path / "fresh", [response(call_item("run_attempt", GOOD_ARGS))])
        assert env2.provider.agent_turn(first_request()).invalid_reason is None

    def test_a_failed_turn_does_not_poison_a_later_call_with_another_history(
        self, tmp_path: Path
    ) -> None:
        env = make_env(
            tmp_path,
            [response(status="incomplete", signature=None), response(call_item("finish", {}))],
        )
        assert env.provider.agent_turn(first_request()).invalid_reason == (
            f"{PROVIDER_ERROR_PREFIX}incomplete"
        )
        later = env.provider.agent_turn(second_request("s"))
        assert later.invalid_reason is None or PROVIDER_ERROR_PREFIX not in later.invalid_reason
        assert len(env.calls) == 2

    def test_run_stopping_failures_still_raise(self, tmp_path: Path) -> None:
        for error in (FakeAPIError("denied", 401), FakeAPIError("gone", 404), RuntimeError("x")):
            env = make_env(tmp_path / type(error).__name__ / str(id(error)), [error])
            with pytest.raises(Exception) as info:
                env.provider.agent_turn(first_request())
            assert run_must_stop(info.value)

    def test_an_unwritable_ledger_still_raises_and_the_failure_is_not_a_turn(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = make_env(tmp_path, [response(status="incomplete", signature=None)])

        def refuse(*args: object, **kwargs: object) -> None:
            raise OSError("read-only file system")

        monkeypatch.setattr("robosearch.providers.api_guard._append", refuse)
        with pytest.raises(ProviderUnavailableError):
            env.provider.agent_turn(first_request())

    def test_an_exceeded_budget_still_raises(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [response(call_item("finish", {}))])
        env.guard.record(
            Usage(calls=1, cost_usd=99.9999),
            task="er_agent",
            provider=GEMINI_PROVIDER,
            model=ER_MODEL_ID,
        )
        with pytest.raises(BudgetExceededError):
            env.provider.agent_turn(first_request())
        assert env.calls == []

    def test_an_error_leaves_no_key_in_text_logs_ledger_or_cache(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        error = FakeAPIError(f"bad request ?key={CANARY} (x-goog-api-key: {CANARY})", 400)
        env = make_env(tmp_path, [error])
        turn = env.provider.agent_turn(first_request())
        assert_failed_turn(turn, ERErrorClass.invalid_request)
        blobs = [repr(turn), caplog.text, json.dumps(env.calls, default=str)]
        if env.guard.ledger_path.is_file():
            blobs.append(env.guard.ledger_path.read_text(encoding="utf-8"))
        assert all(CANARY not in blob for blob in blobs)

    def test_a_success_leaves_no_key_anywhere(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        env = make_env(tmp_path, [response(call_item("run_attempt", GOOD_ARGS))])
        turn = env.provider.agent_turn(first_request())
        blobs = [caplog.text, json.dumps(env.calls, default=str), turn.response_text]
        blobs.append(env.guard.ledger_path.read_text(encoding="utf-8"))
        blobs.extend(p.read_text(encoding="utf-8") for p in cache_files(env.guard))
        assert all(CANARY not in blob for blob in blobs)


# --------------------------------------------------------------------------- modes
class TestModes:
    def test_dry_run_reports_an_estimate_and_sends_nothing(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [], dry_run=True)
        estimate = env.provider.estimate_agent_turn(second_request("s"))
        assert isinstance(estimate, DryRunEstimate)
        assert estimate.calls == 1 and estimate.estimated_cost_usd > 0 and not estimate.cached
        assert estimate.estimated_output_tokens == 2048
        assert estimate.estimated_input_tokens > 0
        with pytest.raises(GeminiDryRunError) as info:
            env.provider.agent_turn(second_request("s"))
        assert info.value.estimate.calls == 1
        assert env.calls == [] and env.factory_calls == []
        assert usage_rows(env.guard) == []

    def test_a_live_guard_refuses_the_estimate_helper(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        with pytest.raises(ValueError, match="dry_run=True"):
            env.provider.estimate_agent_turn(first_request())

    def test_only_the_er_agent_task_serves_agent_turns(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [], task="er_bench")
        with pytest.raises(ValueError, match="er_agent"):
            env.provider.agent_turn(first_request())
        assert env.calls == []

    def test_the_provider_is_an_agent_reasoner(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        assert isinstance(env.provider, ERAgentReasoner)
        assert env.provider.info.task == "er_agent"

    def test_a_missing_key_is_a_provider_unavailable_error_before_any_request(
        self, tmp_path: Path
    ) -> None:
        env = make_env(tmp_path, [], key=None)
        keyless = GeminiRobotics(
            task="er_agent",
            model=ER_MODEL_ID,
            guard=env.guard,
            settings=env.settings,
            sleep=env.sleeps.append,
        )  # the default (lazy, real) client factory: it needs the key, not the SDK, first
        with pytest.raises(ProviderUnavailableError, match="GEMINI_API_KEY is not set"):
            keyless.agent_turn(first_request())
        assert usage_rows(env.guard) == [] and run_must_stop(ProviderUnavailableError("x"))


# --------------------------------------------------------------------------- token estimates
class TestTokenEstimates:
    def test_the_agent_estimate_grows_with_frames_tools_and_turns(self) -> None:
        config = TokenConfig()
        one = config.estimate_agent_input_tokens(first_request())
        more_tools = config.estimate_agent_input_tokens(
            first_request(tools=("run_attempt", "finish", "outcome_stats"))
        )
        later = config.estimate_agent_input_tokens(second_request("s"))
        assert more_tools - one == pytest.approx(config.agent_tool_declaration_tokens * 1.1, abs=2)
        assert later > one + config.agent_history_growth_tokens_per_turn
        # a frame of 24 x 32 is one small image: 1075 tokens (measured) before the safety factor
        assert later - one >= config.small_tokens

    def test_the_yaml_section_is_read_and_the_defaults_are_the_estimates(self) -> None:
        loaded = load_token_config()
        assert loaded.agent_tool_declaration_tokens == TokenConfig().agent_tool_declaration_tokens
        assert loaded.caption_input_tokens > 0 and loaded.plan_trajectory_output_tokens > 0

    def test_the_yaml_section_overrides(self, tmp_path: Path) -> None:
        path = tmp_path / "tokens.yaml"
        path.write_text(
            "er_agent:\n  tool_declaration_tokens: 111\n  history_growth_tokens_per_turn: 222\n"
            "  caption_input_tokens: 333\n  plan_point_output_tokens: 44\n",
            encoding="utf-8",
        )
        loaded = load_token_config(path)
        assert (
            loaded.agent_tool_declaration_tokens,
            loaded.agent_history_growth_tokens_per_turn,
            loaded.caption_input_tokens,
            loaded.plan_point_output_tokens,
        ) == (111, 222, 333, 44)
        bad = tmp_path / "bad.yaml"
        bad.write_text("er_agent:\n  tool_declaration_tokens: 0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="positive"):
            load_token_config(bad)

    def test_a_custom_estimator_without_the_agent_method_falls_back(self, tmp_path: Path) -> None:
        class OnlySingleShot:
            def estimate_input_tokens(self, request: object) -> int:
                return 1

        env = make_env(tmp_path, [], dry_run=True)
        provider = GeminiRobotics(
            task="er_agent",
            model=ER_MODEL_ID,
            guard=env.guard,
            settings=env.settings,
            client_factory=lambda: env.client,
            estimator=OnlySingleShot(),
            sleep=env.sleeps.append,
        )
        assert provider.estimate_agent_turn(first_request()).estimated_input_tokens > 1
