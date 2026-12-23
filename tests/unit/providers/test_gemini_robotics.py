"""Unit tests of the guarded Gemini Robotics ER 2 provider (ADR-0023 D-1, D-5, D-6, D-8).

Hermetic: a fake Interactions client replaces ``google-genai`` (installed or not, never
imported), the guard runs against tmp dirs, sleeping is injected and any socket connect fails the
test (invariant 13). Every error row of the D-6 taxonomy has a test.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import logging
import socket
import subprocess
import sys
import traceback
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers import gemini_robotics as gr
from robosearch.providers.api_guard import ApiGuard, DryRunEstimate, PaidCallError
from robosearch.providers.base import (
    CaptionRequest,
    ERFrame,
    ERRequest,
    JudgeRequest,
    PhysicsFacts,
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
    GeminiRateLimitedError,
    GeminiRobotics,
    GeminiTransientError,
    TokenConfig,
    build_gemini_robotics,
    build_request,
    error_class_of,
    load_token_config,
    request_cache_key,
    run_must_stop,
)
from robosearch.schemas.er import (
    ER_ANSWER_MODELS,
    ER_MODEL_ID,
    ERBoxList,
    ERErrorClass,
    ERJudgeAnswer,
    ERPointList,
    ERTemporalAnswer,
    gemini_response_schema,
)
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.settings import ProvidersConfig, Settings, Tier

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "er"
CANARY = "AIzaSyCANARY-never-leak-this-key-0123456789"
PRICE_IN, PRICE_OUT = 1000.0, 3000.0  # USD per Mtok, test numbers only
JsonDict = dict[str, Any]

POINTS_TEXT = '{"items":[{"y":412,"x":388,"label":"cylinder"}]}'


# --------------------------------------------------------------------------- hermetic plumbing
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


def fixture_json() -> JsonDict:
    return json.loads((FIXTURES / "gemini" / "interactions.json").read_text(encoding="utf-8"))


def to_ns(value: Any) -> Any:
    if isinstance(value, dict):
        # ``arguments`` of a function_call step is a plain dict in the SDK model: keep it one
        return SimpleNamespace(  # pyright: ignore[reportUnknownVariableType]
            **{k: (v if k == "arguments" else to_ns(v)) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        )
    if isinstance(value, list):
        return [to_ns(v) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


def recorded_response(case: str) -> Any:
    return to_ns(fixture_json()["responses"][case])


def make_response(
    text: str,
    *,
    status: str = "completed",
    input_tokens: int = 300,
    output_tokens: int = 40,
    thought_tokens: int = 120,
    model_version: str | None = "gemini-robotics-er-2-preview-001",
) -> Any:
    return SimpleNamespace(
        status=status,
        model=model_version,
        steps=[
            SimpleNamespace(type="thought", signature="c2ln"),
            SimpleNamespace(type="model_output", content=[SimpleNamespace(type="text", text=text)]),
        ],
        usage=SimpleNamespace(
            total_input_tokens=input_tokens,
            total_output_tokens=output_tokens,
            total_thought_tokens=thought_tokens,
            total_tokens=input_tokens + output_tokens + thought_tokens,
        ),
    )


class FakeAPIError(Exception):
    """Duck-typed stand-in of ``google.genai.errors.APIError`` (``code``, optional retry_after)."""

    def __init__(self, message: str, code: int, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retry_after = retry_after


def recorded_error(case: str, *, extra: str = "") -> FakeAPIError:
    row: JsonDict = fixture_json()["errors"][case]
    return FakeAPIError(row["message"] + extra, row["code"], row.get("retry_after"))


class FakeInteractions:
    """``client.interactions``: replays a script (responses or exceptions), records every call."""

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
        self.closed = False

    def close(self) -> None:
        self.closed = True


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
            "er_judge": api,
            "er_annotate": api,
            "media_query": api,
        }
    )


def write_prices(tmp_path: Path) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "prices.yaml"
    path.write_text(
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
    return path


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
    allow: bool = True,
    dry_run: bool = False,
    task: str = "er_bench",
    repeat_last: bool = False,
    key: str | None = CANARY,
) -> Env:
    values: JsonDict = {
        "_env_file": None,
        "data_dir": tmp_path / "data",
        "workers": 1,
        "allow_api": allow,
        "api_budget_usd": 100.0,
    }
    if key is not None:
        values["GEMINI_API_KEY"] = key
    settings = Settings(**values)
    providers = providers_config()
    guard = ApiGuard(
        settings,
        providers,
        prices_path=write_prices(tmp_path),
        dry_run=dry_run,
        min_reserve_usd=0.01,
    )
    client = FakeClient(script, repeat_last=repeat_last)
    sleeps: list[float] = []
    factory_calls: list[int] = []

    def factory() -> FakeClient:
        factory_calls.append(1)
        return client

    cfg = providers.tasks()[task]
    provider = build_gemini_robotics(
        task, cfg, guard, settings, client_factory=factory, sleep=sleeps.append
    )
    return Env(settings, guard, client, provider, sleeps, factory_calls)


def ledger_rows(guard: ApiGuard) -> list[JsonDict]:
    path = guard.ledger_path
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def rows_of(guard: ApiGuard, kind: str) -> list[JsonDict]:
    return [r for r in ledger_rows(guard) if r.get("type", "usage") == kind]


def cache_files(guard: ApiGuard) -> list[Path]:
    root = guard.cache.directory
    return sorted(root.rglob("*.json")) if root.exists() else []


# --------------------------------------------------------------------------- request builders
def tiny_image(seed: int, shape: tuple[int, int] = (24, 32)) -> NDArray[np.uint8]:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(shape[0], shape[1], 3), dtype=np.uint8)


def er_frames(
    count: int, *, label_fmt: str = "F{:02d}", shape: tuple[int, int] = (24, 32)
) -> tuple[ERFrame, ...]:
    return tuple(
        ERFrame(
            image=tiny_image(i, shape),
            t_sec=0.5 * i,
            camera="third_person_cam",
            label=label_fmt.format(i),
        )
        for i in range(count)
    )


def er_request(
    *,
    frames: int = 1,
    prompt: str = "Point to the cylinder.",
    cap: int = 1024,
    thinking: Any = "low",
    tools: tuple[str, ...] = (),
    system: str | None = None,
    repeat: int = 1,
) -> ERRequest:
    return ERRequest(
        prompt=prompt,
        max_output_tokens=cap,
        frames=er_frames(frames),
        system_instruction=system,
        thinking_level=thinking,
        tools=tools,
        repeat=repeat,
    )


def key_of(request: ERRequest, schema: type[BaseModel] = ERPointList) -> str:
    return request_cache_key(build_request(request, schema, model=ER_MODEL_ID))


def assert_request_invariants(call: JsonDict) -> None:
    """store=False, explicit thinking level and output cap, JSON schema format, no search tool."""
    assert call["store"] is False
    assert call["generation_config"]["thinking_level"] in {"minimal", "low", "medium", "high"}
    assert "max_output_tokens" not in call  # R-28: it is a generation_config field
    cap = call["generation_config"]["max_output_tokens"]
    assert isinstance(cap, int) and cap > 0
    assert call["automatic_continuation"] is False  # a continuation hop would be billed again
    fmt = call["response_format"]
    assert fmt["type"] == "text" and fmt["mime_type"] == "application/json"
    assert isinstance(fmt["schema"], dict)
    assert "google_search" not in json.dumps(call.get("tools", [])).lower()
    assert call["model"] == ER_MODEL_ID


# =========================================================================== request and key
class TestRequestAndKey:
    def test_interaction_kwargs_shape(self) -> None:
        req = er_request(frames=2, system="Be precise.")
        kwargs = build_request(req, ERPointList, model=ER_MODEL_ID).interaction_kwargs()
        assert_request_invariants(kwargs)
        assert kwargs["system_instruction"] == "Be precise."
        assert kwargs["generation_config"] == {"thinking_level": "low", "max_output_tokens": 1024}
        assert kwargs["response_format"]["schema"] == gemini_response_schema(ERPointList)
        assert "tools" not in kwargs
        (turn,) = kwargs["input"]
        assert turn["type"] == "user_input"
        content = turn["content"]
        assert [c["type"] for c in content] == ["text", "image", "text", "image", "text"]
        assert content[0]["text"] == "F00 t=0.000s"
        assert content[2]["text"] == "F01 t=0.500s"
        assert content[-1]["text"] == "Point to the cylinder."
        png = base64.b64decode(content[1]["data"])
        assert png.startswith(b"\x89PNG\r\n\x1a\n") and content[1]["mime_type"] == "image/png"

    def test_no_system_instruction_key_when_unset(self) -> None:
        kwargs = build_request(er_request(), ERPointList, model=ER_MODEL_ID).interaction_kwargs()
        assert "system_instruction" not in kwargs

    def test_code_execution_is_the_only_tool(self) -> None:
        req = er_request(tools=("code_execution",), cap=8192)
        kwargs = build_request(req, ERPointList, model=ER_MODEL_ID).interaction_kwargs()
        assert kwargs["tools"] == [{"type": "code_execution"}]
        with pytest.raises(ValueError):
            ERRequest(prompt="x", max_output_tokens=10, tools=("google_search",))

    def test_video_request(self) -> None:
        video = b"\x00\x00\x00\x18ftypmp42" + b"payload" * 10
        req = ERRequest(prompt="When is the task completed?", max_output_tokens=1024, video=video)
        built = build_request(req, ERPointList, model=ER_MODEL_ID)
        content = built.interaction_kwargs()["input"][0]["content"]
        assert [c["type"] for c in content] == ["video", "text"]
        assert content[0]["mime_type"] == "video/mp4"
        assert base64.b64decode(content[0]["data"]) == video
        assert built.cache_key_parts().image_sha256s == (hashlib.sha256(video).hexdigest(),)

    def test_key_is_deterministic_and_matches_the_cache_entry(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        req = er_request(frames=2)
        key = key_of(req)
        assert env.provider.cache_key(req, ERPointList) == key
        result = env.provider.reason_json_detailed(req, ERPointList)
        assert result.request_sha256 == key
        assert env.guard.cache.get(key) is not None
        # an equal logical request rebuilt from copies in another memory layout: same key
        frames = tuple(
            ERFrame(
                image=np.asfortranarray(f.image).copy(order="F"),
                t_sec=f.t_sec,
                camera=f.camera,
                label=f.label,
            )
            for f in req.frames
        )
        twin = ERRequest(prompt=req.prompt, max_output_tokens=req.max_output_tokens, frames=frames)
        assert key_of(twin) == key

    def test_images_enter_the_key_in_send_order_by_pixel_hash(self) -> None:
        req = er_request(frames=2)
        built = build_request(req, ERPointList, model=ER_MODEL_ID)
        assert built.cache_key_parts().image_sha256s == tuple(f.image_sha256 for f in req.frames)
        reversed_req = ERRequest(
            prompt=req.prompt, max_output_tokens=req.max_output_tokens, frames=req.frames[::-1]
        )
        assert key_of(reversed_req) != key_of(req)

    @pytest.mark.parametrize(
        "other",
        [
            er_request(prompt="Point to the box."),
            er_request(cap=2048),
            er_request(thinking="high"),
            er_request(tools=("code_execution",)),
            er_request(system="Be precise."),
            er_request(repeat=2),
            er_request(frames=2),
        ],
        ids=["prompt", "cap", "thinking", "tools", "system", "repeat", "frames"],
    )
    def test_every_logical_input_changes_the_key(self, other: ERRequest) -> None:
        assert key_of(other) != key_of(er_request())

    def test_label_and_time_text_change_the_key(self) -> None:
        base = er_request()
        relabelled = ERRequest(
            prompt=base.prompt,
            max_output_tokens=base.max_output_tokens,
            frames=(
                ERFrame(
                    image=base.frames[0].image, t_sec=1.0, camera="third_person_cam", label="F00"
                ),
            ),
        )
        assert key_of(relabelled) != key_of(base)

    def test_schema_and_model_change_the_key(self) -> None:
        req = er_request()
        assert key_of(req, ERPointList) != key_of(req, ERBoxList)
        built = build_request(req, ERPointList, model="gemini-robotics-er-2-other")
        assert request_cache_key(built) != key_of(req)

    def test_key_params_are_d6(self) -> None:
        parts = build_request(er_request(), ERPointList, model=ER_MODEL_ID).cache_key_parts()
        params = dict(parts.params or {})
        assert params["model"] == ER_MODEL_ID
        assert params["thinking_level"] == "low"
        assert params["max_output_tokens"] == 1024
        assert params["store"] is False
        assert len(str(params["schema_sha256"])) == 64
        assert params["tools"] == []
        assert params["repeat"] == 1
        assert params["media"] == {"kind": "frames", "count": 1}


# =========================================================================== happy path
class TestReasonJson:
    def test_success_usage_and_ledger(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        req = er_request()
        result = env.provider.reason_json_detailed(req, ERPointList)
        assert result.value.items[0].label == "cylinder"
        assert result.response_text == POINTS_TEXT
        assert (result.input_tokens, result.output_tokens, result.thought_tokens) == (300, 40, 120)
        assert result.served_model_version == "gemini-robotics-er-2-preview-001"
        assert result.cached is False and result.attempts == 1
        (usage_row,) = rows_of(env.guard, "usage")
        assert usage_row["task"] == "er_bench"
        assert usage_row["input_tokens"] == 300
        assert usage_row["output_tokens"] == 160  # output plus thought tokens
        expected_cost = (300 * PRICE_IN + 160 * PRICE_OUT) / 1_000_000
        assert usage_row["cost_usd"] == pytest.approx(expected_cost)
        assert result.usage.cost_usd == pytest.approx(expected_cost)
        assert result.usage.calls == 1
        assert env.guard.in_flight_usd() == 0.0

    def test_reason_json_protocol_method(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        res = env.provider.reason_json(er_request(), ERPointList)
        assert res.value.items[0].x == 388
        assert res.usage is not None and res.usage.input_tokens == 300

    def test_reservation_uses_estimate_and_the_output_cap(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        req = er_request(cap=1024)
        built = build_request(req, ERPointList, model=ER_MODEL_ID)
        est_in = env.provider.estimator.estimate_input_tokens(built)
        env.provider.reason_json(req, ERPointList)
        (reserve,) = rows_of(env.guard, "reserve")
        assert reserve["est_usd"] == pytest.approx((est_in * PRICE_IN + 1024 * PRICE_OUT) / 1e6)
        assert len(rows_of(env.guard, "settle")) == 1

    def test_cache_hit_costs_nothing_and_skips_the_client(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        first = env.provider.reason_json_detailed(er_request(), ERPointList)
        second = env.provider.reason_json_detailed(er_request(), ERPointList)
        assert len(env.calls) == 1
        assert second.cached is True
        assert second.usage.cached is True and second.usage.cost_usd == 0.0
        assert second.value == first.value and second.response_text == first.response_text
        assert (second.input_tokens, second.thought_tokens) == (300, 120)  # of the paid call
        assert len(rows_of(env.guard, "usage")) == 1

    def test_every_request_has_store_false_thinking_and_cap(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path,
            [
                make_response(POINTS_TEXT),
                make_response(POINTS_TEXT),
                make_response('{"grade": 2, "rationale": "shape matches"}'),
                make_response('{"caption": "The arm lifts the cube."}'),
            ],
            repeat_last=False,
        )
        env.provider.reason_json(er_request(), ERPointList)
        env.provider.reason_json(
            er_request(tools=("code_execution",), cap=8192, thinking="high"), ERPointList
        )
        env.provider.judge(
            JudgeRequest(query="grasp", candidate_caption="c", frames=(tiny_image(1),))
        )
        env.provider.caption(
            CaptionRequest(
                frames=(tiny_image(2),),
                timestamps_sec=(0.0,),
                facts=PhysicsFacts(
                    robot_model="franka_panda", peak_contact_force_n=1.0, task_success=True
                ),
            )
        )
        assert len(env.calls) == 4
        for call in env.calls:
            assert_request_invariants(call)
        assert env.calls[1]["tools"] == [{"type": "code_execution"}]
        assert env.calls[1]["generation_config"]["thinking_level"] == "high"
        assert all("tools" not in c for c in (env.calls[0], env.calls[2], env.calls[3]))

    def test_per_call_timeout_is_passed_only_when_requested(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT), make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        env.provider.reason_json(er_request(prompt="Other."), ERPointList, timeout_sec=7.5)
        assert "timeout" not in env.calls[0]
        assert env.calls[1]["timeout"] == 7.5

    def test_unknown_status_with_no_text_is_not_a_success(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_response("completed_empty")], repeat_last=True)
        with pytest.raises(StructuredOutputError):
            env.provider.reason_json(er_request(), ERPointList, max_retries=0)


# =========================================================================== answer forms
_ANSWER_CASES: list[JsonDict] = json.loads((FIXTURES / "answers.json").read_text(encoding="utf-8"))[
    "cases"
]


def _frames_for(schema_name: str) -> int:
    return 12 if schema_name == "ERTemporalAnswer" else 1


class TestAnswerForms:
    @pytest.mark.parametrize(
        "case", [c for c in _ANSWER_CASES if c["expect"] == "ok"], ids=lambda c: c["id"]
    )
    def test_documented_forms_parse(self, tmp_path: Path, case: JsonDict) -> None:
        env = make_env(tmp_path, [make_response(case["raw_text"])])
        schema = ER_ANSWER_MODELS[case["schema"]]
        req = ERRequest(
            prompt="q", max_output_tokens=1024, frames=er_frames(_frames_for(case["schema"]))
        )
        result = env.provider.reason_json(req, schema)
        assert result.value.model_dump(mode="json") == case["expected"]

    @pytest.mark.parametrize(
        "case", [c for c in _ANSWER_CASES if c["expect"] == "invalid"], ids=lambda c: c["id"]
    )
    def test_invalid_answers_are_retried_paid_and_never_cached(
        self, tmp_path: Path, case: JsonDict
    ) -> None:
        env = make_env(tmp_path, [make_response(case["raw_text"])], repeat_last=True)
        schema = ER_ANSWER_MODELS[case["schema"]]
        req = ERRequest(
            prompt="q", max_output_tokens=1024, frames=er_frames(_frames_for(case["schema"]))
        )
        with pytest.raises(StructuredOutputError) as info:
            env.provider.reason_json(req, schema, max_retries=2)
        assert info.value.attempts == 3
        assert len(env.calls) == 3
        assert len(rows_of(env.guard, "usage")) == 3  # each attempt paid and recorded
        assert cache_files(env.guard) == []  # payload never cached
        assert error_class_of(info.value) is ERErrorClass.invalid_output

    def test_prose_is_rejected_and_not_cached(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path, [make_response("Sure! The cylinder is at (412, 388).")], repeat_last=True
        )
        with pytest.raises(StructuredOutputError):
            env.provider.reason_json(er_request(), ERPointList, max_retries=0)
        assert len(env.calls) == 1 and cache_files(env.guard) == []

    def test_second_attempt_can_succeed(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response("prose"), make_response(POINTS_TEXT)])
        result = env.provider.reason_json_detailed(er_request(), ERPointList, max_retries=2)
        assert result.attempts == 2 and len(env.calls) == 2
        assert result.usage.calls == 2  # aggregated over both paid attempts
        assert result.usage.input_tokens == 600
        assert len(cache_files(env.guard)) == 1

    def test_max_retries_zero_is_one_attempt(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response("prose")], repeat_last=True)
        with pytest.raises(StructuredOutputError):
            env.provider.reason_json(er_request(), ERPointList, max_retries=0)
        assert len(env.calls) == 1

    def test_negative_retries_rejected(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        with pytest.raises(ValueError):
            env.provider.reason_json(er_request(), ERPointList, max_retries=-1)

    def test_answer_label_must_be_a_label_that_was_sent(self, tmp_path: Path) -> None:
        text = '{"completion_frame": "F09", "failure_frame": null, "outcome": "success"}'
        env = make_env(tmp_path, [make_response(text)], repeat_last=True)
        req = ERRequest(prompt="q", max_output_tokens=2048, frames=er_frames(3))
        with pytest.raises(StructuredOutputError) as info:
            env.provider.reason_json(req, ERTemporalAnswer, max_retries=0)
        assert any("F09" in e for e in info.value.validation_errors)
        assert cache_files(env.guard) == []

    def test_two_view_labels_accept_the_bare_frame_label(self, tmp_path: Path) -> None:
        text = '{"completion_frame": "F01", "failure_frame": null, "outcome": "success"}'
        env = make_env(tmp_path, [make_response(text)])
        frames = er_frames(2, label_fmt="F{:02d}T") + er_frames(2, label_fmt="F{:02d}W")
        req = ERRequest(prompt="q", max_output_tokens=2048, frames=frames)
        assert env.provider.reason_json(req, ERTemporalAnswer).value.completion_frame == "F01"


# =========================================================================== D-6 error table
class TestErrorTable:
    def test_400_invalid_request_not_retried_nothing_charged(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_error("bad_request")])
        with pytest.raises(GeminiInvalidRequestError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, ProviderError)
        assert error_class_of(info.value) is ERErrorClass.invalid_request
        assert not run_must_stop(info.value)
        assert len(env.calls) == 1 and env.sleeps == []
        assert rows_of(env.guard, "usage") == [] and cache_files(env.guard) == []
        assert env.guard.in_flight_usd() == 0.0

    @pytest.mark.parametrize("case", ["unauthorized", "forbidden"])
    def test_401_403_is_a_configuration_error_telling_to_restrict_the_key(
        self, tmp_path: Path, case: str
    ) -> None:
        env = make_env(tmp_path, [recorded_error(case)])
        with pytest.raises(GeminiAuthError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert "restrict the API key in AI Studio" in str(info.value)
        assert run_must_stop(info.value)
        assert error_class_of(info.value) is None
        assert len(env.calls) == 1 and env.sleeps == []
        assert rows_of(env.guard, "usage") == []

    def test_404_model_retired_stops_the_run(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_error("not_found")])
        with pytest.raises(GeminiModelRetiredError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, ProviderUnavailableError)
        assert "model retired: ER rule applies" in str(info.value)
        assert run_must_stop(info.value)
        assert len(env.calls) == 1 and rows_of(env.guard, "usage") == []

    def test_429_backs_off_2_4_8_with_jitter_and_stops_after_4_attempts(
        self, tmp_path: Path
    ) -> None:
        env = make_env(tmp_path, [recorded_error("rate_limited")], repeat_last=True)
        with pytest.raises(GeminiRateLimitedError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert error_class_of(info.value) is ERErrorClass.rate_limited
        assert len(env.calls) == 4
        assert len(env.sleeps) == 3
        for wait, base in zip(env.sleeps, (2.0, 4.0, 8.0), strict=True):
            assert base <= wait <= base * 1.25
        # every attempt went through the guard: one reservation each, all settled, nothing charged
        assert len(rows_of(env.guard, "reserve")) == 4
        assert len(rows_of(env.guard, "settle")) == 4
        assert rows_of(env.guard, "usage") == []
        assert env.guard.in_flight_usd() == 0.0

    def test_jitter_is_seeded_by_the_request_key(self, tmp_path: Path) -> None:
        runs: list[list[float]] = []
        for name in ("a", "b"):
            env = make_env(tmp_path / name, [recorded_error("rate_limited")], repeat_last=True)
            with pytest.raises(GeminiRateLimitedError):
                env.provider.reason_json(er_request(), ERPointList)
            runs.append(env.sleeps)
        assert runs[0] == runs[1]
        other = make_env(tmp_path / "c", [recorded_error("rate_limited")], repeat_last=True)
        with pytest.raises(GeminiRateLimitedError):
            other.provider.reason_json(er_request(prompt="a different request"), ERPointList)
        assert other.sleeps != runs[0]

    def test_retry_after_is_honoured_up_to_60_seconds(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path, [recorded_error("rate_limited_retry_after"), make_response(POINTS_TEXT)]
        )
        env.provider.reason_json(er_request(), ERPointList)
        assert env.sleeps == [30.0]
        env2 = make_env(
            tmp_path / "huge",
            [recorded_error("rate_limited_retry_after_huge"), make_response(POINTS_TEXT)],
        )
        env2.provider.reason_json(er_request(), ERPointList)
        assert env2.sleeps == [60.0]

    def test_retry_after_from_a_response_header(self, tmp_path: Path) -> None:
        err = FakeAPIError("slow down", 429)
        err.response = SimpleNamespace(headers={"retry-after": "12"})  # type: ignore[attr-defined]
        env = make_env(tmp_path, [err, make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        assert env.sleeps == [12.0]

    @pytest.mark.parametrize("case", ["internal", "unavailable", "gateway_timeout"])
    def test_5xx_retries_then_succeeds(self, tmp_path: Path, case: str) -> None:
        env = make_env(tmp_path, [recorded_error(case), make_response(POINTS_TEXT)])
        result = env.provider.reason_json_detailed(er_request(), ERPointList)
        assert len(env.calls) == 2 and len(env.sleeps) == 1
        assert result.attempts == 2
        assert len(rows_of(env.guard, "usage")) == 1  # only the answered attempt is charged

    def test_5xx_after_four_attempts_is_a_transient_failure(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_error("unavailable")], repeat_last=True)
        with pytest.raises(GeminiTransientError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert error_class_of(info.value) is ERErrorClass.transient
        assert isinstance(info.value, ProviderUnavailableError)
        assert len(env.calls) == 4 and rows_of(env.guard, "usage") == []

    def test_network_timeout_is_transient_and_retried(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [TimeoutError("read timed out"), make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        assert len(env.calls) == 2

    def test_connection_error_class_by_name_is_transient(self, tmp_path: Path) -> None:
        class ReadTimeout(Exception):
            """httpx-like: not an OSError, recognised by its class name."""

        env = make_env(tmp_path, [ReadTimeout("x"), make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        assert len(env.calls) == 2

    def test_incomplete_is_a_paid_call_error_recorded_and_not_cached(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_response("incomplete_at_cap")], repeat_last=True)
        with pytest.raises(GeminiIncompleteError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, PaidCallError)
        assert error_class_of(info.value) is ERErrorClass.incomplete
        assert info.value.usage.input_tokens == 300 and info.value.usage.output_tokens == 1024
        assert len(env.calls) == 1  # not retried: a higher cap is a new partition
        (row,) = rows_of(env.guard, "usage")
        assert row["output_tokens"] == 1024 and row["cost_usd"] > 0
        assert cache_files(env.guard) == []
        with pytest.raises(GeminiIncompleteError):  # not cached: the next call pays again
            env.provider.reason_json(er_request(), ERPointList)
        assert len(env.calls) == 2

    def test_safety_block_with_usage_is_recorded(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_response("blocked_billed")])
        with pytest.raises(GeminiBlockedError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, ProviderError)
        assert error_class_of(info.value) is ERErrorClass.blocked
        assert not run_must_stop(info.value)
        assert len(env.calls) == 1
        (row,) = rows_of(env.guard, "usage")
        assert row["input_tokens"] == 300
        assert cache_files(env.guard) == []

    def test_safety_block_without_usage_charges_nothing(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [recorded_response("blocked_unbilled")])
        with pytest.raises(GeminiBlockedError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert not isinstance(info.value, PaidCallError)
        assert rows_of(env.guard, "usage") == []

    def test_failed_status_without_a_block_reason_is_transient(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path, [recorded_response("failed_no_reason"), make_response(POINTS_TEXT)]
        )
        env.provider.reason_json(er_request(), ERPointList)
        assert len(env.calls) == 2

    def test_unwritable_ledger_fails_closed_before_any_request(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        env.guard.ledger_path.mkdir(parents=True)  # a directory: cannot be locked or appended
        with pytest.raises(ProviderUnavailableError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert run_must_stop(info.value)
        assert env.calls == [] and env.factory_calls == []

    def test_error_class_mapping(self) -> None:
        assert error_class_of(GeminiInvalidRequestError("x")) is ERErrorClass.invalid_request
        assert error_class_of(StructuredOutputError("x", attempts=1)) is ERErrorClass.invalid_output
        assert error_class_of(RuntimeError("x")) is None
        assert run_must_stop(ApiNotAllowedError("x"))
        assert not run_must_stop(GeminiTransientError("x"))
        assert not run_must_stop(StructuredOutputError("x", attempts=1))


# =========================================================================== guard integration
class TestGuard:
    def test_refused_without_the_allow_flag(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)], allow=False)
        with pytest.raises(ApiNotAllowedError):
            env.provider.reason_json(er_request(), ERPointList)
        assert env.calls == [] and env.factory_calls == []
        assert rows_of(env.guard, "reserve") == []

    def test_dry_run_returns_an_estimate_without_a_client_call(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [], dry_run=True)
        req = er_request(frames=2, cap=1024)
        estimate = env.provider.estimate_call(req, ERPointList)
        assert isinstance(estimate, DryRunEstimate)
        assert estimate.calls == 1 and estimate.cached is False
        assert estimate.task == "er_bench" and estimate.model == ER_MODEL_ID
        built = build_request(req, ERPointList, model=ER_MODEL_ID)
        assert estimate.estimated_input_tokens == env.provider.estimator.estimate_input_tokens(
            built
        )
        assert estimate.estimated_output_tokens == 1024
        expected = (estimate.estimated_input_tokens * PRICE_IN + 1024 * PRICE_OUT) / 1e6
        assert estimate.estimated_cost_usd == pytest.approx(expected)
        assert env.calls == [] and env.factory_calls == []
        assert ledger_rows(env.guard) == [] and cache_files(env.guard) == []

    def test_dry_run_of_a_cached_request_is_free(self, tmp_path: Path) -> None:
        live = make_env(tmp_path, [make_response(POINTS_TEXT)])
        live.provider.reason_json(er_request(), ERPointList)
        dry_guard = ApiGuard(
            live.settings, providers_config(), prices_path=write_prices(tmp_path), dry_run=True
        )
        provider = build_gemini_robotics(
            "er_bench", providers_config().tasks()["er_bench"], dry_guard, live.settings
        )
        estimate = provider.estimate_call(er_request(), ERPointList)
        assert (
            estimate.calls == 0 and estimate.cached is True and estimate.estimated_cost_usd == 0.0
        )

    def test_reason_json_under_a_dry_run_guard_raises_with_the_estimate(
        self, tmp_path: Path
    ) -> None:
        env = make_env(tmp_path, [], dry_run=True)
        with pytest.raises(GeminiDryRunError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert info.value.estimate.calls == 1
        assert env.calls == []

    def test_estimate_call_needs_a_dry_run_guard(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        with pytest.raises(ValueError, match="dry"):
            env.provider.estimate_call(er_request(), ERPointList)
        assert env.calls == []

    def test_unconfigured_task_is_refused(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        agent = GeminiRobotics(
            task="er_agent",
            model=ER_MODEL_ID,
            guard=env.guard,
            settings=env.settings,
            client_factory=lambda: env.client,
            sleep=env.sleeps.append,
        )
        with pytest.raises(ApiNotAllowedError):
            agent.reason_json(er_request(), ERPointList)
        assert env.calls == []

    def test_a_missing_price_means_no_call(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        other = GeminiRobotics(
            task="er_bench",
            model="gemini-robotics-er-2-unpriced",
            guard=env.guard,
            settings=env.settings,
            client_factory=lambda: env.client,
            sleep=env.sleeps.append,
        )
        with pytest.raises(ProviderUnavailableError, match="no price"):
            other.reason_json(er_request(), ERPointList)
        assert env.calls == []


# =========================================================================== key handling
class TestSecrets:
    def _assert_clean(self, env: Env, caplog: pytest.LogCaptureFixture, exc: BaseException) -> None:
        blobs = [
            str(exc),
            repr(exc),
            "".join(traceback.format_exception(exc)),
            caplog.text,
            json.dumps(env.calls, default=str),
        ]
        if env.guard.ledger_path.is_file():
            blobs.append(env.guard.ledger_path.read_text(encoding="utf-8"))
        blobs.extend(p.read_text(encoding="utf-8") for p in cache_files(env.guard))
        assert all(CANARY not in blob for blob in blobs)

    def test_key_in_a_403_message_never_surfaces(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        env = make_env(tmp_path, [recorded_error("forbidden", extra=f" key={CANARY}")])
        with pytest.raises(GeminiAuthError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert info.value.__cause__ is None
        self._assert_clean(env, caplog, info.value)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: recorded_error("bad_request", extra=f" (x-goog-api-key: {CANARY})"),
            lambda: RuntimeError(f"unexpected failure with {CANARY}"),
            lambda: recorded_error("rate_limited", extra=f" ?key={CANARY}"),
        ],
        ids=["400", "unknown", "429"],
    )
    def test_key_in_any_error_never_surfaces(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, make: Callable[[], Exception]
    ) -> None:
        caplog.set_level(logging.DEBUG)
        env = make_env(tmp_path, [make()], repeat_last=True)
        with pytest.raises(ProviderError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        self._assert_clean(env, caplog, info.value)

    def test_success_path_leaves_no_key_anywhere(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.DEBUG)
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        self._assert_clean(env, caplog, RuntimeError("none"))

    def test_the_key_is_not_part_of_the_cache_key(self, tmp_path: Path) -> None:
        a = make_env(tmp_path / "a", [make_response(POINTS_TEXT)], key="key-one")
        b = make_env(tmp_path / "b", [make_response(POINTS_TEXT)], key="key-two")
        assert a.provider.cache_key(er_request(), ERPointList) == b.provider.cache_key(
            er_request(), ERPointList
        )

    def test_default_factory_without_a_key_raises_before_importing_the_sdk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        imported: list[str] = []
        real_import = gr.importlib.import_module

        def recording_import(name: str, package: str | None = None) -> ModuleType:
            imported.append(name)
            return real_import(name, package)

        monkeypatch.setattr(gr.importlib, "import_module", recording_import)
        env = make_env(tmp_path, [], key=None)
        provider = build_gemini_robotics(
            "er_bench", providers_config().tasks()["er_bench"], env.guard, env.settings
        )
        with pytest.raises(ProviderUnavailableError, match="GEMINI_API_KEY"):
            provider.reason_json(er_request(), ERPointList)
        assert "google.genai" not in imported

    def test_default_factory_imports_the_sdk_lazily_and_passes_the_key_to_the_client_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built: list[JsonDict] = []
        fake_client = FakeClient([make_response(POINTS_TEXT)], repeat_last=False)

        class FakeSdkClient:
            def __new__(cls, **kwargs: Any) -> FakeClient:
                built.append(kwargs)
                return fake_client

        real_import = gr.importlib.import_module

        def fake_import(name: str, package: str | None = None) -> Any:
            if name == "google.genai":
                return SimpleNamespace(Client=FakeSdkClient)
            return real_import(name, package)

        monkeypatch.setattr(gr.importlib, "import_module", fake_import)
        env = make_env(tmp_path, [])
        provider = build_gemini_robotics(
            "er_bench", providers_config().tasks()["er_bench"], env.guard, env.settings
        )
        assert built == []  # nothing is built at construction
        provider.reason_json(er_request(), ERPointList)
        (kwargs,) = built
        assert kwargs["api_key"] == CANARY
        assert kwargs["http_options"] == {
            "api_version": "v1beta",
            "timeout": 120_000,
            "retry_options": {"attempts": 1},
        }
        provider.reason_json(er_request(), ERPointList)  # cache hit: no second client
        assert len(built) == 1

    def test_default_factory_reports_a_missing_sdk(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_import(name: str, package: str | None = None) -> Any:
            raise ModuleNotFoundError(f"No module named {name!r}")

        monkeypatch.setattr(gr.importlib, "import_module", fake_import)
        env = make_env(tmp_path, [])
        provider = build_gemini_robotics(
            "er_bench", providers_config().tasks()["er_bench"], env.guard, env.settings
        )
        with pytest.raises(ProviderUnavailableError, match="google-genai"):
            provider.reason_json(er_request(), ERPointList)

    def test_importing_the_module_does_not_import_google_genai(self) -> None:
        code = (
            "import sys, robosearch.providers.gemini_robotics as m;"
            "assert not any(n == 'google.genai' or n.startswith('google.genai.')"
            " for n in sys.modules)"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stderr

    def test_no_google_genai_in_this_process(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])

        def sdk_modules() -> set[str]:
            return {n for n in sys.modules if n == "google.genai" or n.startswith("google.genai.")}

        before = sdk_modules()  # the SDK may be installed and imported by another test
        env.provider.reason_json(er_request(), ERPointList)
        assert sdk_modules() == before  # the provider path never imports it


# =========================================================================== judge and captioner
class TestJudge:
    def test_judge_verdict_and_prompt_ownership(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path,
            [make_response('{"grade": 3, "rationale": "wrist view matches grasp"}')],
            task="er_judge",
        )
        request = JudgeRequest(
            query="grasp a tilted metal cylinder",
            candidate_caption="caption",
            frames=(tiny_image(1), tiny_image(2)),
            prompt="RUBRIC: grade 0..4. Judge only from the labelled frames.",
        )
        verdict = env.provider.judge(request)
        assert verdict.grade == 3 and verdict.rationale == "wrist view matches grasp"
        assert verdict.usage is not None and verdict.usage.input_tokens == 300
        (call,) = env.calls
        assert_request_invariants(call)
        assert call["system_instruction"] == "Be precise. Reply with ONLY the JSON."
        content = call["input"][0]["content"]
        assert [c.get("text") for c in content if c["type"] == "text"] == [
            "F00",
            "F01",
            "RUBRIC: grade 0..4. Judge only from the labelled frames.",
        ]
        assert call["response_format"]["schema"] == gemini_response_schema(ERJudgeAnswer)
        (row,) = rows_of(env.guard, "usage")
        assert row["task"] == "er_judge"

    def test_default_prompt_is_the_providers_judge_prompt(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response('{"grade": 1, "rationale": "x"}')], task="er_judge")
        env.provider.judge(
            JudgeRequest(query="find drops", candidate_caption="cap", frames=(tiny_image(1),))
        )
        text = env.calls[0]["input"][0]["content"][-1]["text"]
        assert "find drops" in text and "cap" in text

    def test_rationale_over_ten_words_is_invalid(self, tmp_path: Path) -> None:
        long = "one two three four five six seven eight nine ten eleven"
        env = make_env(
            tmp_path,
            [make_response(json.dumps({"grade": 2, "rationale": long}))],
            task="er_judge",
            repeat_last=True,
        )
        with pytest.raises(StructuredOutputError):
            env.provider.judge(
                JudgeRequest(query="q", candidate_caption="c", frames=(tiny_image(1),))
            )
        assert len(env.calls) == 3 and cache_files(env.guard) == []

    def test_a_judge_without_frames_is_refused(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response('{"grade": 1, "rationale": "x"}')], task="er_judge")
        with pytest.raises(ValueError, match="frame"):
            env.provider.judge(JudgeRequest(query="q", candidate_caption="c"))
        assert env.calls == []


class TestCaptioner:
    def _request(self, **kwargs: Any) -> CaptionRequest:
        return CaptionRequest(
            frames=(tiny_image(1), tiny_image(2)),
            timestamps_sec=(0.0, 1.25),
            facts=PhysicsFacts(
                robot_model="franka_panda", peak_contact_force_n=12.0, task_success=False
            ),
            **kwargs,
        )

    def test_caption_result(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path,
            [make_response('{"caption": " The arm drops the cube. "}')],
            task="er_annotate",
        )
        result = env.provider.caption(self._request(prompt="Describe the segment."))
        assert result.text == "The arm drops the cube." and result.language == "en"
        assert result.model.provider == GEMINI_PROVIDER and result.model.task == "er_annotate"
        assert result.model.tier is Tier.API
        assert result.usage is not None and result.usage.input_tokens == 300
        (call,) = env.calls
        assert_request_invariants(call)
        texts = [c["text"] for c in call["input"][0]["content"] if c["type"] == "text"]
        assert texts == ["F00 t=0.000s", "F01 t=1.250s", "Describe the segment."]

    def test_default_caption_prompt_carries_the_facts(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response('{"caption": "ok"}')], task="er_annotate")
        env.provider.caption(self._request(language="ja"))
        text = env.calls[0]["input"][0]["content"][-1]["text"]
        assert "franka_panda" in text and "Japanese" in text

    def test_blank_caption_is_invalid(self, tmp_path: Path) -> None:
        env = make_env(
            tmp_path, [make_response('{"caption": "   "}')], task="er_annotate", repeat_last=True
        )
        with pytest.raises(StructuredOutputError):
            env.provider.caption(self._request())


# =========================================================================== token estimator
class TestTokenEstimator:
    def _cfg(self) -> TokenConfig:
        return TokenConfig()

    @pytest.mark.parametrize(
        ("shape", "tokens"),
        [
            ((240, 320), 1075),
            ((384, 384), 1075),
            ((480, 640), 1075 * 4),
            ((100, 385), 1075 * 2),
            ((1080, 1920), 1075 * 6),
        ],
    )
    def test_image_tokens(self, shape: tuple[int, int], tokens: int) -> None:
        assert self._cfg().image_tokens(height=shape[0], width=shape[1]) == tokens

    def test_defaults_without_a_file(self, tmp_path: Path) -> None:
        cfg = load_token_config(tmp_path / "absent.yaml")
        assert cfg == TokenConfig()
        assert cfg.small_max_side_px == 384 and cfg.small_tokens == 1075
        assert cfg.video_tokens_per_sec == 65.0 and cfg.chars_per_token == 4.0
        assert cfg.input_safety_factor == 1.10

    def test_file_overrides(self, tmp_path: Path) -> None:
        path = tmp_path / "tokens.yaml"
        path.write_text(
            "image: {small_tokens: 300, tile_tokens: 300}\n"
            "video: {tokens_per_sec: 100}\n"
            "text: {chars_per_token: 2.0}\n"
            "input_safety_factor: 1.0\n"
            "unknown_future_key: 1\n",
            encoding="utf-8",
        )
        cfg = load_token_config(path)
        assert cfg.small_tokens == 300 and cfg.video_tokens_per_sec == 100.0
        assert cfg.chars_per_token == 2.0 and cfg.input_safety_factor == 1.0
        assert cfg.small_max_side_px == 384  # untouched default

    def test_invalid_file_is_an_error(self, tmp_path: Path) -> None:
        path = tmp_path / "tokens.yaml"
        path.write_text("text: {chars_per_token: 0}\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_token_config(path)

    def test_estimate_of_a_frame_request(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        req = er_request(frames=3, prompt="x" * 400)
        built = build_request(req, ERPointList, model=ER_MODEL_ID)
        chars = len(built.text_for_estimate())
        expected = int(np.ceil((3 * 1075 + np.ceil(chars / 4.0)) * 1.10))
        assert env.provider.estimator.estimate_input_tokens(built) == expected

    def test_video_duration_from_the_mvhd_box(self) -> None:
        mvhd = (
            b"\x00\x00\x00\x6cmvhd"
            + b"\x00\x00\x00\x00"
            + bytes(8)
            + (1000).to_bytes(4, "big")
            + (12000).to_bytes(4, "big")
            + bytes(80)
        )
        video = b"\x00\x00\x00\x18ftypmp42" + mvhd
        built = build_request(
            ERRequest(prompt="p", max_output_tokens=10, video=video), ERPointList, model=ER_MODEL_ID
        )
        assert built.parts[0].video_duration_sec == 12.0
        tokens = TokenConfig().estimate_input_tokens(built)
        assert tokens == int(
            np.ceil((12.0 * 65 + np.ceil(len(built.text_for_estimate()) / 4.0)) * 1.10)
        )

    def test_video_of_unknown_duration_is_estimated_at_the_limit(self) -> None:
        built = build_request(
            ERRequest(prompt="p", max_output_tokens=10, video=b"not an mp4"),
            ERPointList,
            model=ER_MODEL_ID,
        )
        assert built.parts[0].video_duration_sec is None
        assert TokenConfig().estimate_input_tokens(built) >= (30 * 65)

    def test_repo_tokens_yaml_if_present_loads(self) -> None:
        path = REPO_ROOT / "configs" / "pipeline" / "er" / "tokens.yaml"
        if path.is_file():
            load_token_config(path)


# =========================================================================== factory and misc
class TestFactory:
    def test_info(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [], task="er_judge")
        info = env.provider.info
        assert (info.provider, info.model, info.tier, info.task) == (
            GEMINI_PROVIDER,
            ER_MODEL_ID,
            Tier.API,
            "er_judge",
        )
        assert info.dims is None and info.revision is None

    def test_rejects_non_api_rows_and_wrong_tasks(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        mock_cfg = ProvidersConfig.model_validate(
            {
                "text_embed": {"tier": "mock", "provider": "mock", "dims": 8},
                "video_embed": {"tier": "mock", "provider": "mock", "dims": 8},
                "ts_embed": {"tier": "mock", "provider": "mock", "dims": 8},
                "captioner": {"tier": "mock", "provider": "mock"},
                "router_llm": {"tier": "mock", "provider": "mock"},
                "judge": {"tier": "mock", "provider": "mock"},
            }
        ).tasks()["judge"]
        with pytest.raises(ValueError, match="api"):
            build_gemini_robotics("judge", mock_cfg, env.guard, env.settings)
        api_cfg = providers_config().tasks()["er_bench"]
        with pytest.raises(ValueError, match="task"):
            build_gemini_robotics("text_embed", api_cfg, env.guard, env.settings)

    def test_cfg_extra_options(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response('{"grade": 1, "rationale": "x"}')], task="er_judge")
        cfg = (
            providers_config()
            .tasks()["er_judge"]
            .model_copy(
                update={"extra": {"thinking_level": "medium", "judge_max_output_tokens": 512}}
            )
        )
        provider = build_gemini_robotics(
            "er_judge",
            cfg,
            env.guard,
            env.settings,
            client_factory=lambda: env.client,
            sleep=env.sleeps.append,
        )
        provider.judge(JudgeRequest(query="q", candidate_caption="c", frames=(tiny_image(1),)))
        call = env.calls[0]
        assert call["generation_config"]["thinking_level"] == "medium"
        assert call["generation_config"]["max_output_tokens"] == 512

    def test_close_releases_the_client_and_is_idempotent(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [make_response(POINTS_TEXT)])
        env.provider.reason_json(er_request(), ERPointList)
        env.provider.close()
        env.provider.close()
        assert env.client.closed is True
        with env.provider:  # context-manager support of ClosableProviderMixin
            pass

    def test_image_hash_helper_matches_erframe(self) -> None:
        frame = er_frames(1)[0]
        assert gr.image_sha256(frame.image) == frame.image_sha256

    def test_response_payload_roundtrip(self) -> None:
        payload = gr.make_response_payload(
            text=POINTS_TEXT,
            input_tokens=5,
            output_tokens=6,
            thought_tokens=7,
            served_model_version="v1",
        )
        assert payload == {
            "text": POINTS_TEXT,
            "usage": {"input_tokens": 5, "output_tokens": 6, "thought_tokens": 7},
            "served_model_version": "v1",
        }
        assert Usage(calls=1, input_tokens=5, output_tokens=13, cost_usd=0.0).output_tokens == 13


# =========================================================================== P7-RV1f fixes
class HttpStatusError(Exception):
    """Duck-typed SDK error with an HTTP ``code`` and a body ``message``."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.code = code


class TestSafetyReviewFixes:
    @pytest.mark.parametrize("status", ["failed", "cancelled", "requires_action"])
    def test_a_non_completed_status_after_usage_is_recorded_and_not_retried(
        self, tmp_path: Path, status: str
    ) -> None:
        """Finding 2: the tokens were billed, so the guard must write the usage row."""
        env = make_env(tmp_path, [make_response(POINTS_TEXT, status=status)], repeat_last=True)
        with pytest.raises(gr.GeminiPaidTransientError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, PaidCallError)
        assert error_class_of(info.value) is ERErrorClass.transient
        assert not run_must_stop(info.value)
        assert info.value.usage.input_tokens == 300  # type: ignore[attr-defined]
        assert len(env.calls) == 1  # a retry would be paid again
        (row,) = rows_of(env.guard, "usage")
        assert row["input_tokens"] == 300 and row["cost_usd"] > 0
        assert cache_files(env.guard) == []

    def test_a_non_completed_status_without_usage_stays_a_plain_retried_transient_error(
        self, tmp_path: Path
    ) -> None:
        env = make_env(
            tmp_path,
            [recorded_response("failed_no_reason")],
            repeat_last=True,
        )
        with pytest.raises(GeminiTransientError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert not isinstance(info.value, PaidCallError)
        assert len(env.calls) == 4 and rows_of(env.guard, "usage") == []

    def test_a_billed_response_without_a_status_but_with_text_is_accepted(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """RV1f2 finding 4: SDK shape drift (no ``status``) must not discard a valid paid answer."""
        env = make_env(tmp_path, [make_response(POINTS_TEXT, status="")])
        with caplog.at_level(logging.WARNING, logger=gr.__name__):
            result = env.provider.reason_json(er_request(), ERPointList)
        assert result.value.model_dump(mode="json")  # parsed
        assert len(env.calls) == 1 and len(rows_of(env.guard, "usage")) == 1
        assert any("no status" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("status", ["", "unrecognised"])
    def test_a_billed_response_without_a_status_and_without_text_stops_the_run(
        self, tmp_path: Path, status: str
    ) -> None:
        response = make_response("", status=status)
        response.outputs = [SimpleNamespace(type="thought", signature="c2ln")]  # no text at all
        env = make_env(tmp_path, [response], repeat_last=True)
        if status:  # a NAMED non-completed status keeps its transient (paid) treatment
            with pytest.raises(gr.GeminiPaidTransientError):
                env.provider.reason_json(er_request(), ERPointList)
            return
        with pytest.raises(gr.GeminiPaidUnknownError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, PaidCallError) and run_must_stop(info.value)
        assert info.value.usage.input_tokens == 300  # type: ignore[attr-defined]
        assert len(env.calls) == 1  # never retried: each retry would be paid again
        (row,) = rows_of(env.guard, "usage")
        assert row["input_tokens"] == 300 and row["cost_usd"] > 0
        assert cache_files(env.guard) == []

    def test_an_unbilled_response_without_status_and_text_is_an_unknown_error(
        self, tmp_path: Path
    ) -> None:
        response = make_response("", status="", input_tokens=0, output_tokens=0, thought_tokens=0)
        response.outputs = []
        env = make_env(tmp_path, [response], repeat_last=True)
        with pytest.raises(gr.GeminiUnknownError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert run_must_stop(info.value) and not isinstance(info.value, PaidCallError)
        assert len(env.calls) == 1 and rows_of(env.guard, "usage") == []

    def test_a_key_with_surrounding_whitespace_is_still_redacted(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [], key="  padded-secret-value-xyz \n")
        secrets = env.provider._secrets()  # pyright: ignore[reportPrivateUsage]
        assert "padded-secret-value-xyz" in secrets and all(secrets)
        assert "padded-secret-value-xyz" not in gr.scrub_message(
            "boom padded-secret-value-xyz here", secrets
        )

    def test_tools_are_validated_against_er_tools(self) -> None:
        """Finding 3: ``google_search`` cannot be built, however the request is assembled."""
        media: list[gr.RequestPart] = []
        common: JsonDict = {
            "model": ER_MODEL_ID,
            "system_instruction": None,
            "prompt": "p",
            "media": media,
            "frame_labels": [],
            "schema": ERPointList,
            "thinking_level": "low",
            "max_output_tokens": 64,
        }
        with pytest.raises(ValueError, match="google_search"):
            gr.build_request_from_parts(**common, tools=("google_search",))
        with pytest.raises(ValueError, match="unsupported tools"):
            gr.build_request_from_parts(**common, tools=("code_execution", "url_context"))
        ok = gr.build_request_from_parts(**common, tools=("code_execution",))
        assert ok.interaction_kwargs()["tools"] == [{"type": "code_execution"}]
        with pytest.raises(ValueError, match="google_search"):
            dataclasses.replace(ok, tools=("google_search",))
        with pytest.raises(ValueError, match="google_search"):
            gr.GeminiRequest(
                model=ER_MODEL_ID,
                system_instruction=None,
                prompt="p",
                parts=ok.parts,
                schema_name=ok.schema_name,
                schema=ok.schema,
                schema_sha256=ok.schema_sha256,
                thinking_level="low",
                max_output_tokens=64,
                tools=("google_search",),
            )

    def test_the_provider_validates_the_thinking_level(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [])
        with pytest.raises(ValueError, match="thinking_level"):
            GeminiRobotics(
                task="er_bench",
                model=ER_MODEL_ID,
                guard=env.guard,
                settings=env.settings,
                thinking_level="extreme",  # type: ignore[arg-type]
            )

    def test_400_api_key_invalid_is_an_auth_error_that_stops_the_run(self, tmp_path: Path) -> None:
        """Finding 4: the service answers a bad key with HTTP 400 API_KEY_INVALID."""
        bad = HttpStatusError(
            "INVALID_ARGUMENT: API key not valid. Please pass a valid API key. [API_KEY_INVALID]",
            400,
        )
        env = make_env(tmp_path, [bad])
        with pytest.raises(GeminiAuthError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert "restrict the API key in AI Studio" in str(info.value)
        assert run_must_stop(info.value) and error_class_of(info.value) is None
        assert len(env.calls) == 1 and env.sleeps == [] and rows_of(env.guard, "usage") == []

    def test_a_plain_400_stays_an_invalid_request(self, tmp_path: Path) -> None:
        env = make_env(tmp_path, [HttpStatusError("INVALID_ARGUMENT: bad schema keyword", 400)])
        with pytest.raises(GeminiInvalidRequestError):
            env.provider.reason_json(er_request(), ERPointList)

    def test_an_unknown_failure_stops_the_run_and_has_no_record_class(self, tmp_path: Path) -> None:
        """Finding 7: ``error_class_of`` None and ``run_must_stop`` must agree."""
        env = make_env(tmp_path, [TypeError("create() got an unexpected keyword argument")])
        with pytest.raises(gr.GeminiUnknownError) as info:
            env.provider.reason_json(er_request(), ERPointList)
        assert isinstance(info.value, ProviderError)
        assert error_class_of(info.value) is None
        assert run_must_stop(info.value)
        assert len(env.calls) == 1 and rows_of(env.guard, "usage") == []
        # the two functions agree for failures that are not Gemini errors either
        assert run_must_stop(RuntimeError("x")) and error_class_of(RuntimeError("x")) is None
        assert run_must_stop(ProviderError("x"))
        assert not run_must_stop(StructuredOutputError("x", attempts=1))

    def test_a_failing_client_constructor_never_leaks_the_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Finding 6: not in the message, not in ``__cause__``, not in ``__context__``."""

        class ExplodingClient:
            def __init__(self, **kwargs: Any) -> None:
                raise TypeError(f"bad options for api_key={kwargs['api_key']}")

        def fake_import(name: str, package: str | None = None) -> Any:
            return SimpleNamespace(Client=ExplodingClient)

        monkeypatch.setattr(gr.importlib, "import_module", fake_import)
        env = make_env(tmp_path, [])
        provider = build_gemini_robotics(
            "er_bench", providers_config().tasks()["er_bench"], env.guard, env.settings
        )
        with pytest.raises(ProviderUnavailableError) as info:
            provider.reason_json(er_request(), ERPointList)
        error = info.value
        assert CANARY not in str(error) and CANARY not in repr(error)
        assert error.__cause__ is None and error.__context__ is None
        assert "".join(traceback.format_exception(error)).count(CANARY) == 0
        assert run_must_stop(error)
        assert rows_of(env.guard, "usage") == []

    @pytest.mark.parametrize(
        ("raw", "kept", "gone"),
        [
            ("monkey: banana donkey=7", "monkey: banana donkey=7", ""),
            ("Authorization: Bearer abcdef0123456789tok", "Authorization:", "abcdef0123456789tok"),
            ("x-goog-api-key=zzzSECRETzzz&a=1", "a=1", "zzzSECRETzzz"),
            ("GEMINI_API_KEY: s3cr3t-value", "GEMINI_API_KEY:", "s3cr3t-value"),
            ("failed with Bearer abcdef0123456789tok here", "here", "abcdef0123456789tok"),
            ("bad api_key='zzzSECRETzzz' next", "next", "zzzSECRETzzz"),
            ('{"key": "zzzSECRETzzz", "code": 400}', '"code": 400', "zzzSECRETzzz"),
            ("key='zzz SECRET zzz' tail", "tail", "SECRET"),
            ('"api_key":"zzzSECRETzzz"', "api_key", "zzzSECRETzzz"),
            ("""x {'token': 'zzzSECRETzzz'} y""", "y", "zzzSECRETzzz"),
            ("monkey: 'banana' key", "monkey: 'banana' key", ""),
        ],
    )
    def test_scrubbing_is_anchored_and_covers_bearer_tokens(
        self, raw: str, kept: str, gone: str
    ) -> None:
        """Finding 9: words that merely END in "key" are text; a bearer token is redacted."""
        out = gr.scrub_message(raw, [])
        assert kept in out
        if gone:
            assert gone not in out and "[REDACTED]" in out
