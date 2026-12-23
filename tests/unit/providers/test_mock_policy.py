"""Scripted mock ``PolicyGenerator`` (task ``casp_gen``, ADR-0024 D-6)."""

from __future__ import annotations

import hashlib
import threading
from typing import Any

import pytest

from robosearch.providers.base import (
    GenerationResult,
    PolicyGenerator,
    PolicyMessage,
    PolicyRequest,
    Provider,
)
from robosearch.providers.factory import build_provider
from robosearch.providers.mock import build_mock_provider
from robosearch.providers.mock_policy import (
    BLIND_POLICY,
    TOKEN_ESTIMATE_BASIS,
    MockPolicyGenerator,
    build_mock_policy_generator,
    estimate_tokens,
    fenced,
    prompt_key,
)
from robosearch.schemas.errors import ProviderError
from robosearch.settings import ProviderTaskConfig, Tier

pytestmark = pytest.mark.unit

FAULTY = fenced("def policy(ctx, objective):\n    return ctx.nope()")
REPAIRED = fenced("def policy(ctx, objective):\n    return ctx.result(items=[])")


def _request(
    task: str = "casp-dev-03", *, history: int = 0, max_new_tokens: int = 1024
) -> PolicyRequest:
    messages = [PolicyMessage("user", f"TASK_ID: {task}\nWhich shape fails most?")]
    for i in range(history):
        messages.append(PolicyMessage("assistant", f"attempt {i}"))
        messages.append(PolicyMessage("user", '{"errors": ["PrimitiveError"]}'))
    return PolicyRequest(
        system="You write PolicyPy.",
        messages=tuple(messages),
        prompt_version="casp-gen-v1",
        max_new_tokens=max_new_tokens,
    )


def test_conforms_to_the_protocol_and_reports_the_mock_identity() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED})
    assert isinstance(gen, PolicyGenerator) and isinstance(gen, Provider)
    info = gen.info
    assert (info.provider, info.model, info.revision, info.tier, info.task) == (
        "mock",
        "mock",
        "mock",
        Tier.MOCK,
        "casp_gen",
    )
    assert info.dims is None
    gen.close()
    gen.close()  # idempotent


def test_scripted_reply_by_task_marker_and_request_key_passthrough() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED, "casp-dev-04": FAULTY})
    request = _request("casp-dev-03")
    result = gen.generate(request)
    assert isinstance(result, GenerationResult)
    assert result.text == REPAIRED  # raw text, fences untouched
    assert result.request_sha256 == request.content_sha256
    assert gen.generate(_request("casp-dev-04")).text == FAULTY
    assert [c.key for c in gen.calls] == ["casp-dev-03", "casp-dev-04"]


def test_marker_must_be_a_whole_token_not_a_prefix_of_a_longer_id() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED, "casp-dev-03b": FAULTY})
    assert gen.generate(_request("casp-dev-03b")).text == FAULTY


def test_repair_sequence_follows_the_history_and_repeats_the_last_reply() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": [FAULTY, REPAIRED]})
    texts = [gen.generate(_request(history=n)).text for n in range(4)]
    assert texts == [FAULTY, REPAIRED, REPAIRED, REPAIRED]
    assert [c.reply_index for c in gen.calls] == [0, 1, 1, 1]


def test_marker_is_found_in_the_first_message_when_the_last_one_is_an_observation() -> None:
    request = _request(history=1)
    assert "TASK_ID" not in request.messages[-1].content
    assert MockPolicyGenerator.task_key(request) == "casp-dev-03"
    gen = MockPolicyGenerator({"casp-dev-03": [FAULTY, REPAIRED]})
    assert gen.generate(request).text == REPAIRED


def test_same_request_gives_the_same_text_and_key_every_time() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": [FAULTY, REPAIRED]})
    first = gen.generate(_request(history=1))
    second = gen.generate(_request(history=1))
    assert first == second and first.usage == second.usage


def test_prompt_hash_key_when_there_is_no_marker() -> None:
    request = PolicyRequest(
        system="s",
        messages=(PolicyMessage("user", "plain question"),),
        prompt_version="casp-gen-v1",
        max_new_tokens=64,
    )
    expected = hashlib.sha256(b"plain question").hexdigest()
    assert prompt_key(request) == expected
    gen = MockPolicyGenerator({expected: REPAIRED})
    assert gen.generate(request).text == REPAIRED
    assert gen.calls[0].key == expected


def test_a_marker_wins_over_the_prompt_hash() -> None:
    request = _request()
    gen = MockPolicyGenerator({prompt_key(request): FAULTY, "casp-dev-03": REPAIRED})
    assert gen.generate(request).text == REPAIRED


def test_unscripted_key_raises_unless_a_default_is_configured() -> None:
    with pytest.raises(ProviderError, match="casp-dev-99"):
        MockPolicyGenerator({"casp-dev-03": REPAIRED}).generate(_request("casp-dev-99"))
    with_default = MockPolicyGenerator({}, default=[BLIND_POLICY])
    assert with_default.generate(_request("casp-dev-99")).text == BLIND_POLICY
    assert with_default.calls[0].key == "<default>"


def test_blind_mode_returns_a_valid_useless_policy_for_every_request() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED}, mode="blind")
    for request in (_request(), _request("other"), _request(history=2)):
        assert gen.generate(request).text == BLIND_POLICY
    assert BLIND_POLICY.startswith("```python\ndef policy(ctx, objective):")
    assert BLIND_POLICY.endswith("\n```")
    body = BLIND_POLICY.removeprefix("```python\n").removesuffix("\n```")
    compile(body, "<blind>", "exec")  # syntactically valid
    assert "ctx.search" not in body and "ctx.episodes" not in body  # and useless
    assert {c.key for c in gen.calls} == {None}


def test_usage_is_a_labelled_char_estimate_with_zero_cost() -> None:
    assert "estimate" in TOKEN_ESTIMATE_BASIS and MockPolicyGenerator().token_estimate_basis
    assert [estimate_tokens(t) for t in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2]
    request = _request()
    result = MockPolicyGenerator({"casp-dev-03": REPAIRED}).generate(request)
    usage = result.usage
    assert usage.calls == 1 and usage.cost_usd == 0.0 and usage.cached is False
    expected_in = estimate_tokens(request.system) + estimate_tokens(request.messages[0].content)
    assert usage.input_tokens == expected_in
    assert usage.output_tokens == estimate_tokens(REPAIRED)


def test_reply_longer_than_the_token_limit_is_cut_and_reports_length() -> None:
    long_reply = fenced("x = 1\n" * 100)
    gen = MockPolicyGenerator({"casp-dev-03": long_reply})
    assert gen.last_finish_reason is None
    cut = gen.generate(_request(max_new_tokens=10))
    assert len(cut.text) == 40 and long_reply.startswith(cut.text)
    assert cut.usage.output_tokens == 10 and gen.last_finish_reason == "length"
    full = gen.generate(_request(max_new_tokens=1024))
    assert full.text == long_reply and gen.last_finish_reason == "stop"


def test_bad_arguments() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED})
    with pytest.raises(ValueError, match="timeout_sec"):
        gen.generate(_request(), timeout_sec=0.0)
    assert gen.generate(_request(), timeout_sec=5.0).text == REPAIRED  # accepted, never waits
    with pytest.raises(TypeError, match="PolicyRequest"):
        gen.generate("prompt")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="empty"):
        MockPolicyGenerator({"k": []})
    with pytest.raises(ValueError, match="mode"):
        MockPolicyGenerator(mode="loud")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]


def test_thread_safe_call_log() -> None:
    gen = MockPolicyGenerator({"casp-dev-03": REPAIRED})
    threads = [threading.Thread(target=lambda: gen.generate(_request())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(gen.calls) == 8


def test_fenced_helper_makes_one_python_block() -> None:
    assert fenced("x = 1\n") == "```python\nx = 1\n```"


# ----------------------------------------------------------------------------- factory dispatch
def _mock_row(**extra: Any) -> ProviderTaskConfig:
    return ProviderTaskConfig(tier=Tier.MOCK, provider="mock", extra=extra)


def test_mock_factory_builds_the_scripted_generator_from_extra() -> None:
    cfg = _mock_row(scripts={"casp-dev-03": [FAULTY, REPAIRED], "casp-dev-04": REPAIRED})
    built = build_mock_provider("casp_gen", cfg)
    assert isinstance(built, MockPolicyGenerator) and built.mode == "scripted"
    assert built.generate(_request(history=1)).text == REPAIRED
    assert built.generate(_request("casp-dev-04")).text == REPAIRED
    assert built.info.task == "casp_gen"


def test_build_provider_mock_tier_routes_casp_gen_and_never_spends() -> None:
    built = build_provider("casp_gen", _mock_row(mode="blind"))
    assert isinstance(built, MockPolicyGenerator) and isinstance(built, PolicyGenerator)
    result = built.generate(_request())
    assert result.text == BLIND_POLICY and result.usage.cost_usd == 0.0
    built.close()


def test_extra_validation() -> None:
    with pytest.raises(ValueError, match="mode"):
        build_mock_policy_generator(_mock_row(mode="x"))
    with pytest.raises(ValueError, match="scripts"):
        build_mock_policy_generator(_mock_row(scripts=["a"]))
    with pytest.raises(ValueError, match="str"):
        build_mock_policy_generator(_mock_row(scripts={"k": [1]}))
    with pytest.raises(ValueError, match="default"):
        build_mock_policy_generator(_mock_row(default=3))
    empty = build_mock_policy_generator(_mock_row())  # no extra: scripted, nothing scripted
    with pytest.raises(ProviderError, match="no script"):
        empty.generate(_request())
