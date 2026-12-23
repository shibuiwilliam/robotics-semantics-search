"""``PolicyGenerator`` Protocol and its request and result types (ADR-0024 D-6)."""

from __future__ import annotations

import pytest

from robosearch.providers.base import (
    GenerationResult,
    PolicyGenerator,
    PolicyMessage,
    PolicyRequest,
    ProviderInfo,
    Usage,
)
from robosearch.settings import Tier

pytestmark = pytest.mark.unit

SHA = "d" * 64


def _request(**over: object) -> PolicyRequest:
    args: dict[str, object] = {
        "system": "You write PolicyPy.",
        "messages": (PolicyMessage("user", "Which shape fails most?"),),
        "prompt_version": "casp-gen-v1",
        "max_new_tokens": 1024,
    }
    return PolicyRequest(**{**args, **over})  # type: ignore[arg-type]


def test_request_requires_non_blank_text_and_alternating_roles() -> None:
    assert _request().max_new_tokens == 1024
    with pytest.raises(ValueError, match="system"):
        _request(system="  ")
    with pytest.raises(ValueError, match="content"):
        PolicyMessage("user", "\n")
    with pytest.raises(ValueError, match="role"):
        PolicyMessage("system", "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        _request(messages=())
    with pytest.raises(ValueError, match="alternate"):
        _request(messages=(PolicyMessage("assistant", "code"),))
    with pytest.raises(ValueError, match="last message"):
        _request(messages=(PolicyMessage("user", "q"), PolicyMessage("assistant", "code")))
    repair = (
        PolicyMessage("user", "q"),
        PolicyMessage("assistant", "def policy(ctx, objective): ..."),
        PolicyMessage("user", '{"errors": []}'),
    )
    assert len(_request(messages=repair).messages) == 3


def test_request_limits_and_prompt_version() -> None:
    for bad in (0, -1, 8193):
        with pytest.raises(ValueError, match="max_new_tokens"):
            _request(max_new_tokens=bad)
    with pytest.raises(ValueError, match="prompt_version"):
        _request(prompt_version="Casp V1")


def test_request_hash_is_stable_and_sensitive() -> None:
    a = _request()
    assert a.content_sha256 == _request().content_sha256
    assert len(a.content_sha256) == 64
    assert a.content_sha256 != _request(max_new_tokens=512).content_sha256
    assert a.content_sha256 != _request(system="other").content_sha256
    assert a.content_sha256 != _request(prompt_version="casp-gen-v2").content_sha256


def test_request_is_frozen() -> None:
    request = _request()
    with pytest.raises(AttributeError):
        request.system = "x"  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]


def test_result_keeps_raw_text_and_checks_the_key() -> None:
    usage = Usage(calls=1, input_tokens=900, output_tokens=120)
    result = GenerationResult(
        text="```python\ndef policy(ctx, objective):\n    pass\n```",
        usage=usage,
        request_sha256=SHA,
    )
    assert result.text.startswith("```python")
    assert GenerationResult(text="", usage=usage, request_sha256=SHA).text == ""  # raw, even empty
    for bad in ("", "ABC", "d" * 63, "D" * 64):
        with pytest.raises(ValueError, match="request_sha256"):
            GenerationResult(text="x", usage=usage, request_sha256=bad)


class _Generator:
    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(provider="mock", model="mock-casp", tier=Tier.MOCK, task="casp_gen")

    def close(self) -> None:
        return None

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        return GenerationResult("raw", Usage(calls=1), request.content_sha256)


def test_protocol_is_runtime_checkable() -> None:
    generator: PolicyGenerator = _Generator()
    assert isinstance(generator, PolicyGenerator)
    request = _request()
    assert generator.generate(request).request_sha256 == request.content_sha256
    assert not isinstance(object(), PolicyGenerator)
