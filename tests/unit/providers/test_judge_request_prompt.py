"""``JudgeRequest.prompt`` override (ADR-0004, update P3-05f1): field, resolver, backends, keys.

The override reaches the backend seam VERBATIM; with ``prompt=None`` the default judge prompt is
byte-identical to the pre-override text. Backends are exercised through the fakes of their own
unit tests (no model, no network, no API tier).
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.providers import _generative
from robosearch.providers._generative import (
    GenerativeMixin,
    build_judge_prompt,
    resolve_judge_prompt,
)
from robosearch.providers.api_guard import make_cache_key
from robosearch.providers.base import JudgeRequest, PhysicsFacts, ProviderInfo, Tier
from robosearch.providers.mock import MockJudge
from tests.unit.providers.test_hf_local import _generator as hf_generator
from tests.unit.providers.test_ollama import _chat
from tests.unit.providers.test_ollama import _gen as ollama_gen

pytestmark = pytest.mark.unit

# Hostile to any formatting/injection step: braces, newlines, leading/trailing whitespace.
OVERRIDE = (
    "Grade the {segment} against the query.\n  Query: slip after spike\n"
    '\t4 = exact. Reply as JSON: {"grade": 0-4}.  '
)

# The exact default prompt before the override existed.
PREVIOUS_DEFAULT_PROMPT = (
    "You grade how relevant a robot-simulation segment is to a search query.\n"
    "Query: slip after spike\nSegment caption: the gripper slips\n"
    "Ground-truth facts:\n"
    "- robot: franka\n"
    "- scene entities: none listed\n"
    "- physics events in time order: none\n"
    "- peak contact force: 3.0 N\n"
    "- task success: no\n"
    "Grade from 0 (irrelevant) to 4 (perfect match) as an integer and give a one-sentence "
    'rationale. Reply as JSON: {"grade": <0-4>, "rationale": "<text>"}.'
)


def _frame() -> NDArray[np.uint8]:
    return np.full((6, 8, 3), 7, dtype=np.uint8)


def _request(prompt: str | None = None, **kw: Any) -> JudgeRequest:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=False)
    return JudgeRequest(
        query="slip after spike",
        candidate_caption="the gripper slips",
        facts=facts,
        prompt=prompt,
        **kw,
    )


# ----------------------------------------------------------------------------- the field
def test_prompt_defaults_to_none_and_is_carried_verbatim() -> None:
    assert JudgeRequest(query="q", candidate_caption="c").prompt is None
    assert _request(OVERRIDE).prompt == OVERRIDE  # no stripping or rewriting


@pytest.mark.parametrize("blank", ["", " ", "\n\t "])
def test_blank_prompt_is_rejected(blank: str) -> None:
    with pytest.raises(ValueError, match="prompt must be non-empty"):
        JudgeRequest(query="q", candidate_caption="c", prompt=blank)


def test_prompt_field_is_frozen() -> None:
    request = _request("p")
    with pytest.raises(dataclasses.FrozenInstanceError):
        request.prompt = "other"  # type: ignore[misc]


# ----------------------------------------------------------------------------- the helper
def test_default_prompt_is_byte_identical_to_the_previous_text() -> None:
    assert build_judge_prompt(_request()) == PREVIOUS_DEFAULT_PROMPT
    assert resolve_judge_prompt(_request()) == PREVIOUS_DEFAULT_PROMPT


def test_resolve_returns_the_override_verbatim() -> None:
    assert resolve_judge_prompt(_request(OVERRIDE)) == OVERRIDE
    # the default builder is independent of the override and still injects query and caption
    assert build_judge_prompt(_request(OVERRIDE)) == PREVIOUS_DEFAULT_PROMPT


# ----------------------------------------------------------------------------- the mixin seam
class _Seam(GenerativeMixin):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            tier=Tier.LOCAL, provider="seam", model="m", revision=None, task="judge"
        )

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "n_images": len(images), "schema": json_schema, "t": timeout_sec}
        )
        return '{"grade": 3, "rationale": " fine "}'


def test_mixin_sends_the_override_verbatim_inside_the_structured_wrapper() -> None:
    seam = _Seam()
    verdict = seam.judge(_request(OVERRIDE, frames=(_frame(),)), timeout_sec=7.0)
    assert verdict.grade == 3 and verdict.rationale == "fine"
    (call,) = seam.calls
    # the JSON-schema instruction is appended AFTER the verbatim override; frames still sent
    assert call["prompt"].startswith(OVERRIDE + "\n\n")
    assert "Segment caption" not in call["prompt"]
    assert call["n_images"] == 1 and call["schema"] is not None and call["t"] == 7.0


def test_mixin_default_is_unchanged_when_prompt_is_none() -> None:
    seam = _Seam()
    seam.judge(_request(None))
    assert seam.calls[0]["prompt"].startswith(PREVIOUS_DEFAULT_PROMPT + "\n\n")


def test_override_skips_the_default_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(request: JudgeRequest) -> str:
        raise AssertionError("the default prompt must not be built for an override")

    monkeypatch.setattr(_generative, "build_judge_prompt", boom)
    seam = _Seam()
    seam.judge(_request(OVERRIDE))
    assert seam.calls[0]["prompt"].startswith(OVERRIDE)


# ----------------------------------------------------------------------------- hf_local
@pytest.mark.parametrize(
    ("prompt", "expected"), [(OVERRIDE, OVERRIDE), (None, PREVIOUS_DEFAULT_PROMPT)]
)
def test_hf_local_judge_prompt(
    monkeypatch: pytest.MonkeyPatch, prompt: str | None, expected: str
) -> None:
    gen, proc, _, _ = hf_generator(monkeypatch, "judge", reply='{"grade": 2, "rationale": "ok"}')
    assert gen.judge(_request(prompt)).grade == 2  # text-only judge (causal_lm)
    messages, _ = proc.chat[0]
    text = str(messages[0]["content"])
    assert expected in text and text.index(expected) <= 1  # verbatim at the start of the message


# ----------------------------------------------------------------------------- ollama
def _ollama_content(prompt: str | None) -> str:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _chat('{"grade": 4, "rationale": "match"}')

    verdict = ollama_gen(handler, "judge").judge(_request(prompt, frames=(_frame(),)))
    assert verdict.grade == 4
    message = seen[0]["messages"][0]
    assert len(message["images"]) == 1
    return str(message["content"])


def test_ollama_override_is_the_message_content_prefix() -> None:
    assert _ollama_content(OVERRIDE).startswith(OVERRIDE + "\n\n")


def test_ollama_default_is_unchanged() -> None:
    assert _ollama_content(None).startswith(PREVIOUS_DEFAULT_PROMPT + "\n\n")


# ----------------------------------------------------------------------------- mock
def test_mock_judge_ignores_the_instruction_prompt() -> None:
    plain = MockJudge().judge(_request(None))
    assert MockJudge().judge(_request(OVERRIDE)) == plain  # prompt is instructions, not evidence


# ----------------------------------------------------------------------------- cache-key hashing
def _key(request: JudgeRequest) -> str:
    digest = hashlib.sha256(resolve_judge_prompt(request).encode("utf-8")).hexdigest()
    return make_cache_key("gemini_api", "m", digest, (), {"schema": "JudgeVerdict"})


def test_cache_key_differs_per_prompt_and_matches_the_override_hash() -> None:
    assert _key(_request(OVERRIDE)) != _key(_request(None))
    assert _key(_request("other prompt")) != _key(_request(OVERRIDE))
    assert _key(_request(OVERRIDE)) == _key(_request(OVERRIDE))
    digest = hashlib.sha256(OVERRIDE.encode("utf-8")).hexdigest()
    assert _key(_request(OVERRIDE)) == make_cache_key(
        "gemini_api", "m", digest, (), {"schema": "JudgeVerdict"}
    )
