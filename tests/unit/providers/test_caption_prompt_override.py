"""``CaptionRequest.prompt`` is honoured by every captioner path (ADR-0004, task P2-05f1).

The override reaches the backend seam VERBATIM (never fact-injected, never reformatted); with
``prompt=None`` the default fact-injected prompt is byte-identical to the pre-override text.
Backends are exercised through the fakes of their own unit tests (no model, no network).
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.providers import _generative
from robosearch.providers._generative import (
    GenerativeMixin,
    build_caption_prompt,
    resolve_caption_prompt,
)
from robosearch.providers.base import CaptionRequest, PhysicsFacts, ProviderInfo, Tier
from tests.unit.providers.test_hf_local import _generator as hf_generator
from tests.unit.providers.test_mlx_local import _gen as mlx_gen
from tests.unit.providers.test_mlx_local import install_mlx
from tests.unit.providers.test_ollama import _chat
from tests.unit.providers.test_ollama import _gen as ollama_gen

pytestmark = pytest.mark.unit

# Deliberately hostile to any formatting/injection step: braces, newlines, facts-like words.
OVERRIDE = (
    "Describe the {robot} clip in <=60 words.\n  Facts: robot=UR5e; events=none; "
    "peak force 12.0 N; success=no.\n\tOutput only the caption.  "
)

# The exact prompt of ``build_caption_prompt`` before the override existed (ADR-0004 prompt A).
PREVIOUS_DEFAULT_PROMPT = (
    "These 2 images are keyframes of one robot manipulation segment, taken at 0.00s, 0.50s. "
    "Write a concise caption (one or two sentences) in English describing what the robot does "
    "and what happens to the objects. The caption MUST be consistent with these ground-truth "
    "physics facts and must not contradict them:\n"
    "- robot: franka\n"
    "- scene entities: none listed\n"
    "- physics events in time order: none\n"
    "- peak contact force: 3.0 N\n"
    "- task success: yes\n"
    "Output only the caption text."
)


def _frame(value: int = 1) -> NDArray[np.uint8]:
    return np.full((6, 8, 3), value, dtype=np.uint8)


def _request(prompt: str | None = None, language: str = "en") -> CaptionRequest:
    facts = PhysicsFacts(robot_model="franka", peak_contact_force_n=3.0, task_success=True)
    return CaptionRequest(
        frames=(_frame(1), _frame(2)),
        timestamps_sec=(0.0, 0.5),
        facts=facts,
        language=language,
        prompt=prompt,
    )


# ----------------------------------------------------------------------------- the helper
def test_default_prompt_is_byte_identical_to_the_previous_text() -> None:
    assert build_caption_prompt(_request()) == PREVIOUS_DEFAULT_PROMPT
    assert resolve_caption_prompt(_request()) == PREVIOUS_DEFAULT_PROMPT


def test_resolve_returns_the_override_verbatim() -> None:
    assert resolve_caption_prompt(_request(OVERRIDE)) == OVERRIDE  # incl. whitespace/braces
    # the default builder is independent of the override and still fact-injects
    assert build_caption_prompt(_request(OVERRIDE)) == PREVIOUS_DEFAULT_PROMPT


def test_resolve_does_not_depend_on_language_when_overridden() -> None:
    assert resolve_caption_prompt(_request(OVERRIDE, language="ja")) == OVERRIDE
    assert "Japanese" in resolve_caption_prompt(_request(None, language="ja"))


# ----------------------------------------------------------------------------- the mixin seam
class _Seam(GenerativeMixin):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            tier=Tier.LOCAL, provider="seam", model="m", revision=None, task="captioner"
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
        return " a caption "


def test_mixin_passes_the_override_to_complete_verbatim() -> None:
    seam = _Seam()
    result = seam.caption(_request(OVERRIDE), timeout_sec=7.0)
    assert result.text == "a caption"
    (call,) = seam.calls
    assert call["prompt"] == OVERRIDE  # not fact-injected, not stripped
    assert call["n_images"] == 2 and call["schema"] is None and call["t"] == 7.0


def test_mixin_default_is_unchanged_when_prompt_is_none() -> None:
    seam = _Seam()
    seam.caption(_request(None))
    assert seam.calls[0]["prompt"] == PREVIOUS_DEFAULT_PROMPT


def test_override_skips_the_default_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(request: CaptionRequest) -> str:
        raise AssertionError("the default prompt must not be built for an override")

    monkeypatch.setattr(_generative, "build_caption_prompt", boom)
    seam = _Seam()
    seam.caption(_request(OVERRIDE))
    assert seam.calls[0]["prompt"] == OVERRIDE


def test_result_language_still_follows_the_request() -> None:
    assert _Seam().caption(_request(OVERRIDE, language="ja")).language == "ja"
    assert _Seam().caption(_request(OVERRIDE)).language == "en"


# ----------------------------------------------------------------------------- hf_local
def _hf_text(proc: Any) -> str:
    messages, _ = proc.chat[0]
    content = messages[0]["content"]
    assert [c["type"] for c in content] == ["image", "image", "text"]  # frames still sent
    return str(content[-1]["text"])


@pytest.mark.parametrize(("prompt", "expected"), [(OVERRIDE, OVERRIDE), (None, None)])
def test_hf_local_vlm_prompt(
    monkeypatch: pytest.MonkeyPatch, prompt: str | None, expected: str | None
) -> None:
    gen, proc, _, _ = hf_generator(monkeypatch, "captioner")
    assert gen.caption(_request(prompt), timeout_sec=30.0).text == "a caption"
    assert _hf_text(proc) == (PREVIOUS_DEFAULT_PROMPT if expected is None else expected)


# ----------------------------------------------------------------------------- mlx_local
def _record_vlm_template(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Wrap the fake ``mlx_vlm.apply_chat_template`` to capture the full prompt text."""
    mlx_vlm: Any = sys.modules["mlx_vlm"]  # the fake module installed by install_mlx

    seen: list[tuple[str, int]] = []
    original = mlx_vlm.apply_chat_template

    def spy(processor: Any, config: Any, prompt: str, num_images: int) -> str:
        seen.append((prompt, num_images))
        return str(original(processor, config, prompt, num_images=num_images))

    monkeypatch.setattr(mlx_vlm, "apply_chat_template", spy)
    return seen


@pytest.mark.parametrize(("prompt", "expected"), [(OVERRIDE, OVERRIDE), (None, None)])
def test_mlx_vlm_route_prompt(
    monkeypatch: pytest.MonkeyPatch, prompt: str | None, expected: str | None
) -> None:
    rec = install_mlx(monkeypatch, words=("The arm ", "lifts."))
    seen = _record_vlm_template(monkeypatch)
    with mlx_gen("captioner", max_new_tokens=33) as gen:
        result = gen.caption(_request(prompt), timeout_sec=30)
    assert result.text == "The arm lifts."
    assert seen == [(PREVIOUS_DEFAULT_PROMPT if expected is None else expected, 2)]
    call = rec.vlm_calls[0]  # frames, max_tokens and temperature are handled as before
    assert len(call["image"]) == 2 and call["max_tokens"] == 33 and call["temperature"] == 0.0


# ----------------------------------------------------------------------------- ollama
def _ollama_content(prompt: str | None) -> str:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return _chat("The arm lifts the cube.")

    result = ollama_gen(handler, "captioner").caption(_request(prompt))
    assert result.text == "The arm lifts the cube."
    message = seen[0]["messages"][0]
    assert len(message["images"]) == 2 and "format" not in seen[0]  # frames still sent
    return str(message["content"])


def test_ollama_override_is_the_message_content_verbatim() -> None:
    assert _ollama_content(OVERRIDE) == OVERRIDE


def test_ollama_default_is_unchanged() -> None:
    assert _ollama_content(None) == PREVIOUS_DEFAULT_PROMPT


# ----------------------------------------------------------------------------- cache-key hashing
def test_resolved_prompt_is_the_text_to_hash_for_api_cache_keys() -> None:
    """No API provider exists yet; the helper is what one must hash (distinct per prompt)."""
    import hashlib

    def digest(request: CaptionRequest) -> str:
        return hashlib.sha256(resolve_caption_prompt(request).encode("utf-8")).hexdigest()

    assert digest(_request(OVERRIDE)) == hashlib.sha256(OVERRIDE.encode("utf-8")).hexdigest()
    assert digest(_request(OVERRIDE)) != digest(_request(None))
    assert digest(_request("other prompt")) != digest(_request(OVERRIDE))
