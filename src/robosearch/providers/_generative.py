"""Shared logic of the local generative providers (private): JSON extraction + retry loop,
caption/judge prompts, and the :class:`GenerativeMixin` that turns one raw ``_complete`` call into
the ``StructuredLLM`` / ``Captioner`` / ``Judge`` Protocols.

Backends (``hf_local``, ``mlx_local``, ``ollama``) implement only ``_complete``: one greedy,
deterministic text completion with optional images and an optional JSON schema hint.
Local providers never spend money, so every ``usage`` is ``None`` and no ``UsageSink`` is used.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field, ValidationError

from robosearch.providers.base import (
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    JudgeRequest,
    JudgeVerdict,
    PhysicsFacts,
    ProviderInfo,
    StructuredOutputError,
    StructuredResult,
)
from robosearch.schemas.errors import ProviderError

__all__ = [
    "Deadline",
    "GenerativeMixin",
    "build_caption_prompt",
    "build_judge_prompt",
    "extract_json_object",
    "resolve_caption_prompt",
    "resolve_judge_prompt",
]

_MAX_RAW_KEPT: Final = 2000  # characters of the last raw output kept on StructuredOutputError


class Deadline:
    """Wall-clock budget of one attempt; ``None`` means unlimited."""

    def __init__(self, timeout_sec: float | None) -> None:
        if timeout_sec is not None and not timeout_sec > 0.0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}")
        self.timeout_sec = timeout_sec
        self._end = None if timeout_sec is None else time.monotonic() + timeout_sec

    def expired(self) -> bool:
        return self._end is not None and time.monotonic() >= self._end

    def remaining(self) -> float | None:
        return None if self._end is None else max(0.0, self._end - time.monotonic())


# ----------------------------------------------------------------------------- JSON extraction
def extract_json_object(text: str) -> str | None:
    """Return the first balanced top-level JSON object found in ``text`` (or ``None``).

    Tolerates markdown fences and prose around the object. String literals are honoured, so
    braces inside strings do not confuse the scan. Only syntactic balance is checked here;
    ``json.loads`` / pydantic do the validation.
    """
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        json.loads(candidate)
                    except ValueError:
                        break  # not valid JSON: try the next opening brace
                    return candidate
        start = text.find("{", start + 1)
    return None


def _schema_hint(schema: type[BaseModel]) -> dict[str, Any]:
    return schema.model_json_schema()


def _structured_prompt(prompt: str, schema: type[BaseModel]) -> str:
    return (
        f"{prompt}\n\n"
        "Respond with ONE JSON object only (no prose, no markdown) that validates against this "
        f"JSON schema:\n{json.dumps(_schema_hint(schema), sort_keys=True)}"
    )


def _corrective_prompt(base: str, previous: str, errors: Sequence[str]) -> str:
    shown = previous[:_MAX_RAW_KEPT]
    joined = "; ".join(errors) if errors else "no JSON object found"
    return (
        f"{base}\n\nYour previous answer was invalid ({joined}):\n{shown}\n"
        "Reply again with ONE corrected JSON object only."
    )


# ----------------------------------------------------------------------------- prompts
def _facts_lines(facts: PhysicsFacts) -> str:
    entities = ", ".join(facts.mjcf_entities) if facts.mjcf_entities else "none listed"
    events = facts.event_sequence_tokens or "none"
    return (
        f"- robot: {facts.robot_model}\n"
        f"- scene entities: {entities}\n"
        f"- physics events in time order: {events}\n"
        f"- peak contact force: {facts.peak_contact_force_n:.1f} N\n"
        f"- task success: {'yes' if facts.task_success else 'no'}"
    )


def build_caption_prompt(request: CaptionRequest) -> str:
    """Prompt of the VLM captioner: keyframes plus the physics facts to stay consistent with."""
    times = ", ".join(f"{t:.2f}s" for t in request.timestamps_sec)
    language = {"en": "English", "ja": "Japanese"}.get(request.language.lower()[:2], "English")
    return (
        f"These {len(request.frames)} images are keyframes of one robot manipulation segment, "
        f"taken at {times}. Write a concise caption (one or two sentences) in {language} "
        "describing what the robot does and what happens to the objects. The caption MUST be "
        "consistent with these ground-truth physics facts and must not contradict them:\n"
        f"{_facts_lines(request.facts)}\nOutput only the caption text."
    )


def resolve_caption_prompt(request: CaptionRequest) -> str:
    """The prompt a captioner actually sends (ADR-0004).

    ``request.prompt`` REPLACES the default fact-injected prompt and is used verbatim (no
    stripping, formatting or fact injection); ``None`` falls back to
    :func:`build_caption_prompt`. This is the text any API-tier provider must hash into its
    response-cache key ``(provider, model, prompt_hash, image_hashes)``.
    """
    return request.prompt if request.prompt is not None else build_caption_prompt(request)


class _JudgeAnswer(BaseModel):
    grade: int = Field(ge=0, le=4)
    rationale: str = ""


def build_judge_prompt(request: JudgeRequest) -> str:
    facts = "" if request.facts is None else f"\nGround-truth facts:\n{_facts_lines(request.facts)}"
    return (
        "You grade how relevant a robot-simulation segment is to a search query.\n"
        f"Query: {request.query}\nSegment caption: {request.candidate_caption}{facts}\n"
        "Grade from 0 (irrelevant) to 4 (perfect match) as an integer and give a one-sentence "
        'rationale. Reply as JSON: {"grade": <0-4>, "rationale": "<text>"}.'
    )


def resolve_judge_prompt(request: JudgeRequest) -> str:
    """The prompt a judge actually sends (ADR-0004, update P3-05f1).

    ``request.prompt`` REPLACES the default judge prompt and is used verbatim (no stripping,
    formatting or fact injection); ``None`` falls back to :func:`build_judge_prompt`. This is the
    text any API-tier provider must hash into its response-cache key
    ``(provider, model, prompt_hash, image_hashes)``.
    """
    return request.prompt if request.prompt is not None else build_judge_prompt(request)


# ----------------------------------------------------------------------------- mixin
class GenerativeMixin(ClosableProviderMixin):
    """``StructuredLLM`` + ``Captioner`` + ``Judge`` on top of a backend ``_complete``.

    Subclasses provide ``info`` and ``_complete``. A provider instance serves exactly one
    configured task (``info.task``) but implements all three call shapes so the factory needs
    no per-task class.
    """

    @property
    def info(self) -> ProviderInfo:  # pragma: no cover - overridden
        raise NotImplementedError

    def _complete(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        json_schema: Mapping[str, Any] | None,
        timeout_sec: float | None,
    ) -> str:  # pragma: no cover - overridden
        """One deterministic completion. A timeout raises ``ProviderUnavailableError``."""
        raise NotImplementedError

    # -- StructuredLLM
    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        return self._generate_json(prompt, schema, (), max_retries, timeout_sec)

    def _generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        images: Sequence[NDArray[np.uint8]],
        max_retries: int,
        timeout_sec: float | None,
    ) -> StructuredResult[T]:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        base = _structured_prompt(prompt, schema)
        current = base
        last_raw = ""
        errors: list[str] = []
        attempts = max_retries + 1
        hint = _schema_hint(schema)
        for _ in range(attempts):
            raw = self._complete(current, images, json_schema=hint, timeout_sec=timeout_sec)
            last_raw = raw
            candidate = extract_json_object(raw)
            if candidate is None:
                errors = ["no JSON object in the output"]
            else:
                try:
                    return StructuredResult(value=schema.model_validate_json(candidate), usage=None)
                except ValidationError as exc:
                    errors = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
            current = _corrective_prompt(base, raw, errors)
        raise StructuredOutputError(
            f"{self.info.provider} output did not validate against {schema.__name__} "
            f"after {attempts} attempt(s)",
            attempts=attempts,
            last_raw_output=last_raw[:_MAX_RAW_KEPT],
            validation_errors=errors,
        )

    # -- Captioner
    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        text = self._complete(
            resolve_caption_prompt(request),
            request.frames,
            json_schema=None,
            timeout_sec=timeout_sec,
        ).strip()
        if not text:
            raise ProviderError(f"{self.info.provider} returned an empty caption")
        language = "ja" if request.language.lower().startswith("ja") else "en"
        return CaptionResult(text=text, language=language, model=self.info, usage=None)

    # -- Judge
    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        result = self._generate_json(
            resolve_judge_prompt(request), _JudgeAnswer, request.frames, 2, timeout_sec
        )
        answer = result.value
        return JudgeVerdict(grade=answer.grade, rationale=answer.rationale.strip(), usage=None)
