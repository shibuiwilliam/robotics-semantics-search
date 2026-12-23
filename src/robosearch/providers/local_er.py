"""Local embodied reasoner: the pinned Qwen2-VL-2B baseline of ER-Sim-Bench (ADR-0023 D-1, D-6).

Serves the task ``er_baseline`` (tier ``local``, provider ``mlx_local``, a pinned ``revision``,
never ``api``, no budget). It is the on-device comparison row of ER-Sim-Bench and never spends
money: every call reports a zero-cost :class:`Usage` (``cost_usd == 0``, no tokens counted).

It reuses the whole loading and generation machinery of :class:`MlxGenerator` (lazy ``mlx_vlm``
import, local snapshot only and never a download, one worker thread, greedy ``temperature=0``
decoding, ``timeout_sec`` polled between tokens), forced to ``model_class="vlm"``. A model whose
weights are absent raises the same ``ProviderUnavailableError`` as every other local provider.

The answer contract is the one of the API provider (``GeminiRobotics``): the whole text must be one
JSON object (a fenced block is accepted, prose around it is not), validated by
``schemas.er.parse_er_json``, and every ``*_frame`` field must name a label that was sent
(invariant 2). An invalid answer is retried up to ``max_retries`` times with a corrective prompt
(greedy decoding would return the same text for an unchanged prompt) and then raises
``StructuredOutputError``; the baseline is free, so a retry costs time only. There is no grammar
constrained decoding in ``mlx-vlm``: the schema travels in the prompt and the answer is validated.

Limits of the baseline (reported as ``ProviderError``, the bench runner scores them as failures):
no video input (``ERRequest.video``), no tools, ``thinking_level`` and ``repeat`` are ignored
(decoding is deterministic, so a repeat is identical). Qwen2-VL via ``mlx-vlm`` places all images
before the text, so the labelled frame list is written into the prompt text, in send order.

Task ``extra`` keys: those of ``MlxGenerator`` (``max_new_tokens`` is the upper bound of
``ERRequest.max_output_tokens``; default 1024, ``allow_download``). ``model_class`` must be ``vlm``.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from robosearch.providers._extra import extra_int
from robosearch.providers.base import ERRequest, StructuredResult, Usage
from robosearch.providers.mlx_local import MlxGenerator
from robosearch.schemas.er import gemini_response_schema, parse_er_json
from robosearch.schemas.errors import ProviderError, StructuredOutputError
from robosearch.settings import ProviderTaskConfig

__all__ = ["LocalEmbodiedReasoner"]

_MAX_RAW_KEPT: Final = 2000  # characters of a raw answer kept in an error or a corrective prompt
_DEFAULT_MAX_NEW_TOKENS: Final = 1024
_FRAME_FIELD: Final[re.Pattern[str]] = re.compile(r".*_frame$")
_TWO_VIEW_LABEL: Final[re.Pattern[str]] = re.compile(r"F[0-9]{2}[A-Z]")


def _allowed_labels(sent: Sequence[str]) -> frozenset[str]:
    """Labels an answer may name: the sent ones, plus ``F07`` for a two-view ``F07T``."""
    allowed = set(sent)
    allowed.update(label[:-1] for label in sent if _TWO_VIEW_LABEL.fullmatch(label))
    return frozenset(allowed)


def _check_frame_labels(value: BaseModel, sent: Sequence[str], text: str) -> None:
    """An answer may name only labels that were sent; an unknown label is an invalid answer.

    Same rule as the API provider (``gemini_robotics._check_frame_labels``, private there).
    """
    if not sent:
        return
    allowed = _allowed_labels(sent)
    bad = [
        f"{name}: label {field_value} was not sent"
        for name, field_value in value.model_dump(mode="json").items()
        if _FRAME_FIELD.fullmatch(name)
        and isinstance(field_value, str)
        and field_value not in allowed
    ]
    if bad:
        raise StructuredOutputError(
            f"answer is not a valid {type(value).__name__}",
            attempts=1,
            last_raw_output=text[:_MAX_RAW_KEPT],
            validation_errors=bad,
        )


def _build_prompt(request: ERRequest, schema: type[BaseModel]) -> str:
    """System instruction, the labelled frame list (send order), the task prompt, the schema."""
    parts: list[str] = []
    if request.system_instruction is not None:
        parts.append(request.system_instruction)
    if request.frames:
        listing = "\n".join(frame.text for frame in request.frames)
        parts.append(f"The {len(request.frames)} images above are, in order:\n{listing}")
    parts.append(request.prompt)
    hint = json.dumps(gemini_response_schema(schema), sort_keys=True)
    parts.append(
        "Respond with ONE JSON object only (no prose, no markdown) that validates against this "
        f"JSON schema:\n{hint}"
    )
    return "\n\n".join(parts)


def _corrective_prompt(base: str, previous: str, errors: Sequence[str]) -> str:
    joined = "; ".join(errors) if errors else "invalid answer"
    return (
        f"{base}\n\nYour previous answer was invalid ({joined}):\n{previous[:_MAX_RAW_KEPT]}\n"
        "Reply again with ONE corrected JSON object only."
    )


class LocalEmbodiedReasoner(MlxGenerator):
    """``EmbodiedReasoner`` over the pinned ``mlx_local`` Qwen2-VL-2B (task ``er_baseline``).

    Thread safe: calls are serialised by a lock (the per-call token cap is set on the instance),
    on top of the single MLX worker thread of the base class.
    """

    def __init__(self, cfg: ProviderTaskConfig, *, task: str = "er_baseline") -> None:
        super().__init__(cfg, task=task)
        if self._model_class != "vlm" and "model_class" in self._extra:
            raise ValueError(f"{task}: the embodied reasoner needs extra.model_class=vlm")
        self._model_class = "vlm"
        self._max_new_tokens_cap = extra_int(self._extra, "max_new_tokens", _DEFAULT_MAX_NEW_TOKENS)
        self._call_lock = threading.Lock()

    def _complete_capped(
        self,
        prompt: str,
        images: Sequence[NDArray[np.uint8]],
        *,
        cap: int,
        timeout_sec: float | None,
    ) -> str:
        with self._call_lock:
            self._max_new_tokens = cap
            return self._complete(prompt, images, json_schema=None, timeout_sec=timeout_sec)

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        """Validated ``schema`` answer; see the module docstring for the contract and limits."""
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if request.video is not None:
            raise ProviderError(f"{self._task}: the local baseline cannot read video requests")
        if request.tools:
            raise ProviderError(f"{self._task}: the local baseline has no tools")
        images = tuple(frame.image for frame in request.frames)
        labels = [frame.label for frame in request.frames]
        cap = min(request.max_output_tokens, self._max_new_tokens_cap)
        base = _build_prompt(request, schema)
        current = base
        attempts = max_retries + 1
        last_raw = ""
        errors: tuple[str, ...] = ()
        for attempt in range(1, attempts + 1):
            last_raw = self._complete_capped(current, images, cap=cap, timeout_sec=timeout_sec)
            try:
                value = parse_er_json(last_raw, schema)
                _check_frame_labels(value, labels, last_raw)
            except StructuredOutputError as exc:
                errors = exc.validation_errors
                current = _corrective_prompt(base, last_raw, errors)
                continue
            return StructuredResult(value=value, usage=_free_usage(attempts_made=attempt))
        raise StructuredOutputError(
            f"{self.info.provider} output did not validate against {schema.__name__} "
            f"after {attempts} attempt(s)",
            attempts=attempts,
            last_raw_output=last_raw[:_MAX_RAW_KEPT],
            validation_errors=errors,
        )


def _free_usage(*, attempts_made: int) -> Usage:
    """Zero-cost usage of the local baseline: calls are counted, tokens and money are not."""
    return Usage(calls=attempts_made, input_tokens=0, output_tokens=0, cost_usd=0.0, cached=False)
