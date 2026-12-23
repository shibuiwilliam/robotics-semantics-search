"""Guarded Gemini Robotics ER 2 provider over the Interactions API (ADR-0023 D-1, D-5, D-6, D-8).

Layer 2 module: imports ``robosearch.schemas``, ``robosearch.settings``, its provider siblings
(``api_guard``, ``base``, ``_generative``, ``_images``) and numpy / pydantic / yaml only. The
``google-genai`` SDK (the ``api`` extra) is NEVER imported statically: the real client is obtained
lazily through ``importlib.import_module("google.genai")`` behind an injectable factory, and only
when a paid request is actually about to be sent (a cache hit, a dry run and a guard refusal never
need the SDK or the key). Tests inject a fake client.

One class, :class:`GeminiRobotics`, implements :class:`~robosearch.providers.base.EmbodiedReasoner`,
:class:`~robosearch.providers.base.Judge` and :class:`~robosearch.providers.base.Captioner`; it
serves exactly one configured task (``info.task``). It is built ONLY from an ``api`` row and a
:class:`~robosearch.providers.api_guard.ApiGuard` (``build_gemini_robotics``); the provider factory
still refuses the api tier.

Request design (D-1)
--------------------
Every request has ``store=False``, an explicit ``thinking_level`` and ``max_output_tokens`` (thought
tokens included) and a JSON-schema ``response_format`` built by ``gemini_response_schema``. The only
tool is ``code_execution`` and only when :attr:`ERRequest.tools` asks for it; Google Search is
never sent. Frames travel as ``[<label text>, <image>]`` pairs, the prompt text last. The same
logical request is built by :func:`build_request` for the interactive path and (later, P7-F3) for
the batch path, so both give the same cache key (:func:`request_cache_key`).

Cache key (D-6)
---------------
``CacheKeyParts(prompt_sha256, image_sha256s, params)``: ``prompt_sha256`` is the sha256 of the
canonical JSON of the system instruction, the prompt, the schema sha256 and the frame label texts
(``F07 t=3.500s``: the same pixels with another label or time are another question);
``image_sha256s`` are the ``ERFrame.image_sha256`` values in send order (or the sha256 of the MP4
bytes); ``params`` hold the model id, thinking level, output cap, schema sha256, tools, repeat,
media kind and ``store=false``. Nothing about the transport (inline versus uploaded) or the
endpoint (Interactions versus batch) enters the key, and the API key never does.

Errors (D-6 taxonomy)
---------------------
Every attempt is ONE ``ApiGuard.call``. A failed attempt that was not billed raises a plain
exception out of ``fn`` (the guard releases the reservation; nothing is charged):
400 ``GeminiInvalidRequestError``; 401/403 ``GeminiAuthError`` ("restrict the API key in AI
Studio"); 404 ``GeminiModelRetiredError``; 429 ``GeminiRateLimitedError`` and 5xx / network timeout
``GeminiTransientError`` are retried (at most 4 attempts, waits 2, 4, 8 s plus up to 25 % jitter
from a generator seeded by the request key, ``Retry-After`` honoured up to 60 s). Status
``incomplete`` is a ``GeminiIncompleteError`` (a ``PaidCallError``: usage recorded, not cached, not
retried). A payload that fails the schema or a code check (prose, bad label, rationale above 10
words, out-of-range coordinate) is a ``StructuredOutputError`` from the guard's ``parse``: usage
recorded, payload not cached, retried up to ``max_retries`` times with a paid, recorded attempt
each. A safety block is a ``GeminiBlockedError`` (a ``GeminiPaidBlockedError`` when usage was
reported). A ledger that cannot be written raises ``ProviderUnavailableError`` before anything is
sent. :func:`error_class_of` maps an exception to the record's ``ERErrorClass`` and
:func:`run_must_stop` says whether the whole run has to stop.

Agent turns (ADR-0023 A-20, A-21; task ``er_agent``)
-------------------------------------------------
:meth:`GeminiRobotics.agent_turn` implements :class:`~robosearch.providers.base.ERAgentReasoner`:
function calling over the same Interactions endpoint, stateless (``store=False``, the whole history
is resent every turn), declarations built from
:class:`~robosearch.providers.base.ERToolDeclaration`, no ``response_format`` (a structured answer
is never mixed with function calling), no Google Search.
A ``thought_signature`` is stored on the turn and sent back UNCHANGED in the next request. One guard
call per attempt, the same transport retries and error taxonomy as the other calls; the cache key
covers provider, model, system text, every message (frames by image hash), the declarations'
``schema_sha256``, the caps and the thinking level, so the same history is a cache hit. A call whose
tool is unknown or whose arguments fail the tool's argument model is NOT an exception: the turn is
returned (cached, usage recorded) with ``invalid_reason`` set and the loop records a failed turn.
A provider failure of one turn that ``run_must_stop`` does not stop (incomplete, blocked, paid
transient, invalid request, rate limit or transient failure after the last attempt) is returned the
same way, with ``invalid_reason = "provider_error: <error_class>"`` (``PROVIDER_ERROR_PREFIX``); a
PAID one is cached under the request key, so a resume never pays for the same history again.

SDK surface (risk R-28)
-----------------------
The request and response spellings were verified OFFLINE against ``google-genai`` 3.6.1 (the SDK
source and a fake httpx transport, ``tests/unit/providers/test_gemini_sdk_surface.py``):
``max_output_tokens`` and ``thinking_level`` live in ``generation_config``; ``automatic_continuation
=False`` is passed on EVERY ``create`` call (the SDK default resumes decoding across billed hops);
``input`` is a list of steps (``user_input`` with ``text`` / ``image`` / ``video`` content,
``thought`` with ``signature``, ``model_output``, ``function_call``, ``function_result``); the
response carries ``steps`` (not ``outputs``) and ``usage.total_*_tokens``. What no offline check can
confirm (server behaviour: acceptance of the stateless history resend with thought signatures, the
``requires_action`` status of a function-calling turn, token accounting of thought tokens) is
listed in ADR-0023 and checked by the paid pilot (``P7-E5a``).

Key handling
------------
The key is read only through ``Settings.gemini_api_key`` (a ``SecretStr``) when the real client is
built; error text from the SDK is scrubbed of it (and of ``AIza...`` shaped tokens) and the
original exception is never chained, so it appears in no log, ledger, cache file or traceback.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import logging
import math
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Final, Literal, Protocol, cast, runtime_checkable

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, Field, JsonValue, field_validator

from robosearch.providers._agent_checks import (
    NO_TOOL_CALL_REASON,
    PROVIDER_ERROR_PREFIX,
    check_agent_call,
)
from robosearch.providers._generative import resolve_caption_prompt, resolve_judge_prompt
from robosearch.providers._images import encode_png
from robosearch.providers.api_guard import (
    ApiGuard,
    CacheKeyParts,
    DryRunEstimate,
    GuardedResult,
    JsonDict,
    PaidCallError,
    make_cache_key,
)
from robosearch.providers.base import (
    ER_TOOLS,
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    ERAgentMessage,
    ERAgentRequest,
    ERAgentTurn,
    ERRequest,
    ERToolCall,
    JudgeRequest,
    JudgeVerdict,
    ProviderInfo,
    StructuredResult,
    Usage,
)
from robosearch.providers.mock_er import agent_response_text  # the shared response-text helper
from robosearch.schemas.er import (
    ERErrorClass,
    ERJudgeAnswer,
    canonical_json_bytes,
    er_schemas_sha256,
    gemini_response_schema,
    parse_er_json,
)
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.settings import PROVIDER_TASKS, ProviderTaskConfig, Settings, Tier

__all__ = [
    "AUTOMATIC_CONTINUATION_OFF",
    "BACKOFF_BASE_SEC",
    "GEMINI_PROVIDER",
    "JITTER_FRACTION",
    "JUDGE_SYSTEM_INSTRUCTION",
    "MAX_TRANSPORT_ATTEMPTS",
    "RETRY_AFTER_CAP_SEC",
    "AgentTokenEstimator",
    "ClientFactory",
    "ERCallResult",
    "GeminiAuthError",
    "GeminiBlockedError",
    "GeminiDryRunError",
    "GeminiError",
    "GeminiIncompleteError",
    "GeminiInvalidRequestError",
    "GeminiModelRetiredError",
    "GeminiPaidBlockedError",
    "GeminiPaidError",
    "GeminiPaidTransientError",
    "GeminiPaidUnknownError",
    "GeminiRateLimitedError",
    "GeminiRequest",
    "GeminiRetryableError",
    "GeminiRobotics",
    "GeminiTransientError",
    "GeminiUnknownError",
    "GenAIClient",
    "GenAIInteractions",
    "RequestPart",
    "TokenConfig",
    "TokenEstimator",
    "agent_cache_key_parts",
    "agent_interaction_kwargs",
    "agent_request_cache_key",
    "build_gemini_robotics",
    "build_request",
    "build_request_from_parts",
    "default_token_config_path",
    "error_class_of",
    "image_sha256",
    "is_api_key_rejection",
    "load_token_config",
    "make_response_payload",
    "request_cache_key",
    "run_must_stop",
    "scrub_message",
    "sdk_http_options",
]

_log = logging.getLogger(__name__)

GEMINI_PROVIDER: Final[str] = "gemini_api"
JUDGE_SYSTEM_INSTRUCTION: Final[str] = "Be precise. Reply with ONLY the JSON."
"""System instruction of the judge and captioner adapters (ADR-0023 D-8)."""

AUTOMATIC_CONTINUATION_OFF: Final[bool] = False
"""``automatic_continuation`` of every ``interactions.create`` call. The SDK default is ``True``:
it resumes decoding across hops whenever the per-request decode limit is hit and EACH HOP IS BILLED
(input tokens are re-prefilled and summed). The guard budgets exactly one call at the configured
cap, so it is always switched off; a ``requires_continuation`` answer is an incomplete outcome."""

MAX_TRANSPORT_ATTEMPTS: Final[int] = 4
BACKOFF_BASE_SEC: Final[tuple[float, ...]] = (2.0, 4.0, 8.0)
JITTER_FRACTION: Final[float] = 0.25
RETRY_AFTER_CAP_SEC: Final[float] = 60.0
DEFAULT_REQUEST_TIMEOUT_SEC: Final[float] = 120.0
DEFAULT_THINKING_LEVEL: Final = "low"
THINKING_LEVELS: Final[tuple[str, ...]] = ("minimal", "low", "medium", "high")
DEFAULT_JUDGE_MAX_OUTPUT_TOKENS: Final[int] = 1024
DEFAULT_CAPTION_MAX_OUTPUT_TOKENS: Final[int] = 1024
UNKNOWN_VIDEO_SEC: Final[float] = 30.0
"""Duration assumed for an MP4 whose length cannot be read (the media endpoint limit, D-11)."""
_MAX_RAW_KEPT: Final[int] = 2000
_MAX_MESSAGE_KEPT: Final[int] = 300

ThinkingLevelName = Literal["minimal", "low", "medium", "high"]
PartKind = Literal["text", "image", "video"]


# =============================================================================== errors
class GeminiError(ProviderError):
    """Base of the provider's own failures; ``error_class`` is the record class of D-6."""

    error_class: ClassVar[ERErrorClass | None] = None
    stops_run: ClassVar[bool] = False


class GeminiInvalidRequestError(GeminiError):
    """400: the request is wrong (unsupported schema keyword, media too large); not retried."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.invalid_request


class GeminiAuthError(GeminiError):
    """401 or 403: unrestricted or wrong key; a configuration error that stops the run."""

    stops_run: ClassVar[bool] = True


class GeminiModelRetiredError(GeminiError, ProviderUnavailableError):
    """404: the model id is retired ("ER rule applies"); stops the run."""

    stops_run: ClassVar[bool] = True


class GeminiRetryableError(GeminiError, ProviderUnavailableError):
    """A failure of one attempt that the retry loop may repeat (429, 5xx, network timeout)."""

    def __init__(
        self, message: str, *, status: int | None = None, retry_after_sec: float | None = None
    ) -> None:
        super().__init__(message)
        self.status: int | None = status
        self.retry_after_sec: float | None = retry_after_sec


class GeminiRateLimitedError(GeminiRetryableError):
    """429 after the last attempt."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.rate_limited


class GeminiTransientError(GeminiRetryableError):
    """500, 503, 504 or a network timeout after the last attempt."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.transient


class GeminiBlockedError(GeminiError):
    """The request was blocked by a safety filter; not retried, nothing billed."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.blocked


class GeminiPaidError(GeminiError, PaidCallError):
    """A failure after the request was billed: the guard records ``usage``; nothing is cached."""


class GeminiIncompleteError(GeminiPaidError):
    """Status ``incomplete``: the output cap was reached; a higher cap is a new partition."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.incomplete


class GeminiPaidBlockedError(GeminiBlockedError, GeminiPaidError):
    """A safety block whose response reported token usage (recorded by the guard)."""


class GeminiPaidTransientError(GeminiPaidError):
    """An interaction that ended ``failed`` / ``cancelled`` / ``requires_action`` AFTER it reported
    token usage: classed ``transient`` but NOT retried (a retry would be paid again); the guard
    records the usage."""

    error_class: ClassVar[ERErrorClass | None] = ERErrorClass.transient


class GeminiUnknownError(GeminiError):
    """A failure of the client that is neither an HTTP status nor a network failure (for example
    an SDK ``TypeError``): nobody knows whether the request was billed, so the run stops."""

    stops_run: ClassVar[bool] = True


class GeminiPaidUnknownError(GeminiUnknownError, GeminiPaidError):
    """A billed response whose shape is not understood (for example an empty ``status`` and no
    text: SDK drift): the guard records ``usage`` and the run stops instead of discarding a paid
    answer on every call until the budget ends."""


class GeminiDryRunError(ProviderError):
    """``reason_json`` was called on a dry-run guard: nothing was sent, ``estimate`` says why."""

    def __init__(self, estimate: DryRunEstimate) -> None:
        super().__init__("dry run: no request was sent; see .estimate")
        self.estimate: DryRunEstimate = estimate


def error_class_of(exc: BaseException) -> ERErrorClass | None:
    """The ``ERRecordItem.error_class`` of a failed item, or ``None`` for a run-stopping error."""
    if isinstance(exc, GeminiError):
        return exc.error_class
    if isinstance(exc, StructuredOutputError):
        return ERErrorClass.invalid_output
    return None


def run_must_stop(exc: BaseException) -> bool:
    """True when the whole run has to stop instead of recording a failed item (D-6).

    Authentication, a retired model, a policy refusal, an exceeded budget, an unusable ledger and
    any failure without a record class (an unknown failure) stop the run; a failed item (invalid
    request, rate limit after the last attempt, transient failure, incomplete, invalid output,
    blocked) is recorded and the run continues.
    """
    if isinstance(exc, GeminiError):
        return exc.stops_run
    if isinstance(exc, (ApiNotAllowedError, BudgetExceededError)):
        return True
    if isinstance(exc, ProviderUnavailableError):
        return True
    return error_class_of(exc) is None  # an unclassifiable failure is never a failed item


# =============================================================================== client Protocols
@runtime_checkable
class GenAIInteractions(Protocol):
    """The slice of ``client.interactions`` that is used."""

    def create(self, **kwargs: Any) -> object: ...


@runtime_checkable
class GenAIClient(Protocol):
    """The slice of ``google.genai.Client`` that is used (typed thin client, SDK never imported)."""

    @property
    def interactions(self) -> GenAIInteractions: ...


ClientFactory = Callable[[], GenAIClient]
"""Builds the client on first use; the default factory imports ``google.genai`` lazily."""


# =============================================================================== token estimator
class TokenEstimator(Protocol):
    """Estimates the input tokens of a request (reservations and dry runs only, D-6)."""

    def estimate_input_tokens(self, request: GeminiRequest) -> int: ...


@runtime_checkable
class AgentTokenEstimator(Protocol):
    """The agent-turn estimate; an estimator without it falls back to the default coefficients."""

    def estimate_agent_input_tokens(self, request: ERAgentRequest) -> int: ...


@dataclass(frozen=True, slots=True)
class TokenConfig:
    """Coefficients of the input-token estimate (``configs/pipeline/er/tokens.yaml``, D-6).

    Image rule (F14): both sides ``<= small_max_side_px``: ``small_tokens``; larger:
    ``crop = clamp(floor(min(W, H) / crop_divisor), crop_min_px, crop_max_px)``,
    ``tiles = ceil(W / crop) * ceil(H / crop)``, ``tokens = tile_tokens * tiles``. Video:
    ``video_tokens_per_sec`` per second (an upper bound). Text: ``chars_per_token`` for the system
    instruction, prompt, frame labels and schema JSON. The sum is multiplied by
    ``input_safety_factor``. The YAML file nests these as ``image.<name>``,
    ``video.tokens_per_sec``,
    ``text.chars_per_token`` and the top-level ``input_safety_factor``; missing keys keep the
    defaults below and unknown keys are ignored.
    """

    small_max_side_px: int = 384
    small_tokens: int = 1075  # MEASURED 2026-12-20 (P7-A5 pilot), 320 x 240 frames
    crop_divisor: float = 1.5
    crop_min_px: int = 256
    crop_max_px: int = 768
    tile_tokens: int = 1075  # not measured above 384 px: equals small_tokens, errs high
    video_tokens_per_sec: float = 65.0  # MEASURED 2026-12-20 (P7-A5 pilot)
    chars_per_token: float = 4.0
    input_safety_factor: float = 1.10
    # ``er_agent`` section (ESTIMATES until the P7-E5a pilot replaces them): the agent loop and
    # the conditional caption and plan runs of ADR-0023 A-21 to A-23.
    agent_tool_declaration_tokens: int = 200
    agent_history_growth_tokens_per_turn: int = 400
    caption_input_tokens: int = 2400
    caption_output_tokens: int = 300
    plan_trajectory_input_tokens: int = 700
    plan_trajectory_output_tokens: int = 500
    plan_point_input_tokens: int = 700
    plan_point_output_tokens: int = 300

    def __post_init__(self) -> None:
        positive_ints = (
            self.small_max_side_px,
            self.small_tokens,
            self.crop_min_px,
            self.crop_max_px,
            self.tile_tokens,
            self.agent_tool_declaration_tokens,
            self.agent_history_growth_tokens_per_turn,
            self.caption_input_tokens,
            self.caption_output_tokens,
            self.plan_trajectory_input_tokens,
            self.plan_trajectory_output_tokens,
            self.plan_point_input_tokens,
            self.plan_point_output_tokens,
        )
        positive_floats = (
            self.crop_divisor,
            self.video_tokens_per_sec,
            self.chars_per_token,
            self.input_safety_factor,
        )
        if any(v <= 0 for v in positive_ints) or any(
            not math.isfinite(v) or v <= 0 for v in positive_floats
        ):
            raise ValueError("every token coefficient must be a positive finite number")
        if self.crop_min_px > self.crop_max_px:
            raise ValueError("crop_min_px must not exceed crop_max_px")

    def image_tokens(self, *, height: int, width: int) -> int:
        if max(height, width) <= self.small_max_side_px:
            return self.small_tokens
        crop = min(
            max(math.floor(min(width, height) / self.crop_divisor), self.crop_min_px),
            self.crop_max_px,
        )
        return self.tile_tokens * math.ceil(width / crop) * math.ceil(height / crop)

    def estimate_input_tokens(self, request: GeminiRequest) -> int:
        media = 0.0
        for part in request.parts:
            if part.kind == "image" and part.image is not None:
                media += self.image_tokens(
                    height=int(part.image.shape[0]), width=int(part.image.shape[1])
                )
            elif part.kind == "video":
                seconds = part.video_duration_sec
                media += (UNKNOWN_VIDEO_SEC if seconds is None else seconds) * (
                    self.video_tokens_per_sec
                )
        text = math.ceil(len(request.text_for_estimate()) / self.chars_per_token)
        return math.ceil((media + text) * self.input_safety_factor)

    def estimate_agent_input_tokens(self, request: ERAgentRequest) -> int:
        """Input tokens of one agent turn: every frame of the whole (resent) history, the text of
        the system instruction, messages, calls and results, ``agent_tool_declaration_tokens`` per
        declared function and ``agent_history_growth_tokens_per_turn`` per earlier model turn
        (signature and call framing), times ``input_safety_factor``."""
        media = 0.0
        chars = len(request.system_instruction)
        model_turns = 0
        for message in request.messages:
            chars += len(message.text)
            if message.role == "model":
                model_turns += 1
            for frame in message.frames:
                chars += len(frame.text)
                media += self.image_tokens(
                    height=int(frame.image.shape[0]), width=int(frame.image.shape[1])
                )
            for call in message.tool_calls:
                chars += len(call.name) + len(call.arguments_json)
            for result in message.tool_results:
                chars += len(result.name) + len(result.text)
        text = math.ceil(chars / self.chars_per_token)
        fixed = (
            len(request.tools) * self.agent_tool_declaration_tokens
            + model_turns * self.agent_history_growth_tokens_per_turn
        )
        return math.ceil((media + text + fixed) * self.input_safety_factor)


def default_token_config_path() -> Path:
    """Repo-root ``configs/pipeline/er/tokens.yaml`` (it may not exist: defaults then apply)."""
    return Path(__file__).resolve().parents[3] / "configs" / "pipeline" / "er" / "tokens.yaml"


def _section(raw: Mapping[str, object], key: str) -> Mapping[str, object]:
    value = raw.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"tokens config: {key!r} must be a mapping")
    return cast("Mapping[str, object]", value)


def load_token_config(path: Path | None = None) -> TokenConfig:
    """Read the token coefficients; a missing file gives the documented defaults (D-6)."""
    target = path if path is not None else default_token_config_path()
    if not target.is_file():
        return TokenConfig()
    loaded: object = yaml.safe_load(target.read_text(encoding="utf-8"))
    if loaded is None:
        return TokenConfig()
    if not isinstance(loaded, dict):
        raise ValueError(f"tokens config {target.name}: the top level must be a mapping")
    raw = cast("Mapping[str, object]", loaded)
    image, video, text = _section(raw, "image"), _section(raw, "video"), _section(raw, "text")
    agent = _section(raw, "er_agent")
    defaults = TokenConfig()

    def pick(section: Mapping[str, object], name: str, default: float) -> float:
        value = section.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"tokens config: {name} must be a number")
        return float(value)

    return TokenConfig(
        small_max_side_px=int(pick(image, "small_max_side_px", defaults.small_max_side_px)),
        small_tokens=int(pick(image, "small_tokens", defaults.small_tokens)),
        crop_divisor=pick(image, "crop_divisor", defaults.crop_divisor),
        crop_min_px=int(pick(image, "crop_min_px", defaults.crop_min_px)),
        crop_max_px=int(pick(image, "crop_max_px", defaults.crop_max_px)),
        tile_tokens=int(pick(image, "tile_tokens", defaults.tile_tokens)),
        video_tokens_per_sec=pick(video, "tokens_per_sec", defaults.video_tokens_per_sec),
        chars_per_token=pick(text, "chars_per_token", defaults.chars_per_token),
        input_safety_factor=pick(raw, "input_safety_factor", defaults.input_safety_factor),
        agent_tool_declaration_tokens=int(
            pick(agent, "tool_declaration_tokens", defaults.agent_tool_declaration_tokens)
        ),
        agent_history_growth_tokens_per_turn=int(
            pick(
                agent,
                "history_growth_tokens_per_turn",
                defaults.agent_history_growth_tokens_per_turn,
            )
        ),
        caption_input_tokens=int(
            pick(agent, "caption_input_tokens", defaults.caption_input_tokens)
        ),
        caption_output_tokens=int(
            pick(agent, "caption_output_tokens", defaults.caption_output_tokens)
        ),
        plan_trajectory_input_tokens=int(
            pick(agent, "plan_trajectory_input_tokens", defaults.plan_trajectory_input_tokens)
        ),
        plan_trajectory_output_tokens=int(
            pick(agent, "plan_trajectory_output_tokens", defaults.plan_trajectory_output_tokens)
        ),
        plan_point_input_tokens=int(
            pick(agent, "plan_point_input_tokens", defaults.plan_point_input_tokens)
        ),
        plan_point_output_tokens=int(
            pick(agent, "plan_point_output_tokens", defaults.plan_point_output_tokens)
        ),
    )


# =============================================================================== request model
def image_sha256(image: NDArray[np.uint8]) -> str:
    """``sha256(b"RGB" || H (4 bytes BE) || W (4 bytes BE) || pixels)``, equal to ``ERFrame``'s."""
    digest = hashlib.sha256()
    digest.update(b"RGB")
    digest.update(int(image.shape[0]).to_bytes(4, "big"))
    digest.update(int(image.shape[1]).to_bytes(4, "big"))
    digest.update(np.ascontiguousarray(image).tobytes())
    return digest.hexdigest()


def _mp4_duration_sec(data: bytes) -> float | None:
    """Seconds from the first ``mvhd`` box (version 0 or 1), or ``None`` when unreadable."""
    index = data.find(b"mvhd")
    if index < 0:
        return None
    body = data[index + 4 :]
    try:
        version = body[0]
        if version == 0:
            timescale = int.from_bytes(body[12:16], "big")
            duration = int.from_bytes(body[16:20], "big")
        elif version == 1:
            timescale = int.from_bytes(body[20:24], "big")
            duration = int.from_bytes(body[24:32], "big")
        else:
            return None
    except IndexError:
        return None
    if timescale <= 0 or duration <= 0:
        return None
    seconds = duration / timescale
    return seconds if math.isfinite(seconds) and seconds < 24 * 3600 else None


@dataclass(frozen=True, slots=True, eq=False)
class RequestPart:
    """One content part in send order: a text, an RGB frame or an MP4."""

    kind: PartKind
    text: str | None = None
    image: NDArray[np.uint8] | None = None  # (H, W, 3) uint8, kept read-only
    video: bytes | None = None
    sha256: str | None = None  # image or video identity (None for text)
    video_duration_sec: float | None = None

    @staticmethod
    def of_text(text: str) -> RequestPart:
        return RequestPart(kind="text", text=text)

    @staticmethod
    def of_image(image: NDArray[np.uint8], *, sha256: str | None = None) -> RequestPart:
        return RequestPart(
            kind="image", image=image, sha256=sha256 if sha256 is not None else image_sha256(image)
        )

    @staticmethod
    def of_video(video: bytes) -> RequestPart:
        return RequestPart(
            kind="video",
            video=video,
            sha256=hashlib.sha256(video).hexdigest(),
            video_duration_sec=_mp4_duration_sec(video),
        )


@dataclass(frozen=True, slots=True, eq=False)
class GeminiRequest:
    """One logical request, independent of the endpoint (Interactions or batch) and the transport.

    ``parts`` are in send order (``[label text, image]*`` then the prompt text, or ``[video,
    prompt text]``). ``frame_labels`` are the labels an answer may refer to. Build with
    :func:`build_request`; derive the cache key with :func:`request_cache_key` and the wire request
    with :meth:`interaction_kwargs`.
    """

    model: str
    system_instruction: str | None
    prompt: str
    parts: tuple[RequestPart, ...]
    schema_name: str
    schema: dict[str, JsonValue]
    schema_sha256: str
    thinking_level: ThinkingLevelName
    max_output_tokens: int
    tools: tuple[str, ...] = ()
    repeat: int = 1
    frame_labels: tuple[str, ...] = ()
    frame_texts: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_tools(self.tools)

    @property
    def image_sha256s(self) -> tuple[str, ...]:
        return tuple(p.sha256 for p in self.parts if p.sha256 is not None)

    @property
    def media_kind(self) -> str:
        if any(p.kind == "video" for p in self.parts):
            return "video"
        return "frames" if any(p.kind == "image" for p in self.parts) else "none"

    def text_for_estimate(self) -> str:
        """All text that is sent: system instruction, prompt, frame label texts, schema JSON."""
        return "".join(
            (
                self.system_instruction or "",
                self.prompt,
                "".join(self.frame_texts),
                json.dumps(self.schema, sort_keys=True, separators=(",", ":")),
            )
        )

    def cache_key_parts(self) -> CacheKeyParts:
        """The request identity of the guard's response-cache key (module docstring)."""
        prompt_identity = {
            "system": self.system_instruction,
            "prompt": self.prompt,
            "schema_sha256": self.schema_sha256,
            "frame_texts": list(self.frame_texts),
        }
        params: dict[str, Any] = {
            "model": self.model,
            "thinking_level": self.thinking_level,
            "max_output_tokens": self.max_output_tokens,
            "schema_sha256": self.schema_sha256,
            "tools": sorted(self.tools),
            "repeat": self.repeat,
            "media": {"kind": self.media_kind, "count": len(self.image_sha256s)},
            "store": False,
        }
        return CacheKeyParts(
            prompt_sha256=hashlib.sha256(canonical_json_bytes(prompt_identity)).hexdigest(),
            image_sha256s=self.image_sha256s,
            params=params,
        )

    def interaction_kwargs(self) -> dict[str, Any]:
        """Keyword arguments of ``client.interactions.create`` (inline base64 media).

        Verified against ``google-genai`` 3.6.1 (``CreateModelInteractionParam``):
        ``max_output_tokens`` and ``thinking_level`` live in ``generation_config`` (never top
        level, where ``create()`` raises ``TypeError``); ``response_format`` is the
        ``TextResponseFormat`` whose wire key for the JSON schema is ``schema``;
        ``automatic_continuation=False`` is a ``create()`` option (not a body field) and is always
        sent, see :data:`AUTOMATIC_CONTINUATION_OFF`.
        """
        content: list[dict[str, Any]] = []
        for part in self.parts:
            if part.kind == "text":
                content.append({"type": "text", "text": part.text})
            elif part.kind == "image" and part.image is not None:
                data = base64.b64encode(encode_png(part.image)).decode("ascii")
                content.append({"type": "image", "data": data, "mime_type": "image/png"})
            elif part.kind == "video" and part.video is not None:
                data = base64.b64encode(part.video).decode("ascii")
                content.append({"type": "video", "data": data, "mime_type": "video/mp4"})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": [{"type": "user_input", "content": content}],
            "generation_config": {
                "thinking_level": self.thinking_level,
                "max_output_tokens": self.max_output_tokens,
            },
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": self.schema,
            },
            "store": False,
            "automatic_continuation": AUTOMATIC_CONTINUATION_OFF,
        }
        if self.system_instruction is not None:
            kwargs["system_instruction"] = self.system_instruction
        if self.tools:
            kwargs["tools"] = [{"type": tool} for tool in self.tools]
        return kwargs


def _check_tools(tools: Sequence[str]) -> None:
    """Only the tools of :data:`~robosearch.providers.base.ER_TOOLS` may be sent (never Google
    Search grounding, ADR-0023 D-1)."""
    unknown = sorted(set(tools) - set(ER_TOOLS))
    if unknown:
        raise ValueError(f"unsupported tools {unknown}; allowed: {', '.join(ER_TOOLS)}")


def build_request_from_parts(
    *,
    model: str,
    system_instruction: str | None,
    prompt: str,
    media: Sequence[RequestPart],
    frame_labels: Sequence[str],
    schema: type[BaseModel],
    thinking_level: ThinkingLevelName,
    max_output_tokens: int,
    tools: Sequence[str] = (),
    repeat: int = 1,
) -> GeminiRequest:
    """Assemble a :class:`GeminiRequest` from ``media`` parts (frame label texts included, in
    send order) followed by the prompt text. The adapters and :func:`build_request` use it."""
    if max_output_tokens <= 0:
        raise ValueError(f"max_output_tokens must be > 0, got {max_output_tokens}")
    _check_tools(tools)
    if not prompt.strip():
        raise ValueError("prompt must be non-empty")
    parts = (*media, RequestPart.of_text(prompt))
    frame_texts = tuple(p.text for p in media if p.kind == "text" and p.text is not None)
    return GeminiRequest(
        model=model,
        system_instruction=system_instruction,
        prompt=prompt,
        parts=parts,
        schema_name=schema.__name__,
        schema=gemini_response_schema(schema),
        schema_sha256=er_schemas_sha256([schema]),
        thinking_level=thinking_level,
        max_output_tokens=max_output_tokens,
        tools=tuple(tools),
        repeat=repeat,
        frame_labels=tuple(frame_labels),
        frame_texts=frame_texts,
    )


def build_request(request: ERRequest, schema: type[BaseModel], *, model: str) -> GeminiRequest:
    """The pure builder of the logical request of an :class:`ERRequest` (interactive and batch)."""
    media: list[RequestPart] = []
    for frame in request.frames:
        media.append(RequestPart.of_text(frame.text))
        media.append(RequestPart.of_image(frame.image, sha256=frame.image_sha256))
    if request.video is not None:
        media.append(RequestPart.of_video(request.video))
    return build_request_from_parts(
        model=model,
        system_instruction=request.system_instruction,
        prompt=request.prompt,
        media=media,
        frame_labels=[f.label for f in request.frames],
        schema=schema,
        thinking_level=request.thinking_level,
        max_output_tokens=request.max_output_tokens,
        tools=request.tools,
        repeat=request.repeat,
    )


def request_cache_key(request: GeminiRequest, *, provider: str = GEMINI_PROVIDER) -> str:
    """The guard's response-cache key of ``request`` (the same for every transport and endpoint)."""
    parts = request.cache_key_parts()
    return make_cache_key(
        provider, request.model, parts.prompt_sha256, parts.image_sha256s, parts.params
    )


def make_response_payload(
    *,
    text: str,
    input_tokens: int,
    output_tokens: int,
    thought_tokens: int = 0,
    served_model_version: str | None = None,
) -> JsonDict:
    """The JSON stored in the response cache for one answered request (shared with the batch
    importer): the raw answer text, the three token counts and the served model version."""
    return {
        "text": text,
        "usage": {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "thought_tokens": int(thought_tokens),
        },
        "served_model_version": served_model_version,
    }


# =============================================================================== agent request
def _frame_content(text: str, frames: Sequence[object]) -> list[dict[str, Any]]:
    """``[label text, image]*`` then the text, like the single-shot requests."""
    content: list[dict[str, Any]] = []
    for item in frames:
        frame = cast("Any", item)
        content.append({"type": "text", "text": frame.text})
        data = base64.b64encode(encode_png(frame.image)).decode("ascii")
        content.append({"type": "image", "data": data, "mime_type": "image/png"})
    if text.strip():
        content.append({"type": "text", "text": text})
    return content


def _agent_steps(messages: Sequence[ERAgentMessage]) -> list[dict[str, Any]]:
    """The history as Interactions ``input`` steps (``List[StepParam]``, verified against
    ``google-genai`` 3.6.1: ``UserInputStep``, ``ThoughtStep``, ``ModelOutputStep``,
    ``FunctionCallStep``, ``FunctionResultStep``)."""
    steps: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "user":
            steps.append(
                {"type": "user_input", "content": _frame_content(message.text, message.frames)}
            )
        elif message.role == "model":
            if message.thought_signature is not None:
                # ``ThoughtStep.signature`` ("a signature hash for backend validation"): the
                # signature of the previous turn is returned UNCHANGED in a ``thought`` step that
                # precedes the turn's other steps (the order of a response). That the service
                # accepts this stateless resend is checked by the pilot.
                steps.append({"type": "thought", "signature": message.thought_signature})
            if message.text.strip():
                steps.append(
                    {
                        "type": "model_output",
                        "content": [{"type": "text", "text": message.text}],
                    }
                )
            for call in message.tool_calls:
                steps.append(
                    {
                        "type": "function_call",
                        "id": call.call_id,
                        "name": call.name,
                        "arguments": dict(call.arguments),
                    }
                )
        else:
            for result in message.tool_results:
                step: dict[str, Any] = {
                    "type": "function_result",
                    "call_id": result.call_id,
                    "name": result.name,
                    "result": [{"type": "text", "text": result.text}],
                }
                if result.is_error:
                    step["is_error"] = True  # FunctionResultStep.is_error
                steps.append(step)
            if message.text.strip() or message.frames:
                # frames of an observation follow the results as a user step (a function_result
                # could carry image sub-content, but the resend does not rely on it)
                steps.append(
                    {
                        "type": "user_input",
                        "content": _frame_content(message.text, message.frames),
                    }
                )
    return steps


def agent_interaction_kwargs(request: ERAgentRequest, *, model: str) -> dict[str, Any]:
    """Keyword arguments of ``client.interactions.create`` for one agent turn.

    ``store=False``, an explicit ``thinking_level`` and ``max_output_tokens``, the declarations as
    function tools (``Function``: ``type``, ``name``, ``description``, ``parameters``, verified
    against ``google-genai`` 3.6.1), NO ``response_format`` and no other tool (Google Search is
    never sent). ``max_output_tokens`` and ``thinking_level`` live in ``generation_config`` and
    ``automatic_continuation`` is off (see :data:`AUTOMATIC_CONTINUATION_OFF`).
    """
    return {
        "model": model,
        "input": _agent_steps(request.messages),
        "system_instruction": request.system_instruction,
        "tools": [
            {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters_schema,
            }
            for tool in request.tools
        ],
        "generation_config": {
            "thinking_level": request.thinking_level,
            "max_output_tokens": request.max_output_tokens,
        },
        "store": False,
        "automatic_continuation": AUTOMATIC_CONTINUATION_OFF,
    }


def agent_cache_key_parts(request: ERAgentRequest, *, model: str) -> CacheKeyParts:
    """The guard's request identity of one agent turn: system text, every message (calls, results
    and thought signatures included), the declarations' ``schema_sha256``, the frames' image
    hashes in send order and the generation options. The API key and the transport never enter."""
    prompt_identity: dict[str, JsonValue] = {
        "kind": "agent_turn",
        "system": request.system_instruction,
        "messages": [m.json_material() for m in request.messages],
        "tools": [t.schema_sha256 for t in request.tools],
    }
    params: dict[str, Any] = {
        "kind": "agent_turn",
        "model": model,
        "thinking_level": request.thinking_level,
        "max_output_tokens": request.max_output_tokens,
        "tools": [t.name for t in request.tools],
        "store": False,
    }
    return CacheKeyParts(
        prompt_sha256=hashlib.sha256(canonical_json_bytes(prompt_identity)).hexdigest(),
        image_sha256s=tuple(f.image_sha256 for m in request.messages for f in m.frames),
        params=params,
    )


def agent_request_cache_key(
    request: ERAgentRequest, *, model: str, provider: str = GEMINI_PROVIDER
) -> str:
    """The response-cache key of an agent turn (the turn's ``request_sha256``)."""
    parts = agent_cache_key_parts(request, model=model)
    return make_cache_key(provider, model, parts.prompt_sha256, parts.image_sha256s, parts.params)


# =============================================================================== response model
@dataclass(frozen=True, slots=True)
class _RawCall:
    call_id: str | None
    name: str
    arguments: object


@dataclass(frozen=True, slots=True)
class _Interaction:
    status: str
    text: str | None
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    served_model_version: str | None
    block_marker: str | None
    calls: tuple[_RawCall, ...] = ()
    thought_signature: str | None = None

    @property
    def has_output(self) -> bool:
        return self.text is not None or bool(self.calls)


_INCOMPLETE_STATUSES: Final[frozenset[str]] = frozenset({"incomplete", "requires_continuation"})

_BLOCK_WORDS: Final[tuple[str, ...]] = (
    "safety",
    "block",
    "prohibit",
    "recitation",
    "spii",
    "image_safety",
)


def _get(obj: object, name: str) -> object:
    if isinstance(obj, dict):
        return cast("dict[str, object]", obj).get(name)
    return cast("object", getattr(obj, name, None))


def _count(obj: object, name: str) -> int:
    value = _get(obj, name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value)) if math.isfinite(float(value)) else 0


def _items_of(response: object) -> list[object]:
    """The response items: the ``steps`` of an ``Interaction`` (``google-genai`` 3.6.1: ``thought``,
    ``model_output``, ``function_call``, ``code_execution_*`` ...). A response that only has the
    older ``outputs`` list (the recorded test fixtures) is read the same way."""
    for name in ("steps", "outputs"):
        value = _get(response, name)
        if isinstance(value, (list, tuple)):
            return list(cast("Sequence[object]", value))
    return []


def _flatten_outputs(items: Sequence[object]) -> list[object]:
    """``model_output`` steps carry their parts in ``content``: flatten one level."""
    flat: list[object] = []
    for item in items:
        content = _get(item, "content")
        if str(_get(item, "type") or "").lower() == "model_output" and isinstance(
            content, (list, tuple)
        ):
            flat.extend(cast("Sequence[object]", content))
        else:
            flat.append(item)
    return flat


def _signature_of(item: object) -> str | None:
    value = _get(item, "signature")
    return value if isinstance(value, str) and value else None


def _read_items(
    items: Sequence[object],
) -> tuple[tuple[str, ...], tuple[_RawCall, ...], str | None]:
    """The non-blank text parts, the function calls and the thought signature of the response.

    ``FunctionCallStep`` has ``id``, ``name`` and ``arguments`` (a dict); the signature lives on
    the ``ThoughtStep`` (a ``function_call`` item has no such field in the SDK model, a signature on
    one is still tolerated).
    """
    texts: list[str] = []
    calls: list[_RawCall] = []
    thought_sig: str | None = None
    call_sig: str | None = None
    for item in _flatten_outputs(items):
        kind = str(_get(item, "type") or "").lower()
        if kind == "text":
            candidate = _get(item, "text")
            if isinstance(candidate, str) and candidate.strip():
                texts.append(candidate)
        elif kind == "function_call":
            raw_id, raw_name = _get(item, "id"), _get(item, "name")
            calls.append(
                _RawCall(
                    call_id=raw_id if isinstance(raw_id, str) and raw_id else None,
                    name=raw_name if isinstance(raw_name, str) else "",
                    arguments=_get(item, "arguments"),
                )
            )
            call_sig = call_sig or _signature_of(item)
        elif kind == "thought":
            thought_sig = thought_sig or _signature_of(item)
    return tuple(texts), tuple(calls), thought_sig or call_sig


def _error_markers(response: object, items: Sequence[object]) -> list[str]:
    """Texts that may name a block: ``Interaction.errors`` (``code``, ``message``), the ``error``
    (``Status``) of a ``model_output`` step and the legacy ``block_reason`` style fields."""
    markers: list[str] = []
    errors = _get(response, "errors")
    if isinstance(errors, (list, tuple)):
        for error in cast("Sequence[object]", errors):
            markers.append(f"{_get(error, 'code') or ''} {_get(error, 'message') or ''}".strip())
    for item in items:
        if str(_get(item, "type") or "").lower() == "model_output":
            error = _get(item, "error")
            if error is not None:
                markers.append(
                    f"{_get(error, 'code') or ''} {_get(error, 'message') or ''}".strip()
                )
    markers.extend(
        str(_get(response, name))
        for name in ("block_reason", "finish_reason", "status_reason")
        if _get(response, name) is not None
    )
    return [m for m in markers if m]


def _normalise(response: object, *, agent: bool = False) -> _Interaction:
    """Read the ``Interaction`` shape of ``google-genai`` 3.6.1 defensively (objects or dicts).

    ``agent=True`` (function calling) joins all text parts; single-shot requests keep the last
    non-blank text part. The calls and the thought signature are read for both (single-shot
    requests declare no function, so they are empty there).
    """
    status_raw = _get(response, "status")
    status = str(getattr(status_raw, "value", status_raw) or "").lower()
    items = _items_of(response)
    texts, calls, signature = _read_items(items)
    text: str | None = None
    if texts:
        text = "\n".join(texts) if agent else texts[-1]
    usage = _get(response, "usage")
    model = _get(response, "model")
    markers = _error_markers(response, items)
    marker = next((m for m in markers if any(word in m.lower() for word in _BLOCK_WORDS)), None)
    return _Interaction(
        status=status,
        text=text,
        # tool-use tokens (code execution results fed back) are prompt tokens of the same call
        input_tokens=_count(usage, "total_input_tokens") + _count(usage, "total_tool_use_tokens"),
        output_tokens=_count(usage, "total_output_tokens"),
        thought_tokens=_count(usage, "total_thought_tokens"),
        served_model_version=model if isinstance(model, str) and model else None,
        block_marker=marker,
        calls=calls,
        thought_signature=signature,
    )


# =============================================================================== error translation
@dataclass(frozen=True, slots=True)
class _Failure:
    """A failed SDK call reduced to scrubbed data (the original exception is dropped)."""

    kind: Literal["invalid_request", "auth", "retired", "rate_limited", "transient", "unknown"]
    status: int | None
    message: str
    retry_after_sec: float | None


_NETWORK_NAME_PARTS: Final[tuple[str, ...]] = (
    "timeout",
    "connect",
    "network",
    "protocolerror",
    "readerror",
    "writeerror",
)
_KEY_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{16,}"),
    # anchored: ``monkey: x`` is not a key; ``Authorization: Bearer <tok>`` loses the token too
    re.compile(
        r"(?i)(?<![A-Za-z0-9])((?:api[_-]?key|key|token|authorization)[\"']?\s*[=:]\s*)"
        r"(?:\"[^\"]*\"|'[^']*'|[\"']?(?:(?:bearer|basic)\s+)?[^\s&\"',;)]+)"
    ),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=\-]{8,}"),
)
_API_KEY_REJECTION_MARKERS: Final[tuple[str, ...]] = (
    "api_key_invalid",
    "api key not valid",
    "api key expired",
)


def _status_of(exc: BaseException) -> int | None:
    candidates: list[object] = [
        getattr(exc, name, None) for name in ("code", "status_code", "http_status", "status")
    ]
    response = getattr(exc, "response", None)
    if response is not None:
        candidates.append(getattr(response, "status_code", None))
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
            return value
    return None


def _retry_after_of(exc: BaseException) -> float | None:
    candidates: list[object] = [getattr(exc, "retry_after", None)]
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is not None:
        getter = getattr(headers, "get", None)
        if callable(getter):
            candidates.append(getter("retry-after"))
            candidates.append(getter("Retry-After"))
    for value in candidates:
        if value is None or isinstance(value, bool):
            continue
        try:
            seconds = float(cast("float | str", value))
        except (TypeError, ValueError):
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def _is_network_failure(exc: BaseException) -> bool:
    if isinstance(exc, OSError):  # TimeoutError and ConnectionError are OSErrors
        return True
    names = [cls.__name__.lower() for cls in type(exc).__mro__]
    return any(part in name for name in names for part in _NETWORK_NAME_PARTS)


def is_api_key_rejection(exc: BaseException) -> bool:
    """True when the service said the KEY is invalid (HTTP 400 ``API_KEY_INVALID`` / "API key not
    valid"): a configuration error of the key, not a bad request (ADR-0023 D-6)."""
    texts = [str(exc)]
    for name in ("message", "details", "reason", "status"):
        value = getattr(exc, name, None)
        if value is not None:
            texts.append(str(value))
    haystack = " ".join(texts).lower()
    return any(marker in haystack for marker in _API_KEY_REJECTION_MARKERS)


def scrub_message(text: str, secrets: Sequence[str]) -> str:
    """``text`` without the key, ``AIza...`` tokens, ``key=...`` / bearer values; one line, at most
    300 characters. Public so the batch client scrubs the same way."""
    return _scrub(text, secrets)


def _scrub(text: str, secrets: Sequence[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = _KEY_PATTERNS[0].sub("[REDACTED]", text)
    text = _KEY_PATTERNS[1].sub(r"\1[REDACTED]", text)
    text = _KEY_PATTERNS[2].sub("Bearer [REDACTED]", text)
    text = " ".join(text.split())
    return text if len(text) <= _MAX_MESSAGE_KEPT else text[:_MAX_MESSAGE_KEPT] + "..."


def _classify(exc: BaseException, secrets: Sequence[str]) -> _Failure:
    status = _status_of(exc)
    message = _scrub(f"{type(exc).__name__}: {exc}", secrets)
    retry_after = _retry_after_of(exc)
    if status is None:
        kind = "transient" if _is_network_failure(exc) else "unknown"
    elif status in (401, 403) or (status == 400 and is_api_key_rejection(exc)):
        kind = "auth"
    elif status == 404:
        kind = "retired"
    elif status == 429:
        kind = "rate_limited"
    elif status == 408 or status >= 500:
        kind = "transient"
    else:
        kind = "invalid_request"
    return _Failure(kind=kind, status=status, message=message, retry_after_sec=retry_after)


def _error_for(failure: _Failure, model: str) -> Exception:
    status = f"HTTP {failure.status}" if failure.status is not None else "no HTTP status"
    if failure.kind == "invalid_request":
        return GeminiInvalidRequestError(f"invalid request ({status}): {failure.message}")
    if failure.kind == "auth":
        return GeminiAuthError(
            f"the API key was rejected ({status}): restrict the API key in AI Studio and check "
            f"GEMINI_API_KEY; {failure.message}"
        )
    if failure.kind == "retired":
        return GeminiModelRetiredError(
            f"model retired: ER rule applies ({status}, model {model}): {failure.message}"
        )
    if failure.kind == "rate_limited":
        return GeminiRateLimitedError(
            f"rate limited ({status}): {failure.message}",
            status=failure.status,
            retry_after_sec=failure.retry_after_sec,
        )
    if failure.kind == "transient":
        return GeminiTransientError(
            f"transient failure ({status}): {failure.message}",
            status=failure.status,
            retry_after_sec=failure.retry_after_sec,
        )
    return GeminiUnknownError(f"unexpected failure of the Gemini client: {failure.message}")


# =============================================================================== parse helpers
_FRAME_FIELD: Final[re.Pattern[str]] = re.compile(r".*_frame$")
_TWO_VIEW_LABEL: Final[re.Pattern[str]] = re.compile(r"F[0-9]{2}[A-Z]")


def _allowed_labels(sent: Sequence[str]) -> frozenset[str]:
    allowed = set(sent)
    allowed.update(label[:-1] for label in sent if _TWO_VIEW_LABEL.fullmatch(label))
    return frozenset(allowed)


def _check_frame_labels(value: BaseModel, sent: Sequence[str], text: str) -> None:
    """An answer may name only labels that were sent (invariant 2; an unknown label is invalid)."""
    if not sent:
        return
    allowed = _allowed_labels(sent)
    bad: list[str] = []
    for name, field_value in value.model_dump(mode="json").items():
        if (
            _FRAME_FIELD.fullmatch(name)
            and isinstance(field_value, str)
            and field_value not in allowed
        ):
            bad.append(f"{name}: label {field_value} was not sent")
    if bad:
        raise StructuredOutputError(
            f"answer is not a valid {type(value).__name__}",
            attempts=1,
            last_raw_output=text[:_MAX_RAW_KEPT],
            validation_errors=bad,
        )


@dataclass(frozen=True, slots=True)
class _Parsed[T: BaseModel]:
    value: T
    text: str
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    served_model_version: str | None


@dataclass(frozen=True, slots=True)
class ERCallResult[T: BaseModel]:
    """The validated answer of one request with everything a lake record keeps (D-5).

    ``usage`` is the guard's accounting aggregated over every attempt of this call (informational,
    the ledger is fed by the guard); the three token counts and ``response_text`` are those of the
    paid call that produced the answer, also when it was served from the cache (``cached``).
    ``request_sha256`` is the guard's cache key.
    """

    value: T
    usage: Usage
    request_sha256: str
    response_text: str
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    served_model_version: str | None
    cached: bool
    attempts: int


class _CaptionAnswer(BaseModel):
    caption: str = Field(description="one or two sentences describing the segment")

    @field_validator("caption")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("caption must not be blank")
        return value


# =============================================================================== the provider
class GeminiRobotics(ClosableProviderMixin):
    """``EmbodiedReasoner`` + ``Judge`` + ``Captioner`` over the Interactions API, behind the guard.

    Thread-safe: the guard is, and the lazily built client is created under a lock. ``sleep`` is
    injectable (tests never wait). ``estimator`` defaults to the coefficients of
    ``configs/pipeline/er/tokens.yaml`` (documented defaults when absent).
    """

    def __init__(
        self,
        *,
        task: str,
        model: str,
        guard: ApiGuard,
        settings: Settings,
        client_factory: ClientFactory | None = None,
        estimator: TokenEstimator | None = None,
        sleep: Callable[[float], None] | None = None,
        thinking_level: ThinkingLevelName = DEFAULT_THINKING_LEVEL,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
        judge_max_output_tokens: int = DEFAULT_JUDGE_MAX_OUTPUT_TOKENS,
        caption_max_output_tokens: int = DEFAULT_CAPTION_MAX_OUTPUT_TOKENS,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if not math.isfinite(request_timeout_sec) or request_timeout_sec <= 0:
            raise ValueError("request_timeout_sec must be a positive number")
        if judge_max_output_tokens <= 0 or caption_max_output_tokens <= 0:
            raise ValueError("output token caps must be > 0")
        if thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {', '.join(THINKING_LEVELS)}; "
                f"got {thinking_level!r}"
            )
        self._task = task
        self._model = model
        self._guard = guard
        self._settings = settings
        self._request_timeout_sec = request_timeout_sec
        self._factory: ClientFactory = (
            client_factory
            if client_factory is not None
            else _default_client_factory(settings, request_timeout_sec)
        )
        self._estimator: TokenEstimator = (
            estimator if estimator is not None else load_token_config()
        )
        self._sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep
        self._thinking_level: ThinkingLevelName = thinking_level
        self._judge_cap = judge_max_output_tokens
        self._caption_cap = caption_max_output_tokens
        self._client: GenAIClient | None = None
        self._client_lock = threading.Lock()
        self._closed = False
        self._info = ProviderInfo(
            provider=GEMINI_PROVIDER,
            model=model,
            revision=None,
            dims=None,
            tier=Tier.API,
            task=task,
        )

    # ------------------------------------------------------------------ identity
    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def estimator(self) -> TokenEstimator:
        return self._estimator

    def close(self) -> None:
        with self._client_lock:
            client, self._client = self._client, None
            self._closed = True
        closer = getattr(client, "close", None)
        if callable(closer):
            closer()

    # ------------------------------------------------------------------ keys and estimates
    def build_request(self, request: ERRequest, schema: type[BaseModel]) -> GeminiRequest:
        """The logical request of ``request`` for this provider's model."""
        return build_request(request, schema, model=self._model)

    def cache_key(self, request: ERRequest, schema: type[BaseModel]) -> str:
        """The response-cache key a call of ``request`` would use (no I/O)."""
        return request_cache_key(self.build_request(request, schema))

    def estimate_call(self, request: ERRequest, schema: type[BaseModel]) -> DryRunEstimate:
        """What one call of ``request`` would cost; needs a guard created with ``dry_run=True``.

        No client is built and nothing is written. A request that is already in the response cache
        is reported with ``calls=0`` and ``cached=True``.
        """
        if not self._guard.dry_run:
            raise ValueError(
                "estimate_call needs an ApiGuard created with dry_run=True; "
                "a live guard would send the request"
            )
        return self._estimate(self.build_request(request, schema), schema)

    def _estimate[T: BaseModel](self, request: GeminiRequest, schema: type[T]) -> DryRunEstimate:
        outcome = self._call_once(request, schema, [], None)
        if not isinstance(outcome, DryRunEstimate):  # pragma: no cover - guard contract
            raise ProviderError("a dry-run guard returned a result")
        return outcome

    # ------------------------------------------------------------------ EmbodiedReasoner
    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        result = self.reason_json_detailed(
            request, schema, max_retries=max_retries, timeout_sec=timeout_sec
        )
        return StructuredResult(value=result.value, usage=result.usage)

    def reason_json_detailed[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> ERCallResult[T]:
        """Like :meth:`reason_json` but with the response text, token counts and cache key a lake
        record needs. Raises :class:`GeminiDryRunError` on a dry-run guard."""
        return self._run(self.build_request(request, schema), schema, max_retries, timeout_sec)

    # ------------------------------------------------------------------ Judge
    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        """Grade one pair from labelled frames (``F00``, ``F01`` ...); the caller owns the prompt.

        ``request.prompt`` is sent verbatim (``None``: the provider's default judge prompt). The
        ER judge never grades from text (ADR-0023 D-8): a request without frames is refused.
        """
        if not request.frames:
            raise ValueError("the ER judge needs at least one frame; it never grades from text")
        media, labels = _labelled_frames(request.frames, None)
        built = build_request_from_parts(
            model=self._model,
            system_instruction=JUDGE_SYSTEM_INSTRUCTION,
            prompt=resolve_judge_prompt(request),
            media=media,
            frame_labels=labels,
            schema=ERJudgeAnswer,
            thinking_level=self._thinking_level,
            max_output_tokens=self._judge_cap,
        )
        result = self._run(built, ERJudgeAnswer, 2, timeout_sec)
        return JudgeVerdict(
            grade=result.value.grade, rationale=result.value.rationale.strip(), usage=result.usage
        )

    # ------------------------------------------------------------------ Captioner
    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        """Caption one segment from labelled keyframes (``F00 t=0.000s`` ...); the caller owns the
        prompt (``request.prompt``, else the provider default with the physics facts)."""
        media, labels = _labelled_frames(request.frames, request.timestamps_sec)
        built = build_request_from_parts(
            model=self._model,
            system_instruction=JUDGE_SYSTEM_INSTRUCTION,
            prompt=resolve_caption_prompt(request),
            media=media,
            frame_labels=labels,
            schema=_CaptionAnswer,
            thinking_level=self._thinking_level,
            max_output_tokens=self._caption_cap,
        )
        result = self._run(built, _CaptionAnswer, 2, timeout_sec)
        language = "ja" if request.language.lower().startswith("ja") else "en"
        return CaptionResult(
            text=result.value.caption.strip(),
            language=language,
            model=self._info,
            usage=result.usage,
        )

    # ------------------------------------------------------------------ the retry loop
    def _run[T: BaseModel](
        self,
        request: GeminiRequest,
        schema: type[T],
        max_retries: int,
        timeout_sec: float | None,
    ) -> ERCallResult[T]:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if self._guard.dry_run:
            raise GeminiDryRunError(self._estimate(request, schema))
        key = request_cache_key(request)
        rng = np.random.default_rng(int(key[:16], 16))
        paid: list[Usage] = []
        transport_failures = 0
        output_failures = 0
        attempts = 0
        last_invalid: StructuredOutputError | None = None
        while True:
            attempts += 1
            try:
                outcome = self._call_once(request, schema, paid, timeout_sec)
            except GeminiRetryableError as exc:
                transport_failures += 1
                if transport_failures >= MAX_TRANSPORT_ATTEMPTS:
                    raise
                self._sleep(_wait_sec(transport_failures, exc.retry_after_sec, rng))
                continue
            except StructuredOutputError as exc:
                output_failures += 1
                last_invalid = exc
                if output_failures > max_retries:
                    raise StructuredOutputError(
                        f"{self._info.provider} output did not validate against "
                        f"{schema.__name__} after {output_failures} attempt(s)",
                        attempts=output_failures,
                        last_raw_output=exc.last_raw_output,
                        validation_errors=exc.validation_errors,
                    ) from last_invalid
                continue
            if isinstance(outcome, DryRunEstimate):  # pragma: no cover - guarded above
                raise GeminiDryRunError(outcome)
            parsed = outcome.value
            failed = paid if outcome.usage.cached else paid[:-1]
            return ERCallResult(
                value=parsed.value,
                usage=self._total(outcome.usage, failed),
                request_sha256=key,
                response_text=parsed.text,
                input_tokens=parsed.input_tokens,
                output_tokens=parsed.output_tokens,
                thought_tokens=parsed.thought_tokens,
                served_model_version=parsed.served_model_version,
                cached=outcome.usage.cached,
                attempts=attempts,
            )

    def _total(self, answered: Usage, failed: Sequence[Usage]) -> Usage:
        """``answered`` plus the usage of the paid attempts whose answer was invalid (informational:
        the ledger was fed by the guard; a failed attempt's cost is estimated from the prices)."""
        total = answered
        for extra in failed:
            cost = 0.0
            with suppress(ProviderUnavailableError):
                cost = self._guard.estimate_cost(
                    GEMINI_PROVIDER, self._model, extra.input_tokens, extra.output_tokens
                )
            total = Usage(
                calls=total.calls + extra.calls,
                input_tokens=total.input_tokens + extra.input_tokens,
                output_tokens=total.output_tokens + extra.output_tokens,
                cost_usd=total.cost_usd + cost,
                cached=False,
            )
        return total

    def _call_once[T: BaseModel](
        self,
        request: GeminiRequest,
        schema: type[T],
        paid: list[Usage],
        timeout_sec: float | None,
    ) -> GuardedResult[_Parsed[T]] | DryRunEstimate:
        """One ``ApiGuard.call`` (one attempt); ``paid`` collects the usage of answered attempts."""

        def fn() -> tuple[JsonDict, Usage]:
            return self._send(request, paid, timeout_sec)

        def parse(payload: JsonDict) -> _Parsed[T]:
            return _parse_payload(payload, request, schema)

        return self._guard.call(
            self._task,
            provider=GEMINI_PROVIDER,
            model=self._model,
            cache_key_parts=request.cache_key_parts(),
            fn=fn,
            estimate_input_tokens=self._estimator.estimate_input_tokens(request),
            estimate_output_tokens=request.max_output_tokens,
            parse=parse,
        )

    # ------------------------------------------------------------------ one paid request
    def _send(
        self, request: GeminiRequest, paid: list[Usage], timeout_sec: float | None
    ) -> tuple[JsonDict, Usage]:
        result, usage = self._exchange(
            request.interaction_kwargs(), request.max_output_tokens, timeout_sec, agent=False
        )
        text = result.text if result.text is not None else ""
        paid.append(usage)
        return (
            make_response_payload(
                text=text,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                thought_tokens=result.thought_tokens,
                served_model_version=result.served_model_version,
            ),
            usage,
        )

    def _exchange(
        self,
        kwargs: dict[str, Any],
        max_output_tokens: int,
        timeout_sec: float | None,
        *,
        agent: bool,
    ) -> tuple[_Interaction, Usage]:
        """ONE ``interactions.create`` call, classified (the D-6 taxonomy) for every request kind.

        Returns the normalised interaction and its usage; raises the typed failure otherwise. An
        agent turn counts a function call as output (a turn with calls and no text is complete).
        """
        client = self._get_client()
        if timeout_sec is not None:
            kwargs["timeout"] = timeout_sec
        # COST SAFETY: whatever the builder produced, the SDK default (``True``) would resume
        # decoding across billed hops; the guard budgets exactly one call.
        kwargs["automatic_continuation"] = AUTOMATIC_CONTINUATION_OFF
        failure: _Failure | None = None
        response: object = None
        try:
            response = client.interactions.create(**kwargs)
        except Exception as exc:
            failure = _classify(exc, self._secrets())
        if failure is not None:  # raised outside the handler: the SDK exception is not chained
            raise _error_for(failure, self._model)
        result = _normalise(response, agent=agent)
        usage = Usage(
            calls=1,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens + result.thought_tokens,
            cost_usd=0.0,
        )
        billed = result.input_tokens + result.output_tokens + result.thought_tokens > 0
        if result.status in _INCOMPLETE_STATUSES:
            # ``incomplete``: the output cap was reached; ``requires_continuation``: the per-request
            # decode limit was reached and only an (extra billed) continuation would go on.
            # Neither is ever continued here: a higher cap is a new partition.
            raise GeminiIncompleteError(
                f"the answer stopped at max_output_tokens={max_output_tokens} "
                f"(status {result.status}); a higher cap is a new partition",
                usage=usage,
            )
        if result.block_marker is not None and not result.has_output:
            message = f"the request was blocked by a safety filter ({result.block_marker})"
            if billed:
                raise GeminiPaidBlockedError(message, usage=usage)
            raise GeminiBlockedError(message)
        if not result.status:  # SDK shape drift: a missing status is not a normal transient
            if not result.has_output:
                message = "the interaction has no status and no text (unexpected response shape)"
                if billed:
                    raise GeminiPaidUnknownError(message, usage=usage)
                raise GeminiUnknownError(message)
            _log.warning("the interaction reported no status; its output is accepted")
        elif result.status != "completed" and not (
            agent and result.status == "requires_action" and result.calls
        ):
            # ``requires_action`` with function calls is the normal end of an agent turn (the
            # caller answers with ``function_result`` steps); anything else that is not completed
            # (failed / cancelled / budget_exceeded / still running) is a failed attempt.
            message = f"the interaction ended with status {result.status!r}"
            if billed:  # failed / cancelled / requires_action after usage: the guard records it
                raise GeminiPaidTransientError(message, usage=usage)
            raise GeminiTransientError(message, status=None)
        return result, usage

    # ------------------------------------------------------------------ ERAgentReasoner
    def estimate_agent_turn(self, request: ERAgentRequest) -> DryRunEstimate:
        """What one agent turn of ``request`` would cost; needs a ``dry_run=True`` guard (no client,
        nothing written; a cached turn is reported with ``calls=0``)."""
        if not self._guard.dry_run:
            raise ValueError(
                "estimate_agent_turn needs an ApiGuard created with dry_run=True; "
                "a live guard would send the request"
            )
        outcome = self._call_agent_once(request, None)
        if not isinstance(outcome, DryRunEstimate):  # pragma: no cover - guard contract
            raise ProviderError("a dry-run guard returned a result")
        return outcome

    def agent_cache_key(self, request: ERAgentRequest) -> str:
        """The response-cache key an :meth:`agent_turn` of ``request`` would use (no I/O)."""
        return agent_request_cache_key(request, model=self._model)

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        """One function-calling turn (module docstring "Agent turns").

        One ``ApiGuard.call`` per transport attempt (429 and 5xx retried at most 4 times, D-6); a
        cache hit costs nothing. Failures follow the taxonomy of the other ER calls: those that stop
        the run (:func:`run_must_stop`: auth, retired model, budget, unusable ledger, an unknown
        failure) propagate unchanged. Every other failure that has an ``error_class`` is RETURNED
        as a failed turn: ``text=''``, no calls and
        ``invalid_reason = "provider_error: <error_class>"`` (``PROVIDER_ERROR_PREFIX`` + the
        ``ERErrorClass`` value; the harness parses this exact prefix into the trace's
        ``error_class``). A failure after the request was billed (output cap hit including
        thought tokens, a safety block or a failed interaction that reported usage) is cached
        under the request key by the guard (usage recorded once), so a resume or a repeated call
        serves it at $0 without calling the client; a failure before billing (invalid request,
        rate limit or transient failure after the last attempt, an unbilled block) is not cached
        and carries zero usage. A model answer with no call, an unknown tool or arguments that
        fail the tool's argument model also come back as a turn with ``invalid_reason`` set (cached,
        usage recorded), never as an exception.
        """
        if self._task != "er_agent":
            raise ValueError(
                "agent_turn is served only by the er_agent task, "
                f"this provider serves {self._task!r}"
            )
        if self._guard.dry_run:
            raise GeminiDryRunError(self.estimate_agent_turn(request))
        key = self.agent_cache_key(request)
        rng = np.random.default_rng(int(key[:16], 16))
        transport_failures = 0
        while True:
            try:
                outcome = self._call_agent_once(request, timeout_sec)
            except GeminiRetryableError as exc:
                transport_failures += 1
                if transport_failures >= MAX_TRANSPORT_ATTEMPTS:
                    return _failed_agent_turn(exc, key)
                self._sleep(_wait_sec(transport_failures, exc.retry_after_sec, rng))
                continue
            except Exception as exc:
                if run_must_stop(exc) or error_class_of(exc) is None:
                    raise
                return _failed_agent_turn(exc, key)
            break
        if isinstance(outcome, DryRunEstimate):  # pragma: no cover - guarded above
            raise GeminiDryRunError(outcome)
        return _agent_turn_of(outcome.value, request, key, outcome.usage)

    def _call_agent_once(
        self, request: ERAgentRequest, timeout_sec: float | None
    ) -> GuardedResult[_AgentParsed] | DryRunEstimate:
        """One ``ApiGuard.call`` (one attempt) of an agent turn."""
        sent_model_turns = sum(1 for m in request.messages if m.role == "model")
        known_ids = frozenset(c.call_id for m in request.messages for c in m.tool_calls)

        def fn() -> tuple[JsonDict, Usage]:
            try:
                result, usage = self._exchange(
                    agent_interaction_kwargs(request, model=self._model),
                    request.max_output_tokens,
                    timeout_sec,
                    agent=True,
                )
            except GeminiPaidError as exc:
                error_class = error_class_of(exc)
                paid = exc.usage.input_tokens + exc.usage.output_tokens > 0
                if error_class is None or run_must_stop(exc) or not paid:
                    raise  # run-stopping, or no usage to book: the guard charges the estimate
                # A billed failure that does not stop the run becomes a CACHED failed turn: the
                # guard persists the payload and records the usage once; a resume pays nothing.
                return _failed_agent_payload(error_class, exc.usage), exc.usage
            return _agent_payload(result, sent_model_turns, known_ids), usage

        estimator = self._estimator
        if isinstance(estimator, AgentTokenEstimator):
            input_tokens = estimator.estimate_agent_input_tokens(request)
        else:
            input_tokens = load_token_config().estimate_agent_input_tokens(request)
        return self._guard.call(
            self._task,
            provider=GEMINI_PROVIDER,
            model=self._model,
            cache_key_parts=agent_cache_key_parts(request, model=self._model),
            fn=fn,
            estimate_input_tokens=input_tokens,
            estimate_output_tokens=request.max_output_tokens,
            parse=_parse_agent_payload,
        )

    def _get_client(self) -> GenAIClient:
        with self._client_lock:
            if self._closed:
                raise ProviderUnavailableError("the Gemini provider was closed")
            if self._client is None:
                self._client = self._factory()
            return self._client

    def _secrets(self) -> list[str]:
        key = self._settings.gemini_api_key
        if key is None:
            return []
        value = key.get_secret_value()
        return [item for item in dict.fromkeys((value, value.strip())) if item]


# =============================================================================== helpers
def _labelled_frames(
    frames: Sequence[NDArray[np.uint8]], times: Sequence[float] | None
) -> tuple[list[RequestPart], list[str]]:
    media: list[RequestPart] = []
    labels: list[str] = []
    for index, frame in enumerate(frames):
        label = f"F{index:02d}"
        labels.append(label)
        text = label if times is None else f"{label} t={times[index]:.3f}s"
        media.append(RequestPart.of_text(text))
        media.append(RequestPart.of_image(frame))
    return media, labels


def _wait_sec(failures: int, retry_after: float | None, rng: np.random.Generator) -> float:
    """Backoff before the next attempt: ``2, 4, 8`` s plus up to 25 % jitter, at least the server's
    ``Retry-After`` (capped at 60 s)."""
    base = BACKOFF_BASE_SEC[min(failures, len(BACKOFF_BASE_SEC)) - 1]
    wait = base * (1.0 + JITTER_FRACTION * float(rng.random()))
    if retry_after is not None:
        wait = max(wait, min(retry_after, RETRY_AFTER_CAP_SEC))
    return wait


def _parse_payload[T: BaseModel](
    payload: JsonDict, request: GeminiRequest, schema: type[T]
) -> _Parsed[T]:
    text = payload.get("text")
    usage = payload.get("usage")
    if not isinstance(text, str) or not isinstance(usage, dict):
        raise ValueError("response payload is malformed")
    counts = cast("dict[str, object]", usage)
    value = parse_er_json(text, schema)
    _check_frame_labels(value, request.frame_labels, text)
    served = payload.get("served_model_version")

    def count(name: str) -> int:
        item = counts.get(name, 0)
        return item if isinstance(item, int) and not isinstance(item, bool) and item >= 0 else 0

    return _Parsed(
        value=value,
        text=text,
        input_tokens=count("input_tokens"),
        output_tokens=count("output_tokens"),
        thought_tokens=count("thought_tokens"),
        served_model_version=served if isinstance(served, str) and served else None,
    )


@dataclass(frozen=True, slots=True)
class _AgentParsed:
    text: str
    calls: tuple[dict[str, Any], ...]  # {"call_id", "name", "arguments", "arguments_error"}
    thought_signature: str | None
    input_tokens: int
    output_tokens: int
    thought_tokens: int
    served_model_version: str | None
    provider_error: ERErrorClass | None = None  # a cached billed failure (no calls)


def _clean_arguments(raw: object) -> tuple[dict[str, JsonValue], str | None]:
    """The arguments as a finite JSON object, or ``({}, why not)``. A JSON string is decoded."""
    value: object = raw
    if raw is None:
        return {}, None
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            return {}, "arguments are not valid JSON"
    if not isinstance(value, dict):
        return {}, "arguments are not a JSON object"
    try:
        clean = json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return {}, "arguments are not finite JSON"
    return cast("dict[str, JsonValue]", clean), None


def _agent_payload(
    result: _Interaction, sent_model_turns: int, known_ids: frozenset[str]
) -> JsonDict:
    """The cached JSON of one answered agent turn: ``make_response_payload`` plus the calls (ids
    made unique and deterministic: ``call_<model turns so far>_<index>``) and the signature."""
    payload = make_response_payload(
        text=result.text if result.text is not None else "",
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        thought_tokens=result.thought_tokens,
        served_model_version=result.served_model_version,
    )
    calls: list[dict[str, Any]] = []
    used = set(known_ids)
    for index, raw in enumerate(result.calls):
        call_id = raw.call_id
        if call_id is None or call_id in used:
            call_id = f"call_{sent_model_turns}_{index}"
        used.add(call_id)
        arguments, problem = _clean_arguments(raw.arguments)
        calls.append(
            {
                "call_id": call_id,
                "name": raw.name or "unnamed",
                "arguments": arguments,
                "arguments_error": problem,
            }
        )
    payload["calls"] = calls
    payload["thought_signature"] = result.thought_signature
    return payload


def _failed_agent_payload(error_class: ERErrorClass, usage: Usage) -> JsonDict:
    """The cached JSON of a billed turn that failed without stopping the run: no text, no calls,
    the class in ``provider_error`` and the usage that was paid."""
    payload = make_response_payload(
        text="",
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        thought_tokens=0,
        served_model_version=None,
    )
    payload["calls"] = []
    payload["thought_signature"] = None
    payload["provider_error"] = error_class.value
    return payload


def _parse_agent_payload(payload: JsonDict) -> _AgentParsed:
    """Shape check only (a malformed payload is a cache miss); the CALLS are judged later so that
    an invalid call is cached and recorded, not retried."""
    text, usage, calls = payload.get("text"), payload.get("usage"), payload.get("calls")
    if not isinstance(text, str) or not isinstance(usage, dict) or not isinstance(calls, list):
        raise ValueError("agent response payload is malformed")
    counts = cast("dict[str, object]", usage)
    parsed_calls: list[dict[str, Any]] = []
    for item in cast("list[object]", calls):
        if not isinstance(item, dict):
            raise ValueError("agent response payload is malformed")
        entry = cast("dict[str, Any]", item)
        if not isinstance(entry.get("call_id"), str) or not isinstance(entry.get("name"), str):
            raise ValueError("agent response payload is malformed")
        if not isinstance(entry.get("arguments"), dict):
            raise ValueError("agent response payload is malformed")
        parsed_calls.append(entry)
    signature = payload.get("thought_signature")
    served = payload.get("served_model_version")
    raw_error = payload.get("provider_error")
    provider_error: ERErrorClass | None = None
    if raw_error is not None:
        try:
            provider_error = ERErrorClass(raw_error)
        except ValueError:
            raise ValueError("agent response payload is malformed") from None

    def count(name: str) -> int:
        item = counts.get(name, 0)
        return item if isinstance(item, int) and not isinstance(item, bool) and item >= 0 else 0

    return _AgentParsed(
        provider_error=provider_error,
        text=text,
        calls=tuple(parsed_calls),
        thought_signature=signature if isinstance(signature, str) and signature else None,
        input_tokens=count("input_tokens"),
        output_tokens=count("output_tokens"),
        thought_tokens=count("thought_tokens"),
        served_model_version=served if isinstance(served, str) and served else None,
    )


def _failed_agent_turn(exc: BaseException, key: str) -> ERAgentTurn:
    """The turn of a provider failure that does not stop the run: no text, no calls and
    ``invalid_reason = PROVIDER_ERROR_PREFIX + <error class>``. Carries the usage the failure
    reported (zero when nothing was billed)."""
    error_class = error_class_of(exc)
    if error_class is None:  # pragma: no cover - callers check
        raise exc
    usage = exc.usage if isinstance(exc, PaidCallError) else Usage(calls=0, cost_usd=0.0)
    return _provider_error_turn(error_class, key, usage, served_model_version=None)


def _provider_error_turn(
    error_class: ERErrorClass, key: str, usage: Usage, *, served_model_version: str | None
) -> ERAgentTurn:
    return ERAgentTurn(
        text="",
        tool_calls=(),
        thought_signature=None,
        usage=usage,
        request_sha256=key,
        response_text="",
        served_model_version=served_model_version,
        invalid_reason=f"{PROVIDER_ERROR_PREFIX}{error_class.value}",
    )


def _agent_turn_of(
    parsed: _AgentParsed, request: ERAgentRequest, key: str, usage: Usage
) -> ERAgentTurn:
    if parsed.provider_error is not None:
        return _provider_error_turn(
            parsed.provider_error,
            key,
            usage,
            served_model_version=parsed.served_model_version,
        )
    calls: list[ERToolCall] = []
    problems: dict[int, str] = {}
    for index, entry in enumerate(parsed.calls):
        calls.append(
            ERToolCall(
                call_id=str(entry["call_id"]),
                name=str(entry["name"]),
                arguments=cast("dict[str, JsonValue]", entry["arguments"]),
            )
        )
        if isinstance(entry.get("arguments_error"), str):
            problems[index] = str(entry["arguments_error"])
    reason: str | None
    if not calls:
        reason = NO_TOOL_CALL_REASON
    elif 0 in problems:
        reason = f"invalid arguments for {calls[0].name}: {problems[0]}"
    else:
        reason = check_agent_call(calls[0], [t.name for t in request.tools])
    text = parsed.text.strip()
    return ERAgentTurn(
        text=text,
        tool_calls=tuple(calls),
        thought_signature=parsed.thought_signature,
        usage=usage,
        request_sha256=key,
        response_text=agent_response_text(text, calls),
        served_model_version=parsed.served_model_version,
        invalid_reason=reason,
    )


SDK_API_VERSION: Final[str] = "v1beta"
"""The Gemini API version of every request. The Robotics ER preview models are served on
``v1beta`` only (found at the first paid pilot, 2026-12-20: ``v1`` answers 404 'not found';
``models.list`` on ``v1beta`` shows ``gemini-robotics-er-2-preview``)."""


def sdk_http_options(timeout_sec: float) -> dict[str, Any]:
    """``http_options`` of the real ``google.genai.Client``: ``api_version`` ``v1beta``
    (``SDK_API_VERSION``), the per-request timeout (ms) and NO
    SDK-internal retries (``retry_options.attempts=1``; the SDK default is 5 attempts with its own
    backoff). The provider owns the retry policy (D-6: at most 4 attempts, ``Retry-After``
    honoured, one guard reservation per attempt); a hidden second layer would multiply the
    attempts, hide the waits from the budget bookkeeping and could repeat a non-idempotent call."""
    return {
        "api_version": SDK_API_VERSION,
        "timeout": int(timeout_sec * 1000),
        "retry_options": {"attempts": 1},
    }


def _default_client_factory(settings: Settings, timeout_sec: float) -> ClientFactory:
    """The real client: ``google.genai.Client(api_key=...)`` imported lazily, built on first use.

    The key is read here and nowhere else; a missing key or SDK raises ``ProviderUnavailableError``
    (the SDK is only imported once a key is known to exist).
    """

    def factory() -> GenAIClient:
        secret = settings.gemini_api_key
        key = secret.get_secret_value().strip() if secret is not None else ""
        if not key:
            raise ProviderUnavailableError(
                "GEMINI_API_KEY is not set; put it in the gitignored .env "
                "(read through Settings.gemini_api_key)"
            )
        try:
            sdk = importlib.import_module("google.genai")
        except ImportError:
            raise ProviderUnavailableError(
                "the google-genai package is not installed; install the 'api' extra "
                "(uv sync --extra api) to use the gemini_api provider"
            ) from None
        problem: str | None = None
        client: object = None
        try:
            client_cls = cast("Callable[..., object]", sdk.Client)
            client = client_cls(api_key=key, http_options=sdk_http_options(timeout_sec))
        except Exception as exc:
            problem = _scrub(f"{type(exc).__name__}: {exc}", [key])
        if problem is not None:  # raised outside the handler: the SDK exception is not chained
            raise ProviderUnavailableError(
                f"the google-genai client could not be built: {problem}"
            ) from None
        return cast("GenAIClient", client)

    return factory


def build_gemini_robotics(
    task: str,
    cfg: ProviderTaskConfig,
    guard: ApiGuard,
    settings: Settings,
    client_factory: ClientFactory | None = None,
    *,
    estimator: TokenEstimator | None = None,
    sleep: Callable[[float], None] | None = None,
) -> GeminiRobotics:
    """Build the ER provider of ``task`` from its ``api`` row; every call goes through ``guard``.

    ``cfg.extra`` may hold ``thinking_level``, ``request_timeout_sec``, ``judge_max_output_tokens``
    and ``caption_max_output_tokens`` (all optional). The provider factory
    (``providers.factory``) deliberately does not build this class.
    """
    if cfg.tier is not Tier.API or cfg.provider != GEMINI_PROVIDER:
        raise ValueError(
            f"{task}: the Gemini ER provider needs an api row with provider {GEMINI_PROVIDER!r}, "
            f"got tier {cfg.tier.value!r} provider {cfg.provider!r}"
        )
    if task not in PROVIDER_TASKS[GEMINI_PROVIDER]:
        raise ValueError(f"{task}: the {GEMINI_PROVIDER} provider cannot serve this task")
    if not cfg.model:
        raise ValueError(f"{task}: an api row needs a model")
    extra = cfg.extra
    thinking = extra.get("thinking_level", DEFAULT_THINKING_LEVEL)
    if thinking not in THINKING_LEVELS:
        raise ValueError(f"{task}: extra.thinking_level must be minimal, low, medium or high")
    return GeminiRobotics(
        task=task,
        model=cfg.model,
        guard=guard,
        settings=settings,
        client_factory=client_factory,
        estimator=estimator,
        sleep=sleep,
        thinking_level=thinking,
        request_timeout_sec=float(extra.get("request_timeout_sec", DEFAULT_REQUEST_TIMEOUT_SEC)),
        judge_max_output_tokens=int(
            extra.get("judge_max_output_tokens", DEFAULT_JUDGE_MAX_OUTPUT_TOKENS)
        ),
        caption_max_output_tokens=int(
            extra.get("caption_max_output_tokens", DEFAULT_CAPTION_MAX_OUTPUT_TOKENS)
        ),
    )
