"""Provider Protocols: the only way code reaches a model (CLAUDE.md sections 2.2, 4.5, inv. 11).

Layer 2 module: imports only ``robosearch.schemas``, ``robosearch.settings`` and the standard
library / numpy / pydantic. It never imports ``index``, ``storage``, ``sim`` (L2 siblings) nor
anything above L2.

Every provider reports a :class:`ProviderInfo` (provider, model, revision, dims, tier) so the
indexer can build the ``IndexManifest`` and the query path can verify it (invariant 12).

Tier ``api`` implementations (``openai_api``, ``gemini_api``) MUST be reached through the API
guard of CLAUDE.md section 2.2 (opt-in flag, budget ledger, response cache, dry-run). The guard is
a later task (P0-07) and lives in a separate ``providers`` module; nothing in this file
implements or bypasses it. These Protocols only describe the call shapes; ``api`` providers report
every paid call (retries included) to a :class:`UsageSink`.

Thread safety: every provider implementation MUST be safe to call from several threads at once
or serialise calls internally; callers (the orchestrator, the indexer's worker pool) do not lock.

Error handling: ``ApiNotAllowedError`` (a policy refusal from the API guard) is a subclass of
``ProviderUnavailableError`` but is NOT retryable. Callers catch it BEFORE
``ProviderUnavailableError`` and never retry or fall back to another API call on it.

Array conventions (all arrays are C-contiguous when produced by the reference implementations):

* text / image / time-series embeddings: ``(N, D)`` ``float32``, one row per input, in input order,
  rows L2-normalised (dot == cosine); ``D`` is constant per provider and equals
  ``ProviderInfo.dims`` when that is not ``None``;
* video frames: ``(H, W, 3)`` ``uint8`` RGB. Pooling frames into one per-segment vector is the
  caller's job (``pipeline/``), never the provider's;
* time-series windows: ``(N, T, C)`` ``float32`` canonical channels (CLAUDE.md section 4.3).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from robosearch.schemas import SegmentDocument
from robosearch.schemas.er import THINKING_LEVELS, ThinkingLevel, canonical_json_bytes
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.settings import Tier

__all__ = [
    "ER_TOOLS",
    "MAX_POLICY_NEW_TOKENS",
    "ApiNotAllowedError",
    "BudgetExceededError",
    "CaptionRequest",
    "CaptionResult",
    "Captioner",
    "ClosableProviderMixin",
    "ERAgentMessage",
    "ERAgentReasoner",
    "ERAgentRequest",
    "ERAgentTurn",
    "ERFrame",
    "ERRequest",
    "ERToolCall",
    "ERToolDeclaration",
    "ERToolResult",
    "EmbedRole",
    "EmbodiedReasoner",
    "GenerationResult",
    "ImageTextEmbedder",
    "Judge",
    "JudgeRequest",
    "JudgeVerdict",
    "PhysicsFacts",
    "PolicyGenerator",
    "PolicyMessage",
    "PolicyRequest",
    "Provider",
    "ProviderError",
    "ProviderInfo",
    "ProviderUnavailableError",
    "StructuredLLM",
    "StructuredOutputError",
    "StructuredResult",
    "TSEmbedder",
    "TSEmbedderSpec",
    "TextEmbedder",
    "Usage",
    "UsageSink",
]

EmbedRole = Literal["query", "document"]
"""Text role for E5/GTE-style models that use different prefixes for queries and documents."""

# Error classes live in L1 (``robosearch.schemas.errors``) so every layer can raise and catch them
# without cross-imports; they are re-exported here for provider implementers.


# ----------------------------------------------------------------------------- usage accounting
class Usage(BaseModel):
    """Paid-call accounting of one provider call (or the sum over several, e.g. retries).

    Only ``api`` tier providers produce non-zero usage. ``cached`` is True when the response
    came from the on-disk response cache; a cached response costs nothing, so ``cached``
    requires ``cost_usd == 0``. Addition keeps ``cached`` True only if both operands are cached.
    ``Usage.zero()`` has ``cached=True`` because "all calls cached" is vacuously true for zero
    calls: that makes it the identity of ``+`` (``zero + x == x``, including ``x.cached``).

    ``Usage`` on a result is INFORMATIONAL. The budget ledger is fed only by the
    :class:`UsageSink`; callers must not add ``result.usage`` to the ledger again.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: FiniteFloat = Field(default=0.0, ge=0.0)
    cached: bool = False

    @model_validator(mode="after")
    def _cached_is_free(self) -> Usage:
        if self.cached and self.cost_usd != 0.0:
            raise ValueError("a cached response must have cost_usd == 0")
        return self

    @classmethod
    def zero(cls) -> Usage:
        return cls(calls=0, input_tokens=0, output_tokens=0, cost_usd=0.0, cached=True)

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            calls=self.calls + other.calls,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            cached=self.cached and other.cached,
        )


@runtime_checkable
class UsageSink(Protocol):
    """Budget reservation and ledger, implemented by the API guard (P0-07).

    ``api`` tier providers MUST, around EVERY paid call (each retry included):

    1. call :meth:`check` BEFORE the call; it raises :class:`BudgetExceededError` when the
       reservation of ``estimated_cost_usd`` would exceed the cap, so in-flight calls cannot
       overshoot it;
    2. make the call and PERSIST/CACHE the response;
    3. only then call :meth:`record`. ``record`` may raise ``BudgetExceededError``; because the
       response is already cached, a raising ``record`` never loses a paid answer.

    The ledger is fed ONLY by the sink; ``result.usage`` is informational and callers must not
    add it to the ledger again. ``local`` and ``mock`` providers never call the sink.
    """

    def check(self, task: str, estimated_cost_usd: float) -> None: ...

    def record(self, usage: Usage, *, task: str) -> None: ...


# ----------------------------------------------------------------------------- identity
class ProviderInfo(BaseModel):
    """Identity of a provider instance; maps onto one row of ``configs/providers.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = Field(min_length=1)  # e.g. mock, hf_local, mlx_local, ollama, gemini_api
    model: str = Field(min_length=1)
    revision: str | None = None
    dims: int | None = Field(default=None, gt=0)  # embedding width; None for non-embedders
    tier: Tier
    task: str | None = None  # configs/providers.yaml task name, e.g. text_embed, judge


@runtime_checkable
class Provider(Protocol):
    """Common base of every provider Protocol: identity and lifecycle.

    Implementations MUST be safe to call from multiple threads, or serialise internally;
    callers do not lock.
    """

    @property
    def info(self) -> ProviderInfo: ...

    def close(self) -> None:
        """Release weights / clients / connections. Idempotent; mocks are a no-op.

        The provider must not be used afterwards.
        """
        ...


class ClosableProviderMixin:
    """Optional helper for implementations: no-op ``close`` and context-manager support.

    ``with MyProvider(...) as p:`` calls ``close`` on exit. Implementations holding resources
    override ``close`` (keeping it idempotent).
    """

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


# ----------------------------------------------------------------------------- embedders
# Output contract shared by every embedder: float32 rows that are L2-normalised, so dot product
# equals cosine similarity. An empty or degenerate input (empty string, constant window, all-black
# frame) yields a ZERO row, never NaN or inf.
@runtime_checkable
class TextEmbedder(Provider, Protocol):
    """Multilingual (JA+EN) sentence embedder for the ``text_emb`` space."""

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        """Embed ``texts``; returns ``(N, D)`` float32, rows L2-normalised (see module note).

        ``role`` selects the query/document prefix of E5/GTE-style models. The default is
        ``"document"`` (indexing), so query-side callers MUST pass ``role="query"``; forgetting it
        silently degrades recall. Models without prefixes ignore it. Empty input returns
        ``(0, D)``.
        """
        ...


@runtime_checkable
class ImageTextEmbedder(Provider, Protocol):
    """Joint image-text embedder (SigLIP2-class) for the ``video_emb_*`` spaces.

    ``embed_images`` and ``embed_texts`` return vectors in the SAME space, so a text query can be
    scored against frame embeddings. Structurally this Protocol also contains ``embed_texts`` of
    :class:`TextEmbedder`; the spaces are different, so wiring must go by task name in the config,
    never by ``isinstance``.
    """

    def embed_images(self, frames: Sequence[NDArray[np.uint8]]) -> NDArray[np.float32]:
        """Embed frames, each ``(H, W, 3)`` uint8; returns ``(N, D)`` float32, L2-normalised.

        No pooling: one row per frame.
        """
        ...

    def embed_texts(
        self, texts: Sequence[str], *, role: EmbedRole = "document"
    ) -> NDArray[np.float32]:
        """Embed texts into the image space; ``(N, D)`` float32, L2-normalised.

        Default role is ``"document"``; query-side callers MUST pass ``role="query"``
        (see :meth:`TextEmbedder.embed_texts`).
        """
        ...


class TSEmbedderSpec(BaseModel):
    """What callers must resample/window to before ``embed_windows``.

    Query waveforms arrive at the canonical 50 Hz rate (``canonical_50hz``); callers resample
    to ``sample_rate_hz`` when it differs and cut/pad windows to ``window_len``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_len: int = Field(gt=0)  # T, samples per window
    sample_rate_hz: FiniteFloat = Field(gt=0.0)
    channels: int = Field(gt=0)  # C


@runtime_checkable
class TSEmbedder(Provider, Protocol):
    """Time-series encoder for the ``motion_sensor_emb_*`` spaces."""

    @property
    def spec(self) -> TSEmbedderSpec: ...

    def embed_windows(self, windows: NDArray[np.float32]) -> NDArray[np.float32]:
        """Embed canonical windows ``(N, T, C)`` matching ``spec``; returns ``(N, D)`` float32.

        Rows are L2-normalised; a zero-variance window yields a zero row (never NaN).
        """
        ...


# ----------------------------------------------------------------------------- captioner
class PhysicsFacts(BaseModel):
    """Ground-truth physics facts injected into captioner/judge prompts (CLAUDE.md section 4.4).

    The captioner must stay consistent with these facts; they are the only text-side evidence
    sent to an API-tier provider besides keyframes (never raw Zarr dumps).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    robot_model: str = Field(min_length=1)
    mjcf_entities: tuple[str, ...] = ()
    event_sequence_tokens: str = ""  # space-separated PhysicsEventType values, time ordered
    peak_contact_force_n: FiniteFloat = Field(ge=0.0)
    task_success: bool

    @classmethod
    def from_segment(cls, segment: SegmentDocument) -> PhysicsFacts:
        return cls(
            robot_model=segment.params.robot_model,
            mjcf_entities=segment.mjcf_entities,
            event_sequence_tokens=segment.event_sequence_tokens,
            peak_contact_force_n=segment.sensor_stats.peak_contact_force_n,
            task_success=segment.params.task_success,
        )


def _freeze_frames(frames: Sequence[NDArray[np.uint8]]) -> tuple[NDArray[np.uint8], ...]:
    """Validate ``(H, W, 3)`` uint8 frames and return read-only private copies."""
    out: list[NDArray[np.uint8]] = []
    for frame in frames:
        if frame.dtype != np.uint8:
            raise ValueError(f"frames must be uint8, got {frame.dtype}")
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] == 0 or frame.shape[1] == 0:
            raise ValueError(f"frames must be (H, W, 3), got {frame.shape}")
        copy = np.array(frame, dtype=np.uint8, copy=True, order="C")
        copy.setflags(write=False)
        out.append(copy)
    return tuple(out)


@dataclass(frozen=True, slots=True, eq=False)
class CaptionRequest:
    """Keyframes of one segment plus the physics facts to stay consistent with.

    ``frames[i]`` is an ``(H, W, 3)`` uint8 RGB keyframe taken at ``timestamps_sec[i]`` (finite
    seconds from episode start, taken from persisted ``frame_timestamps_sec``, never recomputed).
    Frames are copied into read-only arrays at construction. ``eq=False``: identity comparison
    and hash (numpy ``==`` on arrays is ambiguous).

    ``prompt`` (ADR-0004): when set it REPLACES the provider's default fact-injected prompt, so
    the caller (L3 ``pipeline/``, which owns the human-readable fact vocabulary) can pass its own
    text without L2 importing L3. The provider still validates frames and timeouts, and still
    sends the frames. It must hash the prompt it actually sends (the override, not the default)
    into the response-cache key ``(provider, model, prompt_hash, image_hashes)`` of the API
    tier (``api_guard.make_cache_key``), so cached answers never cross prompts. ``None`` keeps
    the provider default; an empty or blank string is rejected.
    """

    frames: tuple[NDArray[np.uint8], ...]
    timestamps_sec: tuple[float, ...]
    facts: PhysicsFacts
    language: str = "en"  # canonical caption language (CLAUDE.md section 4.4)
    prompt: str | None = None  # full prompt override (ADR-0004); None = provider default

    def __post_init__(self) -> None:
        if len(self.frames) == 0:
            raise ValueError("CaptionRequest needs at least one frame")
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("CaptionRequest.prompt must be non-empty when set (use None)")
        if len(self.frames) != len(self.timestamps_sec):
            raise ValueError("frames and timestamps_sec must have the same length")
        for t in self.timestamps_sec:
            if not math.isfinite(t) or t < 0.0:
                raise ValueError(f"timestamps_sec must be finite and >= 0, got {t}")
        object.__setattr__(self, "frames", _freeze_frames(self.frames))


@dataclass(frozen=True, slots=True)
class CaptionResult:
    text: str
    language: str
    model: ProviderInfo = field(compare=False)
    usage: Usage | None = None  # None for local/mock providers (informational, see UsageSink)

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValueError("caption text must be non-empty")


@runtime_checkable
class Captioner(Provider, Protocol):
    """VLM captioner; runs only on eligible rendered segments (CLAUDE.md section 2.2)."""

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        """Caption one segment; a timeout raises ``ProviderUnavailableError`` (None = no limit)."""
        ...


# ----------------------------------------------------------------------------- structured LLM
@dataclass(frozen=True, slots=True)
class StructuredResult[T: BaseModel]:
    """A validated value plus the usage aggregated over ALL attempts (None if never paid)."""

    value: T
    usage: Usage | None = None


@runtime_checkable
class StructuredLLM(Provider, Protocol):
    """LLM whose output is validated against a pydantic schema (query router, fallback)."""

    def generate_json[T: BaseModel](
        self,
        prompt: str,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        """Return a validated ``schema`` instance with aggregated usage.

        Retries up to ``max_retries`` times after the first attempt; raises
        :class:`StructuredOutputError` when no attempt validates. ``timeout_sec`` bounds each
        attempt; a timeout raises ``ProviderUnavailableError``. ``api`` implementations call
        ``UsageSink.check`` before and ``record`` after EVERY attempt (see :class:`UsageSink`);
        the returned usage is informational.
        """
        ...


# ----------------------------------------------------------------------------- judge
@dataclass(frozen=True, slots=True, eq=False)
class JudgeRequest:
    """One (query, candidate) pair to grade 0-4 (Tier-2 Silver+ labels, CLAUDE.md section 4.6).

    Optional ``frames`` are copied into read-only ``(H, W, 3)`` uint8 arrays at construction;
    ``eq=False`` (identity comparison and hash).

    ``prompt`` (ADR-0004, update P3-05f1): when set it REPLACES the provider's default judge
    prompt, mirroring :attr:`CaptionRequest.prompt`. The caller (the L5 Tier 2 labeler, which
    owns the rubric and the segment rendering) then sends the clean ``query`` and the factual
    ``candidate_caption`` as data and the full rubric plus answer-format instructions as
    ``prompt``. The provider still validates the answer against the 0-4 ``JudgeVerdict`` schema
    and still sends the frames. An API-tier provider must hash the prompt it actually sends
    (``providers._generative.resolve_judge_prompt``) into the response-cache key
    ``(provider, model, prompt_hash, image_hashes)`` (``api_guard.make_cache_key``), so cached
    verdicts never cross prompts. ``None`` keeps the provider default; an empty or blank string
    is rejected.
    """

    query: str
    candidate_caption: str
    facts: PhysicsFacts | None = None
    frames: tuple[NDArray[np.uint8], ...] = ()
    prompt: str | None = None  # full prompt override (ADR-0004); None = provider default

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must be non-empty")
        if self.prompt is not None and not self.prompt.strip():
            raise ValueError("JudgeRequest.prompt must be non-empty when set (use None)")
        object.__setattr__(self, "frames", _freeze_frames(self.frames))


class JudgeVerdict(BaseModel):
    """Relevance grade 0 (irrelevant) .. 4 (perfect) with a short rationale."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    grade: int = Field(ge=0, le=4)
    rationale: str = ""
    usage: Usage | None = None  # None for local/mock providers (informational)


@runtime_checkable
class Judge(Provider, Protocol):
    """Multimodal relevance judge. ``api`` tier is allowlisted for this task only (section 2.2)."""

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict: ...


# ----------------------------------------------------------------------------- policy generator
PolicyRole = Literal["user", "assistant"]
_PROMPT_VERSION_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_POLICY_NEW_TOKENS = 8192


@dataclass(frozen=True, slots=True)
class PolicyMessage:
    """One chat message of a policy-generation request (``content`` is non-blank text)."""

    role: PolicyRole
    content: str

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {self.role!r}")
        if not self.content.strip():
            raise ValueError("PolicyMessage.content must be non-blank")


@dataclass(frozen=True, slots=True)
class PolicyRequest:
    """One generation call of Code as Search Policies (ADR-0024 D-6).

    ``system`` is the rules and SDK reference, ``messages`` the history (the first message is a
    ``user`` message, roles alternate, the last is a ``user`` message: the task, then after a repair
    round the observation with the errors as data). ``prompt_version`` (``casp-gen-v1``) is part of
    the partition id. ``max_new_tokens`` has no default (decoding options are part of the options
    hash). :attr:`content_sha256` is the provider-independent request key.
    """

    system: str
    messages: tuple[PolicyMessage, ...]
    prompt_version: str
    max_new_tokens: int

    def __post_init__(self) -> None:
        if not self.system.strip():
            raise ValueError("PolicyRequest.system must be non-blank")
        if not _PROMPT_VERSION_RE.fullmatch(self.prompt_version):
            raise ValueError(f"prompt_version must match {_PROMPT_VERSION_RE.pattern}")
        if not 1 <= self.max_new_tokens <= MAX_POLICY_NEW_TOKENS:
            raise ValueError(
                f"max_new_tokens must be in 1..{MAX_POLICY_NEW_TOKENS}, got {self.max_new_tokens}"
            )
        messages = tuple(self.messages)
        if not messages:
            raise ValueError("messages must not be empty")
        for i, message in enumerate(messages):
            if not isinstance(message, PolicyMessage):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"messages must be PolicyMessage, got {type(message).__name__}")
            if message.role != ("user" if i % 2 == 0 else "assistant"):
                raise ValueError("messages must alternate user, assistant, ... starting with user")
        if messages[-1].role != "user":
            raise ValueError("the last message must be a user message")
        object.__setattr__(self, "messages", messages)

    @property
    def content_sha256(self) -> str:
        """sha256 of the canonical JSON of system, messages, prompt version and token limit."""
        material: dict[str, JsonValue] = {
            "system": self.system,
            "messages": [[m.role, m.content] for m in self.messages],
            "prompt_version": self.prompt_version,
            "max_new_tokens": self.max_new_tokens,
        }
        return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """The RAW model text of one generation call, its usage and the request key.

    ``text`` is exactly what the model produced (possibly empty or truncated at
    ``max_new_tokens``): extracting the fenced code block is the job of ``casp/generate.py``, the
    provider knows nothing about PolicyPy. ``usage`` counts the tokens of the call (``calls=1``,
    ``cost_usd=0`` for mock and local); ``request_sha256`` is the implementation's request key
    (64 hex, for the mock tier :attr:`PolicyRequest.content_sha256`).
    """

    text: str
    usage: Usage
    request_sha256: str

    def __post_init__(self) -> None:
        if not _SHA256_RE.fullmatch(self.request_sha256):
            raise ValueError("request_sha256 must be 64 lowercase hex characters")


@runtime_checkable
class PolicyGenerator(Provider, Protocol):
    """Policy-program generator (task ``casp_gen``; tiers mock and local, no api in this
    iteration, ADR-0024 D-6, D-13). Returns raw text plus usage and never extracts code.

    Local implementations decode greedily with the pinned ``max_new_tokens``; greedy output is a
    configuration, not a bit-for-bit promise (replay never calls the model).
    """

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        """One completion; a timeout raises ``ProviderUnavailableError`` (None: no limit)."""
        ...


# ----------------------------------------------------------------------------- embodied reasoner
ER_TOOLS: tuple[str, ...] = ("code_execution",)
"""Tools an :class:`ERRequest` may enable (ADR-0023 D-1: the ``code_execution`` ablation only).
Google Search grounding is never allowed."""


@dataclass(frozen=True, slots=True, eq=False)
class ERFrame:
    """One labelled RGB keyframe for an embodied-reasoning request (ADR-0023 D-1).

    ``image`` is an ``(H, W, 3)`` uint8 RGB array, copied into a read-only private array at
    construction; ``t_sec`` is the persisted ``frame_timestamps_sec`` value of the frame (never
    ``k / fps``, invariant 2); ``camera`` is the camera name; ``label`` is the single token that
    the answer uses to refer to the frame (``F07``, ``F07T``, ``K1``). ``eq=False``: identity
    comparison and hash (numpy ``==`` on arrays is ambiguous).

    An implementation sends :attr:`text` as a text part IMMEDIATELY BEFORE the image, whether the
    request travels interactively or in a batch, so both build the same logical request.
    """

    image: NDArray[np.uint8]  # shape: (H, W, 3), RGB
    t_sec: float
    camera: str
    label: str

    def __post_init__(self) -> None:
        if not math.isfinite(self.t_sec) or self.t_sec < 0.0:
            raise ValueError(f"t_sec must be finite and >= 0, got {self.t_sec}")
        if not self.camera.strip():
            raise ValueError("camera must be non-empty")
        if not self.label or self.label.split() != [self.label]:
            raise ValueError(
                f"label must be one non-empty token without whitespace: {self.label!r}"
            )
        (frozen,) = _freeze_frames((self.image,))
        object.__setattr__(self, "image", frozen)

    @property
    def text(self) -> str:
        """``"<label> t=<t_sec to 3 decimals>s"``, e.g. ``F07 t=3.500s`` (keyframe rule)."""
        return f"{self.label} t={self.t_sec:.3f}s"

    @property
    def image_sha256(self) -> str:
        """Image identity: ``sha256(b"RGB" || H (4 bytes, big endian) || W (4 bytes, big endian) ||
        pixel bytes)`` over the decoded array, independent of the encoder and of inline versus
        uploaded transport (ADR-0023 D-1). The cache key of the API guard uses it."""
        height, width = int(self.image.shape[0]), int(self.image.shape[1])
        digest = hashlib.sha256()
        digest.update(b"RGB")
        digest.update(height.to_bytes(4, "big"))
        digest.update(width.to_bytes(4, "big"))
        digest.update(np.ascontiguousarray(self.image).tobytes())
        return digest.hexdigest()


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ERRequest:
    """One embodied-reasoning request: media, the prompt and the generation settings.

    The caller (L3 ``pipeline/``, L4 ``search/`` for the media route, L5 ``ltr/_labels`` for the
    judge) owns the prompt text (ADR-0004 prompt ownership); the provider never writes task
    prompts. ``frames`` (labelled, in send order) and ``video`` (the stored MP4 bytes of the
    documented-prompt comparability item) are mutually exclusive; both empty is a text-only
    request. ``max_output_tokens`` has no default: it includes thought tokens and must be
    explicit on every request (ADR-0023 D-1). ``thinking_level`` defaults to ``low`` (the ER 2
    default ``high`` bills thoughts as output). ``tools`` is empty except in the
    ``code_execution`` ablation. ``repeat`` (1-based) separates repeatability runs in the cache
    key; the base run is 1. An API implementation must hash the system instruction, prompt, schema,
    the frames' :attr:`ERFrame.image_sha256` (or the video bytes) in send order and the
    generation settings into the response-cache key, so the same logical request has the same key
    interactively and in a batch.
    """

    prompt: str
    max_output_tokens: int
    frames: tuple[ERFrame, ...] = ()
    video: bytes | None = None
    system_instruction: str | None = None
    thinking_level: ThinkingLevel = "low"
    tools: tuple[str, ...] = ()
    repeat: int = 1

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("ERRequest.prompt must be non-empty")
        if self.system_instruction is not None and not self.system_instruction.strip():
            raise ValueError("ERRequest.system_instruction must be non-empty when set (use None)")
        if self.max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be > 0, got {self.max_output_tokens}")
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {', '.join(THINKING_LEVELS)}, "
                f"got {self.thinking_level!r}"
            )
        unknown = sorted(set(self.tools) - set(ER_TOOLS))
        if unknown:
            raise ValueError(f"unsupported tools {unknown}; allowed: {', '.join(ER_TOOLS)}")
        if self.repeat < 1:
            raise ValueError(f"repeat is 1-based, got {self.repeat}")
        frames = tuple(self.frames)
        for frame in frames:
            if not isinstance(frame, ERFrame):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"frames must be ERFrame instances, got {type(frame).__name__}")
        if self.video is not None:
            if len(self.video) == 0:
                raise ValueError("video must be non-empty bytes when set (use None)")
            if frames:
                raise ValueError("frames and video are mutually exclusive")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "tools", tuple(self.tools))


@runtime_checkable
class EmbodiedReasoner(Provider, Protocol):
    """Embodied-reasoning model (Gemini Robotics ER 2 or the pinned local baseline), ADR-0023.

    Same shape as :class:`StructuredLLM` with media: the answer is validated against a pydantic
    ``schema`` of ``robosearch.schemas.er``. ``api`` implementations (tasks ``er_bench``,
    ``er_judge``, ``er_annotate``, ``media_query``, ``er_agent``) are reached only through the
    budgeted API guard and never from the serving path; the ``mlx_local`` baseline
    (``er_baseline``) never spends money.
    """

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        """Return a validated ``schema`` instance with usage aggregated over ALL attempts.

        Retries up to ``max_retries`` times after the first attempt when the answer fails schema
        or code validation (each attempt is paid and recorded, the payload is not cached); raises
        :class:`StructuredOutputError` when no attempt validates. ``timeout_sec`` bounds each
        attempt; a timeout raises ``ProviderUnavailableError``. ``api`` implementations call
        ``UsageSink.check`` before and ``record`` after EVERY attempt (see :class:`UsageSink`);
        the returned usage is informational. A model that stops at its output cap (status
        ``incomplete``) is a ``ProviderError`` that is not retried.
        """
        ...


# ----------------------------------------------------------------------------- embodied agent turns
_TOOL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_HEX64_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ERToolDeclaration(BaseModel):
    """A function the model may call (ADR-0023 addendum A-20).

    ``parameters_schema`` is the JSON schema of the arguments, normally
    ``gemini_response_schema(<args model>)`` of ``robosearch.schemas.er`` (an object schema using
    only keywords the Gemini structured output honours). :attr:`schema_sha256` covers the name, the
    description and the schema, so a changed declaration is a different request key.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = Field(min_length=1)
    parameters_schema: dict[str, JsonValue]

    @model_validator(mode="after")
    def _well_formed(self) -> ERToolDeclaration:
        if _TOOL_NAME_PATTERN.fullmatch(self.name) is None:
            raise ValueError(f"tool name must match {_TOOL_NAME_PATTERN.pattern}: {self.name!r}")
        if not self.description.strip():
            raise ValueError("tool description must not be blank")
        if self.parameters_schema.get("type") != "object":
            raise ValueError("parameters_schema must be an object schema")
        canonical_json_bytes(self.parameters_schema)  # JSON-clean, no NaN
        return self

    @property
    def schema_sha256(self) -> str:
        """sha256 of the canonical JSON of ``{name, description, parameters_schema}``."""
        material = {
            "name": self.name,
            "description": self.description,
            "parameters_schema": self.parameters_schema,
        }
        return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


class ERToolCall(BaseModel):
    """A call the model made: an id that the result must repeat, the tool name and the arguments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue] = Field(default_factory=lambda: {})

    @model_validator(mode="after")
    def _finite(self) -> ERToolCall:
        canonical_json_bytes(self.arguments)  # ValueError on NaN or infinity
        return self

    @property
    def arguments_json(self) -> str:
        """Canonical JSON of the arguments (sorted keys, compact), as the trace stores it."""
        return canonical_json_bytes(self.arguments).decode("utf-8")


class ERToolResult(BaseModel):
    """The loop's answer to one call (``call_id`` and ``name`` repeat the call's)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    text: str = Field(min_length=1)
    is_error: bool = False


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ERAgentMessage:
    """One message of the history that an agent request resends in full on every turn.

    * ``user``: ``text`` and/or labelled ``frames``; the first message and every reminder.
    * ``model``: what the model said: ``text`` and/or ``tool_calls``, plus its ``thought_signature``
      (opaque; stored and returned UNCHANGED). No frames.
    * ``tool``: one result per call of the preceding ``model`` message (``tool_results``), with
      optional ``text`` and ``frames`` that accompany them (the observation of an attempt).
    """

    role: Literal["user", "model", "tool"]
    text: str = ""
    frames: tuple[ERFrame, ...] = ()
    tool_calls: tuple[ERToolCall, ...] = ()
    tool_results: tuple[ERToolResult, ...] = ()
    thought_signature: str | None = None

    def __post_init__(self) -> None:
        frames, calls, results = (
            tuple(self.frames),
            tuple(self.tool_calls),
            tuple(self.tool_results),
        )
        for frame in frames:
            if not isinstance(frame, ERFrame):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"frames must be ERFrame instances, got {type(frame).__name__}")
        has_content = bool(self.text.strip()) or bool(frames)
        if self.role == "user":
            if calls or results or self.thought_signature is not None:
                raise ValueError("a user message has no calls, results or thought_signature")
            if not has_content:
                raise ValueError("a user message needs text or frames")
        elif self.role == "model":
            if results or frames:
                raise ValueError("a model message has no results or frames")
            if not self.text.strip() and not calls:
                raise ValueError("a model message needs text or tool_calls")
            ids = [c.call_id for c in calls]
            if len(set(ids)) != len(ids):
                raise ValueError("call ids must be unique within a message")
        else:
            if calls or self.thought_signature is not None:
                raise ValueError("a tool message has no calls or thought_signature")
            if not results:
                raise ValueError("a tool message needs tool_results")
            ids = [r.call_id for r in results]
            if len(set(ids)) != len(ids):
                raise ValueError("result call ids must be unique within a message")
        if self.thought_signature is not None and not self.thought_signature:
            raise ValueError("thought_signature must be non-empty when set (use None)")
        object.__setattr__(self, "frames", frames)
        object.__setattr__(self, "tool_calls", calls)
        object.__setattr__(self, "tool_results", results)

    def json_material(self) -> dict[str, JsonValue]:
        return {
            "role": self.role,
            "text": self.text,
            "frames": [
                {"text": f.text, "camera": f.camera, "image_sha256": f.image_sha256}
                for f in self.frames
            ],
            "tool_calls": [
                {"call_id": c.call_id, "name": c.name, "arguments": c.arguments}
                for c in self.tool_calls
            ],
            "tool_results": [r.model_dump(mode="json") for r in self.tool_results],
            "thought_signature": self.thought_signature,
        }


@dataclass(frozen=True, slots=True, eq=False, kw_only=True)
class ERAgentRequest:
    """One turn of a function-calling episode: the full history and the tools on offer.

    Stateless (``store=false``): ``messages`` is the whole history, resent on every turn. The first
    message is a ``user`` message and the last is never a ``model`` message (the model speaks
    next); every call id of a ``model`` message is answered by exactly one result of the
    ``tool`` message that follows it, and a ``tool`` message follows only a ``model`` message with
    calls. ``max_output_tokens`` (thought tokens included) has no default; ``thinking_level``
    defaults to ``low``. :attr:`content_sha256` is the provider-independent part of the request
    key: an implementation folds provider, model and generation settings it adds into the actual
    cache key, so the same history is a cache hit.
    """

    system_instruction: str
    messages: tuple[ERAgentMessage, ...]
    tools: tuple[ERToolDeclaration, ...]
    max_output_tokens: int
    thinking_level: ThinkingLevel = "low"

    def __post_init__(self) -> None:
        if not self.system_instruction.strip():
            raise ValueError("ERAgentRequest.system_instruction must be non-empty")
        if self.max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be > 0, got {self.max_output_tokens}")
        if self.thinking_level not in THINKING_LEVELS:
            raise ValueError(
                f"thinking_level must be one of {', '.join(THINKING_LEVELS)}, "
                f"got {self.thinking_level!r}"
            )
        messages, tools = tuple(self.messages), tuple(self.tools)
        if not messages:
            raise ValueError("messages must not be empty")
        if not tools:
            raise ValueError("tools must not be empty (the episode ends with a call to finish)")
        names = [t.name for t in tools]
        if len(set(names)) != len(names):
            raise ValueError("tool names must be unique")
        if messages[0].role != "user":
            raise ValueError("the first message must be a user message")
        if messages[-1].role == "model":
            raise ValueError("the last message must not be a model message")
        seen_ids: set[str] = set()
        previous: ERAgentMessage | None = None
        for message in messages:
            if not isinstance(message, ERAgentMessage):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"messages must be ERAgentMessage, got {type(message).__name__}")
            owed = previous.tool_calls if previous is not None and previous.role == "model" else ()
            if message.role == "tool":
                if {(r.call_id, r.name) for r in message.tool_results} != {
                    (c.call_id, c.name) for c in owed
                }:
                    raise ValueError("a tool message must answer exactly the calls before it")
            elif owed:
                raise ValueError("every tool call needs a result in the next message")
            if message.role == "model":
                ids = {c.call_id for c in message.tool_calls}
                if ids & seen_ids:
                    raise ValueError("call ids must be unique within a request")
                seen_ids |= ids
            previous = message
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "tools", tools)

    @property
    def content_sha256(self) -> str:
        """sha256 of the canonical JSON of the system text, every message (frames by text, camera
        and :attr:`ERFrame.image_sha256`), the tools' :attr:`ERToolDeclaration.schema_sha256` in
        order, ``max_output_tokens`` and ``thinking_level``."""
        material: dict[str, JsonValue] = {
            "system_instruction": self.system_instruction,
            "messages": [m.json_material() for m in self.messages],
            "tools": [t.schema_sha256 for t in self.tools],
            "max_output_tokens": self.max_output_tokens,
            "thinking_level": self.thinking_level,
        }
        return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


@dataclass(frozen=True, slots=True)
class ERAgentTurn:
    """One model turn: its text, the calls it made and the identity the trace stores.

    ``text`` is the concatenated text parts; ``response_text`` is the exact deterministic text
    whose sha256 the trace keeps as ``response_sha256`` (text parts plus the canonical JSON of the
    calls). ``thought_signature`` is opaque: store it and return it unchanged in the next request.
    ``request_sha256`` is the implementation's actual request key (:attr:`ERAgentRequest.
    content_sha256` plus what the implementation adds). ``usage`` is informational.

    ``invalid_reason`` is set by the provider adapter when the model's call is unusable: an unknown
    tool, arguments that fail the tool's argument model, or no call at all (``None`` for a valid
    first call). Such a turn is RETURNED, never raised: the loop answers it with an error result
    or a reminder and it still costs a turn. Calls after the first are the loop's ``ignored: one
    call per turn`` case and are not judged here.
    """

    text: str
    tool_calls: tuple[ERToolCall, ...]
    thought_signature: str | None
    usage: Usage | None
    request_sha256: str
    response_text: str
    served_model_version: str | None = None
    invalid_reason: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.invalid_reason is None

    def __post_init__(self) -> None:
        if _HEX64_PATTERN.fullmatch(self.request_sha256) is None:
            raise ValueError("request_sha256 must be 64 lower-case hex digits")
        if self.thought_signature is not None and not self.thought_signature:
            raise ValueError("thought_signature must be non-empty when set (use None)")
        object.__setattr__(self, "tool_calls", tuple(self.tool_calls))


@runtime_checkable
class ERAgentReasoner(Provider, Protocol):
    """Multi-turn function-calling embodied reasoner for the task ``er_agent`` (ADR-0023 A-20).

    Rules: stateless (``store=false``; the full history is resent on every turn); a
    ``thought_signature`` is stored and returned unchanged; the same history is a response-cache
    hit (the key covers :attr:`ERAgentRequest.content_sha256` and the provider, model and options);
    the loop accepts at most ONE tool call per turn (an extra call receives an error result
    ``ignored: one call per turn``, because every call id needs a result); calls block (the loop
    executes the call and answers before the next turn); a model answer without a call is an error
    turn that the loop answers with a reminder; the terminal step is a call to ``finish`` (no
    structured-output answer is mixed with function calling). ``api`` implementations are reached
    only through the budgeted guard (``UsageSink.check`` before and ``record`` after every paid
    call); an answer that stops at its output cap is a ``ProviderError`` that is not retried.
    """

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        """One turn for ``request``; a ``timeout_sec`` overrun is ``ProviderUnavailableError``."""
        ...
