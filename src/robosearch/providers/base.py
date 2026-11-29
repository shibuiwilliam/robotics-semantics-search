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

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType
from typing import Literal, Protocol, Self, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.schemas import SegmentDocument
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
    StructuredOutputError,
)
from robosearch.settings import Tier

__all__ = [
    "ApiNotAllowedError",
    "BudgetExceededError",
    "CaptionRequest",
    "CaptionResult",
    "Captioner",
    "ClosableProviderMixin",
    "EmbedRole",
    "ImageTextEmbedder",
    "Judge",
    "JudgeRequest",
    "JudgeVerdict",
    "PhysicsFacts",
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
