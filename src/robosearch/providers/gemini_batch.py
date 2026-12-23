"""Gemini Batch API client behind the API guard (ADR-0023 D-6, P7-F3).

Layer 2 module: imports ``robosearch.schemas``, ``robosearch.settings`` and its provider siblings
(``api_guard``, ``gemini_robotics``, ``_images``). The ``google-genai`` SDK (the ``api`` extra) is
NEVER imported statically: the real client is obtained lazily through
``importlib.import_module("google.genai")`` behind an injectable factory and only once a batch is
actually about to be submitted (a refusal, a dry run and a fully cached run never need the SDK or
the key). Tests inject a fake client. SAFETY-CRITICAL: the closure review P7-RV1 covers it.

What it does
------------
A batch is the SAME logical requests as the interactive path (:func:`gemini_robotics.build_request`
builds them, :func:`gemini_robotics.request_cache_key` keys them), serialised as ``generateContent``
JSONL lines ``{"key": <cache key>, "request": <generateContent request>}`` (same system
instruction, schema, thinking level and output cap; no tools). Results are imported into the
guard's response cache with :func:`gemini_robotics.make_response_payload`, so an interactive call
for the same request is afterwards a ``$0`` cache hit and a batch never re-asks what is cached.

Lifecycle (D-6; every step has a test)::

    plan        drop cached keys, split into chunks bounded by size and request count
    (1) batch_requested event, then ApiGuard.acquire_batch_reservation (estimate = sum of request
        estimates x batch_factor; global AND task budget; one active batch per task)
    (2) upload + create the job (job creation is NOT idempotent, so it happens exactly once)
    (3) batch_job_created event (the caller's run manifest gets the job id), THEN the ``bind`` row
    (4) poll (injectable interval; unknown states keep polling)
    (5) SUCCEEDED: for every answered key without a usage row, ``usage`` rows (cost = max(reported,
        tokens x price) x batch_factor) BEFORE the response cache is written, then one ``settle``
    (6) FAILED / CANCELLED / EXPIRED: import whatever was returned as in (5), then ``settle``
        (release); unanswered keys come back in ``requeue``
    (7) 72 h without a settle: ``reservation_expired_unsettled`` in :meth:`BatchRunner.status`

Rules the code enforces: never a job without an ACTIVE batch reservation of this task that covers
the chunk (re-checked in the ledger right before the upload); every paid operation first needs the
allow flag (:meth:`ApiGuard.require_allowed`); a dry run returns the estimate and nothing else;
if the ledger cannot be appended no reservation exists and so no job; if the job creation call
fails ambiguously (timeout) the reservation is KEPT (the job may exist) and
:class:`BatchJobCreationError` says so; a cache write failure during the import leaves the
reservation unsettled (the usage is recorded, the re-run is idempotent) so a paid answer is never
lost. Result lines that are neither answers nor errors, duplicates and unknown keys are counted
(``malformed_lines``, ``unexpected``), never dropped silently; an unexpected key that reported
tokens is still charged. A result set that shares NO key with the handle (items rebuilt from a
changed config) is charged and then refused with :class:`BatchImportError` BEFORE the settle, and
:meth:`BatchRunner.resume` refuses a rebuilt key set whose digest differs from the job's.
Releasing a job-bound reservation needs the job read as failed / cancelled / expired (or
``force=True``)

Key handling: the key is read only through ``Settings.gemini_api_key`` when the real client is
built; SDK error text is scrubbed of it (and of ``AIza...`` tokens) and the original exception is
never chained, so it reaches no log, ledger, cache file, manifest event or traceback.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import json
import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol, cast

from pydantic import BaseModel

from robosearch.providers._images import encode_png
from robosearch.providers.api_guard import (
    BATCH_KIND,
    CONFIRM_CALLS,
    CONFIRM_COST_USD,
    ApiGuard,
    BatchReservationError,
    BatchReservationInfo,
    BatchUsageEntry,
    DryRunEstimate,
    JsonDict,
    Reservation,
)
from robosearch.providers.gemini_robotics import (
    GEMINI_PROVIDER,
    GeminiAuthError,
    GeminiInvalidRequestError,
    GeminiModelRetiredError,
    GeminiRequest,
    GeminiTransientError,
    TokenEstimator,
    is_api_key_rejection,
    load_token_config,
    make_response_payload,
    request_cache_key,
    scrub_message,
    sdk_http_options,
)
from robosearch.schemas.er import parse_er_json
from robosearch.schemas.errors import ProviderError, ProviderUnavailableError
from robosearch.settings import PROVIDER_TASKS, ProviderTaskConfig, Settings, Tier

__all__ = [
    "BATCH_EVENT_IMPORTED",
    "BATCH_EVENT_JOB_CREATED",
    "BATCH_EVENT_RELEASED",
    "BATCH_EVENT_REQUESTED",
    "BATCH_EVENT_SETTLED",
    "DEFAULT_MAX_CHUNK_BYTES",
    "DEFAULT_MAX_CHUNK_REQUESTS",
    "DEFAULT_POLL_INTERVAL_SEC",
    "FAILURE_STATES",
    "TERMINAL_STATES",
    "BatchChunk",
    "BatchClient",
    "BatchClientFactory",
    "BatchDryRun",
    "BatchError",
    "BatchHandle",
    "BatchImportError",
    "BatchImportReport",
    "BatchItem",
    "BatchJobCreationError",
    "BatchJobInfo",
    "BatchJobStatus",
    "BatchLine",
    "BatchPlan",
    "BatchRunReport",
    "BatchRunner",
    "BatchStatus",
    "EventSink",
    "JobState",
    "batch_line_bytes",
    "build_batch_runner",
    "default_client_factory",
    "generate_content_request",
    "parse_job_state",
    "plan_chunks",
]

_log = logging.getLogger(__name__)

BATCH_EVENT_REQUESTED: Final[str] = "batch_requested"
BATCH_EVENT_JOB_CREATED: Final[str] = "batch_job_created"
BATCH_EVENT_IMPORTED: Final[str] = "batch_imported"
BATCH_EVENT_SETTLED: Final[str] = "batch_settled"
BATCH_EVENT_RELEASED: Final[str] = "batch_released"

DEFAULT_POLL_INTERVAL_SEC: Final[float] = 60.0
DEFAULT_MAX_CHUNK_BYTES: Final[int] = 200_000_000
"""Bound of one JSONL input file (the service limit is 2 GB; a chunk is also one reservation)."""
DEFAULT_MAX_CHUNK_REQUESTS: Final[int] = 1000
DEFAULT_MAX_POLL_ERRORS: Final[int] = 5
DEFAULT_REQUEST_TIMEOUT_SEC: Final[float] = 120.0
_MAX_MESSAGE_KEPT: Final[int] = 300
_BLOCK_FINISH: Final[frozenset[str]] = frozenset(
    {"SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "RECITATION", "IMAGE_SAFETY"}
)


# =============================================================================== errors
class BatchError(ProviderError):
    """Base of the batch client's own failures."""


class BatchImportError(BatchError):
    """The results of a job could not be imported; the reservation stays held (re-run it)."""


class BatchJobCreationError(BatchError):
    """The create-job call failed AMBIGUOUSLY (timeout, 5xx): the job may exist.

    The reservation is kept (``rid``); look the job up in the console / ``er batch status``,
    bind it (:meth:`BatchRunner.bind_recovered`) or, only after verifying that no job exists
    (the create call may have succeeded server-side), release it with
    ``BatchRunner.release(rid, force=True)`` (an unbound release needs ``force=True``).
    """

    def __init__(self, message: str, *, rid: str) -> None:
        super().__init__(message)
        self.rid: str = rid


# =============================================================================== job states
class JobState(StrEnum):
    """The batch job states this client acts on (everything else keeps polling)."""

    PENDING = "JOB_STATE_PENDING"
    RUNNING = "JOB_STATE_RUNNING"
    SUCCEEDED = "JOB_STATE_SUCCEEDED"
    FAILED = "JOB_STATE_FAILED"
    CANCELLED = "JOB_STATE_CANCELLED"
    EXPIRED = "JOB_STATE_EXPIRED"


FAILURE_STATES: Final[frozenset[JobState]] = frozenset(
    {JobState.FAILED, JobState.CANCELLED, JobState.EXPIRED}
)
TERMINAL_STATES: Final[frozenset[JobState]] = frozenset({JobState.SUCCEEDED, *FAILURE_STATES})


def parse_job_state(raw: object) -> tuple[JobState | None, str]:
    """``(known state or None, raw name)`` of an SDK state (an enum, its name or a string)."""
    name = getattr(raw, "name", None)
    text = name if isinstance(name, str) else str(getattr(raw, "value", raw))
    text = text.strip()
    for state in JobState:
        if text in (state.value, state.name):
            return state, state.value
    return None, text


@dataclass(frozen=True, slots=True)
class BatchJobInfo:
    """A job as the client reports it: ``state`` is ``None`` for a state this client does not
    know (it keeps polling; ``raw_state`` is reported by ``status``)."""

    job: str
    state: JobState | None
    raw_state: str
    output_file: str | None = None


class BatchClient(Protocol):
    """The four calls of the Batch API this module needs (``generateContent`` JSONL batches).

    ``create_batch`` is ``models/{model}:batchGenerateContent`` over an uploaded JSONL file.
    """

    def upload_file(self, *, display_name: str, data: bytes) -> str: ...

    def create_batch(self, *, model: str, file_name: str, display_name: str) -> str: ...

    def get_batch(self, job: str) -> BatchJobInfo: ...

    def download_file(self, file_name: str) -> bytes: ...


BatchClientFactory = Callable[[], BatchClient]
EventSink = Callable[[str, Mapping[str, object]], None]
"""Receives ``(event name, JSON-serialisable payload)`` for the run manifest. Payloads hold ids,
counts and digests only: no key, no path, no media."""


# =============================================================================== request lines
def generate_content_request(request: GeminiRequest) -> JsonDict:
    """The ``generateContent`` request of the logical ``request`` (one batch line's ``request``).

    Parts keep the send order of the interactive path (label text, image, ..., prompt text);
    media travels inline. ``response_schema`` is the same schema the interactive path sends.
    Tools are refused: only interactive ablations use them.
    """
    if request.tools:
        raise ValueError(f"tools are not supported in a batch (got {sorted(request.tools)})")
    parts: list[JsonDict] = []
    for part in request.parts:
        if part.kind == "text":
            parts.append({"text": part.text})
        elif part.kind == "image" and part.image is not None:
            data = base64.b64encode(encode_png(part.image)).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/png", "data": data}})
        elif part.kind == "video" and part.video is not None:
            data = base64.b64encode(part.video).decode("ascii")
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": data}})
    body: JsonDict = {
        "contents": [{"role": "user", "parts": parts}],
        "generation_config": {
            "response_mime_type": "application/json",
            "response_schema": request.schema,
            "max_output_tokens": request.max_output_tokens,
            "thinking_config": {"thinking_level": request.thinking_level},
        },
    }
    if request.system_instruction is not None:
        body["system_instruction"] = {"parts": [{"text": request.system_instruction}]}
    return body


def batch_line_bytes(key: str, request: GeminiRequest) -> bytes:
    """One JSONL line ``{"key", "request"}`` (canonical, ``\\n`` terminated)."""
    line = {"key": key, "request": generate_content_request(request)}
    text = json.dumps(line, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return text.encode("utf-8") + b"\n"


@dataclass(frozen=True, slots=True, eq=False)
class BatchItem:
    """One logical request of a batch; ``schema`` (optional) validates its answer on import."""

    request: GeminiRequest
    schema: type[BaseModel] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class BatchLine:
    """A built JSONL line with its estimates."""

    key: str
    data: bytes
    est_input_tokens: int
    max_output_tokens: int
    schema: type[BaseModel] | None = None


def plan_chunks(
    lines: Sequence[BatchLine], *, max_bytes: int, max_requests: int
) -> list[list[BatchLine]]:
    """Split ``lines`` (order kept) into chunks of at most ``max_requests`` lines and ``max_bytes``
    bytes. A single line above ``max_bytes`` is an error (never silently dropped)."""
    if max_requests < 1:
        raise ValueError(f"max_requests must be >= 1, got {max_requests}")
    if max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1, got {max_bytes}")
    chunks: list[list[BatchLine]] = []
    current: list[BatchLine] = []
    size = 0
    for line in lines:
        if len(line.data) > max_bytes:
            raise ValueError(
                f"request {line.key[:12]} is {len(line.data)} bytes, larger than max_bytes "
                f"({max_bytes}); it cannot be batched"
            )
        if current and (len(current) >= max_requests or size + len(line.data) > max_bytes):
            chunks.append(current)
            current, size = [], 0
        current.append(line)
        size += len(line.data)
    if current:
        chunks.append(current)
    return chunks


@dataclass(frozen=True, slots=True, eq=False)
class BatchChunk:
    """The lines of ONE job and its reservation estimate (sum of request estimates x factor)."""

    lines: tuple[BatchLine, ...]
    estimated_cost_usd: float

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(line.key for line in self.lines)

    @property
    def total_bytes(self) -> int:
        return sum(len(line.data) for line in self.lines)

    @property
    def estimated_input_tokens(self) -> int:
        return sum(line.est_input_tokens for line in self.lines)

    @property
    def estimated_output_tokens(self) -> int:
        return sum(line.max_output_tokens for line in self.lines)

    def jsonl(self) -> bytes:
        return b"".join(line.data for line in self.lines)


@dataclass(frozen=True, slots=True, eq=False)
class BatchPlan:
    """The chunks to submit and the keys skipped because their answer is already cached."""

    chunks: tuple[BatchChunk, ...]
    cached: tuple[str, ...]

    @property
    def request_count(self) -> int:
        return sum(len(c.lines) for c in self.chunks)

    @property
    def estimated_cost_usd(self) -> float:
        return math.fsum(c.estimated_cost_usd for c in self.chunks)

    @property
    def estimated_input_tokens(self) -> int:
        return sum(c.estimated_input_tokens for c in self.chunks)

    @property
    def estimated_output_tokens(self) -> int:
        return sum(c.estimated_output_tokens for c in self.chunks)


@dataclass(frozen=True, slots=True)
class BatchDryRun:
    """What a batch WOULD cost; nothing was reserved, uploaded or written."""

    task: str
    model: str
    requests: int
    cached: int
    chunks: int
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float
    batch_factor: float
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    prices_digest8: str

    @property
    def requires_user_confirmation(self) -> bool:
        """True above $1 or 1,000 calls (CLAUDE.md 2.2 rail 4): the user must approve first."""
        return self.estimated_cost_usd > CONFIRM_COST_USD or self.requests > CONFIRM_CALLS

    def summary(self) -> str:
        return (
            f"{self.task} [{GEMINI_PROVIDER}/{self.model}] batch: {self.requests} request(s) in "
            f"{self.chunks} job(s) ({self.cached} cached), est. ${self.estimated_cost_usd:.4f} "
            f"(input ${self.input_usd_per_mtok}/Mtok, output ${self.output_usd_per_mtok}/Mtok, "
            f"batch factor {self.batch_factor}, prices sha256 {self.prices_digest8})"
        )


# =============================================================================== reports
@dataclass(frozen=True, slots=True, eq=False)
class BatchHandle:
    """A submitted job: its reservation token, job id and the keys it holds."""

    token: Reservation
    job: str
    keys: tuple[str, ...]
    schemas: Mapping[str, type[BaseModel] | None]

    @property
    def rid(self) -> str:
        return self.token.rid

    @property
    def task(self) -> str:
        return self.token.task


@dataclass(frozen=True, slots=True)
class BatchImportReport:
    """The outcome of importing one job (all key tuples are in submission order).

    ``answered`` keys are valid and cached. ``requeue`` = unanswered (``missing``), ``errored``
    and ``invalid`` (an invalid answer is billed but may be retried, D-6); ``incomplete`` (the
    output cap was reached: a higher cap is a new partition) and ``blocked`` are final failures
    and are not re-queued. ``charged`` got a usage row now, ``already_charged`` had one from an
    earlier (crashed) import.
    """

    job: str
    state: JobState | None
    answered: tuple[str, ...] = ()
    charged: tuple[str, ...] = ()
    already_charged: tuple[str, ...] = ()
    charged_usd: float = 0.0
    invalid: tuple[str, ...] = ()
    incomplete: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    errored: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    requeue: tuple[str, ...] = ()
    malformed_lines: int = 0
    settled: bool = False
    already_settled: bool = False


@dataclass(frozen=True, slots=True)
class BatchRunReport:
    """The outcome of :meth:`BatchRunner.run` over all chunks."""

    imports: tuple[BatchImportReport, ...] = ()
    pending: BatchHandle | None = None
    unsubmitted_chunks: int = 0
    dry_run: BatchDryRun | None = None
    cached: tuple[str, ...] = ()

    @property
    def requeue(self) -> tuple[str, ...]:
        return tuple(key for report in self.imports for key in report.requeue)


@dataclass(frozen=True, slots=True)
class BatchJobStatus:
    """A bound job as the service reports it (``error`` when it could not be read)."""

    rid: str
    job: str
    state: str | None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class BatchStatus:
    """``er batch status``: unsettled batch reservations (by rid and job) and, on request, the
    state of their jobs."""

    reservations: tuple[BatchReservationInfo, ...]
    jobs: tuple[BatchJobStatus, ...] = ()

    @property
    def unbound(self) -> tuple[BatchReservationInfo, ...]:
        return tuple(r for r in self.reservations if r.job is None)

    @property
    def expired_unsettled(self) -> tuple[BatchReservationInfo, ...]:
        return tuple(r for r in self.reservations if r.expired_unsettled)

    @property
    def has_problems(self) -> bool:
        return bool(self.unbound or self.expired_unsettled or any(j.error for j in self.jobs))

    def summary(self) -> str:
        if not self.reservations:
            return "no unsettled batch reservation"
        lines: list[str] = []
        for info in self.reservations:
            notes = [f"state {info.state}"]
            if info.job is None:
                notes.append("UNBOUND: recover the job id from the run manifest and bind it")
            if info.flag is not None:
                notes.append(f"{info.flag}: the job may still be billed; resolve it with the user")
            lines.append(
                f"{info.task} rid {info.rid} job {info.job or '-'} est ${info.est_usd:.4f} "
                + "; ".join(notes)
            )
        lines.extend(
            f"job {j.job} (rid {j.rid}): {j.state or 'unreadable'}"
            + (f" ({j.error})" if j.error else "")
            for j in self.jobs
        )
        return "\n".join(lines)


# =============================================================================== results parsing
@dataclass(frozen=True, slots=True)
class _Outcome:
    kind: str  # "ok", "incomplete", "blocked", "invalid", "errored"
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    served_model_version: str | None = None

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.thought_tokens


def _field(obj: object, *names: str) -> object:
    if isinstance(obj, dict):
        mapping = cast("dict[str, object]", obj)
        for name in names:
            if name in mapping:
                return mapping[name]
    return None


def _count(obj: object, *names: str) -> int:
    value = _field(obj, *names)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value)) if math.isfinite(float(value)) else 0


def _parse_outcome(row: Mapping[str, object]) -> _Outcome:
    """One result line (camelCase or snake_case spelling) -> its outcome."""
    raw_response = row.get("response")
    if not isinstance(raw_response, dict) or not raw_response:
        return _Outcome("errored")  # an error line, or a line without an answer
    response = cast("Mapping[str, object]", raw_response)
    usage = _field(response, "usageMetadata", "usage_metadata")
    counts = {
        "input_tokens": _count(usage, "promptTokenCount", "prompt_token_count"),
        "output_tokens": _count(usage, "candidatesTokenCount", "candidates_token_count"),
        "thought_tokens": _count(usage, "thoughtsTokenCount", "thoughts_token_count"),
    }
    served = _field(response, "modelVersion", "model_version")
    served_version = served if isinstance(served, str) and served else None
    candidates = _field(response, "candidates")
    first = (
        cast("Sequence[object]", candidates)[0]
        if isinstance(candidates, list) and candidates
        else None
    )
    finish_raw = _field(first, "finishReason", "finish_reason")
    finish = str(getattr(finish_raw, "name", finish_raw) or "").upper()
    content = _field(first, "content")
    texts: list[str] = []
    parts = _field(content, "parts")
    if isinstance(parts, list):
        for part in cast("Sequence[object]", parts):
            text = _field(part, "text")
            if isinstance(text, str) and _field(part, "thought") is not True:
                texts.append(text)
    text = "".join(texts)
    feedback = _field(response, "promptFeedback", "prompt_feedback")
    prompt_blocked = _field(feedback, "blockReason", "block_reason") is not None
    input_tokens, output_tokens, thought_tokens = (
        counts["input_tokens"],
        counts["output_tokens"],
        counts["thought_tokens"],
    )

    def outcome(kind: str, answer: str) -> _Outcome:
        return _Outcome(kind, answer, input_tokens, output_tokens, thought_tokens, served_version)

    if finish == "MAX_TOKENS":
        return outcome("incomplete", text)
    if (prompt_blocked or finish in _BLOCK_FINISH) and not text.strip():
        return outcome("blocked", "")
    return outcome("ok" if text.strip() else "invalid", text)


# =============================================================================== the runner
class BatchRunner:
    """Reserve, submit, poll and import Gemini batches for ONE api task, behind the guard.

    ``validate(key, payload)`` (optional) may raise to reject an answer on top of the schema
    check (e.g. the frame-label check of the interactive path). ``on_event`` receives the run
    manifest events. ``sleep`` and ``poll_interval_sec`` are injectable (tests never wait).
    """

    def __init__(
        self,
        *,
        task: str,
        model: str,
        guard: ApiGuard,
        settings: Settings,
        client_factory: BatchClientFactory | None = None,
        estimator: TokenEstimator | None = None,
        on_event: EventSink | None = None,
        sleep: Callable[[float], None] | None = None,
        poll_interval_sec: float = DEFAULT_POLL_INTERVAL_SEC,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
        max_chunk_requests: int = DEFAULT_MAX_CHUNK_REQUESTS,
        max_poll_errors: int = DEFAULT_MAX_POLL_ERRORS,
        validate: Callable[[str, JsonDict], None] | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be non-empty")
        if not math.isfinite(poll_interval_sec) or poll_interval_sec < 0:
            raise ValueError("poll_interval_sec must be a finite number >= 0")
        if max_chunk_bytes < 1 or max_chunk_requests < 1 or max_poll_errors < 0:
            raise ValueError("chunk limits must be >= 1 and max_poll_errors >= 0")
        self._task = task
        self._model = model
        self._guard = guard
        self._settings = settings
        self._factory: BatchClientFactory = (
            client_factory
            if client_factory is not None
            else default_client_factory(settings, model)
        )
        self._estimator: TokenEstimator = (
            estimator if estimator is not None else load_token_config()
        )
        self._on_event = on_event
        self._sleep: Callable[[float], None] = sleep if sleep is not None else time.sleep
        self._poll_interval_sec = poll_interval_sec
        self._max_chunk_bytes = max_chunk_bytes
        self._max_chunk_requests = max_chunk_requests
        self._max_poll_errors = max_poll_errors
        self._validate = validate
        self._client_cache: BatchClient | None = None

    # ------------------------------------------------------------------ plumbing
    @property
    def task(self) -> str:
        return self._task

    def _client(self) -> BatchClient:
        if self._client_cache is None:
            self._client_cache = self._factory()
        return self._client_cache

    def _emit(self, name: str, payload: Mapping[str, object]) -> None:
        if self._on_event is not None:
            self._on_event(name, dict(payload))

    def _secrets(self) -> list[str]:
        key = self._settings.gemini_api_key
        if key is None:
            return []
        value = key.get_secret_value()
        return [item for item in dict.fromkeys((value, value.strip())) if item]

    def _translate(self, exc: BaseException, action: str) -> Exception:
        """The scrubbed error of a failed client call (the SDK exception is NOT chained)."""
        status = _status_of(exc)
        message = _scrub(f"{type(exc).__name__}: {exc}", self._secrets())[:_MAX_MESSAGE_KEPT]
        if status in (401, 403) or (status == 400 and is_api_key_rejection(exc)):
            return GeminiAuthError(
                f"{action}: HTTP {status}; restrict the API key in AI Studio and check that it is "
                "the key of this project"
            )
        if status == 404:
            return GeminiModelRetiredError(
                f"{action}: HTTP 404: the job or model was not found (the job may be deleted or "
                "purged, or the model retired: ER rule applies)"
            )
        if status == 400:
            return GeminiInvalidRequestError(f"{action}: HTTP 400 invalid argument: {message}")
        if status is not None and (status == 429 or status >= 500):
            return GeminiTransientError(f"{action}: HTTP {status}: {message}", status=status)
        return BatchError(f"{action} failed: {message}")

    # ------------------------------------------------------------------ planning
    def _check_payload(self, key: str, payload: JsonDict, schema: type[BaseModel] | None) -> None:
        text = payload.get("text")
        if not isinstance(text, str):
            raise ValueError("response payload is malformed")
        if schema is not None:
            parse_er_json(text, schema)
        if self._validate is not None:
            self._validate(key, payload)

    def _is_cached(self, key: str, schema: type[BaseModel] | None) -> bool:
        payload = self._guard.cache.get(key)
        if payload is None:
            return False
        try:
            self._check_payload(key, payload, schema)
        except Exception:  # a stale or invalid cache entry is a miss (as in ApiGuard.call)
            return False
        return True

    def plan(self, items: Sequence[BatchItem]) -> BatchPlan:
        """Chunks to submit (duplicates collapsed, cached answers skipped) with their estimates.

        Pure apart from reading the cache and the price file; needs a price (no price, no batch).
        """
        seen: set[str] = set()
        cached: list[str] = []
        lines: list[BatchLine] = []
        for item in items:
            if item.request.model != self._model:
                raise ValueError(
                    f"request is for model {item.request.model!r}, this runner serves "
                    f"{self._model!r}"
                )
            key = request_cache_key(item.request)
            if key in seen:
                continue
            seen.add(key)
            if self._is_cached(key, item.schema):
                cached.append(key)
                continue
            lines.append(
                BatchLine(
                    key=key,
                    data=batch_line_bytes(key, item.request),
                    est_input_tokens=self._estimator.estimate_input_tokens(item.request),
                    max_output_tokens=item.request.max_output_tokens,
                    schema=item.schema,
                )
            )
        chunks: list[BatchChunk] = []
        for group in plan_chunks(
            lines, max_bytes=self._max_chunk_bytes, max_requests=self._max_chunk_requests
        ):
            estimate = self._guard.estimate_batch_cost(
                GEMINI_PROVIDER,
                self._model,
                [(ln.est_input_tokens, ln.max_output_tokens) for ln in group],
            )
            chunks.append(BatchChunk(lines=tuple(group), estimated_cost_usd=estimate))
        return BatchPlan(chunks=tuple(chunks), cached=tuple(cached))

    def _dry_run_of(self, plan: BatchPlan) -> BatchDryRun:
        price = self._guard.price_of(GEMINI_PROVIDER, self._model)
        return BatchDryRun(
            task=self._task,
            model=self._model,
            requests=plan.request_count,
            cached=len(plan.cached),
            chunks=len(plan.chunks),
            estimated_input_tokens=plan.estimated_input_tokens,
            estimated_output_tokens=plan.estimated_output_tokens,
            estimated_cost_usd=plan.estimated_cost_usd,
            batch_factor=price.batch_factor,
            input_usd_per_mtok=price.input_usd_per_mtok,
            output_usd_per_mtok=price.output_usd_per_mtok,
            prices_digest8=self._guard.price_digest8(),
        )

    def estimate(self, items: Sequence[BatchItem]) -> BatchDryRun:
        """The dry-run estimate of ``items``; reserves, uploads and writes nothing."""
        self._guard.require_allowed(self._task)
        return self._dry_run_of(self.plan(items))

    def _note_dry_run(self, plan: BatchPlan) -> BatchDryRun:
        dry = self._dry_run_of(plan)
        self._guard.note_dry_run(
            DryRunEstimate(
                task=self._task,
                provider=GEMINI_PROVIDER,
                model=self._model,
                calls=dry.requests,
                estimated_cost_usd=dry.estimated_cost_usd,
                estimated_input_tokens=dry.estimated_input_tokens,
                estimated_output_tokens=dry.estimated_output_tokens,
                cached=dry.requests == 0,
            )
        )
        return dry

    # ------------------------------------------------------------------ submit
    def submit(self, items: Sequence[BatchItem]) -> BatchHandle | BatchDryRun | None:
        """Reserve and submit ``items`` as ONE job (they must fit one chunk; see :meth:`run`).

        Returns the handle, the estimate in dry-run mode, or ``None`` when every answer is
        already cached (nothing is reserved). Refused without the allow flag.
        """
        self._guard.require_allowed(self._task)
        plan = self.plan(items)
        if self._guard.dry_run:
            return self._note_dry_run(plan)
        chunks = list(plan.chunks)
        if not chunks:
            return None
        if len(chunks) > 1:
            raise BatchError(
                f"{plan.request_count} requests need {len(chunks)} jobs; "
                "use run() (one job at a time) or raise the chunk limits"
            )
        return self._submit_chunk(chunks[0])

    def _submit_chunk(self, chunk: BatchChunk) -> BatchHandle:
        self._client()  # builds the client (and fails on a missing key) BEFORE reserving anything
        self._emit(
            BATCH_EVENT_REQUESTED,
            {
                "task": self._task,
                "model": self._model,
                "requests": len(chunk.lines),
                "estimated_usd": chunk.estimated_cost_usd,
                "keys_sha256": _keys_digest(chunk.keys),
                "bytes": chunk.total_bytes,
            },
        )
        token = self._guard.acquire_batch_reservation(self._task, chunk.estimated_cost_usd)
        return self.create_job(token, chunk)

    def create_job(self, token: Reservation, chunk: BatchChunk) -> BatchHandle:
        """Upload ``chunk`` and create its job under ``token`` (lifecycle steps 2 and 3).

        Refuses (``BatchReservationError``, nothing sent) unless ``token`` is an ACTIVE batch
        reservation of this task, still in the ledger, that covers the chunk's estimate.
        """
        self._guard.require_allowed(self._task)
        if token.task != self._task:
            raise BatchReservationError(
                f"reservation {token.rid} belongs to task {token.task!r}, not {self._task!r}"
            )
        if token.kind != BATCH_KIND or not self._guard.reservation_active(token):
            raise BatchReservationError(
                f"reservation {token.rid} is not an active batch reservation of {self._task!r}; "
                "no job is created without one"
            )
        if token.estimated_usd + 1e-9 < chunk.estimated_cost_usd:
            raise BatchReservationError(
                f"reservation {token.rid} (${token.estimated_usd:.4f}) is smaller than the chunk "
                f"estimate (${chunk.estimated_cost_usd:.4f})"
            )
        client = self._client()
        display = f"robosearch-{self._task}-{token.rid[:8]}"
        try:
            file_name = client.upload_file(display_name=display, data=chunk.jsonl())
        except Exception as exc:
            error = self._translate(exc, "batch input upload")
            self._guard.release_reservation(token)  # nothing exists remotely that is billable
            raise error from None
        try:
            job = client.create_batch(model=self._model, file_name=file_name, display_name=display)
            if not isinstance(job, str) or not job:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("the service returned no job id")
        except Exception as exc:
            error = self._translate(exc, "batch job creation")
            if isinstance(
                error, (GeminiAuthError, GeminiModelRetiredError, GeminiInvalidRequestError)
            ):
                self._guard.release_reservation(token)  # a 4xx: the job cannot exist
                raise error from None
            raise BatchJobCreationError(
                f"{error}. The job may have been created: the reservation {token.rid} is kept; "
                "check `er batch status` and the console: bind the job if it exists, release the "
                "reservation (force=True) only after verifying that no job exists",
                rid=token.rid,
            ) from None
        try:
            self._emit(
                BATCH_EVENT_JOB_CREATED,
                {
                    "rid": token.rid,
                    "job": job,
                    "task": self._task,
                    "model": self._model,
                    "requests": len(chunk.lines),
                    "keys_sha256": _keys_digest(chunk.keys),
                },
            )
        finally:  # the bind row is written even if the manifest write failed
            self._guard.bind_batch(token, job, keys_sha256=_keys_digest(chunk.keys))
        return BatchHandle(
            token=token,
            job=job,
            keys=chunk.keys,
            schemas={line.key: line.schema for line in chunk.lines},
        )

    def resume(
        self, job: str, items: Sequence[BatchItem], *, expected_keys_sha256: str | None = None
    ) -> BatchHandle | None:
        """A handle for the unsettled reservation bound to ``job`` (after a restart).

        ``items`` are the requests of THAT job (rebuilt deterministically). ``None`` when the
        reservation is already settled: there is nothing left to import. The rebuilt key set must
        equal the one the job was created with: its digest is compared with
        ``expected_keys_sha256`` (the ``keys_sha256`` of the ``batch_job_created`` event) AND
        with the digest stored in the ledger's bind row: every digest that exists must equal it. A
        different set (items rebuilt from a changed config) is refused with
        :class:`BatchImportError` before anything is downloaded, charged or settled. Without any
        digest (a job bound by ``bind_recovered``, or a bind row of an older version) the check
        cannot run and :meth:`import_job` still refuses a result set holding a billed key the
        handle does not expect (it charges it, caches nothing and leaves the job unsettled).
        """
        token = self._guard.find_batch_reservation(job=job)
        if token is None:
            return None
        keys: list[str] = []
        schemas: dict[str, type[BaseModel] | None] = {}
        for item in items:
            key = request_cache_key(item.request)
            if key not in schemas:
                keys.append(key)
                schemas[key] = item.schema
        rebuilt = _keys_digest(keys)
        # every digest we have (the manifest's and the ledger's) must equal the rebuilt one
        for expected in (expected_keys_sha256, token.keys_sha256):
            if expected is not None and rebuilt != expected:
                raise BatchImportError(
                    f"job {job}: the {len(keys)} request(s) rebuilt for the resume are not the "
                    f"ones the job was created with (keys_sha256 {rebuilt[:12]} instead of "
                    f"{expected[:12]}); rebuild them from the ORIGINAL config. Nothing was "
                    f"downloaded, charged or settled; the reservation {token.rid} stays held"
                )
        return BatchHandle(token=token, job=job, keys=tuple(keys), schemas=schemas)

    # ------------------------------------------------------------------ polling
    def wait(self, handle: BatchHandle, *, max_polls: int | None = None) -> BatchJobInfo:
        """Poll until the job is terminal; with ``max_polls`` return the last (possibly
        non-terminal) state after that many reads. A job id was written before this (D-6)."""
        self._guard.require_allowed(self._task)
        client = self._client()
        polls = 0
        errors = 0
        while True:
            try:
                info = client.get_batch(handle.job)
            except Exception as exc:
                error = self._translate(exc, "job poll")
                if isinstance(
                    error, (GeminiAuthError, GeminiModelRetiredError, GeminiInvalidRequestError)
                ):
                    raise error from None
                errors += 1
                if errors > self._max_poll_errors:
                    raise BatchError(
                        f"job poll failed {errors} times in a row: {error}; the reservation "
                        f"{handle.rid} stays held"
                    ) from None
                self._sleep(self._poll_interval_sec)
                continue
            errors = 0
            if info.state in TERMINAL_STATES:
                return info
            polls += 1
            if max_polls is not None and polls >= max_polls:
                return info
            self._sleep(self._poll_interval_sec)

    # ------------------------------------------------------------------ import
    def collect(
        self, handle: BatchHandle, *, max_polls: int | None = None
    ) -> BatchImportReport | None:
        """:meth:`wait`, then :meth:`import_job`; ``None`` while the job is not finished."""
        info = self.wait(handle, max_polls=max_polls)
        if info.state not in TERMINAL_STATES:
            return None
        return self.import_job(handle, info)

    def import_job(self, handle: BatchHandle, info: BatchJobInfo) -> BatchImportReport:
        """Lifecycle steps 5 and 6: charge, cache, settle; idempotent and crash safe.

        A result set holding ANY billed key outside ``handle.keys`` is a mismatch: the answers are
        charged (idempotently per job and key), nothing is cached, ``BatchImportError`` is raised
        and the reservation stays held, so a re-run with the original items completes.

        Order: (a) usage rows for answered keys without one, (b) the response cache, (c) the
        settle row. A failure of (a) or (b) leaves the reservation held and the re-run finishes
        the job without charging twice. ``BudgetExceededError`` is raised only AFTER (b) and (c).
        """
        self._guard.require_allowed(self._task)
        if info.state is None or info.state not in TERMINAL_STATES:
            raise BatchError(f"job {handle.job} is not finished (state {info.raw_state})")
        if self._guard.find_batch_reservation(rid=handle.rid) is None:
            return BatchImportReport(
                job=handle.job, state=info.state, settled=True, already_settled=True
            )
        data = self._download(handle, info)
        outcomes, malformed = _parse_results(data)
        known = set(handle.keys)
        answered: list[str] = []
        invalid: list[str] = []
        incomplete: list[str] = []
        blocked: list[str] = []
        errored: list[str] = []
        payloads: dict[str, JsonDict] = {}
        entries: list[BatchUsageEntry] = []
        for key in handle.keys:
            outcome = outcomes.get(key)
            if outcome is None:
                continue
            kind = outcome.kind
            payload = make_response_payload(
                text=outcome.text,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                thought_tokens=outcome.thought_tokens,
                served_model_version=outcome.served_model_version,
            )
            if kind == "ok":
                try:
                    self._check_payload(key, payload, handle.schemas.get(key))
                except Exception:
                    kind = "invalid"
            if kind == "ok":
                answered.append(key)
                payloads[key] = payload
            elif kind == "invalid":
                invalid.append(key)
            elif kind == "incomplete":
                incomplete.append(key)
            elif kind == "blocked":
                blocked.append(key)
            else:
                errored.append(key)
            if kind in ("ok", "invalid") or (kind != "errored" and outcome.tokens > 0):
                entries.append(
                    BatchUsageEntry(
                        key, outcome.input_tokens, outcome.output_tokens + outcome.thought_tokens
                    )
                )
        unexpected = sorted(k for k in outcomes if k not in known)
        for key in unexpected:  # billed answers of keys we never sent: charged, never cached
            outcome = outcomes[key]
            if outcome.kind != "errored" and outcome.tokens > 0:
                entries.append(
                    BatchUsageEntry(
                        key, outcome.input_tokens, outcome.output_tokens + outcome.thought_tokens
                    )
                )
        missing = tuple(k for k in handle.keys if k not in outcomes)
        billed_unexpected = [
            k for k in unexpected if outcomes[k].kind != "errored" and outcomes[k].tokens > 0
        ]
        # any billed key we did not expect proves the request set was rebuilt differently (even
        # when other keys overlap); no overlap at all is a mismatch too
        mismatch = bool(billed_unexpected) or (
            bool(unexpected) and not any(key in outcomes for key in known)
        )
        share = handle.token.estimated_usd / max(len(handle.keys), 1)
        charge = self._guard.charge_batch_usage(
            handle.token,
            job=handle.job,
            entries=entries,
            provider=GEMINI_PROVIDER,
            model=self._model,
            implausible_cost_usd=share,
        )
        if mismatch:  # charged (idempotent) but unusable as is: cache nothing, do NOT settle
            raise BatchImportError(
                f"job {handle.job}: {len(unexpected)} of its {len(outcomes)} result key(s) "
                f"({len(billed_unexpected)} billed) do not belong to the {len(handle.keys)} "
                "key(s) this handle expects: the request set was rebuilt differently from the "
                "one submitted (e.g. from a changed config). "
                f"{len(charge.charged)} billed answer(s) were charged and none was cached; the "
                f"reservation {handle.rid} stays held (the charge is remembered per job and key: "
                "re-run the import with the ORIGINAL requests, nothing is charged twice)"
                + ("; the budget cap is also exceeded" if charge.over_budget is not None else "")
            )
        failed_puts = 0
        for key, payload in payloads.items():
            try:
                self._guard.cache.put(key, payload)
            except Exception as exc:
                failed_puts += 1
                _log.warning(
                    "batch answer %s could not be cached (%s)", key[:12], type(exc).__name__
                )
        if failed_puts:
            raise BatchImportError(
                f"job {handle.job}: {failed_puts} answer(s) could not be written to the response "
                "cache; their usage is recorded and the reservation stays held: re-run the import"
            )
        requeue_set = {*missing, *errored, *invalid}
        report = BatchImportReport(
            job=handle.job,
            state=info.state,
            answered=tuple(answered),
            charged=charge.charged,
            already_charged=charge.skipped,
            charged_usd=charge.charged_usd,
            invalid=tuple(invalid),
            incomplete=tuple(incomplete),
            blocked=tuple(blocked),
            errored=tuple(errored),
            missing=missing,
            unexpected=tuple(unexpected),
            requeue=tuple(k for k in handle.keys if k in requeue_set),
            malformed_lines=malformed,
            settled=True,
        )
        self._emit(
            BATCH_EVENT_IMPORTED,
            {
                "rid": handle.rid,
                "job": handle.job,
                "state": info.state.value,
                "answered": len(answered),
                "requeue": len(report.requeue),
                "charged_usd": charge.charged_usd,
            },
        )
        self._guard.settle_batch(handle.token, job_terminal=True)  # the state was read as terminal
        self._emit(BATCH_EVENT_SETTLED, {"rid": handle.rid, "job": handle.job})
        if charge.over_budget is not None:
            raise charge.over_budget
        return report

    def _download(self, handle: BatchHandle, info: BatchJobInfo) -> bytes:
        if info.output_file:
            try:
                return self._client().download_file(info.output_file)
            except Exception as exc:
                raise self._translate(exc, "result download") from None
        if info.state is JobState.SUCCEEDED:
            raise BatchImportError(
                f"job {handle.job} succeeded but reports no output file; the reservation "
                f"{handle.rid} stays held"
            )
        return b""  # a failed job without results: release and re-queue everything

    # ------------------------------------------------------------------ whole run
    def run(self, items: Sequence[BatchItem], *, max_polls: int | None = None) -> BatchRunReport:
        """Submit ``items`` chunk by chunk, each: reserve, create, poll, import, settle.

        One chunk at a time (one active batch reservation per task). Stops when a job is not
        finished within ``max_polls`` reads: the report names the pending handle and how many
        chunks were held back. In dry-run mode returns the estimate only.
        """
        self._guard.require_allowed(self._task)
        plan = self.plan(items)
        if self._guard.dry_run:
            return BatchRunReport(dry_run=self._note_dry_run(plan), cached=plan.cached)
        reports: list[BatchImportReport] = []
        for index, chunk in enumerate(plan.chunks):
            handle = self._submit_chunk(chunk)
            report = self.collect(handle, max_polls=max_polls)
            if report is None:
                return BatchRunReport(
                    imports=tuple(reports),
                    pending=handle,
                    unsubmitted_chunks=len(plan.chunks) - index - 1,
                    cached=plan.cached,
                )
            reports.append(report)
        return BatchRunReport(imports=tuple(reports), cached=plan.cached)

    # ------------------------------------------------------------------ status and recovery
    def status(self, *, refresh: bool = False) -> BatchStatus:
        """Unsettled batch reservations by rid and job (ledger only); ``refresh`` also reads the
        state of every bound job from the service (needs the allow flag)."""
        if refresh:
            self._guard.require_allowed(self._task)
        reservations = tuple(self._guard.list_batch_reservations())
        jobs: list[BatchJobStatus] = []
        if refresh:
            client = self._client()
            for info in reservations:
                if info.job is None:
                    continue
                try:
                    state = client.get_batch(info.job).raw_state
                    jobs.append(BatchJobStatus(rid=info.rid, job=info.job, state=state))
                except Exception as exc:
                    message = self._translate(exc, "job poll")
                    jobs.append(
                        BatchJobStatus(rid=info.rid, job=info.job, state=None, error=str(message))
                    )
        return BatchStatus(reservations=reservations, jobs=tuple(jobs))

    def bind_recovered(self, rid: str, job: str) -> None:
        """Bind a job id found in the manifest or console to an unbound reservation (D-6 (3))."""
        token = self._guard.find_batch_reservation(rid=rid)
        if token is None:
            raise BatchReservationError(f"no unsettled batch reservation with rid {rid}")
        self._guard.bind_batch(token, job)

    def release(self, rid: str, *, force: bool = False) -> bool:
        """Settle (release) an unsettled reservation after the orchestrator verified, with the
        user, that no billable job exists. ``False`` when there is nothing to release.

        Nothing is written (``BatchReservationError``) unless one of these holds:

        * the reservation is BOUND to a job that is read now (``get_batch``, needs the allow
          flag) as ``FAILED``, ``CANCELLED`` or ``EXPIRED``: a running job is still billable and a
          ``SUCCEEDED`` one holds paid answers (import it with :meth:`collect`);
        * ``force=True`` is passed explicitly. An UNBOUND reservation always needs it: its job id
          is merely unknown (an ambiguous ``BatchJobCreationError`` timeout may have created the
          job), so look it up in the console, :meth:`bind_recovered` it if it exists and release
          with ``force=True`` only after the user confirmed that no job exists.
        """
        token = self._guard.find_batch_reservation(rid=rid)
        if token is None:
            return False
        job_terminal = False
        if not force:
            if token.job is None:
                raise BatchReservationError(
                    f"reservation {rid} is not bound to a job: the job may still exist (an "
                    "ambiguous create timeout). Look it up and bind_recovered it, or pass "
                    "force=True only after the user confirmed that no billable job exists"
                )
            self._guard.require_allowed(self._task)
            try:
                info = self._client().get_batch(token.job)
            except Exception as exc:
                raise self._translate(exc, "job state read before the release") from None
            if info.state not in FAILURE_STATES:
                raise BatchReservationError(
                    f"reservation {rid}: job {token.job} is {info.raw_state}, not failed, "
                    "cancelled or expired; a live job is billable and a succeeded one must be "
                    "imported (collect). Pass force=True only after the user confirmed that no "
                    "billable job exists"
                )
            job_terminal = True  # the state was read as failed / cancelled / expired just now
        self._guard.settle_batch(token, job_terminal=job_terminal, force=force)
        self._emit(BATCH_EVENT_RELEASED, {"rid": rid, "job": token.job, "forced": force})
        return True


# =============================================================================== helpers
def _keys_digest(keys: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(keys)).encode("utf-8")).hexdigest()


def _status_of(exc: BaseException) -> int | None:
    for name in ("code", "status_code", "status"):
        value = getattr(exc, name, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _scrub(text: str, secrets: Sequence[str]) -> str:
    """The shared scrubber of the interactive provider (key, ``AIza...``, ``key=``, bearer)."""
    return scrub_message(text, secrets)


def _parse_results(data: bytes) -> tuple[dict[str, _Outcome], int]:
    """``({key: outcome}, malformed line count)``; blank lines are ignored, a duplicate key and a
    line that is not a JSON object with a key count as malformed (the first answer wins)."""
    outcomes: dict[str, _Outcome] = {}
    malformed = 0
    for raw in data.splitlines():
        text = raw.strip()
        if not text:
            continue
        try:
            row: object = json.loads(text)
        except ValueError:
            malformed += 1
            continue
        key = _field(row, "key")
        if not isinstance(row, dict) or not isinstance(key, str) or not key or key in outcomes:
            malformed += 1
            continue
        outcomes[key] = _parse_outcome(cast("Mapping[str, object]", row))
    return outcomes, malformed


# =============================================================================== the real client
class _SdkBatchClient:
    """The ``google-genai`` Batch surface behind :class:`BatchClient`.

    NOT exercised against the live service by any default test (no network). The method names and
    keyword arguments were checked offline against ``google-genai`` 3.6.1 (``files.upload(file,
    config)``, ``batches.create(model, src, config)``, ``batches.get(name)``,
    ``files.download(file)``, ``BatchJob.state`` / ``dest.file_name``) and the unit tests run it
    against a fake module. The
    JSONL line body (:func:`generate_content_request`) is the classic ``generateContent`` request,
    not the Interactions shape; its server-side acceptance is unverified. Check it with one tiny
    approved batch before a large run.
    """

    def __init__(self, sdk_client: object) -> None:
        self._client = cast("Any", sdk_client)

    def upload_file(self, *, display_name: str, data: bytes) -> str:
        uploaded = self._client.files.upload(
            file=io.BytesIO(data), config={"display_name": display_name, "mime_type": "jsonl"}
        )
        return str(uploaded.name)

    def create_batch(self, *, model: str, file_name: str, display_name: str) -> str:
        job = self._client.batches.create(
            model=model, src=file_name, config={"display_name": display_name}
        )
        return str(job.name)

    def get_batch(self, job: str) -> BatchJobInfo:
        got = self._client.batches.get(name=job)
        state, raw = parse_job_state(getattr(got, "state", None))
        dest = getattr(got, "dest", None)
        output = getattr(dest, "file_name", None)
        return BatchJobInfo(
            job=job,
            state=state,
            raw_state=raw,
            output_file=output if isinstance(output, str) and output else None,
        )

    def download_file(self, file_name: str) -> bytes:
        content = self._client.files.download(file=file_name)
        if not isinstance(content, (bytes, bytearray)):
            raise TypeError("the service returned a non-bytes result file")
        return bytes(cast("bytes", content))


def default_client_factory(
    settings: Settings, model: str, *, timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC
) -> BatchClientFactory:
    """The real client: ``google.genai.Client(api_key=...)`` imported lazily, built on first use.

    The key is read here and nowhere else; a missing key or SDK raises ``ProviderUnavailableError``
    (the SDK is only imported once a key is known to exist).
    """
    del model  # the model travels with each create call

    def factory() -> BatchClient:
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
                "(uv sync --extra api) to use the gemini_api batch client"
            ) from None
        problem: str | None = None
        client: object = None
        try:
            client_cls = cast("Callable[..., object]", sdk.Client)
            # no SDK-internal retries: ``batches.create`` is not idempotent (a retried create could
            # start a second paid job); the runner owns the ambiguous-create handling
            client = client_cls(api_key=key, http_options=sdk_http_options(timeout_sec))
        except Exception as exc:
            problem = _scrub(f"{type(exc).__name__}: {exc}", [key])
        if problem is not None:  # raised outside the handler: the SDK exception is not chained
            raise ProviderUnavailableError(
                f"the google-genai client could not be built: {problem}"
            ) from None
        return _SdkBatchClient(client)

    return factory


def build_batch_runner(
    task: str,
    cfg: ProviderTaskConfig,
    guard: ApiGuard,
    settings: Settings,
    *,
    client_factory: BatchClientFactory | None = None,
    estimator: TokenEstimator | None = None,
    on_event: EventSink | None = None,
    sleep: Callable[[float], None] | None = None,
    validate: Callable[[str, JsonDict], None] | None = None,
) -> BatchRunner:
    """Build the runner of ``task`` from its ``api`` row. ``cfg.extra`` may hold
    ``batch_poll_interval_sec``, ``batch_max_chunk_bytes``, ``batch_max_chunk_requests`` and
    ``request_timeout_sec`` (all optional)."""
    if cfg.tier is not Tier.API or cfg.provider != GEMINI_PROVIDER:
        raise ValueError(
            f"{task}: the Gemini batch client needs an api row with provider {GEMINI_PROVIDER!r}, "
            f"got tier {cfg.tier.value!r} provider {cfg.provider!r}"
        )
    if task not in PROVIDER_TASKS[GEMINI_PROVIDER]:
        raise ValueError(f"{task}: the {GEMINI_PROVIDER} provider cannot serve this task")
    if not cfg.model:
        raise ValueError(f"{task}: an api row needs a model")
    extra = cfg.extra
    timeout = float(extra.get("request_timeout_sec", DEFAULT_REQUEST_TIMEOUT_SEC))
    return BatchRunner(
        task=task,
        model=cfg.model,
        guard=guard,
        settings=settings,
        client_factory=(
            client_factory
            if client_factory is not None
            else default_client_factory(settings, cfg.model, timeout_sec=timeout)
        ),
        estimator=estimator,
        on_event=on_event,
        sleep=sleep,
        poll_interval_sec=float(extra.get("batch_poll_interval_sec", DEFAULT_POLL_INTERVAL_SEC)),
        max_chunk_bytes=int(extra.get("batch_max_chunk_bytes", DEFAULT_MAX_CHUNK_BYTES)),
        max_chunk_requests=int(extra.get("batch_max_chunk_requests", DEFAULT_MAX_CHUNK_REQUESTS)),
        validate=validate,
    )
