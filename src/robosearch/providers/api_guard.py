"""The API guard: opt-in flag, budget ledger, response cache and dry-run (CLAUDE.md section 2.2).

Layer 2 module: imports only ``robosearch.schemas``, ``robosearch.settings`` and third-party /
standard-library packages (``filelock``, ``yaml``, ``pydantic``). It implements the
:class:`~robosearch.providers.base.UsageSink` Protocol and guard rails 1 to 4 of CLAUDE.md
section 2.2 (rail 5 holds because nothing here reads an API key or logs one, rail 6 is the test
suite). It never reads ``Settings.openai_api_key`` / ``gemini_api_key``.

How ``api`` tier providers use it
---------------------------------
The single choke point is :meth:`ApiGuard.call`. A provider hands it the request identity (for
the cache key), a closure ``fn`` that performs ONE paid request, and a ``parse`` function that
turns the JSON payload into the typed value. The guard then does, in this order:

1. ``require_allowed(task)``: allow flag; index-embedding tasks and the primary ``router_llm``
   are always refused; the task must be configured with ``tier: api`` in the providers config;
2. response-cache lookup; a hit returns at once with ``Usage(cached=True, cost_usd=0)``, never
   calls ``fn``, needs no budget and no ledger;
3. SINGLE-FLIGHT on the cache key (an in-process lock plus ``<cache>/<aa>/<key>.lock``): of N
   concurrent identical calls (threads or processes) exactly one pays, the others wait and then
   read the cache;
4. estimate the cost from ``configs/api_prices.yaml`` (never below ``min_reserve_usd``) and
   RESERVE it: a ``reserve`` row is appended to the shared ledger under a ``FileLock`` after the
   budget test (``spent + live reservations + estimate`` against the global AND the task cap);
5. call ``fn()``;
6. PERSIST the payload in the response cache (a failing cache write only logs a warning);
7. ``record``: one ``usage`` row plus the ``settle`` row of the reservation, written in a single
   append; the cost charged is ``max(reported, tokens x price)``; ``BudgetExceededError`` is
   raised AFTER the write if a cap is now exceeded, so the ledger stays truthful.

Because step 6 precedes step 7, a ``record`` that raises never loses a paid answer: the retry
hits the cache. Retries are the CALLER's job, but every paid attempt MUST go through ``call``
(one ``call`` per attempt) so that the budget is checked before, and recorded after, each
attempt. Providers that cannot use ``call`` must reproduce the same order by hand around
:meth:`ApiGuard.reserve`.

Fail-closed policy
------------------
* No ledger, no paid call: if the ledger cannot be locked and appended (read-only, ENOSPC, path
  is a directory, ...) the reservation fails with ``ProviderUnavailableError`` before ``fn`` runs.
* A ledger that is not provably intact stops all spending: only a torn LAST line (no trailing
  newline, a crash during an append) is tolerated, and the next append truncates it away.
  Any other malformed row, or a usage row with a negative / NaN / infinite / non-numeric cost,
  raises :class:`LedgerCorruptError` naming the line.
* The providers config is mandatory: ``ApiGuard(settings, providers=None)`` loads
  ``settings.load_providers()`` (an invalid file raises). Tasks missing from it, configured with
  a non-api tier, or equal to the primary ``router_llm`` raise ``ApiNotAllowedError``.
* The usage a provider reports is not trusted: the charge is ``max(reported cost_usd, price x
  tokens)``, and a paid usage (``calls > 0``, not cached) with cost 0 AND 0 tokens is rejected
  as ``ProviderUnavailableError("usage report is implausible ...")`` (``call`` still charges the
  reserved estimate and keeps the cached answer).

Budget and reservations (shared across processes)
-------------------------------------------------
Two limits are enforced: the GLOBAL total (all tasks) must stay within ``api_budget_usd`` and one
task's spend within its own ``effective_budget`` (``min(task budget, global)``). Reservations are
rows in the same JSONL ledger, so every process sees them; a reservation counts while it is not
settled, not expired (``reservation_ttl_sec``, default 15 min) and, for a row written on this
host, its owner pid is alive (a killed process stops blocking the budget at once; a call that
outlives the TTL loses its protection). Reservations are TOKEN based: ``acquire_reservation`` /
``reserve`` return a :class:`Reservation` and ``record(..., reservation=token)`` settles exactly
that one, so interleaved or cross-thread use cannot steal another call's reservation.
The Protocol-level pair ``check(task, est)`` / ``record(usage, task=task)`` has no token to carry:
it remembers the reservation id per ``(task, thread)`` as a best-effort fallback (a second
``check`` by the same thread for the same task releases the first; a ``record`` from a thread
that never called ``check`` settles nothing). Use tokens whenever possible.

Ledger format (``Settings.api_ledger_path``, JSON Lines, appended under ``<ledger>.lock``)::

    {"type":"usage","ts":<UTC ISO>,"task","provider","model","calls","input_tokens",
     "output_tokens","cost_usd","cached"}
    {"type":"reserve","rid":<uuid4 hex>,"task","pid","host","est_usd","expires":<unix ts>}
    {"type":"settle","rid"}

Rows without ``type`` (written by the first version) count as ``usage``. The parsed ledger is
kept as a running total keyed by (inode, size, offset), so a ``check`` reads only the bytes
appended since the previous one.

Batch reservations (ADR-0023 D-6, additive)
-------------------------------------------
A Batch API job lives 24 to 48 h and its submitting process exits after the submit, so the 15 min
TTL and the owner-pid rule cannot protect it. A BATCH reservation (``acquire_batch_reservation``)
is therefore different in four ways: its TTL is 72 h (``DEFAULT_BATCH_RESERVATION_TTL_SEC``: 48 h
until ``EXPIRED`` plus 24 h to import); it counts whether or not its owner pid is alive; it is
refused unless the allow flag is set and the task is a configured api task, with the same
global-and-task budget test as any reservation, applied to the estimate ``sum(request
estimate) x batch_factor``; and at most ONE batch reservation per task may be open (also when its
72 h have run out unsettled: that case must be resolved with the user first).

New rows (every key below is OPTIONAL for old rows; old rows parse unchanged)::

    {"type":"reserve", ..., "kind":"batch", "created":<unix ts>}      # batch reservation
    {"type":"bind","rid","job"[,"keys_sha256"]}                       # job id (+ keys digest)
    {"type":"usage", ..., "batch":true, "job", "key"}                 # one answered request

Lifecycle: ``acquire_batch_reservation`` -> (the caller creates the job) -> ``bind_batch`` ->
polling -> ``charge_batch_usage`` (one usage row per answered request key, BEFORE the caller
writes the response cache) -> ``settle_batch`` (a ``settle`` row). A job that ends ``FAILED``,
``CANCELLED`` or ``EXPIRED`` imports whatever it returned and then settles (releases). A
reservation bound to a job is settled only once the job was read as terminal
(``job_terminal=True``) or explicitly forced (``force=True``): a running job is billable.
The optional ``keys_sha256`` of the bind row is the digest of the request keys the job holds; a
resume with another key set is refused before anything is downloaded. The import
is IDEMPOTENT: a usage row with the same ``(job, key)`` is never written twice, so re-running it
after a crash is safe. A batch usage row is charged ``max(reported, tokens x price x
batch_factor)`` (the larger of the provider-reported and the estimated cost, rail 2; the factor,
an optional field of ``configs/api_prices.yaml``, default 1.0, scales the token price only)
and stays fail-closed. A batch reservation still unsettled after 72 h stops counting (its row
has expired) but is REPORTED as ``reservation_expired_unsettled`` by ``list_batch_reservations``
/ ``expired_unsettled_batches``; it is never freed silently earlier and a late
``charge_batch_usage`` still records the real cost.

Compatibility: a usage row of the batch path keeps every legacy key, so a reader that sums
``cost_usd`` of ``usage`` rows and ignores unknown keys gets the same total. The only new ROW
TYPE is ``bind``; the previous version of this reader treats an unknown type as corruption and
stops all spending (fail closed, never a wrong total). This reader still rejects every other
unknown type, an unknown ``kind`` and malformed new keys.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import socket
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

import yaml
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError, field_validator

from robosearch.providers.base import Usage
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    ProviderUnavailableError,
)
from robosearch.settings import ProvidersConfig, Settings, Tier

__all__ = [
    "BATCH_KIND",
    "DEFAULT_BATCH_RESERVATION_TTL_SEC",
    "RESERVATION_EXPIRED_UNSETTLED",
    "ApiGuard",
    "ApiPricesError",
    "BatchChargeResult",
    "BatchReservationError",
    "BatchReservationInfo",
    "BatchUsageEntry",
    "CacheKeyParts",
    "DryRunEstimate",
    "DryRunReport",
    "GuardedResult",
    "LedgerCorruptError",
    "ModelPrice",
    "PaidCallError",
    "PriceTable",
    "ProviderError",
    "Reservation",
    "ResponseCache",
    "default_prices_path",
    "load_price_table",
    "load_price_table_with_digest",
    "make_cache_key",
]

_log = logging.getLogger(__name__)

JsonDict = dict[str, Any]

_EPS: Final[float] = 1e-12
"""Float tolerance so that e.g. 0.1 + 0.2 against a cap of 0.3 is not a false overrun."""

CONFIRM_COST_USD: Final[float] = 1.0
CONFIRM_CALLS: Final[int] = 1000
"""CLAUDE.md 2.2 rail 4: Claude Code must ask the user before a run above $1 or 1,000 calls."""

DEFAULT_MIN_RESERVE_USD: Final[float] = 0.01
DEFAULT_RESERVATION_TTL_SEC: Final[float] = 900.0
DEFAULT_BATCH_RESERVATION_TTL_SEC: Final[float] = 72 * 3600.0
"""ADR-0023 D-6: 48 h until a job is ``EXPIRED`` plus 24 h to import its results."""

BATCH_KIND: Final[str] = "batch"
RESERVATION_EXPIRED_UNSETTLED: Final[str] = "reservation_expired_unsettled"

_KEY_LEN: Final[int] = 64


class LedgerCorruptError(ProviderError):
    """The ledger holds a row that cannot be trusted; all spending stops (fail closed)."""


class BatchReservationError(ProviderError):
    """A batch reservation rule was violated (one per task, not held, not bound, dry run, ...)."""


class PaidCallError(ProviderError):
    """A paid request failed AFTER it may have been billed (e.g. a timeout after the send).

    ``fn`` raises this with the partial/ambiguous :class:`Usage` it knows about; the guard
    records it (an all-zero usage is charged the reserved estimate) and re-raises. A failure
    BEFORE anything was sent must raise a plain exception instead (nothing is recorded).
    """

    def __init__(self, message: str, *, usage: Usage) -> None:
        super().__init__(message)
        self.message: str = message
        self.usage: Usage = usage

    def __reduce__(self) -> tuple[Any, ...]:
        # Keep the concrete subclass (e.g. a provider's "incomplete" error) and any extra
        # attributes: the state dict is restored after the rebuild.
        return (_rebuild_paid_call_error, (type(self), self.message, self.usage), self.__dict__)


def _rebuild_paid_call_error(cls: type[PaidCallError], message: str, usage: Usage) -> PaidCallError:
    return cls(message, usage=usage)


# ----------------------------------------------------------------------------- price table
class ApiPricesError(ValueError):
    """``configs/api_prices.yaml`` is missing, unparsable or invalid."""


class ModelPrice(BaseModel):
    """USD per million tokens; negative, NaN and infinite prices are rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_usd_per_mtok: FiniteFloat = Field(ge=0.0, strict=True)
    output_usd_per_mtok: FiniteFloat = Field(ge=0.0, strict=True)
    batch_factor: FiniteFloat = Field(default=1.0, gt=0.0, le=1.0, strict=True)
    """Multiplier of the standard price for Batch API usage (0 < factor <= 1; the user sets 0.5
    for a documented 50 % discount). Without it a batch is charged at the standard price."""


class PriceTable(BaseModel):
    """``models: {<provider>/<model>: ModelPrice}``; ships empty (prices are never invented)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: dict[str, ModelPrice]

    @field_validator("models")
    @classmethod
    def _keys_are_provider_slash_model(cls, value: dict[str, ModelPrice]) -> dict[str, ModelPrice]:
        for key in value:
            provider, sep, model = key.partition("/")
            if not sep or not provider.strip() or not model.strip():
                raise ValueError(f"price key {key!r} must look like '<provider>/<model>'")
        return value


def default_prices_path() -> Path:
    """Repo-root ``configs/api_prices.yaml`` (cwd-relative outside a source checkout)."""
    candidate = Path(__file__).resolve().parents[3] / "configs" / "api_prices.yaml"
    return candidate if candidate.is_file() else Path("configs/api_prices.yaml")


def load_price_table(path: Path) -> PriceTable:
    """Parse and validate a price file; raise :class:`ApiPricesError` on any problem."""
    return load_price_table_with_digest(path)[0]


def load_price_table_with_digest(path: Path) -> tuple[PriceTable, str]:
    """``(table, first 8 hex of the sha256 of the file bytes)`` from ONE read of ``path``.

    The digest printed by a dry run is therefore always the digest of the table that priced it.
    """
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ApiPricesError(f"cannot read price table {path}: {exc}") from exc
    digest8 = hashlib.sha256(data).hexdigest()[:8]
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ApiPricesError(f"{path} is not valid UTF-8: {exc}") from exc
    try:
        raw: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ApiPricesError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ApiPricesError(f"{path}: top level must be a mapping with a 'models' key")
    try:
        return PriceTable.model_validate(raw), digest8
    except ValidationError as exc:
        details = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in exc.errors()
        )
        raise ApiPricesError(f"{path}: {details}") from exc


# ----------------------------------------------------------------------------- response cache
def _canonical_json(obj: object) -> str:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


@dataclass(frozen=True, slots=True)
class CacheKeyParts:
    """The request identity (besides provider and model) that keys the response cache.

    ``prompt_sha256`` is the hex digest of the full prompt text; ``image_sha256s`` the digests of
    the images, in send order; ``params`` every JSON-serialisable generation parameter that can
    change the answer (temperature, schema name, max tokens, ...).
    """

    prompt_sha256: str
    image_sha256s: tuple[str, ...] = ()
    params: Mapping[str, Any] | None = None


def make_cache_key(
    provider: str,
    model: str,
    prompt_sha256: str,
    image_sha256s: Sequence[str] = (),
    params: Mapping[str, Any] | None = None,
) -> str:
    """``sha256`` (hex) of the canonical JSON of the request identity."""
    identity: JsonDict = {
        "provider": provider,
        "model": model,
        "prompt_sha256": prompt_sha256,
        "image_sha256s": list(image_sha256s),
        "params": {} if params is None else dict(params),
    }
    return hashlib.sha256(_canonical_json(identity).encode("utf-8")).hexdigest()


class ResponseCache:
    """On-disk JSON response cache: ``<directory>/<aa>/<key>.json``.

    Writes are atomic (temp file in the target directory, ``fsync``, ``os.replace``), so a reader
    sees either the whole previous file, the whole new file or nothing. A corrupt or unreadable
    file is a cache MISS (the paid call is simply made again and overwrites it).
    """

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    @property
    def directory(self) -> Path:
        return self._directory

    def path_for(self, key: str) -> Path:
        if len(key) != _KEY_LEN or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("cache key must be a 64-char lowercase hex sha256 digest")
        return self._directory / key[:2] / f"{key}.json"

    def get(self, key: str) -> JsonDict | None:
        path = self.path_for(key)
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):  # missing, unreadable, truncated, bad JSON / UTF-8
            return None
        if not isinstance(raw, dict):
            return None
        return cast("JsonDict", raw)

    def put(self, key: str, payload: Mapping[str, Any]) -> None:
        path = self.path_for(key)
        data = _canonical_json(dict(payload)).encode("utf-8")  # fails before touching the disk
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{key[:8]}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            with suppress(OSError):
                os.unlink(tmp_name)
            raise


# ----------------------------------------------------------------------------- result types
@dataclass(frozen=True, slots=True)
class GuardedResult[T]:
    """A parsed value plus the usage of the call that produced it (informational, see UsageSink)."""

    value: T
    usage: Usage


@dataclass(frozen=True, slots=True)
class DryRunEstimate:
    """What a call WOULD have cost (0 calls and $0 when it would be a cache hit)."""

    task: str
    provider: str
    model: str
    calls: int
    estimated_cost_usd: float
    estimated_input_tokens: int
    estimated_output_tokens: int
    cached: bool


@dataclass(frozen=True, slots=True)
class DryRunReport:
    """Accumulated dry-run estimates of one guard."""

    entries: tuple[DryRunEstimate, ...]

    @property
    def total_calls(self) -> int:
        return sum(e.calls for e in self.entries)

    @property
    def total_cost_usd(self) -> float:
        return math.fsum(e.estimated_cost_usd for e in self.entries)

    @property
    def requires_user_confirmation(self) -> bool:
        """True above $1 or 1,000 calls: Claude Code must then ask the user (CLAUDE.md 2.2)."""
        return self.total_cost_usd > CONFIRM_COST_USD or self.total_calls > CONFIRM_CALLS

    def summary(self) -> str:
        """Human-readable per-task/model breakdown for the dry-run printout."""
        groups: dict[tuple[str, str, str], tuple[int, float]] = {}
        for e in self.entries:
            key = (e.task, e.provider, e.model)
            calls, cost = groups.get(key, (0, 0.0))
            groups[key] = (calls + e.calls, cost + e.estimated_cost_usd)
        lines = [
            f"{task} [{provider}/{model}]: {calls} call(s), est. ${cost:.4f}"
            for (task, provider, model), (calls, cost) in sorted(groups.items())
        ]
        lines.append(f"TOTAL: {self.total_calls} call(s), est. ${self.total_cost_usd:.4f}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------- ledger state
class _Sum:
    """Neumaier-compensated running sum (100k float additions must not drift past the epsilon)."""

    __slots__ = ("_c", "_s")

    def __init__(self) -> None:
        self._s = 0.0
        self._c = 0.0

    def add(self, x: float) -> None:
        t = self._s + x
        if abs(self._s) >= abs(x):
            self._c += (self._s - t) + x
        else:
            self._c += (x - t) + self._s
        self._s = t

    @property
    def value(self) -> float:
        return self._s + self._c


@dataclass(slots=True)
class _Held:
    """A reserve row that has not been settled."""

    rid: str
    task: str
    pid: int
    host: str
    est_usd: float
    expires: float
    kind: str = "interactive"
    job: str | None = None
    created: float | None = None
    keys_sha256: str | None = None


@dataclass(slots=True)
class _LedgerState:
    """Incrementally parsed ledger: valid for ``(inode, offset)``; ``offset`` ends on a newline."""

    inode: int | None = None
    offset: int = 0
    lines: int = 0
    spent_all: _Sum = field(default_factory=_Sum)
    spent_task: dict[str, _Sum] = field(default_factory=dict[str, _Sum])
    held: dict[str, _Held] = field(default_factory=dict[str, _Held])
    batch_charged: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    """``(job, key)`` of every batch usage row: the idempotency memory of the import."""

    def task_spent(self, task: str) -> float:
        total = self.spent_task.get(task)
        return 0.0 if total is None else total.value


def _is_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float))


def _finite_nonneg(value: object) -> float | None:
    if not _is_number(value):
        return None
    number = float(cast("float", value))
    return number if math.isfinite(number) and number >= 0 else None


def _apply_row(state: _LedgerState, raw: object, where: str) -> None:
    """Validate one parsed row and fold it into ``state``; raise ``LedgerCorruptError``."""
    if not isinstance(raw, dict):
        raise LedgerCorruptError(f"{where}: row is not a JSON object")
    row = cast("dict[str, Any]", raw)
    kind: object = row.get("type", "usage")
    task: object = row.get("task")
    if kind == "usage":
        cost = _finite_nonneg(row.get("cost_usd"))
        if cost is None:
            raise LedgerCorruptError(
                f"{where}: cost_usd must be a finite number >= 0, got {row.get('cost_usd')!r}"
            )
        if not isinstance(task, str):
            raise LedgerCorruptError(f"{where}: usage row has no task")
        batch_key = _batch_usage_key(row, where)
        state.spent_all.add(cost)
        state.spent_task.setdefault(task, _Sum()).add(cost)
        if batch_key is not None:
            state.batch_charged.add(batch_key)
    elif kind == "reserve":
        rid, host, pid = row.get("rid"), row.get("host"), row.get("pid")
        est, expires = _finite_nonneg(row.get("est_usd")), row.get("expires")
        if (
            not isinstance(rid, str)
            or not rid
            or not isinstance(task, str)
            or not isinstance(host, str)
            or not _is_number(pid)
            or est is None
            or not _is_number(expires)
            or not math.isfinite(float(cast("float", expires)))
        ):
            raise LedgerCorruptError(f"{where}: malformed reserve row")
        held_kind, job, created = _reserve_extras(row, where)
        state.held[rid] = _Held(
            rid,
            task,
            int(cast("int", pid)),
            host,
            est,
            float(cast("float", expires)),
            kind=held_kind,
            job=job,
            created=created,
        )
    elif kind == "bind":
        rid, job = row.get("rid"), row.get("job")
        if not isinstance(rid, str) or not rid or not isinstance(job, str) or not job:
            raise LedgerCorruptError(f"{where}: malformed bind row")
        digest = row.get("keys_sha256")
        if digest is not None and (not isinstance(digest, str) or not digest):
            raise LedgerCorruptError(f"{where}: malformed bind row (keys_sha256)")
        held = state.held.get(rid)
        if held is None:
            return  # a reservation that was settled (or never seen): nothing to bind
        if held.kind != BATCH_KIND:
            raise LedgerCorruptError(f"{where}: bind row for a non-batch reservation")
        if held.job is not None and held.job != job:
            raise LedgerCorruptError(f"{where}: reservation {rid} is bound to two different jobs")
        held.job = job
        if isinstance(digest, str) and held.keys_sha256 is None:
            held.keys_sha256 = digest
    elif kind == "settle":
        rid = row.get("rid")
        if not isinstance(rid, str) or not rid:
            raise LedgerCorruptError(f"{where}: malformed settle row")
        state.held.pop(rid, None)
    else:
        raise LedgerCorruptError(f"{where}: unknown row type {kind!r}")


def _batch_usage_key(row: Mapping[str, Any], where: str) -> tuple[str, str] | None:
    """``(job, key)`` of a batch usage row, ``None`` for any other usage row (legacy rows too)."""
    flag = row.get("batch")
    if flag is None or flag is False:
        return None
    if flag is not True:
        raise LedgerCorruptError(f"{where}: usage row has a non-boolean 'batch'")
    job, key = row.get("job"), row.get("key")
    if not isinstance(job, str) or not job or not isinstance(key, str) or not key:
        raise LedgerCorruptError(f"{where}: batch usage row needs a job and a key")
    return (job, key)


def _reserve_extras(row: Mapping[str, Any], where: str) -> tuple[str, str | None, float | None]:
    """The optional ``kind`` / ``job`` / ``created`` keys of a reserve row."""
    raw_kind = row.get("kind")
    if raw_kind is not None and raw_kind != BATCH_KIND:
        raise LedgerCorruptError(f"{where}: unknown reservation kind {raw_kind!r}")
    kind = BATCH_KIND if raw_kind == BATCH_KIND else "interactive"
    job = row.get("job")
    if job is not None and (kind != BATCH_KIND or not isinstance(job, str) or not job):
        raise LedgerCorruptError(f"{where}: malformed 'job' on a reserve row")
    created = row.get("created")
    if created is not None and (not _is_number(created) or not math.isfinite(float(created))):
        raise LedgerCorruptError(f"{where}: malformed 'created' on a reserve row")
    return kind, job, None if created is None else float(created)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by someone else
    except OSError:
        return True  # unknown: assume alive (fail closed)
    return True


@dataclass(slots=True)
class Reservation:
    """Token for one reservation (see the module docstring); pass it to ``record``/``release``.

    ``kind`` is ``"interactive"`` or ``"batch"`` (``job`` is the bound batch job id, if any).
    """

    rid: str
    task: str
    estimated_usd: float
    settled: bool = False
    kind: str = "interactive"
    job: str | None = None
    keys_sha256: str | None = None
    """Digest of the request keys of the bound job (set by ``bind_batch``), if it was given."""


@dataclass(frozen=True, slots=True)
class BatchUsageEntry:
    """Usage of ONE answered batch request (``key`` is its response-cache key)."""

    key: str
    input_tokens: int
    output_tokens: int
    reported_cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("a batch usage entry needs a non-empty key")
        for count in (self.input_tokens, self.output_tokens):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
                raise ValueError("batch usage tokens must be integers >= 0")
        if _finite_nonneg(self.reported_cost_usd) is None:
            raise ValueError("reported_cost_usd must be a finite number >= 0")


@dataclass(frozen=True, slots=True)
class BatchChargeResult:
    """What :meth:`ApiGuard.charge_batch_usage` wrote: ``charged`` keys got a usage row now,
    ``skipped`` keys already had one (idempotent re-run). ``over_budget`` is the cap error the
    write caused, RETURNED (not raised) so that the caller can still cache the paid answers and
    settle before raising it."""

    charged: tuple[str, ...]
    skipped: tuple[str, ...]
    charged_usd: float
    over_budget: BudgetExceededError | None = None


@dataclass(frozen=True, slots=True)
class BatchReservationInfo:
    """One unsettled batch reservation, for ``er batch status`` (``job`` None = not bound yet)."""

    rid: str
    task: str
    job: str | None
    est_usd: float
    created: float | None
    expires: float
    state: str  # "active" or "expired_unsettled"

    @property
    def expired_unsettled(self) -> bool:
        return self.state == "expired_unsettled"

    @property
    def flag(self) -> str | None:
        """``reservation_expired_unsettled`` once 72 h passed without a settle, else ``None``."""
        return RESERVATION_EXPIRED_UNSETTLED if self.expired_unsettled else None


def _split_uncharged(
    state: _LedgerState, job: str, entries: Sequence[BatchUsageEntry]
) -> tuple[list[BatchUsageEntry], list[str]]:
    """``(entries without a usage row for (job, key), keys that already have one)``."""
    new: list[BatchUsageEntry] = []
    skipped: list[str] = []
    for item in entries:
        if (job, item.key) in state.batch_charged:
            skipped.append(item.key)
        else:
            new.append(item)
    return new, skipped


def _last_newline_end(handle: Any, end: int) -> int:
    """Offset just past the last ``\\n`` before ``end`` (0 if none)."""
    pos = end
    while pos > 0:
        size = min(4096, pos)
        handle.seek(pos - size)
        chunk: bytes = handle.read(size)
        index = chunk.rfind(b"\n")
        if index >= 0:
            return pos - size + index + 1
        pos -= size
    return 0


def _append(path: Path, payload: bytes) -> None:
    """Append ``payload`` (caller holds the file lock) after dropping any torn tail.

    On any failure the file is rolled back to its size before the call (best effort), so a failed
    reservation leaves no half-written row behind.
    """
    with open(path, "a+b") as handle:
        end = handle.seek(0, os.SEEK_END)
        start = end
        try:
            if end > 0:
                handle.seek(end - 1)
                if handle.read(1) != b"\n":
                    start = _last_newline_end(handle, end)
                    handle.truncate(start)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            with suppress(OSError):
                handle.truncate(start)
            raise


def _encode(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join((_canonical_json(dict(row)) + "\n").encode("utf-8") for row in rows)


# ----------------------------------------------------------------------------- the guard
class ApiGuard:
    """Budget ledger, shared reservations, response cache and dry-run for API-tier providers.

    Implements the :class:`~robosearch.providers.base.UsageSink` Protocol (``check`` /
    ``record``). Thread-safe and process-safe (see the module docstring). ``dry_run=True`` makes
    :meth:`call` estimate only: ``fn`` is never invoked and nothing is written to the ledger or
    the cache. ``providers=None`` loads ``settings.load_providers()``.
    """

    def __init__(
        self,
        settings: Settings,
        providers: ProvidersConfig | None = None,
        *,
        prices_path: Path | None = None,
        dry_run: bool = False,
        min_reserve_usd: float = DEFAULT_MIN_RESERVE_USD,
        reservation_ttl_sec: float = DEFAULT_RESERVATION_TTL_SEC,
        batch_reservation_ttl_sec: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not math.isfinite(min_reserve_usd) or min_reserve_usd < 0:
            raise ValueError("min_reserve_usd must be a finite number >= 0")
        if not math.isfinite(reservation_ttl_sec) or reservation_ttl_sec <= 0:
            raise ValueError("reservation_ttl_sec must be a finite number > 0")
        batch_ttl = (
            DEFAULT_BATCH_RESERVATION_TTL_SEC
            if batch_reservation_ttl_sec is None
            else batch_reservation_ttl_sec
        )
        if not math.isfinite(batch_ttl) or batch_ttl <= 0:
            raise ValueError("batch_reservation_ttl_sec must be a finite number > 0")
        self._settings = settings
        self._providers = providers if providers is not None else settings.load_providers()
        self._prices_path = prices_path if prices_path is not None else default_prices_path()
        self._prices: tuple[PriceTable, str] | None = None  # (table, sha256[:8]) of ONE read
        self._dry_run = dry_run
        self._min_reserve = min_reserve_usd
        self._ttl = reservation_ttl_sec
        self._batch_ttl = batch_ttl
        self._clock = clock
        self._host = socket.gethostname()
        self._cache = ResponseCache(settings.api_cache_dir)
        self._lock = threading.Lock()  # guards _state / _by_key / _dry_entries
        self._state = _LedgerState()
        self._by_key: dict[tuple[str, int], Reservation] = {}
        self._dry_entries: list[DryRunEstimate] = []
        self._key_locks: dict[str, tuple[threading.Lock, int]] = {}
        self._key_locks_guard = threading.Lock()

    # ------------------------------------------------------------------ properties
    @property
    def dry_run(self) -> bool:
        return self._dry_run

    @property
    def cache(self) -> ResponseCache:
        return self._cache

    @property
    def ledger_path(self) -> Path:
        return self._settings.api_ledger_path

    # ------------------------------------------------------------------ policy
    def require_allowed(self, task: str) -> None:
        """Rail 1: allow flag; index embeddings and the primary router are always refused."""
        self._settings.require_api_allowed(task)
        if task == "router_llm":
            raise ApiNotAllowedError(
                "router_llm: the primary router must not use the api tier; only "
                "router_llm_fallback may (CLAUDE.md section 2.2)"
            )
        self._caps(task)

    def _caps(self, task: str) -> tuple[float, float]:
        """``(task_cap_usd, global_cap_usd)``; refuses tasks that are not configured api tasks."""
        global_cap = self._settings.api_budget_usd
        try:
            conf = self._providers.get(task)
        except KeyError as exc:
            raise ApiNotAllowedError(
                f"task {task!r} is not configured in the providers config; "
                "an unconfigured task cannot use the api tier"
            ) from exc
        if conf.tier is not Tier.API:
            raise ApiNotAllowedError(
                f"task {task!r} is configured as tier {conf.tier.value!r}, not an api task"
            )
        return (conf.effective_budget(global_cap), global_cap)

    def _lenient_caps(self, task: str) -> tuple[float, float]:
        """Caps for ``record`` (after the write): an unknown/non-api task has task cap 0."""
        try:
            return self._caps(task)
        except ApiNotAllowedError:
            return (0.0, self._settings.api_budget_usd)

    # ------------------------------------------------------------------ ledger access
    def _unavailable(self, exc: BaseException) -> ProviderUnavailableError:
        return ProviderUnavailableError(
            f"the API ledger {self.ledger_path} is not usable ({type(exc).__name__}: {exc}); "
            "no ledger, no paid call"
        )

    def _file_lock(self) -> FileLock:
        return FileLock(str(self.ledger_path) + ".lock")

    def _refresh(self) -> _LedgerState:
        """Bring the running totals up to date (caller holds ``self._lock``)."""
        path = self.ledger_path
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            self._state = _LedgerState()
            return self._state
        state = self._state
        if state.inode != stat.st_ino or stat.st_size < state.offset:
            state = self._state = _LedgerState(inode=stat.st_ino)
        if stat.st_size == state.offset:
            return state
        with open(path, "rb") as handle:
            handle.seek(state.offset)
            data = handle.read()
        end = data.rfind(b"\n")
        if end < 0:
            return state  # only a torn tail so far: ignored
        consumed = 0
        try:
            for raw in data[: end + 1].split(b"\n")[:-1]:
                state.lines += 1
                consumed += len(raw) + 1
                text = raw.strip()
                if not text:
                    continue
                where = f"{path} line {state.lines}"
                try:
                    parsed: object = json.loads(text.decode("utf-8"))
                except ValueError as exc:
                    raise LedgerCorruptError(f"{where}: not valid JSON ({exc})") from exc
                _apply_row(state, parsed, where)
        except LedgerCorruptError:
            self._state = _LedgerState()  # next call re-reads (and fails) from scratch
            raise
        state.offset += consumed
        return state

    def _is_live(self, held: _Held, now: float) -> bool:
        if held.expires <= now:
            return False
        if held.kind == BATCH_KIND:
            return True  # F1: the submitting process exits while the job runs; only the TTL ends it
        return held.host != self._host or _pid_alive(held.pid)

    def _live(self, state: _LedgerState) -> list[_Held]:
        now = self._clock()
        return [h for h in state.held.values() if self._is_live(h, now)]

    def spent_usd(self, task: str | None = None) -> float:
        """Total usage cost in the ledger (all tasks, or only ``task``)."""
        with self._lock:
            state = self._refresh()
            return state.spent_all.value if task is None else state.task_spent(task)

    def in_flight_usd(self, task: str | None = None) -> float:
        """Live reservations of ALL processes (all tasks, or only ``task``)."""
        with self._lock:
            live = self._live(self._refresh())
        return math.fsum(h.est_usd for h in live if task is None or h.task == task)

    # ------------------------------------------------------------------ reservations
    def acquire_reservation(self, task: str, estimated_cost_usd: float) -> Reservation:
        """Reserve ``max(estimate, min_reserve_usd)`` in the shared ledger or raise.

        Raises ``BudgetExceededError`` when ``spent + live reservations + estimate`` exceeds the
        global cap or the task cap, ``ProviderUnavailableError`` when the ledger is not
        appendable, ``LedgerCorruptError`` when it is not intact.
        """
        return self._acquire(task, estimated_cost_usd, batch=False)

    def acquire_batch_reservation(self, task: str, estimated_cost_usd: float) -> Reservation:
        """Reserve the estimate of a whole Batch API job (ADR-0023 D-6); see the module docstring.

        Same budget test as :meth:`acquire_reservation`, but the row is ``kind: batch`` with the
        72 h TTL, is counted whatever its owner pid does, and at most one may be open per task
        (``BatchReservationError``). Needs the allow flag and an api task like every paid call
        (``ApiNotAllowedError``); refused in dry-run mode. ``estimated_cost_usd`` is
        ``estimate_batch_cost(...)``: the sum of the request estimates times ``batch_factor``.
        """
        if self._dry_run:
            raise BatchReservationError("dry run: a batch reservation is never taken")
        self.require_allowed(task)
        return self._acquire(task, estimated_cost_usd, batch=True)

    def _acquire(self, task: str, estimated_cost_usd: float, *, batch: bool) -> Reservation:
        if not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0:
            raise ValueError("estimated_cost_usd must be a finite number >= 0")
        estimate = max(estimated_cost_usd, self._min_reserve)
        task_cap, global_cap = self._caps(task)
        rid = uuid.uuid4().hex
        now = self._clock()
        row: JsonDict = {
            "type": "reserve",
            "rid": rid,
            "task": task,
            "pid": os.getpid(),
            "host": self._host,
            "est_usd": estimate,
            "expires": now + (self._batch_ttl if batch else self._ttl),
        }
        if batch:
            row["kind"] = BATCH_KIND
            row["created"] = now
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self._file_lock():
                state = self._refresh()
                if batch:
                    self._check_one_batch_per_task(state, task, now)
                live = self._live(state)
                spent_all = state.spent_all.value
                spent_task = state.task_spent(task)
                flight_all = math.fsum(h.est_usd for h in live)
                flight_task = math.fsum(h.est_usd for h in live if h.task == task)
                if spent_all + flight_all + estimate > global_cap + _EPS:
                    raise BudgetExceededError(
                        f"{task}: estimated ${estimate:.4f} would exceed the global API budget "
                        f"${global_cap:.4f} (spent ${spent_all:.4f}, in flight "
                        f"${flight_all:.4f}); raise ROBOSEARCH_API_BUDGET_USD to continue"
                    )
                if spent_task + flight_task + estimate > task_cap + _EPS:
                    raise BudgetExceededError(
                        f"{task}: estimated ${estimate:.4f} would exceed the task budget "
                        f"${task_cap:.4f} (task spent ${spent_task:.4f}, in flight "
                        f"${flight_task:.4f}); raise budget_usd for this task in providers.yaml"
                    )
                _append(self.ledger_path, _encode([row]))
        except OSError as exc:
            raise self._unavailable(exc) from exc
        return Reservation(
            rid=rid, task=task, estimated_usd=estimate, kind=BATCH_KIND if batch else "interactive"
        )

    @staticmethod
    def _check_one_batch_per_task(state: _LedgerState, task: str, now: float) -> None:
        for held in state.held.values():
            if held.kind != BATCH_KIND or held.task != task:
                continue
            if held.expires <= now:
                raise BatchReservationError(
                    f"{task}: {RESERVATION_EXPIRED_UNSETTLED} ({held.rid}, job {held.job!r}): "
                    "the job may still have been billed; resolve it with the user, then settle it "
                    "(er batch status) before reserving another batch for this task"
                )
            raise BatchReservationError(
                f"{task}: already has an active batch reservation ({held.rid}, job "
                f"{held.job!r}); wait for it to be imported or settled first"
            )

    def release_reservation(self, token: Reservation) -> None:
        """Settle ``token`` without recording usage. Idempotent; best effort (never raises).

        If the ledger cannot be appended the reservation simply expires after the TTL.
        """
        if token.settled:
            return
        try:
            with self._lock, self._file_lock():
                _append(self.ledger_path, _encode([{"type": "settle", "rid": token.rid}]))
        except OSError as exc:
            _log.warning("could not settle API reservation %s: %s", token.rid, type(exc).__name__)
            return
        self._forget(token.rid)
        token.settled = True

    def _forget(self, rid: str) -> None:
        with self._lock:
            for key, held in list(self._by_key.items()):
                if held.rid == rid:
                    del self._by_key[key]

    @contextmanager
    def reserve(self, task: str, estimated_cost_usd: float) -> Generator[Reservation]:
        """``acquire_reservation`` on entry; released on exit (idempotent) whatever happens."""
        token = self.acquire_reservation(task, estimated_cost_usd)
        try:
            yield token
        finally:
            self.release_reservation(token)

    # ------------------------------------------------------------------ batch lifecycle
    def bind_batch(self, token: Reservation, job: str, *, keys_sha256: str | None = None) -> None:
        """Append the ``bind`` row ``{rid, job}`` (lifecycle step 3). Idempotent for the same job.

        ``keys_sha256`` (optional) is stored in the row so that a later resume can verify it
        rebuilds the SAME request set (``find_batch_reservation`` returns it on the token).

        Raises ``BatchReservationError`` for a non-batch or no longer held reservation or one
        that is already bound to ANOTHER job, ``ProviderUnavailableError`` if the ledger cannot
        be appended (the reservation then stays held and is recovered from the run manifest).
        """
        if not isinstance(job, str) or not job.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("job must be a non-empty string")
        if token.kind != BATCH_KIND:
            raise BatchReservationError(f"reservation {token.rid} is not a batch reservation")
        try:
            with self._lock, self._file_lock():
                held = self._held_batch(self._refresh(), token)
                if held.job is None:
                    row: JsonDict = {"type": "bind", "rid": token.rid, "job": job}
                    if keys_sha256 is not None:
                        row["keys_sha256"] = keys_sha256
                    _append(self.ledger_path, _encode([row]))
                    stored_digest = keys_sha256
                elif held.job != job:
                    raise BatchReservationError(
                        f"reservation {token.rid} is already bound to {held.job!r}, not {job!r}"
                    )
                else:  # already bound to this job: the ledger row is what stays true
                    stored_digest = held.keys_sha256
        except OSError as exc:
            raise self._unavailable(exc) from exc
        token.job = job
        token.keys_sha256 = stored_digest  # never disagrees with the ledger

    @staticmethod
    def _held_batch(state: _LedgerState, token: Reservation) -> _Held:
        held = state.held.get(token.rid)
        if held is None:
            raise BatchReservationError(
                f"batch reservation {token.rid} is not held (already settled or never reserved)"
            )
        if held.kind != BATCH_KIND:
            raise BatchReservationError(f"reservation {token.rid} is not a batch reservation")
        return held

    def find_batch_reservation(
        self, *, rid: str | None = None, job: str | None = None
    ) -> Reservation | None:
        """A fresh token for the unsettled batch reservation with this ``rid`` or bound ``job``.

        ``None`` when there is none (it was settled, or never existed): the import of a settled
        job has nothing left to do. An expired-but-unsettled reservation IS returned.
        """
        if (rid is None) == (job is None):
            raise ValueError("give exactly one of rid and job")
        with self._lock:
            state = self._refresh()
            for held in state.held.values():
                if held.kind != BATCH_KIND:
                    continue
                if (rid is not None and held.rid == rid) or (job is not None and held.job == job):
                    return Reservation(
                        rid=held.rid,
                        task=held.task,
                        estimated_usd=held.est_usd,
                        kind=BATCH_KIND,
                        job=held.job,
                        keys_sha256=held.keys_sha256,
                    )
        return None

    def list_batch_reservations(self, task: str | None = None) -> list[BatchReservationInfo]:
        """Every unsettled batch reservation (active or expired), oldest first."""
        now = self._clock()
        with self._lock:
            held_rows = [
                h
                for h in self._refresh().held.values()
                if h.kind == BATCH_KIND and (task is None or h.task == task)
            ]
        held_rows.sort(key=lambda h: (h.created if h.created is not None else 0.0, h.rid))
        return [
            BatchReservationInfo(
                rid=h.rid,
                task=h.task,
                job=h.job,
                est_usd=h.est_usd,
                created=h.created,
                expires=h.expires,
                state="expired_unsettled" if h.expires <= now else "active",
            )
            for h in held_rows
        ]

    def expired_unsettled_batches(self) -> list[BatchReservationInfo]:
        """Batch reservations whose 72 h ran out without a settle.

        Reported as ``reservation_expired_unsettled``: the job may still be billed, so the
        orchestrator resolves them with the user."""
        return [i for i in self.list_batch_reservations() if i.expired_unsettled]

    def reservation_active(self, token: Reservation) -> bool:
        """True iff ``token`` is an unsettled reservation in the ledger that still counts (the
        check a batch submission makes right before it creates a job)."""
        if token.settled:
            return False
        now = self._clock()
        with self._lock:
            held = self._refresh().held.get(token.rid)
            return held is not None and held.kind == token.kind and self._is_live(held, now)

    def charge_batch_usage(
        self,
        token: Reservation,
        *,
        job: str,
        entries: Sequence[BatchUsageEntry],
        provider: str,
        model: str,
        implausible_cost_usd: float | None = None,
    ) -> BatchChargeResult:
        """Append one ``usage`` row per entry that has none for ``(job, key)`` yet (lifecycle 5).

        IDEMPOTENT: re-running with the same entries (after a crash, from another process) writes
        nothing for keys already charged. The charge is ``max(reported, tokens x price x
        batch_factor)`` (rail 2); an entry with no tokens and no reported cost is NEVER free: it is
        charged ``implausible_cost_usd`` (the caller's per-key share of the reservation; the whole
        reservation when omitted). The reservation must be held and bound to ``job`` (an expired,
        still unsettled one is fine: a late import records the real cost). All rows go out in ONE
        append; nothing is written when a price is missing or the ledger cannot be appended.
        The settle row is NOT written here: cache the answers first, then :meth:`settle_batch`.
        A cap overrun is returned in ``over_budget`` after the (truthful) write.
        """
        if self._dry_run:
            raise BatchReservationError("dry run: batch usage is never charged")
        if not isinstance(job, str) or not job.strip():  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError("job must be a non-empty string")
        seen: set[str] = set()
        for item in entries:
            if item.key in seen:
                raise ValueError(f"duplicate key in the batch usage entries: {item.key!r}")
            seen.add(item.key)
        if implausible_cost_usd is not None and _finite_nonneg(implausible_cost_usd) is None:
            raise ValueError("implausible_cost_usd must be a finite number >= 0")
        price = self.price_of(provider, model)
        factor = self.batch_factor(provider, model)
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self._file_lock():
                state = self._refresh()
                held = self._held_batch(state, token)
                if held.job is None:
                    raise BatchReservationError(
                        f"batch reservation {token.rid} is not bound to a job; bind it first"
                    )
                if held.job != job:
                    raise BatchReservationError(
                        f"batch reservation {token.rid} is bound to {held.job!r}, not {job!r}"
                    )
                new, skipped = _split_uncharged(state, job, entries)
                fallback = held.est_usd if implausible_cost_usd is None else implausible_cost_usd
                costs = [_batch_charge(item, price, factor, fallback) for item in new]
                rows: list[JsonDict] = [
                    {
                        "type": "usage",
                        "ts": datetime.now(UTC).isoformat(),
                        "task": held.task,
                        "provider": provider,
                        "model": model,
                        "calls": 1,
                        "input_tokens": item.input_tokens,
                        "output_tokens": item.output_tokens,
                        "cost_usd": cost,
                        "cached": False,
                        "batch": True,
                        "job": job,
                        "key": item.key,
                    }
                    for item, cost in zip(new, costs, strict=True)
                ]
                if rows:
                    _append(self.ledger_path, _encode(rows))
                    state = self._refresh()
                total, task_total = state.spent_all.value, state.task_spent(held.task)
                task_name = held.task
        except OSError as exc:
            raise ProviderUnavailableError(
                f"batch usage of job {job!r} could NOT be recorded in the API ledger "
                f"{self.ledger_path} ({type(exc).__name__}: {exc}); nothing was charged, the "
                "reservation stays held and the import can be re-run"
            ) from exc
        return BatchChargeResult(
            charged=tuple(item.key for item in new),
            skipped=tuple(skipped),
            charged_usd=math.fsum(costs),
            over_budget=self._batch_overrun(task_name, total, task_total),
        )

    def _batch_overrun(
        self, task: str, total: float, task_total: float
    ) -> BudgetExceededError | None:
        task_cap, global_cap = self._lenient_caps(task)
        if total > global_cap + _EPS:
            return BudgetExceededError(
                f"{task}: global API budget ${global_cap:.4f} exceeded (spent ${total:.4f}); "
                "the batch was paid and recorded, aborting"
            )
        if task_total > task_cap + _EPS:
            return BudgetExceededError(
                f"{task}: task budget ${task_cap:.4f} exceeded (task spent ${task_total:.4f}); "
                "the batch was paid and recorded, aborting"
            )
        return None

    def settle_batch(
        self, token: Reservation, *, job_terminal: bool = False, force: bool = False
    ) -> None:
        """Append the ``settle`` row of a batch reservation (import done, or a released failure).

        Idempotent. Unlike :meth:`release_reservation` it RAISES ``ProviderUnavailableError`` when
        the ledger cannot be appended: the reservation then stays held (never silently freed).

        Refused (``BatchReservationError``, nothing written) unless the caller states that the job
        was read as terminal (``job_terminal=True``: the importer, or ``BatchRunner.release`` after
        ``get_batch``) or passes ``force=True`` explicitly (the orchestrator verified with the user
        that no billable job exists): settling frees the budget, and a running job is still
        billable. This holds for an UNBOUND reservation too (an ambiguous create timeout may have
        created the job), and it is judged on the LEDGER (a bind that appeared after the token was
        made counts), never on what the caller believes about its token.
        """
        if token.settled:
            return
        try:
            with self._lock, self._file_lock():
                held = self._refresh().held.get(token.rid)
                if held is not None:
                    if not (job_terminal or force):
                        where = (
                            f"bound to job {held.job!r}"
                            if held.job is not None
                            else "not bound to a job (the job may still exist)"
                        )
                        raise BatchReservationError(
                            f"batch reservation {token.rid} is {where}: it is settled only after "
                            "the job was read as terminal (job_terminal=True) or with force=True"
                        )
                    _append(self.ledger_path, _encode([{"type": "settle", "rid": token.rid}]))
        except OSError as exc:
            raise self._unavailable(exc) from exc
        self._forget(token.rid)
        token.settled = True

    # ------------------------------------------------------------------ UsageSink
    def check(self, task: str, estimated_cost_usd: float) -> None:
        """Protocol-level reservation, remembered per ``(task, thread)`` (best effort).

        A previous un-recorded ``check`` by the same thread for the same task is released first.
        Prefer :meth:`acquire_reservation` / :meth:`reserve`, whose tokens are exact.
        """
        key = (task, threading.get_ident())
        with self._lock:
            stale = self._by_key.pop(key, None)
        if stale is not None:
            self.release_reservation(stale)
        token = self.acquire_reservation(task, estimated_cost_usd)
        with self._lock:
            self._by_key[key] = token

    def record(
        self,
        usage: Usage,
        *,
        task: str,
        provider: str | None = None,
        model: str | None = None,
        reservation: Reservation | None = None,
    ) -> None:
        """Append a ``usage`` row (and settle the reservation) in ONE write, then enforce caps.

        ``reservation`` settles exactly that token; without it the reservation remembered by
        :meth:`check` for ``(task, this thread)`` is settled, if any (other threads' reservations
        are never touched). ``provider`` / ``model`` default to the providers config. The charge
        is ``max(reported cost, price x tokens)`` (the price lookup is skipped when no price is
        configured). Usage that carries a reservation (or is not cached and has ``calls > 0``) is
        normalised to a paid call (``cached=False``, ``calls >= 1``); only genuinely cached usage
        WITHOUT a reservation is recorded as given. A paid usage reporting cost 0 and 0 tokens
        raises ``ProviderUnavailableError`` and writes nothing (the reservation stays held until its
        TTL, a conservative charge). ``BudgetExceededError`` is raised AFTER the write when a cap
        is now exceeded; cached usage (cost 0) is recorded too.
        """
        provider, model = self._identity(task, provider, model)
        token = reservation
        if token is None:
            with self._lock:
                token = self._by_key.get((task, threading.get_ident()))
        if token is not None or (not usage.cached and usage.calls > 0):
            # A reserved call IS a paid call whatever the usage claims: ignore its ``cached``
            # flag and ``calls`` count. Only unreserved, genuinely cached usage stays as given.
            usage = _as_paid(usage)
            if _implausible(usage):
                raise ProviderUnavailableError(
                    f"usage report is implausible for task {task!r}: a paid call reported "
                    "cost 0 and 0 tokens; refusing to book it as free"
                )
        billed = self._bill(usage, provider, model)
        rows: list[JsonDict] = [
            {
                "type": "usage",
                "ts": datetime.now(UTC).isoformat(),
                "task": task,
                "provider": provider,
                "model": model,
                "calls": billed.calls,
                "input_tokens": billed.input_tokens,
                "output_tokens": billed.output_tokens,
                "cost_usd": billed.cost_usd,
                "cached": billed.cached,
            }
        ]
        if token is not None and not token.settled:
            rows.append({"type": "settle", "rid": token.rid})
        try:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, self._file_lock():
                _append(self.ledger_path, _encode(rows))
                state = self._refresh()
                total = state.spent_all.value
                task_total = state.task_spent(task)
        except OSError as exc:
            raise ProviderUnavailableError(
                f"a paid call of task {task!r} could NOT be recorded in the API ledger "
                f"{self.ledger_path} ({type(exc).__name__}: {exc}); its reservation stays held "
                "until the TTL expires"
            ) from exc
        if token is not None:
            token.settled = True
            self._forget(token.rid)
        task_cap, global_cap = self._lenient_caps(task)
        if total > global_cap + _EPS:
            raise BudgetExceededError(
                f"{task}: global API budget ${global_cap:.4f} exceeded (spent ${total:.4f}); "
                "the call was paid and recorded, aborting"
            )
        if task_total > task_cap + _EPS:
            raise BudgetExceededError(
                f"{task}: task budget ${task_cap:.4f} exceeded (task spent ${task_total:.4f}); "
                "the call was paid and recorded, aborting"
            )

    def _identity(
        self, task: str, provider: str | None, model: str | None
    ) -> tuple[str | None, str | None]:
        if provider is not None and model is not None:
            return provider, model
        with suppress(KeyError):
            conf = self._providers.get(task)
            return (
                provider if provider is not None else conf.provider,
                model if model is not None else conf.model,
            )
        return provider, model

    def _bill(self, usage: Usage, provider: str | None, model: str | None) -> Usage:
        """``usage`` with ``cost_usd = max(reported, tokens x price)`` (cached usage is free)."""
        if usage.cached or provider is None or model is None:
            return usage
        try:
            priced = self.estimate_cost(provider, model, usage.input_tokens, usage.output_tokens)
        except ProviderUnavailableError:
            return usage  # no price: nothing better than the reported cost is known
        if priced <= usage.cost_usd:
            return usage
        return usage.model_copy(update={"cost_usd": priced})

    # ------------------------------------------------------------------ prices
    def _price_state(self) -> tuple[PriceTable, str]:
        if self._prices is None:
            self._prices = load_price_table_with_digest(self._prices_path)
        return self._prices

    def _price_table(self) -> PriceTable:
        return self._price_state()[0]

    def estimate_cost(
        self, provider: str, model: str, input_tokens: int, output_tokens: int
    ) -> float:
        """USD cost from the price table; never guesses (unknown model raises)."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("token counts must be >= 0")
        price = self._price_table().models.get(f"{provider}/{model}")
        if price is None:
            raise ProviderUnavailableError(
                f"no price configured for {provider}/{model}; add it to configs/api_prices.yaml"
            )
        return (
            input_tokens * price.input_usd_per_mtok + output_tokens * price.output_usd_per_mtok
        ) / 1_000_000

    def price_of(self, provider: str, model: str) -> ModelPrice:
        """The configured price entry; never guesses (unknown model raises)."""
        price = self._price_table().models.get(f"{provider}/{model}")
        if price is None:
            raise ProviderUnavailableError(
                f"no price configured for {provider}/{model}; add it to configs/api_prices.yaml"
            )
        return price

    def batch_factor(self, provider: str, model: str) -> float:
        """The ``batch_factor`` of the price entry (1.0 when the file sets none)."""
        return self.price_of(provider, model).batch_factor

    def estimate_batch_cost(
        self, provider: str, model: str, token_estimates: Iterable[tuple[int, int]]
    ) -> float:
        """``sum(standard cost of each (input, output) estimate) x batch_factor`` (D-6)."""
        price = self.price_of(provider, model)
        costs: list[float] = []
        for input_tokens, output_tokens in token_estimates:
            if input_tokens < 0 or output_tokens < 0:
                raise ValueError("token counts must be >= 0")
            costs.append(
                (
                    input_tokens * price.input_usd_per_mtok
                    + output_tokens * price.output_usd_per_mtok
                )
                / 1_000_000
            )
        return math.fsum(costs) * self.batch_factor(provider, model)

    def price_digest8(self) -> str:
        """First 8 hex of the sha256 of the price file (every dry run prints it, D-6).

        Computed when the table is loaded (one read), so it is the digest of the table in use."""
        return self._price_state()[1]

    # ------------------------------------------------------------------ dry run
    def note_dry_run(self, entry: DryRunEstimate) -> DryRunEstimate:
        """Add an estimate to :meth:`dry_run_report` (used by the batch client's dry run)."""
        return self._note_dry_run(entry)

    def dry_run_report(self) -> DryRunReport:
        with self._lock:
            return DryRunReport(entries=tuple(self._dry_entries))

    # ------------------------------------------------------------------ single flight
    @contextmanager
    def _single_flight(self, key: str) -> Generator[None]:
        with self._key_locks_guard:
            lock, users = self._key_locks.get(key) or (threading.Lock(), 0)
            self._key_locks[key] = (lock, users + 1)
        try:
            with lock:
                lock_path = self._cache.path_for(key).with_suffix(".lock")
                try:
                    lock_path.parent.mkdir(parents=True, exist_ok=True)
                    file_lock: FileLock | None = FileLock(str(lock_path))
                    assert file_lock is not None
                    file_lock.acquire()
                except OSError as exc:
                    _log.warning(
                        "single-flight file lock unavailable (%s); thread-level only",
                        type(exc).__name__,
                    )
                    file_lock = None
                try:
                    yield
                finally:
                    if file_lock is not None:
                        file_lock.release()
        finally:
            with self._key_locks_guard:
                held_lock, users = self._key_locks[key]
                if users <= 1:
                    del self._key_locks[key]
                else:
                    self._key_locks[key] = (held_lock, users - 1)

    # ------------------------------------------------------------------ the choke point
    def call[T](
        self,
        task: str,
        *,
        provider: str,
        model: str,
        cache_key_parts: CacheKeyParts,
        fn: Callable[[], tuple[JsonDict, Usage]],
        estimate_input_tokens: int,
        estimate_output_tokens: int,
        parse: Callable[[JsonDict], T],
    ) -> GuardedResult[T] | DryRunEstimate:
        """Run one guarded paid call (see the module docstring for the exact order).

        ``fn`` performs ONE request and returns ``(payload_json, usage)``. A plain exception
        from it releases the reservation and propagates without a ledger entry; a
        :class:`PaidCallError` (a failure after the request may have been billed) has its usage
        recorded first. ``parse`` converts the payload to the typed value; a cached payload that
        no longer parses counts as a miss. If a PAID payload fails to parse, the usage is still
        recorded, the garbage is not cached, and the error propagates; if it cannot be cached the
        value is still returned (warning logged). Retry loops must call this once per attempt.
        In ``dry_run`` mode nothing is called or written and a :class:`DryRunEstimate` is
        returned instead.
        """
        self.require_allowed(task)
        key = make_cache_key(
            provider,
            model,
            cache_key_parts.prompt_sha256,
            cache_key_parts.image_sha256s,
            cache_key_parts.params,
        )
        hit = self._cached_result(key, parse)
        if hit is not None:
            if self._dry_run:
                return self._note_dry_run(
                    self._dry_entry(
                        task,
                        provider,
                        model,
                        0,
                        0.0,
                        estimate_input_tokens,
                        estimate_output_tokens,
                        cached=True,
                    )
                )
            return hit

        estimated = max(
            self.estimate_cost(provider, model, estimate_input_tokens, estimate_output_tokens),
            self._min_reserve,
        )
        if self._dry_run:
            return self._note_dry_run(
                self._dry_entry(
                    task,
                    provider,
                    model,
                    1,
                    estimated,
                    estimate_input_tokens,
                    estimate_output_tokens,
                    cached=False,
                )
            )

        with self._single_flight(key):
            hit = self._cached_result(key, parse)  # another thread/process may have paid meanwhile
            if hit is not None:
                return hit
            with self.reserve(task, estimated) as token:
                return self._paid_call(task, provider, model, key, token, fn, parse)

    def _paid_call[T](
        self,
        task: str,
        provider: str,
        model: str,
        key: str,
        token: Reservation,
        fn: Callable[[], tuple[JsonDict, Usage]],
        parse: Callable[[JsonDict], T],
    ) -> GuardedResult[T]:
        try:
            payload, usage = fn()
        except PaidCallError as exc:
            charged = self._charge_if_implausible(_as_paid(exc.usage), token)
            # A budget overrun here must not mask the original failure; the next call aborts.
            with suppress(BudgetExceededError):
                self.record(charged, task=task, provider=provider, model=model, reservation=token)
            raise
        usage = _as_paid(usage)  # everything fn returns inside call() is a paid call
        try:
            parsed = parse(payload)
        except Exception:
            charged = self._charge_if_implausible(usage, token)
            with suppress(BudgetExceededError, ProviderUnavailableError):
                self.record(charged, task=task, provider=provider, model=model, reservation=token)
            raise
        try:
            self._cache.put(key, payload)  # persist BEFORE record: a paid answer is never lost
        except Exception as exc:  # the answer is valid even if it cannot be cached
            _log.warning(
                "api cache write failed for %s/%s (%s); the answer is returned uncached",
                provider,
                model,
                type(exc).__name__,
            )
        if _implausible(usage):
            self.record(
                self._charge_if_implausible(usage, token),
                task=task,
                provider=provider,
                model=model,
                reservation=token,
            )
            raise ProviderUnavailableError(
                f"usage report is implausible for {provider}/{model}: a paid call reported "
                f"cost 0 and 0 tokens; charged the reserved ${token.estimated_usd:.4f}"
            )
        billed = self._bill(usage, provider, model)
        self.record(billed, task=task, provider=provider, model=model, reservation=token)
        return GuardedResult(parsed, billed)

    @staticmethod
    def _charge_if_implausible(usage: Usage, token: Reservation) -> Usage:
        """An all-zero paid usage is charged the reserved estimate instead of being free."""
        if _implausible(usage):
            return usage.model_copy(update={"cost_usd": token.estimated_usd})
        return usage

    def _cached_result[T](
        self, key: str, parse: Callable[[JsonDict], T]
    ) -> GuardedResult[T] | None:
        cached = self._cache.get(key)
        if cached is None:
            return None
        try:
            value = parse(cached)
        except Exception:  # a stale/incompatible cache entry is a miss
            return None
        return GuardedResult(value, Usage(calls=0, cost_usd=0.0, cached=True))

    @staticmethod
    def _dry_entry(
        task: str,
        provider: str,
        model: str,
        calls: int,
        cost: float,
        input_tokens: int,
        output_tokens: int,
        *,
        cached: bool,
    ) -> DryRunEstimate:
        return DryRunEstimate(
            task=task,
            provider=provider,
            model=model,
            calls=calls,
            estimated_cost_usd=cost,
            estimated_input_tokens=input_tokens,
            estimated_output_tokens=output_tokens,
            cached=cached,
        )

    def _note_dry_run(self, entry: DryRunEstimate) -> DryRunEstimate:
        with self._lock:
            self._dry_entries.append(entry)
        return entry


def _batch_charge(
    item: BatchUsageEntry, price: ModelPrice, factor: float, fallback_usd: float
) -> float:
    """``max(reported, tokens x price x factor)`` (rail 2: the larger of the provider-reported and
    the estimated cost; the batch factor scales the token price only); all-zero usage is charged
    ``fallback_usd``."""
    if item.input_tokens == 0 and item.output_tokens == 0 and item.reported_cost_usd == 0.0:
        return fallback_usd  # implausible: a billed answer is never free
    priced = (
        item.input_tokens * price.input_usd_per_mtok
        + item.output_tokens * price.output_usd_per_mtok
    ) / 1_000_000
    return max(item.reported_cost_usd, priced * factor)


def _as_paid(usage: Usage) -> Usage:
    """Normalise usage reported for a call that was paid: never cached, at least one call."""
    return Usage(
        calls=max(usage.calls, 1),
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=usage.cost_usd,
        cached=False,
    )


def _implausible(usage: Usage) -> bool:
    """A paid usage that claims to have cost nothing and used no tokens."""
    return usage.cost_usd == 0.0 and usage.input_tokens == 0 and usage.output_tokens == 0
