"""Resumable shard ledger for long pipeline stages (CLAUDE.md sections 2.1, 3.2, 9.3).

Every long stage is idempotent and resumable per shard (usually one episode). A *run* lives in
``<runs_dir>/<run_id>/`` and holds:

* ``manifest.json``: immutable identity (run id, stage, creation time, ``config_sha256``,
  schema version), written once and atomically.
* ``events.jsonl``: an append-only JSONL log of ``claim`` / ``heartbeat`` / ``done`` / ``fail`` /
  ``release`` / ``abandoned`` / ``config_change`` events guarded by ``events.jsonl.lock``
  (``filelock``).
* ``<runs_dir>/LATEST``: text file naming the newest run (``--run-id latest``), replaced
  atomically (temp file + ``os.replace``).

State is the *fold* of the event log, never stored separately, so a crash (SIGKILL, power loss)
can at worst leave one truncated last line, which readers ignore (``corrupt_lines``) and the next
writer trims. A corrupt line in the middle of the log is real damage and raises
:class:`RunManifestError`. Each event is one ``write`` of a complete ``\\n``-terminated line to a
descriptor opened ``O_APPEND`` while holding the lock; the descriptor is kept open between
operations (``close()`` releases it) and the log is re-folded from scratch if the file shrinks or
is replaced.

Claim semantics: a claim is *live* until its last ``claim``/``heartbeat`` is older than the
claim's TTL, or its owning process is gone (same host, ``kill(pid, 0)`` fails; ``EPERM`` counts as
alive, ``pid <= 0`` as dead). Anything else may be re-claimed. Stealing a stale claim appends an
``abandoned`` event that counts as an attempt, so a shard that keeps killing its workers becomes
``exhausted`` after ``max_attempts`` instead of staying stale forever; likewise ``fail`` makes a
shard retryable until ``max_attempts`` failures. ``done`` is terminal.

Every ``done``/``fail``/``release`` event carries the *claimant's* worker id (the ``worker=``
given to ``claim``; later calls default to the worker this manifest instance used to claim that
shard). The fold ignores such an event, and counts it in ``ignored_events``, when another worker
now holds the shard (a stale worker's late event must not clear a newer claim), when the shard is
already done, or, for ``fail``/``release``, when the sender was already abandoned. A late ``done``
is accepted whenever nobody else holds the shard: the work really was finished.

Host identity: the host name is computed once per process and cached (:func:`default_worker_id`,
claim events, liveness checks). macOS rewrites ``gethostname()`` when the laptop roams between
networks (``MacBook.local`` -> ``MacBook-2.local`` -> a DHCP name); a live lookup would make
this process's own claims look foreign and a dead local holder look remote.

Timestamps are wall-clock epoch seconds (they must be comparable across processes); an
injectable ``clock`` keeps tests deterministic. Read-only observers (``robosearch status``) use
:func:`read_run_summary`, which never takes the lock, creates a file, or writes.

Persistence hygiene (invariant 14): ``fail`` error text is scrubbed (absolute paths replaced by
``<path>``, key/token/Bearer/``sk-`` secrets redacted, capped at 2000 characters) and
``mark_done`` rejects absolute filesystem paths and non-finite numbers in ``outputs`` (callers
store ids and URIs) before anything is appended.

Data lake binding (ADR-0015): a run created while ``lake_uri`` points elsewhere than the default
local lake records a sha256 identifying that lake in ``manifest.json`` (never a URI or path), and
a run can only be re-opened *with a configuration* under the same lake, so a ledger written
against one lake never marks shards done for another. A ``file://`` lake is identified by its
URI. An ``s3://`` lake is identified by its URI **and** the random ``lake-id`` object stored in
it (created with the first run, never overwritten): another server, or an emptied lake, behind
the same URI is another lake, while the same data served from a new endpoint stays the same one.
This is not a configuration change (``allow_config_change`` does not override it). With the
default lake the manifest bytes and ``config_sha256`` are unchanged.

Scope: the ledger itself lives on the local filesystem only.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
from filelock import FileLock
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from robosearch.schemas import SCHEMA_VERSION
from robosearch.schemas.uri import is_local, local_path_from_uri
from robosearch.settings import Settings, get_settings
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import put_if, read_versioned

__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "DEFAULT_TTL_SEC",
    "ConfigMismatchError",
    "RunManifest",
    "RunManifestError",
    "RunMeta",
    "RunSummary",
    "ShardClaimError",
    "ShardContext",
    "config_sha256",
    "create_run",
    "default_runs_dir",
    "default_worker_id",
    "lake_identity",
    "new_run_id",
    "open_run",
    "read_run_summary",
    "resolve_run_id",
    "shard",
]

DEFAULT_TTL_SEC: Final[float] = 300.0
DEFAULT_MAX_ATTEMPTS: Final[int] = 3
LATEST_NAME: Final[str] = "LATEST"
MANIFEST_NAME: Final[str] = "manifest.json"
EVENTS_NAME: Final[str] = "events.jsonl"
LOCK_NAME: Final[str] = "events.jsonl.lock"
_RUN_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RESERVED_RUN_IDS: Final[frozenset[str]] = frozenset(
    {"latest", MANIFEST_NAME, EVENTS_NAME, LOCK_NAME}
)  # compared case-insensitively: macOS volumes are case-insensitive by default
_ERROR_MAX_CHARS: Final[int] = 2000
_SIG_BYTES: Final[int] = 64
_MAX_SAFE_INT: Final[int] = 2**53 - 1
_STATES: Final[tuple[str, ...]] = ("done", "exhausted", "claimed", "stale", "failed", "idle")


class RunManifestError(RuntimeError):
    """The run directory or event log is missing, malformed, or inconsistent."""


class ConfigMismatchError(RunManifestError):
    """A run is being resumed with a configuration that differs from the one it started with."""


class ShardClaimError(RunManifestError):
    """:func:`shard` could not claim its shard (already done, exhausted, or actively claimed)."""


# ------------------------------------------------------------------------------ identities
def config_sha256(config: Mapping[str, JsonValue]) -> str:
    """SHA-256 hex of the canonical JSON (sorted keys, no whitespace, finite numbers only)."""
    return hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


_LAKE_ID: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{32}")
_UNIDENTIFIED_LAKE: Final[str] = "unidentified-lake"
"""Identity of a remote lake that has no ``lake-id`` yet: equal to no recorded value."""


def lake_identity(settings: Settings | None = None, *, create: bool = False) -> str | None:
    """What a run records about the active lake; ``None`` for the default local lake.

    ``settings`` (default ``get_settings()``) name the lake; a ``file://`` spelling of
    ``<data_dir>/lake`` is the default one. Another ``file://`` lake: sha256 of its URI. An
    ``s3://`` lake: sha256 of its URI and its ``lake-id`` object, which is read through the
    process's storage configuration. ``create=True`` (a new run) gives a lake without one its id;
    otherwise nothing is written and a lake without an id matches no run.

    Raises:
        RunManifestError: the ``lake-id`` object holds something else than an id.
        StorageError: the remote lake cannot be reached.
    """
    active = get_settings() if settings is None else settings
    uri = active.lake_uri
    if uri is None:
        return None
    if is_local(uri):
        if local_path_from_uri(uri).resolve() == active.lake_dir.resolve():
            return None
        return hashlib.sha256(uri.encode("utf-8")).hexdigest()
    lake_id = _remote_lake_id(LakePaths(root=uri).lake_id(), create=create)
    if lake_id is None:
        return _UNIDENTIFIED_LAKE
    return hashlib.sha256(f"{uri}\n{lake_id}".encode()).hexdigest()


def _remote_lake_id(marker_uri: str, *, create: bool) -> str | None:
    found = read_versioned(marker_uri)
    if found is None:
        if not create:
            return None
        # create-if-absent: whoever comes first decides, everyone then reads that id
        put_if(marker_uri, f"{secrets.token_hex(16)}\n".encode("ascii"), None)
        found = read_versioned(marker_uri)
    text = "" if found is None else found[0].decode("ascii", "replace").strip()
    if not _LAKE_ID.fullmatch(text):
        raise RunManifestError(
            "the lake-id object of the data lake does not hold a lake id; it was damaged or "
            "replaced"
        )
    return text


def new_run_id(now: datetime | None = None, rng: np.random.Generator | None = None) -> str:
    """``YYYYMMDDTHHMMSSZ-<8 hex>``: lexicographic order is chronological order.

    ``now`` defaults to the current UTC time; ``rng`` defaults to a fresh OS-seeded
    ``np.random.Generator`` (never global random state; pass a seeded one for determinism).
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    generator = rng if rng is not None else np.random.default_rng()
    suffix = int(generator.integers(0, 2**32, dtype=np.uint64))
    return f"{moment.strftime('%Y%m%dT%H%M%SZ')}-{suffix:08x}"


def default_runs_dir() -> Path:
    """The configured runs directory (``Settings.runs_dir``); not created."""
    return get_settings().runs_dir


def _check_run_id(run_id: str) -> str:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"invalid run id {run_id!r}: expected [A-Za-z0-9._-], no separators")
    if run_id.lower() in _RESERVED_RUN_IDS:
        raise ValueError(f"run id {run_id!r} is reserved (alias or file name inside a run dir)")
    return run_id


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a unique temp file in the same directory + ``os.replace``.

    On any failure the old content of ``path`` is untouched and the temp file is removed.
    """
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class RunMeta(BaseModel):
    """Immutable run identity stored in ``manifest.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    stage: str
    created: datetime
    config_sha256: str
    schema_version: int
    lake_sha256: str | None = None  # None (and absent from the file): the default local lake


def create_run(
    runs_dir: Path,
    stage: str,
    config: Mapping[str, JsonValue],
    *,
    run_id: str | None = None,
    settings: Settings | None = None,
) -> RunManifest:
    """Create ``<runs_dir>/<run_id>/`` with its manifest and point ``LATEST`` at it.

    The run is bound to the data lake of ``settings`` (default ``get_settings()``; see
    :func:`lake_identity`). If anything fails after the directory was created, it is removed
    again (no stray run).
    """
    if not stage:
        raise ValueError("stage must be non-empty")
    rid = _check_run_id(run_id if run_id is not None else new_run_id())
    meta = RunMeta(
        run_id=rid,
        stage=stage,
        created=datetime.now(UTC),
        config_sha256=config_sha256(config),
        schema_version=SCHEMA_VERSION,
        lake_sha256=lake_identity(settings, create=True),
    )
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = runs_dir / rid
    run_dir.mkdir()  # FileExistsError if the id is taken: never clobber a run
    try:
        text = meta.model_dump_json(indent=2, exclude_none=True) + "\n"
        _atomic_write_text(run_dir / MANIFEST_NAME, text)
        _atomic_write_text(runs_dir / LATEST_NAME, rid + "\n")
        return RunManifest(run_dir)
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise


def resolve_run_id(runs_dir: Path, value: str) -> str:
    """Map the literal ``latest`` to the id in ``<runs_dir>/LATEST``; check the run exists.

    The pointer content is validated like any other run id (no separators, not reserved).
    """
    run_id = value
    if value == "latest":
        latest = runs_dir / LATEST_NAME
        try:
            run_id = latest.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            raise FileNotFoundError(
                f"no LATEST run recorded under {runs_dir}: create a run first "
                "or pass an explicit --run-id"
            ) from None
        if not run_id:
            raise ValueError(f"{latest} is empty: cannot resolve run id 'latest'")
        try:
            _check_run_id(run_id)
        except ValueError as exc:
            raise ValueError(f"{latest} holds an unusable run id: {exc}") from exc
    _check_run_id(run_id)
    if not (runs_dir / run_id).is_dir():
        raise FileNotFoundError(f"run directory for run id {run_id!r} is missing in {runs_dir}")
    return run_id


def open_run(
    run_dir: Path,
    config: Mapping[str, JsonValue] | None = None,
    *,
    allow_config_change: bool = False,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    clock: Callable[[], float] = time.time,
    settings: Settings | None = None,
) -> RunManifest:
    """Re-open an existing run and validate it.

    With ``config`` given, the data lake of ``settings`` (default ``get_settings()``) must be the
    one the run was created for, and the hash of ``config`` must equal the run's current
    ``config_sha256``, or :class:`ConfigMismatchError` is raised. ``allow_config_change``
    overrides the second check only: a ``config_change`` event is recorded and the new hash
    becomes current. Without ``config`` (workers) neither is checked.
    """
    manifest = RunManifest(run_dir, max_attempts=max_attempts, clock=clock)
    if config is not None:
        manifest.verify_config(config, allow_config_change=allow_config_change, settings=settings)
    return manifest


# ------------------------------------------------------------------------------ hygiene
_REDACT_BEARER: Final[re.Pattern[str]] = re.compile(r"(?i)\bBearer\s+[^\s'\"]+")
_REDACT_SK: Final[re.Pattern[str]] = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_REDACT_URL_CREDS: Final[re.Pattern[str]] = re.compile(r"(?<=://)[^/@\s'\"]+@")
_REDACT_ASSIGN: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:key|token|secret|password|passwd))(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)
_PATH_CHARS: Final[str] = r"[^\s'\"`<>|)\]},;:]+"
_REDACT_POSIX_PATH: Final[re.Pattern[str]] = re.compile(rf"(?<![\w:/.~-])/{_PATH_CHARS}")
_REDACT_HOME_PATH: Final[re.Pattern[str]] = re.compile(rf"(?<![\w])~/{_PATH_CHARS}")
_REDACT_WIN_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w])[A-Za-z]:\\[^\s'\"`<>|)\]},;]+")
_WIN_ABS: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")


def _scrub_error(text: str) -> str:
    """Remove secrets and absolute paths from ``text`` and cap it (it is persisted)."""
    text = _REDACT_BEARER.sub("Bearer <redacted>", text)
    text = _REDACT_SK.sub("<redacted>", text)
    text = _REDACT_URL_CREDS.sub("<redacted>@", text)
    text = _REDACT_ASSIGN.sub(lambda m: f"{m.group(1)}{m.group(2)}<redacted>", text)
    text = _REDACT_WIN_PATH.sub("<path>", text)
    text = _REDACT_HOME_PATH.sub("<path>", text)
    text = _REDACT_POSIX_PATH.sub("<path>", text)
    return text[:_ERROR_MAX_CHARS]


def _is_abs_path(value: str) -> bool:
    return (
        value.startswith(("/", "~/", "\\\\")) or value == "~" or _WIN_ABS.match(value) is not None
    )


def _clean_outputs(value: object, where: str = "") -> JsonValue:
    """Validate and deep-copy ``outputs``: JSON types only, finite numbers, no absolute paths."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        if _is_abs_path(value):
            raise ValueError(
                f"outputs{where}: absolute filesystem path (store ids or URIs, invariant 14)"
            )
        return value
    if isinstance(value, int):
        if abs(value) > _MAX_SAFE_INT:
            raise ValueError(f"outputs{where}: integer does not fit in 53 bits")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"outputs{where}: non-finite number")
        return value
    if isinstance(value, Mapping):
        result: dict[str, JsonValue] = {}
        for key, item in cast("Mapping[object, object]", value).items():
            if not isinstance(key, str):
                raise ValueError(f"outputs{where}: keys must be strings")
            if _is_abs_path(key):
                raise ValueError(f"outputs{where}: a key is an absolute filesystem path")
            result[key] = _clean_outputs(item, f"{where}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _clean_outputs(item, f"{where}[{i}]")
            for i, item in enumerate(cast("Sequence[object]", value))
        ]
    raise ValueError(f"outputs{where}: unsupported type {type(value).__name__}")


def _check_ttl(ttl_sec: float) -> float:
    if not (math.isfinite(ttl_sec) and ttl_sec > 0):
        raise ValueError(f"ttl_sec must be a finite number > 0, got {ttl_sec!r}")
    return float(ttl_sec)


def _check_shard_id(shard_id: str) -> None:
    if not shard_id:
        raise ValueError("shard_id must be non-empty")


# ------------------------------------------------------------------------------ event model
_EventName = Literal["claim", "heartbeat", "done", "fail", "release", "abandoned", "config_change"]


class _Event(BaseModel):
    """One line of ``events.jsonl`` (compact keys keep lines short; unknown keys are corrupt)."""

    model_config = ConfigDict(extra="forbid")

    t: float
    ev: _EventName
    shard: str | None = None
    worker: str | None = None
    host: str | None = None
    pid: int | None = None
    ttl: float | None = None
    outputs: dict[str, JsonValue] | None = None
    error: str | None = None
    attempt: int | None = None
    old_sha: str | None = None
    new_sha: str | None = None


class _Claim:
    __slots__ = ("host", "pid", "t", "ttl", "worker")

    def __init__(self, worker: str, host: str, pid: int, t: float, ttl: float) -> None:
        self.worker = worker
        self.host = host
        self.pid = pid
        self.t = t
        self.ttl = ttl


class _ShardState:
    __slots__ = ("abandoned", "attempts", "claim", "done", "last_error", "outputs")

    def __init__(self) -> None:
        self.attempts = 0
        self.claim: _Claim | None = None
        self.done = False
        self.outputs: dict[str, JsonValue] = {}
        self.last_error: str | None = None
        self.abandoned: set[str] = set()  # workers whose claim was stolen (late events: ignored)


def _pid_alive(pid: int) -> bool:
    """``kill(pid, 0)`` probe: ``pid <= 0`` is dead, ``EPERM`` (other user's process) is alive."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    return True


@functools.cache
def _host_name() -> str:
    """The host name, computed once per process (see the module docstring for why)."""
    return socket.gethostname()


def default_worker_id() -> str:
    """``hostname:pid:threadid`` of the caller (host name cached once per process)."""
    return f"{_host_name()}:{os.getpid()}:{threading.get_ident()}"


class _Fold:
    """The deterministic fold of an event log: pure state, no I/O besides what callers feed."""

    def __init__(self, label: str, base_sha: str, max_attempts: int) -> None:
        self.label = label
        self.base_sha = base_sha
        self.max_attempts = max_attempts
        self.shards: dict[str, _ShardState] = {}
        self.offset = 0
        self.lineno = 0
        self.tail_corrupt = False
        self.ignored = 0
        self.current_sha = base_sha

    def reset(self) -> None:
        self.shards = {}
        self.offset = 0
        self.lineno = 0
        self.tail_corrupt = False
        self.ignored = 0
        self.current_sha = self.base_sha

    # ---- scanning
    def scan(self, data: bytes) -> None:
        """Fold ``data`` (the log bytes starting at ``self.offset``) into the state.

        A bad line with nothing after it is a torn tail: it is not consumed and flagged via
        ``tail_corrupt``; a bad line followed by anything else raises ``RunManifestError``.
        """
        self.tail_corrupt = False
        pos = 0
        while pos < len(data):
            newline = data.find(b"\n", pos)
            end = len(data) if newline == -1 else newline + 1
            chunk = data[pos : len(data) if newline == -1 else newline]
            self.lineno += 1
            if not chunk.strip():
                pos = end
                continue
            try:
                event = _Event.model_validate_json(chunk)
                self._validate_event(event)
            except (ValidationError, ValueError) as exc:
                if not data[end:].strip():  # nothing follows: a torn/garbage last line
                    self.tail_corrupt = True
                    self.lineno -= 1
                    break
                raise RunManifestError(
                    f"{self.label}: corrupt event at line {self.lineno}: {exc}"
                ) from exc
            self._apply(event)
            pos = end
        self.offset += pos

    @staticmethod
    def _validate_event(event: _Event) -> None:
        if event.ev == "config_change":
            if event.new_sha is None:
                raise ValueError("config_change without new_sha")
            return
        if event.shard is None:
            raise ValueError(f"{event.ev} event without shard")
        if event.ev in ("claim", "done", "fail", "release", "abandoned") and event.worker is None:
            raise ValueError(f"{event.ev} event without worker")
        if event.ev == "claim" and (event.host is None or event.pid is None or event.ttl is None):
            raise ValueError("claim event missing host/pid/ttl")

    # ---- transitions
    def _apply(self, event: _Event) -> None:
        """Pure state transition for one event (deterministic fold)."""
        if event.ev == "config_change":
            assert event.new_sha is not None
            self.current_sha = event.new_sha
            return
        assert event.shard is not None
        state = self.shards.setdefault(event.shard, _ShardState())
        holder = state.claim
        foreign_holder = holder is not None and holder.worker != event.worker
        if event.ev == "claim":
            assert event.worker is not None and event.host is not None
            assert event.pid is not None and event.ttl is not None
            if state.done:
                self.ignored += 1
                return
            state.claim = _Claim(event.worker, event.host, event.pid, event.t, event.ttl)
            state.abandoned.discard(event.worker)
        elif event.ev == "heartbeat":
            if holder is not None and not foreign_holder:
                holder.t = event.t
                if event.ttl is not None:
                    holder.ttl = event.ttl
        elif event.ev == "abandoned":
            if holder is not None and not foreign_holder:
                state.attempts += 1
                state.abandoned.add(holder.worker)
                state.claim = None
                state.last_error = event.error
            else:
                self.ignored += 1
        elif event.ev == "done":
            if state.done or foreign_holder:
                self.ignored += 1
                return
            state.done = True
            state.claim = None
            state.outputs = copy.deepcopy(event.outputs or {})
        else:  # fail / release
            late = state.done or foreign_holder or event.worker in state.abandoned
            if late:
                self.ignored += 1
                return
            state.claim = None
            if event.ev == "fail":
                state.attempts += 1
                state.last_error = event.error

    # ---- classification
    def exhausted(self, state: _ShardState) -> bool:
        return not state.done and state.attempts >= self.max_attempts

    @staticmethod
    def claim_live(claim: _Claim, now: float, host: str) -> bool:
        if now - claim.t > claim.ttl:
            return False
        return not (claim.host == host and not _pid_alive(claim.pid))

    def state_name(self, state: _ShardState | None, now: float, host: str) -> str:
        if state is None:
            return "idle"
        if state.done:
            return "done"
        if self.exhausted(state):
            return "exhausted"
        if state.claim is not None:
            if self.claim_live(state.claim, now, host):
                return "claimed"
            # stealing a stale claim is an abandonment: the last attempt means exhausted
            return "exhausted" if state.attempts + 1 >= self.max_attempts else "stale"
        return "failed" if state.attempts > 0 else "idle"

    def counts(self, now: float, host: str) -> dict[str, int]:
        counts: dict[str, int] = {name: 0 for name in _STATES}
        for state in self.shards.values():
            counts[self.state_name(state, now, host)] += 1
        return counts


def _load_meta(run_dir: Path) -> RunMeta:
    path = run_dir / MANIFEST_NAME
    try:
        return RunMeta.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RunManifestError(f"{run_dir} is not a run directory: no {MANIFEST_NAME}") from None
    except ValidationError as exc:
        raise RunManifestError(f"{path} is malformed: {exc}") from exc


# ------------------------------------------------------------------------------ manifest
class RunManifest:
    """Append-only event log + folded state for one run directory.

    Safe to use from many processes and threads at once: every operation (reads included) holds
    an in-process mutex and the file lock, first catches up on events appended by others, then
    decides, appends and answers from a consistent snapshot.
    """

    def __init__(
        self,
        run_dir: Path,
        *,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._run_dir = run_dir
        self._max_attempts = max_attempts
        self._clock = clock
        self._events_path = run_dir / EVENTS_NAME
        self._mutex = threading.RLock()
        self._lock = FileLock(str(run_dir / LOCK_NAME))
        self._host = _host_name()
        self._meta = _load_meta(run_dir)
        self._fold = _Fold(str(self._events_path), self._meta.config_sha256, max_attempts)
        self._fd: int | None = None
        self._ident: tuple[int, int] | None = None
        self._sig = b""  # last bytes consumed: detects a replaced file that reuses the inode
        self._healed = 0
        self._workers: dict[str, str] = {}

    # ---- lifecycle
    def close(self) -> None:
        """Release the append descriptor (it is re-opened lazily if the manifest is used again)."""
        with self._mutex:
            if self._fd is not None:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):  # interpreter shutdown: nothing useful left to do
            self.close()

    @contextmanager
    def _locked(self) -> Generator[None]:
        with self._mutex, self._lock:
            self._refresh()
            yield

    # ---- properties
    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def meta(self) -> RunMeta:
        return self._meta

    @property
    def run_id(self) -> str:
        return self._meta.run_id

    @property
    def max_attempts(self) -> int:
        return self._max_attempts

    @property
    def config_sha256(self) -> str:
        """The run's current config hash (after any recorded ``config_change`` events)."""
        with self._locked():
            return self._fold.current_sha

    @property
    def corrupt_lines(self) -> int:
        """Truncated/garbage last lines seen (and trimmed by a later write)."""
        with self._locked():
            return self._healed + int(self._fold.tail_corrupt)

    @property
    def ignored_events(self) -> int:
        """Events the fold ignored (late events from workers that no longer hold the shard)."""
        with self._locked():
            return self._fold.ignored

    # ---- config
    def verify_config(
        self,
        config: Mapping[str, JsonValue],
        *,
        allow_config_change: bool = False,
        settings: Settings | None = None,
    ) -> None:
        if lake_identity(settings) != self._meta.lake_sha256:
            raise ConfigMismatchError(
                f"run {self.run_id} belongs to another data lake: the lake configured now "
                "(ROBOSEARCH_LAKE_URI, or the server behind it) is not the one it was created "
                "with; use another run id or data directory"
            )
        new_sha = config_sha256(config)
        with self._locked():
            old_sha = self._fold.current_sha
            if new_sha == old_sha:
                return
            if not allow_config_change:
                raise ConfigMismatchError(
                    f"run {self.run_id} was created with config_sha256={old_sha[:12]}..., "
                    f"resumed with {new_sha[:12]}...; pass allow_config_change=True to override"
                )
            self._append(
                _Event(t=self._clock(), ev="config_change", old_sha=old_sha, new_sha=new_sha)
            )

    # ---- shard operations
    def _worker_for(self, shard_id: str, worker: str | None) -> str:
        """Explicit worker, else the one this instance claimed ``shard_id`` with, else caller's."""
        return worker or self._workers.get(shard_id) or default_worker_id()

    def claim(
        self, shard_id: str, *, ttl_sec: float = DEFAULT_TTL_SEC, worker: str | None = None
    ) -> bool:
        """Claim ``shard_id``; False if done, exhausted, or held by a live claim.

        Taking over a stale claim (TTL expired or owner process dead) first records an
        ``abandoned`` event that counts as an attempt; if that was the last attempt the shard
        becomes exhausted and the claim is refused.
        """
        _check_shard_id(shard_id)
        ttl = _check_ttl(ttl_sec)
        who = worker or default_worker_id()
        with self._locked():
            fold = self._fold
            now = self._clock()
            state = fold.shards.get(shard_id)
            if state is not None:
                if state.done or fold.exhausted(state):
                    return False
                holder = state.claim
                if holder is not None:
                    if fold.claim_live(holder, now, self._host):
                        return False
                    self._append(
                        _Event(
                            t=now,
                            ev="abandoned",
                            shard=shard_id,
                            worker=holder.worker,
                            error=_scrub_error(f"claim by {holder.worker} went stale"),
                            attempt=state.attempts + 1,
                        )
                    )
                    if fold.exhausted(fold.shards[shard_id]):
                        return False
            self._append(
                _Event(
                    t=now,
                    ev="claim",
                    shard=shard_id,
                    worker=who,
                    host=self._host,
                    pid=os.getpid(),
                    ttl=ttl,
                )
            )
            self._workers[shard_id] = who
            return True

    def heartbeat(
        self, shard_id: str, *, worker: str | None = None, ttl_sec: float | None = None
    ) -> bool:
        """Extend this worker's claim (optionally changing its TTL); False if it lost the shard."""
        ttl = None if ttl_sec is None else _check_ttl(ttl_sec)
        with self._locked():
            who = self._worker_for(shard_id, worker)
            state = self._fold.shards.get(shard_id)
            if state is None or state.done or state.claim is None or state.claim.worker != who:
                return False
            self._append(
                _Event(t=self._clock(), ev="heartbeat", shard=shard_id, worker=who, ttl=ttl)
            )
            return True

    def mark_done(
        self,
        shard_id: str,
        outputs: Mapping[str, JsonValue] | None = None,
        *,
        worker: str | None = None,
    ) -> bool:
        """Terminal: record completion and its outputs (ids/URIs, JSON-serializable).

        ``outputs`` is validated first (``ValueError`` for absolute filesystem paths, non-finite
        numbers or non-JSON values) and nothing is appended on failure. Returns False if the
        event was recorded but ignored because another worker holds the shard now.
        """
        _check_shard_id(shard_id)
        payload = cast("dict[str, JsonValue]", _clean_outputs(dict(outputs or {})))
        with self._locked():
            before = self._fold.ignored
            self._append(
                _Event(
                    t=self._clock(),
                    ev="done",
                    shard=shard_id,
                    worker=self._worker_for(shard_id, worker),
                    outputs=payload,
                )
            )
            return self._fold.ignored == before

    def mark_failed(self, shard_id: str, error: str, *, worker: str | None = None) -> int:
        """Record a failure; returns the number of failed attempts so far.

        ``error`` is scrubbed (paths, secrets) and capped before it is stored. The shard is
        retryable until ``max_attempts`` failures, then exhausted. A late failure from a worker
        that no longer holds the shard is ignored (and counted in ``ignored_events``).
        """
        _check_shard_id(shard_id)
        text = _scrub_error(error)
        with self._locked():
            state = self._fold.shards.get(shard_id)
            attempt = (state.attempts if state is not None else 0) + 1
            self._append(
                _Event(
                    t=self._clock(),
                    ev="fail",
                    shard=shard_id,
                    worker=self._worker_for(shard_id, worker),
                    error=text,
                    attempt=attempt,
                )
            )
            return self._fold.shards[shard_id].attempts

    def release(self, shard_id: str, *, worker: str | None = None) -> bool:
        """Give up a claim without counting an attempt (e.g. on KeyboardInterrupt).

        Returns False if the event was ignored because another worker holds the shard now.
        """
        _check_shard_id(shard_id)
        with self._locked():
            before = self._fold.ignored
            self._append(
                _Event(
                    t=self._clock(),
                    ev="release",
                    shard=shard_id,
                    worker=self._worker_for(shard_id, worker),
                )
            )
            return self._fold.ignored == before

    # ---- queries (all answered from a snapshot taken under the locks)
    def is_done(self, shard_id: str) -> bool:
        with self._locked():
            state = self._fold.shards.get(shard_id)
            return state is not None and state.done

    def pending(self, all_shard_ids: Iterable[str]) -> list[str]:
        """Shards neither done, exhausted, nor actively claimed, in input order (deduplicated)."""
        with self._locked():
            now = self._clock()
            fold = self._fold
            seen: set[str] = set()
            out: list[str] = []
            for shard_id in all_shard_ids:
                if shard_id in seen:
                    continue
                seen.add(shard_id)
                name = fold.state_name(fold.shards.get(shard_id), now, self._host)
                if name in ("idle", "failed", "stale"):
                    out.append(shard_id)
            return out

    def summary(self, all_shard_ids: Sequence[str] | None = None) -> dict[str, int]:
        """Counts per state: done, exhausted, claimed (live), stale, failed (retryable), idle.

        Shards in ``all_shard_ids`` that never appeared in the log count as ``idle``.
        """
        with self._locked():
            counts = self._fold.counts(self._clock(), self._host)
            if all_shard_ids is not None:
                counts["idle"] += len(set(all_shard_ids) - self._fold.shards.keys())
            return counts

    def outputs(self) -> dict[str, dict[str, JsonValue]]:
        """Outputs recorded by ``done`` events, per shard (deep copies: safe to mutate)."""
        with self._locked():
            return {sid: copy.deepcopy(s.outputs) for sid, s in self._fold.shards.items() if s.done}

    def last_error(self, shard_id: str) -> str | None:
        with self._locked():
            state = self._fold.shards.get(shard_id)
            return None if state is None else state.last_error

    # ---- internals: log I/O (call with the locks held)
    def _refresh(self) -> None:
        """Fold events appended since the last call (incremental).

        Re-folds from scratch if the file was replaced (different inode) or shrank.
        """
        fold = self._fold
        try:
            st = os.stat(self._events_path)
        except FileNotFoundError:
            self._drop_fd()
            self._ident = None
            self._reset_fold()
            return
        ident = (st.st_dev, st.st_ino)
        if self._fd is not None and os.fstat(self._fd).st_ino != st.st_ino:
            self._drop_fd()  # the path now names a different file than our descriptor
        if self._fd is None:
            self._fd = os.open(self._events_path, os.O_RDWR | os.O_APPEND)
            st = os.fstat(self._fd)
            ident = (st.st_dev, st.st_ino)
        if ident != self._ident:
            self._ident = ident
            self._reset_fold()
        elif st.st_size < fold.offset or (
            self._sig and self._pread_all(fold.offset - len(self._sig), len(self._sig)) != self._sig
        ):
            self._reset_fold()
        if st.st_size == fold.offset and not fold.tail_corrupt:
            return
        fold.scan(self._pread_all(fold.offset, st.st_size - fold.offset))
        keep = min(_SIG_BYTES, fold.offset)
        self._sig = self._pread_all(fold.offset - keep, keep)

    def _reset_fold(self) -> None:
        self._fold.reset()
        self._sig = b""

    def _drop_fd(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    def _pread_all(self, offset: int, length: int) -> bytes:
        assert self._fd is not None
        chunks: list[bytes] = []
        while length > 0:
            chunk = os.pread(self._fd, length, offset)
            if not chunk:
                break
            chunks.append(chunk)
            offset += len(chunk)
            length -= len(chunk)
        return b"".join(chunks)

    def _append(self, event: _Event) -> None:
        """Append one event, first trimming a torn tail; fold it into the in-memory state."""
        if self._fd is None:
            self._fd = os.open(self._events_path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
        fd = self._fd
        if self._fold.tail_corrupt:
            os.ftruncate(fd, self._fold.offset)  # the torn fragment starts at the fold offset
            self._fold.tail_corrupt = False
            self._healed += 1
        size = os.fstat(fd).st_size
        prefix = b""
        if size > 0 and os.pread(fd, 1, size - 1) != b"\n":
            prefix = b"\n"  # valid last line that lost only its newline
        payload = memoryview(prefix + event.model_dump_json(exclude_none=True).encode() + b"\n")
        while payload:
            payload = payload[os.write(fd, payload) :]
        os.fsync(fd)
        self._refresh()


# ------------------------------------------------------------------------------ read-only view
class RunSummary(BaseModel):
    """Read-only snapshot of a run (see :func:`read_run_summary`)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    meta: RunMeta
    counts: dict[str, int]
    corrupt_lines: int
    ignored_events: int
    config_sha256: str


def read_run_summary(
    run_dir: Path,
    *,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    clock: Callable[[], float] = time.time,
) -> RunSummary:
    """Per-state shard counts for ``run_dir`` without locking, creating or writing anything.

    Safe on a read-only directory and while another process is appending: a torn last line is
    tolerated (``corrupt_lines`` is 1, the file is left alone), while a corrupt line in the middle
    raises :class:`RunManifestError`. Counts are a snapshot and may lag a concurrent writer by
    one event.
    """
    meta = _load_meta(run_dir)
    path = run_dir / EVENTS_NAME
    fold = _Fold(str(path), meta.config_sha256, max_attempts)
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = b""
    fold.scan(data)
    return RunSummary(
        meta=meta,
        counts=fold.counts(clock(), _host_name()),
        corrupt_lines=int(fold.tail_corrupt),
        ignored_events=fold.ignored,
        config_sha256=fold.current_sha,
    )


# ------------------------------------------------------------------------------ helper
class ShardContext:
    """Yielded by :func:`shard`; fill ``outputs`` to have them recorded on success."""

    def __init__(self, manifest: RunManifest, shard_id: str, worker: str) -> None:
        self.shard_id = shard_id
        self.worker = worker
        self.outputs: dict[str, JsonValue] = {}
        self._manifest = manifest

    def heartbeat(self, *, ttl_sec: float | None = None) -> bool:
        return self._manifest.heartbeat(self.shard_id, worker=self.worker, ttl_sec=ttl_sec)


@contextmanager
def shard(
    manifest: RunManifest,
    shard_id: str,
    *,
    ttl_sec: float = DEFAULT_TTL_SEC,
    worker: str | None = None,
) -> Generator[ShardContext]:
    """Claim ``shard_id``, run the body, then record the outcome under the same worker id.

    * success: ``mark_done`` with ``ctx.outputs``; if that is rejected (``ValueError``: absolute
      paths, non-finite numbers) the shard is marked failed instead and the error re-raised;
    * ``Exception``: ``mark_failed`` (counts an attempt) and re-raise;
    * ``KeyboardInterrupt`` / any other ``BaseException``: ``release`` (no attempt) and re-raise.

    Raises :class:`ShardClaimError` before running the body if the claim is refused.
    """
    who = worker or default_worker_id()
    if not manifest.claim(shard_id, ttl_sec=ttl_sec, worker=who):
        raise ShardClaimError(f"shard {shard_id!r} is done, exhausted or actively claimed")
    ctx = ShardContext(manifest, shard_id, who)
    try:
        yield ctx
    except Exception as exc:
        manifest.mark_failed(shard_id, f"{type(exc).__name__}: {exc}", worker=who)
        raise
    except BaseException:
        manifest.release(shard_id, worker=who)
        raise
    try:
        manifest.mark_done(shard_id, ctx.outputs, worker=who)
    except ValueError as exc:
        manifest.mark_failed(shard_id, f"{type(exc).__name__}: {exc}", worker=who)
        raise
