"""Persistence of the ER agent experiment E1 (ADR-0023 addendum A-18, A-21; invariants 1, 14, 15).

L2 (``storage``): imports ``schemas``, ``storage.lake_paths`` and ``storage.uri`` only (no
``mujoco``, no ``sim``, no ``agentic``). Two kinds of artefacts live in the lake:

* **Trace records** ``agent/<partition_id>/<task_id>__<arm>.json``: one
  :class:`~robosearch.schemas.er.ERAgentTraceRecord` per agent episode, canonical bytes (sorted
  keys, compact, one newline, no timestamps), published atomically with temp file + ``fsync`` +
  ``os.replace`` (:func:`robosearch.storage.uri.write_bytes`), so the file's presence is the commit
  marker. A reader names ONE partition and a record whose embedded partition, task or arm differs
  from its path is an error; the helpers that take several records refuse a mixture of partitions
  and duplicates (invariant 15). The harness adds the ``reveal`` block after the run
  (:func:`reveal_trace`); a record that already has one is final.
* The **frames of an attempt** (``agent_attempts/<attempt_key>/frames_<W>x<H>/``) are NOT handled
  here: they are what the model sees, so the public attempt client reads and the worker writes them
  through ``sim._attempt.frames_io``. Keeping them out of this module keeps the one module that can
  open a sealed outcome away from everything the loop imports.
* **Sealed outcomes** ``agent_sealed/<attempt_key>.json``: the physics outcome of an attempt
  (:class:`~robosearch.schemas.er.ERAttemptOutcome`, canonical bytes). Written by the attempt
  worker; **opened only through** :class:`SealedOutcomeVault`, which only the experiment
  harness constructs (A-18 rule 2). The agent loop and the toolbox never import this module (a
  unit test of the ``agentic`` package scans their imports).

Nothing here holds an absolute path or a secret (invariant 14): trace records are scanned before
they are written (strict scan for identity and metadata fields, a narrow scan for model text, as in
``storage.er_store``), and error messages name ids and field names, never values or paths.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from typing import Final, Protocol, cast

from robosearch.schemas.er import (
    ERAgentReveal,
    ERAgentTraceRecord,
    ERAttemptOutcome,
    canonical_json_bytes,
    parse_partition_id,
)
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import (
    exists,
    list_dir,
    read_bytes,
    write_bytes,
)

__all__ = [
    "AgentStoreError",
    "LakeRoot",
    "SealedOutcomeVault",
    "agent_digest",
    "iter_agent_traces",
    "list_agent_partitions",
    "list_agent_records",
    "read_agent_trace",
    "reveal_trace",
    "sealed_outcome_exists",
    "write_agent_trace",
    "write_sealed_outcome",
]

LakeRoot = LakePaths | str
"""A lake: :class:`LakePaths`, or the lake root ``StorageURI`` (``file://...``, ``s3://...``)."""

_SUFFIX: Final[str] = ".json"


class AgentStoreError(RuntimeError):
    """An agent artefact is invalid, mixed with another partition, or must not be persisted.

    Messages carry ids and field names, never values and never paths.
    """


def _lake(root: LakeRoot) -> LakePaths:
    return root if isinstance(root, LakePaths) else LakePaths(root=root)


# --------------------------------------------------------------------------------------- hygiene
_REDACT_BEARER: Final[re.Pattern[str]] = re.compile(r"(?i)\bBearer\s+[^\s'\"]+")
_REDACT_SK: Final[re.Pattern[str]] = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}")
_REDACT_GOOGLE_KEY: Final[re.Pattern[str]] = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}")
_REDACT_URL_CREDS: Final[re.Pattern[str]] = re.compile(r"(?<=://)[^/@\s'\"]+@")
_REDACT_ASSIGN: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:key|token|secret|password|passwd))(\s*[=:]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)
_PATH_CHARS: Final[str] = r"[^\s'\"`<>|)\]},;:]+"
_REDACT_POSIX_PATH: Final[re.Pattern[str]] = re.compile(rf"(?<![\w:/.~-])/{_PATH_CHARS}")
_REDACT_HOME_PATH: Final[re.Pattern[str]] = re.compile(rf"(?<![\w])~/{_PATH_CHARS}")
_REDACT_WIN_PATH: Final[re.Pattern[str]] = re.compile(r"(?<![\w])[A-Za-z]:\\[^\s'\"`<>|)\]},;]+")
_WIN_ABS: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z]:[\\/]")
_DIRTY_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    _REDACT_BEARER,
    _REDACT_SK,
    _REDACT_GOOGLE_KEY,
    _REDACT_URL_CREDS,
    _REDACT_ASSIGN,
    _REDACT_WIN_PATH,
    _REDACT_HOME_PATH,
    _REDACT_POSIX_PATH,
)
_TEXT_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bBearer\s+(?=[A-Za-z0-9._~+/=-]*\d)[A-Za-z0-9._~+/=-]{12,}"),
    re.compile(r"(?<=://)[^/@\s'\"]+:[^/@\s'\"]+@"),
)
_WHOLE_PATH: Final[re.Pattern[str]] = re.compile(
    r"/(?:Users|home|private|var|tmp|etc|opt|root|mnt|Volumes|srv)(?:/\S*)?"
    r"|/[^/\s]+/\S*"
    r"|~(?:/\S*)?"
    r"|[A-Za-z]:[\\/]\S*"
    r"|\\\\\S+"
)
_MODEL_TEXT_FIELDS: Final[frozenset[str]] = frozenset(
    {"response_text", "thought_signature", "tool_result_text", "tool_call"}
)
"""Turn fields that carry model or tool prose (narrow scan): ``tool_call`` holds the model's own
arguments (for example a free-text search query), ``thought_signature`` is opaque base64."""


def _is_dirty(text: str) -> bool:
    """An absolute path (as a whole), an embedded path or a secret (strict scan)."""
    if text.startswith(("/", "~/", "\\\\")) or text == "~" or _WIN_ABS.match(text):
        return True
    return any(p.search(text) is not None for p in _DIRTY_PATTERNS)


def _is_dirty_text(text: str) -> bool:
    """Narrow scan of prose: an exact secret shape, or the whole string is an absolute path."""
    if _WHOLE_PATH.fullmatch(text.strip()) is not None:
        return True
    return any(p.search(text) is not None for p in _TEXT_SECRET_PATTERNS)


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in cast("dict[object, object]", value).items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in cast("Sequence[object]", value):
            yield from _strings(item)


def _check_trace_hygiene(record: ERAgentTraceRecord) -> None:
    where = f"{record.task_id}__{record.arm}"
    dumped = record.model_dump(mode="json")
    turns = cast("list[dict[str, object]]", dumped.pop("turns"))
    if any(_is_dirty(text) for text in _strings(dumped)):
        raise AgentStoreError(f"trace {where}: holds an absolute path or a secret (invariant 14)")
    for turn in turns:
        for field, value in turn.items():
            dirty = _is_dirty_text if field in _MODEL_TEXT_FIELDS else _is_dirty
            if any(dirty(text) for text in _strings(value)):
                raise AgentStoreError(
                    f"trace {where}: turn {turn.get('index')}: field {field!r} holds an absolute "
                    "path or a secret (invariant 14)"
                )


def _verified_bytes(record: ERAgentTraceRecord) -> bytes:
    """Canonical bytes of ``record`` after proving that they parse back to the same record."""
    where = f"{record.task_id}__{record.arm}"
    try:
        data = record.canonical_bytes()
        again = ERAgentTraceRecord.from_canonical_bytes(data)
    except ValueError as exc:
        raise AgentStoreError(
            f"agent trace {where} is not a valid canonical record ({type(exc).__name__})"
        ) from None
    if again != record:
        raise AgentStoreError(f"agent trace {where} does not survive its own serialisation")
    return data


# ---------------------------------------------------------------------------------- trace records
def write_agent_trace(
    root: LakeRoot,
    record: ERAgentTraceRecord,
    *,
    partition_id: str | None = None,
    task_id: str | None = None,
    arm: str | None = None,
) -> str:
    """Atomically publish ``record`` and return its digest (``record.sha256()``).

    The path comes from the record itself. ``partition_id``, ``task_id`` and ``arm``, when given,
    are what the caller believes it is writing; a different value is refused before anything is
    touched. Also refused: a record that does not survive validation of its own canonical bytes, a
    string holding an absolute path or a secret, and replacing a record that already carries the
    harness's ``reveal`` by different bytes (a revealed trace is final). Replacing an unrevealed
    record (the one re-run of an infrastructure failure) is allowed; rewriting equal content is
    byte-identical.
    """
    if partition_id is not None and partition_id != record.partition.partition_id:
        raise AgentStoreError(
            f"refusing to write the trace of partition {record.partition.partition_id} "
            f"as partition {partition_id}"
        )
    if task_id is not None and task_id != record.task_id:
        raise AgentStoreError(f"refusing to write the trace of task {record.task_id} as {task_id}")
    if arm is not None and arm != record.arm:
        raise AgentStoreError(f"refusing to write the trace of arm {record.arm} as arm {arm}")
    data = _verified_bytes(record)
    _check_trace_hygiene(record)
    lake = _lake(root)
    target = lake.agent_record(record.partition.partition_id, record.task_id, record.arm)
    if exists(target):
        try:
            current = read_bytes(target)
        except FileNotFoundError:
            current = None
        if current is not None and current != data:
            try:
                existing = ERAgentTraceRecord.from_canonical_bytes(current)
            except ValueError:
                existing = None
            if existing is not None and existing.reveal is not None:
                raise AgentStoreError(
                    f"trace {record.task_id}__{record.arm} is revealed and final; "
                    "refusing to replace it by different content"
                )
    write_bytes(target, data)
    return hashlib.sha256(data).hexdigest()


def read_agent_trace(
    root: LakeRoot, partition_id: str, task_id: str, arm: str
) -> ERAgentTraceRecord | None:
    """The trace of ``(task_id, arm)`` under ``partition_id``; ``None`` when never written.

    Strict: the bytes must be the canonical bytes of a valid record, and the record must name this
    partition, task and arm; anything else is an :class:`AgentStoreError` (a file under the wrong
    name is never "read as" another partition).
    """
    target = _lake(root).agent_record(partition_id, task_id, arm)
    if not exists(target):
        return None
    try:
        data = read_bytes(target)
    except FileNotFoundError:
        return None
    try:
        record = ERAgentTraceRecord.from_canonical_bytes(data)
    except ValueError as exc:
        raise AgentStoreError(
            f"agent trace {task_id}__{arm} of partition {partition_id} is invalid or not "
            f"canonical ({type(exc).__name__})"
        ) from None
    if record.partition.partition_id != partition_id:
        raise AgentStoreError(
            f"agent trace stored for partition {partition_id} embeds partition "
            f"{record.partition.partition_id} (partitions never mix, invariant 15)"
        )
    if record.task_id != task_id or record.arm != arm:
        raise AgentStoreError(f"agent trace stored as {task_id}__{arm} names another task or arm")
    return record


def list_agent_partitions(root: LakeRoot) -> list[str]:
    """Sorted partition ids that have a directory under ``agent/`` (``[]`` if none)."""
    try:
        names = list_dir(_lake(root).agent_root())
    except FileNotFoundError:
        return []
    found: list[str] = []
    for name in names:
        try:
            parse_partition_id(name)
        except ValueError:
            continue
        found.append(name)
    return sorted(found)


def list_agent_records(root: LakeRoot, partition_id: str) -> list[tuple[str, str]]:
    """Sorted ``(task_id, arm)`` of the record files of one partition (``[]`` if none).

    Files that are not ``<task_id>__<n|t>.json`` are ignored.
    """
    try:
        names = list_dir(_lake(root).agent_partition_dir(partition_id))
    except FileNotFoundError:
        return []
    found: list[tuple[str, str]] = []
    for name in names:
        if not name.endswith(_SUFFIX):
            continue
        task_id, sep, arm = name[: -len(_SUFFIX)].rpartition("__")
        if sep and arm in ("n", "t") and task_id:
            found.append((task_id, arm))
    return sorted(found)


def iter_agent_traces(
    root: LakeRoot, partition_id: str, *, arm: str | None = None
) -> Iterator[ERAgentTraceRecord]:
    """Records of ONE partition in ``(task_id, arm)`` order (for the report); ``arm`` filters.

    A file whose embedded partition, task or arm differs from its path raises at that record.
    Arguments are checked when called, files are read lazily.
    """
    parse_partition_id(partition_id)
    if arm is not None and arm not in ("n", "t"):
        raise ValueError(f"arm must be 'n' or 't', got {arm!r}")
    keys = [k for k in list_agent_records(root, partition_id) if arm is None or k[1] == arm]
    return _iter_traces(root, partition_id, keys)


def _iter_traces(
    root: LakeRoot, partition_id: str, keys: Sequence[tuple[str, str]]
) -> Iterator[ERAgentTraceRecord]:
    for task_id, arm in keys:
        record = read_agent_trace(root, partition_id, task_id, arm)
        if record is not None:
            yield record


def agent_digest(records: Iterable[ERAgentTraceRecord]) -> str:
    """sha256 over the canonical bytes of ``records`` sorted by ``(task_id, arm)``.

    Independent of the order of ``records``. ``AgentStoreError`` for no records, records of more
    than one partition, or two records of one ``(task_id, arm)`` (invariant 15).
    """
    ordered = sorted(records, key=lambda r: (r.task_id, r.arm))
    if not ordered:
        raise AgentStoreError("no records (an empty set has no digest)")
    first = ordered[0].partition
    for record in ordered:
        if record.partition != first:
            raise AgentStoreError(
                f"records of mixed partitions ({first.partition_id} and "
                f"{record.partition.partition_id}); partitions never mix (invariant 15)"
            )
    keys = [(r.task_id, r.arm) for r in ordered]
    duplicates = sorted({f"{t}__{a}" for t, a in keys if keys.count((t, a)) > 1})
    if duplicates:
        raise AgentStoreError(f"duplicate agent records: {duplicates}")
    digest = hashlib.sha256()
    for record in ordered:
        digest.update(record.canonical_bytes())
    return digest.hexdigest()


# ------------------------------------------------------------------------------- sealed outcomes
class _Revealer(Protocol):
    def reveal(self, attempt_key: str) -> ERAttemptOutcome: ...


def _outcome_bytes(outcome: ERAttemptOutcome) -> bytes:
    return canonical_json_bytes(outcome.model_dump(mode="json")) + b"\n"


def write_sealed_outcome(root: LakeRoot, attempt_key: str, outcome: ERAttemptOutcome) -> None:
    """Atomically write the sealed outcome of ``attempt_key`` (canonical JSON, one newline).

    Called by the attempt worker only. An attempt is a pure function of ``(scene, knobs)``, so a
    second write must be byte-identical; a different outcome for the same key is refused
    (:class:`AgentStoreError`: it means non-determinism or changed physics, and silently replacing
    it would corrupt a paired experiment).
    """
    target = _lake(root).agent_sealed(attempt_key)
    data = _outcome_bytes(outcome)
    if exists(target):
        try:
            current = read_bytes(target)
        except FileNotFoundError:
            current = None
        if current is not None:
            if current == data:
                return
            raise AgentStoreError(
                f"sealed outcome of attempt {attempt_key[:12]} exists with different content "
                "(an attempt is a pure function of scene and knobs); remove the agent store "
                "after a physics change"
            )
    write_bytes(target, data)


def sealed_outcome_exists(root: LakeRoot, attempt_key: str) -> bool:
    """Whether a sealed outcome was written for ``attempt_key`` (presence only; nothing is read)."""
    return exists(_lake(root).agent_sealed(attempt_key))


class SealedOutcomeVault:
    """Opens sealed outcomes (the :class:`~robosearch.agentic.base.OutcomeVault` Protocol).

    Constructed by the experiment harness only, after ``finish``; never handed to the loop or to a
    toolbox (A-18 rule 2). Holds only the lake root.
    """

    def __init__(self, root: LakeRoot) -> None:
        self._lake = _lake(root)

    def reveal(self, attempt_key: str) -> ERAttemptOutcome:
        """The sealed outcome of ``attempt_key``.

        Raises:
            KeyError: no attempt wrote an outcome for this key.
            AgentStoreError: the file is not the canonical bytes of a valid outcome.
        """
        target = self._lake.agent_sealed(attempt_key)
        try:
            data = read_bytes(target)
        except FileNotFoundError:
            raise KeyError(attempt_key) from None
        try:
            outcome = ERAttemptOutcome.model_validate(json.loads(data.decode("utf-8")))
        except ValueError as exc:
            raise AgentStoreError(
                f"sealed outcome of attempt {attempt_key[:12]} is invalid ({type(exc).__name__})"
            ) from None
        if _outcome_bytes(outcome) != data:
            raise AgentStoreError(f"sealed outcome of attempt {attempt_key[:12]} is not canonical")
        return outcome


def reveal_trace(
    root: LakeRoot, record: ERAgentTraceRecord, vault: _Revealer
) -> ERAgentTraceRecord:
    """Add the sealed outcomes of ``record``'s attempts (the harness, after the run) and publish.

    ``record`` must not have a ``reveal`` yet unless the outcomes match the vault exactly
    (idempotent). Returns the revealed record as written. ``KeyError`` when an attempt has no
    sealed outcome (a worker that never wrote one is an infrastructure failure of the pair).
    """
    reveal = tuple(
        ERAgentReveal(
            attempt_index=attempt.index,
            **vault.reveal(attempt.attempt_key).model_dump(),
        )
        for attempt in record.attempts
    )
    if record.reveal is not None:
        if record.reveal != reveal:
            raise AgentStoreError(
                f"trace {record.task_id}__{record.arm} already carries a different reveal"
            )
        return record
    revealed = ERAgentTraceRecord.model_validate(
        {
            **record.model_dump(mode="json", by_alias=True),
            "reveal": [r.model_dump() for r in reveal],
        }
    )
    write_agent_trace(root, revealed)
    return revealed
