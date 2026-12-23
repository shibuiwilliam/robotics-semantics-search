"""Persistence of embodied-reasoning (ER) records in the data lake (ADR-0023 D-5).

Invariants 1, 14 and 15 (lake as source of truth, URIs only, partitions never mix).

L2 (``storage``): imports ``schemas``, ``storage.lake_paths`` and ``storage.uri`` only. One
:class:`~robosearch.schemas.er.ERRecord` holds all items of one episode run under one partition
(model, prompt version and options; ``ERPartition``) and lives at
``episodes/<episode_id>/er/<partition_id>.json``; the bench, the audit and the annotation overlay
write them, the scorers, the report generator and the qrels builder read them.

Durability: a record is ONE file published with temp file + ``fsync`` + ``os.replace``
(:func:`robosearch.storage.uri.write_bytes`), so the file's presence is the commit marker and a
killed writer leaves the old record or none. A SIGKILLed writer cannot remove its ``.<8 hex>.tmp``
file; :func:`sweep_stale_temp` (also run by every write, on local lakes) removes the ones older
than an hour. Bytes are canonical (:meth:`ERRecord.canonical_bytes`: sorted keys, compact, items
sorted, one newline, no timestamps), so rewriting an identical item set is byte-identical and
:func:`er_digest` is stable.

Partitions never mix (invariant 15): a reader names ONE partition id and raises
:class:`ERStoreError` for a file whose embedded partition or episode differs from its path; the
helpers that take several records (:func:`er_digest`, :func:`partition_manifest`) raise for a
mixture and for two records of one episode.

Hygiene (invariant 14), two scans. Identity and metadata fields (episode id, partition, item id,
frame refs, hashes, schema name, versions, every field that is not model text) get the STRICT scan:
refused if any string holds an absolute filesystem path or a secret, with the rules of the
scrubbing of ``storage.run_manifest`` (bearer tokens, ``sk-`` keys, ``key=value`` assignments,
credentials in URLs, POSIX, home and Windows paths) plus the ``AIza...`` form of a Google API key.
Model text (``response_text`` and every string of ``answer``) is free prose that was already paid
for, so it gets a NARROW scan that cannot misfire on "the monkey: grasps", "move to the bin /shelf"
or "3 /4 of the frame": only exact secret shapes (``AIza`` keys, ``sk-`` keys, ``Bearer <token>``,
``scheme://user:pass@`` credentials) and a string that is, as a whole, an absolute path. Error
messages name the item and the field, never the value and never a path.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final, cast

from robosearch.schemas.episode import ULID_PATTERN
from robosearch.schemas.er import ERPlanRecord, ERRecord, ERRecordItem, parse_partition_id
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.uri import exists, list_dir, local_store_path, read_bytes, write_bytes

__all__ = [
    "ERStoreError",
    "LakeRoot",
    "PartitionManifest",
    "er_digest",
    "iter_er_records",
    "list_er_partitions",
    "list_er_plan_partitions",
    "merge_items",
    "partition_manifest",
    "read_er_plan_record",
    "read_er_record",
    "read_partition_manifest",
    "sweep_stale_temp",
    "write_er_plan_record",
    "write_er_record",
]

LakeRoot = LakePaths | str
"""A lake: :class:`LakePaths`, or the lake root ``StorageURI`` (``file://...``, ``s3://...``)."""

STALE_TEMP_AGE_SEC: Final[float] = 3600.0
"""A leftover temp file younger than this may belong to a live writer and is never swept."""

_TEMP_NAME: Final[re.Pattern[str]] = re.compile(r"\.[0-9a-f]{8}\.tmp")
_ULID: Final[re.Pattern[str]] = re.compile(ULID_PATTERN)
_SUFFIX: Final[str] = ".json"
_PLAN_SUFFIX: Final[str] = ".plan.json"


class ERStoreError(RuntimeError):
    """An ER record is invalid, mixed with another partition, or must not be persisted.

    Messages carry episode ids, partition ids, item ids and field names, never values or paths.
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


def _is_dirty(text: str) -> bool:
    """Whether ``text`` is an absolute path (as a whole) or holds a secret or an embedded path."""
    if text.startswith(("/", "~/", "\\\\")) or text == "~" or _WIN_ABS.match(text):
        return True
    return any(p.search(text) is not None for p in _DIRTY_PATTERNS)


# Narrow scan for model text: exact secret shapes only, plus a whole-string absolute path.
_TEXT_SECRET_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    # a credential has a digit; this keeps "Bearer authentication" prose acceptable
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


def _is_dirty_text(text: str) -> bool:
    """Narrow scan of model text: an exact secret shape, or the whole string is an absolute path."""
    if _WHOLE_PATH.fullmatch(text.strip()) is not None:
        return True
    return any(p.search(text) is not None for p in _TEXT_SECRET_PATTERNS)


_MODEL_TEXT_FIELDS: Final[frozenset[str]] = frozenset({"response_text", "answer"})


def _strings(value: object) -> Iterator[str]:
    """Every string (keys included) of a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in cast("dict[object, object]", value).items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in cast("Sequence[object]", value):
            yield from _strings(item)


def _check_item_hygiene(item: ERRecordItem) -> None:
    for field, value in item.model_dump(mode="json").items():
        dirty = _is_dirty_text if field in _MODEL_TEXT_FIELDS else _is_dirty
        if any(dirty(text) for text in _strings(value)):
            raise ERStoreError(
                f"item {item.item_id}: field {field!r} holds an absolute path or a secret "
                "(invariant 14)"
            )


def _check_hygiene(record: ERRecord) -> None:
    partition = record.partition.model_dump(mode="json")
    if any(_is_dirty(text) for text in _strings(partition)):
        raise ERStoreError(
            f"partition {record.partition.partition_id}: holds an absolute path or a secret"
        )
    for item in record.items:
        _check_item_hygiene(item)


def _verified_bytes(record: ERRecord) -> bytes:
    """Canonical bytes of ``record`` after proving that they parse back to the same record."""
    try:
        data = record.canonical_bytes()
        again = ERRecord.from_canonical_bytes(data)
    except ValueError as exc:  # pydantic's ValidationError, json errors, non-finite numbers
        raise ERStoreError(
            f"ER record of episode {record.episode_id} is not a valid canonical record "
            f"({type(exc).__name__})"
        ) from None
    if again != record:
        raise ERStoreError(
            f"ER record of episode {record.episode_id} does not survive its own serialisation"
        )
    return data


# ---------------------------------------------------------------------------------- housekeeping
def sweep_stale_temp(
    root: LakeRoot, episode_id: str, *, min_age_sec: float = STALE_TEMP_AGE_SEC
) -> int:
    """Delete leftover ``.<8 hex>.tmp`` files of a killed writer in the ER directory of an episode.

    Only files of exactly the name the atomic writer uses and older than ``min_age_sec`` (by
    modification time) are removed, so a live writer of another partition is not disturbed. Returns
    the number removed. Local lakes only: an object store publishes an object all or nothing and
    never has such files (0). ``ValueError`` for a negative age.
    """
    if min_age_sec < 0.0:
        raise ValueError(f"min_age_sec must be >= 0, got {min_age_sec}")
    directory = local_store_path(_lake(root).er_dir(episode_id))
    if directory is None or not directory.is_dir():
        return 0
    cutoff = time.time() - min_age_sec
    removed = 0
    for path in directory.iterdir():
        if _TEMP_NAME.fullmatch(path.name) is None:
            continue
        try:
            if path.is_file() and path.stat().st_mtime <= cutoff:
                path.unlink()
                removed += 1
        except OSError:  # raced with the writer's own cleanup, or not ours to delete
            continue
    return removed


# ------------------------------------------------------------------------------------ write/read
def write_er_record(
    root: LakeRoot,
    record: ERRecord,
    *,
    partition_id: str | None = None,
    episode_id: str | None = None,
) -> str:
    """Atomically publish ``record`` and return its digest (``record.sha256()``).

    The path comes from the record itself (``episodes/<episode_id>/er/<partition_id>.json``).
    ``partition_id`` / ``episode_id``, when given, are what the caller believes it is writing;
    a different value is refused before anything is touched. Also refused: a record that does not
    survive validation of its own canonical bytes (for example one built with ``model_construct``)
    and one holding an absolute path or a secret in any string (:class:`ERStoreError`). Idempotent:
    rewriting equal content gives byte-identical bytes. Stale temp files of the directory are
    swept first (best effort).
    """
    if episode_id is not None and episode_id != record.episode_id:
        raise ERStoreError(
            f"refusing to write the record of episode {record.episode_id} as episode {episode_id}"
        )
    if partition_id is not None and partition_id != record.partition.partition_id:
        raise ERStoreError(
            f"refusing to write the record of partition {record.partition.partition_id} "
            f"as partition {partition_id}"
        )
    data = _verified_bytes(record)
    _check_hygiene(record)
    lake = _lake(root)
    target = lake.er_record(record.episode_id, record.partition.partition_id)
    with contextlib.suppress(OSError):
        sweep_stale_temp(lake, record.episode_id)
    write_bytes(target, data)
    return hashlib.sha256(data).hexdigest()


def read_er_record(root: LakeRoot, episode_id: str, partition_id: str) -> ERRecord | None:
    """The record of ``episode_id`` under ``partition_id``; ``None`` when it was never written.

    Strict: the bytes must be the canonical bytes of a valid record
    (:meth:`ERRecord.from_canonical_bytes`), the record must name this episode and carry exactly
    this partition id; anything else is an :class:`ERStoreError` (a file under the wrong name is
    never "read as" another partition).
    """
    target = _lake(root).er_record(episode_id, partition_id)
    if not exists(target):
        return None
    try:
        data = read_bytes(target)
    except FileNotFoundError:  # removed between the check and the read
        return None
    try:
        record = ERRecord.from_canonical_bytes(data)
    except ValueError as exc:
        raise ERStoreError(
            f"ER record of episode {episode_id}, partition {partition_id} is invalid or not "
            f"canonical ({type(exc).__name__})"
        ) from None
    if record.episode_id != episode_id:
        raise ERStoreError(f"ER record stored for episode {episode_id} names another episode")
    if record.partition.partition_id != partition_id:
        raise ERStoreError(
            f"ER record stored for partition {partition_id} embeds partition "
            f"{record.partition.partition_id} (partitions never mix, invariant 15)"
        )
    return record


def list_er_partitions(root: LakeRoot, episode_id: str) -> list[str]:
    """Sorted partition ids that have a record file for ``episode_id`` (``[]`` if none).

    Files that are not ``<valid partition id>.json`` are ignored.
    """
    try:
        names = list_dir(_lake(root).er_dir(episode_id))
    except FileNotFoundError:
        return []
    found: list[str] = []
    for name in names:
        stem, suffix = name[: -len(_SUFFIX)], name[-len(_SUFFIX) :]
        if suffix != _SUFFIX:
            continue
        try:
            parse_partition_id(stem)
        except ValueError:
            continue
        found.append(stem)
    return sorted(found)


# ------------------------------------------------------------------------- plan records (E2)
def write_er_plan_record(root: LakeRoot, record: ERPlanRecord) -> str:
    """Atomically publish ``record`` at ``episodes/<id>/er/<partition>.plan.json``; returns its
    digest (``record.sha256()``).

    The plan record belongs to the ER record of the same partition (``record.er_partition_id``)
    and is written after it (ADR-0023 A-22). Same durability as :func:`write_er_record` (temp file,
    ``fsync``, ``os.replace``; the file's presence is the commit marker), canonical bytes (rewriting
    equal content is byte-identical) and the strict hygiene scan of identity fields: a string with
    an absolute path or a secret is refused (:class:`ERStoreError`, invariant 14).
    """
    try:
        data = record.canonical_bytes()
        again = ERPlanRecord.from_canonical_bytes(data)
    except ValueError as exc:
        raise ERStoreError(
            f"ER plan record of episode {record.episode_id} is not a valid canonical record "
            f"({type(exc).__name__})"
        ) from None
    if again != record:
        raise ERStoreError(
            f"ER plan record of episode {record.episode_id} does not survive its own serialisation"
        )
    if any(_is_dirty(text) for text in _strings(record.model_dump(mode="json"))):
        raise ERStoreError(
            f"ER plan record of episode {record.episode_id} holds an absolute path or a secret "
            "(invariant 14)"
        )
    lake = _lake(root)
    target = lake.er_plan_record(record.episode_id, record.er_partition_id)
    with contextlib.suppress(OSError):
        sweep_stale_temp(lake, record.episode_id)
    write_bytes(target, data)
    return hashlib.sha256(data).hexdigest()


def read_er_plan_record(root: LakeRoot, episode_id: str, partition_id: str) -> ERPlanRecord | None:
    """The plan record of ``episode_id`` under ``partition_id``; ``None`` when never written.

    Strict, like :func:`read_er_record`: canonical bytes of a valid record that names this episode
    and this partition, else :class:`ERStoreError`.
    """
    target = _lake(root).er_plan_record(episode_id, partition_id)
    if not exists(target):
        return None
    try:
        data = read_bytes(target)
    except FileNotFoundError:  # removed between the check and the read
        return None
    try:
        record = ERPlanRecord.from_canonical_bytes(data)
    except ValueError as exc:
        raise ERStoreError(
            f"ER plan record of episode {episode_id}, partition {partition_id} is invalid or "
            f"not canonical ({type(exc).__name__})"
        ) from None
    if record.episode_id != episode_id:
        raise ERStoreError(f"ER plan record stored for episode {episode_id} names another episode")
    if record.er_partition_id != partition_id:
        raise ERStoreError(
            f"ER plan record stored for partition {partition_id} embeds partition "
            f"{record.er_partition_id} (partitions never mix, invariant 15)"
        )
    return record


def list_er_plan_partitions(root: LakeRoot, episode_id: str) -> list[str]:
    """Sorted partition ids that have a ``.plan.json`` file for ``episode_id`` (``[]`` if none).

    Files that are not ``<valid partition id>.plan.json`` are ignored.
    """
    try:
        names = list_dir(_lake(root).er_dir(episode_id))
    except FileNotFoundError:
        return []
    found: list[str] = []
    for name in names:
        if not name.endswith(_PLAN_SUFFIX):
            continue
        stem = name[: -len(_PLAN_SUFFIX)]
        try:
            parse_partition_id(stem)
        except ValueError:
            continue
        found.append(stem)
    return sorted(found)


def _all_episode_ids(lake: LakePaths) -> list[str]:
    try:
        names = list_dir(lake.episodes_root())
    except FileNotFoundError:
        return []
    return [n for n in names if _ULID.fullmatch(n)]


def iter_er_records(
    root: LakeRoot,
    partition_id: str,
    episode_ids: Iterable[str] | None = None,
    *,
    require_all: bool = False,
) -> Iterator[ERRecord]:
    """Records of ONE partition, in ascending episode-id order (for scorers and reports).

    ``episode_ids`` limits (and de-duplicates) the episodes; ``None`` reads every episode of the
    lake that has a record under ``partition_id``. An episode without a record is skipped, unless
    ``require_all`` (explicit ``episode_ids`` only): then the iterator raises
    :class:`ERStoreError` after the last record when any was missing. A file whose embedded
    partition or episode differs from its path raises at that record (see :func:`read_er_record`).
    Arguments are checked when called, files are read lazily.
    """
    lake = _lake(root)
    parse_partition_id(partition_id)  # ValueError for a malformed id, now and not lazily
    if episode_ids is None:
        if require_all:
            raise ValueError("require_all needs explicit episode_ids")
        wanted = None
    else:
        wanted = sorted(set(episode_ids))
        for ep in wanted:
            lake.episode_dir(ep)  # ValueError for a malformed ULID
    return _iter_records(lake, partition_id, wanted, require_all)


def _iter_records(
    lake: LakePaths, partition_id: str, wanted: Sequence[str] | None, require_all: bool
) -> Iterator[ERRecord]:
    episodes = _all_episode_ids(lake) if wanted is None else wanted
    missing = 0
    for ep in episodes:
        record = read_er_record(lake, ep, partition_id)
        if record is None:
            missing += 1
            continue
        yield record
    if require_all and missing:
        raise ERStoreError(
            f"partition {partition_id}: no record for {missing} of {len(episodes)} "
            "requested episodes"
        )


# ----------------------------------------------------------------------------------- digest etc.
def _single_partition(records: Iterable[ERRecord]) -> list[ERRecord]:
    """``records`` sorted by episode id; one partition, one record per episode, not empty."""
    ordered = sorted(records, key=lambda r: r.episode_id)
    if not ordered:
        raise ERStoreError("no records (an empty set has no digest or manifest)")
    first = ordered[0].partition
    for record in ordered:
        if record.partition != first:
            raise ERStoreError(
                f"records of mixed partitions ({first.partition_id} and "
                f"{record.partition.partition_id}); partitions never mix (invariant 15)"
            )
    ids = [r.episode_id for r in ordered]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ERStoreError(f"duplicate episode records: {duplicates}")
    return ordered


def er_digest(records: Iterable[ERRecord]) -> str:
    """sha256 over the canonical bytes of ``records`` sorted by episode id (G7-3's digest).

    Independent of the order of ``records``. ``ERStoreError`` for no records, records of more than
    one partition, or two records of one episode.
    """
    digest = hashlib.sha256()
    for record in _single_partition(records):
        digest.update(record.canonical_bytes())
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class PartitionManifest:
    """Counts of one partition over a set of episodes (no timestamps, no paths)."""

    partition_id: str
    episode_ids: tuple[str, ...]
    n_items: int
    n_ok: int
    n_failed: int
    failed_by_class: dict[str, int]
    served_model_versions: tuple[str, ...]
    """Distinct reported versions; more than one in a partition deserves a report warning (D-5)."""
    digest: str
    """:func:`er_digest` of the records counted here."""

    @property
    def n_episodes(self) -> int:
        return len(self.episode_ids)


def partition_manifest(records: Iterable[ERRecord]) -> PartitionManifest:
    """Counts of ok and failed items of ONE partition; raises for a mixture (see module docs)."""
    ordered = _single_partition(records)
    items = [item for record in ordered for item in record.items]
    failed = [item for item in items if item.status == "failed"]
    classes = Counter(item.error_class.value for item in failed if item.error_class is not None)
    versions = sorted({i.served_model_version for i in items if i.served_model_version})
    return PartitionManifest(
        partition_id=ordered[0].partition.partition_id,
        episode_ids=tuple(r.episode_id for r in ordered),
        n_items=len(items),
        n_ok=len(items) - len(failed),
        n_failed=len(failed),
        failed_by_class=dict(sorted(classes.items())),
        served_model_versions=tuple(versions),
        digest=er_digest(ordered),
    )


def read_partition_manifest(
    root: LakeRoot, partition_id: str, episode_ids: Iterable[str] | None = None
) -> PartitionManifest:
    """:func:`partition_manifest` of what :func:`iter_er_records` reads for one partition."""
    return partition_manifest(iter_er_records(root, partition_id, episode_ids))


# ------------------------------------------------------------------------------------- retries
def merge_items(record_old: ERRecord, record_new: ERRecord) -> ERRecord:
    """The record of a ``--retry-failed`` run: ``record_old`` with its failed items replaced.

    Both records must be of the same episode and the same partition (else :class:`ERStoreError`).
    Per ``item_id``: an ``ok`` item of ``record_old`` is never overwritten; a failed item of
    ``record_old`` is replaced by the item of ``record_new`` (also when that failed again: the
    latest failure is kept); an item only in ``record_new`` is added; an item only in
    ``record_old`` is kept. Pure and deterministic; replaying the same retry changes nothing.
    """
    if record_old.episode_id != record_new.episode_id:
        raise ERStoreError(
            f"cannot merge records of episodes {record_old.episode_id} and {record_new.episode_id}"
        )
    if record_old.partition != record_new.partition:
        raise ERStoreError(
            f"cannot merge records of partitions {record_old.partition.partition_id} and "
            f"{record_new.partition.partition_id} (partitions never mix, invariant 15)"
        )
    merged = {item.item_id: item for item in record_old.items}
    for item in record_new.items:
        current = merged.get(item.item_id)
        if current is None or current.status == "failed":
            merged[item.item_id] = item
    return ERRecord(
        episode_id=record_old.episode_id,
        partition=record_old.partition,
        items=tuple(merged.values()),
    )
