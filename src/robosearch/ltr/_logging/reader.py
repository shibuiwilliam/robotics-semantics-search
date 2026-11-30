"""Read, replay and training-frame access to the search log.

Readers see ONLY complete partitions: file names must match ``part-<seq>-<uuid32>.parquet`` inside
a ``dt=YYYY-MM-DD`` directory; hidden temp files and unknown files are ignored. Duplicates (the
same ``query_id`` / ``(query_id, candidate_id)`` logged twice, e.g. a retry or a second write that
adds ``rank_displayed``) keep the LAST row by timestamp (ties: later partition, later row) and are
counted in :class:`ReadStats`.

:func:`replay_features` is the serving/training-skew oracle: it rebuilds the exact
``QueryContext`` / ``CandidatePayload`` from the log (+ the stored document) and recomputes the
features with the real ``ltr.features.compute_features``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._logging import arrow_io
from robosearch.ltr._logging.layout import (
    FEATURES_DIR,
    QUERIES_DIR,
    FeatureLogError,
    load_vectors_file,
    partition_files,
    vectors_path,
)
from robosearch.ltr._logging.rows import (
    META_FEATURE_NAMES,
    META_SPEC_HASH,
    feature_columns,
    feature_log_from_row,
)
from robosearch.ltr.features import compute_features
from robosearch.schemas import (
    CandidatePayload,
    FeatureLog,
    QueryLogRecord,
    QueryVectorKey,
    SegmentDocument,
    feature_names,
    feature_spec_hash,
)
from robosearch.search.ranker import QueryContext

__all__ = [
    "NOT_DISPLAYED",
    "FeatureSpecMismatch",
    "ReadStats",
    "TrainingFrame",
    "iter_training_frames",
    "load_query_vectors",
    "read_feature_logs",
    "read_feature_partition",
    "read_query_log",
    "read_query_partition",
    "replay_features",
    "rrf_positions",
]

NOT_DISPLAYED: Final[int] = 0
"""``TrainingFrame.rank_displayed`` value of a candidate removed by NMS/MMR or cut off (ranks
are 1-based, so 0 is unambiguous)."""

_NAMES: Final[tuple[str, ...]] = feature_names()
_YIELD_EVERY_ROWS: Final[int] = 8
_FEATURE_COLUMNS: Final[tuple[str, ...]] = feature_columns()
_ROW_COLUMNS: Final[tuple[str, ...]] = (
    "query_id",
    "candidate_id",
    "ranking_profile",
    "timestamp",
    "model_version",
    "rank_pre_postprocess",
    "rank_displayed",
    "candidate_json",
)


class FeatureSpecMismatch(FeatureLogError):
    """A features partition was written under a different ``FEATURE_SPEC``."""


@dataclass(slots=True)
class ReadStats:
    """Filled in by the readers (pass one in to inspect it)."""

    partitions: int = 0
    rows: int = 0
    duplicates: int = 0
    orphans: int = 0
    """Feature rows (after dedupe) whose query has no query record (see ``feature_logger``)."""


def _iso(day: date | None) -> str | None:
    return None if day is None else day.isoformat()


def _check_spec(path: Path) -> None:
    """Refuse a features partition written under a different ``FEATURE_SPEC``."""
    meta = arrow_io.read_metadata(path)
    names = meta.get(META_FEATURE_NAMES)
    if names is None or json.loads(names) != list(_NAMES):
        raise FeatureSpecMismatch(
            f"partition {path.name} was written under a different FEATURE_SPEC "
            f"(stored hash {meta.get(META_SPEC_HASH, b'?').decode()!r}, "
            f"current {feature_spec_hash()!r}); retrain or replay with the matching code"
        )


@dataclass(slots=True)
class _Collected:
    """Selected partitions concatenated: columns as lists, optional float64 feature matrix."""

    columns: dict[str, list[Any]]
    matrix: NDArray[np.float64] | None
    n: int

    def take(self, keep: list[int]) -> None:
        self.columns = {k: [v[i] for i in keep] for k, v in self.columns.items()}
        if self.matrix is not None:
            self.matrix = np.ascontiguousarray(self.matrix[np.asarray(keep, dtype=np.int64)])
        self.n = len(keep)


def _collect(
    root: Path,
    kind: str,
    columns: Sequence[str],
    *,
    with_matrix: bool,
    date_from: date | None,
    date_to: date | None,
    query_ids: Collection[str] | None,
    stats: ReadStats | None,
    check_spec: bool,
    keys: Collection[tuple[str, str]] | None = None,
) -> _Collected | None:
    """The selected rows of every partition. ``query_ids`` / ``keys`` (``(query_id,
    candidate_id)``) are applied per partition, so unwanted rows are never held (both select whole
    duplicate groups, so a later dedupe is unaffected)."""
    merged: dict[str, list[Any]] = {c: [] for c in columns}
    blocks: list[NDArray[np.float64]] = []
    wanted = None if query_ids is None else set(query_ids)
    selected = None if keys is None else set(keys)
    found = False
    for path in partition_files(root, kind, date_from=_iso(date_from), date_to=_iso(date_to)):
        found = True
        if check_spec:
            _check_spec(path)
        part = arrow_io.read_partition(path, columns)
        rows: list[int] | None = None  # None: every row of the partition
        if wanted is not None:
            rows = [i for i, q in enumerate(part["query_id"]) if q in wanted]
        if selected is not None:
            ids, candidates = part["query_id"], part["candidate_id"]
            pool = range(len(ids)) if rows is None else rows
            rows = [i for i in pool if (ids[i], candidates[i]) in selected]
        for name in columns:
            values = part[name]
            merged[name].extend(values if rows is None else [values[i] for i in rows])
        if with_matrix:
            block = arrow_io.read_matrix(path)
            blocks.append(block if rows is None else block[np.asarray(rows, dtype=np.int64)])
        if stats is not None:
            stats.partitions += 1
    if not found:
        return None
    matrix = np.concatenate(blocks, axis=0) if with_matrix else None
    out = _Collected(merged, matrix, len(merged[columns[0]]))
    if stats is not None:
        stats.rows += out.n
    return out


def _logged_query_ids(root: Path) -> set[str]:
    """Ids of every query record under ``root`` (all dates; reads one column, no JSON)."""
    data = _collect(
        root,
        QUERIES_DIR,
        ["query_id"],
        with_matrix=False,
        date_from=None,
        date_to=None,
        query_ids=None,
        stats=None,
        check_spec=False,
    )
    return set() if data is None else set(data.columns["query_id"])


def _orphan_rows(root: Path, query_ids: Sequence[str]) -> list[bool]:
    known = _logged_query_ids(root)
    return [q not in known for q in query_ids]


def _last_wins(keys: list[tuple[str, ...]], ts_us: list[int]) -> list[int]:
    """Row indices (ascending) that survive 'keep the last by timestamp' per key."""
    best: dict[tuple[str, ...], tuple[int, int]] = {}
    for index, (key, ts) in enumerate(zip(keys, ts_us, strict=True)):
        current = best.get(key)
        if current is None or ts >= current[0]:
            best[key] = (ts, index)
    return sorted(index for _, index in best.values())


def read_query_log(
    root: Path | str,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    query_ids: Collection[str] | None = None,
    stats: ReadStats | None = None,
) -> list[QueryLogRecord]:
    """Validated ``QueryLogRecord`` rows (duplicate ``query_id``: keep the last), time-ordered."""
    data = _collect(
        Path(root),
        QUERIES_DIR,
        ["query_id", "timestamp", "record_json"],
        with_matrix=False,
        date_from=date_from,
        date_to=date_to,
        query_ids=query_ids,
        stats=stats,
        check_spec=False,
    )
    if data is None:
        return []
    ids: list[str] = data.columns["query_id"]
    keep = _last_wins([(i,) for i in ids], data.columns["timestamp"])
    if stats is not None:
        stats.duplicates += len(ids) - len(keep)
    blobs: list[str] = data.columns["record_json"]
    records = [QueryLogRecord.model_validate_json(blobs[i]) for i in keep]
    return sorted(records, key=lambda r: (r.timestamp, r.query_id))


def read_feature_logs(
    root: Path | str,
    *,
    date_from: date | None = None,
    date_to: date | None = None,
    query_ids: Collection[str] | None = None,
    dedupe: bool = True,
    skip_orphans: bool = False,
    stats: ReadStats | None = None,
    keys: Collection[tuple[str, str]] | None = None,
) -> list[FeatureLog]:
    """Validated ``FeatureLog`` rows; ``dedupe`` keeps the last row per (query, candidate).

    Orphan rows (feature rows whose query has no query record, e.g. the writer failed the query
    item) are counted in ``stats.orphans`` when ``stats`` is given; ``skip_orphans`` leaves them
    out of the result (they cannot be replayed). ``keys`` returns only these
    ``(query_id, candidate_id)`` rows; no other row is held or parsed.
    """
    data = _collect(
        Path(root),
        FEATURES_DIR,
        _ROW_COLUMNS,
        with_matrix=True,
        date_from=date_from,
        date_to=date_to,
        query_ids=query_ids,
        stats=stats,
        check_spec=True,
        keys=keys,
    )
    if data is None:
        return []
    if dedupe:
        identity = list(zip(data.columns["query_id"], data.columns["candidate_id"], strict=True))
        keep = _last_wins(identity, data.columns["timestamp"])
        if stats is not None:
            stats.duplicates += data.n - len(keep)
        data.take(keep)
    if stats is not None or skip_orphans:
        orphan = _orphan_rows(Path(root), data.columns["query_id"])
        if stats is not None:
            stats.orphans += sum(orphan)
        if skip_orphans and any(orphan):
            data.take([i for i, o in enumerate(orphan) if not o])
    matrix = data.matrix
    assert matrix is not None
    return [_feature_log_at(data.columns, matrix, i) for i in range(data.n)]


def _feature_log_at(
    columns: Mapping[str, list[Any]], matrix: NDArray[np.float64], i: int
) -> FeatureLog:
    row: dict[str, Any] = {name: columns[name][i] for name in _ROW_COLUMNS}
    row.update(zip(_FEATURE_COLUMNS, matrix[i].tolist(), strict=True))
    return feature_log_from_row(row)


# ------------------------------------------------------------------------------ one partition
def read_query_partition(path: Path) -> list[QueryLogRecord]:
    """Every row of one queries partition in file order (not de-duplicated).

    Raises :class:`FeatureLogError`; the message names the file only, never a record value.
    """
    blobs: list[Any] = arrow_io.read_partition(path, ["record_json"])["record_json"]
    out: list[QueryLogRecord] = []
    try:
        for i, blob in enumerate(blobs):
            out.append(QueryLogRecord.model_validate_json(blob))
            if i % _YIELD_EVERY_ROWS == _YIELD_EVERY_ROWS - 1:
                time.sleep(0)  # let search threads take the GIL (this runs in the shipper)
    except (ValueError, TypeError):
        raise FeatureLogError(f"invalid QueryLogRecord in partition {path.name}") from None
    return out


def read_feature_partition(path: Path) -> list[FeatureLog]:
    """Every row of one features partition in file order (not de-duplicated).

    Raises :class:`FeatureSpecMismatch` for a partition of another ``FEATURE_SPEC`` and
    :class:`FeatureLogError` otherwise; the message names the file only, never a record value.
    """
    try:
        _check_spec(path)
        columns = arrow_io.read_partition(path, _ROW_COLUMNS)
        matrix = arrow_io.read_matrix(path)
        out: list[FeatureLog] = []
        for i in range(len(columns["query_id"])):
            out.append(_feature_log_at(columns, matrix, i))
            if i % _YIELD_EVERY_ROWS == _YIELD_EVERY_ROWS - 1:
                time.sleep(0)
    except FeatureLogError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        raise FeatureLogError(f"invalid FeatureLog in partition {path.name}") from None
    return out


def load_query_vectors(
    ref: str, root: Path | str | None = None
) -> dict[QueryVectorKey, NDArray[np.float32]]:
    """The exact float32 query vectors behind an anchored ``query_vectors_ref``.

    ``root`` is the log root (default: ``settings.search_logs_dir``).
    """
    if root is None:
        from robosearch.settings import get_settings

        root = get_settings().search_logs_dir
    return load_vectors_file(vectors_path(Path(root), ref))


# ------------------------------------------------------------------------------ training frames
@dataclass(frozen=True, slots=True)
class TrainingFrame:
    """All logged candidates of one query, ready for a LambdaMART group.

    ``features`` is ``(n, len(FEATURE_SPEC))`` float64 in ``feature_names`` (``FEATURE_SPEC``)
    order; candidates are ordered by ``rank_pre_postprocess``. ``rank_displayed`` uses
    :data:`NOT_DISPLAYED` (0) for removed candidates. ``weights`` is a placeholder of ones: the
    IPW weights come from the feedback labeler (Tier 3), not from the serving log.
    """

    query_id: str
    ranking_profile: str
    model_version: str | None
    candidate_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    features: NDArray[np.float64]  # shape: (n, n_features)
    rank_pre_postprocess: NDArray[np.int64]  # shape: (n,)
    rank_displayed: NDArray[np.int64]  # shape: (n,)
    weights: NDArray[np.float64]  # shape: (n,)

    @property
    def rrf_position(self) -> NDArray[np.int64]:
        """1-based RRF baseline position of every candidate (``IdentityReranker`` order).

        Derived from the logged ``rrf_rank_score`` feature (equal to ``CandidatePayload.rrf_score``
        by the ``FeatureLog`` validator): ``(-rrf_rank_score, candidate_id)`` ascending over the
        query's logged candidates, which are all the fused candidates in either serving mode.
        ``rank_pre_postprocess`` equals this only for a LOG-ONLY run (RRF order served); in model
        mode it is the serving model's rank (B-32), so a retraining that needs the RRF baseline
        must read this, never ``rank_pre_postprocess``.
        """
        column = self.feature_names.index("rrf_rank_score")
        return rrf_positions(self.features[:, column], self.candidate_ids)


def rrf_positions(
    rrf_scores: NDArray[np.float64], candidate_ids: Sequence[str]
) -> NDArray[np.int64]:
    """1-based positions of ``(-rrf_score, candidate_id)`` ascending (the RRF baseline order)."""
    order = sorted(
        range(len(candidate_ids)), key=lambda i: (-float(rrf_scores[i]), candidate_ids[i])
    )
    out = np.empty(len(candidate_ids), dtype=np.int64)
    out[np.asarray(order, dtype=np.int64)] = np.arange(1, len(order) + 1, dtype=np.int64)
    return out


def iter_training_frames(
    root: Path | str,
    *,
    profile: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    query_ids: Collection[str] | None = None,
    stats: ReadStats | None = None,
) -> Iterator[TrainingFrame]:
    """Yield one :class:`TrainingFrame` per logged query (ordered by query time, then id).

    Reads only id / rank / feature columns (no JSON). Memory is O(rows of the selected dates):
    deduplication needs the global view. Duplicate (query, candidate) rows keep the last by
    timestamp and are counted in ``stats.duplicates``.
    """
    data = _collect(
        Path(root),
        FEATURES_DIR,
        [c for c in _ROW_COLUMNS if c != "candidate_json"],
        with_matrix=True,
        date_from=date_from,
        date_to=date_to,
        query_ids=query_ids,
        stats=stats,
        check_spec=True,
    )
    if data is None:
        return
    if profile is not None:
        data.take([i for i, p in enumerate(data.columns["ranking_profile"]) if p == profile])
    keys = list(zip(data.columns["query_id"], data.columns["candidate_id"], strict=True))
    keep = _last_wins(keys, data.columns["timestamp"])
    if stats is not None:
        stats.duplicates += data.n - len(keep)
    data.take(keep)
    if stats is not None:
        stats.orphans += sum(_orphan_rows(Path(root), data.columns["query_id"]))
    qids: list[str] = data.columns["query_id"]
    cids: list[str] = data.columns["candidate_id"]
    ts: list[int] = data.columns["timestamp"]
    profiles: list[str] = data.columns["ranking_profile"]
    versions: list[str | None] = data.columns["model_version"]
    pre = np.asarray(data.columns["rank_pre_postprocess"], dtype=np.int64)
    shown = np.asarray(
        [NOT_DISPLAYED if r is None else r for r in data.columns["rank_displayed"]],
        dtype=np.int64,
    )
    matrix = data.matrix
    assert matrix is not None

    groups: dict[str, list[int]] = {}
    first_ts: dict[str, int] = {}
    for index, qid in enumerate(qids):
        groups.setdefault(qid, []).append(index)
        first_ts[qid] = min(first_ts.get(qid, ts[index]), ts[index])
    for qid in sorted(groups, key=lambda q: (first_ts[q], q)):
        idx = sorted(groups[qid], key=lambda i: (int(pre[i]), cids[i]))
        rows = np.asarray(idx, dtype=np.int64)
        yield TrainingFrame(
            query_id=qid,
            ranking_profile=profiles[idx[-1]],
            model_version=versions[idx[-1]],
            candidate_ids=tuple(cids[i] for i in idx),
            feature_names=_NAMES,
            features=np.ascontiguousarray(matrix[rows]),
            rank_pre_postprocess=pre[rows].copy(),
            rank_displayed=shown[rows].copy(),
            weights=np.ones(len(idx), dtype=np.float64),
        )


# ------------------------------------------------------------------------------ replay
def replay_features(
    query_log: Iterable[QueryLogRecord],
    feature_log: Iterable[FeatureLog],
    segment_lookup: Callable[[str], SegmentDocument],
    *,
    log_root: Path | str | None = None,
) -> dict[str, float]:
    """Recompute every logged feature with ``compute_features``; max |recomputed - logged| per name.

    The ``QueryContext`` is rebuilt from the query record (plan, param targets, example id) and the
    PERSISTED query vectors (``query_vectors_ref`` under ``log_root``); the ``CandidatePayload``
    from ``segment_lookup(candidate_id)`` plus the logged ``CandidateInputs``. A candidate whose
    query is missing, whose vectors are missing/inconsistent with ``vector_keys``, or whose
    document cannot be fetched raises (a skew check must never silently skip rows). Pure: no
    writes; the only I/O is reading the vector files and whatever ``segment_lookup`` does.
    """
    records: dict[str, QueryLogRecord] = {}
    for record in query_log:
        known = records.get(record.query_id)
        if known is None or record.timestamp >= known.timestamp:
            records[record.query_id] = record
    contexts: dict[str, QueryContext] = {}
    deviation = {name: 0.0 for name in _NAMES}
    for log in feature_log:
        record = records.get(log.query_id)
        if record is None:
            raise FeatureLogError(f"feature log row of unknown query {log.query_id!r}")
        ctx = contexts.get(log.query_id)
        if ctx is None:
            ctx = _context_of(record, log_root)
            contexts[log.query_id] = ctx
        inputs = log.candidate
        payload = CandidatePayload(
            segment=segment_lookup(log.candidate_id),
            channel_scores=dict(inputs.channel_scores),
            channel_ranks=dict(inputs.channel_ranks),
            channel_components={k: dict(v) for k, v in inputs.channel_components.items()},
            rrf_score=inputs.rrf_score,
            ts_match=inputs.ts_match,
        )
        recomputed = compute_features(ctx, payload)
        for name in _NAMES:
            gap = abs(recomputed[name] - log.features[name])
            if gap > deviation[name] or gap != gap:  # NaN is the worst deviation
                deviation[name] = gap
    return deviation


def _context_of(record: QueryLogRecord, log_root: Path | str | None) -> QueryContext:
    vectors: dict[QueryVectorKey, NDArray[np.float32]] = {}
    if record.vector_keys:
        if record.query_vectors_ref is None:  # the schema forbids it; defend anyway
            raise FeatureLogError(f"query {record.query_id!r} has no query_vectors_ref")
        stored = load_query_vectors(record.query_vectors_ref, log_root)
        if set(stored) != set(record.vector_keys):
            raise FeatureLogError(
                f"query {record.query_id!r}: persisted vector keys "
                f"{sorted(k.value for k in stored)} differ from vector_keys "
                f"{sorted(k.value for k in record.vector_keys)}"
            )
        vectors = {key: stored[key] for key in record.vector_keys}
    return QueryContext(
        query_id=record.query_id,
        plan=record.plan,
        query_vectors=vectors,
        param_targets=dict(record.param_targets),
        example_segment_id=record.example_segment_id,
    )
