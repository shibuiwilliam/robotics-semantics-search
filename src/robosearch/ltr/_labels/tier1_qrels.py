"""Tier 1 qrels: build, versioned files under ``data/labels/tier1/<corpus>/<version>/``, lookup.

L5 (``ltr``). ``build_tier1_qrels(table, queries, cfg)`` evaluates the label function of
``tier1_rules`` for every (query, candidate-pool segment) pair, vectorised per query, and keeps the
POSITIVES (grade >= 1). The label function is total, so a retrieved candidate that is absent from
the qrels has label 0 (:func:`label_candidates`).

Candidate pools. With ``pool_scope: split`` (default) the pool of a query is the segments of the
episodes of the query's own split (queries inherit the split of their seed episode) minus the seed
episode (``exclude_seed_episode``). No (query, candidate) pair therefore mixes two splits and no
episode appears in two splits; held-out evaluation draws candidates from held-out episodes only.
``Qrels.stats`` counts, per profile, the evaluated pairs (pool sizes summed over queries) and the
pairs per grade (grade 0 included), the numbers the leakage and size reports quote.

Files (``write_tier1_qrels``), deterministic bytes for identical inputs::

    <root>/<corpus>/<version>/qrels.parquet   query_id, segment_id, grade   (positives only)
    <root>/<corpus>/<version>/queries.jsonl   one canonical LabeledQuery JSON per line
    <root>/<corpus>/<version>/manifest.json   generator version, seed, corpus fingerprint, config
                                              hash + parsed config, counts, sha256 of each file

``version`` defaults to ``g<generator>-s<seed>-c<config hash8>-f<corpus fingerprint8>``: a pure
function of the inputs, so re-running writes identical bytes (idempotent) and an existing version
is never overwritten with different content (``FileExistsError``). Files go through
``storage.uri`` (atomic local writes). ``read_tier1_qrels`` verifies every sha256.
"""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.queries import LabeledQuery
from robosearch.ltr._labels.tier1_config import (
    GENERATOR_VERSION,
    Tier1Config,
    config_sha256,
    load_tier1_config,
)
from robosearch.ltr._labels.tier1_parquet import decode_qrels_parquet, encode_qrels_parquet
from robosearch.ltr._labels.tier1_rules import label_vector
from robosearch.ltr._labels.tier1_splits import SPLITS, episode_split
from robosearch.ltr._labels.tier1_table import SegmentTable
from robosearch.schemas.ltr import RankingProfile
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.uri import exists, join, makedirs, read_bytes, write_bytes

__all__ = [
    "LabelPoolError",
    "ProfileStats",
    "Qrels",
    "build_tier1_qrels",
    "candidate_pool",
    "episode_of_segment_id",
    "label_candidates",
    "read_tier1_qrels",
    "write_tier1_qrels",
]

MANIFEST_SCHEMA: Final[str] = "robosearch-tier1-qrels-v1"
QRELS_FILE: Final[str] = "qrels.parquet"
QUERIES_FILE: Final[str] = "queries.jsonl"
MANIFEST_FILE: Final[str] = "manifest.json"
_ULID_LEN: Final[int] = 26
_GRADES: Final[tuple[int, ...]] = (0, 1, 2, 3, 4)

Str = NDArray[np.str_]
I8 = NDArray[np.int8]


class LabelPoolError(ValueError):
    """A candidate lies outside the query's candidate pool (another split)."""


@dataclass(frozen=True, slots=True)
class ProfileStats:
    """Counts of one ranking profile: queries, evaluated pairs, pairs per grade (0 included)."""

    n_queries: int
    pairs: int
    grade_counts: dict[int, int]

    @property
    def positives(self) -> int:
        return sum(c for g, c in self.grade_counts.items() if g >= 1)


def episode_of_segment_id(segment_id: str) -> str:
    """Episode id of a segment id ``<ULID>:<type>:<nnn>`` (the segmenter's id format)."""
    head, sep, _ = segment_id.partition(":")
    if not sep or len(head) != _ULID_LEN:
        raise ValueError(
            f"not a segment id of the form '<episode ULID>:<type>:<index>': {segment_id!r}"
        )
    return head


@dataclass(frozen=True, eq=False)
class Qrels:
    """Positives of a Tier 1 label run plus everything needed to interpret them."""

    corpus: str
    fingerprint: str
    seed: int
    config_sha256: str
    n_folds: int
    fold_seed: int
    pool_scope: str
    exclude_seed_episode: bool
    n_episodes: int
    n_segments: int
    episodes_per_split: dict[str, int]
    queries: tuple[LabeledQuery, ...]  # sorted by query_id
    query_ids: Str  # sorted by (query_id, segment_id); one entry per positive
    segment_ids: Str
    episode_ids: Str
    grades: I8
    stats: dict[str, ProfileStats]
    _bounds: dict[str, tuple[int, int]] = field(default_factory=lambda: {}, repr=False)
    _by_id: dict[str, LabeledQuery] = field(default_factory=lambda: {}, repr=False)

    def __post_init__(self) -> None:
        by_id = {q.query_id: q for q in self.queries}
        if len(by_id) != len(self.queries):
            raise ValueError("duplicate query_id in the qrels")
        bounds: dict[str, tuple[int, int]] = {}
        qids = self.query_ids
        for qid in by_id:
            lo = int(np.searchsorted(qids, qid, side="left"))
            hi = int(np.searchsorted(qids, qid, side="right"))
            bounds[qid] = (lo, hi)
        object.__setattr__(self, "_bounds", bounds)
        object.__setattr__(self, "_by_id", by_id)

    def query(self, query_id: str) -> LabeledQuery:
        return self._by_id[query_id]

    def positives_of(self, query_id: str) -> dict[str, int]:
        """``{segment_id: grade}`` of the query's positives (KeyError for an unknown query)."""
        lo, hi = self._bounds[query_id]
        return {
            str(s): int(g) for s, g in zip(self.segment_ids[lo:hi], self.grades[lo:hi], strict=True)
        }

    def groups(self) -> dict[str, Str]:
        """GroupKFold-compatible group ids, one entry per positive: episode and query."""
        return {"episode_id": self.episode_ids, "query_id": self.query_ids}

    def split_of_episode(self, episode_id: str) -> str:
        return episode_split(episode_id, self.n_folds, self.fold_seed)


# -------------------------------------------------------------------------------- build
def candidate_pool(
    query: LabeledQuery, table: SegmentTable, cfg: Tier1Config, seg_split: Str | None = None
) -> NDArray[np.bool_]:
    """Mask of the rows that may be candidates of ``query`` (see the module docstring).

    ``pool_scope: split``: rows of the query's split; always minus the seed episode when
    ``exclude_seed_episode``. ``seg_split`` caches ``table.split_of_segments`` across queries.
    """
    if cfg.pool_scope == "split":
        split = (
            seg_split
            if seg_split is not None
            else table.split_of_segments(cfg.splits.n_folds, cfg.splits.seed)
        )
        pool = split == query.split
    else:
        pool = np.ones(table.n_segments, dtype=np.bool_)
    if cfg.exclude_seed_episode:
        pos = bisect_left(table.episodes, query.seed_episode_id)
        if pos < len(table.episodes) and table.episodes[pos] == query.seed_episode_id:
            pool = pool & (table.episode_index != pos)
    return pool


def build_tier1_qrels(
    table: SegmentTable,
    queries: Sequence[LabeledQuery],
    cfg: Tier1Config | None = None,
    *,
    seed: int,
) -> Qrels:
    """Evaluate the label function of every query on its candidate pool; keep the positives.

    ``seed`` is the seed ``generate_queries`` was run with (recorded in the manifest). The table
    must have been built with the configuration's ``phase_min_overlap_frac``.
    """
    cfg = cfg or load_tier1_config()
    if abs(table.phase_min_overlap_frac - cfg.phase_min_overlap_frac) > 1e-12:
        raise ValueError(
            "the table was built with phase_min_overlap_frac="
            f"{table.phase_min_overlap_frac}, the configuration says {cfg.phase_min_overlap_frac}"
        )
    ids = [q.query_id for q in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate query_id among the queries")
    seg_split = table.split_of_segments(cfg.splits.n_folds, cfg.splits.seed)
    q_parts: list[Str] = []
    s_parts: list[Str] = []
    e_parts: list[Str] = []
    g_parts: list[I8] = []
    counts: dict[str, np.ndarray[Any, np.dtype[np.int64]]] = {
        p.value: np.zeros(len(_GRADES), dtype=np.int64) for p in RankingProfile
    }
    n_queries = {p.value: 0 for p in RankingProfile}
    for q in sorted(queries, key=lambda x: x.query_id):
        vec = label_vector(q, table, cfg)
        pool = candidate_pool(q, table, cfg, seg_split)
        key = q.profile.value
        n_queries[key] += 1
        counts[key] += np.bincount(vec[pool].astype(np.int64), minlength=len(_GRADES))
        hit = np.flatnonzero(pool & (vec >= 1))
        if hit.size:
            q_parts.append(np.full(hit.size, q.query_id, dtype=f"<U{len(q.query_id)}"))
            s_parts.append(table.segment_ids[hit])
            e_parts.append(table.episode_ids[hit])
            g_parts.append(vec[hit].astype(np.int8))
    empty_str = np.array([], dtype=np.str_)
    query_ids = np.concatenate(q_parts) if q_parts else empty_str
    segment_ids = np.concatenate(s_parts) if s_parts else empty_str
    episode_ids = np.concatenate(e_parts) if e_parts else empty_str
    grades = np.concatenate(g_parts) if g_parts else np.array([], dtype=np.int8)
    order = np.lexsort((segment_ids, query_ids))
    stats = {
        profile: ProfileStats(
            n_queries=n_queries[profile],
            pairs=int(c.sum()),
            grade_counts={g: int(c[g]) for g in _GRADES},
        )
        for profile, c in counts.items()
    }
    ep_split = table.split_of_episodes(cfg.splits.n_folds, cfg.splits.seed)
    return Qrels(
        corpus=table.corpus,
        fingerprint=table.fingerprint,
        seed=seed,
        config_sha256=config_sha256(cfg),
        n_folds=cfg.splits.n_folds,
        fold_seed=cfg.splits.seed,
        pool_scope=cfg.pool_scope,
        exclude_seed_episode=cfg.exclude_seed_episode,
        n_episodes=table.n_episodes,
        n_segments=table.n_segments,
        episodes_per_split={s: int((ep_split == s).sum()) for s in SPLITS},
        queries=tuple(sorted(queries, key=lambda x: x.query_id)),
        query_ids=query_ids[order],
        segment_ids=segment_ids[order],
        episode_ids=episode_ids[order],
        grades=grades[order],
        stats=stats,
    )


# ------------------------------------------------------------------------------ lookup
def label_candidates(
    qrels: Qrels,
    query_id: str,
    segment_ids: Sequence[str],
    *,
    drop_seed_episode: bool | None = None,
    foreign: Literal["error", "drop", "zero"] = "error",
) -> dict[str, int]:
    """Labels of retrieved candidates, in input order (the total label function).

    * absent from the qrels -> 0 (the qrels hold the positives only);
    * candidates of the query's seed episode are dropped (default: the run's
      ``exclude_seed_episode``), since the query is a copy of it;
    * candidates of another split than the query's (``pool_scope: split``) violate the held-out
      protocol: ``foreign="error"`` raises :class:`LabelPoolError`, ``"drop"`` removes them,
      ``"zero"`` labels them 0.

    Raises ``KeyError`` for an unknown ``query_id``.
    """
    q = qrels.query(query_id)
    positives = qrels.positives_of(query_id)
    drop_seed = qrels.exclude_seed_episode if drop_seed_episode is None else drop_seed_episode
    out: dict[str, int] = {}
    for sid in segment_ids:
        if sid in out:
            continue
        episode = episode_of_segment_id(sid)
        if drop_seed and episode == q.seed_episode_id:
            continue
        if qrels.pool_scope == "split" and qrels.split_of_episode(episode) != q.split:
            if foreign == "error":
                raise LabelPoolError(
                    f"candidate {sid} is in split "
                    f"{qrels.split_of_episode(episode)!r}, query {query_id} is in {q.split!r}"
                )
            if foreign == "drop":
                continue
            out[sid] = 0
            continue
        out[sid] = positives.get(sid, 0)
    return out


# ------------------------------------------------------------------------------- files
def _root_uri(root: str) -> str:
    if "://" in root:
        return root
    from pathlib import Path

    return uri_from_local_path(Path(root).absolute())


def default_version(qrels: Qrels) -> str:
    return f"g{GENERATOR_VERSION}-s{qrels.seed}-c{qrels.config_sha256[:8]}-f{qrels.fingerprint[:8]}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(payload: object) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _encode_files(qrels: Qrels, version: str) -> dict[str, bytes]:
    parquet = encode_qrels_parquet(qrels.query_ids, qrels.segment_ids, qrels.grades)
    queries = b"".join(_canonical(q.model_dump(mode="json")) + b"\n" for q in qrels.queries)
    counts = {
        "n_queries": len(qrels.queries),
        "n_positives": int(qrels.grades.shape[0]),
        "n_segments": qrels.n_segments,
        "n_episodes": qrels.n_episodes,
        "episodes_per_split": qrels.episodes_per_split,
        "per_profile": {
            profile: {
                "queries": st.n_queries,
                "pairs": st.pairs,
                "positives": st.positives,
                "grade_counts": {str(g): c for g, c in st.grade_counts.items()},
            }
            for profile, st in sorted(qrels.stats.items())
        },
    }
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "generator_version": GENERATOR_VERSION,
        "version": version,
        "corpus": qrels.corpus,
        "corpus_fingerprint": qrels.fingerprint,
        "seed": qrels.seed,
        "config_sha256": qrels.config_sha256,
        "splits": {"n_folds": qrels.n_folds, "seed": qrels.fold_seed},
        "pool_scope": qrels.pool_scope,
        "exclude_seed_episode": qrels.exclude_seed_episode,
        "counts": counts,
        "files": {
            QRELS_FILE: {"sha256": _sha(parquet), "bytes": len(parquet)},
            QUERIES_FILE: {"sha256": _sha(queries), "bytes": len(queries)},
        },
    }
    return {
        QRELS_FILE: parquet,
        QUERIES_FILE: queries,
        MANIFEST_FILE: _canonical(manifest) + b"\n",
    }


def write_tier1_qrels(
    qrels: Qrels, root: str, *, corpus: str | None = None, version: str | None = None
) -> str:
    """Write the versioned qrels directory under ``root`` and return its location.

    ``root`` is a local directory (``data/labels/tier1``) or a ``StorageURI``; the result has the
    same style. Idempotent for identical content; raises ``FileExistsError`` when the version
    already holds different content (versions are immutable). Never deletes anything.
    """
    name = corpus or qrels.corpus
    if corpus is not None and corpus != qrels.corpus:
        raise ValueError(f"corpus {corpus!r} differs from the qrels' corpus {qrels.corpus!r}")
    ver = version or default_version(qrels)
    files = _encode_files(qrels, ver)
    base = _root_uri(root)
    target = join(base, name, ver)
    if exists(join(target, MANIFEST_FILE)):
        same = all(
            exists(join(target, fname)) and read_bytes(join(target, fname)) == data
            for fname, data in files.items()
        )
        if not same:
            raise FileExistsError(f"qrels version {name}/{ver} already exists with other content")
    else:
        makedirs(target, exist_ok=True)
        for fname, data in files.items():
            if fname != MANIFEST_FILE:
                write_bytes(join(target, fname), data)
        write_bytes(join(target, MANIFEST_FILE), files[MANIFEST_FILE])  # commit marker last
    if "://" in root:
        return target
    from pathlib import Path

    return str(Path(root) / name / ver)


def read_tier1_qrels(location: str) -> Qrels:
    """Read a qrels directory (path or URI), verifying the sha256 of every file."""
    base = _root_uri(location)
    manifest = cast("dict[str, Any]", json.loads(read_bytes(join(base, MANIFEST_FILE))))
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"unsupported qrels manifest schema {manifest.get('schema')!r}")
    blobs: dict[str, bytes] = {}
    for fname, meta in cast("dict[str, dict[str, Any]]", manifest["files"]).items():
        data = read_bytes(join(base, fname))
        if _sha(data) != meta["sha256"]:
            raise ValueError(f"sha256 mismatch for {fname}: the file was modified")
        blobs[fname] = data
    query_ids, segment_ids, grades = decode_qrels_parquet(blobs[QRELS_FILE])
    queries = tuple(
        LabeledQuery.model_validate_json(line)
        for line in blobs[QUERIES_FILE].decode("utf-8").splitlines()
        if line
    )
    counts = cast("dict[str, Any]", manifest["counts"])
    stats = {
        profile: ProfileStats(
            n_queries=int(v["queries"]),
            pairs=int(v["pairs"]),
            grade_counts={int(g): int(c) for g, c in v["grade_counts"].items()},
        )
        for profile, v in cast("dict[str, dict[str, Any]]", counts["per_profile"]).items()
    }
    episode_ids = segment_ids.astype(f"<U{_ULID_LEN}")
    if segment_ids.size and not np.all(np.char.startswith(segment_ids, episode_ids + ":")):
        raise ValueError("qrels segment ids do not start with '<episode ULID>:'")
    return Qrels(
        corpus=str(manifest["corpus"]),
        fingerprint=str(manifest["corpus_fingerprint"]),
        seed=int(manifest["seed"]),
        config_sha256=str(manifest["config_sha256"]),
        n_folds=int(manifest["splits"]["n_folds"]),
        fold_seed=int(manifest["splits"]["seed"]),
        pool_scope=str(manifest["pool_scope"]),
        exclude_seed_episode=bool(manifest["exclude_seed_episode"]),
        n_episodes=int(counts["n_episodes"]),
        n_segments=int(counts["n_segments"]),
        episodes_per_split={str(k): int(v) for k, v in counts["episodes_per_split"].items()},
        queries=tuple(sorted(queries, key=lambda x: x.query_id)),
        query_ids=query_ids,
        segment_ids=segment_ids,
        episode_ids=episode_ids,
        grades=grades,
        stats=stats,
    )
