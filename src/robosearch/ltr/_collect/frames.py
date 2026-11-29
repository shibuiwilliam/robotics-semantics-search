"""Join logged features with Tier 1 grades and write one ``TrainingSet`` per profile.

Join semantics (``label_candidates`` of the Tier 1 labeler, never re-implemented):

* the label of a logged candidate is its Tier 1 grade, 0 when it is absent from the qrels (the label
  function is total, the qrels hold the positives only);
* candidates of the query's SEED episode are DROPPED (the query is a mutated copy of it);
* candidates outside the query's split are DROPPED (``pool_scope: split``: held-out evaluation draws
  candidates from held-out episodes only; recall itself is not split-aware, so these exist);
* both drops are counted per profile (``dropped_seed``, ``dropped_foreign``) and never reach a
  ``TrainingSet``; ``split`` is the query's split, ``weight`` 1.0, ``rank_pre`` the LOGGED
  ``rank_pre_postprocess`` (gaps are expected after the drops), ``seed_episode_id`` the query's
  seed.

The logged profile of a query must equal its Tier 1 profile (``ProfileMismatchError``): a query
served under another profile would train that profile on the wrong recall plan.

Files (``write_frames``)::

    <root>/<corpus>/<version>/<profile>.parquet     TrainingSet.save (atomic: temp -> os.replace)
    <root>/<corpus>/<version>/manifest.json         written LAST (commit marker), atomic

A version is immutable: re-writing identical content is a no-op, different content raises
``FileExistsError``. Nothing is ever deleted.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from robosearch.ltr._labels.tier1_qrels import (
    Qrels,
    episode_of_segment_id,
    label_candidates,
)
from robosearch.ltr._labels.tier1_splits import SPLITS
from robosearch.ltr._training.dataset import TrainingSet, assert_no_episode_leak
from robosearch.ltr.feature_logger import TrainingFrame
from robosearch.schemas import RankingProfile, feature_names, feature_spec_hash
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.uri import read_bytes, write_bytes

__all__ = [
    "FRAMES_MANIFEST",
    "FRAMES_SCHEMA",
    "BuiltFrames",
    "FramesError",
    "JoinedQuery",
    "ProfileMismatchError",
    "ProfileStats",
    "UnknownQueryError",
    "build_training_sets",
    "frames_version",
    "join_frame",
    "load_frames",
    "write_frames",
]

FRAMES_MANIFEST: Final[str] = "manifest.json"
FRAMES_SCHEMA: Final[str] = "robosearch-ltr-frames-v1"
_GRADES: Final[tuple[int, ...]] = (0, 1, 2, 3, 4)


class FramesError(RuntimeError):
    """The logged frames cannot be turned into training sets."""


class UnknownQueryError(FramesError):
    """A logged query is not part of the qrels."""


class ProfileMismatchError(FramesError):
    """A query was served under another ranking profile than its Tier 1 profile."""


@dataclass(frozen=True, slots=True)
class JoinedQuery:
    """The join of one logged query: kept row indices (into the frame), labels, counts."""

    query_id: str
    kept: tuple[int, ...]
    labels: tuple[int, ...]
    episodes: tuple[str, ...]
    n_logged: int
    n_dropped_seed: int
    n_dropped_foreign: int


def join_frame(qrels: Qrels, frame: TrainingFrame) -> JoinedQuery:
    """Label one logged query and drop its seed-episode and foreign-split candidates."""
    try:
        query = qrels.query(frame.query_id)
    except KeyError:
        raise UnknownQueryError(f"logged query {frame.query_id!r} is not in the qrels") from None
    if frame.ranking_profile != query.profile.value:
        raise ProfileMismatchError(
            f"query {frame.query_id!r} was served under profile {frame.ranking_profile!r} but "
            f"its Tier 1 profile is {query.profile.value!r}"
        )
    ids = list(frame.candidate_ids)
    labelled = label_candidates(qrels, frame.query_id, ids, foreign="drop")
    first: dict[str, int] = {}
    for i, sid in enumerate(ids):
        if sid in labelled and sid not in first:
            first[sid] = i
    unique = set(ids)
    seed_dropped = (
        sum(1 for s in unique if episode_of_segment_id(s) == query.seed_episode_id)
        if qrels.exclude_seed_episode
        else 0
    )
    foreign = len(unique) - len(labelled) - seed_dropped
    order = sorted(first.values())
    kept_ids = [ids[i] for i in order]
    return JoinedQuery(
        query_id=frame.query_id,
        kept=tuple(order),
        labels=tuple(labelled[s] for s in kept_ids),
        episodes=tuple(episode_of_segment_id(s) for s in kept_ids),
        n_logged=len(ids),
        n_dropped_seed=seed_dropped,
        n_dropped_foreign=foreign,
    )


@dataclass(frozen=True, slots=True)
class ProfileStats:
    """Counts of one profile's training set (all JSON-ready)."""

    queries: int = 0
    rows: int = 0
    positives: int = 0
    logged_rows: int = 0
    dropped_seed: int = 0
    dropped_foreign: int = 0
    grade_counts: dict[str, int] = field(default_factory=lambda: {})
    per_split: dict[str, dict[str, Any]] = field(default_factory=lambda: {})
    queries_without_rows: tuple[str, ...] = ()
    queries_without_positive: int = 0

    def to_json(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "rows": self.rows,
            "positives": self.positives,
            "logged_rows": self.logged_rows,
            "dropped_seed": self.dropped_seed,
            "dropped_foreign": self.dropped_foreign,
            "grade_counts": self.grade_counts,
            "per_split": self.per_split,
            "queries_without_rows": list(self.queries_without_rows),
            "queries_without_positive": self.queries_without_positive,
        }


@dataclass(frozen=True, slots=True, eq=False)
class BuiltFrames:
    """The per-profile training sets and their counts."""

    sets: dict[RankingProfile, TrainingSet]
    stats: dict[RankingProfile, ProfileStats]
    joined: dict[str, JoinedQuery]


def build_training_sets(
    frames: Iterable[TrainingFrame],
    qrels: Qrels,
    *,
    selection: Collection[str] | None = None,
) -> BuiltFrames:
    """Join every logged frame (queries in ``selection`` only, when given) and build the sets.

    Frames of one query id must be unique (``iter_training_frames`` already collapsed duplicate
    ``(query, candidate)`` rows). Queries are processed in ``query_id`` order, so the result does
    not depend on the order the queries were collected in.
    """
    wanted = None if selection is None else set(selection)
    by_query: dict[str, TrainingFrame] = {}
    for frame in frames:
        if wanted is not None and frame.query_id not in wanted:
            continue
        if frame.query_id in by_query:
            raise FramesError(f"query {frame.query_id!r} appears twice among the frames")
        if not np.array_equal(frame.rrf_position, frame.rank_pre_postprocess):
            # B-32: the training rows carry rank_pre as the RRF baseline position; a model-mode
            # serving log has the serving model's rank there, so it must not be built this way
            raise FramesError(
                f"query {frame.query_id!r}: rank_pre_postprocess is not the RRF position "
                "(logged by a model, not in log-only mode)"
            )
        by_query[frame.query_id] = frame
    names = feature_names()
    cols: dict[RankingProfile, dict[str, list[Any]]] = {}
    joined: dict[str, JoinedQuery] = {}
    totals: dict[RankingProfile, dict[str, Any]] = {}
    for qid in sorted(by_query):
        frame = by_query[qid]
        jq = join_frame(qrels, frame)
        joined[qid] = jq
        query = qrels.query(qid)
        profile = query.profile
        agg = totals.setdefault(
            profile,
            {
                "queries": 0,
                "logged": 0,
                "seed": 0,
                "foreign": 0,
                "grades": dict.fromkeys(_GRADES, 0),
                "splits": {s: {"queries": 0, "rows": 0, "positives": 0} for s in SPLITS},
                "norows": [],
                "nopos": 0,
            },
        )
        agg["queries"] += 1
        agg["logged"] += jq.n_logged
        agg["seed"] += jq.n_dropped_seed
        agg["foreign"] += jq.n_dropped_foreign
        if not jq.kept:
            agg["norows"].append(qid)
            continue
        agg["splits"][query.split]["queries"] += 1
        agg["splits"][query.split]["rows"] += len(jq.kept)
        if not any(g >= 1 for g in jq.labels):
            agg["nopos"] += 1
        for g in jq.labels:
            agg["grades"][g] += 1
            if g >= 1:
                agg["splits"][query.split]["positives"] += 1
        rows = np.asarray(jq.kept, dtype=np.int64)
        col = cols.setdefault(
            profile,
            {
                "query_id": [],
                "candidate_id": [],
                "episode_id": [],
                "seed_episode_id": [],
                "label": [],
                "split": [],
                "weight": [],
                "rank_pre_postprocess": [],
                **{n: [] for n in names},
            },
        )
        k = len(jq.kept)
        col["query_id"].extend([qid] * k)
        col["candidate_id"].extend(frame.candidate_ids[i] for i in jq.kept)
        col["episode_id"].extend(jq.episodes)
        col["seed_episode_id"].extend([query.seed_episode_id] * k)
        col["label"].extend(jq.labels)
        col["split"].extend([query.split] * k)
        col["weight"].extend([1.0] * k)
        col["rank_pre_postprocess"].extend(frame.rank_pre_postprocess[rows].tolist())
        matrix = frame.features[rows]
        for j, name in enumerate(names):
            col[name].extend(matrix[:, j].tolist())
    sets: dict[RankingProfile, TrainingSet] = {}
    stats: dict[RankingProfile, ProfileStats] = {}
    for profile, agg in totals.items():
        if profile in cols:
            sets[profile] = TrainingSet.from_frame(cols[profile])
        grades = {str(g): int(c) for g, c in agg["grades"].items()}
        rows_n = sum(agg["grades"].values())
        stats[profile] = ProfileStats(
            queries=agg["queries"],
            rows=rows_n,
            positives=sum(c for g, c in agg["grades"].items() if g >= 1),
            logged_rows=agg["logged"],
            dropped_seed=agg["seed"],
            dropped_foreign=agg["foreign"],
            grade_counts=grades,
            per_split=cast("dict[str, dict[str, Any]]", agg["splits"]),
            queries_without_rows=tuple(agg["norows"]),
            queries_without_positive=agg["nopos"],
        )
    for ts in sets.values():
        assert_no_episode_leak(ts)
    return BuiltFrames(sets=sets, stats=stats, joined=joined)


# ------------------------------------------------------------------------------------ files
def frames_version(qrels_version: str, selection: Collection[str], config_sha256: str) -> str:
    """``<qrels version>-k<8 hex>``: a function of the qrels, the selected queries and the
    config."""
    digest = hashlib.sha256(
        json.dumps(
            {"qrels": qrels_version, "queries": sorted(selection), "config": config_sha256},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return f"{qrels_version}-k{digest[:8]}"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_blob(manifest: Mapping[str, Any]) -> bytes:
    return (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_frames(
    root: Path,
    corpus: str,
    version: str,
    built: BuiltFrames,
    manifest_extra: Mapping[str, Any],
) -> Path:
    """Write the sets and the manifest atomically under ``<root>/<corpus>/<version>/``.

    ``manifest_extra`` (run id, qrels identity, timings, verification summary, ...) is merged into
    the manifest next to the counts, fingerprints and file hashes computed here. An existing
    version with the same dataset fingerprints is left untouched; different content raises
    ``FileExistsError``.
    """
    target = root / corpus / version
    manifest_path = target / FRAMES_MANIFEST
    fingerprints = {p.value: ts.fingerprint() for p, ts in built.sets.items()}
    if manifest_path.is_file():
        old = cast("dict[str, Any]", json.loads(manifest_path.read_text(encoding="utf-8")))
        old_fp = {k: v["dataset_fingerprint"] for k, v in old.get("profiles", {}).items()}
        if old_fp == fingerprints:
            return target
        raise FileExistsError(
            f"frames version {corpus}/{version} already exists with other content"
        )
    target.mkdir(parents=True, exist_ok=True)
    profiles: dict[str, Any] = {}
    for profile in RankingProfile:
        stats = built.stats.get(profile)
        entry: dict[str, Any] = {} if stats is None else stats.to_json()
        ts = built.sets.get(profile)
        if ts is not None:
            name = f"{profile.value}.parquet"
            tmp = target / f".{name}.tmp-{os.getpid()}"
            ts.save(tmp)
            blob = tmp.read_bytes()
            with tmp.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp, target / name)
            entry["file"] = {"name": name, "sha256": _sha(blob), "bytes": len(blob)}
            entry["dataset_fingerprint"] = ts.fingerprint()
            entry["n_features"] = ts.n_features
        profiles[profile.value] = entry
    manifest: dict[str, Any] = {
        "schema": FRAMES_SCHEMA,
        "corpus": corpus,
        "version": version,
        "feature_spec_hash": feature_spec_hash(),
        "feature_names": list(feature_names()),
        "profiles": profiles,
        **dict(manifest_extra),
    }
    write_bytes(uri_from_local_path(manifest_path.absolute()), _manifest_blob(manifest))
    return target


def load_frames(location: Path) -> tuple[dict[RankingProfile, TrainingSet], dict[str, Any]]:
    """Read a frames directory: verifies every file's sha256, the spec hash and fingerprints."""
    manifest = cast(
        "dict[str, Any]",
        json.loads(read_bytes(uri_from_local_path((location / FRAMES_MANIFEST).absolute()))),
    )
    if manifest.get("schema") != FRAMES_SCHEMA:
        raise FramesError(f"unsupported frames manifest schema {manifest.get('schema')!r}")
    sets: dict[RankingProfile, TrainingSet] = {}
    for name, entry in cast("dict[str, dict[str, Any]]", manifest["profiles"]).items():
        file = entry.get("file")
        if file is None:
            continue
        path = location / str(file["name"])
        if _sha(path.read_bytes()) != file["sha256"]:
            raise FramesError(f"sha256 mismatch for {file['name']}: the file was modified")
        ts = TrainingSet.load(path)
        if ts.fingerprint() != entry["dataset_fingerprint"]:
            raise FramesError(f"dataset fingerprint mismatch for {name}")
        sets[RankingProfile(name)] = ts
    return sets, manifest
