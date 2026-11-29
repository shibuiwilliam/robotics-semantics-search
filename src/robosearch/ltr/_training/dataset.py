"""``TrainingSet``: the validated, leak-checked matrix the LambdaMART trainer reads.

Rows are (query, candidate segment) pairs of ONE ranking profile, in FEATURE_SPEC column order
(`feature_names()`), with a grade 0..4 label, the candidate's episode, the query's seed episode
(when known) and the split (``train`` / ``val`` / ``test``). Rows of one query are contiguous and
ordered by candidate order (``from_frame`` sorts by ``rank_pre_postprocess`` then ``candidate_id``
when those columns exist), so ``rank_pre`` ties and metric tie-breaks are well defined.

Split safety (CLAUDE.md 4.6): no episode appears in more than one split, whether as a candidate
or as a query's seed episode, and no query appears in more than one split.
:func:`assert_no_episode_leak` enforces that; :func:`group_kfold` builds cross-validation folds
that respect the same groups.

Features are taken from the LOGGED vectors only (invariant 6); this module never computes one.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._labels.tier1_splits import SPLITS, Split
from robosearch.ltr._training.arrow_io import columns_of, read_parquet, write_parquet
from robosearch.schemas.ltr import feature_names, feature_spec_hash

__all__ = [
    "N_GRADES",
    "SplitLeakError",
    "TrainingSet",
    "TrainingSetError",
    "assert_no_episode_leak",
    "group_kfold",
]

N_GRADES: Final[int] = 5
FORMAT_VERSION: Final[int] = 1

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]
Str = NDArray[np.str_]
GroupBy = Literal["episode_id", "query_id", "both"]


class TrainingSetError(ValueError):
    """The arrays do not form a valid training set (shape, NaN, labels, contiguity, stale spec)."""


class SplitLeakError(TrainingSetError):
    """An episode or a query is present in more than one split (or cross-validation fold)."""


def _as_str(a: object, name: str, n: int) -> Str:
    arr = np.asarray(a, dtype=np.str_)
    if arr.shape != (n,):
        raise TrainingSetError(f"{name} must have shape ({n},), got {arr.shape}")
    return arr


def _query_runs(query_ids: Str) -> tuple[I64, I64]:
    """Start offsets and sizes of the runs of equal query ids (rows of a query are contiguous)."""
    n = query_ids.shape[0]
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    change = np.flatnonzero(query_ids[1:] != query_ids[:-1]) + 1
    starts = np.concatenate(([0], change)).astype(np.int64)
    sizes = np.diff(np.concatenate((starts, [n]))).astype(np.int64)
    return starts, sizes


@dataclass(frozen=True, eq=False)
class TrainingSet:
    """Validated training data of one ranking profile (arrays are copied and read-only).

    ``seed_episode_ids`` holds, per row, the seed episode of the row's query (``""`` = unknown);
    ``weights`` is the per-row sample weight (1.0 until Phase 4 fills in IPW); ``rank_pre`` is the
    optional logged 1-based pre-postprocess rank (RRF baseline ordering).
    """

    X: F64  # shape: (n, F), FEATURE_SPEC column order
    y: I64  # shape: (n,), grades 0..4
    query_ids: Str  # shape: (n,)
    episode_ids: Str  # shape: (n,), episode of the CANDIDATE segment
    splits: Str  # shape: (n,), train | val | test
    weights: F64 | None = None  # shape: (n,)
    seed_episode_ids: Str | None = None  # shape: (n,)
    rank_pre: I64 | None = None  # shape: (n,)
    feature_names: tuple[str, ...] = field(default_factory=feature_names)
    spec_hash: str = field(default_factory=feature_spec_hash)

    def __post_init__(self) -> None:
        names = feature_names()
        if tuple(self.feature_names) != names:
            raise TrainingSetError(
                "feature_names do not match FEATURE_SPEC order "
                f"(got {len(self.feature_names)} names, expected {len(names)}; "
                f"first mismatch: {_first_mismatch(tuple(self.feature_names), names)})"
            )
        if self.spec_hash != feature_spec_hash():
            raise TrainingSetError(
                "feature_spec_hash mismatch: the data was built against another FEATURE_SPEC"
            )
        x = np.array(self.X, dtype=np.float64, copy=True)
        if x.ndim != 2 or x.shape[1] != len(names):
            raise TrainingSetError(f"X must have shape (n, {len(names)}), got {x.shape}")
        n = x.shape[0]
        if not np.isfinite(x).all():
            bad = sorted({names[j] for j in np.flatnonzero(~np.isfinite(x).all(axis=0))})
            raise TrainingSetError(f"X has non-finite values (NaN never reaches the model): {bad}")
        y_raw = np.asarray(self.y)
        if y_raw.shape != (n,):
            raise TrainingSetError(f"y must have shape ({n},), got {y_raw.shape}")
        if not np.all(np.isfinite(y_raw.astype(np.float64))) or not np.array_equal(
            y_raw, np.round(y_raw.astype(np.float64))
        ):
            raise TrainingSetError("labels must be integers")
        y = y_raw.astype(np.int64)
        if n and (int(y.min()) < 0 or int(y.max()) >= N_GRADES):
            raise TrainingSetError(f"labels must be in 0..{N_GRADES - 1}")
        qids = _as_str(self.query_ids, "query_ids", n)
        eids = _as_str(self.episode_ids, "episode_ids", n)
        splits = _as_str(self.splits, "splits", n)
        if np.any(qids == "") or np.any(eids == ""):
            raise TrainingSetError("query_ids and episode_ids must be non-empty")
        bad_splits = sorted(set(splits.tolist()) - set(SPLITS))
        if bad_splits:
            raise TrainingSetError(f"splits must be in {list(SPLITS)}, got {bad_splits}")
        w = (
            np.ones(n, np.float64)
            if self.weights is None
            else np.array(self.weights, dtype=np.float64, copy=True)
        )
        if w.shape != (n,) or not np.isfinite(w).all() or (n and float(w.min()) <= 0.0):
            raise TrainingSetError("weights must be finite, > 0 and of shape (n,)")
        seeds = (
            None
            if self.seed_episode_ids is None
            else _as_str(self.seed_episode_ids, "seed_episode_ids", n)
        )
        rank_pre: I64 | None = None
        if self.rank_pre is not None:
            rank_pre = np.array(self.rank_pre, dtype=np.int64, copy=True)
            if rank_pre.shape != (n,) or (n and int(rank_pre.min()) < 1):
                raise TrainingSetError("rank_pre must be 1-based integers of shape (n,)")
        starts, sizes = _query_runs(qids)
        if len(np.unique(qids)) != len(starts):
            dup = _first_noncontiguous(qids)
            raise TrainingSetError(f"rows of query {dup!r} are not contiguous")
        if seeds is not None:
            for s, size in zip(starts, sizes, strict=True):
                if len(np.unique(seeds[s : s + size])) != 1:
                    raise TrainingSetError(
                        f"query {qids[s]!r} has more than one seed episode across its rows"
                    )
        arrays: dict[str, Any] = {
            "X": x,
            "y": y,
            "query_ids": qids,
            "episode_ids": eids,
            "splits": splits,
            "weights": w,
            "seed_episode_ids": seeds,
            "rank_pre": rank_pre,
        }
        for key, arr in arrays.items():
            if arr is not None:
                arr.setflags(write=False)
            object.__setattr__(self, key, arr)
        object.__setattr__(self, "feature_names", tuple(self.feature_names))

    # ------------------------------------------------------------------ basics
    @property
    def n_rows(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    def group_sizes(self) -> I64:
        """Rows per query in row order (the LightGBM ``group`` vector)."""
        return _query_runs(self.query_ids)[1]

    def query_order(self) -> Str:
        """Distinct query ids in row order."""
        starts, _ = _query_runs(self.query_ids)
        return self.query_ids[starts]

    def split_mask(self, split: Split) -> NDArray[np.bool_]:
        return self.splits == split

    def n_queries(self, split: Split | None = None) -> int:
        ids = self.query_ids if split is None else self.query_ids[self.split_mask(split)]
        return len(np.unique(ids))

    def feature_index(self, name: str) -> int:
        try:
            return self.feature_names.index(name)
        except ValueError:
            raise TrainingSetError(f"unknown feature {name!r}") from None

    def select(self, mask: NDArray[np.bool_] | Sequence[int] | NDArray[np.int64]) -> TrainingSet:
        """Sub-set by boolean mask or sorted row indices (keeps the row order)."""
        idx = np.asarray(mask)
        if idx.dtype == np.bool_:
            if idx.shape != (self.n_rows,):
                raise TrainingSetError("boolean mask must have shape (n,)")
            idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        if idx.size and np.any(np.diff(idx) <= 0):
            raise TrainingSetError("row indices must be strictly increasing")
        return TrainingSet(
            X=self.X[idx],
            y=self.y[idx],
            query_ids=self.query_ids[idx],
            episode_ids=self.episode_ids[idx],
            splits=self.splits[idx],
            weights=None if self.weights is None else self.weights[idx],
            seed_episode_ids=None if self.seed_episode_ids is None else self.seed_episode_ids[idx],
            rank_pre=None if self.rank_pre is None else self.rank_pre[idx],
            feature_names=self.feature_names,
            spec_hash=self.spec_hash,
        )

    def by_query(self, values: NDArray[Any], split: Split | None = None) -> dict[str, Any]:
        """``{query_id: values[rows of the query]}`` (row order) for one split or all rows."""
        if values.shape[0] != self.n_rows:
            raise TrainingSetError("values must have one entry per row")
        out: dict[str, Any] = {}
        starts, sizes = _query_runs(self.query_ids)
        for s, size in zip(starts.tolist(), sizes.tolist(), strict=True):
            if split is not None and self.splits[s] != split:
                continue
            out[str(self.query_ids[s])] = values[s : s + size]
        return out

    def fingerprint(self) -> str:
        """sha256 over the feature contract and every array (stable across runs/machines)."""
        h = hashlib.sha256()
        h.update(self.spec_hash.encode())
        h.update(json.dumps(self.feature_names).encode())
        for arr in (self.X, self.y, self.weights, self.rank_pre):
            if arr is None:
                h.update(b"none")
            else:
                h.update(str(arr.dtype).encode())
                h.update(np.ascontiguousarray(arr).tobytes())
        for sarr in (self.query_ids, self.episode_ids, self.splits, self.seed_episode_ids):
            if sarr is None:
                h.update(b"none")
            else:
                h.update("\x1f".join(sarr.tolist()).encode())
        return h.hexdigest()

    # ------------------------------------------------------------------ builders / IO
    @classmethod
    def from_frame(cls, frame: object) -> TrainingSet:
        """Build from a pyarrow table, a pandas-like frame or a ``{column: values}`` mapping.

        Required columns: ``query_id``, ``episode_id`` (candidate's), ``label`` (0..4), ``split``
        and the features, either as one column per FEATURE_SPEC name or a ``features`` column of
        ``{name: value}`` maps. Optional: ``seed_episode_id``, ``weight``, ``candidate_id``,
        ``rank_pre_postprocess``. Rows are grouped by query (first appearance) and ordered inside
        a query by ``rank_pre_postprocess`` then ``candidate_id`` when present, else input order.
        """
        try:
            cols = columns_of(frame)
        except TypeError as exc:
            raise TrainingSetError(
                f"cannot build a TrainingSet from {type(frame).__name__}"
            ) from exc
        return _from_columns(cols, reorder=True)

    def save(self, path: Path | str) -> None:
        """Write Parquet (zstd) with the spec hash and fingerprint in the schema metadata."""
        cols: dict[str, tuple[str, Sequence[Any]]] = {
            "query_id": ("string", self.query_ids.tolist()),
            "episode_id": ("string", self.episode_ids.tolist()),
            "split": ("string", self.splits.tolist()),
            "label": ("int64", self.y.tolist()),
            "weight": ("float64", self.weights.tolist())
            if self.weights is not None
            else ("float64", []),
        }
        if self.seed_episode_ids is not None:
            cols["seed_episode_id"] = ("string", self.seed_episode_ids.tolist())
        if self.rank_pre is not None:
            cols["rank_pre_postprocess"] = ("int64", self.rank_pre.tolist())
        for j, name in enumerate(self.feature_names):
            cols[name] = ("float64", self.X[:, j].tolist())
        meta = {
            "robosearch.format_version": str(FORMAT_VERSION),
            "robosearch.feature_spec_hash": self.spec_hash,
            "robosearch.fingerprint": self.fingerprint(),
        }
        write_parquet(path, cols, meta)

    @classmethod
    def load(cls, path: Path | str) -> TrainingSet:
        """Read a file written by :meth:`save`; refuses a stale FEATURE_SPEC or altered data."""
        cols, meta = read_parquet(path)
        stored_hash = meta.get("robosearch.feature_spec_hash", "")
        if stored_hash != feature_spec_hash():
            raise TrainingSetError(
                "training set was written against another FEATURE_SPEC "
                f"(stored {stored_hash[:12] or '<none>'}, current {feature_spec_hash()[:12]}); "
                "re-collect it from the feature logs"
            )
        ts = _from_columns(cols, reorder=False)
        if meta.get("robosearch.fingerprint", "") != ts.fingerprint():
            raise TrainingSetError("training set fingerprint mismatch: the file was altered")
        return ts


def _first_mismatch(got: Sequence[str], want: Sequence[str]) -> str:
    for i, (a, b) in enumerate(zip(got, want, strict=False)):
        if a != b:
            return f"position {i}: {a!r} != {b!r}"
    return "length differs"


def _first_noncontiguous(qids: Str) -> str:
    seen: set[str] = set()
    prev = None
    for q in qids.tolist():
        if q != prev:
            if q in seen:
                return q
            seen.add(q)
            prev = q
    return ""


# ---------------------------------------------------------------------------- frame -> arrays
Columns = Mapping[str, list[Any]]


def _feature_matrix(cols: Columns, n: int) -> F64:
    names = feature_names()
    if set(names) <= set(cols):
        if n == 0:
            return np.zeros((0, len(names)), np.float64)
        return np.column_stack([np.asarray(cols[k], dtype=np.float64) for k in names])
    if "features" not in cols:
        missing = sorted(set(names) - set(cols))
        raise TrainingSetError(
            f"missing feature columns {missing} (or a `features` map column); "
            "features must be exactly FEATURE_SPEC"
        )
    x = np.zeros((n, len(names)), np.float64)
    for i, raw in enumerate(cols["features"]):
        row: dict[str, Any] = dict(raw) if raw is not None else {}
        keys = set(row)
        if keys != set(names):
            unknown = sorted(keys - set(names))
            missing = sorted(set(names) - keys)
            raise TrainingSetError(
                f"row {i}: features differ from FEATURE_SPEC (unknown {unknown}, missing {missing})"
            )
        x[i] = [float(row[k]) for k in names]
    return x


def _from_columns(cols: Columns, *, reorder: bool) -> TrainingSet:
    required = {"query_id", "episode_id", "label", "split"}
    if required - set(cols):
        raise TrainingSetError(f"missing columns {sorted(required - set(cols))}")
    n = len(cols["query_id"])
    if any(len(v) != n for v in cols.values()):
        raise TrainingSetError("all columns must have the same length")
    x = _feature_matrix(cols, n)
    if any(v is None for v in cols["label"]):
        raise TrainingSetError("labels must not be null")
    y = np.asarray(cols["label"], dtype=np.float64)
    qids = np.asarray(cols["query_id"], dtype=np.str_)
    eids = np.asarray(cols["episode_id"], dtype=np.str_)
    splits = np.asarray(cols["split"], dtype=np.str_)
    weights = np.asarray(cols["weight"], dtype=np.float64) if "weight" in cols else None
    seeds: Str | None = None
    if "seed_episode_id" in cols:
        seeds = np.asarray(["" if v is None else v for v in cols["seed_episode_id"]], dtype=np.str_)
    rank_pre: I64 | None = None
    if "rank_pre_postprocess" in cols:
        if any(v is None for v in cols["rank_pre_postprocess"]):
            raise TrainingSetError("rank_pre_postprocess must not be null")
        rank_pre = np.asarray(cols["rank_pre_postprocess"], dtype=np.int64)
    if reorder and n:
        cand = (
            np.asarray(cols["candidate_id"], dtype=np.str_)
            if "candidate_id" in cols
            else np.zeros(n, dtype=np.str_)
        )
        first: dict[str, int] = {}
        qrank = np.empty(n, np.int64)
        for i, q in enumerate(qids.tolist()):
            qrank[i] = first.setdefault(q, len(first))
        within = rank_pre if rank_pre is not None else np.zeros(n, np.int64)
        order = np.lexsort((np.arange(n), cand, within, qrank))
        x, y, qids, eids, splits = x[order], y[order], qids[order], eids[order], splits[order]
        weights = None if weights is None else weights[order]
        seeds = None if seeds is None else seeds[order]
        rank_pre = None if rank_pre is None else rank_pre[order]
    return TrainingSet(
        X=x,
        y=y,  # pyright: ignore[reportArgumentType]  # validated to be integral by the constructor
        query_ids=qids,
        episode_ids=eids,
        splits=splits,
        weights=weights,
        seed_episode_ids=seeds,
        rank_pre=rank_pre,
    )


# ------------------------------------------------------------------------------ split safety
def _episode_split_map(ts: TrainingSet) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {}
    for e, s in zip(ts.episode_ids.tolist(), ts.splits.tolist(), strict=True):
        seen.setdefault(e, set()).add(s)
    if ts.seed_episode_ids is not None:
        for e, s in zip(ts.seed_episode_ids.tolist(), ts.splits.tolist(), strict=True):
            if e:
                seen.setdefault(e, set()).add(s)
    return seen


def assert_no_episode_leak(ts: TrainingSet) -> None:
    """Raise :class:`SplitLeakError` unless splits are disjoint in episodes AND queries.

    An episode leaks when it is a candidate or a query seed in more than one split (a candidate
    in ``train`` and the seed of a ``test`` query counts); a query leaks when its rows carry
    more than one split.
    """
    problems: list[str] = []
    ep = {e: sorted(s) for e, s in _episode_split_map(ts).items() if len(s) > 1}
    if ep:
        sample = ", ".join(f"{e!r}: {s}" for e, s in sorted(ep.items())[:5])
        problems.append(
            f"{len(ep)} episode(s) appear in more than one split (candidate or seed role): {sample}"
        )
    qs: dict[str, set[str]] = {}
    for q, s in zip(ts.query_ids.tolist(), ts.splits.tolist(), strict=True):
        qs.setdefault(q, set()).add(s)
    qleak = {q: sorted(s) for q, s in qs.items() if len(s) > 1}
    if qleak:
        sample = ", ".join(f"{q!r}: {s}" for q, s in sorted(qleak.items())[:5])
        problems.append(f"{len(qleak)} query id(s) appear in more than one split: {sample}")
    if problems:
        raise SplitLeakError("train/val/test leak: " + "; ".join(problems))


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, k: str) -> str:
        self.parent.setdefault(k, k)
        root = k
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[k] != root:
            self.parent[k], k = root, self.parent[k]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _row_groups(ts: TrainingSet, by: GroupBy) -> Str:
    if by == "query_id":
        return ts.query_ids
    if by == "episode_id":
        return ts.episode_ids
    uf = _UnionFind()
    for i in range(ts.n_rows):
        q = "q:" + str(ts.query_ids[i])
        uf.union(q, "e:" + str(ts.episode_ids[i]))
        if ts.seed_episode_ids is not None and ts.seed_episode_ids[i]:
            uf.union(q, "e:" + str(ts.seed_episode_ids[i]))
    return np.asarray([uf.find("q:" + str(q)) for q in ts.query_ids.tolist()], dtype=np.str_)


def group_kfold(
    ts: TrainingSet, n_splits: int = 5, *, by: GroupBy = "both", seed: int = 0
) -> list[tuple[I64, I64]]:
    """Deterministic grouped K-fold: ``[(train_rows, test_rows), ...]`` (row indices).

    ``by="query_id"``: all rows of a query stay together. ``by="episode_id"``: all rows whose
    CANDIDATE episode is the same stay together (this can split one query's candidate list over
    folds: only for diagnostics, not for list-wise ranking). ``by="both"`` (default; use for
    ranking): connected components of the query / candidate-episode / seed-episode graph, so no
    episode and no query is ever shared between a fold's train and test rows.

    Groups are shuffled with ``np.random.default_rng(seed)`` and greedily packed into the
    currently smallest fold (largest groups first). Raises :class:`SplitLeakError` if the
    resulting folds would share a group (cannot happen for correct input; checked anyway).
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    groups = _row_groups(ts, by)
    uniq, inverse = np.unique(groups, return_inverse=True)
    if len(uniq) < n_splits:
        raise ValueError(f"only {len(uniq)} group(s) by {by!r} for {n_splits} folds")
    sizes = np.bincount(inverse, minlength=len(uniq))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    order = perm[np.argsort(-sizes[perm], kind="stable")]
    load = np.zeros(n_splits, np.int64)
    fold_of = np.zeros(len(uniq), np.int64)
    for g in order.tolist():
        k = int(np.argmin(load))
        fold_of[g] = k
        load[k] += sizes[g]
    row_fold = fold_of[inverse]
    folds: list[tuple[I64, I64]] = []
    for k in range(n_splits):
        test = np.flatnonzero(row_fold == k).astype(np.int64)
        train = np.flatnonzero(row_fold != k).astype(np.int64)
        _assert_folds_disjoint(ts, train, test, by)
        folds.append((train, test))
    return folds


def _assert_folds_disjoint(ts: TrainingSet, train: I64, test: I64, by: GroupBy) -> None:
    checks: list[tuple[str, Str, Str]] = []
    if by in ("query_id", "both"):
        checks.append(("query_id", ts.query_ids[train], ts.query_ids[test]))
    if by in ("episode_id", "both"):
        tr_e, te_e = ts.episode_ids[train], ts.episode_ids[test]
        if by == "both" and ts.seed_episode_ids is not None:
            tr_e = np.concatenate((tr_e, ts.seed_episode_ids[train]))
            te_e = np.concatenate((te_e, ts.seed_episode_ids[test]))
        checks.append(("episode_id", tr_e[tr_e != ""], te_e[te_e != ""]))
    for name, a, b in checks:
        shared = sorted(set(a.tolist()) & set(b.tolist()))
        if shared:
            raise SplitLeakError(
                f"cross-validation fold shares {len(shared)} {name}(s) between train and test, "
                f"e.g. {shared[:5]}"
            )
