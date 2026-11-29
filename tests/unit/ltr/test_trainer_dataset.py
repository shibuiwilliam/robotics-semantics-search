"""TrainingSet validation, frame builder, Parquet round-trip, leak assertions and group K-fold."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.ltr._training.arrow_io import read_parquet, write_parquet
from robosearch.ltr._training.dataset import _assert_folds_disjoint  # pyright: ignore[reportPrivateUsage]
from robosearch.ltr.trainer import (
    SplitLeakError,
    TrainingSet,
    TrainingSetError,
    assert_no_episode_leak,
    group_kfold,
)
from robosearch.schemas.ltr import feature_names, feature_spec_hash
from tests.unit.ltr.test_trainer_support import make_training_set


def _kw(ts: TrainingSet, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "X": ts.X,
        "y": ts.y,
        "query_ids": ts.query_ids,
        "episode_ids": ts.episode_ids,
        "splits": ts.splits,
        "seed_episode_ids": ts.seed_episode_ids,
        "rank_pre": ts.rank_pre,
    }
    base.update(over)
    return base


def small() -> TrainingSet:
    return make_training_set(seed=2, queries={"train": 4, "val": 3, "test": 3}, candidates=6)


# --------------------------------------------------------------------------- validation
def test_valid_set_basics_and_immutability() -> None:
    ts = small()
    assert ts.X.shape == (60, len(feature_names()))
    assert ts.feature_names == feature_names()
    assert ts.group_sizes().tolist() == [6] * 10
    assert ts.n_queries("val") == 3
    assert ts.weights is not None and bool(np.all(ts.weights == 1.0))
    with pytest.raises(ValueError, match="read-only"):
        ts.X[0, 0] = 1.0
    src = ts.X.copy()
    src_ts = TrainingSet(**_kw(ts, X=src))
    src[0, 0] = 99.0  # the dataclass holds its own copy
    assert src_ts.X[0, 0] != 99.0


def _x_with(ts: TrainingSet, value: float) -> dict[str, Any]:
    x = ts.X.copy()
    x[1, 3] = value
    return {"X": x}


def _rank_pre_shifted(ts: TrainingSet) -> dict[str, Any]:
    assert ts.rank_pre is not None
    return {"rank_pre": ts.rank_pre - 100}


def _empty_episode(ts: TrainingSet) -> dict[str, Any]:
    eids = ts.episode_ids.copy()
    eids[0] = ""
    return {"episode_ids": eids}


def _bad_split(ts: TrainingSet) -> dict[str, Any]:
    return {"splits": np.where(ts.splits == "val", "valid", ts.splits)}


_INVALID: list[tuple[str, Callable[[TrainingSet], dict[str, Any]], str]] = [
    ("narrow X", lambda ts: {"X": ts.X[:, :-1]}, "shape"),
    ("NaN", lambda ts: _x_with(ts, float("nan")), "non-finite"),
    ("inf", lambda ts: _x_with(ts, float("inf")), "non-finite"),
    ("grade 5", lambda ts: {"y": ts.y + 5}, "labels must be in 0..4"),
    ("grade -1", lambda ts: {"y": ts.y - 1}, "labels must be in 0..4"),
    ("fractional grade", lambda ts: {"y": ts.y + 0.5}, "integers"),
    ("short y", lambda ts: {"y": ts.y[:-1]}, "shape"),
    ("bad split name", _bad_split, "splits must be"),
    ("zero weights", lambda ts: {"weights": np.zeros(ts.n_rows)}, "weights"),
    ("NaN weights", lambda ts: {"weights": np.full(ts.n_rows, np.nan)}, "weights"),
    ("rank < 1", _rank_pre_shifted, "rank_pre"),
    ("empty episode id", _empty_episode, "non-empty"),
]


@pytest.mark.parametrize(
    ("mutate", "message"), [(m, msg) for _, m, msg in _INVALID], ids=[n for n, _, _ in _INVALID]
)
def test_invalid_arrays_are_rejected(
    mutate: Callable[[TrainingSet], dict[str, Any]], message: str
) -> None:
    ts = small()
    with pytest.raises(TrainingSetError, match=message):
        TrainingSet(**_kw(ts, **mutate(ts)))


def test_rows_of_a_query_must_be_contiguous() -> None:
    ts = small()
    order = np.arange(ts.n_rows)
    order[[0, 6]] = order[[6, 0]]  # interleave the first two queries
    with pytest.raises(TrainingSetError, match="not contiguous"):
        TrainingSet(**_kw(ts, **{k: v[order] for k, v in _kw(ts).items()}))


def test_one_query_one_seed_episode() -> None:
    ts = small()
    seeds = ts.seed_episode_ids.copy()  # pyright: ignore[reportOptionalMemberAccess]
    seeds[1] = "other-seed"
    with pytest.raises(TrainingSetError, match="more than one seed"):
        TrainingSet(**_kw(ts, seed_episode_ids=seeds))


def test_feature_names_and_spec_hash_are_checked() -> None:
    ts = small()
    with pytest.raises(TrainingSetError, match="FEATURE_SPEC order"):
        TrainingSet(**_kw(ts), feature_names=tuple(reversed(feature_names())))
    with pytest.raises(TrainingSetError, match="feature_spec_hash"):
        TrainingSet(**_kw(ts), spec_hash="0" * 64)


def test_select_keeps_order_and_rejects_unsorted_rows() -> None:
    ts = small()
    val = ts.select(ts.split_mask("val"))
    assert val.n_queries() == 3 and set(val.splits.tolist()) == {"val"}
    with pytest.raises(TrainingSetError, match="increasing"):
        ts.select([3, 1])


# ---------------------------------------------------------------------------- from_frame
def _frame(ts: TrainingSet) -> dict[str, list[Any]]:
    cols: dict[str, list[Any]] = {
        "query_id": ts.query_ids.tolist(),
        "episode_id": ts.episode_ids.tolist(),
        "label": ts.y.tolist(),
        "split": ts.splits.tolist(),
        "seed_episode_id": ts.seed_episode_ids.tolist(),  # pyright: ignore[reportOptionalMemberAccess]
        "rank_pre_postprocess": ts.rank_pre.tolist(),  # pyright: ignore[reportOptionalMemberAccess]
        "candidate_id": [f"c{i:03d}" for i in range(ts.n_rows)],
    }
    for j, name in enumerate(ts.feature_names):
        cols[name] = ts.X[:, j].tolist()
    return cols


def test_from_frame_columns_equal_the_arrays() -> None:
    ts = small()
    assert ts.rank_pre is not None
    back = TrainingSet.from_frame(_frame(ts))
    assert back.rank_pre is not None
    assert back.query_order().tolist() == ts.query_order().tolist()
    assert back.n_rows == ts.n_rows
    # rank_pre within a query is a permutation: rows come back sorted by it
    expected = {q: sorted(r.tolist()) for q, r in ts.by_query(ts.rank_pre).items()}
    for q, ranks in back.by_query(back.rank_pre).items():
        assert ranks.tolist() == expected[q]
        assert sorted(back.by_query(back.y)[q].tolist()) == sorted(ts.by_query(ts.y)[q].tolist())


def test_from_frame_groups_interleaved_rows_and_orders_by_rank_then_candidate_id() -> None:
    ts = small()
    cols = _frame(ts)
    n = ts.n_rows
    order = np.random.default_rng(0).permutation(n)  # scramble everything
    shuffled = {k: [v[i] for i in order] for k, v in cols.items()}
    back = TrainingSet.from_frame(shuffled)
    assert back.rank_pre is not None
    assert back.group_sizes().tolist() == [6] * 10
    for q, ranks in back.by_query(back.rank_pre).items():
        assert ranks.tolist() == [1, 2, 3, 4, 5, 6], q
    # equal ranks: candidate_id breaks the tie
    tied = {
        **{k: v[:3] for k, v in cols.items()},
        "rank_pre_postprocess": [1, 1, 1],
        "candidate_id": ["c", "a", "b"],
        "query_id": ["q"] * 3,
        "split": ["train"] * 3,
    }
    got = TrainingSet.from_frame(tied)
    assert got.y.tolist() == [cols["label"][1], cols["label"][2], cols["label"][0]]


def test_from_frame_accepts_pyarrow_and_feature_map_column() -> None:
    ts = small()
    cols = _frame(ts)
    table = importlib.import_module("pyarrow").table(cols)
    assert TrainingSet.from_frame(table).n_rows == ts.n_rows
    names = feature_names()
    mapped = {k: v for k, v in cols.items() if k not in names}
    mapped["features"] = [
        {n: float(ts.X[i, j]) for j, n in enumerate(names)} for i in range(ts.n_rows)
    ]
    via_map = TrainingSet.from_frame(mapped)
    assert np.array_equal(
        np.sort(via_map.X, axis=0), np.sort(TrainingSet.from_frame(cols).X, axis=0)
    )


def test_from_frame_rejects_unknown_missing_and_bad_inputs() -> None:
    ts = small()
    cols = _frame(ts)
    with pytest.raises(TrainingSetError, match="missing feature columns"):
        TrainingSet.from_frame({k: v for k, v in cols.items() if k != "has_dtw"})
    with pytest.raises(TrainingSetError, match="missing columns"):
        TrainingSet.from_frame({k: v for k, v in cols.items() if k != "label"})
    bad = dict(cols)
    bad["features"] = [{"not_a_feature": 1.0}] * ts.n_rows
    bad = {k: v for k, v in bad.items() if k not in feature_names()}
    with pytest.raises(TrainingSetError, match="differ from FEATURE_SPEC"):
        TrainingSet.from_frame(bad)
    with pytest.raises(TrainingSetError, match="cannot build"):
        TrainingSet.from_frame(42)
    with pytest.raises(TrainingSetError, match="same length"):
        TrainingSet.from_frame({**cols, "label": cols["label"][:-1]})


# ------------------------------------------------------------------------------ save/load
def test_parquet_round_trip_and_fingerprint(tmp_path: Path) -> None:
    ts = small()
    path = tmp_path / "ts.parquet"
    ts.save(path)
    back = TrainingSet.load(path)
    assert back.fingerprint() == ts.fingerprint()
    assert np.array_equal(back.X, ts.X) and np.array_equal(back.y, ts.y)
    assert back.query_ids.tolist() == ts.query_ids.tolist()
    assert back.seed_episode_ids is not None and back.rank_pre is not None
    # any data change changes the fingerprint
    y2 = ts.y.copy()
    y2[0] = (y2[0] + 1) % 5
    assert TrainingSet(**_kw(ts, y=y2)).fingerprint() != ts.fingerprint()


def test_load_refuses_stale_spec_and_altered_data(tmp_path: Path) -> None:
    ts = small()
    path = tmp_path / "ts.parquet"
    ts.save(path)
    cols, meta = read_parquet(path)
    kinds: dict[str, tuple[str, list[Any]]] = {}
    for k, v in cols.items():
        kind = (
            "string" if isinstance(v[0], str) else ("int64" if isinstance(v[0], int) else "float64")
        )
        kinds[k] = (kind, v)
    stale = tmp_path / "stale.parquet"
    write_parquet(stale, kinds, {**meta, "robosearch.feature_spec_hash": "0" * 64})
    with pytest.raises(TrainingSetError, match="another FEATURE_SPEC"):
        TrainingSet.load(stale)
    assert meta["robosearch.feature_spec_hash"] == feature_spec_hash()
    kinds["label"] = ("int64", [(v + 1) % 5 for v in cols["label"]])
    altered = tmp_path / "altered.parquet"
    write_parquet(altered, kinds, meta)
    with pytest.raises(TrainingSetError, match="fingerprint"):
        TrainingSet.load(altered)


# ------------------------------------------------------------------------------- leaks
def test_clean_set_passes_the_leak_assertion() -> None:
    assert_no_episode_leak(small())
    assert_no_episode_leak(make_training_set(seed=3, with_seed_episodes=False))


def test_candidate_episode_in_two_splits_is_a_leak() -> None:
    ts = small()
    eids = ts.episode_ids.copy()
    test_row = int(np.flatnonzero(ts.splits == "test")[0])
    train_row = int(np.flatnonzero(ts.splits == "train")[0])
    eids[test_row] = eids[train_row]
    leaked = TrainingSet(**_kw(ts, episode_ids=eids))
    with pytest.raises(SplitLeakError, match=eids[train_row]):
        assert_no_episode_leak(leaked)


def test_seed_episode_of_a_heldout_query_equal_to_a_train_candidate_is_a_leak() -> None:
    ts = small()
    seeds = ts.seed_episode_ids.copy()  # pyright: ignore[reportOptionalMemberAccess]
    test_rows = np.flatnonzero(ts.splits == "test")[:6]  # first test query
    train_ep = ts.episode_ids[int(np.flatnonzero(ts.splits == "train")[0])]
    seeds[test_rows] = train_ep
    with pytest.raises(SplitLeakError, match="episode"):
        assert_no_episode_leak(TrainingSet(**_kw(ts, seed_episode_ids=seeds)))


def test_query_in_two_splits_is_a_leak() -> None:
    ts = small()
    splits = ts.splits.copy()
    first = int(np.flatnonzero(ts.splits == "train")[0])
    splits[first] = "val"  # one row of a train query labelled val
    with pytest.raises(SplitLeakError, match="query id"):
        assert_no_episode_leak(TrainingSet(**_kw(ts, splits=splits)))


# ------------------------------------------------------------------------------- k-fold
def _shared_episode_set() -> TrainingSet:
    """Queries share candidate episodes (so grouping by query alone would leak episodes)."""
    ts = make_training_set(seed=4, queries={"train": 12}, candidates=5)
    eids = ts.episode_ids.copy()
    qids = ts.query_ids
    for i in range(ts.n_rows):
        q = int(str(qids[i]).split("q")[-1])
        eids[i] = f"ep-{(q // 2) * 10 + i % 5}"  # queries 2k and 2k+1 share their episodes
    return TrainingSet(**_kw(ts, episode_ids=eids, splits=np.full(ts.n_rows, "train")))


@pytest.mark.parametrize("by", ["query_id", "episode_id", "both"])
def test_group_kfold_partitions_rows_and_is_deterministic(by: str) -> None:
    ts = _shared_episode_set()
    folds = group_kfold(ts, 3, by=by, seed=1)  # pyright: ignore[reportArgumentType]
    again = group_kfold(ts, 3, by=by, seed=1)  # pyright: ignore[reportArgumentType]
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again, strict=True))
    seen = np.concatenate([test for _, test in folds])
    assert sorted(seen.tolist()) == list(range(ts.n_rows))
    for train, test in folds:
        assert not set(train.tolist()) & set(test.tolist())
        if by in ("episode_id", "both"):
            assert not set(ts.episode_ids[train].tolist()) & set(ts.episode_ids[test].tolist())
        if by in ("query_id", "both"):
            assert not set(ts.query_ids[train].tolist()) & set(ts.query_ids[test].tolist())


def test_group_kfold_by_query_alone_leaks_shared_episodes_but_both_does_not() -> None:
    ts = _shared_episode_set()
    # by query_id, queries 2k / 2k+1 can land in different folds and share episodes ...
    with pytest.raises(SplitLeakError):
        # ... which the episode-level check inside the helper cannot see by design, so use it
        train, test = group_kfold(ts, 3, by="query_id", seed=1)[0]
        _assert_folds_disjoint(ts, train, test, "both")
    for train, test in group_kfold(ts, 3, by="both", seed=1):
        _assert_folds_disjoint(ts, train, test, "both")


def test_group_kfold_seed_and_argument_checks() -> None:
    ts = _shared_episode_set()
    a = group_kfold(ts, 3, by="query_id", seed=0)
    b = group_kfold(ts, 3, by="query_id", seed=9)
    assert any(not np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))
    with pytest.raises(ValueError, match="n_splits"):
        group_kfold(ts, 1)
    with pytest.raises(ValueError, match="group"):
        group_kfold(ts, 50, by="query_id")


def test_fold_disjointness_assertion_raises_on_overlap() -> None:
    ts = small()
    idx = np.arange(ts.n_rows)
    with pytest.raises(SplitLeakError, match="query_id"):
        _assert_folds_disjoint(ts, idx[:30], idx[20:], "query_id")


def test_group_kfold_both_keeps_queries_that_share_a_seed_episode_together() -> None:
    base = make_training_set(seed=6, queries={"train": 12}, candidates=4)
    seeds = np.asarray([f"seed-{int(q.split('q')[-1]) // 3}" for q in base.query_ids.tolist()])
    ts = TrainingSet(**_kw(base, seed_episode_ids=seeds, splits=np.full(base.n_rows, "train")))
    for train, test in group_kfold(ts, 4, by="both", seed=2):
        assert not set(seeds[train].tolist()) & set(seeds[test].tolist())
        assert not set(ts.query_ids[train].tolist()) & set(ts.query_ids[test].tolist())
