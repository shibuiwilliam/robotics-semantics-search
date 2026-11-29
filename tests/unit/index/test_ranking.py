"""Deterministic top-k with (score desc, segment_id asc) ties (``_local/ranking.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.index._local.ranking import top_k


def reference(
    ids: list[str], ords: np.ndarray, scores: np.ndarray, k: int
) -> list[tuple[int, float]]:  # type: ignore[type-arg]
    pairs = [(int(o), float(s)) for o, s in zip(ords, scores, strict=True)]
    pairs.sort(key=lambda p: (-p[1], ids[p[0]]))
    return pairs[:k]


@pytest.mark.parametrize("large", [1, 2_000])
def test_matches_full_sort_with_many_ties(large: int) -> None:
    rng = np.random.default_rng(0)
    n = 500
    ids = [f"seg-{int(i):05d}" for i in rng.permutation(n)]  # id order unrelated to ordinal
    order = sorted(range(n), key=ids.__getitem__)
    rank = np.empty(n, dtype=np.int32)
    rank[np.asarray(order)] = np.arange(n, dtype=np.int32)
    for _ in range(30):
        scores = rng.integers(0, 4, size=n).astype(np.float64)  # 4 distinct values: huge ties
        sel = np.sort(rng.choice(n, size=int(rng.integers(1, n)), replace=False)).astype(np.int64)
        for k in (1, 3, 40, 400, 1000):
            got = top_k(sel, scores[sel], k, ids, rank_of=lambda: rank, large_tie_group=large)
            assert got == reference(ids, sel, scores[sel], k)


def test_empty_and_k_larger_than_candidates() -> None:
    ids = ["b", "a", "c"]
    empty = np.zeros(0, dtype=np.int64)
    assert top_k(empty, np.zeros(0), 5, ids, rank_of=lambda: np.zeros(0, np.int32)) == []
    ords = np.asarray([0, 1, 2], dtype=np.int64)
    got = top_k(ords, np.asarray([1.0, 1.0, 2.0]), 10, ids, rank_of=lambda: np.zeros(3, np.int32))
    assert got == [(2, 2.0), (1, 1.0), (0, 1.0)]  # ties: "a" before "b"


def test_rank_is_only_computed_for_a_large_straddling_tie_group() -> None:
    ids = [f"s{i:03d}" for i in range(50)]
    ords = np.arange(50, dtype=np.int64)
    calls: list[int] = []

    def rank_of() -> np.ndarray:  # type: ignore[type-arg]
        calls.append(1)
        return np.arange(50, dtype=np.int32)

    top_k(ords, np.ones(50), 5, ids, rank_of=rank_of, large_tie_group=100)
    assert calls == []
    top_k(ords, np.ones(50), 5, ids, rank_of=rank_of, large_tie_group=10)
    assert calls == [1]
