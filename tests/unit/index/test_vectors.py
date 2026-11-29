"""Growable arrays and the exact cosine scan (``_local/arrays.py``, ``_local/vectors.py``)."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.index._local.arrays import GrowArray
from robosearch.index._local.vectors import VectorColumn, cosine_top_k, inverse_norms


def test_prefix_views_survive_growth_and_are_read_only() -> None:
    arr: GrowArray[np.int64] = GrowArray(np.int64, capacity=2)
    arr.extend(np.arange(3, dtype=np.int64))
    snapshot = arr.view(3)
    arr.extend(np.arange(100, 5000, dtype=np.int64))  # reallocates
    assert snapshot.tolist() == [0, 1, 2]
    assert arr.view(3).tolist() == [0, 1, 2] and arr.size == 3 + 4900
    with pytest.raises(ValueError, match="read-only"):
        snapshot[0] = 9
    # the writer's later appends never touch a published prefix
    tail: GrowArray[np.int64] = GrowArray(np.int64, capacity=100)
    tail.extend(np.arange(10, dtype=np.int64))
    published = tail.view(10)
    tail.extend(np.arange(10, 20, dtype=np.int64))
    assert published.tolist() == list(range(10))


def _column(
    n: int, dims: int, seed: int, *, null_every: int = 0
) -> tuple[VectorColumn, NDArray[np.float64]]:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(n, dims)) * rng.uniform(0.1, 5.0, size=(n, 1))
    col = VectorColumn("text_emb", dims)
    col.append(
        [
            None if null_every and i % null_every == 0 else raw[i].astype(np.float16)
            for i in range(n)
        ]
    )
    return col, raw


def brute(
    col_raw: NDArray[np.float64], q: NDArray[np.float64], rows: list[int]
) -> dict[int, float]:
    out: dict[int, float] = {}
    qn: NDArray[np.float64] = q / float(np.linalg.norm(q))
    for i in rows:
        v: NDArray[np.float64] = col_raw[i].astype(np.float16).astype(np.float64)
        nrm = float(np.sqrt(np.sum(v * v)))
        dot = float(np.sum(v * qn))
        out[i] = 0.0 if nrm == 0.0 else dot / nrm
    return out


@pytest.mark.parametrize("fraction", [1.0, 0.8, 0.1])
def test_cosine_top_k_equals_exact_float64_ranking(fraction: float) -> None:
    n, dims = 600, 24
    col, raw = _column(n, dims, 1, null_every=7)
    ids = [f"s{i:04d}" for i in range(n)]
    rng = np.random.default_rng(2)
    mask = rng.random(n) < fraction
    view = col.view(n)
    for seed in range(5):
        q = np.random.default_rng(100 + seed).normal(size=dims)
        usable = [i for i in range(n) if mask[i] and i % 7 != 0]
        exact = brute(raw, q, usable)
        expected = sorted(exact.items(), key=lambda kv: (-kv[1], ids[kv[0]]))[:25]
        got = cosine_top_k(
            view, q.tolist(), mask, 25, ids,
            chunk_rows=128, rank_of=lambda: np.arange(n, dtype=np.int32), large_tie_group=2000,
        )  # fmt: skip
        assert [o for o, _ in got] == [o for o, _ in expected]
        assert [s for _, s in got] == pytest.approx([s for _, s in expected], abs=1e-12)


def test_null_zero_and_identical_vectors() -> None:
    col = VectorColumn("text_emb", 4)
    one = np.asarray([1, 0, 0, 0], dtype=np.float16)
    col.append(
        [
            None,
            np.zeros(4, np.float16),
            one,
            one * np.float16(7),
            np.asarray([0, 1, 0, 0], np.float16),
        ]
    )
    ids = [
        "n",
        "z",
        "c",
        "b",
        "a",
    ]  # ordinals 2 and 3 are identical directions; "b" < "c"? no: ids[3]="b"
    got = cosine_top_k(
        col.view(5), [2.0, 0.0, 0.0, 0.0], np.ones(5, np.bool_), 5, ids,
        chunk_rows=64, rank_of=lambda: np.arange(5, dtype=np.int32), large_tie_group=2000,
    )  # fmt: skip
    assert [ids[o] for o, _ in got] == [
        "b",
        "c",
        "a",
        "z",
    ]  # null row excluded, zero row scores 0.0
    assert [s for _, s in got] == pytest.approx([1.0, 1.0, 0.0, 0.0])
    assert all(np.isfinite(s) for _, s in got)


def test_bad_query_is_a_value_error() -> None:
    col, _ = _column(10, 8, 3)
    for q in ([0.0] * 8, [1.0] * 7):
        with pytest.raises(ValueError):
            cosine_top_k(
                col.view(10), q, np.ones(10, np.bool_), 3, [str(i) for i in range(10)],
                chunk_rows=64, rank_of=lambda: np.arange(10, dtype=np.int32), large_tie_group=2000,
            )  # fmt: skip


def test_inverse_norms_guard_zero_rows() -> None:
    block = np.asarray([[3, 4], [0, 0], [1e-9, 0]], dtype=np.float16)
    inv = inverse_norms(block)
    assert inv[0] == pytest.approx(0.2) and inv[1] == 0.0 and inv[2] == 0.0  # 1e-9 -> 0 in float16


def test_cosine_scores_are_clipped_to_the_unit_interval() -> None:
    """Float64 rounding gives dot / norm = 1.0000000000000002 for ~1 vector in 4 (cosine with
    itself); the contract range is [-1, 1] (and the opposite direction -1)."""
    rng = np.random.default_rng(0)
    n, dims = 200, 24
    raw = rng.normal(size=(n, dims)) * rng.uniform(0.1, 9.0, size=(n, 1))
    col = VectorColumn("text_emb", dims)
    col.append([raw[i].astype(np.float16) for i in range(n)])
    view = col.view(n)
    ids = [f"s{i:04d}" for i in range(n)]
    for sign in (1.0, -1.0):
        for i in range(n):
            q = (sign * raw[i].astype(np.float16).astype(np.float64)).tolist()
            got = cosine_top_k(
                view, q, np.ones(n, np.bool_), n, ids,
                chunk_rows=64, rank_of=lambda: np.arange(n, dtype=np.int32), large_tie_group=2000,
            )  # fmt: skip
            scores = [s for _, s in got]
            assert max(scores) <= 1.0 and min(scores) >= -1.0
            assert scores[0 if sign > 0 else -1] == pytest.approx(sign, abs=1e-12)
