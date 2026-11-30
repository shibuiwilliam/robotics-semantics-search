"""Exact vector store and cosine scan (ADR-0002 decision 4, ADR-0010 addendum A8).

Vectors are stored AS FED, rounded to ``float16`` (so ``fetch`` returns what was fed up to the
float16 grid), next to a per-row ``float32`` inverse norm (0 for a zero vector). The scan casts
chunks to ``float32``, multiplies by the inverse norms and keeps a candidate margin around the
k-th score; the candidates are then rescored in ``float64`` so that the returned scores and the
order do not depend on BLAS summation order or on the row position of a document.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .arrays import GrowArray
from .ranking import top_k

F16Array = NDArray[np.float16]
F32Array = NDArray[np.float32]
F64Array = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
I64Array = NDArray[np.int64]
I32Array = NDArray[np.int32]

_MARGIN = 1e-5
"""Absolute float32-scan margin (cosine scale) around the k-th score before the float64 rescore."""
_DENSE_FRACTION = 0.6
"""At or above this share of passing rows a contiguous scan beats a gather (ADR-0002)."""


def unit_query(query: Sequence[float], dims: int) -> F64Array:
    """The query as a float64 unit vector; ``ValueError`` unless it has the field dimensions and
    a finite, non-zero norm."""
    q64 = np.asarray(query, dtype=np.float64)
    qn = float(np.linalg.norm(q64))
    if q64.shape != (dims,) or not np.isfinite(qn) or qn == 0.0:
        raise ValueError("query vector must have the field dimensions and a non-zero norm")
    return q64 / qn


def exact_cosines(rows: F16Array, q64: F64Array) -> F64Array:
    """float64 cosine of float16 ``(n, dims)`` rows with a unit query, clipped to ``[-1, 1]``
    (0.0 for a zero row).

    Row-wise pairwise sums (not BLAS): the value of a row never depends on its neighbours.
    """
    v = rows.astype(np.float64)
    dot = np.sum(v * q64, axis=1)
    norm = np.sqrt(np.sum(v * v, axis=1))
    safe = np.where(norm > 0.0, norm, 1.0)
    scores: F64Array = np.where(norm > 0.0, dot / safe, 0.0)
    np.clip(scores, -1.0, 1.0, out=scores)
    return scores


def inverse_norms(block: F16Array, chunk_rows: int = 32_768) -> F32Array:
    """Per-row ``1 / ||v||`` of float16 rows, computed in float64 (0.0 for zero rows)."""
    out = np.zeros(block.shape[0], dtype=np.float32)
    for a in range(0, block.shape[0], chunk_rows):
        v = block[a : a + chunk_rows].astype(np.float64)
        norm = np.sqrt(np.einsum("ij,ij->i", v, v))
        safe = np.where(norm > 0.0, norm, 1.0)
        out[a : a + chunk_rows] = np.where(norm > 0.0, 1.0 / safe, 0.0).astype(np.float32)
    return out


@dataclass(frozen=True, slots=True)
class VectorView:
    """Immutable per-snapshot view of one vector field (``n`` rows)."""

    dims: int
    data: F16Array  # shape: (n, dims), float16 as fed
    inv_norm: F32Array  # shape: (n,)
    present: BoolArray  # shape: (n,)


class VectorColumn:
    """Writer-owned growable store of one vector field."""

    def __init__(self, field: str, dims: int) -> None:
        self.field = field
        self.dims = dims
        self._data: GrowArray[np.float16] = GrowArray(np.float16, (dims,))
        self._inv: GrowArray[np.float32] = GrowArray(np.float32)
        self._present: GrowArray[np.bool_] = GrowArray(np.bool_)

    @property
    def size(self) -> int:
        return self._data.size

    def append(self, vectors: Sequence[F16Array | None]) -> None:
        """Append one row per entry (``None`` = the document has no such vector)."""
        m = len(vectors)
        block = np.zeros((m, self.dims), dtype=np.float16)
        present = np.zeros(m, dtype=np.bool_)
        for i, vec in enumerate(vectors):
            if vec is not None:
                assert vec.shape == (self.dims,)
                block[i] = vec
                present[i] = True
        self._data.extend(block)
        self._inv.extend(inverse_norms(block))
        self._present.extend(present)

    def load_with(self, n: int, fill: Callable[[F16Array, BoolArray], None]) -> None:
        """Bulk-load ``n`` persisted rows: ``fill`` writes straight into the final arrays."""
        assert self.size == 0
        data = self._data.reserve_prefix(n)
        present = self._present.reserve_prefix(n)
        fill(data, present)
        inv = self._inv.reserve_prefix(n)
        if n:
            inv[:] = inverse_norms(data)

    def view(self, n: int) -> VectorView:
        return VectorView(
            dims=self.dims,
            data=self._data.view(n),
            inv_norm=self._inv.view(n),
            present=self._present.view(n),
        )


def _scan_scores(
    view: VectorView, q32: F32Array, rows: I64Array, mask_len: int, chunk: int
) -> F32Array:
    """float32 cosine of every row in ``rows`` (ascending ordinals)."""
    m = int(rows.shape[0])
    if m >= _DENSE_FRACTION * mask_len:
        full = np.full(mask_len, -np.inf, dtype=np.float32)
        for a in range(0, mask_len, chunk):
            b = min(a + chunk, mask_len)
            blk = view.data[a:b].astype(np.float32) @ q32
            blk *= view.inv_norm[a:b]
            full[a:b] = blk
        return full[rows]
    out = np.empty(m, dtype=np.float32)
    for a in range(0, m, chunk):
        sel = rows[a : a + chunk]
        blk = view.data[sel].astype(np.float32) @ q32
        blk *= view.inv_norm[sel]
        out[a : a + chunk] = blk
    return out


def cosine_top_k(
    view: VectorView,
    query: Sequence[float],
    mask: BoolArray,
    k: int,
    ids: Sequence[str],
    *,
    chunk_rows: int,
    rank_of: Callable[[], I32Array],
    large_tie_group: int,
) -> list[tuple[int, float]]:
    """Exact top-``k`` cosine over the rows with ``mask & present`` (ties by segment id).

    ``query`` need not be normalised and must have the field's dimensions and a non-zero norm.
    """
    q64 = unit_query(query, view.dims)
    n = int(view.data.shape[0])
    rows: I64Array = np.flatnonzero(mask[:n] & view.present).astype(np.int64)
    m = int(rows.shape[0])
    if m == 0:
        return []
    s32 = _scan_scores(view, q64.astype(np.float32), rows, n, chunk_rows)
    if m > k:
        kth = float(np.partition(s32, m - k)[m - k])
        cand = rows[np.flatnonzero(s32 >= kth - _MARGIN)]
    else:
        cand = rows
    scores = np.empty(int(cand.shape[0]), dtype=np.float64)
    for a in range(0, int(cand.shape[0]), chunk_rows):
        sel = cand[a : a + chunk_rows]
        scores[a : a + chunk_rows] = exact_cosines(view.data[sel], q64)
    return top_k(cand, scores, k, ids, rank_of=rank_of, large_tie_group=large_tie_group)
