"""Deterministic top-k: ``(score descending, segment_id ascending)`` (ADR-0010 contract)."""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

I64Array = NDArray[np.int64]
F64Array = NDArray[np.float64]
I32Array = NDArray[np.int32]


def top_k(
    ordinals: I64Array,
    scores: F64Array,
    k: int,
    ids: Sequence[str],
    *,
    rank_of: Callable[[], I32Array],
    large_tie_group: int = 2_000,
) -> list[tuple[int, float]]:
    """The best ``k`` of ``ordinals`` as ``(ordinal, score)`` sorted by (-score, segment_id).

    ``ids[o]`` is the segment id of ordinal ``o``. Ties at the k-th score are resolved by id, so
    the result is the exact prefix of the full ranking whatever the candidate order. ``rank_of``
    lazily supplies an int32 array giving each ordinal's position in ascending id order; it is
    only called when the tie group straddling the cut is larger than ``large_tie_group``.
    """
    n = int(ordinals.shape[0])
    if n == 0 or k <= 0:
        return []
    if n > k:
        kth = float(np.partition(scores, n - k)[n - k])
        above = np.flatnonzero(scores > kth)
        tied = np.flatnonzero(scores == kth)
        need = k - int(above.shape[0])
        if int(tied.shape[0]) > need:
            if int(tied.shape[0]) > large_tie_group:
                rank = rank_of()
                tied_ranks = rank[ordinals[tied]]
                chosen = tied[np.argpartition(tied_ranks, need - 1)[:need]]
            else:
                tied_ords: list[int] = ordinals[tied].tolist()
                best = heapq.nsmallest(need, range(len(tied_ords)), key=lambda j: ids[tied_ords[j]])
                chosen = tied[np.asarray(best, dtype=np.int64)]
        else:
            chosen = tied
        picked = np.concatenate([above, chosen]).astype(np.int64)
    else:
        picked = np.arange(n, dtype=np.int64)
    ords: list[int] = ordinals[picked].tolist()
    vals: list[float] = scores[picked].tolist()
    pairs = sorted(zip(ords, vals, strict=True), key=lambda p: (-p[1], ids[p[0]]))
    return pairs
