"""The random null family R (ADR-0019 D-3): a ranker that orders by a hash of the pair.

The score of ``(query_id, segment_id)`` under member ``k`` is the first 8 bytes, big endian, of
``sha256(f"{30000 + k}|{query_id}|{segment_id}")`` read as an unsigned integer. The ADR gives no
scaling; this module returns the exact integer (:func:`random_score_u64`) and the float
``u / 2**64`` in ``[0, 1]`` (:func:`random_score`), which preserves the order of the integers up
to the 2**-53 resolution of a float64 (ties are then broken as every ranker's ties are, by the
harness). The functions take the SEED (``random_seed_base + k``), not ``k``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["random_score", "random_score_u64", "random_scores"]


def random_score_u64(seed: int, query_id: str, segment_id: str) -> int:
    """The unsigned 64-bit integer of the pair under ``seed``."""
    digest = hashlib.sha256(f"{seed}|{query_id}|{segment_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def random_score(seed: int, query_id: str, segment_id: str) -> float:
    """``random_score_u64 / 2**64`` (correctly rounded), higher = better."""
    return random_score_u64(seed, query_id, segment_id) / 2**64


def random_scores(seed: int, pairs: Sequence[tuple[str, str]]) -> NDArray[np.float64]:
    """:func:`random_score` of every ``(query_id, segment_id)`` pair; shape ``(len(pairs),)``."""
    return np.array([random_score(seed, q, s) for q, s in pairs], dtype=np.float64)
