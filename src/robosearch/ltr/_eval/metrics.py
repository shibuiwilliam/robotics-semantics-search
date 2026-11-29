"""Pure ranking metrics of the G3 harness, exactly as ADR-0009 D2 / D3 define them.

Differences from the trainer's monitor (``ltr/_training/metrics.py``, which stays untouched):

* **DCG** is the same number: ``sum_{i=1..min(k,|L|)} (2^g_i - 1) / log2(i + 1)``, rank 1-based.
* **Ideal list.** The trainer's ideal sorts the pool's grades; the harness' ideal is the **feasible
  oracle list**: the pool ordered by (grade descending, RRF position ascending), then the SAME NMS
  as production (no MMR), top ``k``. Near-duplicates that NMS would suppress therefore cannot
  inflate the ideal. A value above 1 (greedy NMS is not optimal) is clipped to 1 and counted.
* **Relevance** for MRR / Recall is ``grade >= 3`` (the trainer's monitor uses 2).
* **Recall@50** is episode level and end to end (``min(50, |R_q|)`` denominator), not the trainer's
  pool-relative recall.
* **Skipping** depends only on the POOL (no gain in the ideal / no relevant item in the pool), so
  every ranker skips the same queries; nothing is ever skipped because of what a ranker returned.

Nothing here imports the search stack: the production NMS / MMR enter through the ``Display``
callable (``(order, scores, mmr, k) -> displayed ids``), which the runner builds from
``search.postprocess`` and the tests replace with small fakes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

__all__ = [
    "Display",
    "NdcgResult",
    "TieredQuery",
    "dcg",
    "episode_of",
    "episode_recall",
    "feasible_ideal_grades",
    "feasible_ideal_ids",
    "macro_mean",
    "ndcg_from_lists",
    "pool_has_relevant",
    "reciprocal_rank",
    "rrf_positions",
    "stable_order",
]

Display = Callable[[Sequence[str], "Mapping[str, float] | None", bool, int], tuple[str, ...]]
"""``(ids in display order, scores for MMR or None, apply MMR, k) -> displayed ids``."""

_ULID_LEN: Final[int] = 26


def episode_of(segment_id: str) -> str:
    """Episode id of ``<episode ULID>:<type>:<nnn>`` (the segmenter's id format)."""
    head, sep, _ = segment_id.partition(":")
    if not sep or len(head) != _ULID_LEN:
        raise ValueError(f"not a segment id '<episode ULID>:<type>:<index>': {segment_id!r}")
    return head


def dcg(grades: Sequence[int], k: int) -> float:
    """``sum_{i=1..min(k,len)} (2^g_i - 1) / log2(i + 1)`` (exponential gain; ``fsum``: exact)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    return math.fsum(((1 << g) - 1) / math.log2(i + 1) for i, g in enumerate(grades[:k], start=1))


@dataclass(frozen=True, slots=True)
class NdcgResult:
    """NDCG@k of one query: ``value`` is ``None`` when the ideal DCG is 0 (query skipped)."""

    value: float | None
    dcg: float
    idcg: float
    clipped: bool


def ndcg_from_lists(
    displayed_grades: Sequence[int], ideal_grades: Sequence[int], k: int, clip_tolerance: float
) -> NdcgResult:
    """``DCG@k(displayed) / IDCG@k(ideal)``; ``None`` when ``IDCG = 0``; clipped to 1 above
    ``1 + clip_tolerance`` (``clipped`` is then True; float noise below the tolerance is silent)."""
    idcg = dcg(ideal_grades, k)
    got = dcg(displayed_grades, k)
    if idcg <= 0.0:
        return NdcgResult(None, got, idcg, False)
    value = got / idcg
    if value > 1.0 + clip_tolerance:
        return NdcgResult(1.0, got, idcg, True)
    return NdcgResult(min(1.0, value), got, idcg, False)


def reciprocal_rank(displayed_grades: Sequence[int], threshold: int) -> float:
    """``1 / rank`` of the first item with ``grade >= threshold`` (0.0 when there is none)."""
    for rank, g in enumerate(displayed_grades, start=1):
        if g >= threshold:
            return 1.0 / rank
    return 0.0


def pool_has_relevant(pool_grades: Sequence[int], threshold: int) -> bool:
    """Whether the POOL has a relevant item: the (ranker independent) MRR skip rule."""
    return any(g >= threshold for g in pool_grades)


def rrf_positions(pool_ids: Sequence[str]) -> dict[str, int]:
    """1-based RRF position of each id (``pool_ids`` is in RRF order)."""
    return {sid: pos for pos, sid in enumerate(pool_ids, start=1)}


def stable_order(
    ids: Sequence[str], scores: Mapping[str, float], rrf_pos: Mapping[str, int]
) -> list[str]:
    """Best first: score descending (float64), ties by RRF position, then ``segment_id`` (D1.5)."""
    return sorted(ids, key=lambda i: (-float(scores[i]), rrf_pos[i], i))


def feasible_ideal_ids(
    pool_ids: Sequence[str],
    grade_of: Mapping[str, int],
    rrf_pos: Mapping[str, int],
    display: Display,
    k: int,
) -> tuple[str, ...]:
    """The feasible oracle list itself: pool by (grade desc, RRF position), NMS only, top ``k``."""
    order = sorted(pool_ids, key=lambda i: (-grade_of.get(i, 0), rrf_pos[i], i))
    return display(order, None, False, k)


def feasible_ideal_grades(
    pool_ids: Sequence[str],
    grade_of: Mapping[str, int],
    rrf_pos: Mapping[str, int],
    display: Display,
    k: int,
) -> list[int]:
    """Grades of the feasible oracle list: pool by (grade desc, RRF position), NMS, top ``k``."""
    shown = feasible_ideal_ids(pool_ids, grade_of, rrf_pos, display, k)
    return [grade_of.get(i, 0) for i in shown]


def episode_recall(
    displayed_ids: Sequence[str],
    grade_of: Mapping[str, int],
    relevant_episodes: frozenset[str],
    threshold: int,
    k: int,
    cap: int,
) -> float | None:
    """Episode-level end-to-end Recall@k with a capped denominator (ADR D3).

    ``relevant_episodes`` = ``R_q``: held-out, non-seed episodes that contain a segment with
    ``grade >= threshold`` (known exactly from the qrels, independent of the pool). ``None`` when
    ``R_q`` is empty. The numerator counts the episodes of ``R_q`` with a relevant segment among
    ``displayed_ids[:k]``; the denominator is ``min(cap, |R_q|)``.
    """
    if not relevant_episodes:
        return None
    hit = {
        episode_of(sid)
        for sid in displayed_ids[:k]
        if grade_of.get(sid, 0) >= threshold and episode_of(sid) in relevant_episodes
    }
    return len(hit) / min(cap, len(relevant_episodes))


def macro_mean(
    values: Mapping[str, float | None], ids: Sequence[str] | None = None
) -> float | None:
    """Mean over the queries with a defined value (``None`` entries skipped); ``None`` if no query
    is defined. Summation is ``fsum`` over ids in sorted order (bit-stable)."""
    keys = sorted(values) if ids is None else sorted(ids)
    defined = [v for k in keys if (v := values.get(k)) is not None]
    if not defined:
        return None
    return math.fsum(defined) / len(defined)


@dataclass(frozen=True, slots=True)
class TieredQuery:
    """Identity of one evaluated query (the unit of pairing)."""

    tier: int  # 1 or 2
    query_id: str
    profile: str
    cluster: str
    kind: str | None = None
    lang: str | None = None
