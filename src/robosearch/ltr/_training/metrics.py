"""Pure NumPy ranking metrics (NDCG@k, MRR, Recall@k) and the RRF baseline evaluator.

Conventions (documented because they decide the numbers):

* A query is a ``(grades, scores)`` pair over its candidate pool, both in candidate order.
* **Ranking**: candidates are sorted by score descending; **ties are broken by candidate order**
  (a stable sort: the earlier candidate in the pool wins). The TrainingSet builder orders a pool by
  the logged ``rank_pre_postprocess`` then ``candidate_id``, so for the RRF baseline a tie keeps
  the logged order and for a model a tie falls back to the RRF order. NaN scores are an error.
* **NDCG@k**: ``DCG = sum_i gain(g_i) / log2(i + 2)`` over the first ``min(k, n)`` ranks, divided
  by the ideal DCG (grades sorted descending). ``gain`` is ``2^g - 1`` (``exponential``) or ``g``
  (``linear``). A query whose ideal DCG is 0 (all grades 0) carries no ranking information and is
  **skipped** (not counted as 0 and not as 1); the mean runs over the remaining queries and is
  0.0 when there are none. A single-candidate query with a positive grade scores 1.0.
* **MRR**: reciprocal rank of the first candidate with ``grade >= threshold``; queries with no such
  candidate are **skipped** (the metric is undefined for them), mean 0.0 when none is left.
* **Recall@k**: relevant (``grade >= threshold``) candidates among the top ``k`` over all relevant
  candidates **of the pool** (it is a re-ranking recall: relevant segments the recall stage never
  returned are not in the denominator); queries without a relevant candidate are skipped.

Skipping is applied identically to the model and the baseline, so their comparison is fair.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from robosearch.ltr._labels.tier1_splits import Split

if TYPE_CHECKING:
    from robosearch.ltr._training.config import TrainerConfig
    from robosearch.ltr._training.dataset import TrainingSet

__all__ = [
    "BASELINE_KINDS",
    "baseline_scores",
    "evaluate_baseline",
    "evaluate_scores",
    "format_comparison",
    "mrr",
    "ndcg_at_k",
    "ndcg_query",
    "rank_order",
    "recall_at_k",
]

Gain = Literal["exponential", "linear"]
BaselineKind = Literal["rrf_score", "rank_pre"]
BASELINE_KINDS: Final[tuple[BaselineKind, ...]] = ("rrf_score", "rank_pre")
F64 = NDArray[np.float64]


def _grades(y: ArrayLike) -> NDArray[np.int64]:
    g = np.asarray(y)
    if g.ndim != 1:
        raise ValueError("grades must be a 1-D array per query")
    return g.astype(np.int64)


def _scores(s: ArrayLike, n: int) -> F64:
    arr = np.asarray(s, dtype=np.float64)
    if arr.shape != (n,):
        raise ValueError(f"scores must have shape ({n},), got {arr.shape}")
    if np.isnan(arr).any():
        raise ValueError("scores contain NaN")
    return arr


def rank_order(scores: ArrayLike) -> NDArray[np.int64]:
    """Candidate indices best-first; ties keep candidate order (stable sort)."""
    arr = np.asarray(scores, dtype=np.float64)
    if np.isnan(arr).any():
        raise ValueError("scores contain NaN")
    return np.argsort(-arr, kind="stable").astype(np.int64)


def _gain(g: NDArray[np.int64], mode: Gain) -> F64:
    if mode == "exponential":
        return np.power(2.0, g.astype(np.float64)) - 1.0
    if mode == "linear":
        return g.astype(np.float64)
    raise ValueError(f"unknown gain {mode!r}")


def _dcg(gains: F64, k: int) -> float:
    top = gains[:k]
    return float(np.sum(top / np.log2(np.arange(2, top.size + 2))))


def ndcg_query(y: ArrayLike, scores: ArrayLike, k: int, gain: Gain = "exponential") -> float | None:
    """NDCG@k of one query, or ``None`` when its ideal DCG is 0 (all grades 0)."""
    if k < 1:
        raise ValueError("k must be >= 1")
    g = _grades(y)
    s = _scores(scores, g.size)
    gains = _gain(g, gain)
    ideal = _dcg(np.sort(gains)[::-1], k)
    if ideal <= 0.0:
        return None
    return _dcg(gains[rank_order(s)], k) / ideal


def _mean_defined(
    y_by_query: Mapping[str, ArrayLike],
    scores_by_query: Mapping[str, ArrayLike],
    one: Callable[[ArrayLike, ArrayLike], float | None],
) -> float:
    if set(y_by_query) != set(scores_by_query):
        raise ValueError("y_true_by_query and scores_by_query must have the same query ids")
    vals = [
        v for q in sorted(y_by_query) if (v := one(y_by_query[q], scores_by_query[q])) is not None
    ]
    return float(np.mean(vals)) if vals else 0.0


def ndcg_at_k(
    y_true_by_query: Mapping[str, ArrayLike],
    scores_by_query: Mapping[str, ArrayLike],
    k: int,
    gain: Gain = "exponential",
) -> float:
    """Mean NDCG@k over the queries with a positive ideal DCG (others skipped; see module doc)."""
    return _mean_defined(y_true_by_query, scores_by_query, lambda y, s: ndcg_query(y, s, k, gain))


def _reciprocal_rank(y: ArrayLike, scores: ArrayLike, threshold: int) -> float | None:
    g = _grades(y)
    s = _scores(scores, g.size)
    rel = (g >= threshold)[rank_order(s)]
    if not rel.any():
        return None
    return 1.0 / float(int(np.argmax(rel)) + 1)


def mrr(
    y_true_by_query: Mapping[str, ArrayLike],
    scores_by_query: Mapping[str, ArrayLike],
    threshold: int,
) -> float:
    """Mean reciprocal rank of the first ``grade >= threshold`` candidate (none: query skipped)."""
    return _mean_defined(
        y_true_by_query, scores_by_query, lambda y, s: _reciprocal_rank(y, s, threshold)
    )


def _recall(y: ArrayLike, scores: ArrayLike, k: int, threshold: int) -> float | None:
    if k < 1:
        raise ValueError("k must be >= 1")
    g = _grades(y)
    s = _scores(scores, g.size)
    rel = g >= threshold
    total = int(rel.sum())
    if total == 0:
        return None
    return float(rel[rank_order(s)][:k].sum()) / total


def recall_at_k(
    y_true_by_query: Mapping[str, ArrayLike],
    scores_by_query: Mapping[str, ArrayLike],
    k: int,
    threshold: int,
) -> float:
    """Mean Recall@k over the pool's relevant (``grade >= threshold``) candidates."""
    return _mean_defined(y_true_by_query, scores_by_query, lambda y, s: _recall(y, s, k, threshold))


# ------------------------------------------------------------------------------- TrainingSet
def evaluate_scores(
    ts: TrainingSet, scores: F64, split: Split, cfg: TrainerConfig
) -> dict[str, float]:
    """All reported metrics of ``scores`` (one per row of ``ts``) on one split.

    Keys: ``ndcg@k`` for k in ``cfg.eval_at``, ``mrr``, ``recall@k`` for k in ``cfg.recall_at``,
    ``n_queries``, ``n_ndcg_queries`` and ``n_relevant_queries`` (queries that were not skipped
    by NDCG / MRR+Recall). An empty split yields all zeros with ``n_queries = 0``.
    """
    if scores.shape != (ts.n_rows,):
        raise ValueError(f"scores must have shape ({ts.n_rows},), got {scores.shape}")
    y = ts.by_query(ts.y, split)
    s = ts.by_query(scores, split)
    out: dict[str, float] = {}
    for k in cfg.eval_at:
        out[f"ndcg@{k}"] = ndcg_at_k(y, s, k, cfg.ndcg_gain)
    out["mrr"] = mrr(y, s, cfg.relevance_threshold)
    for k in cfg.recall_at:
        out[f"recall@{k}"] = recall_at_k(y, s, k, cfg.relevance_threshold)
    out["n_queries"] = float(len(y))
    out["n_ndcg_queries"] = float(sum(1 for q in y if ndcg_query(y[q], s[q], 1) is not None))
    out["n_relevant_queries"] = float(
        sum(1 for q in y if bool((np.asarray(y[q]) >= cfg.relevance_threshold).any()))
    )
    return out


def baseline_scores(ts: TrainingSet, kind: BaselineKind = "rrf_score") -> F64:
    """Per-row RRF baseline scores (higher is better).

    ``rrf_score``: the logged ``rrf_rank_score`` feature column. ``rank_pre``: ``-rank_pre`` from
    the logged pre-postprocess rank (needs ``ts.rank_pre``).
    """
    if kind == "rrf_score":
        return np.array(ts.X[:, ts.feature_index("rrf_rank_score")], dtype=np.float64)
    if kind == "rank_pre":
        if ts.rank_pre is None:
            raise ValueError("baseline 'rank_pre' needs TrainingSet.rank_pre")
        return -ts.rank_pre.astype(np.float64)
    raise ValueError(f"unknown baseline {kind!r}; expected one of {BASELINE_KINDS}")


def evaluate_baseline(
    ts: TrainingSet, split: Split, cfg: TrainerConfig, kind: BaselineKind = "rrf_score"
) -> dict[str, float]:
    """Metrics of the unweighted RRF ordering on one split (same keys as ``evaluate_scores``)."""
    return evaluate_scores(ts, baseline_scores(ts, kind), split, cfg)


def format_comparison(
    model_metrics: Mapping[Split, Mapping[str, float]],
    baseline_metrics: Mapping[Split, Mapping[str, float]],
    splits: Sequence[Split] = ("train", "val", "test"),
) -> str:
    """Plain-text table ``split / metric / model / rrf / delta`` of model vs. the RRF baseline."""
    lines = [f"{'split':<6} {'metric':<12} {'model':>8} {'rrf':>8} {'delta':>8}"]
    for sp in splits:
        if sp not in model_metrics or sp not in baseline_metrics:
            continue
        m, b = model_metrics[sp], baseline_metrics[sp]
        if m.get("n_queries", 0.0) == 0.0:
            continue
        for key in m:
            if key.startswith("n_"):
                continue
            lines.append(
                f"{sp:<6} {key:<12} {m[key]:>8.4f} {b[key]:>8.4f} {m[key] - b[key]:>+8.4f}"
            )
        lines.append(f"{sp:<6} {'n_queries':<12} {int(m['n_queries']):>8d}")
    return "\n".join(lines)
