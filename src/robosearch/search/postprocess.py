"""Post-processing of a reranked candidate list (L4; CLAUDE.md 3.2 step 5, 4.6, invariant 7).

Pipeline, in this order (``postprocess``):

1. **Per-episode Temporal IoU NMS** (mandatory, always runs, even at ``mmr_lambda == 1``).
2. **MMR** diversification, only when ``mmr_lambda < 1.0``.
3. **Top-K** cut. Top-K is applied AFTER NMS (and MMR), never before: cutting first would let
   near-duplicate windows of one episode occupy the slots that NMS then frees up.

Inputs arrive best-first (the order of ``Reranker.rerank``); the position in that list is the
logged ``rank_pre_postprocess``. The returned order is the displayed order
(``Reranker.finalize``). Nothing here mutates its input.

Imports only ``robosearch.schemas``, numpy and the standard library (invariant 8: no ``ltr`` /
``api``). Deterministic: no randomness; every tie is broken by input order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import CandidatePayload

__all__ = [
    "DEFAULT_NMS_IOU_THRESHOLD",
    "CandidateSimilarityConfig",
    "IntervalKey",
    "PostprocessResult",
    "Suppression",
    "candidate_similarity",
    "matched_interval_key",
    "mmr",
    "nms_per_episode",
    "postprocess",
    "postprocess_detailed",
    "segment_interval_key",
    "temporal_iou",
]

DEFAULT_NMS_IOU_THRESHOLD: Final[float] = 0.3
"""Same-episode IoU strictly above this suppresses the lower-ranked candidate (CLAUDE.md 4.6)."""

SuppressionReason = Literal["nms_overlap", "mmr_not_selected", "top_k"]

IntervalKey = Callable[[CandidatePayload], tuple[str, float, float]]
"""``candidate -> (episode_id, start_sec, end_sec)``; intervals in seconds from episode start."""

SimFn = Callable[[CandidatePayload, CandidatePayload], float]


# --------------------------------------------------------------------------- temporal IoU


def temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Intersection-over-union of ``[a_start, a_end]`` and ``[b_start, b_end]`` (seconds).

    Symmetric, in ``[0, 1]``. Touching intervals have IoU 0 (the intersection has no length).
    Zero-length intervals are points: two identical points have IoU 1.0 (they are the same
    instant), a point against anything else has IoU 0.0. Raises ``ValueError`` for non-finite
    bounds or ``end < start``.
    """
    for lo, hi in ((a_start, a_end), (b_start, b_end)):
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"interval bounds must be finite, got [{lo}, {hi}]")
        if hi < lo:
            raise ValueError(f"interval end must not precede start, got [{lo}, {hi}]")
    inter = min(a_end, b_end) - max(a_start, b_start)
    if inter < 0.0:
        return 0.0
    union = (a_end - a_start) + (b_end - b_start) - inter
    if union <= 0.0:  # both zero-length and at the same instant (inter == 0 here)
        return 1.0
    return min(1.0, max(0.0, inter / union))


# --------------------------------------------------------------------------- NMS


def segment_interval_key(c: CandidatePayload) -> tuple[str, float, float]:
    """Default NMS key: the segment's own ``[start_sec, end_sec]`` within its episode."""
    seg = c.segment
    return seg.episode_id, seg.start_sec, seg.end_sec


def matched_interval_key(c: CandidatePayload) -> tuple[str, float, float]:
    """Alternative NMS key: the DTW match interval when ``ts_match`` exists, else the segment's.

    Useful for ``sensor_anomaly_debug`` where the displayed hit is the matched sub-interval.
    """
    seg = c.segment
    if c.ts_match is not None:
        return seg.episode_id, c.ts_match.match_start_sec, c.ts_match.match_end_sec
    return seg.episode_id, seg.start_sec, seg.end_sec


@dataclass(frozen=True, slots=True)
class Suppression:
    """Why a candidate is absent from the displayed list.

    ``by_segment_id`` / ``iou`` are set for ``nms_overlap``: the HIGHEST-RANKED kept same-episode
    candidate whose IoU with this one exceeds the threshold (the first such peer in rank order,
    which is not necessarily the one with the largest IoU), and the IoU with it; ``None``
    otherwise.
    """

    segment_id: str
    reason: SuppressionReason
    by_segment_id: str | None = None
    iou: float | None = None


def _check_unit(value: float, what: str) -> None:
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError(f"{what} must be in [0, 1], got {value}")


def _nms(
    candidates: Sequence[CandidatePayload], iou_threshold: float, key: IntervalKey
) -> tuple[list[CandidatePayload], list[Suppression]]:
    _check_unit(iou_threshold, "iou_threshold")
    kept: list[CandidatePayload] = []
    suppressed: list[Suppression] = []
    # episode -> kept (start, end, segment_id); an episode's own kept list is short (the kept
    # intervals of one episode are mutually non-overlapping), so the total cost is
    # O(n * kept_per_episode), never O(n^2) across the whole list.
    kept_by_episode: dict[str, list[tuple[float, float, str]]] = {}
    for cand in candidates:
        episode, start, end = key(cand)
        peers = kept_by_episode.setdefault(episode, [])
        hit: tuple[str, float] | None = None
        for p_start, p_end, p_id in peers:
            iou = temporal_iou(start, end, p_start, p_end)
            if iou > iou_threshold:
                hit = (p_id, iou)
                break
        if hit is None:
            peers.append((start, end, cand.segment_id))
            kept.append(cand)
        else:
            suppressed.append(Suppression(cand.segment_id, "nms_overlap", hit[0], hit[1]))
    return kept, suppressed


def nms_per_episode(
    candidates: Sequence[CandidatePayload],
    *,
    iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
    key: IntervalKey = segment_interval_key,
) -> list[CandidatePayload]:
    """Greedy per-episode Temporal IoU NMS (mandatory on every segment-level response).

    ``candidates`` must be best-first. A candidate is kept unless its interval has
    ``IoU > iou_threshold`` with an already KEPT candidate of the SAME episode (suppressed
    candidates do not suppress others). Different episodes never interact. Survivors keep their
    relative input order, the result is a new list, and the input is untouched. Idempotent.

    Apply top-K to the RESULT, never to the input.
    """
    return _nms(candidates, iou_threshold, key)[0]


# --------------------------------------------------------------------------- similarity


@dataclass(frozen=True, slots=True)
class CandidateSimilarityConfig:
    """Mixing weights of the MMR similarity (non-negative, not all zero; normalised on use).

    Parameter-proximity terms: ``w_mass`` (``min/max`` of ``object_mass_kg``), ``w_friction``
    (``min/max`` of ``surface_friction``, 1.0 when both are 0), ``w_robot`` / ``w_task`` /
    ``w_ctrl`` (1.0 on equal ``robot_model`` / ``task_type`` / ``ctrl_mode``, else 0.0).
    Cosine terms: ``w_video_wrist``, ``w_video_third`` and ``w_motion`` (canonical motion
    embedding) on the stored document vectors; each counts only when comparable on both sides
    (see :func:`candidate_similarity`).
    """

    w_mass: float = 0.10
    w_friction: float = 0.10
    w_robot: float = 0.10
    w_task: float = 0.05
    w_ctrl: float = 0.05
    w_video_wrist: float = 0.15
    w_video_third: float = 0.15
    w_motion: float = 0.30

    def __post_init__(self) -> None:
        weights = self.weights()
        if any(not (math.isfinite(w) and w >= 0.0) for w in weights):
            raise ValueError(f"similarity weights must be finite and >= 0, got {weights}")
        if sum(weights) <= 0.0:
            raise ValueError("at least one similarity weight must be > 0")

    def weights(self) -> tuple[float, ...]:
        return (
            self.w_mass,
            self.w_friction,
            self.w_robot,
            self.w_task,
            self.w_ctrl,
            self.w_video_wrist,
            self.w_video_third,
            self.w_motion,
        )


@dataclass(frozen=True, slots=True, eq=False)
class _SimFeatures:
    mass: float
    friction: float
    robot: str
    task: str
    ctrl: str
    wrist: NDArray[np.float64] | None  # unit vector, None if absent or zero-norm
    third: NDArray[np.float64] | None
    motion: NDArray[np.float64] | None


def _unit(vec: Sequence[float] | None) -> NDArray[np.float64] | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float64)  # shape: (D,)
    norm = float(np.linalg.norm(arr))
    if arr.size == 0 or not math.isfinite(norm) or norm < 1e-12:
        return None  # zero-vector cosine guard: contributes 0, never NaN
    return arr / norm


def _features(c: CandidatePayload) -> _SimFeatures:
    p = c.segment.params
    v = c.segment.vectors
    return _SimFeatures(
        mass=p.object_mass_kg,
        friction=p.surface_friction,
        robot=p.robot_model,
        task=p.task_type,
        ctrl=str(p.ctrl_mode),
        wrist=_unit(v.video_emb_wrist),
        third=_unit(v.video_emb_third_person),
        motion=_unit(v.motion_sensor_emb_canonical),
    )


def _ratio(a: float, b: float) -> float:
    hi = max(a, b)
    return 1.0 if hi <= 0.0 else max(0.0, min(a, b)) / hi


def _cos01(a: NDArray[np.float64] | None, b: NDArray[np.float64] | None) -> float | None:
    """Cosine of two unit vectors clipped to [0, 1]; ``None`` if not comparable.

    Not comparable = absent or zero-norm on either side, or different dimensions.
    """
    if a is None or b is None or a.shape != b.shape:
        return None
    return min(1.0, max(0.0, float(a @ b)))


def _similarity(a: _SimFeatures, b: _SimFeatures, cfg: CandidateSimilarityConfig) -> float:
    terms: list[tuple[float, float | None]] = [
        (cfg.w_mass, _ratio(a.mass, b.mass)),
        (cfg.w_friction, _ratio(a.friction, b.friction)),
        (cfg.w_robot, float(a.robot == b.robot)),
        (cfg.w_task, float(a.task == b.task)),
        (cfg.w_ctrl, float(a.ctrl == b.ctrl)),
        (cfg.w_video_wrist, _cos01(a.wrist, b.wrist)),
        (cfg.w_video_third, _cos01(a.third, b.third)),
        (cfg.w_motion, _cos01(a.motion, b.motion)),
    ]
    num = 0.0
    den = 0.0
    for weight, value in terms:
        if value is None:  # not comparable on both sides: excluded from numerator AND denominator
            continue
        num += weight * value
        den += weight
    if den <= 0.0:  # only possible with all-zero parameter weights and no comparable vector
        return 0.0
    return min(1.0, max(0.0, num / den))


def candidate_similarity(
    a: CandidatePayload,
    b: CandidatePayload,
    config: CandidateSimilarityConfig | None = None,
) -> float:
    """Pure symmetric similarity of two candidates in ``[0, 1]`` (default MMR ``sim``).

    A weighted mean (weights from ``config``) over the terms COMPARABLE on both sides:
    parameter proximity (mass / friction ratios, robot / task / ctrl_mode equality) is always
    comparable; a cosine term (wrist video, third-person video, canonical motion) counts only
    when both candidates have that vector with the same dimension and non-zero norm. Cosines are
    clipped to ``[0, 1]``. The denominator is the sum of the weights of the comparable terms, so
    ``candidate_similarity(x, x) == 1`` for every candidate, rendered or not, and an
    unrendered pool is not systematically favoured by MMR; a rendered vs unrendered pair
    compares on the terms they share. Never NaN; returns 0.0 in the degenerate case where no
    term with positive weight is comparable.
    """
    return _similarity(_features(a), _features(b), config or CandidateSimilarityConfig())


# --------------------------------------------------------------------------- MMR


def _normalised_relevance(raw: Sequence[float]) -> list[float]:
    """Min-max normalisation to [0, 1]; a constant (or single) list maps to all 1.0."""
    if not all(math.isfinite(s) for s in raw):
        raise ValueError("scores must be finite")
    lo, hi = min(raw), max(raw)
    if hi - lo <= 0.0:
        return [1.0] * len(raw)
    span = hi - lo
    return [(s - lo) / span for s in raw]


def mmr(
    candidates: Sequence[CandidatePayload],
    *,
    lambda_: float,
    k: int,
    sim: SimFn | None = None,
    scores: Sequence[float] | None = None,
    config: CandidateSimilarityConfig | None = None,
) -> list[CandidatePayload]:
    """Greedy Maximal Marginal Relevance selection of up to ``k`` candidates.

    Each step picks ``argmax  lambda_ * rel(d) - (1 - lambda_) * max_{d' selected} sim(d, d')``
    (the first pick has no penalty, i.e. the most relevant candidate). Ties go to the lowest
    input index, so the result is deterministic.

    * ``lambda_ == 1.0`` is the identity on order: returns ``candidates[:k]`` unchanged
      (input is trusted to be best-first; scores are not read and not re-normalised).
    * ``lambda_ < 1.0``: ``rel`` is ``scores`` (one per candidate, aligned with ``candidates``)
      min-max normalised to ``[0, 1]`` over THIS call's candidates (constant scores map to 1.0)
      so that relevance and the ``[0, 1]`` similarity are commensurable. Without ``scores`` the
      relevance is rank-based: linear from 1.0 (first) down to 0.0 (last).
    * ``sim`` defaults to :func:`candidate_similarity` with ``config``; a custom ``sim`` must
      return values in ``[0, 1]`` and is called as ``sim(candidate, already_selected)``.
    """
    _check_unit(lambda_, "lambda_")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    n = len(candidates)
    if scores is not None and len(scores) != n:
        raise ValueError(f"scores has {len(scores)} entries for {n} candidates")
    if lambda_ == 1.0:
        return list(candidates[:k])
    if n == 0 or k == 0:
        return []

    raw = list(scores) if scores is not None else [-float(i) for i in range(n)]
    rel = _normalised_relevance(raw)
    if sim is None:
        cfg = config or CandidateSimilarityConfig()
        feats = [_features(c) for c in candidates]

        def sim_idx(i: int, j: int) -> float:
            return _similarity(feats[i], feats[j], cfg)
    else:
        custom = sim

        def sim_idx(i: int, j: int) -> float:
            return custom(candidates[i], candidates[j])

    remaining = list(range(n))
    max_sim = [0.0] * n  # max similarity of each candidate to the selected set so far
    chosen: list[int] = []
    while remaining and len(chosen) < k:
        best_pos = 0
        best_val = -math.inf
        for pos, i in enumerate(remaining):
            val = lambda_ * rel[i] - (1.0 - lambda_) * max_sim[i]
            if val > best_val:  # strict: earliest input index wins ties
                best_val, best_pos = val, pos
        pick = remaining.pop(best_pos)
        chosen.append(pick)
        for i in remaining:
            s = sim_idx(i, pick)
            if s > max_sim[i]:
                max_sim[i] = s
    return [candidates[i] for i in chosen]


# --------------------------------------------------------------------------- postprocess


@dataclass(frozen=True, slots=True)
class PostprocessResult:
    """Final displayed candidates (best first) and why the others were dropped."""

    candidates: tuple[CandidatePayload, ...]
    suppressed: tuple[Suppression, ...]

    @property
    def displayed_ids(self) -> tuple[str, ...]:
        """Segment ids in displayed order: the argument of ``Reranker.finalize``."""
        return tuple(c.segment_id for c in self.candidates)


def postprocess_detailed(
    candidates: Sequence[CandidatePayload],
    *,
    nms_iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
    mmr_lambda: float = 1.0,
    k: int,
    scores: Mapping[str, float] | None = None,
    nms_key: IntervalKey = segment_interval_key,
    sim: SimFn | None = None,
    similarity_config: CandidateSimilarityConfig | None = None,
) -> PostprocessResult:
    """NMS (always) -> MMR (only if ``mmr_lambda < 1``) -> top-``k``, with a drop report.

    ``candidates`` are best-first (post-rerank). ``scores`` maps ``segment_id`` to the reranker
    score used as MMR relevance (required entries for every candidate that survives NMS when
    MMR runs; ignored otherwise); without it MMR relevance is rank-based. ``suppressed`` lists
    every input candidate absent from the output, in input order per reason group
    (NMS drops first, then MMR / top-K drops).
    """
    _check_unit(mmr_lambda, "mmr_lambda")
    _check_unit(nms_iou_threshold, "nms_iou_threshold")
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    survivors, dropped = _nms(candidates, nms_iou_threshold, nms_key)
    if mmr_lambda < 1.0:
        aligned: list[float] | None = None
        if scores is not None:
            missing = [c.segment_id for c in survivors if c.segment_id not in scores]
            if missing:
                raise ValueError(f"scores missing for candidates {missing[:5]}")
            aligned = [scores[c.segment_id] for c in survivors]
        final = mmr(
            survivors,
            lambda_=mmr_lambda,
            k=k,
            sim=sim,
            scores=aligned,
            config=similarity_config,
        )
        reason: SuppressionReason = "mmr_not_selected"
    else:
        final = survivors[:k]
        reason = "top_k"
    picked = {c.segment_id for c in final}
    dropped.extend(
        Suppression(c.segment_id, reason) for c in survivors if c.segment_id not in picked
    )
    return PostprocessResult(tuple(final), tuple(dropped))


def postprocess(
    candidates: Sequence[CandidatePayload],
    *,
    nms_iou_threshold: float = DEFAULT_NMS_IOU_THRESHOLD,
    mmr_lambda: float = 1.0,
    k: int,
    scores: Mapping[str, float] | None = None,
    nms_key: IntervalKey = segment_interval_key,
    sim: SimFn | None = None,
    similarity_config: CandidateSimilarityConfig | None = None,
) -> list[CandidatePayload]:
    """List-returning form of :func:`postprocess_detailed` (same arguments and semantics)."""
    return list(
        postprocess_detailed(
            candidates,
            nms_iou_threshold=nms_iou_threshold,
            mmr_lambda=mmr_lambda,
            k=k,
            scores=scores,
            nms_key=nms_key,
            sim=sim,
            similarity_config=similarity_config,
        ).candidates
    )
