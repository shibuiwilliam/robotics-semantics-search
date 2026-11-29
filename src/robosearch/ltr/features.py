"""LTR features: the ONE mapper from raw measurements to feature values (CLAUDE.md 4.6, inv. 6).

``compute_features(ctx, candidate)`` is pure and deterministic (no I/O, no globals, no RNG). It
returns exactly the keys of ``FEATURE_SPEC`` in canonical order; every value is a finite ``float``
and the result passes ``validate_feature_dict`` (checked before returning, so an inconsistent
vector can never reach a model or a log). Retrieval layers expose only RAW measurements
(``ScoredId.components`` via ``CandidatePayload.channel_components``, ``TsMatch``); everything
below is the mapping. There are no learned transforms: any scaling belongs to the trainer.

Exact semantics (decisions made here are marked DECISION; ADR-0010 R3 / CLAUDE.md 4.6 are the
normative sources for the rest):

Presence flags (D-004)
    ``has_video_emb`` = segment has a wrist OR third-person video vector; ``has_robot_emb``;
    ``has_dtw`` = ``ts_match is not None``; ``has_query_text`` = ``text_to_text_emb`` is a query
    vector key (the example text embedding does not count); ``has_param_targets`` = the context
    carries at least one param target; ``has_example_video`` = any ``example_video_to_video_*``
    key. When a flag is 0.0 every feature requiring that modality is exactly 0.0.

Lexical / symbolic
    ``bm25_caption`` / ``bm25_entities`` = the RAW ``caption`` / ``entities`` component of the
    ``bm25f`` leg(s); ``bm25_sax_force`` = the RAW ``sax_force`` component of the ``sax_ngram``
    leg(s). Components are SUMMED over all legs of the channel (a channel has several legs only
    for ANN channels, so in practice one leg) and ignored on other channels' legs; 0.0 when the
    leg or key is absent. Never clipped (a huge BM25 score stays as is). DECISION: ``bm25_caption``
    and ``bm25_entities`` are gated by ``has_query_text`` (FEATURE_SPEC ``requires_modality``);
    a lexical-only plan whose text embedding is absent therefore reads 0.0.
    Event features compare ``plan.event_query`` (tokens ``q``, ``max_gap``, ``ordered``) with the
    document tokens ``d = event_sequence_tokens.split()``:
      * ``event_jaccard`` = ``|set(q) & set(d)| / |set(q) | set(d)|`` (0.0 for an empty ``d``);
      * ``event_levenshtein_norm`` = unit-cost token Levenshtein distance of the WHOLE sequences
        over ``max(len(q), len(d))`` (in [0, 1]; 0 = identical, 1 = nothing in common positionally,
        empty ``d`` = 1.0);
      * ``event_order_match`` = 1.0 if ``q`` matches ``d`` under the recall semantics of ADR-0010
        A1/A2 (distinct positions; every adjacent matched pair has at most ``max_gap`` tokens
        between; positions increase in query order when ``ordered``, any permutation otherwise).
        DECISION: it honours ``EventQuery.ordered`` so the feature agrees with the recall channel.
    No event query: jaccard 0.0, order_match 0.0, levenshtein_norm 1.0.

Dense (cosines)
    Computed from the STORED document vector (cast to float32 first, exactly as fetched) and the
    logged QUERY vector (never re-encoded), as a float64 dot product over float64 norms; result
    clipped to [-1, 1] (rounding only); a zero-norm or non-finite vector gives 0.0. A query vector
    whose length differs from a PRESENT document vector raises ``ValueError``; for an absent
    document field the query vector is ignored whatever its length.
    ``cos_text_caption`` uses only ``text_to_text_emb``; ``cos_text_video_wrist/third`` use
    ``text_to_video_wrist/third`` (gated by ``has_query_text``); ``cos_video_video_wrist`` uses
    ``example_video_to_video_wrist`` vs ``video_emb_wrist``; ``cos_motion_canonical/robot`` use
    ``motion_to_canonical/robot``. A single-camera segment has ``has_video_emb`` = 1.0 and the
    other camera's cosine 0.0.

Exact time series (0.0 without a DTW result)
    ``subseq_dtw_canonical`` = ``TsMatch.distance``; ``subseq_dtw_force`` = ``channel_distances``
    and ``xcorr_peak_force`` = ``xcorr_peak`` of the ``total_normal_force_n`` channel only. When
    the query supplies no force (the channel is not measured) the DTW reranker emits the configured
    fills of ``configs/search/dtw.yaml`` (``unmeasured``): ``distance_fill`` = 4.0 (``cost_clip``,
    the worst distance, never a "perfect" 0.0) and ``xcorr_fill`` = 0.0 (no evidence); they are
    copied here unchanged. Only a ``TsMatch`` without the entry at all (the reranker does not
    produce one) would read 0.0. ``duration_ratio`` =
    ``(match_end_sec - match_start_sec) / (rows(plan.ts_query_waveform) / 50)``, 0.0 when the plan
    has no waveform.

Parameter proximity (0.0 without param targets)
    ``delta_mass_abs`` / ``delta_friction_abs`` = ``|params.object_mass_kg - target|`` /
    ``|params.surface_friction - target|`` (a difference that overflows saturates at the largest
    float); ``robot_model_exact`` / ``ctrl_mode_exact`` / ``task_type_exact`` = 1.0 on equal
    strings. DECISION: a target key that is missing gives 0.0 for its dependent features (also for
    ``delta_*``: 0.0 then means "unspecified", which only ``has_param_targets`` plus the other
    keys disambiguates).

Item quality
    Copied as stored through ``ITEM_STATIC_FEATURE_SOURCES`` (``task_success_flag`` =
    ``float(params.task_success)``); a non-finite stored value becomes 0.0, so NaN never reaches a
    model. ``sensor_snr_db`` stays as stored (it can be negative).

Cross-modality / fusion
    ``cross_modal_gap_text_video_vs_motion`` = ``abs(cos_text_video_third - cos_motion_canonical)``
    over the computed features, exactly 0.0 when ``has_video_emb`` or ``has_query_text`` is 0.0
    (DECISION: literal formula, so a wrist-only segment, whose third-person cosine defaults to
    0.0, yields ``abs(0.0 - cos_motion_canonical)``). ``rrf_rank_score`` = ``candidate.rrf_score``
    (a competition-rank based RRF; ties share the best rank, backlog B-21). ``channel_hit_count``
    = number of DISTINCT recall channels (not legs).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.ltr._features.events import levenshtein, ordered_match, unordered_match
from robosearch.schemas import (
    ITEM_STATIC_FEATURE_SOURCES,
    CandidatePayload,
    QueryVectorKey,
    RecallChannel,
    feature_names,
    parse_leg_id,
    validate_feature_dict,
)
from robosearch.search.ranker import QueryContext

__all__ = ["compute_feature_matrix", "compute_features"]

_K = QueryVectorKey
_NAMES: Final[tuple[str, ...]] = feature_names()
_EXAMPLE_VIDEO_KEYS: Final[tuple[QueryVectorKey, ...]] = (
    _K.example_video_to_video_wrist,
    _K.example_video_to_video_third,
)
_FORCE_CHANNEL: Final[str] = "total_normal_force_n"
_QUERY_WAVEFORM_HZ: Final[float] = 50.0
_FLOAT_MAX: Final[float] = sys.float_info.max


def _finite(value: float) -> float:
    """``value`` as a float, 0.0 if it is NaN or infinite (NaN must never reach a model)."""
    x = float(value)
    return x if math.isfinite(x) else 0.0


def _cosine(query: NDArray[np.float32], stored: Sequence[float], key: QueryVectorKey) -> float:
    """Cosine of the logged query vector and a STORED document vector (see module docstring)."""
    with np.errstate(over="ignore", invalid="ignore"):
        doc = np.asarray(stored, dtype=np.float32).astype(np.float64)
    q = query.astype(np.float64)
    if doc.shape != q.shape:
        raise ValueError(
            f"query vector {key.value} has {q.size} dims but the stored document vector has "
            f"{doc.size}; never truncate or re-encode (embedding-space mismatch)"
        )
    if not bool(np.isfinite(doc).all()):
        return 0.0
    denominator = float(np.linalg.norm(doc)) * float(np.linalg.norm(q))
    if denominator == 0.0 or not math.isfinite(denominator):
        return 0.0
    cosine = float(np.dot(doc, q)) / denominator
    if not math.isfinite(cosine):
        return 0.0
    return min(1.0, max(-1.0, cosine))


def _dense(ctx: QueryContext, key: QueryVectorKey, stored: Sequence[float] | None) -> float:
    """Cosine for ``key`` against a stored vector, 0.0 if either side is absent."""
    query = ctx.query_vectors.get(key)
    if query is None or stored is None:
        return 0.0
    return _cosine(query, stored, key)


def _components_by_channel(
    candidate: CandidatePayload,
) -> dict[RecallChannel, dict[str, float]]:
    """Raw score components summed over the legs of each channel."""
    out: dict[RecallChannel, dict[str, float]] = {}
    for leg, components in candidate.channel_components.items():
        channel, _ = parse_leg_id(leg)
        bucket = out.setdefault(channel, {})
        for name, value in components.items():
            bucket[name] = bucket.get(name, 0.0) + value
    return out


def _event_features(ctx: QueryContext, candidate: CandidatePayload) -> tuple[float, float, float]:
    """``(event_jaccard, event_levenshtein_norm, event_order_match)``."""
    event_query = ctx.plan.event_query
    if event_query is None:
        return 0.0, 1.0, 0.0
    query = [str(token.value) for token in event_query.tokens]
    doc = candidate.segment.event_sequence_tokens.split()
    union = len(set(query) | set(doc))
    jaccard = len(set(query) & set(doc)) / union if union else 0.0
    levenshtein_norm = levenshtein(query, doc) / max(len(query), len(doc))
    match = unordered_match if not event_query.ordered else ordered_match
    return jaccard, levenshtein_norm, 1.0 if match(query, doc, event_query.max_gap) else 0.0


def _abs_delta(document_value: float, target: float | str | None) -> float:
    if target is None or isinstance(target, str):
        return 0.0
    delta = abs(float(document_value) - float(target))
    return delta if math.isfinite(delta) else _FLOAT_MAX


def _exact(document_value: object, target: float | str | None) -> float:
    if not isinstance(target, str):
        return 0.0
    return 1.0 if str(document_value) == target else 0.0


def _static_value(candidate: CandidatePayload, dotted_path: str) -> float:
    obj: object = candidate.segment
    for part in dotted_path.split("."):
        obj = getattr(obj, part)
    return _finite(float(obj))  # type: ignore[arg-type]  # bool / FiniteFloat per the spec map


def compute_features(ctx: QueryContext, candidate: CandidatePayload) -> dict[str, float]:
    """The LTR feature vector of ``candidate`` for the query ``ctx``.

    Raises ``ValueError`` when a query vector's length differs from a present document vector's.
    """
    segment = candidate.segment
    vectors = segment.vectors
    query_vectors = ctx.query_vectors
    params = segment.params

    has_text = _K.text_to_text_emb in query_vectors
    has_example_video = any(key in query_vectors for key in _EXAMPLE_VIDEO_KEYS)
    has_params = len(ctx.param_targets) > 0
    has_video = candidate.has_video_emb
    ts = candidate.ts_match

    f: dict[str, float] = {}

    # Lexical / symbolic
    by_channel = _components_by_channel(candidate)
    bm25f = by_channel.get(RecallChannel.bm25f, {})
    sax = by_channel.get(RecallChannel.sax_ngram, {})
    f["bm25_caption"] = _finite(bm25f.get("caption", 0.0)) if has_text else 0.0
    f["bm25_entities"] = _finite(bm25f.get("entities", 0.0)) if has_text else 0.0
    f["bm25_sax_force"] = _finite(sax.get("sax_force", 0.0))
    f["event_jaccard"], f["event_levenshtein_norm"], f["event_order_match"] = _event_features(
        ctx, candidate
    )

    # Dense
    f["cos_text_caption"] = _dense(ctx, _K.text_to_text_emb, vectors.text_emb)
    f["cos_text_video_wrist"] = (
        _dense(ctx, _K.text_to_video_wrist, vectors.video_emb_wrist) if has_text else 0.0
    )
    f["cos_text_video_third"] = (
        _dense(ctx, _K.text_to_video_third, vectors.video_emb_third_person) if has_text else 0.0
    )
    f["cos_video_video_wrist"] = _dense(
        ctx, _K.example_video_to_video_wrist, vectors.video_emb_wrist
    )
    f["cos_motion_canonical"] = _dense(
        ctx, _K.motion_to_canonical, vectors.motion_sensor_emb_canonical
    )
    f["cos_motion_robot"] = _dense(ctx, _K.motion_to_robot, vectors.motion_sensor_emb_robot)

    # Exact time series
    waveform = ctx.ts_query_waveform
    f["subseq_dtw_canonical"] = _finite(ts.distance) if ts is not None else 0.0
    f["subseq_dtw_force"] = (
        _finite(ts.channel_distances.get(_FORCE_CHANNEL, 0.0)) if ts is not None else 0.0
    )
    f["xcorr_peak_force"] = (
        _finite(ts.xcorr_peak.get(_FORCE_CHANNEL, 0.0)) if ts is not None else 0.0
    )
    if ts is not None and waveform is not None:
        query_duration_sec = waveform.shape[0] / _QUERY_WAVEFORM_HZ
        f["duration_ratio"] = _finite((ts.match_end_sec - ts.match_start_sec) / query_duration_sec)
    else:
        f["duration_ratio"] = 0.0

    # Parameter proximity
    targets: Mapping[str, float | str] = ctx.param_targets if has_params else {}
    f["delta_mass_abs"] = _abs_delta(params.object_mass_kg, targets.get("object_mass_kg"))
    f["delta_friction_abs"] = _abs_delta(params.surface_friction, targets.get("surface_friction"))
    f["robot_model_exact"] = _exact(params.robot_model, targets.get("robot_model"))
    f["ctrl_mode_exact"] = _exact(params.ctrl_mode, targets.get("ctrl_mode"))
    f["task_type_exact"] = _exact(params.task_type, targets.get("task_type"))

    # Item quality (static, copied from the document)
    for name, path in ITEM_STATIC_FEATURE_SOURCES.items():
        f[name] = _static_value(candidate, path)

    # Cross-modality / fusion
    f["cross_modal_gap_text_video_vs_motion"] = (
        abs(f["cos_text_video_third"] - f["cos_motion_canonical"])
        if has_video and has_text
        else 0.0
    )
    f["rrf_rank_score"] = _finite(candidate.rrf_score)
    f["channel_hit_count"] = float(candidate.channel_hit_count)

    # Presence flags
    f["has_video_emb"] = 1.0 if has_video else 0.0
    f["has_robot_emb"] = 1.0 if candidate.has_robot_emb else 0.0
    f["has_dtw"] = 1.0 if candidate.has_dtw else 0.0
    f["has_query_text"] = 1.0 if has_text else 0.0
    f["has_param_targets"] = 1.0 if has_params else 0.0
    f["has_example_video"] = 1.0 if has_example_video else 0.0

    if len(f) != len(_NAMES):  # a computed feature that FEATURE_SPEC does not list
        raise RuntimeError(
            f"computed features differ from FEATURE_SPEC: {sorted(set(f) - set(_NAMES))}"
        )
    out = {name: f[name] for name in _NAMES}  # canonical order; KeyError if a feature is missing
    validate_feature_dict(out)
    return out


def compute_feature_matrix(
    ctx: QueryContext, candidates: Sequence[CandidatePayload]
) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    """``(feature names, float64 matrix (n_candidates, n_features))``, rows in input order."""
    matrix: NDArray[np.float64] = np.zeros((len(candidates), len(_NAMES)), dtype=np.float64)
    for i, candidate in enumerate(candidates):
        matrix[i] = list(compute_features(ctx, candidate).values())
    return _NAMES, matrix
