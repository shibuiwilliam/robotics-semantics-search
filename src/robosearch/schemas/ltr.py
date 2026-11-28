"""LTR contracts: ranking profiles, `FEATURE_SPEC` (single source of truth), feature vectors.

CLAUDE.md section 4.6 / invariant 6: every feature computed by `ltr/features.py` is listed in
`FEATURE_SPEC`; missing modalities yield finite defaults (0.0) plus presence flags so NaN never
reaches a model (PLAN D-004). Document-side flags: `has_video_emb` (OR of wrist/third-person),
`has_robot_emb`, `has_dtw`. Query-side flags: `has_query_text`, `has_param_targets`,
`has_example_video`. When a flag is 0.0, every feature whose `requires_modality` contains the
matching `Modality` is exactly 0.0 (a feature may depend on several modalities).

`duration_ratio` uses `plan.ts_query_waveform` as the single source of the query duration
(`rows / 50` s, 50 Hz rows).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator, Mapping
from enum import StrEnum
from typing import Annotated, Any, Final

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    PlainSerializer,
    StrictFloat,
)

from .episode import NonEmptyStr


class RankingProfile(StrEnum):
    scene_discovery = "scene_discovery"
    sensor_anomaly_debug = "sensor_anomaly_debug"
    training_data_mining = "training_data_mining"
    sim_config_match = "sim_config_match"


class FeatureGroup(StrEnum):
    lexical_symbolic = "lexical_symbolic"
    dense = "dense"
    exact_ts = "exact_ts"
    parameter_proximity = "parameter_proximity"
    item_quality = "item_quality"
    cross_modality = "cross_modality"
    presence = "presence"


class Modality(StrEnum):
    """Optional input a feature depends on; maps 1:1 to a presence flag (`PRESENCE_FLAG_OF`)."""

    video_emb = "video_emb"
    robot_emb = "robot_emb"
    dtw = "dtw"
    query_text = "query_text"
    param_targets = "param_targets"
    example_video = "example_video"


class FeatureDef(BaseModel):
    """One feature. ``requires_modality`` lists every Modality whose absence forces 0.0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: NonEmptyStr
    group: FeatureGroup
    description: NonEmptyStr
    requires_modality: tuple[Modality, ...] = ()


def _f(name: str, group: FeatureGroup, description: str, *requires: Modality) -> FeatureDef:
    return FeatureDef(name=name, group=group, description=description, requires_modality=requires)


_G = FeatureGroup
_V, _R, _D = Modality.video_emb, Modality.robot_emb, Modality.dtw
_T, _P, _E = Modality.query_text, Modality.param_targets, Modality.example_video

FEATURE_SPEC: Final[tuple[FeatureDef, ...]] = (
    # Lexical / symbolic
    _f("bm25_caption", _G.lexical_symbolic, "BM25F score over the caption fields", _T),
    _f("bm25_entities", _G.lexical_symbolic, "BM25F score over mjcf_entities", _T),
    _f("bm25_sax_force", _G.lexical_symbolic, "SAX 3-gram BM25 over sax_tokens_force"),
    _f("event_jaccard", _G.lexical_symbolic, "Jaccard of query vs. segment event token sets"),
    _f(
        "event_levenshtein_norm", _G.lexical_symbolic, "Normalized edit distance of event sequences"
    ),
    _f("event_order_match", _G.lexical_symbolic, "1.0 if the query events occur in order (slop)"),
    # Dense
    _f("cos_text_caption", _G.dense, "cos(query text emb, segment text_emb)", _T),
    _f("cos_text_video_wrist", _G.dense, "cos(query text, video_emb_wrist)", _V, _T),
    _f("cos_text_video_third", _G.dense, "cos(query text, video_emb_third_person)", _V, _T),
    _f("cos_video_video_wrist", _G.dense, "cos(example video emb, video_emb_wrist)", _V, _E),
    _f("cos_motion_canonical", _G.dense, "cos(query motion emb, motion_sensor_emb_canonical)"),
    _f("cos_motion_robot", _G.dense, "cos(query motion emb, motion_sensor_emb_robot)", _R),
    # Exact time series
    _f("subseq_dtw_canonical", _G.exact_ts, "Subsequence DTW on canonical_50hz", _D),
    _f("subseq_dtw_force", _G.exact_ts, "Subsequence DTW on the force channels", _D),
    _f("xcorr_peak_force", _G.exact_ts, "Peak normalized cross-correlation of force", _D),
    _f(
        "duration_ratio",
        _G.exact_ts,
        "Matched duration / query duration (query duration = rows of plan.ts_query_waveform / 50)",
        _D,
    ),
    # Parameter proximity
    _f("delta_mass_abs", _G.parameter_proximity, "|object_mass_kg - query mass|", _P),
    _f("delta_friction_abs", _G.parameter_proximity, "|surface_friction - query friction|", _P),
    _f("robot_model_exact", _G.parameter_proximity, "1.0 if robot_model equals the query's", _P),
    _f("ctrl_mode_exact", _G.parameter_proximity, "1.0 if ctrl_mode equals the query's", _P),
    _f("task_type_exact", _G.parameter_proximity, "1.0 if task_type equals the query's", _P),
    # Item quality
    _f("task_success_flag", _G.item_quality, "1.0 if the episode succeeded"),
    _f("physics_stability_score", _G.item_quality, "Episode physics stability in [0, 1]"),
    _f("sensor_snr_db", _G.item_quality, "Segment sensor SNR in dB"),
    _f("anomaly_score", _G.item_quality, "Segment anomaly score"),
    _f("torque_sat_ratio", _G.item_quality, "Fraction of the segment at torque saturation"),
    _f("segment_entropy", _G.item_quality, "Signal entropy of the segment"),
    # Cross-modality / fusion
    _f(
        "cross_modal_gap_text_video_vs_motion",
        _G.cross_modality,
        "abs(cos_text_video_third - cos_motion_canonical); 0.0 when has_video_emb is 0 "
        "(feature code special-cases it)",
        _V,
        _T,
    ),
    _f("rrf_rank_score", _G.cross_modality, "Reciprocal-rank-fusion score from coarse recall"),
    _f(
        "channel_hit_count",
        _G.cross_modality,
        "Number of DISTINCT recall channels that returned the doc (legs of one channel count once)",
    ),
    # Presence flags (missing-modality handling, D-004): document side, then query side
    _f("has_video_emb", _G.presence, "1.0 if the segment has a wrist OR third-person video emb"),
    _f("has_robot_emb", _G.presence, "1.0 if the segment has a robot-specific motion embedding"),
    _f("has_dtw", _G.presence, "1.0 if a DTW result was computed for the candidate"),
    _f("has_query_text", _G.presence, "1.0 if the query has text"),
    _f("has_param_targets", _G.presence, "1.0 if the query carries parameter targets"),
    _f("has_example_video", _G.presence, "1.0 if the query has an example video embedding"),
)

ITEM_STATIC_FEATURE_SOURCES: Final[dict[str, str]] = {
    "task_success_flag": "params.task_success",
    "physics_stability_score": "params.physics_stability_score",
    "sensor_snr_db": "sensor_stats.sensor_snr_db",
    "anomaly_score": "sensor_stats.anomaly_score",
    "torque_sat_ratio": "sensor_stats.torque_sat_ratio",
    "segment_entropy": "sensor_stats.segment_entropy",
}
"""Item-static features and the dotted `SegmentDocument` field each is read from.

These need no episode join at serving time. `task_success_flag` is `float(params.task_success)`;
the others are copied as-is. Parameter-proximity features are query-relative and live elsewhere.
"""

PARAM_TARGET_FEATURES: Final[dict[str, str]] = {
    "object_mass_kg": "params.object_mass_kg",
    "surface_friction": "params.surface_friction",
    "robot_model": "params.robot_model",
    "ctrl_mode": "params.ctrl_mode",
    "task_type": "params.task_type",
}
"""Vocabulary of `QueryLogRecord.param_targets`: target key -> `FILTERABLE_FIELDS` path whose
kind (numeric / string / enum) types the value."""

PRESENCE_FLAG_OF: Final[dict[Modality, str]] = {
    Modality.video_emb: "has_video_emb",
    Modality.robot_emb: "has_robot_emb",
    Modality.dtw: "has_dtw",
    Modality.query_text: "has_query_text",
    Modality.param_targets: "has_param_targets",
    Modality.example_video: "has_example_video",
}
"""Presence flag feature of each Modality. ``has_video_emb`` is the OR of the wrist and
third-person embeddings."""

_NAMES: Final[tuple[str, ...]] = tuple(f.name for f in FEATURE_SPEC)
if len(set(_NAMES)) != len(_NAMES):  # pragma: no cover - import-time guard
    raise RuntimeError("FEATURE_SPEC contains duplicate feature names")
if set(PRESENCE_FLAG_OF.values()) - set(_NAMES):  # pragma: no cover - import-time guard
    raise RuntimeError("PRESENCE_FLAG_OF references a feature missing from FEATURE_SPEC")


def feature_names() -> tuple[str, ...]:
    """Feature names in canonical order."""
    return _NAMES


def feature_spec_hash() -> str:
    """Stable sha256 hex over the whole feature contract.

    Covers, in order: ``name|group|requires_modality`` of every feature, then
    ``PRESENCE_FLAG_OF`` and ``ITEM_STATIC_FEATURE_SOURCES``. Stored in `IndexManifest`; changes
    whenever any of them changes.
    """
    lines = [
        "|".join((f.name, f.group.value, ",".join(m.value for m in f.requires_modality)))
        for f in FEATURE_SPEC
    ]
    lines += [f"flag|{m.value}|{flag}" for m, flag in PRESENCE_FLAG_OF.items()]
    lines += [f"static|{name}|{src}" for name, src in ITEM_STATIC_FEATURE_SOURCES.items()]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _is_binary_feature(name: str) -> bool:
    return name.startswith("has_") or name.endswith(("_exact", "_flag"))


def validate_feature_dict(features: Mapping[str, float]) -> None:
    """Raise ``ValueError`` unless ``features`` is a complete, finite, consistent vector.

    Checks: keys equal FEATURE_SPEC exactly; all values finite; presence flags and every
    ``*_exact`` / ``*_flag`` feature are exactly 0.0 or 1.0; and when a presence flag is 0.0,
    every feature requiring that modality is exactly 0.0 (D-004: missing modality => default 0.0).
    ``has_video_emb`` is the OR of the wrist/third-person embeddings, so a single-camera segment
    legitimately has the flag at 1.0 and the other camera's cosine at 0.0. A flag of 1.0 never
    forces anything.
    """
    keys = set(features)
    expected = set(_NAMES)
    unknown = sorted(keys - expected)
    missing = sorted(expected - keys)
    if unknown:
        raise ValueError(f"unknown feature keys: {unknown}")
    if missing:
        raise ValueError(f"missing feature keys: {missing}")
    bad = sorted(k for k, v in features.items() if not math.isfinite(v))
    if bad:
        raise ValueError(f"non-finite feature values (NaN/inf are forbidden): {bad}")
    non_binary = sorted(
        k for k in _NAMES if _is_binary_feature(k) and features[k] not in (0.0, 1.0)
    )
    if non_binary:
        raise ValueError(f"binary features must be exactly 0.0 or 1.0: {non_binary}")
    for modality, flag in PRESENCE_FLAG_OF.items():
        if features[flag] == 0.0:
            leaked = sorted(
                f.name
                for f in FEATURE_SPEC
                if modality in f.requires_modality and features[f.name] != 0.0
            )
            if leaked:
                raise ValueError(f"{flag}=0.0 but features requiring it are non-zero: {leaked}")


class FrozenFeatures(Mapping[str, float]):
    """Immutable ``str -> float`` mapping that pickles, copies and deep-copies correctly.

    Used for ``LTRFeatureVector.features`` / ``FeatureLog.features`` (via ``FeatureMap``);
    serialized as a plain JSON object. Not hashable.
    """

    __slots__ = ("_data",)
    _data: dict[str, float]

    def __init__(self, data: Mapping[str, float] | None = None) -> None:
        object.__setattr__(self, "_data", dict(data or {}))

    def __getitem__(self, key: str) -> float:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FrozenFeatures is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError("FrozenFeatures is immutable")

    def __reduce__(self) -> tuple[Any, ...]:
        return (FrozenFeatures, (dict(self._data),))

    def __repr__(self) -> str:
        return f"FrozenFeatures({self._data!r})"


def freeze_features(v: Mapping[str, float]) -> FrozenFeatures:
    """Validate against FEATURE_SPEC (`validate_feature_dict`) and return a `FrozenFeatures`."""
    validate_feature_dict(v)
    return FrozenFeatures(v)


def _dump_features(v: Mapping[str, float]) -> dict[str, float]:
    return dict(v)


FeatureMap = Annotated[
    Mapping[str, StrictFloat],
    AfterValidator(freeze_features),
    PlainSerializer(_dump_features, return_type=dict[str, float]),
]
"""Field type for feature vectors: strict-float values (str/bool rejected, ints accepted),
validated by `validate_feature_dict`, stored as `FrozenFeatures`, dumped as a plain dict."""


class LTRFeatureVector(BaseModel):
    """Features of one (query, candidate) pair: all of `FEATURE_SPEC`, finite, consistent.

    ``features`` is a read-only `FrozenFeatures` after validation (plain JSON object on dump).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile: RankingProfile
    query_id: NonEmptyStr
    candidate_id: NonEmptyStr
    features: FeatureMap
