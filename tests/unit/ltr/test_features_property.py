"""Hypothesis property test: any valid input yields a complete, finite, consistent vector."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from robosearch.ltr.features import compute_feature_matrix, compute_features
from robosearch.schemas import (
    PARAM_TARGET_FEATURES,
    CandidatePayload,
    QueryVectorKey,
    TsMatch,
    feature_names,
    validate_feature_dict,
)
from robosearch.schemas.raw import CANONICAL_CHANNELS, DERIVED_CHANNELS
from robosearch.search.ranker import QueryContext

from .test_features_builders import event_query, make_candidate, make_ctx, make_segment

_TOKENS = [
    "CONTACT_START",
    "CONTACT_END",
    "FORCE_SPIKE_Z",
    "TANGENTIAL_SLIP",
    "GRASP_ACQUIRED",
    "OBJECT_DROP",
]
_REAL = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
_SCORE = st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False)
_CHANNELS = list(CANONICAL_CHANNELS) + list(DERIVED_CHANNELS)
_COMPONENT_KEYS = ["task", "events", "caption", "entities", "sax_force", "sax_slip"]
_LEGS = [
    "bm25f",
    "event_phrase",
    "sax_ngram",
    "param_only",
    "ann_text:text_to_text_emb",
    "ann_text:example_text_to_text_emb",
    "ann_video_wrist:text_to_video_wrist",
    "ann_video_wrist:example_video_to_video_wrist",
    "ann_video_third:text_to_video_third",
    "ann_motion_canonical:motion_to_canonical",
    "ann_motion_robot:motion_to_robot",
]
_DIMS = {
    "text": 3,
    "wrist": 4,
    "third": 2,
    "motion": 5,
    "robot": 3,
}
_KEY_DIM = {
    QueryVectorKey.text_to_text_emb: "text",
    QueryVectorKey.example_text_to_text_emb: "text",
    QueryVectorKey.text_to_video_wrist: "wrist",
    QueryVectorKey.text_to_video_third: "third",
    QueryVectorKey.example_video_to_video_wrist: "wrist",
    QueryVectorKey.example_video_to_video_third: "third",
    QueryVectorKey.motion_to_canonical: "motion",
    QueryVectorKey.motion_to_robot: "robot",
}


def _vec(dim: int) -> st.SearchStrategy[list[float]]:
    # sprinkle exact zero vectors to exercise the norm guard
    return st.one_of(st.just([0.0] * dim), st.lists(_REAL, min_size=dim, max_size=dim))


@st.composite
def _ts(draw: st.DrawFn) -> TsMatch:
    start = draw(st.floats(min_value=0.0, max_value=50.0))
    length = draw(st.floats(min_value=0.01, max_value=20.0))
    chans = draw(st.lists(st.sampled_from(_CHANNELS), unique=True, max_size=5))
    xchans = draw(st.lists(st.sampled_from(_CHANNELS), unique=True, max_size=5))
    return TsMatch(
        distance=draw(_SCORE),
        match_start_sec=start,
        match_end_sec=start + length,
        channel_distances={c: draw(_SCORE) for c in chans},
        xcorr_peak={c: draw(st.floats(min_value=-1.0, max_value=1.0)) for c in xchans},
    )


@st.composite
def _candidate(draw: st.DrawFn, idx: int) -> CandidatePayload:
    def maybe(dim: int) -> list[float] | None:
        return draw(st.one_of(st.none(), _vec(dim)))

    params: dict[str, Any] = {
        "object_mass_kg": draw(st.floats(min_value=1e-3, max_value=50.0)),
        "surface_friction": draw(st.floats(min_value=0.0, max_value=3.0)),
        "robot_model": draw(st.sampled_from(["franka_emika_panda", "ur5e"])),
        "ctrl_mode": draw(st.sampled_from(["position", "velocity", "torque", "impedance"])),
        "task_type": draw(st.sampled_from(["pick_and_place", "stack"])),
        "task_success": False,
        "failure_mode": "slip",
        "physics_stability_score": draw(st.floats(min_value=0.0, max_value=1.0)),
    }
    seg = make_segment(
        f"S{idx}",
        text_emb=draw(_vec(_DIMS["text"])),
        wrist=maybe(_DIMS["wrist"]),
        third=maybe(_DIMS["third"]),
        motion=draw(_vec(_DIMS["motion"])),
        robot=maybe(_DIMS["robot"]),
        events=" ".join(draw(st.lists(st.sampled_from(_TOKENS), max_size=7))),
        params=params,
        stats={
            "sensor_snr_db": draw(_REAL),
            "anomaly_score": draw(_REAL),
            "torque_sat_ratio": draw(st.floats(min_value=0.0, max_value=1.0)),
            "segment_entropy": draw(st.floats(min_value=0.0, max_value=1.0)),
        },
    )
    legs = draw(st.lists(st.sampled_from(_LEGS), unique=True, max_size=6))
    ranks = {leg: draw(st.integers(1, 50)) for leg in legs}
    components = {
        leg: {
            k: draw(_SCORE) for k in draw(st.lists(st.sampled_from(_COMPONENT_KEYS), unique=True))
        }
        for leg in legs
        if draw(st.booleans())
    }
    return make_candidate(
        seg,
        components=components,
        ranks=ranks,
        rrf=draw(st.floats(min_value=0.0, max_value=1.0)),
        ts=draw(st.one_of(st.none(), _ts())),
    )


@st.composite
def _ctx(draw: st.DrawFn) -> QueryContext:
    keys = draw(st.lists(st.sampled_from(list(QueryVectorKey)), unique=True))
    vectors = {k: draw(_vec(_DIMS[_KEY_DIM[k]])) for k in keys}
    eq = None
    if draw(st.booleans()):
        eq = event_query(
            *draw(st.lists(st.sampled_from(_TOKENS), min_size=1, max_size=4)),
            max_gap=draw(st.integers(0, 3)),
            ordered=draw(st.booleans()),
        )
    targets: dict[str, float | str] = {}
    pool: dict[str, st.SearchStrategy[float | str]] = {
        "object_mass_kg": st.floats(min_value=1e-3, max_value=50.0),
        "surface_friction": st.floats(min_value=0.0, max_value=3.0),
        "robot_model": st.sampled_from(["franka_emika_panda", "ur5e"]),
        "ctrl_mode": st.sampled_from(["position", "velocity", "torque", "impedance"]),
        "task_type": st.sampled_from(["pick_and_place", "stack"]),
    }
    assert set(pool) == set(PARAM_TARGET_FEATURES)
    for key in draw(st.lists(st.sampled_from(sorted(pool)), unique=True)):
        targets[key] = draw(pool[key])
    rows = draw(st.one_of(st.none(), st.integers(1, 300)))
    return make_ctx(vectors, event_query=eq, waveform_rows=rows, targets=targets)


@given(ctx=_ctx(), cand=_candidate(0))
@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_random_valid_inputs_always_yield_valid_vectors(
    ctx: QueryContext, cand: CandidatePayload
) -> None:
    out = compute_features(ctx, cand)
    assert tuple(out) == feature_names()
    assert all(math.isfinite(v) for v in out.values())
    validate_feature_dict(out)
    assert out == compute_features(ctx, cand)  # deterministic
    for name in ("cos_text_caption", "cos_motion_canonical", "cos_motion_robot"):
        assert -1.0 <= out[name] <= 1.0
    assert 0.0 <= out["event_jaccard"] <= 1.0
    assert 0.0 <= out["event_levenshtein_norm"] <= 1.0


@given(
    ctx=_ctx(),
    cands=st.lists(st.integers(0, 3), min_size=0, max_size=3).flatmap(
        lambda ids: st.tuples(*[_candidate(i) for i in range(len(ids))])
    ),
)
@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_matrix_rows_equal_dict_values(
    ctx: QueryContext, cands: tuple[CandidatePayload, ...]
) -> None:
    names, matrix = compute_feature_matrix(ctx, list(cands))
    assert names == feature_names()
    assert matrix.shape == (len(cands), len(names))
    assert np.isfinite(matrix).all()
    for row, cand in zip(matrix, cands, strict=True):
        assert row.tolist() == list(compute_features(ctx, cand).values())
