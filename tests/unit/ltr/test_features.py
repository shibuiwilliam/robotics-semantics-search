"""Unit tests for `ltr/features.py` (P3-02): hand-computed values, gating, guards, event rules."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping

import numpy as np
import pytest

from robosearch.ltr.features import compute_feature_matrix, compute_features
from robosearch.schemas import (
    FEATURE_SPEC,
    CandidatePayload,
    QueryVectorKey,
    feature_names,
    validate_feature_dict,
)
from robosearch.search.ranker import QueryContext

from .test_features_builders import (
    K,
    event_query,
    make_candidate,
    make_ctx,
    make_segment,
    ts_match,
)

PINNED_NAMES = [
    "bm25_caption",
    "bm25_entities",
    "bm25_sax_force",
    "event_jaccard",
    "event_levenshtein_norm",
    "event_order_match",
    "cos_text_caption",
    "cos_text_video_wrist",
    "cos_text_video_third",
    "cos_video_video_wrist",
    "cos_motion_canonical",
    "cos_motion_robot",
    "subseq_dtw_canonical",
    "subseq_dtw_force",
    "xcorr_peak_force",
    "duration_ratio",
    "delta_mass_abs",
    "delta_friction_abs",
    "robot_model_exact",
    "ctrl_mode_exact",
    "task_type_exact",
    "task_success_flag",
    "physics_stability_score",
    "sensor_snr_db",
    "anomaly_score",
    "torque_sat_ratio",
    "segment_entropy",
    "cross_modal_gap_text_video_vs_motion",
    "rrf_rank_score",
    "channel_hit_count",
    "has_video_emb",
    "has_robot_emb",
    "has_dtw",
    "has_query_text",
    "has_param_targets",
    "has_example_video",
]


def _check(actual: Mapping[str, float], expected: Mapping[str, float]) -> None:
    assert list(actual) == list(PINNED_NAMES)
    for name in PINNED_NAMES:
        assert actual[name] == pytest.approx(expected[name], abs=1e-12), name


# --------------------------------------------------------------------------------- fixtures
def fixture_a() -> tuple[QueryContext, CandidatePayload]:
    """Fully populated candidate: every modality present, every query-side input present."""
    seg = make_segment(
        "A",
        text_emb=[3, 4, 0],
        wrist=[1, 1, 0],
        third=[0, 3, 4],
        motion=[1, 2, 2],
        robot=[1, 0],
        events="CONTACT_START FORCE_SPIKE_Z TANGENTIAL_SLIP",
    )
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0],
            K.example_text_to_text_emb: [0, 1, 0],  # must NOT feed cos_text_caption
            K.text_to_video_wrist: [1, 0, 0],
            K.text_to_video_third: [0, 0, 1],
            K.example_video_to_video_wrist: [0, 3, 4],
            K.motion_to_canonical: [2, 1, 2],
            K.motion_to_robot: [-1, 0],
        },
        event_query=event_query("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", max_gap=2),
        waveform_rows=40,  # 0.8 s
        targets={
            "object_mass_kg": 0.5,
            "surface_friction": 0.6,
            "robot_model": "franka_emika_panda",
            "ctrl_mode": "torque",
            "task_type": "pick_and_place",
        },
    )
    cand = make_candidate(
        seg,
        components={
            "bm25f": {"task": 1.0, "events": 2.0, "caption": 3.5, "entities": 1.25},
            "sax_ngram": {"sax_force": 4.5, "sax_slip": 2.0},
        },
        ranks={
            "ann_text:text_to_text_emb": 3,
            "ann_text:example_text_to_text_emb": 7,
            "ann_video_third:text_to_video_third": 2,
        },
        rrf=0.04,
        ts=ts_match(1.5, 1.2, 2.2, force_distance=0.75, force_xcorr=0.9),
    )
    return ctx, cand


EXPECTED_A: dict[str, float] = {
    "bm25_caption": 3.5,
    "bm25_entities": 1.25,
    "bm25_sax_force": 4.5,
    "event_jaccard": 2 / 3,
    "event_levenshtein_norm": 1 / 3,
    "event_order_match": 1.0,
    "cos_text_caption": 0.6,
    "cos_text_video_wrist": 1 / math.sqrt(2),
    "cos_text_video_third": 0.8,
    "cos_video_video_wrist": 3 / (5 * math.sqrt(2)),
    "cos_motion_canonical": 8 / 9,
    "cos_motion_robot": -1.0,
    "subseq_dtw_canonical": 1.5,
    "subseq_dtw_force": 0.75,
    "xcorr_peak_force": 0.9,
    "duration_ratio": 1.25,
    "delta_mass_abs": 0.15,
    "delta_friction_abs": 0.2,
    "robot_model_exact": 1.0,
    "ctrl_mode_exact": 0.0,
    "task_type_exact": 1.0,
    "task_success_flag": 0.0,
    "physics_stability_score": 0.93,
    "sensor_snr_db": 32.5,
    "anomaly_score": 0.12,
    "torque_sat_ratio": 0.05,
    "segment_entropy": 0.62,
    "cross_modal_gap_text_video_vs_motion": abs(0.8 - 8 / 9),
    "rrf_rank_score": 0.04,
    "channel_hit_count": 4.0,
    "has_video_emb": 1.0,
    "has_robot_emb": 1.0,
    "has_dtw": 1.0,
    "has_query_text": 1.0,
    "has_param_targets": 1.0,
    "has_example_video": 1.0,
}


def fixture_b() -> tuple[QueryContext, CandidatePayload]:
    """Unrendered, no robot emb, no DTW, no param targets, example-only query (no query text)."""
    seg = make_segment(
        "B", params={"task_success": True, "failure_mode": "none"}
    )  # default vectors: text 4-d, motion [0.5, 0.25, -0.75]
    ctx = make_ctx(
        {K.example_text_to_text_emb: [1, 0, 0, 0], K.motion_to_canonical: [1, 0, 0]},
    )
    cand = make_candidate(
        seg,
        components={
            "bm25f": {"task": 1.0, "events": 1.0, "caption": 9.0, "entities": 9.0},
            "sax_ngram": {"sax_force": 2.0},
        },
        rrf=0.0,
    )
    return ctx, cand


EXPECTED_B: dict[str, float] = {name: 0.0 for name in PINNED_NAMES} | {
    "bm25_sax_force": 2.0,
    "event_levenshtein_norm": 1.0,
    "cos_motion_canonical": 0.5 / math.sqrt(0.875),
    "task_success_flag": 1.0,
    "physics_stability_score": 0.93,
    "sensor_snr_db": 32.5,
    "anomaly_score": 0.12,
    "torque_sat_ratio": 0.05,
    "segment_entropy": 0.62,
    "channel_hit_count": 2.0,
}


# ------------------------------------------------------------------------------ contract
def test_feature_names_pinned_to_literal_list() -> None:
    assert list(feature_names()) == PINNED_NAMES
    assert [f.name for f in FEATURE_SPEC] == PINNED_NAMES


def test_fixture_a_hand_computed_values() -> None:
    ctx, cand = fixture_a()
    out = compute_features(ctx, cand)
    _check(out, EXPECTED_A)
    validate_feature_dict(out)


def test_fixture_b_hand_computed_values() -> None:
    ctx, cand = fixture_b()
    out = compute_features(ctx, cand)
    _check(out, EXPECTED_B)
    validate_feature_dict(out)


def test_produces_exactly_feature_spec_keys_in_order() -> None:
    for ctx, cand in (fixture_a(), fixture_b()):
        out = compute_features(ctx, cand)
        assert tuple(out) == feature_names()
        assert all(isinstance(v, float) for v in out.values())


def test_pure_and_deterministic() -> None:
    ctx, cand = fixture_a()
    first = compute_features(ctx, cand)
    second = compute_features(ctx, cand)
    assert first == second
    assert first is not second
    # the inputs are untouched
    assert cand.segment.vectors.text_emb == [3, 4, 0]
    assert ctx.query_vectors[K.text_to_text_emb].tolist() == [1, 0, 0]


def test_feature_matrix_matches_dicts_and_handles_empty() -> None:
    ctx_a, cand_a = fixture_a()
    # a second candidate compatible with ctx_a's dims: unrendered, no robot emb, no DTW
    cand_b = make_candidate(make_segment("B2", text_emb=[3, 4, 0], motion=[1, 2, 2]))
    names, matrix = compute_feature_matrix(ctx_a, [cand_a, cand_b])
    assert names == feature_names()
    assert matrix.dtype == np.float64
    assert matrix.shape == (2, len(PINNED_NAMES))
    for row, cand in zip(matrix, (cand_a, cand_b), strict=True):
        assert row.tolist() == list(compute_features(ctx_a, cand).values())
    names0, empty = compute_feature_matrix(ctx_a, [])
    assert names0 == feature_names()
    assert empty.shape == (0, len(PINNED_NAMES))


# --------------------------------------------------------------------------- dense features
def test_cos_text_caption_uses_only_text_key() -> None:
    seg = make_segment(text_emb=[1, 0, 0])
    only_example = make_ctx({K.example_text_to_text_emb: [1, 0, 0]})
    out = compute_features(only_example, make_candidate(seg))
    assert out["cos_text_caption"] == 0.0
    assert out["has_query_text"] == 0.0
    both = make_ctx({K.text_to_text_emb: [0, 1, 0], K.example_text_to_text_emb: [1, 0, 0]})
    out2 = compute_features(both, make_candidate(seg))
    assert out2["cos_text_caption"] == 0.0  # orthogonal to the TEXT key, not the example key
    assert out2["has_query_text"] == 1.0


def test_zero_norm_guards_give_exactly_zero() -> None:
    seg_zero_doc = make_segment(text_emb=[0, 0, 0], motion=[0, 0, 0])
    ctx = make_ctx({K.text_to_text_emb: [1, 2, 3], K.motion_to_canonical: [1, 2, 3]})
    out = compute_features(ctx, make_candidate(seg_zero_doc))
    assert out["cos_text_caption"] == 0.0
    assert out["cos_motion_canonical"] == 0.0
    seg = make_segment(text_emb=[1, 2, 3], motion=[1, 2, 3])
    ctx0 = make_ctx({K.text_to_text_emb: [0, 0, 0], K.motion_to_canonical: [0, 0, 0]})
    out0 = compute_features(ctx0, make_candidate(seg))
    assert out0["cos_text_caption"] == 0.0
    assert out0["cos_motion_canonical"] == 0.0
    for v in out0.values():
        assert math.isfinite(v)


def test_zero_norm_video_vectors_are_finite_and_zero() -> None:
    seg = make_segment(wrist=[0, 0], third=[0, 0], robot=[0, 0])
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0, 0],
            K.text_to_video_wrist: [1, 1],
            K.text_to_video_third: [1, 1],
            K.example_video_to_video_wrist: [1, 1],
            K.motion_to_canonical: [1, 0, 0],
            K.motion_to_robot: [1, 1],
        }
    )
    out = compute_features(ctx, make_candidate(seg))
    for name in (
        "cos_text_video_wrist",
        "cos_text_video_third",
        "cos_video_video_wrist",
        "cos_motion_robot",
    ):
        assert out[name] == 0.0
    assert out["has_video_emb"] == 1.0  # the flag reflects presence, not the norm
    assert out["has_robot_emb"] == 1.0
    assert out["cross_modal_gap_text_video_vs_motion"] == pytest.approx(
        abs(0.0 - out["cos_motion_canonical"])
    )


def test_wrong_query_dimension_raises_for_present_field() -> None:
    seg = make_segment(text_emb=[1, 0, 0, 0])
    ctx = make_ctx({K.text_to_text_emb: [1, 0, 0]})
    with pytest.raises(ValueError, match="text_to_text_emb"):
        compute_features(ctx, make_candidate(seg))
    seg_motion = make_segment(motion=[1, 0, 0])
    with pytest.raises(ValueError, match="motion_to_canonical"):
        compute_features(make_ctx({K.motion_to_canonical: [1, 0]}), make_candidate(seg_motion))
    seg_wrist = make_segment(wrist=[1, 0])
    with pytest.raises(ValueError, match="text_to_video_wrist"):
        compute_features(
            make_ctx({K.text_to_text_emb: [1, 0, 0, 0], K.text_to_video_wrist: [1, 0, 0]}),
            make_candidate(seg_wrist),
        )


def test_wrong_query_dimension_ignored_when_document_field_absent() -> None:
    seg = make_segment()  # no video, no robot
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0, 0],
            K.text_to_video_wrist: [1, 0, 0, 0, 0, 0, 0],
            K.text_to_video_third: [1],
            K.example_video_to_video_wrist: [1, 2],
            K.motion_to_robot: [1, 2, 3, 4, 5],
        }
    )
    out = compute_features(ctx, make_candidate(seg))
    assert out["has_video_emb"] == 0.0
    assert out["cos_text_video_wrist"] == 0.0
    assert out["cos_motion_robot"] == 0.0
    assert out["has_example_video"] == 1.0


def test_single_camera_segments() -> None:
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0, 0],
            K.text_to_video_wrist: [1, 0],
            K.text_to_video_third: [0, 1],
            K.example_video_to_video_wrist: [1, 0],
            K.motion_to_canonical: [0.5, 0.25, -0.75],
        }
    )
    wrist_only = compute_features(ctx, make_candidate(make_segment(wrist=[1, 0])))
    assert wrist_only["has_video_emb"] == 1.0
    assert wrist_only["cos_text_video_wrist"] == pytest.approx(1.0)
    assert wrist_only["cos_video_video_wrist"] == pytest.approx(1.0)
    assert wrist_only["cos_text_video_third"] == 0.0
    # gap is the literal formula over the computed features (third cosine defaults to 0.0)
    assert wrist_only["cross_modal_gap_text_video_vs_motion"] == pytest.approx(1.0)
    third_only = compute_features(ctx, make_candidate(make_segment(third=[0, 1])))
    assert third_only["has_video_emb"] == 1.0
    assert third_only["cos_text_video_third"] == pytest.approx(1.0)
    assert third_only["cos_text_video_wrist"] == 0.0
    assert third_only["cos_video_video_wrist"] == 0.0  # wrist key only
    assert third_only["cross_modal_gap_text_video_vs_motion"] == pytest.approx(0.0)
    validate_feature_dict(wrist_only)
    validate_feature_dict(third_only)


def test_wrist_and_third_are_not_swapped() -> None:
    seg = make_segment(wrist=[1, 0], third=[0, 1])
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0, 0],
            K.text_to_video_wrist: [1, 0],
            K.text_to_video_third: [1, 0],
            K.example_video_to_video_wrist: [0, 1],
            K.example_video_to_video_third: [1, 0],
        }
    )
    out = compute_features(ctx, make_candidate(seg))
    assert out["cos_text_video_wrist"] == pytest.approx(1.0)
    assert out["cos_text_video_third"] == pytest.approx(0.0)
    assert out["cos_video_video_wrist"] == pytest.approx(0.0)  # wrist key vs wrist emb only


def test_video_features_zero_without_query_text_or_example() -> None:
    seg = make_segment(wrist=[1, 0], third=[1, 0])
    ctx = make_ctx({K.text_to_video_wrist: [1, 0], K.text_to_video_third: [1, 0]})
    out = compute_features(ctx, make_candidate(seg))
    assert out["has_query_text"] == 0.0
    assert out["cos_text_video_wrist"] == 0.0  # requires query_text (D-004)
    assert out["cos_text_video_third"] == 0.0
    assert out["cross_modal_gap_text_video_vs_motion"] == 0.0
    assert out["has_example_video"] == 0.0
    validate_feature_dict(out)


def test_example_video_flag_is_any_key_and_cos_uses_wrist_key() -> None:
    seg = make_segment(wrist=[1, 0], third=[0, 1])
    only_third = make_ctx({K.example_video_to_video_third: [0, 1]})
    out = compute_features(only_third, make_candidate(seg))
    assert out["has_example_video"] == 1.0
    assert out["cos_video_video_wrist"] == 0.0
    unrendered = compute_features(
        make_ctx({K.example_video_to_video_wrist: [1, 0]}), make_candidate(make_segment())
    )
    assert unrendered["has_example_video"] == 1.0
    assert unrendered["cos_video_video_wrist"] == 0.0  # the doc has no video: V gate
    no_example = compute_features(make_ctx({}), make_candidate(seg))
    assert no_example["has_example_video"] == 0.0


def test_float16_stored_vectors_cast_before_dot_with_float64_accumulation() -> None:
    rng = np.random.default_rng(7)
    dim = 768
    doc16 = rng.normal(size=dim).astype(np.float16)
    query = rng.normal(size=dim).astype(np.float32)
    seg = make_segment(text_emb=doc16.tolist())
    out = compute_features(make_ctx({K.text_to_text_emb: query}), make_candidate(seg))
    d = doc16.astype(np.float32).astype(np.float64)
    q = query.astype(np.float64)
    ref = float(d @ q / (np.linalg.norm(d) * np.linalg.norm(q)))
    assert abs(out["cos_text_caption"] - ref) <= 1e-12


def test_cosine_is_clipped_to_unit_interval() -> None:
    seg = make_segment(text_emb=[0.1, 0.1, 0.1])
    out = compute_features(make_ctx({K.text_to_text_emb: [0.1, 0.1, 0.1]}), make_candidate(seg))
    assert -1.0 <= out["cos_text_caption"] <= 1.0
    assert out["cos_text_caption"] == pytest.approx(1.0)


def test_non_finite_stored_vector_gives_zero() -> None:
    seg = make_segment(text_emb=[1, 2, 3])
    bad = seg.model_copy(
        update={"vectors": seg.vectors.model_copy(update={"text_emb": [math.nan, 1.0, 2.0]})}
    )
    out = compute_features(make_ctx({K.text_to_text_emb: [1, 0, 0]}), make_candidate(bad))
    assert out["cos_text_caption"] == 0.0


# ---------------------------------------------------------------------- lexical components
def test_bm25_reads_raw_components_of_right_legs_only() -> None:
    seg = make_segment()
    ctx = make_ctx({K.text_to_text_emb: [1, 0, 0, 0]})
    cand = make_candidate(
        seg,
        components={
            "bm25f": {"caption": 2.0, "entities": 3.0, "sax_force": 100.0},
            "sax_ngram": {"sax_force": 5.0, "caption": 100.0, "entities": 100.0},
            "ann_text:text_to_text_emb": {"caption": 77.0, "sax_force": 77.0},
        },
    )
    out = compute_features(ctx, cand)
    assert out["bm25_caption"] == 2.0
    assert out["bm25_entities"] == 3.0
    assert out["bm25_sax_force"] == 5.0  # not the 77/100 from other channels / other fields


def test_bm25_sums_over_legs_of_the_same_channel() -> None:
    # two legs of one channel can only be produced by a hand-built payload; the rule is a sum
    seg = make_segment()
    ctx = make_ctx({K.text_to_text_emb: [1, 0, 0, 0]})
    cand = make_candidate(
        seg,
        components={
            "ann_text:text_to_text_emb": {"caption": 1.0},
            "ann_text:example_text_to_text_emb": {"caption": 2.0},
        },
    )
    assert compute_features(ctx, cand)["bm25_caption"] == 0.0  # ann legs are not bm25f legs


def test_bm25_zero_when_leg_absent_and_sax_not_gated_by_text() -> None:
    seg = make_segment()
    out = compute_features(make_ctx({K.text_to_text_emb: [1, 0, 0, 0]}), make_candidate(seg))
    assert out["bm25_caption"] == out["bm25_entities"] == out["bm25_sax_force"] == 0.0
    no_text = compute_features(
        make_ctx({}),
        make_candidate(
            seg, components={"bm25f": {"caption": 4.0}, "sax_ngram": {"sax_force": 6.0}}
        ),
    )
    assert no_text["bm25_caption"] == 0.0  # gated by has_query_text
    assert no_text["bm25_sax_force"] == 6.0  # not text-gated


def test_huge_bm25_is_not_clipped() -> None:
    seg = make_segment()
    out = compute_features(
        make_ctx({K.text_to_text_emb: [1, 0, 0, 0]}),
        make_candidate(seg, components={"bm25f": {"caption": 1e9}}),
    )
    assert out["bm25_caption"] == 1e9


# ------------------------------------------------------------------------------ events
EVENTS_CASES = [
    # (query tokens, ordered, max_gap, doc tokens, jaccard, lev_norm, order_match)
    (("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"), True, 2, "FORCE_SPIKE_Z TANGENTIAL_SLIP", 1.0, 0.0, 1.0),
    (("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"), True, 2, "TANGENTIAL_SLIP FORCE_SPIKE_Z", 1.0, 1.0, 0.0),
    (
        ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        False,
        2,
        "TANGENTIAL_SLIP FORCE_SPIKE_Z",
        1.0,
        1.0,
        1.0,
    ),
    (("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"), True, 2, "", 0.0, 1.0, 0.0),
    (
        ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        True,
        2,
        "FORCE_SPIKE_Z CONTACT_END CONTACT_END CONTACT_END TANGENTIAL_SLIP",
        2 / 3,
        3 / 5,
        0.0,
    ),
    (
        ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        True,
        3,
        "FORCE_SPIKE_Z CONTACT_END CONTACT_END CONTACT_END TANGENTIAL_SLIP",
        2 / 3,
        3 / 5,
        1.0,
    ),
    (
        ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        True,
        2,
        "FORCE_SPIKE_Z CONTACT_END CONTACT_END TANGENTIAL_SLIP",
        2 / 3,
        2 / 4,
        1.0,
    ),
    (
        ("FORCE_SPIKE_Z", "FORCE_SPIKE_Z"),
        True,
        2,
        "FORCE_SPIKE_Z CONTACT_END FORCE_SPIKE_Z",
        0.5,
        1 / 3,
        1.0,
    ),
    (("FORCE_SPIKE_Z", "FORCE_SPIKE_Z"), True, 2, "FORCE_SPIKE_Z", 1.0, 0.5, 0.0),
    (("FORCE_SPIKE_Z", "FORCE_SPIKE_Z"), False, 2, "FORCE_SPIKE_Z", 1.0, 0.5, 0.0),
    (
        ("CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        True,
        2,
        "TANGENTIAL_SLIP CONTACT_START FORCE_SPIKE_Z",
        1.0,
        2 / 3,
        0.0,
    ),
    (
        ("CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP"),
        False,
        2,
        "TANGENTIAL_SLIP CONTACT_START FORCE_SPIKE_Z",
        1.0,
        2 / 3,
        1.0,
    ),
    (("OBJECT_DROP",), True, 0, "CONTACT_START OBJECT_DROP", 0.5, 1 / 2, 1.0),
    (("OBJECT_DROP",), True, 0, "CONTACT_START", 0.0, 1.0, 0.0),
]


@pytest.mark.parametrize(
    ("tokens", "ordered", "max_gap", "doc", "jaccard", "lev", "order"), EVENTS_CASES
)
def test_event_features(
    tokens: tuple[str, ...],
    ordered: bool,
    max_gap: int,
    doc: str,
    jaccard: float,
    lev: float,
    order: float,
) -> None:
    ctx = make_ctx(event_query=event_query(*tokens, max_gap=max_gap, ordered=ordered))
    out = compute_features(ctx, make_candidate(make_segment(events=doc)))
    assert out["event_jaccard"] == pytest.approx(jaccard, abs=1e-12)
    assert out["event_levenshtein_norm"] == pytest.approx(lev, abs=1e-12)
    assert out["event_order_match"] == order


def test_event_features_without_event_query() -> None:
    out = compute_features(make_ctx(), make_candidate(make_segment(events="CONTACT_START")))
    assert out["event_jaccard"] == 0.0
    assert out["event_order_match"] == 0.0
    assert out["event_levenshtein_norm"] == 1.0


def test_event_features_for_empty_document_tokens_and_query() -> None:
    ctx = make_ctx(event_query=event_query("CONTACT_START"))
    out = compute_features(ctx, make_candidate(make_segment(events="")))
    assert (out["event_jaccard"], out["event_levenshtein_norm"], out["event_order_match"]) == (
        0.0,
        1.0,
        0.0,
    )


# ---------------------------------------------------------------------------------- exact TS
def test_dtw_features_without_ts_match() -> None:
    ctx = make_ctx(waveform_rows=50)
    out = compute_features(ctx, make_candidate(make_segment()))
    for name in ("subseq_dtw_canonical", "subseq_dtw_force", "xcorr_peak_force", "duration_ratio"):
        assert out[name] == 0.0
    assert out["has_dtw"] == 0.0


def test_dtw_features_values_and_missing_force_channel() -> None:
    ctx = make_ctx(waveform_rows=100)  # 2.0 s
    full = compute_features(
        ctx,
        make_candidate(
            make_segment(), ts=ts_match(0.4, 3.0, 4.0, force_distance=0.2, force_xcorr=-0.3)
        ),
    )
    assert full["has_dtw"] == 1.0
    assert full["subseq_dtw_canonical"] == 0.4
    assert full["subseq_dtw_force"] == 0.2
    assert full["xcorr_peak_force"] == -0.3
    assert full["duration_ratio"] == pytest.approx(0.5)
    bare = compute_features(ctx, make_candidate(make_segment(), ts=ts_match(0.4, 3.0, 4.0)))
    assert bare["has_dtw"] == 1.0
    assert bare["subseq_dtw_canonical"] == 0.4
    assert bare["subseq_dtw_force"] == 0.0
    assert bare["xcorr_peak_force"] == 0.0


def test_dtw_force_reads_only_total_normal_force_channel() -> None:
    from robosearch.schemas import TsMatch

    match = TsMatch(
        distance=1.0,
        match_start_sec=0.0,
        match_end_sec=1.0,
        channel_distances={"max_slip_vel_mps": 9.0, "total_tangent_force_n": 8.0},
        xcorr_peak={"max_slip_vel_mps": 0.9},
    )
    out = compute_features(make_ctx(waveform_rows=50), make_candidate(make_segment(), ts=match))
    assert out["subseq_dtw_force"] == 0.0
    assert out["xcorr_peak_force"] == 0.0


def test_duration_ratio_zero_without_query_waveform() -> None:
    out = compute_features(make_ctx(), make_candidate(make_segment(), ts=ts_match(1.0, 0.0, 1.0)))
    assert out["has_dtw"] == 1.0
    assert out["duration_ratio"] == 0.0


def test_duration_ratio_uses_waveform_rows_over_50() -> None:
    cand = make_candidate(make_segment(), ts=ts_match(1.0, 2.0, 4.0))
    assert compute_features(make_ctx(waveform_rows=100), cand)["duration_ratio"] == pytest.approx(
        1.0
    )
    assert compute_features(make_ctx(waveform_rows=50), cand)["duration_ratio"] == pytest.approx(
        2.0
    )
    assert compute_features(make_ctx(waveform_rows=200), cand)["duration_ratio"] == pytest.approx(
        0.5
    )


# ------------------------------------------------------------------------- param proximity
def test_param_proximity_values() -> None:
    seg = make_segment(
        params={
            "object_mass_kg": 2.0,
            "surface_friction": 0.5,
            "robot_model": "ur5e",
            "ctrl_mode": "position",
            "task_type": "pick_and_place",
        }
    )
    ctx = make_ctx(
        targets={
            "object_mass_kg": 1.5,
            "surface_friction": 0.75,
            "robot_model": "ur5e",
            "ctrl_mode": "velocity",
            "task_type": "stack",
        }
    )
    out = compute_features(ctx, make_candidate(seg))
    assert out["has_param_targets"] == 1.0
    assert out["delta_mass_abs"] == pytest.approx(0.5)
    assert out["delta_friction_abs"] == pytest.approx(0.25)
    assert out["robot_model_exact"] == 1.0
    assert out["ctrl_mode_exact"] == 0.0
    assert out["task_type_exact"] == 0.0
    assert (
        compute_features(make_ctx(targets={"ctrl_mode": "position"}), make_candidate(seg))[
            "ctrl_mode_exact"
        ]
        == 1.0
    )


def test_partial_param_targets_missing_key_gives_zero() -> None:
    seg = make_segment(params={"object_mass_kg": 2.0, "robot_model": "ur5e"})
    out = compute_features(make_ctx(targets={"object_mass_kg": 1.0}), make_candidate(seg))
    assert out["has_param_targets"] == 1.0
    assert out["delta_mass_abs"] == 1.0
    for name in ("delta_friction_abs", "robot_model_exact", "ctrl_mode_exact", "task_type_exact"):
        assert out[name] == 0.0, name


def test_no_param_targets_zeroes_all_param_features() -> None:
    out = compute_features(make_ctx(), make_candidate(make_segment()))
    assert out["has_param_targets"] == 0.0
    for name in (
        "delta_mass_abs",
        "delta_friction_abs",
        "robot_model_exact",
        "ctrl_mode_exact",
        "task_type_exact",
    ):
        assert out[name] == 0.0


def test_delta_overflow_saturates_at_float_max() -> None:
    seg = make_segment(params={"object_mass_kg": 1.7e308})
    out = compute_features(make_ctx(targets={"object_mass_kg": -1.7e308}), make_candidate(seg))
    assert out["delta_mass_abs"] == sys.float_info.max
    validate_feature_dict(out)


# ------------------------------------------------------------------------- item quality etc.
def test_item_quality_copied_from_document() -> None:
    seg = make_segment(
        params={"task_success": True, "failure_mode": "none", "physics_stability_score": 0.7},
        stats={
            "sensor_snr_db": -12.5,
            "anomaly_score": 3.25,
            "torque_sat_ratio": 0.5,
            "segment_entropy": 0.125,
        },
    )
    out = compute_features(make_ctx(), make_candidate(seg))
    assert out["task_success_flag"] == 1.0
    assert out["physics_stability_score"] == 0.7
    assert out["sensor_snr_db"] == -12.5  # stays as stored (negative dB kept)
    assert out["anomaly_score"] == 3.25
    assert out["torque_sat_ratio"] == 0.5
    assert out["segment_entropy"] == 0.125


def test_non_finite_stored_stat_becomes_zero() -> None:
    seg = make_segment()
    bad = seg.model_copy(
        update={
            "sensor_stats": seg.sensor_stats.model_copy(
                update={"sensor_snr_db": math.inf, "anomaly_score": math.nan}
            )
        }
    )
    out = compute_features(make_ctx(), make_candidate(bad))
    assert out["sensor_snr_db"] == 0.0
    assert out["anomaly_score"] == 0.0
    validate_feature_dict(out)


def test_competition_ranks_and_distinct_channel_count() -> None:
    seg = make_segment()
    ctx = make_ctx()
    tied = make_candidate(
        seg, ranks={"bm25f": 1, "event_phrase": 1, "sax_ngram": 1, "param_only": 4}, rrf=0.125
    )
    out = compute_features(ctx, tied)
    assert out["channel_hit_count"] == 4.0
    assert out["rrf_rank_score"] == 0.125
    multi = make_candidate(
        seg,
        ranks={
            "ann_text:text_to_text_emb": 2,
            "ann_text:example_text_to_text_emb": 5,
            "ann_video_wrist:text_to_video_wrist": 5,
            "ann_video_wrist:example_video_to_video_wrist": 5,
            "ann_motion_canonical:motion_to_canonical": 1,
        },
    )
    assert compute_features(ctx, multi)["channel_hit_count"] == 3.0
    assert compute_features(ctx, make_candidate(seg))["channel_hit_count"] == 0.0


def test_cross_modal_gap_zero_without_video() -> None:
    seg = make_segment()
    ctx = make_ctx({K.text_to_text_emb: [1, 0, 0, 0], K.motion_to_canonical: [1, 0, 0]})
    out = compute_features(ctx, make_candidate(seg))
    assert out["has_video_emb"] == 0.0
    assert out["cos_motion_canonical"] != 0.0
    assert out["cross_modal_gap_text_video_vs_motion"] == 0.0


def test_cross_modal_gap_literal_formula_third_vs_motion() -> None:
    seg = make_segment(third=[1, 0], motion=[1, 0, 0])
    ctx = make_ctx(
        {
            K.text_to_text_emb: [1, 0, 0, 0],
            K.text_to_video_third: [0, 1],
            K.motion_to_canonical: [1, 1, 0],
        }
    )
    out = compute_features(ctx, make_candidate(seg))
    assert out["cos_text_video_third"] == pytest.approx(0.0)
    assert out["cos_motion_canonical"] == pytest.approx(1 / math.sqrt(2))
    assert out["cross_modal_gap_text_video_vs_motion"] == pytest.approx(1 / math.sqrt(2))


def test_robot_emb_flag_and_gate() -> None:
    ctx = make_ctx({K.motion_to_robot: [1, 0]})
    with_robot = compute_features(ctx, make_candidate(make_segment(robot=[1, 0])))
    assert with_robot["has_robot_emb"] == 1.0
    assert with_robot["cos_motion_robot"] == pytest.approx(1.0)
    without = compute_features(ctx, make_candidate(make_segment()))
    assert without["has_robot_emb"] == 0.0
    assert without["cos_motion_robot"] == 0.0
    no_query = compute_features(make_ctx(), make_candidate(make_segment(robot=[1, 0])))
    assert no_query["has_robot_emb"] == 1.0
    assert no_query["cos_motion_robot"] == 0.0


def test_query_vector_key_vocabulary_is_all_handled() -> None:
    # every key can be supplied together with a matching document without raising
    seg = make_segment(text_emb=[1, 0], wrist=[1, 0], third=[1, 0], motion=[1, 0], robot=[1, 0])
    ctx = make_ctx({k: [1.0, 0.0] for k in QueryVectorKey})
    out = compute_features(ctx, make_candidate(seg))
    validate_feature_dict(out)
    assert out["cos_text_caption"] == pytest.approx(1.0)
    assert out["cos_video_video_wrist"] == pytest.approx(1.0)
