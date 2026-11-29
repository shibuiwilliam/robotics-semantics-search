"""``ExampleQuery`` validation, limits, segment-slice fitting, tie order and clip pooling."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from robosearch.pipeline.embedders import _pool  # pyright: ignore[reportPrivateUsage]
from robosearch.schemas import (
    CandidatePayload,
    QueryVectorKey,
    RankingProfile,
    RecallChannel,
    TsMatch,
)
from robosearch.search._dtw.config import load_dtw_config
from robosearch.search._orchestrator.config import (
    ExampleConfig,
    load_profiles_config,
    parse_profiles_config,
)
from robosearch.search._orchestrator.vectors import pool_unit_rows
from robosearch.search.query_by_example import (
    ExampleLimits,
    ExampleQuery,
    check_limits,
    order_score_ties,
    prepare_segment_waveform,
)
from tests.unit.search.test_orchestrator_support import doc

LIMITS = ExampleLimits(
    max_frames=4, max_clip_bytes=4 * 8 * 8 * 3, min_waveform_samples=10, max_waveform_samples=200
)


def _wave(rows: int = 100) -> np.ndarray:
    return np.random.default_rng(0).normal(size=(rows, 16)).astype(np.float32)


def _clip(n: int = 2, h: int = 8, w: int = 8) -> np.ndarray:
    return np.random.default_rng(1).integers(0, 255, size=(n, h, w, 3), dtype=np.uint8)


# ----------------------------------------------------------------------------- construction
def test_an_example_needs_a_segment_a_waveform_or_a_clip() -> None:
    with pytest.raises(ValueError, match="segment_id, a waveform or a clip"):
        ExampleQuery()
    assert ExampleQuery(segment_id=" s1 ").segment_id == "s1"
    ExampleQuery(waveform=_wave())
    ExampleQuery(clip=_clip())
    ExampleQuery(segment_id="s", waveform=_wave(), clip=_clip())  # combinations are allowed


def test_a_blank_segment_id_is_rejected() -> None:
    with pytest.raises(ValueError, match="segment_id"):
        ExampleQuery(segment_id="   ")


@pytest.mark.parametrize(
    ("wave", "needle"),
    [
        (np.zeros((0, 16)), "T >= 1"),
        (np.zeros((20, 15)), "16"),
        (np.zeros((20, 17)), "16"),
        (np.zeros(16), "16"),
        (np.zeros((2, 20, 16)), "16"),
        (np.full((20, 16), np.nan), "finite"),
        (np.full((20, 16), np.inf), "finite"),
        (np.full((20, 16), 1e300), "finite"),  # overflows float32
        ([[1.0] * 16, [1.0] * 15], "numeric"),  # ragged
        ([["a"] * 16] * 20, "numeric"),
    ],
)
def test_invalid_waveforms_are_rejected(wave: object, needle: str) -> None:
    with pytest.raises(ValueError, match=needle):
        ExampleQuery(waveform=wave)  # type: ignore[arg-type]


def test_a_valid_waveform_is_a_private_read_only_float32_copy() -> None:
    source = _wave(30).astype(np.float64)
    query = ExampleQuery(waveform=source)  # type: ignore[arg-type]
    wave = query.waveform
    assert wave is not None and wave.dtype == np.float32 and wave.shape == (30, 16)
    source[0, 0] = 99.0
    assert wave[0, 0] != 99.0
    with pytest.raises(ValueError, match="read-only"):
        wave[0, 0] = 1.0
    # plain nested lists (what a JSON API receives) are accepted too
    listed = ExampleQuery(waveform=_wave(12).tolist()).waveform  # type: ignore[arg-type]
    assert listed is not None and listed.shape == (12, 16)


@pytest.mark.parametrize(
    ("clip", "needle"),
    [
        (np.zeros((2, 8, 8, 3), dtype=np.float32), "uint8"),
        (np.zeros((2, 8, 8, 3), dtype=np.int64), "uint8"),
        ([[[[0, 0, 0]]]], "uint8"),
        (np.zeros((8, 8, 3), dtype=np.uint8), r"\(N, H, W, 3\)"),
        (np.zeros((2, 8, 8, 4), dtype=np.uint8), r"\(N, H, W, 3\)"),
        (np.zeros((0, 8, 8, 3), dtype=np.uint8), "N, H, W >= 1"),
        (np.zeros((2, 0, 8, 3), dtype=np.uint8), "N, H, W >= 1"),
        (np.zeros((2, 8, 0, 3), dtype=np.uint8), "N, H, W >= 1"),
    ],
)
def test_invalid_clips_are_rejected(clip: object, needle: str) -> None:
    with pytest.raises(ValueError, match=needle):
        ExampleQuery(clip=clip)  # type: ignore[arg-type]


def test_camera_top_k_and_profile_are_validated() -> None:
    with pytest.raises(ValueError, match="camera"):
        ExampleQuery(clip=_clip(), camera="side")  # type: ignore[arg-type]
    for bad in (0, -1, 1001):
        with pytest.raises(ValueError, match="top_k"):
            ExampleQuery(segment_id="s", top_k=bad)
    ExampleQuery(segment_id="s", top_k=1000)
    with pytest.raises(ValueError):
        ExampleQuery(segment_id="s", profile="nonsense")  # type: ignore[arg-type]
    q = ExampleQuery(segment_id="s", profile="sim_config_match")  # type: ignore[arg-type]
    assert q.profile is RankingProfile.sim_config_match


def test_clip_keys_follow_the_camera_and_exist_only_with_a_clip() -> None:
    assert ExampleQuery(segment_id="s").clip_keys == ()
    wrist = QueryVectorKey.example_video_to_video_wrist
    third = QueryVectorKey.example_video_to_video_third
    assert ExampleQuery(clip=_clip()).clip_keys == (wrist,)
    assert ExampleQuery(clip=_clip(), camera="third").clip_keys == (third,)
    assert ExampleQuery(clip=_clip(), camera="both").clip_keys == (wrist, third)


# ----------------------------------------------------------------------------- limits
def test_limits_come_from_the_profiles_and_the_dtw_query_section() -> None:
    cfg = load_profiles_config().example
    dtw = load_dtw_config()
    limits = ExampleLimits.from_configs(cfg, dtw)
    assert limits.max_frames == cfg.max_frames
    assert limits.min_waveform_samples == dtw.query.min_len_samples == 10
    assert limits.max_waveform_samples == dtw.max_query_samples == 200
    assert limits.max_clip_bytes == int(cfg.max_clip_mb * 1024 * 1024)


@pytest.mark.parametrize("rows", [10, 11, 100, 200])
def test_waveform_lengths_inside_the_limits_are_accepted(rows: int) -> None:
    check_limits(ExampleQuery(waveform=_wave(rows)), LIMITS)


@pytest.mark.parametrize("rows", [1, 9, 201, 5000])
def test_waveform_lengths_outside_the_dtw_limits_are_rejected(rows: int) -> None:
    with pytest.raises(ValueError, match="between 10 and 200"):
        check_limits(ExampleQuery(waveform=_wave(rows)), LIMITS)


def test_too_many_frames_and_too_large_a_clip_are_rejected() -> None:
    check_limits(ExampleQuery(clip=_clip(4)), LIMITS)
    with pytest.raises(ValueError, match="5 frames, the limit is 4"):
        check_limits(ExampleQuery(clip=_clip(5, 2, 2)), LIMITS)
    with pytest.raises(ValueError, match="MiB"):
        check_limits(ExampleQuery(clip=_clip(2, 64, 64)), LIMITS)


def test_example_config_defaults_bounds_and_unknown_keys() -> None:
    cfg = ExampleConfig()
    assert cfg.default_profile is RankingProfile.sensor_anomaly_debug
    assert cfg.visual_profile is RankingProfile.scene_discovery and cfg.include_example is True
    assert dict(cfg.rrf_weights) == {RecallChannel.param_only: 0.25}
    assert load_profiles_config().example == cfg  # profiles.yaml carries the same values
    base = load_profiles_config()
    raw: dict[str, Any] = {
        "version": 1,
        "executor": {"max_workers": 2},
        "defaults": base.get("scene_discovery").model_dump(mode="json"),
        "profiles": {p.value: {} for p in RankingProfile},
        "similar_to_segment": base.similar.model_dump(mode="json"),
    }
    assert parse_profiles_config(raw).example == ExampleConfig()  # the section is optional
    for patch in (
        {"max_frames": 0},
        {"max_clip_mb": 0},
        {"nope": 1},
        {"rrf_weights": {"param_only": 0}},
    ):
        with pytest.raises(ValueError, match=next(iter(patch))):
            parse_profiles_config({**raw, "query_by_example": patch})
    with pytest.raises((ValueError, ValidationError)):
        parse_profiles_config({**raw, "query_by_example": {"default_profile": "x"}})


# ----------------------------------------------------------------------------- segment slice
def test_a_segment_slice_inside_the_limits_is_a_copy() -> None:
    rows = _wave(100)
    wave, note = prepare_segment_waveform(rows, LIMITS)
    assert note is None and wave is not None and np.array_equal(wave, rows)
    rows[0, 0] = 77.0
    assert wave[0, 0] != 77.0


def test_a_long_segment_slice_is_centre_cropped_with_a_note() -> None:
    rows = _wave(251)
    wave, note = prepare_segment_waveform(rows, LIMITS)
    assert wave is not None and wave.shape == (200, 16)
    assert np.array_equal(wave, rows[25:225])  # (251 - 200) // 2 rows are dropped at the start
    assert note is not None and "central 200 of 251" in note


@pytest.mark.parametrize(
    ("rows", "needle"),
    [
        (np.zeros((0, 16), dtype=np.float32), "no canonical_50hz samples"),
        (np.zeros((9, 16), dtype=np.float32), "9 samples"),
        (np.full((50, 16), np.nan, dtype=np.float32), "not finite"),
        (np.zeros((50, 15), dtype=np.float32), "no canonical_50hz samples"),
    ],
)
def test_unusable_segment_slices_give_no_waveform_and_a_note(rows: np.ndarray, needle: str) -> None:
    wave, note = prepare_segment_waveform(rows, LIMITS)
    assert wave is None and note is not None and needle in note


# ----------------------------------------------------------------------------- tie order
def _cand(
    n: int, start: float, match: tuple[float, float] | None, episode: int = 1
) -> CandidatePayload:
    segment = doc(n, episode=episode, start_sec=start)
    ts = (
        None
        if match is None
        else TsMatch(distance=0.0, match_start_sec=match[0], match_end_sec=match[1])
    )
    return CandidatePayload(segment=segment, ts_match=ts)


def test_exactly_tied_scores_are_ordered_by_self_overlap_then_segment_id() -> None:
    # all three share the matched interval [2, 4]; their own intervals overlap it 1.0 / 0.6 / 0.6
    neighbour_a = _cand(2, 1.5, (2.0, 4.0))
    neighbour_b = _cand(3, 2.5, (2.0, 4.0))
    example = _cand(5, 2.0, (2.0, 4.0))
    ordered = [neighbour_a, neighbour_b, example]
    scores = {c.segment_id: 1.0 for c in ordered}
    out = order_score_ties(ordered, scores)
    assert [c.segment_id for c in out] == [
        example.segment_id,
        neighbour_a.segment_id,  # equal overlap (0.6): ascending segment_id
        neighbour_b.segment_id,
    ]


def test_distinct_scores_and_candidates_without_a_match_are_left_alone() -> None:
    a = _cand(2, 1.5, (2.0, 4.0))
    b = _cand(5, 2.0, (2.0, 4.0))
    scores = {a.segment_id: 2.0, b.segment_id: 1.0}
    assert [c.segment_id for c in order_score_ties([a, b], scores)] == [a.segment_id, b.segment_id]
    c = _cand(3, 2.0, None, episode=2)
    d = _cand(4, 2.0, None, episode=3)
    same = {c.segment_id: 0.5, d.segment_id: 0.5}
    assert [x.segment_id for x in order_score_ties([d, c], same)] == [c.segment_id, d.segment_id]
    assert order_score_ties([], {}) == []


def test_runs_of_equal_scores_are_sorted_independently() -> None:
    first = [_cand(2, 1.5, (2.0, 4.0)), _cand(5, 2.0, (2.0, 4.0))]
    second = [_cand(12, 1.5, (2.0, 4.0), episode=2), _cand(15, 2.0, (2.0, 4.0), episode=2)]
    scores = {
        first[0].segment_id: 2.0,
        first[1].segment_id: 2.0,
        second[0].segment_id: 1.0,
        second[1].segment_id: 1.0,
    }
    out = order_score_ties([*first, *second], scores)
    assert [c.segment_id for c in out] == [
        first[1].segment_id,
        first[0].segment_id,
        second[1].segment_id,
        second[0].segment_id,
    ]


# ----------------------------------------------------------------------------- clip pooling
def test_pooling_matches_the_indexing_stage_arithmetic() -> None:
    rng = np.random.default_rng(3)
    rows = rng.normal(size=(5, 12))
    rows[2] = 0.0  # a degenerate frame is left out, as at indexing
    unit = np.where(
        np.linalg.norm(rows, axis=1, keepdims=True) > 1e-12,
        rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-300),
        0.0,
    )
    expected = _pool(unit)
    got = pool_unit_rows(rows.astype(np.float32))
    assert expected is not None and got is not None
    assert np.allclose(got, expected, atol=1e-6)
    assert float(np.linalg.norm(got)) == pytest.approx(1.0, abs=1e-6)


def test_one_frame_pools_to_its_unit_vector_and_degenerate_input_is_none() -> None:
    row = np.array([[3.0, 4.0, 0.0]], dtype=np.float32)
    pooled = pool_unit_rows(row)
    assert pooled is not None and np.allclose(pooled, [0.6, 0.8, 0.0])
    assert pool_unit_rows(np.zeros((3, 4), dtype=np.float32)) is None
    assert pool_unit_rows(np.zeros((0, 4), dtype=np.float32)) is None
    assert pool_unit_rows(np.array([[np.nan, 1.0]], dtype=np.float32)) is None
    assert pool_unit_rows(np.zeros(4, dtype=np.float32)) is None
    # opposite frames cancel to a zero mean: no usable direction
    assert pool_unit_rows(np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)) is None
