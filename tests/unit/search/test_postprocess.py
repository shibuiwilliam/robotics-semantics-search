"""Temporal-IoU NMS, MMR and the postprocess pipeline (CLAUDE.md 4.6, invariant 7)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from robosearch.schemas import CandidatePayload, TsMatch
from robosearch.search.postprocess import (
    DEFAULT_NMS_IOU_THRESHOLD,
    CandidateSimilarityConfig,
    candidate_similarity,
    matched_interval_key,
    mmr,
    nms_per_episode,
    postprocess,
    postprocess_detailed,
    temporal_iou,
)

_PAYLOADS = Path(__file__).resolve().parents[2] / "fixtures" / "payloads.json"
_BASE: CandidatePayload = CandidatePayload.model_validate(json.loads(_PAYLOADS.read_text())[0])
_ULID_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def ulid(i: int) -> str:
    """A valid 26-char ULID-shaped episode id, distinct per ``i``."""
    return "01JDK3M9Q2R7T5V8X1ZB4C" + "".join(
        _ULID_ALPHABET[(i // 32**p) % 32] for p in (3, 2, 1, 0)
    )


def mk(
    seg_id: str,
    episode: int,
    start: float,
    end: float,
    *,
    params: dict[str, Any] | None = None,
    vectors: dict[str, Any] | None = None,
    ts_match: TsMatch | None = None,
) -> CandidatePayload:
    seg = _BASE.segment
    update: dict[str, Any] = {
        "segment_id": seg_id,
        "episode_id": ulid(episode),
        "start_sec": start,
        "end_sec": end,
    }
    if params:
        update["params"] = seg.params.model_copy(update=params)
    if vectors:
        update["vectors"] = seg.vectors.model_copy(update=vectors)
    return _BASE.model_copy(update={"segment": seg.model_copy(update=update), "ts_match": ts_match})


def _full_vectors(axis: int) -> dict[str, Any]:
    """Wrist/third/motion vectors pointing along ``axis`` (8-d, matching the fixture dims)."""
    unit = [1.0 if i == axis else 0.0 for i in range(8)]
    return {
        "video_emb_wrist": unit,
        "video_emb_third_person": unit,
        "motion_sensor_emb_canonical": unit,
    }


def ids(cands: list[CandidatePayload]) -> list[str]:
    return [c.segment_id for c in cands]


# --------------------------------------------------------------------------- temporal_iou


class TestTemporalIou:
    def test_identical(self) -> None:
        assert temporal_iou(1.0, 3.0, 1.0, 3.0) == 1.0

    def test_disjoint(self) -> None:
        assert temporal_iou(0.0, 1.0, 2.0, 3.0) == 0.0

    def test_touching_is_zero(self) -> None:
        assert temporal_iou(0.0, 1.0, 1.0, 2.0) == 0.0

    def test_nested(self) -> None:
        # inter = 1, union = 4 -> 0.25
        assert temporal_iou(0.0, 4.0, 1.5, 2.5) == pytest.approx(0.25)

    def test_partial_overlap_sliding_windows(self) -> None:
        # 2 s windows, stride 0.5: inter 1.5, union 2.5 -> 0.6 ; stride 1.5: 0.5/3.5
        assert temporal_iou(0.0, 2.0, 0.5, 2.5) == pytest.approx(0.6)
        assert temporal_iou(0.0, 2.0, 1.5, 3.5) == pytest.approx(0.5 / 3.5)

    def test_zero_length(self) -> None:
        assert temporal_iou(1.0, 1.0, 1.0, 1.0) == 1.0  # same instant
        assert temporal_iou(1.0, 1.0, 2.0, 2.0) == 0.0  # different instants
        assert temporal_iou(1.0, 1.0, 0.0, 2.0) == 0.0  # point inside an interval
        assert temporal_iou(0.0, 2.0, 1.0, 1.0) == 0.0

    @pytest.mark.parametrize(
        "args",
        [
            (2.0, 1.0, 0.0, 1.0),
            (0.0, 1.0, 3.0, 2.0),
            (math.nan, 1.0, 0.0, 1.0),
            (0.0, math.inf, 0, 1),
        ],
    )
    def test_invalid_intervals_raise(self, args: tuple[float, float, float, float]) -> None:
        with pytest.raises(ValueError):
            temporal_iou(*args)

    @given(
        a=st.floats(0, 100),
        la=st.floats(0, 50),
        b=st.floats(0, 100),
        lb=st.floats(0, 50),
    )
    def test_symmetric_and_bounded(self, a: float, la: float, b: float, lb: float) -> None:
        x = temporal_iou(a, a + la, b, b + lb)
        y = temporal_iou(b, b + lb, a, a + la)
        assert x == y
        assert 0.0 <= x <= 1.0


# --------------------------------------------------------------------------- NMS


class TestNms:
    def test_hand_computed(self) -> None:
        # same episode: A [0,2], B [0.5,2.5] (IoU .6 > .3 -> suppressed), C [1.5,3.5] vs A:
        # inter .5 union 3.5 = .143 <= .3 kept (B was suppressed so it does not count).
        # D is another episode with the same interval as A: kept.
        cands = [
            mk("A", 1, 0.0, 2.0),
            mk("B", 1, 0.5, 2.5),
            mk("C", 1, 1.5, 3.5),
            mk("D", 2, 0.0, 2.0),
        ]
        assert ids(nms_per_episode(cands)) == ["A", "C", "D"]

    def test_threshold_is_strict(self) -> None:
        a, b = mk("A", 1, 0.0, 2.0), mk("B", 1, 1.0, 3.0)  # IoU = 1/3
        third = 1.0 / 3.0
        assert ids(nms_per_episode([a, b], iou_threshold=third)) == ["A", "B"]
        assert ids(nms_per_episode([a, b], iou_threshold=0.3)) == ["A"]

    def test_threshold_one_keeps_all_but_identical_is_kept(self) -> None:
        a, b = mk("A", 1, 0.0, 2.0), mk("B", 1, 0.0, 2.0)
        assert ids(nms_per_episode([a, b], iou_threshold=1.0)) == ["A", "B"]

    def test_threshold_zero_removes_any_overlap_not_touching(self) -> None:
        cands = [mk("A", 1, 0.0, 1.0), mk("B", 1, 1.0, 2.0), mk("C", 1, 0.9, 1.5)]
        assert ids(nms_per_episode(cands, iou_threshold=0.0)) == ["A", "B"]

    def test_best_first_wins_not_widest(self) -> None:
        cands = [mk("late", 1, 0.5, 2.5), mk("early", 1, 0.0, 2.0)]
        assert ids(nms_per_episode(cands)) == ["late"]

    def test_input_not_mutated_and_empty(self) -> None:
        cands = [mk("A", 1, 0.0, 2.0), mk("B", 1, 0.0, 2.0)]
        before = list(cands)
        out = nms_per_episode(cands)
        assert cands == before and out is not cands
        assert nms_per_episode([]) == []

    def test_accepts_any_sequence(self) -> None:
        cands = (mk("A", 1, 0.0, 2.0), mk("B", 1, 0.0, 2.0))
        assert ids(nms_per_episode(cands)) == ["A"]

    def test_custom_key_matched_interval(self) -> None:
        def ts(s: float, e: float) -> TsMatch:
            return TsMatch(distance=0.1, match_start_sec=s, match_end_sec=e)

        # same segment interval, but disjoint DTW matches -> both survive with the match key
        cands = [
            mk("A", 1, 0.0, 6.0, ts_match=ts(0.5, 1.0)),
            mk("B", 1, 0.0, 6.0, ts_match=ts(4.0, 4.5)),
            mk("C", 1, 0.0, 6.0),  # no match: falls back to the segment interval
        ]
        assert ids(nms_per_episode(cands)) == ["A"]
        assert ids(nms_per_episode(cands, key=matched_interval_key)) == ["A", "B", "C"]

    def test_invalid_threshold(self) -> None:
        for bad in (-0.1, 1.1, math.nan):
            with pytest.raises(ValueError):
                nms_per_episode([], iou_threshold=bad)

    def test_default_threshold_value(self) -> None:
        assert DEFAULT_NMS_IOU_THRESHOLD == 0.3

    def test_perf_5000_candidates_200_episodes(self) -> None:
        cands = [
            mk(f"s{i}", i % 200, (i // 200) * 0.5, (i // 200) * 0.5 + 2.0) for i in range(5000)
        ]
        best = math.inf
        out: list[CandidatePayload] = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = nms_per_episode(cands)
            best = min(best, time.perf_counter() - t0)
        print(f"NMS 5000 cands / 200 episodes: {best * 1e3:.2f} ms ({len(out)} kept)")
        assert best < 0.050
        assert len(out) > 0


_intervals = st.lists(
    st.tuples(
        st.integers(0, 4),  # episode index
        st.floats(0, 20),  # start
        st.floats(0.01, 6),  # length
    ),
    max_size=40,
)


def _build(spec: list[tuple[int, float, float]]) -> list[CandidatePayload]:
    return [mk(f"s{i:03d}", ep, s, s + n) for i, (ep, s, n) in enumerate(spec)]


class TestNmsProperties:
    @settings(max_examples=150, deadline=None)
    @given(spec=_intervals, thr=st.floats(0.0, 1.0))
    def test_invariants(self, spec: list[tuple[int, float, float]], thr: float) -> None:
        cands = _build(spec)
        out = nms_per_episode(cands, iou_threshold=thr)
        # order-preserving subsequence
        pos = {c.segment_id: i for i, c in enumerate(cands)}
        order = [pos[c.segment_id] for c in out]
        assert order == sorted(order)
        # no same-episode pair above the threshold survives
        for i, a in enumerate(out):
            for b in out[i + 1 :]:
                if a.segment.episode_id == b.segment.episode_id:
                    iou = temporal_iou(
                        a.segment.start_sec,
                        a.segment.end_sec,
                        b.segment.start_sec,
                        b.segment.end_sec,
                    )
                    assert iou <= thr
        # idempotent
        assert ids(nms_per_episode(out, iou_threshold=thr)) == ids(out)
        # maximality: every dropped candidate overlaps a kept one of the same episode
        kept = {c.segment_id for c in out}
        for c in cands:
            if c.segment_id in kept:
                continue
            assert any(
                k.segment.episode_id == c.segment.episode_id
                and temporal_iou(
                    k.segment.start_sec, k.segment.end_sec, c.segment.start_sec, c.segment.end_sec
                )
                > thr
                for k in out
            )

    @settings(max_examples=100, deadline=None)
    @given(spec=_intervals)
    def test_episodes_independent(self, spec: list[tuple[int, float, float]]) -> None:
        """Filtering the input to one episode yields exactly that episode's survivors."""
        cands = _build(spec)
        full = {c.segment_id for c in nms_per_episode(cands)}
        for ep in range(5):
            own = [c for c in cands if c.segment.episode_id == ulid(ep)]
            alone = {c.segment_id for c in nms_per_episode(own)}
            assert alone == full & {c.segment_id for c in own}

    def test_different_episodes_never_suppress(self) -> None:
        cands = [mk(f"s{e}", e, 0.0, 2.0) for e in range(10)]
        assert ids(nms_per_episode(cands)) == [f"s{e}" for e in range(10)]


# --------------------------------------------------------------------------- similarity


class TestSimilarity:
    def test_identical_is_one(self) -> None:
        a = mk("A", 1, 0.0, 2.0, vectors=_full_vectors(0))
        assert candidate_similarity(a, a) == pytest.approx(1.0)

    def test_self_similarity_is_one_rendered_or_not(self) -> None:
        unrendered = mk("A", 1, 0.0, 2.0)  # fixture: no video embeddings
        assert candidate_similarity(unrendered, unrendered) == pytest.approx(1.0)
        wrist_only = mk("B", 1, 0.0, 2.0, vectors={"video_emb_wrist": [1.0, 2.0]})
        assert candidate_similarity(wrist_only, wrist_only) == pytest.approx(1.0)
        zero = mk("C", 1, 0.0, 2.0, vectors={"motion_sensor_emb_canonical": [0.0] * 8})
        assert candidate_similarity(zero, zero) == pytest.approx(1.0)  # zero-norm term excluded

    def test_rendered_vs_unrendered_compares_shared_terms_only(self) -> None:
        rendered = mk("R", 1, 0.0, 2.0, vectors=_full_vectors(0))
        unrendered = mk(
            "U",
            2,
            0.0,
            2.0,
            vectors={
                "video_emb_wrist": None,
                "video_emb_third_person": None,
                "motion_sensor_emb_canonical": _full_vectors(1)["motion_sensor_emb_canonical"],
            },
        )
        # comparable: params (.1+.1+.1+.05+.05 = .4, all equal -> 1.0) and motion (.3, orthogonal
        # -> 0). Wrist/third are not comparable and drop out of numerator and denominator:
        # (.4 * 1 + .3 * 0) / (.4 + .3) = 4/7
        assert candidate_similarity(rendered, unrendered) == pytest.approx(4.0 / 7.0)
        assert candidate_similarity(unrendered, rendered) == pytest.approx(4.0 / 7.0)
        # params-only config: the pair is exactly as similar as two identical-param candidates
        params_only = CandidateSimilarityConfig(w_video_wrist=0.0, w_video_third=0.0, w_motion=0.0)
        assert candidate_similarity(rendered, unrendered, params_only) == pytest.approx(1.0)

    def test_unrendered_pools_not_favoured_at_equal_parameters(self) -> None:
        def pool(rendered: bool) -> list[CandidatePayload]:
            vec = _full_vectors(0)
            if not rendered:
                vec = {**vec, "video_emb_wrist": None, "video_emb_third_person": None}
            other = _full_vectors(1)
            if not rendered:
                other = {**other, "video_emb_wrist": None, "video_emb_third_person": None}
            return [
                mk("A", 1, 0, 1, vectors=vec),
                mk("B", 2, 0, 1, vectors=vec),  # exact duplicate of A
                mk("C", 3, 0, 1, params={"robot_model": "other"}, vectors=other),
            ]

        scores = [1.0, 0.6, 0.5]
        for rendered in (True, False):
            p = pool(rendered)
            # a duplicate pair is maximally similar either way (1.0), never "less similar"
            assert candidate_similarity(p[0], p[1]) == pytest.approx(1.0)
            assert candidate_similarity(p[0], p[0]) == pytest.approx(1.0)
            # and MMR makes the same diversifying choice in both pools
            assert ids(mmr(p, lambda_=0.5, k=2, scores=scores)) == ["A", "C"]

    def test_hand_computed_params_only(self) -> None:
        cfg = CandidateSimilarityConfig(
            w_mass=1.0,
            w_friction=1.0,
            w_robot=1.0,
            w_task=0.0,
            w_ctrl=0.0,
            w_video_wrist=0.0,
            w_video_third=0.0,
            w_motion=0.0,
        )
        a = mk("A", 1, 0.0, 2.0, params={"object_mass_kg": 2.0, "surface_friction": 0.4})
        b = mk(
            "B",
            2,
            0.0,
            2.0,
            params={"object_mass_kg": 1.0, "surface_friction": 0.4, "robot_model": "other"},
        )
        # mass 1/2, friction 1, robot 0 -> (0.5 + 1 + 0) / 3
        assert candidate_similarity(a, b, cfg) == pytest.approx(0.5)

    def test_hand_computed_cosines(self) -> None:
        cfg = CandidateSimilarityConfig(
            w_mass=0.0,
            w_friction=0.0,
            w_robot=0.0,
            w_task=0.0,
            w_ctrl=0.0,
            w_video_wrist=1.0,
            w_video_third=1.0,
            w_motion=2.0,
        )
        a = mk(
            "A",
            1,
            0.0,
            2.0,
            vectors={
                "video_emb_wrist": [1.0, 0.0],
                "video_emb_third_person": None,
                "motion_sensor_emb_canonical": [1.0, 1.0],
            },
        )
        b = mk(
            "B",
            2,
            0.0,
            2.0,
            vectors={
                "video_emb_wrist": [1.0, 1.0],
                "video_emb_third_person": [1.0, 0.0],
                "motion_sensor_emb_canonical": [1.0, 0.0],
            },
        )
        # wrist cos = 1/sqrt2 (w 1), third absent on a -> not comparable, dropped from the
        # denominator, motion cos = 1/sqrt2 (w 2): (1/sqrt2 + 2/sqrt2) / (1 + 2) = 1/sqrt2
        expected = (1 / math.sqrt(2) + 2 / math.sqrt(2)) / 3.0
        assert candidate_similarity(a, b, cfg) == pytest.approx(expected)

    def test_absent_and_zero_vectors_never_nan(self) -> None:
        a = mk("A", 1, 0.0, 2.0, vectors={"motion_sensor_emb_canonical": [0.0, 0.0]})
        b = mk(
            "B",
            2,
            0.0,
            2.0,
            vectors={
                "video_emb_wrist": None,
                "video_emb_third_person": None,
                "motion_sensor_emb_canonical": [0.0, 0.0],
            },
        )
        s = candidate_similarity(a, b)
        assert math.isfinite(s) and 0.0 <= s <= 1.0

    def test_dimension_mismatch_and_negative_cosine_contribute_zero(self) -> None:
        cfg = CandidateSimilarityConfig(
            w_mass=0.0,
            w_friction=0.0,
            w_robot=0.0,
            w_task=0.0,
            w_ctrl=0.0,
            w_video_wrist=1.0,
            w_video_third=0.0,
            w_motion=1.0,
        )
        a = mk(
            "A",
            1,
            0.0,
            2.0,
            vectors={"video_emb_wrist": [1.0, 0.0], "motion_sensor_emb_canonical": [1.0, 0.0]},
        )
        b = mk(
            "B",
            2,
            0.0,
            2.0,
            vectors={
                "video_emb_wrist": [-1.0, 0.0],  # cos -1 -> 0
                "motion_sensor_emb_canonical": [1.0, 0.0, 0.0],  # dim mismatch -> 0
            },
        )
        assert candidate_similarity(a, b, cfg) == 0.0

    def test_symmetric(self) -> None:
        a = mk("A", 1, 0.0, 2.0, params={"object_mass_kg": 3.0})
        b = mk("B", 2, 0.0, 2.0, vectors={"video_emb_wrist": [0.2, 0.9]})
        assert candidate_similarity(a, b) == pytest.approx(candidate_similarity(b, a))

    def test_config_validation(self) -> None:
        with pytest.raises(ValueError):
            CandidateSimilarityConfig(w_mass=-1.0)
        zero = dict.fromkeys(
            (
                "w_mass",
                "w_friction",
                "w_robot",
                "w_task",
                "w_ctrl",
                "w_video_wrist",
                "w_video_third",
                "w_motion",
            ),
            0.0,
        )
        with pytest.raises(ValueError):
            CandidateSimilarityConfig(**zero)


# --------------------------------------------------------------------------- MMR


def _table_sim(table: dict[frozenset[str], float]) -> Any:
    def sim(a: CandidatePayload, b: CandidatePayload) -> float:
        if a.segment_id == b.segment_id:
            return 1.0
        return table[frozenset((a.segment_id, b.segment_id))]

    return sim


class TestMmr:
    def _crafted(self) -> tuple[list[CandidatePayload], list[float], Any]:
        cands = [mk("A", 1, 0, 1), mk("B", 2, 0, 1), mk("C", 3, 0, 1)]
        scores = [1.0, 0.9, 0.6]  # normalised: 1.0, 0.75, 0.0
        sim = _table_sim(
            {
                frozenset("AB"): 0.9,
                frozenset("AC"): 0.1,
                frozenset("BC"): 0.5,
            }
        )
        return cands, scores, sim

    def test_hand_computed_diversification(self) -> None:
        cands, scores, sim = self._crafted()
        # lambda .5, k 2: pick A (.5*1). then B: .5*.75 - .5*.9 = -.075 ; C: 0 - .5*.1 = -.05
        out = mmr(cands, lambda_=0.5, k=2, sim=sim, scores=scores)
        assert ids(out) == ["A", "C"]
        plain = cands[:2]

        def diversity(sel: list[CandidatePayload]) -> float:
            pair = [(a, b) for i, a in enumerate(sel) for b in sel[i + 1 :]]
            return sum(1 - sim(a, b) for a, b in pair) / len(pair)

        assert diversity(out) == pytest.approx(0.9)
        assert diversity(plain) == pytest.approx(0.1)
        assert diversity(out) > diversity(plain)

    def test_full_order_k3(self) -> None:
        cands, scores, sim = self._crafted()
        # after A, C: B = .5*.75 - .5*max(.9,.5) = -.075
        assert ids(mmr(cands, lambda_=0.5, k=3, sim=sim, scores=scores)) == ["A", "C", "B"]

    def test_lambda_one_preserves_order_without_renormalising(self) -> None:
        cands, _, sim = self._crafted()
        # scores deliberately not sorted and not in [0,1]: lambda == 1 returns the input order.
        out = mmr(cands, lambda_=1.0, k=3, sim=sim, scores=[5.0, 50.0, -3.0])
        assert ids(out) == ["A", "B", "C"]
        assert ids(mmr(cands, lambda_=1.0, k=2, sim=sim)) == ["A", "B"]

    def test_lambda_zero_is_max_dissimilarity(self) -> None:
        cands, scores, sim = self._crafted()
        # first pick: 0 * rel - 0 = 0 for all -> input order -> A; then C (sim .1) beats B (.9)
        assert ids(mmr(cands, lambda_=0.0, k=3, sim=sim, scores=scores)) == ["A", "C", "B"]

    def test_k_honoured_and_edges(self) -> None:
        cands, scores, sim = self._crafted()
        assert mmr(cands, lambda_=0.6, k=0, sim=sim) == []
        assert len(mmr(cands, lambda_=0.6, k=2, sim=sim, scores=scores)) == 2
        assert len(mmr(cands, lambda_=0.6, k=99, sim=sim, scores=scores)) == 3
        assert mmr([], lambda_=0.6, k=5) == []
        with pytest.raises(ValueError):
            mmr(cands, lambda_=0.6, k=-1)

    def test_constant_scores_normalise_to_one_and_tie_break_by_input_order(self) -> None:
        cands = [mk(f"s{i}", i, 0, 1) for i in range(3)]

        def zero_sim(a: CandidatePayload, b: CandidatePayload) -> float:
            return 0.0

        assert ids(mmr(cands, lambda_=0.5, k=3, sim=zero_sim, scores=[2.0, 2.0, 2.0])) == [
            "s0",
            "s1",
            "s2",
        ]

    def test_rank_based_relevance_when_no_scores(self) -> None:
        cands, _, sim = self._crafted()
        # relevance 1, .5, 0 -> B: .5*.5 - .45 = -.2 ; C: 0 - .05 = -.05 -> C
        assert ids(mmr(cands, lambda_=0.5, k=2, sim=sim)) == ["A", "C"]

    def test_default_sim_diversifies_across_parameters(self) -> None:
        # A and B: same params, same vectors. C: other robot/task/mass, orthogonal vectors.
        a = mk("A", 1, 0, 1, vectors=_full_vectors(0))
        b = mk("B", 2, 0, 1, vectors=_full_vectors(0))
        c = mk(
            "C",
            3,
            0,
            1,
            params={"robot_model": "other", "task_type": "other", "object_mass_kg": 0.2},
            vectors=_full_vectors(1),
        )
        # hand computed (all 8 terms comparable, weights sum to 1): sim(A,B) = 1.0 ;
        # sim(A,C) = .1*(0.2/2.4) + .1*1 + 0 + 0 + .05*1 + 0 (orthogonal vectors) = 0.15833
        assert candidate_similarity(a, b) == pytest.approx(1.0)
        assert candidate_similarity(a, c) == pytest.approx(0.1 * (0.2 / 2.4) + 0.15)
        scores = [1.0, 0.6, 0.5]  # normalised 1.0, 0.2, 0.0
        # lambda .5: B = .5*.2 - .5*1.0 = -.4 ; C = 0 - .5*.15833 = -.0792 -> C
        assert ids(mmr([a, b, c], lambda_=0.5, k=2, scores=scores)) == ["A", "C"]
        assert ids(mmr([a, b, c], lambda_=1.0, k=2, scores=scores)) == ["A", "B"]

    def test_invalid_args(self) -> None:
        cands, _, sim = self._crafted()
        for bad in (-0.1, 1.5, math.nan):
            with pytest.raises(ValueError):
                mmr(cands, lambda_=bad, k=1, sim=sim)
        with pytest.raises(ValueError):
            mmr(cands, lambda_=0.5, k=1, sim=sim, scores=[1.0])  # wrong length
        with pytest.raises(ValueError):
            mmr(cands, lambda_=0.5, k=1, sim=sim, scores=[1.0, math.nan, 0.0])

    @settings(max_examples=100, deadline=None)
    @given(
        n=st.integers(0, 12),
        k=st.integers(0, 15),
        lam=st.floats(0.0, 1.0),
        seed=st.integers(0, 1000),
    )
    def test_deterministic_k_honoured_unique(self, n: int, k: int, lam: float, seed: int) -> None:
        cands = [
            mk(
                f"s{i}",
                i,
                0,
                1,
                params={"object_mass_kg": 0.1 + ((i * 7 + seed) % 13)},
            )
            for i in range(n)
        ]
        scores = [float((i * 31 + seed) % 17) for i in range(n)]
        first = mmr(cands, lambda_=lam, k=k, scores=scores)
        second = mmr(cands, lambda_=lam, k=k, scores=scores)
        assert ids(first) == ids(second)
        assert len(first) == min(k, n)
        assert len(set(ids(first))) == len(first)
        assert set(ids(first)) <= set(ids(cands))

    @settings(max_examples=60, deadline=None)
    @given(n=st.integers(0, 15), k=st.integers(0, 20))
    def test_lambda_one_is_prefix(self, n: int, k: int) -> None:
        cands = [mk(f"s{i}", i, 0, 1) for i in range(n)]
        assert ids(mmr(cands, lambda_=1.0, k=k)) == ids(cands)[:k]


# --------------------------------------------------------------------------- review gaps (RV-2)


def _sparse_sim(table: dict[frozenset[str], float]) -> Any:
    def sim(a: CandidatePayload, b: CandidatePayload) -> float:
        return table.get(frozenset((a.segment_id, b.segment_id)), 0.0)

    return sim


class TestMmrGaps:
    def test_penalty_is_the_max_over_ALL_selected_not_the_last_pick(self) -> None:
        # rel (min-max of 1, .6, .55, 0) = 1, .6, .55, 0 ; lambda .5 ; only sim(A, C) = .9
        #   pick A. B: .3 ; C: .275 - .5 * .9 = -.175 ; D: 0          -> B
        #   pick B (sim(C, B) = 0 must NOT replace C's .9 from A). C: -.175 ; D: 0 -> D
        #   pick D, then C: so the order is A, B, D, C. "Last pick wins" would pick C third.
        cands = [mk("A", 1, 0, 1), mk("B", 2, 0, 1), mk("C", 3, 0, 1), mk("D", 4, 0, 1)]
        sim = _sparse_sim({frozenset("AC"): 0.9})
        out = mmr(cands, lambda_=0.5, k=3, sim=sim, scores=[1.0, 0.6, 0.55, 0.0])
        assert ids(out) == ["A", "B", "D"]
        assert ids(mmr(cands, lambda_=0.5, k=4, sim=sim, scores=[1.0, 0.6, 0.55, 0.0])) == [
            "A",
            "B",
            "D",
            "C",
        ]

    def test_postprocess_uses_the_given_scores_not_rank_relevance(self) -> None:
        # three episodes (no NMS), scores 1.0 / .99 / 0.0 -> relevance 1 / .99 / 0 ; sim(A, B) = .8
        #   lambda .5, k 2: B = .495 - .4 = .095 beats C = 0 -> [A, B]
        #   rank-based relevance (1 / .5 / 0) would give B = .25 - .4 < 0 -> [A, C]
        cands = [mk("A", 1, 0, 1), mk("B", 2, 0, 1), mk("C", 3, 0, 1)]
        sim = _sparse_sim({frozenset("AB"): 0.8})
        scores = {"A": 1.0, "B": 0.99, "C": 0.0}
        res = postprocess_detailed(cands, mmr_lambda=0.5, k=2, scores=scores, sim=sim)
        assert res.displayed_ids == ("A", "B")
        no_scores = postprocess_detailed(cands, mmr_lambda=0.5, k=2, sim=sim)
        assert no_scores.displayed_ids == ("A", "C")  # the rank-based fallback differs

    def test_scores_are_aligned_by_segment_id_after_nms(self) -> None:
        # B is NMS-suppressed: the survivors' scores must come from the mapping by id
        cands = [mk("A", 1, 0.0, 2.0), mk("B", 1, 0.0, 2.0), mk("C", 2, 0, 1), mk("D", 3, 0, 1)]
        sim = _sparse_sim({frozenset("AC"): 0.8})
        scores = {"A": 1.0, "B": 0.95, "C": 0.9, "D": 0.0}
        # survivors A, C, D -> relevance 1, .9, 0 ; C = .45 - .4 = .05 beats D = 0
        res = postprocess_detailed(cands, mmr_lambda=0.5, k=2, scores=scores, sim=sim)
        assert res.displayed_ids == ("A", "C")


class TestSimilarityGaps:
    _ONLY: ClassVar[dict[str, float]] = {
        "w_mass": 0.0,
        "w_friction": 0.0,
        "w_robot": 0.0,
        "w_task": 0.0,
        "w_ctrl": 0.0,
        "w_video_wrist": 0.0,
        "w_video_third": 0.0,
        "w_motion": 0.0,
    }

    def test_two_zeros_are_identical_so_self_similarity_is_one(self) -> None:
        zero = {"object_mass_kg": 0.0, "surface_friction": 0.0}
        a, b = mk("A", 1, 0, 2, params=zero), mk("B", 2, 0, 2, params=zero)
        mass = CandidateSimilarityConfig(**{**self._ONLY, "w_mass": 1.0})
        friction = CandidateSimilarityConfig(**{**self._ONLY, "w_friction": 1.0})
        assert candidate_similarity(a, b, mass) == 1.0
        assert candidate_similarity(a, b, friction) == 1.0
        assert candidate_similarity(a, a) == pytest.approx(1.0)  # default weights, zero params
        positive = mk("P", 3, 0, 2, params={"object_mass_kg": 2.0})
        assert candidate_similarity(a, positive, mass) == 0.0  # one zero: ratio 0

    def test_negative_cosine_is_clipped_to_zero_before_it_is_averaged(self) -> None:
        # wrist cos = -1 (clipped to 0), motion cos = +1, equal weights: (0 + 1) / 2 = .5,
        # NOT (-1 + 1) / 2 = 0 (the final clamp of the mean cannot hide a missing term clip)
        cfg = CandidateSimilarityConfig(**{**self._ONLY, "w_video_wrist": 1.0, "w_motion": 1.0})
        a = mk(
            "A",
            1,
            0,
            2,
            vectors={"video_emb_wrist": [1.0, 0.0], "motion_sensor_emb_canonical": [1.0, 0.0]},
        )
        b = mk(
            "B",
            2,
            0,
            2,
            vectors={"video_emb_wrist": [-1.0, 0.0], "motion_sensor_emb_canonical": [1.0, 0.0]},
        )
        assert candidate_similarity(a, b, cfg) == pytest.approx(0.5)
        assert candidate_similarity(b, a, cfg) == pytest.approx(0.5)


class TestNmsReportGaps:
    def test_suppressed_by_the_highest_ranked_overlapping_kept_peer(self) -> None:
        # A [0,2] and C [1.6,3.6] are both kept (IoU .11). B [1,3] overlaps A (1/3 > .3) and C
        # (IoU .54, the LARGER one): the report names A, the first (best-ranked) kept peer.
        cands = [mk("A", 1, 0.0, 2.0), mk("C", 1, 1.6, 3.6), mk("B", 1, 1.0, 3.0)]
        res = postprocess_detailed(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=10)
        assert res.displayed_ids == ("A", "C")
        (dropped,) = res.suppressed
        assert dropped.segment_id == "B" and dropped.reason == "nms_overlap"
        assert dropped.by_segment_id == "A"
        assert dropped.iou == pytest.approx(1.0 / 3.0)


# --------------------------------------------------------------------------- postprocess


class TestPostprocess:
    def test_nms_always_runs_even_with_lambda_one(self) -> None:
        cands = [mk("A", 1, 0.0, 2.0), mk("B", 1, 0.5, 2.5), mk("C", 2, 0.0, 2.0)]
        out = postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=10)
        assert ids(out) == ["A", "C"]

    def test_top_k_applied_after_nms(self) -> None:
        # Top-2 BEFORE nms would be [A, B] -> A only; after NMS it is [A, C].
        cands = [mk("A", 1, 0.0, 2.0), mk("B", 1, 0.5, 2.5), mk("C", 2, 0.0, 2.0)]
        assert ids(postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=2)) == ["A", "C"]
        assert ids(postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=1)) == ["A"]

    def test_mmr_runs_only_below_one(self) -> None:
        cands = [
            mk("A", 1, 0, 1, vectors=_full_vectors(0)),
            mk("B", 2, 0, 1, vectors=_full_vectors(0)),
            mk(
                "C",
                3,
                0,
                1,
                params={"robot_model": "other", "task_type": "other", "object_mass_kg": 9.0},
                vectors=_full_vectors(1),
            ),
        ]
        scores = {"A": 1.0, "B": 0.6, "C": 0.5}
        same = postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=2, scores=scores)
        div = postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=0.5, k=2, scores=scores)
        assert ids(same) == ["A", "B"]
        assert ids(div) == ["A", "C"]

    def test_scores_normalised_after_nms(self) -> None:
        # B is suppressed; the remaining A, C are normalised among themselves.
        cands = [mk("A", 1, 0.0, 2.0), mk("B", 1, 0.0, 2.0), mk("C", 2, 0.0, 2.0)]
        out = postprocess(
            cands,
            nms_iou_threshold=0.3,
            mmr_lambda=0.5,
            k=2,
            scores={"A": 10.0, "B": 9.0, "C": 5.0},
        )
        assert ids(out) == ["A", "C"]

    def test_missing_score_raises(self) -> None:
        cands = [mk("A", 1, 0, 1), mk("B", 2, 0, 1)]
        with pytest.raises(ValueError):
            postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=0.5, k=2, scores={"A": 1.0})

    def test_report_records_reasons(self) -> None:
        cands = [
            mk("A", 1, 0.0, 2.0),
            mk("B", 1, 0.5, 2.5),
            mk("C", 2, 0.0, 2.0),
            mk("D", 3, 0.0, 2.0),
        ]
        res = postprocess_detailed(cands, nms_iou_threshold=0.3, mmr_lambda=1.0, k=2)
        assert ids(list(res.candidates)) == ["A", "C"]
        assert res.displayed_ids == ("A", "C")
        by_id = {s.segment_id: s for s in res.suppressed}
        assert set(by_id) == {"B", "D"}
        assert by_id["B"].reason == "nms_overlap"
        assert by_id["B"].by_segment_id == "A"
        assert by_id["B"].iou == pytest.approx(0.6)
        assert by_id["D"].reason == "top_k"
        assert by_id["D"].by_segment_id is None

    def test_report_mmr_not_selected(self) -> None:
        cands = [mk(f"s{i}", i, 0, 1) for i in range(4)]
        res = postprocess_detailed(cands, nms_iou_threshold=0.3, mmr_lambda=0.5, k=2)
        assert len(res.candidates) == 2
        assert {s.reason for s in res.suppressed} == {"mmr_not_selected"}
        assert len(res.suppressed) == 2

    def test_invalid_args(self) -> None:
        with pytest.raises(ValueError):
            postprocess([], nms_iou_threshold=0.3, mmr_lambda=1.5, k=1)
        with pytest.raises(ValueError):
            postprocess([], nms_iou_threshold=2.0, mmr_lambda=1.0, k=1)
        with pytest.raises(ValueError):
            postprocess([], nms_iou_threshold=0.3, mmr_lambda=1.0, k=-1)

    @settings(max_examples=100, deadline=None)
    @given(spec=_intervals, k=st.integers(0, 50), lam=st.sampled_from([1.0, 0.6]))
    def test_never_returns_same_episode_overlap(
        self, spec: list[tuple[int, float, float]], k: int, lam: float
    ) -> None:
        cands = _build(spec)
        out = postprocess(cands, nms_iou_threshold=0.3, mmr_lambda=lam, k=k)
        assert len(out) <= k
        for i, a in enumerate(out):
            for b in out[i + 1 :]:
                if a.segment.episode_id == b.segment.episode_id:
                    assert (
                        temporal_iou(
                            a.segment.start_sec,
                            a.segment.end_sec,
                            b.segment.start_sec,
                            b.segment.end_sec,
                        )
                        <= 0.3
                    )
