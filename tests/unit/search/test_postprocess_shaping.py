"""Result shaping in ``search/postprocess.py`` (ADR-0021 D-9; CLAUDE.md 4.6, invariant 7).

Order under test: per-episode Temporal IoU NMS (mandatory, first) -> display filters (episode
exclusion, later the vary predicates) -> selection under the per-episode cap (rank walk at
``mmr_lambda == 1``, the greedy MMR loop below 1) -> top-K. Defaults (no cap, no display filter)
must reproduce the pre-shaping output byte for byte; that is pinned against a digest captured
from the code before the change (``_GOLDEN_SHA256``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from robosearch.schemas import CandidatePayload, SegmentDocument, TsMatch
from robosearch.search.postprocess import (
    DisplayFilter,
    PostprocessResult,
    exclude_episode_filter,
    matched_interval_key,
    mmr,
    nms_per_episode,
    postprocess,
    postprocess_detailed,
    segment_interval_key,
)
from tests.p6_fixtures import make_p6_segment, p6_episodes

# --------------------------------------------------------------------------- fixture pool


def _payload(doc: SegmentDocument, score: float, *, with_match: bool) -> CandidatePayload:
    match = None
    if with_match:
        match = TsMatch(
            distance=0.1,
            match_start_sec=doc.start_sec + 0.25,
            match_end_sec=doc.start_sec + 1.25,
            channel_distances={"total_normal_force_n": 0.1},
            xcorr_peak={"total_normal_force_n": 0.5},
        )
    return CandidatePayload(segment=doc, rrf_score=score, ts_match=match)


def golden_pool() -> list[CandidatePayload]:
    """A deterministic best-first pool over the Phase 6 fixture episodes.

    Per episode the segment indices 0, 1, 4, 5, 8 (starts 0.0, 0.5, 2.0, 2.5, 4.0 s): pairs
    (0, 1) and (4, 5) overlap above the NMS threshold, 0 / 4 / 8 do not, so NMS leaves up to
    three segments per episode and the cap has work to do. The order is a sha256 permutation
    (interleaving episodes); scores descend strictly with the order.
    """
    docs = [make_p6_segment(ep, i) for ep in p6_episodes() for i in (0, 1, 4, 5, 8)]
    docs.sort(key=lambda d: hashlib.sha256(d.segment_id.encode()).hexdigest())
    n = len(docs)
    return [
        _payload(
            d, 1.0 - i / n, with_match=hashlib.sha256(d.segment_id.encode()).digest()[0] % 3 == 0
        )
        for i, d in enumerate(docs)
    ]


GOLDEN_CASES: tuple[dict[str, Any], ...] = (
    {"mmr_lambda": 1.0, "k": 10, "key": "segment", "thr": 0.3},
    {"mmr_lambda": 1.0, "k": 1000, "key": "segment", "thr": 0.3},
    {"mmr_lambda": 1.0, "k": 20, "key": "matched", "thr": 0.3},
    {"mmr_lambda": 0.6, "k": 20, "key": "segment", "thr": 0.3},
    {"mmr_lambda": 0.2, "k": 50, "key": "segment", "thr": 0.3},
    {"mmr_lambda": 0.6, "k": 15, "key": "matched", "thr": 0.5},
    {"mmr_lambda": 1.0, "k": 0, "key": "segment", "thr": 0.3},
)


def _case_kwargs(case: dict[str, Any], pool: Sequence[CandidatePayload]) -> dict[str, Any]:
    return {
        "nms_iou_threshold": case["thr"],
        "mmr_lambda": case["mmr_lambda"],
        "k": case["k"],
        "scores": {c.segment_id: c.rrf_score for c in pool},
        "nms_key": matched_interval_key if case["key"] == "matched" else segment_interval_key,
    }


def result_record(res: PostprocessResult) -> dict[str, Any]:
    return {
        "displayed": list(res.displayed_ids),
        "suppressed": [
            [s.segment_id, s.reason, s.by_segment_id, None if s.iou is None else repr(s.iou)]
            for s in res.suppressed
        ],
    }


def golden_digest() -> str:
    pool = golden_pool()
    records = [
        result_record(postprocess_detailed(pool, **_case_kwargs(c, pool))) for c in GOLDEN_CASES
    ]
    blob = json.dumps(records, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


_GOLDEN_SHA256 = "d5a454942d8b15bffa3103664c16eb9e645ee0c2a536ff772441eb16880736fd"
"""``golden_digest()`` computed with the pre-shaping ``postprocess.py`` (2026-12-05, before
P6-C4 changed it). A change here means the default path no longer reproduces today's output."""


# --------------------------------------------------------------------------- helpers

_EPISODES = tuple(f"01JF6P6Z0000000000000000{i:02d}" for i in range(8))


def mk(seg_id: str, episode: int, start: float, *, length: float = 2.0) -> CandidatePayload:
    """A candidate of episode ``episode`` covering ``[start, start + length]``."""
    base = make_p6_segment(p6_episodes()[0], 0)
    seg = base.model_copy(
        update={
            "segment_id": seg_id,
            "episode_id": _EPISODES[episode],
            "start_sec": start,
            "end_sec": start + length,
        }
    )
    return CandidatePayload(segment=seg)


def ids(cands: Sequence[CandidatePayload]) -> list[str]:
    return [c.segment_id for c in cands]


def per_episode(cands: Sequence[CandidatePayload]) -> Counter[str]:
    return Counter(c.segment.episode_id for c in cands)


def reasons(res: PostprocessResult) -> dict[str, str]:
    return {s.segment_id: s.reason for s in res.suppressed}


# --------------------------------------------------------------------------- defaults


class TestDefaultsUnchanged:
    def test_golden_digest_equals_the_pre_shaping_code(self) -> None:
        assert golden_digest() == _GOLDEN_SHA256

    @pytest.mark.parametrize("case", GOLDEN_CASES)
    def test_explicit_defaults_equal_implicit(self, case: dict[str, Any]) -> None:
        pool = golden_pool()
        kwargs = _case_kwargs(case, pool)
        implicit = postprocess_detailed(pool, **kwargs)
        explicit = postprocess_detailed(pool, **kwargs, display_filters=(), max_per_episode=None)
        assert result_record(explicit) == result_record(implicit)
        assert ids(postprocess(pool, **kwargs, max_per_episode=None)) == list(
            implicit.displayed_ids
        )

    def test_a_cap_no_episode_can_reach_changes_nothing(self) -> None:
        pool = golden_pool()
        for case in GOLDEN_CASES:
            kwargs = _case_kwargs(case, pool)
            capped = postprocess_detailed(pool, **kwargs, max_per_episode=1000)
            assert result_record(capped) == result_record(postprocess_detailed(pool, **kwargs))

    def test_mmr_without_cap_is_unchanged(self) -> None:
        pool = nms_per_episode(golden_pool())
        scores = [c.rrf_score for c in pool]
        assert ids(mmr(pool, lambda_=0.6, k=20, scores=scores, max_per_episode=None)) == ids(
            mmr(pool, lambda_=0.6, k=20, scores=scores)
        )


# --------------------------------------------------------------------------- the cap


class TestEpisodeCap:
    @pytest.mark.parametrize("cap", [1, 2])
    @pytest.mark.parametrize("case", GOLDEN_CASES)
    def test_cap_holds_on_the_fixture_pool(self, cap: int, case: dict[str, Any]) -> None:
        pool = golden_pool()
        res = postprocess_detailed(pool, **_case_kwargs(case, pool), max_per_episode=cap)
        counts = per_episode(res.candidates)
        assert all(n <= cap for n in counts.values())
        if cap == 1:
            assert len(counts) == len(res.candidates)  # distinct episodes == number of hits
        assert len(res.candidates) <= case["k"]

    def test_nms_runs_before_the_cap(self) -> None:
        # a1 overlaps a0 (IoU 0.6). Capping first would pick a0, a1 and NMS would then drop a1,
        # leaving one hit of A; NMS first drops a1 and the cap of 2 admits a2.
        a0, a1, a2 = mk("a0", 0, 0.0), mk("a1", 0, 0.5), mk("a2", 0, 4.0)
        b0 = mk("b0", 1, 0.0)
        res = postprocess_detailed([a0, a1, b0, a2], k=10, max_per_episode=2)
        assert list(res.displayed_ids) == ["a0", "b0", "a2"]
        assert reasons(res) == {"a1": "nms_overlap"}

    def test_rank_walk_skips_full_episodes_and_does_not_back_fill(self) -> None:
        pool = [
            mk("a0", 0, 0.0),
            mk("a1", 0, 4.0),
            mk("a2", 0, 8.0),
            mk("b0", 1, 0.0),
            mk("b1", 1, 4.0),
            mk("c0", 2, 0.0),
        ]
        res = postprocess_detailed(pool, k=10, max_per_episode=1)
        assert list(res.displayed_ids) == ["a0", "b0", "c0"]  # fewer than k: no back-fill
        assert reasons(res) == {"a1": "episode_cap", "a2": "episode_cap", "b1": "episode_cap"}

    def test_after_k_is_filled_the_rest_is_top_k(self) -> None:
        pool = [mk("a0", 0, 0.0), mk("a1", 0, 4.0), mk("b0", 1, 0.0), mk("b1", 1, 4.0)]
        res = postprocess_detailed(pool, k=2, max_per_episode=1)
        assert list(res.displayed_ids) == ["a0", "b0"]
        assert reasons(res) == {"a1": "episode_cap", "b1": "top_k"}
        assert [s.segment_id for s in res.suppressed] == ["a1", "b1"]  # input order

    def test_mmr_skips_full_episodes(self) -> None:
        pool = [
            mk("a0", 0, 0.0),
            mk("a1", 0, 4.0),
            mk("b0", 1, 0.0),
            mk("a2", 0, 8.0),
            mk("c0", 2, 0.0),
        ]
        scores = {c.segment_id: 1.0 - 0.1 * i for i, c in enumerate(pool)}
        res = postprocess_detailed(pool, k=10, mmr_lambda=0.5, scores=scores, max_per_episode=1)
        assert sorted(res.displayed_ids) == ["a0", "b0", "c0"]
        assert res.displayed_ids[0] == "a0"
        assert reasons(res) == {"a1": "episode_cap", "a2": "episode_cap"}
        # the public mmr agrees with the detailed selection
        assert ids(
            mmr(pool, lambda_=0.5, k=10, scores=list(scores.values()), max_per_episode=1)
        ) == list(res.displayed_ids)

    def test_mmr_leftovers_after_k_are_mmr_not_selected(self) -> None:
        pool = [mk("a0", 0, 0.0), mk("a1", 0, 4.0), mk("b0", 1, 0.0), mk("c0", 2, 0.0)]
        res = postprocess_detailed(pool, k=1, mmr_lambda=0.5, max_per_episode=1)
        assert list(res.displayed_ids) == ["a0"]
        assert set(reasons(res).values()) == {"mmr_not_selected"}

    def test_mmr_lambda_one_with_cap_is_the_rank_walk(self) -> None:
        pool = [mk("a0", 0, 0.0), mk("a1", 0, 4.0), mk("b0", 1, 0.0)]
        assert ids(mmr(pool, lambda_=1.0, k=5, max_per_episode=1)) == ["a0", "b0"]

    @pytest.mark.parametrize("bad", [0, -1, True])
    def test_invalid_cap_raises(self, bad: int) -> None:
        pool = [mk("a0", 0, 0.0)]
        with pytest.raises(ValueError, match="max_per_episode"):
            postprocess_detailed(pool, k=1, max_per_episode=bad)
        with pytest.raises(ValueError, match="max_per_episode"):
            mmr(pool, lambda_=0.5, k=1, max_per_episode=bad)

    def test_input_not_mutated(self) -> None:
        pool = golden_pool()
        before = [c.model_dump_json() for c in pool]
        postprocess_detailed(
            pool,
            k=10,
            mmr_lambda=0.4,
            max_per_episode=1,
            display_filters=(exclude_episode_filter(pool[0].segment.episode_id),),
        )
        assert [c.model_dump_json() for c in pool] == before


# --------------------------------------------------------------------------- display filters


class TestDisplayFilters:
    def test_exclude_episode_hides_every_segment_of_that_episode(self) -> None:
        pool = golden_pool()
        seed_episode = pool[3].segment.episode_id
        res = postprocess_detailed(
            pool, k=1000, display_filters=(exclude_episode_filter(seed_episode),)
        )
        assert all(c.segment.episode_id != seed_episode for c in res.candidates)
        hidden = [s for s in res.suppressed if s.reason == "same_episode"]
        assert hidden  # the episode had NMS survivors
        by_id = {c.segment_id: c for c in pool}
        assert all(by_id[s.segment_id].segment.episode_id == seed_episode for s in hidden)
        # NMS ran first: the seed episode's overlapping segments are reported as nms_overlap
        unfiltered = postprocess_detailed(pool, k=1000)
        survivors_of_seed = {
            c.segment_id for c in unfiltered.candidates if c.segment.episode_id == seed_episode
        }
        assert {s.segment_id for s in hidden} == survivors_of_seed
        assert list(res.displayed_ids) == [
            i for i in unfiltered.displayed_ids if i not in survivors_of_seed
        ]

    def test_first_rejecting_filter_names_the_reason_and_report_order(self) -> None:
        pool = [
            mk("a0", 0, 0.0),
            mk("a1", 0, 0.5),  # NMS drop
            mk("b0", 1, 0.0),
            mk("c0", 2, 0.0),
            mk("c1", 2, 4.0),
        ]
        first = DisplayFilter(reason="same_episode", keep=lambda c: c.segment_id != "b0")
        second = DisplayFilter(
            reason="episode_cap", keep=lambda c: c.segment_id not in {"b0", "c1"}
        )
        res = postprocess_detailed(pool, k=1, display_filters=(first, second))
        assert list(res.displayed_ids) == ["a0"]
        assert [(s.segment_id, s.reason) for s in res.suppressed] == [
            ("a1", "nms_overlap"),
            ("b0", "same_episode"),
            ("c1", "episode_cap"),
            ("c0", "top_k"),
        ]

    def test_predicates_see_only_nms_survivors(self) -> None:
        seen: list[str] = []

        def keep(c: CandidatePayload) -> bool:
            seen.append(c.segment_id)
            return True

        pool = [mk("a0", 0, 0.0), mk("a1", 0, 0.5), mk("b0", 1, 0.0)]
        postprocess_detailed(pool, k=1, display_filters=(DisplayFilter("same_episode", keep),))
        assert seen == ["a0", "b0"]

    def test_missing_scores_of_hidden_candidates_are_not_required(self) -> None:
        pool = [mk("a0", 0, 0.0), mk("b0", 1, 0.0), mk("c0", 2, 0.0)]
        res = postprocess_detailed(
            pool,
            k=3,
            mmr_lambda=0.5,
            scores={"a0": 1.0, "c0": 0.5},
            display_filters=(exclude_episode_filter(_EPISODES[1]),),
        )
        assert list(res.displayed_ids) == ["a0", "c0"]


# --------------------------------------------------------------------------- properties


@st.composite
def pools(draw: st.DrawFn) -> list[CandidatePayload]:
    n = draw(st.integers(0, 40))
    out: list[CandidatePayload] = []
    for i in range(n):
        episode = draw(st.integers(0, 5))
        start = draw(st.integers(0, 24)) * 0.5
        out.append(mk(f"s{i:03d}", episode, start))
    return out


class TestShapingProperties:
    @settings(max_examples=150, deadline=None)
    @given(
        pool=pools(),
        cap=st.one_of(st.none(), st.integers(1, 3)),
        lam=st.sampled_from([1.0, 0.7, 0.3, 0.0]),
        k=st.integers(0, 30),
        excluded=st.one_of(st.none(), st.integers(0, 5)),
    )
    def test_invariants(
        self,
        pool: list[CandidatePayload],
        cap: int | None,
        lam: float,
        k: int,
        excluded: int | None,
    ) -> None:
        filters = () if excluded is None else (exclude_episode_filter(_EPISODES[excluded]),)
        res = postprocess_detailed(
            pool, k=k, mmr_lambda=lam, max_per_episode=cap, display_filters=filters
        )
        shown = list(res.candidates)
        survivors = nms_per_episode(pool)
        survivor_ids = set(ids(survivors))
        # NMS first: every displayed hit survived NMS, and every NMS drop is reported as such
        assert set(ids(shown)) <= survivor_ids
        nms_dropped = {s.segment_id for s in res.suppressed if s.reason == "nms_overlap"}
        assert nms_dropped == set(ids(pool)) - survivor_ids
        # partition: displayed + suppressed = input, each exactly once
        all_ids = ids(shown) + [s.segment_id for s in res.suppressed]
        assert sorted(all_ids) == sorted(ids(pool))
        assert len(shown) <= k
        counts = per_episode(shown)
        if cap is not None:
            assert all(v <= cap for v in counts.values())
        if excluded is not None:
            assert _EPISODES[excluded] not in counts
        # maximal: fewer than k shown only if every eligible survivor's episode is full
        eligible = [
            c for c in survivors if excluded is None or c.segment.episode_id != _EPISODES[excluded]
        ]
        if len(shown) < k:
            for c in eligible:
                if c.segment_id not in set(ids(shown)):
                    assert cap is not None and counts[c.segment.episode_id] == cap
        # an episode_cap drop really belongs to a full episode
        by_id = {c.segment_id: c for c in pool}
        for s in res.suppressed:
            if s.reason == "episode_cap":
                assert cap is not None
                assert counts[by_id[s.segment_id].segment.episode_id] == cap
        # at lambda 1 the result is the rank walk over the eligible survivors
        if lam == 1.0:
            expected: list[str] = []
            seen: Counter[str] = Counter()
            for c in eligible:
                if len(expected) >= k:
                    break
                if cap is not None and seen[c.segment.episode_id] >= cap:
                    continue
                seen[c.segment.episode_id] += 1
                expected.append(c.segment_id)
            assert ids(shown) == expected

    @settings(max_examples=60, deadline=None)
    @given(pool=pools(), lam=st.sampled_from([1.0, 0.5]), k=st.integers(0, 30))
    def test_no_shaping_equals_plain_postprocess(
        self, pool: list[CandidatePayload], lam: float, k: int
    ) -> None:
        plain = postprocess_detailed(pool, k=k, mmr_lambda=lam)
        shaped = postprocess_detailed(
            pool, k=k, mmr_lambda=lam, max_per_episode=None, display_filters=()
        )
        assert result_record(shaped) == result_record(plain)

    @settings(max_examples=60, deadline=None)
    @given(pool=pools(), lam=st.sampled_from([1.0, 0.5]), k=st.integers(1, 30))
    def test_cap_one_and_two_on_top_k(
        self, pool: list[CandidatePayload], lam: float, k: int
    ) -> None:
        one = postprocess_detailed(pool, k=k, mmr_lambda=lam, max_per_episode=1)
        assert len({c.segment.episode_id for c in one.candidates}) == len(one.candidates)
        two = postprocess_detailed(pool, k=k, mmr_lambda=lam, max_per_episode=2)
        assert max(per_episode(two.candidates).values(), default=0) <= 2
