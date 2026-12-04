"""The random null family (ADR-0019 D-3): the score of (query, segment) under member ``k`` is the
first 8 bytes, big endian, of ``sha256(f"{30000 + k}|{query_id}|{segment_id}")``."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from robosearch.ltr._nulls import (
    RANDOM_SEED_BASE,
    NullSpec,
    random_score,
    random_score_u64,
    random_scores,
)

pytestmark = pytest.mark.unit


def _reference(seed: int, query_id: str, segment_id: str) -> int:
    digest = hashlib.sha256(f"{seed}|{query_id}|{segment_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def test_the_formula_matches_an_independent_computation() -> None:
    assert RANDOM_SEED_BASE == 30000
    for k in (0, 1, 50, 98):
        for pair in (("t1-sa-0123", "EP:sliding_2s:0001"), ("q", "s"), ("日本語", "セグメント")):
            seed = 30000 + k
            assert random_score_u64(seed, *pair) == _reference(seed, *pair)


def test_known_values() -> None:
    # pinned literals: the first 8 bytes of sha256("30000|q1|s1") are eb71c9b58c909357 and those of
    # sha256("30098|q1|s1") are 2da82656db54360c
    assert random_score_u64(30000, "q1", "s1") == 0xEB71C9B58C909357 == 16965563052865917783
    assert random_score_u64(30098, "q1", "s1") == 0x2DA82656DB54360C == 3289921682282919436
    assert random_score(30000, "q1", "s1") == pytest.approx(0.9197, abs=1e-4)
    assert random_score(30098, "q1", "s1") == pytest.approx(0.17835, abs=1e-4)


def test_the_scaled_score_is_in_the_unit_interval_and_order_preserving() -> None:
    pairs = [("q", f"s{i}") for i in range(200)]
    ints = [random_score_u64(30003, q, s) for q, s in pairs]
    floats = [random_score(30003, q, s) for q, s in pairs]
    assert all(0.0 <= f <= 1.0 for f in floats)
    assert np.array_equal(np.argsort(ints, kind="stable"), np.argsort(floats, kind="stable"))
    for i, f in zip(ints, floats, strict=True):
        assert f == i / 2**64


def test_members_differ_and_every_call_is_deterministic() -> None:
    a = random_scores(30000, [("q", "a"), ("q", "b"), ("q", "c")])
    b = random_scores(30000, [("q", "a"), ("q", "b"), ("q", "c")])
    c = random_scores(30001, [("q", "a"), ("q", "b"), ("q", "c")])
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.dtype == np.float64 and a.shape == (3,)
    # the score of a pair does not depend on the other pairs of the list
    assert a[1] == random_score(30000, "q", "b")


def test_the_spec_names_the_member_seeds() -> None:
    spec = NullSpec()
    assert list(spec.random_seeds) == list(range(30000, 30099))
    assert len(set(spec.shuffled_seeds) & set(spec.random_seeds)) == 0
