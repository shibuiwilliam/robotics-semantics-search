"""Event-phrase DP (``_local/events.py``) against a combinatorial brute force (addendum A1/A2)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from robosearch.index._local.events import (
    EVENT_CODE,
    EventMatrix,
    decode_events,
    encode_events,
    event_scores,
)
from robosearch.schemas import PhysicsEventType


def brute_force(tokens: list[int], query: list[int], max_gap: int, ordered: bool) -> int | None:
    """Minimum total gap over all valid matches (None = no match)."""
    orders = [tuple(query)] if ordered else sorted(set(itertools.permutations(query)))
    best: int | None = None
    for order in orders:
        for pos in itertools.combinations(range(len(tokens)), len(order)):
            if any(tokens[p] != q for p, q in zip(pos, order, strict=True)):
                continue
            gaps = [pos[i + 1] - pos[i] - 1 for i in range(len(pos) - 1)]
            if all(g <= max_gap for g in gaps):
                total = sum(gaps)
                best = total if best is None else min(best, total)
    return best


def run(
    rows: list[list[int]], query: list[int], max_gap: int, ordered: bool
) -> tuple[list[bool], list[float]]:
    matrix = EventMatrix()
    matrix.append(rows)
    matched, scores = event_scores(
        matrix.view(len(rows)), query, max_gap, ordered=ordered, max_unordered_tokens=8
    )
    return matched.tolist(), scores.tolist()


@pytest.mark.parametrize("ordered", [True, False])
def test_dp_matches_brute_force_on_random_sequences(ordered: bool) -> None:
    rng = np.random.default_rng(42 if ordered else 43)
    vocab = [1, 2, 3, 4]
    rows = [[int(x) for x in rng.choice(vocab, size=int(rng.integers(0, 9)))] for _ in range(300)]
    checked = 0
    for _ in range(60):
        query = [int(x) for x in rng.choice(vocab, size=int(rng.integers(1, 5)))]
        gap = int(rng.integers(0, 5))
        matched, scores = run(rows, query, gap, ordered)
        for row, m, s in zip(rows, matched, scores, strict=True):
            expected = brute_force(row, query, gap, ordered)
            assert m == (expected is not None), (row, query, gap)
            assert s == (0.0 if expected is None else 1.0 / (1.0 + expected)), (row, query, gap)
            checked += m
    assert checked > 200  # the random cases are not vacuous


def test_score_is_one_over_one_plus_minimum_total_gap() -> None:
    a, b = EVENT_CODE["FORCE_SPIKE_Z"], EVENT_CODE["TANGENTIAL_SLIP"]
    x = EVENT_CODE["CONTACT_END"]
    rows = [[a, b], [a, x, b], [a, x, x, b], [a, x, b, a, b]]
    matched, scores = run(rows, [a, b], 3, True)
    assert matched == [True] * 4
    assert scores == [1.0, 0.5, pytest.approx(1 / 3), 1.0]  # last row: the adjacent pair (a, b)


def test_reversed_pair_is_not_an_ordered_match_but_an_unordered_one() -> None:
    a, b = EVENT_CODE["FORCE_SPIKE_Z"], EVENT_CODE["TANGENTIAL_SLIP"]
    assert run([[b, a]], [a, b], 5, True)[0] == [False]  # tantivy slop would accept this
    assert run([[b, a]], [a, b], 0, False) == ([True], [1.0])


def test_per_gap_bound_applies_to_every_adjacent_pair() -> None:
    a, b, c, x = (
        EVENT_CODE[t] for t in ("FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS", "CONTACT_END")
    )
    row = [a, x, b, x, c]  # two gaps of 1 (total 2)
    assert run([row], [a, b, c], 1, True)[0] == [True]  # per-gap 1 passes although total is 2
    assert run([row], [a, b, c], 0, True)[0] == [False]


def test_width_grows_with_the_longest_sequence_and_old_views_stay_valid() -> None:
    matrix = EventMatrix()
    matrix.append([[1, 2]])
    old = matrix.view(1)
    assert matrix.width == 2
    matrix.append([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]])
    assert matrix.width == 10
    assert old.shape == (1, 2) and old.tolist() == [[1, 2]]
    assert matrix.view(2).shape == (2, 10)


def test_unordered_query_longer_than_the_cap_raises() -> None:
    matrix = EventMatrix()
    matrix.append([[1, 2, 3]])
    with pytest.raises(ValueError, match="at most 2"):
        event_scores(matrix.view(1), [1, 2, 3], 1, ordered=False, max_unordered_tokens=2)
    # ordered queries have no such cap
    matched, _ = event_scores(matrix.view(1), [1, 2, 3], 0, ordered=True, max_unordered_tokens=2)
    assert matched.tolist() == [True]


def test_encode_decode_round_trip_and_vocabulary() -> None:
    text = "FORCE_SPIKE_Z TANGENTIAL_SLIP CONTACT_END"
    assert decode_events(encode_events(text)) == text
    assert encode_events("") == []
    assert len(EVENT_CODE) == len(PhysicsEventType) and 0 not in EVENT_CODE.values()
