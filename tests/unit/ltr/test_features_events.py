"""Oracle tests for the event helpers behind the `event_*` features."""

from __future__ import annotations

import itertools
from functools import cache

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from robosearch.index._local.events import EVENT_CODE, ordered_min_gap, unordered_min_gap
from robosearch.ltr._features.events import levenshtein, ordered_match, unordered_match

_TOKENS = ["CONTACT_START", "FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "OBJECT_DROP"]
_seq = st.lists(st.sampled_from(_TOKENS), max_size=8)
_INF = 30_000


def _lev_oracle(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    @cache
    def go(i: int, j: int) -> int:
        if i == len(a):
            return len(b) - j
        if j == len(b):
            return len(a) - i
        if a[i] == b[j]:
            return go(i + 1, j + 1)
        return 1 + min(go(i + 1, j), go(i, j + 1), go(i + 1, j + 1))

    return go(0, 0)


@given(_seq, _seq)
def test_levenshtein_matches_recursive_oracle(a: list[str], b: list[str]) -> None:
    assert levenshtein(a, b) == _lev_oracle(tuple(a), tuple(b))
    assert levenshtein(a, b) == levenshtein(b, a)


def test_levenshtein_known_values() -> None:
    assert levenshtein([], []) == 0
    assert levenshtein(["a"], []) == 1
    assert levenshtein(["a", "b"], ["b", "a"]) == 2
    assert levenshtein(["a", "b", "c"], ["a", "c"]) == 1


def _brute(query: list[str], doc: list[str], max_gap: int, ordered: bool) -> bool:
    k = len(query)
    for pos in itertools.combinations(range(len(doc)), k):  # sorted, distinct positions
        if any(b - a - 1 > max_gap for a, b in itertools.pairwise(pos)):
            continue
        got = [doc[p] for p in pos]
        if (got == query) if ordered else (sorted(got) == sorted(query)):
            return True
    return False


@given(st.lists(st.sampled_from(_TOKENS), min_size=1, max_size=4), _seq, st.integers(0, 3))
@settings(max_examples=300, deadline=None)
def test_match_agrees_with_brute_force(query: list[str], doc: list[str], max_gap: int) -> None:
    assert ordered_match(query, doc, max_gap) == _brute(query, doc, max_gap, True)
    assert unordered_match(query, doc, max_gap) == _brute(query, doc, max_gap, False)


@given(st.lists(st.sampled_from(_TOKENS), min_size=1, max_size=4), _seq, st.integers(0, 3))
@settings(max_examples=200, deadline=None)
def test_match_agrees_with_local_backend_dp(query: list[str], doc: list[str], max_gap: int) -> None:
    width = max(len(doc), 1)
    row = np.zeros((1, width), dtype=np.uint8)
    if doc:
        row[0, : len(doc)] = [EVENT_CODE[t] for t in doc]
    q = [EVENT_CODE[t] for t in query]
    assert ordered_match(query, doc, max_gap) == bool(ordered_min_gap(row, q, max_gap)[0] < _INF)
    assert unordered_match(query, doc, max_gap) == bool(
        unordered_min_gap(row, q, max_gap)[0] < _INF
    )


def test_degenerate_inputs() -> None:
    assert not ordered_match([], ["CONTACT_START"], 2)
    assert not unordered_match([], ["CONTACT_START"], 2)
    assert not ordered_match(["CONTACT_START"], [], 2)
    assert not unordered_match(["CONTACT_START", "OBJECT_DROP"], ["CONTACT_START"], 2)
    # long sequences: iterative, no recursion limit, polynomial for a single repeated token
    long_doc = ["CONTACT_START"] * 3000
    assert ordered_match(["CONTACT_START"] * 1500, long_doc, 0)
    assert not ordered_match(["CONTACT_START"] * 3001, long_doc, 0)
    assert unordered_match(["CONTACT_START"] * 300, long_doc[:400], 0)
    assert not unordered_match(["CONTACT_START"] * 300, ["CONTACT_START", "OBJECT_DROP"] * 200, 0)
