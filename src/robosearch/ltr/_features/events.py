"""Pure token-sequence helpers behind the ``event_*`` features (called only by `ltr/features.py`).

Token sequences are short (the events of one segment), so plain Python is used; none of this runs
over 500 Hz samples.

Match semantics follow ADR-0010 addendum A1/A2 exactly (the same definition the recall backends
use for the ``event_phrase`` channel): matched positions are distinct; sorted by position, every
ADJACENT pair obeys ``gap <= max_gap`` where ``gap`` is the number of tokens strictly between
them; ``ordered`` additionally requires the positions to increase in query order, otherwise any
permutation of the query tokens is accepted.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence


def levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    """Edit distance (insert / delete / substitute, unit costs) between two token sequences."""
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        current = [i]
        for j, y in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def ordered_match(query: Sequence[str], doc: Sequence[str], max_gap: int) -> bool:
    """True if ``query`` occurs in ``doc`` in order with at most ``max_gap`` tokens between each
    adjacent matched pair. An empty query never matches."""
    if not query or len(query) > len(doc):
        return False
    positions: dict[str, list[int]] = {}
    for p, token in enumerate(doc):
        positions.setdefault(token, []).append(p)
    reach = positions.get(query[0], [])
    for token in query[1:]:
        if not reach:
            return False
        # p is reachable iff the nearest reachable position before p is within max_gap + 1.
        reach = [
            p
            for p in positions.get(token, [])
            if (i := bisect_left(reach, p)) > 0 and p - reach[i - 1] <= max_gap + 1
        ]
    return bool(reach)


def unordered_match(query: Sequence[str], doc: Sequence[str], max_gap: int) -> bool:
    """True if some permutation of ``query`` matches ``doc`` (see module docstring).

    Layered search over ``(last position, remaining token counts)`` states, iterative (no recursion
    limit). Worst case is exponential in the number of DISTINCT query tokens, which the router
    keeps in the low single digits.
    """
    if not query or len(query) > len(doc):
        return False
    vocab = sorted(set(query))
    index = {token: i for i, token in enumerate(vocab)}
    counts = Counter(query)
    need = tuple(counts[token] for token in vocab)
    doc_ids = [index.get(token, -1) for token in doc]
    frontier: set[tuple[int, tuple[int, ...]]] = set()
    for p, i in enumerate(doc_ids):
        if i >= 0:
            frontier.add((p, (*need[:i], need[i] - 1, *need[i + 1 :])))
    last = len(doc) - 1
    for _ in range(len(query) - 1):
        nxt: set[tuple[int, tuple[int, ...]]] = set()
        for p, left in frontier:
            for q in range(p + 1, min(p + max_gap + 1, last) + 1):
                i = doc_ids[q]
                if i >= 0 and left[i] > 0:
                    nxt.add((q, (*left[:i], left[i] - 1, *left[i + 1 :])))
        if not nxt:
            return False
        frontier = nxt
    return bool(frontier)
