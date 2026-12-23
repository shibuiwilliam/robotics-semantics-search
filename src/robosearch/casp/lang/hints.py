"""Close-match suggestions for unknown names (no ``difflib``: outside the allowed imports)."""

from __future__ import annotations

from collections.abc import Iterable


def _distance(a: str, b: str) -> int:
    """Levenshtein distance (small strings only)."""
    if a == b:
        return 0
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (0 if ca == cb else 1))
            )
        previous = current
    return previous[-1]


def close_matches(word: str, candidates: Iterable[str], limit: int = 3) -> list[str]:
    """Up to ``limit`` candidates within a distance proportional to the word length, nearest
    first (ties alphabetical)."""
    if not word or len(word) > 48:
        return []
    threshold = len(word) // 3 + 1
    scored: list[tuple[int, str]] = []
    for candidate in set(candidates):
        if abs(len(candidate) - len(word)) > threshold:
            continue
        d = _distance(word, candidate)
        if d <= threshold:
            scored.append((d, candidate))
    scored.sort()
    return [name for _, name in scored[:limit]]
