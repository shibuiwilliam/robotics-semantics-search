"""Glossary scanning: every glossary surface found in a normalized query, longest match first."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

from .config import Glossary, GlossaryCategory, GlossaryEntry
from .text import find_literal

_CATEGORY_ORDER: Final[dict[GlossaryCategory, int]] = {c: i for i, c in enumerate(GlossaryCategory)}


@dataclass(frozen=True, slots=True)
class Mention:
    """One glossary hit: ``text[start:end]`` is a surface form of ``entry`` in ``category``."""

    start: int
    end: int
    category: GlossaryCategory
    entry: GlossaryEntry


class Mask:
    """Boolean occupancy over the characters of the normalized query."""

    def __init__(self, length: int) -> None:
        self._cells = bytearray(length)

    def any(self, start: int, end: int) -> bool:
        return any(self._cells[max(start, 0) : max(end, 0)])

    def set(self, start: int, end: int) -> None:
        lo, hi = max(start, 0), max(end, 0)
        self._cells[lo:hi] = b"\x01" * (hi - lo)

    def free_segments(self) -> Iterator[tuple[int, int]]:
        """Maximal runs of unoccupied characters as ``(start, end)``."""
        start: int | None = None
        for i, cell in enumerate(self._cells):
            if cell == 0 and start is None:
                start = i
            elif cell != 0 and start is not None:
                yield start, i
                start = None
        if start is not None:
            yield start, len(self._cells)


class Lexicon:
    """Compiled surface list of a :class:`Glossary` (immutable, thread-safe)."""

    def __init__(self, glossary: Glossary) -> None:
        items: list[tuple[str, GlossaryCategory, GlossaryEntry]] = []
        for category, entry in glossary.items():
            items.extend((surface, category, entry) for surface in entry.surfaces(category))
        items.sort(key=lambda it: (-len(it[0]), _CATEGORY_ORDER[it[1]], it[0]))
        self._items: Final = tuple(items)

    def scan(self, text: str) -> tuple[Mention, ...]:
        """Non-overlapping mentions in text order (longest surface wins an overlap).

        A hit inside one of its entry's ``stop_contexts`` is no mention and leaves its characters
        free, as if the surface did not exist ("押す力" is not the push task).
        """
        if not text:
            return ()
        taken = Mask(len(text))
        stops: dict[tuple[GlossaryCategory, str], tuple[tuple[int, int], ...]] = {}
        found: list[Mention] = []
        for surface, category, entry in self._items:  # already longest-first
            for start in find_literal(text, surface):
                end = start + len(surface)
                if taken.any(start, end):
                    continue
                if entry.stop_contexts and _inside_stop(text, start, end, category, entry, stops):
                    continue
                taken.set(start, end)
                found.append(Mention(start, end, category, entry))
        found.sort(key=lambda m: m.start)
        return tuple(found)


def _inside_stop(
    text: str,
    start: int,
    end: int,
    category: GlossaryCategory,
    entry: GlossaryEntry,
    cache: dict[tuple[GlossaryCategory, str], tuple[tuple[int, int], ...]],
) -> bool:
    """``text[start:end]`` overlaps an occurrence of a stop context of ``entry``."""
    key = (category, entry.id)
    spans = cache.get(key)
    if spans is None:
        spans = tuple(
            (pos, pos + len(context))
            for context in entry.stop_contexts
            for pos in find_literal(text, context)
        )
        cache[key] = spans
    return any(lo < end and start < hi for lo, hi in spans)
