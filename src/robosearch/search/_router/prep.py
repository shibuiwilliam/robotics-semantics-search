"""Text preparation after normalization: conservative spelling repair, then regex rewrites.

Both steps are driven by ``router.yaml`` (``typos`` and ``rewrites``) and work on the normalized
query, so every later rule sees the repaired text.

Spelling repair only touches ASCII words that are NOT known (known = any word the glossary or the
router configuration mentions, including stopwords) and that are within a tiny Damerau-Levenshtein
distance of exactly one word of the closed domain vocabulary (``torque``, ``acquired``,
``friction`` ...). Short words are never touched, the first letter must agree by default, and a tie
between two vocabulary words leaves the word alone: a wrong repair would hide good documents,
a missed one only costs recall.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final, cast

from .config import Glossary, RouterConfig, TyposConfig
from .notes import RouterNote

_TOKEN: Final = re.compile(r"(?<![a-z0-9'])[a-z]+(?![a-z0-9'])")
_WORD: Final = re.compile(r"[a-z][a-z0-9']*")
_SKIP_KEYS: Final = frozenset(
    {
        "reject_patterns",
        "rewrites",
        "explicit_gap_patterns",
        "leading_forward_patterns",
        "before",
        "after",
        "pattern",
        "replace",
        "typos",
    }
)
_INFLECTIONS: Final = frozenset({"s", "d", "es", "ed", "ing", "er", "ers", "ly"})
_DOMAIN_SECTIONS: Final = ("units", "comparators", "profiles", "number_words")


def damerau_levenshtein(a: str, b: str, limit: int, sub_cost: int = 1) -> int:
    """Optimal-string-alignment distance of ``a`` and ``b``; ``limit + 1`` if above ``limit``.

    ``sub_cost`` prices a substitution (2 = only insertions, deletions and adjacent swaps count).
    """
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost * sub_cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)
            cur[j] = best
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[len(b)]


def _strings(node: object, skip: frozenset[str]) -> list[str]:
    """Every string value (and dict key of word tables) below ``node``, skipping regex fields."""
    out: list[str] = []
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, dict):
        for key, value in cast("dict[object, object]", node).items():
            if key in skip:
                continue
            if isinstance(key, str):
                out.append(key)
            out.extend(_strings(value, skip))
    elif isinstance(node, (list, tuple)):
        for item in cast("Sequence[object]", node):
            out.extend(_strings(item, skip))
    return out


def _words(strings: list[str]) -> set[str]:
    found: set[str] = set()
    for s in strings:
        found.update(m.group(0).strip("'") for m in _WORD.finditer(s.lower()))
    return found


class TextPrep:
    """Compiled ``typos`` + ``rewrites`` (immutable, thread-safe)."""

    def __init__(self, cfg: RouterConfig, glossary: Glossary) -> None:
        self._typos: Final[TyposConfig] = cfg.typos
        self._rewrites: Final = tuple((re.compile(r.pattern), r.replace) for r in cfg.rewrites)
        known: set[str] = set(self._typos.protected)
        domain_strings: list[str] = []
        for category, entry in glossary.items():
            domain_strings.extend(entry.surfaces(category))
        dumped = cfg.model_dump(mode="python")
        for section in _DOMAIN_SECTIONS:
            domain_strings.extend(_strings(dumped.get(section), _SKIP_KEYS))
        domain_strings.extend(_strings(dumped.get("events", {}).get("connectors"), _SKIP_KEYS))
        known |= _words(domain_strings)
        known |= _words(_strings({k: v for k, v in dumped.items()}, _SKIP_KEYS))
        self._known: Final = frozenset(known)
        targets = {w for w in _words(domain_strings) if len(w) >= self._typos.min_length}
        targets -= set(self._typos.protected)
        by_length: dict[int, list[str]] = {}
        for word in sorted(targets):
            by_length.setdefault(len(word), []).append(word)
        self._by_length: Final = by_length

    # ----------------------------------------------------------------------------------- API
    def apply(self, text: str, notes: list[RouterNote]) -> str:
        """``text`` with spelling repaired and rewrites applied."""
        if self._typos.enabled:
            text = self._repair(text, notes)
        for pattern, replace in self._rewrites:
            text = pattern.sub(replace, text)
        return text

    # ------------------------------------------------------------------------------- repair
    def _repair(self, text: str, notes: list[RouterNote]) -> str:
        cfg = self._typos
        pieces: list[str] = []
        last = 0
        for m in _TOKEN.finditer(text):
            word = m.group(0)
            if len(word) < cfg.min_length or word in self._known:
                continue
            fixed = self._nearest(word)
            if fixed is None:
                continue
            pieces.append(text[last : m.start()])
            pieces.append(fixed)
            last = m.end()
            notes.append(RouterNote("typo_repaired", f"{word}->{fixed}"))
        if not pieces:
            return text
        pieces.append(text[last:])
        return "".join(pieces)

    def _nearest(self, word: str) -> str | None:
        cfg = self._typos
        limit = cfg.long_max_distance if len(word) >= cfg.long_length else cfg.max_distance
        sub_cost = 1 if len(word) >= cfg.substitution_length else 2  # short: no letter swaps
        best = limit + 1
        winners: set[str] = set()
        for length in range(len(word) - limit, len(word) + limit + 1):
            for target in self._by_length.get(length, ()):
                if cfg.same_first_letter and target[0] != word[0]:
                    continue
                if word.startswith(target) and word[len(target) :] in _INFLECTIONS:
                    continue  # "placed", "forced": a real word, not a misspelling of "place"
                d = damerau_levenshtein(word, target, limit, sub_cost)
                if d < best:
                    best, winners = d, {target}
                elif d == best and d <= limit:
                    winners.add(target)
        if best > limit or len(winners) != 1:
            return None  # nothing close, or a tie between two vocabulary words
        return next(iter(winners))
