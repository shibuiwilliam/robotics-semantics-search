"""Negation of a glossary mention (``no slip``, ``without any failure``, ``成功しなかった``) and of
a numeric clause (``not over 2 kg``, ``2 kg以上ではない``).

The plan schema has no negated filter, so a negated mention can only be DROPPED (never turned
into its positive form): the caller records a ``negated_mention`` note instead.

Scope rules:
- a negator before a mention (``no``, ``without``, ``zero``, ``other than``) also covers the
  mentions that follow it through a joiner (``without slip or drop``);
- a negator after a mention (``ない``, ``なし``, ``以外``, ``free``) also covers the mentions that
  precede it through a joiner (``滑りや落下がない``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Final

from .config import GlossaryCategory, NegationConfig
from .lexicon import Mask, Mention
from .text import literal_at

_LOOKBACK: Final = 40
_LAST_WORD: Final = re.compile(r"[a-z]+ $")
_C = GlossaryCategory
# negation scope continues only between mentions of the same kind of thing
_SCOPE_CLASS: Final[dict[GlossaryCategory, str]] = {
    _C.event: "failure",
    _C.failure_mode: "failure",
    _C.robot: "robot",
    _C.task: "task",
    _C.ctrl_mode: "ctrl_mode",
    _C.object: "object",
    _C.descriptor: "descriptor",
}


def _scope_class(m: Mention) -> str | None:
    """The kind of thing a negation scope may continue over (the failure outcome is one)."""
    if m.category is _C.outcome:
        return "failure" if m.entry.id == "failure" else None
    return _SCOPE_CLASS.get(m.category)


class Negation:
    """Compiled negation cues (immutable, thread-safe)."""

    def __init__(self, cfg: NegationConfig) -> None:
        pre = "|".join(re.escape(w) for w in sorted(cfg.pre, key=lambda s: -len(s)))
        fillers = "|".join(re.escape(w) for w in sorted(cfg.fillers, key=lambda s: -len(s)))
        self._pre: Final = re.compile(rf"(?<![a-z0-9])(?:{pre}) (?:(?:{fillers}) )?$")
        self._pre_bare: Final = re.compile(rf"(?<![a-z0-9])(?:{pre}) $")
        self._post: Final = tuple(sorted(cfg.post, key=lambda s: -len(s)))
        self._particles: Final = cfg.post_particles
        self._verbs: Final = tuple(sorted(cfg.post_verbs, key=lambda s: -len(s)))
        self._post_words: Final = tuple(sorted(cfg.post_words, key=lambda s: -len(s)))
        self._post_literals: Final = tuple(sorted(cfg.post_literals, key=lambda s: -len(s)))
        self._numeric_post: Final = tuple(sorted(cfg.numeric_post, key=lambda s: -len(s)))
        self._joiners: Final = frozenset(cfg.chain_joiners)

    # ------------------------------------------------------------------------------- mentions
    def is_negated(self, text: str, mention: Mention) -> bool:
        return self._pre_start(text, mention.start) is not None or (
            self._post_end(text, mention.end) is not None
        )

    def scope(self, text: str, mentions: Sequence[Mention]) -> dict[int, tuple[int, int]]:
        """``Mention.start -> (span start, span end)`` of every negated mention.

        ``mentions`` are the candidate mentions in text order (any category); the span covers the
        negator words too, so the caller can keep them out of the lexical remainder.
        """
        spans: dict[int, tuple[int, int]] = {}
        pre_hit: set[int] = set()
        post_hit: set[int] = set()
        for m in mentions:
            lo = self._pre_start(text, m.start)
            hi = self._post_end(text, m.end)
            if lo is None and hi is None:
                continue
            if lo is not None:
                pre_hit.add(m.start)
            if hi is not None:
                post_hit.add(m.start)
            spans[m.start] = (m.start if lo is None else lo, m.end if hi is None else hi)
        for i, m in enumerate(mentions):  # forward: "no slip or drop"
            if m.start not in pre_hit:
                continue
            j = i
            while j + 1 < len(mentions) and self._same_scope(text, mentions[j], mentions[j + 1]):
                nxt = mentions[j + 1]
                spans.setdefault(nxt.start, (nxt.start, nxt.end))
                pre_hit.add(nxt.start)
                j += 1
        for i in range(len(mentions) - 1, -1, -1):  # backward: "滑りや落下がない"
            if mentions[i].start not in post_hit:
                continue
            j = i
            while j - 1 >= 0 and self._same_scope(text, mentions[j - 1], mentions[j]):
                prev = mentions[j - 1]
                spans.setdefault(prev.start, (prev.start, prev.end))
                post_hit.add(prev.start)
                j -= 1
        return spans

    def _same_scope(self, text: str, first: Mention, second: Mention) -> bool:
        cls = _scope_class(first)
        if cls is None or cls != _scope_class(second):
            return False
        raw_gap = text[first.end : second.start]
        if second.category is _C.outcome:
            # the head noun of "no slip failures" / "滑りの失敗": directly after its modifier
            return first.category is not _C.outcome and self.head_gap_ok(raw_gap)
        gap = raw_gap.strip(" ,、")
        if not raw_gap.strip():
            return False
        return gap == "" or gap in self._joiners

    @staticmethod
    def head_gap_ok(gap: str) -> bool:
        """Only blanks (or the JA ``の``) between a failure kind and its head noun."""
        return gap.strip() in ("", "の")

    def _pre_start(self, text: str, start: int) -> int | None:
        base = max(0, start - _LOOKBACK)
        m = self._pre.search(text[base:start])
        return None if m is None else base + m.start()

    def _post_end(self, text: str, end: int) -> int | None:
        """End of a negator right after the mention (or after ``particle`` and a short verb)."""
        starts = [end]
        starts.extend(end + len(p) for p in self._particles if text.startswith(p, end))
        starts.extend(
            pos + len(v) for pos in tuple(starts) for v in self._verbs if text.startswith(v, pos)
        )
        for pos in starts:
            for w in self._post:
                if text.startswith(w, pos):
                    return pos + len(w)
        p = end
        while text.startswith(" ", p):
            p += 1
        sep = False
        while p < len(text) and text[p] in ":=":  # "slip: none", "slip = none", "x == no"
            sep = True
            p += 1
            while text.startswith(" ", p):
                p += 1
        if not sep and text.startswith("is ", p):
            sep = True
            p += 3
            while text.startswith(" ", p):
                p += 1
        for w in self._post_words:
            if literal_at(text, p, w):
                return p + len(w)
        if sep:
            for w in self._post_literals:
                if literal_at(text, p, w) and self._clause_ends(text, p + len(w)):
                    return p + len(w)
        return None

    @staticmethod
    def _clause_ends(text: str, pos: int) -> bool:
        """Only punctuation follows (``success: no, franka``), never ``no longer`` / ``0.5``."""
        rest = text[pos:].lstrip(" ")
        return rest == "" or (rest[0] in ",.;、。)" and not rest[:2].strip(",.;、。)").isdigit())

    # ---------------------------------------------------------------------- numeric clauses
    def before_clause(self, text: str, start: int, *, skip: Mask | None = None) -> int | None:
        """Start of a negator ending right at ``start`` (``not`` in ``not over 2 kg``) or None.

        With ``skip`` one unknown word may sit between negator and ``start`` (``not ovr 2 kg``:
        a misspelled comparator); a word covered by the mask (a glossary mention) never does.
        """
        base = max(0, start - _LOOKBACK)
        m = self._pre_bare.search(text[base:start])
        if m is not None:
            return base + m.start()
        if skip is None:
            return None
        word = _LAST_WORD.search(text[base:start])
        if word is None or skip.any(base + word.start(), base + word.end()):
            return None
        m = self._pre_bare.search(text[base : base + word.start()])
        return None if m is None else base + m.start()

    def after_clause(self, text: str, end: int) -> int | None:
        """End of a negator right after a numeric clause (``以上ではない``) or None."""
        for w in self._numeric_post:
            if text.startswith(w, end):
                return end + len(w)
        return None
