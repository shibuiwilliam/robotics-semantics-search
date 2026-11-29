"""Residue terms: the words of a query that no rule consumed (English split, Japanese sudachipy)."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterable
from typing import Final

from sudachipy import Dictionary, SplitMode, Tokenizer  # pyright: ignore[reportMissingTypeStubs]

from .config import LexicalConfig
from .text import normalize_text

_EN_WORD: Final = re.compile(r"[a-z][a-z0-9']*")
_NON_ASCII_RUN: Final = re.compile(r"[^\x00-\x7f\s]+")
_HIRAGANA_ONLY: Final = re.compile(r"[ぁ-ゟ]+")
_INFLECTING_POS: Final = frozenset({"動詞", "形容詞"})


class ResidueTokenizer:
    """Extracts content terms with their offsets; thread-safe (sudachi access is serialized)."""

    def __init__(self, cfg: LexicalConfig) -> None:
        self._keep: Final = frozenset(cfg.ja_pos_keep)
        self._skip_second: Final = frozenset(cfg.ja_pos_skip_second)
        self._ja_stop: Final = frozenset(normalize_text(w) for w in cfg.ja_stopwords)
        self._en_stop: Final = frozenset(normalize_text(w) for w in cfg.en_stopwords)
        self._lock: Final = threading.Lock()
        self._tokenizer: Tokenizer | None = None

    def _sudachi(self) -> Tokenizer:
        if self._tokenizer is None:
            self._tokenizer = Dictionary().tokenizer(SplitMode.B)
        return self._tokenizer

    def terms(self, text: str, segments: Iterable[tuple[int, int]]) -> list[tuple[int, str]]:
        """``(offset, term)`` for the content words inside the free ``segments`` of ``text``."""
        found: list[tuple[int, str]] = []
        for seg_start, seg_end in segments:
            segment = text[seg_start:seg_end]
            for m in _EN_WORD.finditer(segment):
                word = m.group(0).strip("'")
                if len(word) >= 2 and word not in self._en_stop:
                    found.append((seg_start + m.start(), word))
            for m in _NON_ASCII_RUN.finditer(segment):
                found.extend(self._japanese(m.group(0), seg_start + m.start()))
        found.sort(key=lambda it: it[0])
        return found

    def _japanese(self, chunk: str, offset: int) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        with self._lock:
            morphemes = list(self._sudachi().tokenize(chunk))
        for morpheme in morphemes:
            surface = morpheme.surface()
            start = offset + morpheme.begin()
            tags = morpheme.part_of_speech()
            if tags[0] not in self._keep or tags[1] in self._skip_second:
                continue
            term = morpheme.dictionary_form() if tags[0] in _INFLECTING_POS else surface
            if len(term) == 1 and _HIRAGANA_ONLY.fullmatch(term):
                continue
            if surface in self._ja_stop or term in self._ja_stop:
                continue
            out.append((start, term))
        return out
