"""Tokenization of the lexical fields (ADR-0002 decision 2).

* English-like fields (task, events, captions, entities): tantivy ``simple`` tokenizer (split on
  every non-alphanumeric character, so ``FORCE_SPIKE_Z`` becomes ``force spike z`` and
  ``pick-and-place`` three words), ``remove_long(40)`` and lower-casing. NO stemming: the spike's
  ``en_stem`` turned ``ur5e`` into ``ur5`` and ``cylinder`` into ``cylind``.
* SAX fields: whitespace tokenizer, no lower-casing, so ``FLAT_0`` is one term.
* Japanese captions are pre-tokenized with sudachipy (``SplitMode.B``, ``normalized_form()``,
  particles, auxiliaries, symbols and blanks dropped, a small stop list) and indexed in a separate
  field analysed like the English fields; the query side runs the identical function.

Query terms are produced by the SAME tantivy analyzers that index the documents (never by a
re-implementation), and raw user text never reaches tantivy's query parser. ``sudachipy``
tokenizers and tantivy analyzers are not safe to share between threads, so each thread owns its
own (the loaded dictionary is shared).
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, cast

from tantivy import Filter, TextAnalyzer, TextAnalyzerBuilder, Tokenizer

TEXT_ANALYZER: Final[str] = "rs_text"
SAX_ANALYZER: Final[str] = "rs_sax"

_SKIPPED_POS: Final[frozenset[str]] = frozenset({"助詞", "助動詞", "補助記号", "空白"})
_STOP_LEMMAS: Final[frozenset[str]] = frozenset({"為る", "居る", "有る"})


def build_text_analyzer() -> TextAnalyzer:
    return (
        TextAnalyzerBuilder(Tokenizer.simple())
        .filter(Filter.remove_long(40))
        .filter(Filter.lowercase())
        .build()
    )


def build_sax_analyzer() -> TextAnalyzer:
    return TextAnalyzerBuilder(Tokenizer.whitespace()).build()


class _Morpheme(Protocol):
    def normalized_form(self) -> str: ...
    def part_of_speech(self) -> Sequence[str]: ...


class _SudachiTokenizer(Protocol):
    def tokenize(self, text: str) -> Sequence[_Morpheme]: ...


class _ThreadState(threading.local):
    """Per-thread analyzers and sudachi tokenizer (created lazily)."""

    text: TextAnalyzer | None = None
    sax: TextAnalyzer | None = None
    ja: _SudachiTokenizer | None = None


_state = _ThreadState()
_dict_lock = threading.Lock()
_sudachi: Any = None  # the sudachipy module (untyped), imported lazily
_dictionary: Any = None  # the shared sudachi dictionary


def _sudachi_tokenizer() -> _SudachiTokenizer:
    """This thread's sudachi tokenizer (``SplitMode.B``); the dictionary is loaded once."""
    global _sudachi, _dictionary
    if _state.ja is None:
        with _dict_lock:
            if _dictionary is None:
                _sudachi = importlib.import_module("sudachipy")
                _dictionary = _sudachi.Dictionary()
        _state.ja = cast(_SudachiTokenizer, _dictionary.tokenizer(_sudachi.SplitMode.B))
    return _state.ja


def analyze_text(text: str) -> list[str]:
    """Index-time and query-time analysis of English-like fields."""
    if _state.text is None:
        _state.text = build_text_analyzer()
    return _state.text.analyze(text)


def analyze_sax(text: str) -> list[str]:
    """Index-time and query-time analysis of SAX fields (whitespace split, case kept)."""
    if _state.sax is None:
        _state.sax = build_sax_analyzer()
    return _state.sax.analyze(text)


def japanese_tokens(text: str) -> list[str]:
    """Content-word lemmas of ``text`` (sudachi mode B, normalized form, function words dropped)."""
    out: list[str] = []
    for m in _sudachi_tokenizer().tokenize(text):
        pos = m.part_of_speech()[0]
        lemma = m.normalized_form()
        if pos in _SKIPPED_POS or lemma in _STOP_LEMMAS or not lemma.strip():
            continue
        out.append(lemma)
    return out


def japanese_field_text(text: str) -> str:
    """The value indexed in (and queried against) the Japanese caption field."""
    return " ".join(japanese_tokens(text))


@dataclass(frozen=True, slots=True)
class TextFields:
    """The lexical texts of one document, exactly as indexed (and persisted for rebuilds)."""

    task: str
    events: str
    caption_en: str
    caption_ja: str  # pre-tokenized
    entities: str
    sax_force: str
    sax_slip: str
    sax_torque: str
    sax_ee_vel: str
