# ruff: noqa: RUF001, RUF002  (the dash variants and kanji digits below are the point)
"""Text normalization, literal matching with word boundaries, kanji numerals.

Every surface (glossary, units, comparators, cues) and every query goes through
:func:`normalize_text`, so all matching happens in one normalized space: NFKC (full-width digits
and symbols, ``～`` -> ``~``), lowercase, dash variants -> ``-``, ``_`` and ``-`` between letters
-> space, thousands separators removed, whitespace collapsed.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Final

_DASHES: Final = str.maketrans(dict.fromkeys("‐‑‒–—―−", "-"))
_HYPHEN_BETWEEN_LETTERS: Final = re.compile(r"(?<=[a-z])-(?=[a-z])")
_THOUSANDS: Final = re.compile(r"(?<=[0-9]),(?=[0-9]{3}(?![0-9]))")
_WS: Final = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize ``text`` (see module docstring). Pure and idempotent on its own output."""
    s = unicodedata.normalize("NFKC", text).translate(_DASHES).lower()
    s = s.replace("_", " ")
    s = _HYPHEN_BETWEEN_LETTERS.sub(" ", s)
    s = _THOUSANDS.sub("", s)
    return _WS.sub(" ", s).strip()


def is_ascii_word(c: str) -> bool:
    """True for ASCII letters and digits (the characters that need word boundaries)."""
    return c.isascii() and c.isalnum()


def boundary_ok(text: str, start: int, end: int, surface: str, *, left: bool = True) -> bool:
    """ASCII-word edges of ``surface`` must not touch another ASCII letter or digit in ``text``.

    CJK surfaces have no boundary requirement (Japanese has no spaces). ``left=False`` skips the
    left edge (a unit or suffix glued to a number: ``2kg``, ``5ish``).
    """
    if not surface:
        return False
    if left and is_ascii_word(surface[0]) and start > 0 and is_ascii_word(text[start - 1]):
        return False
    return not (is_ascii_word(surface[-1]) and end < len(text) and is_ascii_word(text[end]))


def literal_at(text: str, pos: int, surface: str, *, left: bool = True) -> bool:
    """``surface`` occurs in ``text`` starting at ``pos`` (with boundary rules)."""
    return text.startswith(surface, pos) and boundary_ok(
        text, pos, pos + len(surface), surface, left=left
    )


def literal_before(text: str, end: int, surface: str) -> bool:
    """``surface`` occurs in ``text`` ending exactly at ``end`` (with boundary rules)."""
    start = end - len(surface)
    return start >= 0 and text.startswith(surface, start) and boundary_ok(text, start, end, surface)


def find_literal(text: str, surface: str, start: int = 0) -> list[int]:
    """All start offsets of ``surface`` in ``text`` honoring boundary rules (may overlap)."""
    out: list[int] = []
    if not surface:
        return out
    i = text.find(surface, start)
    while i != -1:
        if boundary_ok(text, i, i + len(surface), surface):
            out.append(i)
        i = text.find(surface, i + 1)
    return out


# ------------------------------------------------------------------------------ kanji numerals
KANJI_DIGITS: Final[dict[str, int]] = {
    "〇": 0,
    "零": 0,
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_KANJI_UNITS: Final[dict[str, int]] = {"十": 10, "百": 100, "千": 1000}
KANJI_NUMBER_CHARS: Final[str] = "".join(KANJI_DIGITS) + "".join(_KANJI_UNITS) + "万"
_MAX_KANJI_LEN: Final = 16


def _kanji_section(s: str) -> int | None:
    """Value of a kanji group below 10000 (``三百五十`` = 350, ``千五百`` = 1500)."""
    if not s:
        return 0
    if all(c in KANJI_DIGITS for c in s):
        value = 0
        for c in s:
            value = value * 10 + KANJI_DIGITS[c]
        return value
    total = 0
    pending: int | None = None
    for c in s:
        if c in KANJI_DIGITS:
            pending = KANJI_DIGITS[c]
        elif c in _KANJI_UNITS:
            total += (1 if pending is None else pending) * _KANJI_UNITS[c]
            pending = None
        else:
            return None
    return total + (pending or 0)


def parse_kanji_number(s: str) -> float | None:
    """Parse kanji numerals (``十五``, ``三百五十``, ``一万二千``, ``二点五``); None if invalid."""
    if not s or len(s) > _MAX_KANJI_LEN:
        return None
    head, point, frac = s.replace("・", "点").partition("点")
    if point and (not head or not frac or any(c not in KANJI_DIGITS for c in frac)):
        return None
    if "万" in head:
        big, _, small = head.partition("万")
        big_value = _kanji_section(big) if big else 1
        small_value = _kanji_section(small)
        if big_value is None or small_value is None:
            return None
        integer = big_value * 10000 + small_value
    else:
        section = _kanji_section(head)
        if section is None:
            return None
        integer = section
    if not point:
        return float(integer)
    digits = "".join(str(KANJI_DIGITS[c]) for c in frac)
    return float(f"{integer}.{digits}")
