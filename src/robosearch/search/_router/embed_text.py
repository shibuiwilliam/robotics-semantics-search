"""Source text of the router's ``text_to_text_emb`` query vector (ADR-0019 D-5, Japanese baseline).

The switch ``cjk_embed_text`` of ``router.yaml`` selects, for query text that contains Japanese
(:func:`has_cjk`), which string the text embedder sees:

* ``original_with_lexical`` (C0, the default and the behaviour before the switch existed):
  ``"<original> (<lexical_query>)"``, or the original alone when there is no lexical query;
* ``original`` (J1): the cleaned original text only;
* ``lexical_or_original`` (J2): the lexical query when it is non-empty, else the original text.

Text without any CJK character always embeds the cleaned original, whatever the value.
"""

from __future__ import annotations

import re
from typing import Final, Literal

__all__ = ["CJK_EMBED_TEXT_DEFAULT", "CjkEmbedText", "compose_embed_text", "has_cjk"]

CjkEmbedText = Literal["original_with_lexical", "original", "lexical_or_original"]
CJK_EMBED_TEXT_DEFAULT: Final[CjkEmbedText] = "original_with_lexical"

_CJK: Final = re.compile(r"[぀-ヿ㐀-鿿]")


def has_cjk(text: str) -> bool:
    """True when ``text`` has a hiragana, katakana or Han character (the router's CJK pattern)."""
    return _CJK.search(text) is not None


def compose_embed_text(
    clean: str, lexical_query: str | None, mode: CjkEmbedText, *, limit: int
) -> str:
    """The string to embed for ``text_to_text_emb``; ``clean`` is the cleaned original text.

    ``limit`` is ``limits.max_embed_chars``. Pure; ``clean`` is returned unchanged when it has no
    CJK character, whatever ``mode`` is.
    """
    if not has_cjk(clean):
        return clean
    if mode == "original":
        return clean
    if mode == "lexical_or_original":
        return lexical_query[:limit] if lexical_query else clean
    if lexical_query:
        return f"{clean} ({lexical_query})"[:limit]
    return clean
