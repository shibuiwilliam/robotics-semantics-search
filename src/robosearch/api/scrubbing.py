"""Removal of absolute paths and URIs from free text (invariant 14), shared by ``api`` and the CLI.

Pure ``re`` (no FastAPI) so the CLI error path can use it cheaply. Two passes:

1. **Quoted** paths (``'...'``, ``"..."``, backticks), as ``OSError``, ``repr`` and YAML marks write
   them: a quoted span that STARTS like an absolute path is replaced as a whole, so spaces (and
   anything else) inside it cannot leak. An apostrophe followed by a letter does not close it.
2. **Unquoted** paths: the first word is replaced, plus the following words while they read as the
   rest of a path with spaces: a later word with a path separator (two or more separators, a
   trailing one, a file extension, or a single one in the next word that looks like a name), or a
   file name with a known extension. Common English words, option flags, sentence ends, ``: , ;``,
   line breaks and the next absolute path stop the continuation, so prose is left alone.

Known limits (free text is ambiguous there; quoted paths have none of them): an unquoted path keeps
a trailing fragment when its LAST component contains a space and has no extension
(``/Volumes/My Disk``), when a directory name holds one of the common words as a word of its own,
or when the only later evidence is a lower-case ``dir/name`` followed by more text.
"""

from __future__ import annotations

import re
from typing import Final, Literal

__all__ = ["PATH_PLACEHOLDER", "UriMode", "scrub_paths"]

PATH_PLACEHOLDER: Final[str] = "<path>"

UriMode = Literal["all", "file"]
"""Which URIs are replaced: every ``scheme://`` one, or only ``file://`` (a local path)."""

# the scheme length is bounded so that dotted garbage cannot make the search quadratic
_SCHEMES: Final[dict[str, str]] = {"all": r"[A-Za-z][A-Za-z0-9+.-]{0,31}", "file": r"(?i:file)"}
_MAX_GAP: Final[int] = 3
"""Most words without evidence of a path that may sit between two path-like words."""
_MAX_PATH_CHARS: Final[int] = 4096
"""A path is not continued across spaces beyond this length (bounds the work on huge input)."""


def _quoted_pattern(scheme: str) -> re.Pattern[str]:
    start = rf"(?:{scheme}://|~[\\/]|[A-Za-z]:[\\/]|/+(?![\s/'\"`]))"
    return re.compile(
        r"(?:(?<!\w)|(?<=\bb))"  # not an apostrophe inside a word; b'...' (bytes repr) allowed
        r"(?P<q>['\"`])"
        rf"(?={start})(?:(?!(?P=q)(?!\w))[^\n])*"
        r"(?P=q)(?!\w)"
    )


# one character of an unquoted path word: an apostrophe between letters and a ``: , ;`` that is
# directly followed by more of the word belong to it (before a space they end the path)
_PLAIN: Final[str] = r"[^\s'\"`<>|:,;]"
_CHAR: Final[str] = rf"(?:{_PLAIN}|(?<=\w)'(?=\w)|[:,;](?={_PLAIN}))"


def _head_pattern(scheme: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?P<uri>\b{scheme}://[^\s\"`<>|]*)"
        rf"|(?P<win>(?<!\w)[A-Za-z]:[\\/]{_CHAR}*)"
        rf"|(?P<home>(?<!\w)~/{_CHAR}*)"
        rf"|(?P<posix>(?<![\w.:/~-])/+(?!/){_CHAR}+)"
    )


_PATTERNS: Final[dict[str, tuple[re.Pattern[str], re.Pattern[str]]]] = {
    mode: (_quoted_pattern(scheme), _head_pattern(scheme)) for mode, scheme in _SCHEMES.items()
}
_NEXT_WORD: Final[re.Pattern[str]] = re.compile(rf"[ \t]+({_CHAR}+)")
_ABSOLUTE_START: Final[re.Pattern[str]] = re.compile(
    r"[(\[{]*(?:/|~/|[A-Za-z]:[\\/]|[A-Za-z][A-Za-z0-9+.-]*://)"
)
_CLAUSE_END: Final[re.Pattern[str]] = re.compile(r"[ \t]*(?:\Z|[\r\n:,;'\"`<>|])")
_ANY_EXTENSION: Final[re.Pattern[str]] = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,11}[.)\]}]*\Z")
_KNOWN_FILE: Final[re.Pattern[str]] = re.compile(
    r"[^.]\.(?:yaml|yml|json|jsonl|toml|txt|md|csv|log|xml|py|parquet|zarr|npy|npz|mp4|png|jpg"
    r"|pdf|bin|safetensors|duckdb|db|sqlite|lock|tmp|so|dylib)[.)\]}]*\Z",
    re.IGNORECASE,
)
_RATIO: Final[re.Pattern[str]] = re.compile(
    r"\W*(?:\d+(?:\.\d+)?|[A-Za-z])/(?:\d[\d.]*|[A-Za-z])\W*"
)
# words with one slash that are English, not a directory
_SLASH_TEXT: Final[str] = (
    "and/or either/or n/a i/o w/o read/write input/output yes/no true/false on/off pass/fail "
    "he/she his/her km/h train/test train/val client/server"
)
# words that end a path (lower case only: a capitalised word is more likely a directory name)
_WORDS_TEXT: Final[str] = (
    "a an the and or nor but if then than so as of to in on at for from with without by into "
    "via vs is are was were be been has have had do does did can cannot could may must should "
    "would will not no it its this that these those there here again instead because while "
    "when after before failed fails failing missing found exist exists see run use denied "
    "error invalid"
)
_PROSE_SLASH: Final[frozenset[str]] = frozenset(_SLASH_TEXT.split())
_PROSE_WORDS: Final[frozenset[str]] = frozenset(_WORDS_TEXT.split())
_CLOSERS: Final[dict[str, str]] = {")": "(", "]": "[", "}": "{"}


def _unbalanced_closer(span: str) -> bool:
    opener = _CLOSERS.get(span[-1:])
    return opener is not None and span.count(opener) < span.count(span[-1])


def _trim_closers(text: str, start: int, end: int) -> int:
    """``end`` moved left over closing brackets that were opened before the path ("(see /a/b)")."""
    span = text[start:end]
    excess = {close: span.count(close) - span.count(open_) for close, open_ in _CLOSERS.items()}
    while end > start + 1 and excess.get(text[end - 1], 0) > 0:
        excess[text[end - 1]] -= 1
        end -= 1
    return end


def _is_path_word(word: str, separators: str, *, adjacent: bool, ends_clause: bool) -> bool:
    """Whether a later word (it has a separator) continues the path."""
    count = sum(word.count(s) for s in separators)
    if count >= 2 or word[-1] in separators or _ANY_EXTENSION.search(word) is not None:
        return True
    if not adjacent or word.strip("().[]{}!?").lower() in _PROSE_SLASH:
        return False
    return _RATIO.fullmatch(word) is None and (word[0].isupper() or ends_clause)


def _path_end(text: str, head: re.Match[str]) -> int:
    """The end of the unquoted path that starts with ``head`` (spaces inside it included)."""
    end = pos = head.end()
    first = head.group()
    if first[-1] in ".,:;!?" or _unbalanced_closer(first):
        return end
    separators = "\\/" if head.lastgroup == "win" else "/"
    gap = 0
    while gap <= _MAX_GAP and pos - head.start() < _MAX_PATH_CHARS:
        following = _NEXT_WORD.match(text, pos)
        if following is None:
            break
        word = following.group(1)
        pos = following.end(1)
        if word in _PROSE_WORDS or word.startswith("--") or "=" in word:
            break
        if _ABSOLUTE_START.match(word) is not None:
            break  # the next path: the caller's scan handles it
        if any(s in word for s in separators):
            path_like = _is_path_word(
                word,
                separators,
                adjacent=gap == 0,
                ends_clause=_CLAUSE_END.match(text, pos) is not None,
            )
        else:
            path_like = _KNOWN_FILE.search(word) is not None
        if path_like:
            end, gap = pos, 0
        else:
            gap += 1
        if word[-1] in ".!?" or _unbalanced_closer(text[head.start() : pos]):
            break
    return end


def scrub_paths(text: str, *, single_component: bool = False, uris: UriMode = "all") -> str:
    """``text`` with absolute paths (and URIs per ``uris``) replaced by ``<path>``.

    ``single_component`` also replaces an unquoted one-component POSIX path (``/etc``); without it
    such a word is kept (quoted paths are always replaced). Nothing is truncated.
    """
    quoted, heads = _PATTERNS[uris]
    text = quoted.sub(lambda m: f"{m['q']}{PATH_PLACEHOLDER}{m['q']}", text)
    parts: list[str] = []
    copied = cursor = 0
    while (head := heads.search(text, cursor)) is not None:
        end = _trim_closers(text, head.start(), _path_end(text, head))
        span = text[head.start() : end]
        if head.lastgroup == "posix" and not single_component and span.count("/") < 2:
            cursor = head.end()
            continue
        parts += [text[copied : head.start()], PATH_PLACEHOLDER]
        copied = cursor = end
    parts.append(text[copied:])
    return "".join(parts)
