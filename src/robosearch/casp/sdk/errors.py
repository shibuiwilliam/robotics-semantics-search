"""Errors of the CaSP SDK (ADR-0024 D-2, D-4): structured, scrubbed, with close-match hints.

``SdkError`` is the ``PrimitiveError`` class of the repair loop: a closed-vocabulary violation, a
wrong argument type, a cap exceeded or an unknown name. Its ``message`` and ``hint`` never contain
an absolute path (they are scrubbed) and quote user-supplied values only after truncation, because
an error text goes back to the generator inside a data field (red-team S19, S20).

A lookup of something that does not exist (an unknown episode id, an episode without a family)
is NOT an error: those primitives return empty values (ADR-0024 D-13 flag 4).
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Sequence
from typing import Final

from robosearch.schemas import ValidationErrorInfo

__all__ = [
    "SdkError",
    "close_matches",
    "describe",
    "quote",
    "scrub",
    "unknown_name",
]

_PATH_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w.])(?:[A-Za-z]:\\|~/|/)[\w.\-/\\]+")
# Secret-shaped tokens (the idea of casp/lang/scrub.py, copied because the SDK may not import
# casp.lang): well-known key prefixes, ``NAME_KEY=value`` pairs, ``Bearer <token>`` and any long
# mixed alphanumeric token. Error text goes back to the generator and into traces.
_SECRET_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:AIza|sk-|ghp_|gho_|xoxb-|xoxp-|AKIA|hf_)[A-Za-z0-9_\-]{8,}"
)
_SECRET_PAIR_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b[\w.\-]*(?:key|token|secret|password|passwd|credential)[\w.\-]*\s*=\s*\S+"
)
_BEARER_RE: Final[re.Pattern[str]] = re.compile(r"(?i)\bBearer\s+\S+")
_LONG_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"(?<![\w\-])[A-Za-z0-9_\-]{32,}(?![\w\-])")
_MAX_QUOTE: Final[int] = 60
_MAX_MESSAGE: Final[int] = 1000
_MAX_HINT: Final[int] = 500


def scrub(text: str, limit: int = _MAX_MESSAGE) -> str:
    """Remove path-like substrings and secret-shaped tokens and cut to ``limit`` characters."""
    cleaned = _PATH_RE.sub("<path>", text)
    cleaned = _SECRET_PAIR_RE.sub("<redacted>", cleaned)
    cleaned = _BEARER_RE.sub("<redacted>", cleaned)
    cleaned = _SECRET_PREFIX_RE.sub("<redacted>", cleaned)
    cleaned = _LONG_TOKEN_RE.sub(_mask_long_token, cleaned)
    cleaned = " ".join(cleaned.split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1] + "…"


def _mask_long_token(match: re.Match[str]) -> str:
    token = match.group(0)
    mixed = any(c.isdigit() for c in token) and any(c.isalpha() for c in token)
    return "<redacted>" if mixed else token


def quote(value: object) -> str:
    """A short, scrubbed rendering of a user-supplied scalar for an error message."""
    if isinstance(value, str):
        return repr(scrub(value, _MAX_QUOTE))
    if value is None or isinstance(value, bool | int | float):
        return repr(value)
    return describe(value)


def describe(value: object) -> str:
    """The type name of ``value`` (never its content)."""
    return type(value).__name__


def close_matches(word: str, options: Iterable[str], n: int = 3) -> list[str]:
    """Up to ``n`` options close to ``word`` (difflib), best first."""
    return difflib.get_close_matches(word, list(options), n=n, cutoff=0.5)


class SdkError(Exception):
    """A primitive refused its arguments (class ``PrimitiveError`` for the repair loop).

    ``code`` is a CamelCase identifier (``UnknownField``, ``WrongType``, ``RowCap``, ...).
    """

    error_class = "PrimitiveError"

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        self.code = code
        self.message = scrub(message, _MAX_MESSAGE)
        self.hint = None if hint is None else scrub(hint, _MAX_HINT)
        super().__init__(f"{code}: {self.message}")

    def to_info(self, line: int | None = None) -> ValidationErrorInfo:
        """The structured form the repair loop feeds back to the generator."""
        return ValidationErrorInfo(code=self.code, line=line, message=self.message, hint=self.hint)


def unknown_name(
    kind: str, name: str, options: Sequence[str], *, code: str = "UnknownName"
) -> SdkError:
    """An ``SdkError`` for ``name`` that is not one of ``options`` with close-match hints."""
    close = close_matches(name, options)
    if close:
        hint = f"did you mean {', '.join(close)}? valid {kind}s: {', '.join(options)}"
    else:
        hint = f"valid {kind}s: {', '.join(options)}"
    return SdkError(code, f"unknown {kind} {quote(name)}", hint)
