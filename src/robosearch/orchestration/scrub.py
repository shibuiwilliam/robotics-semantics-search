"""Removal of secrets and absolute paths from stage output before it is printed or persisted
(invariant 14). Pure ``re``; the orchestration layer may not import the scrubbers of ``api`` or
``cli``.

Known roots (data directory, repository, home, temporary and interpreter directories) are removed
first by exact prefix, so spaces in them cannot leak; any other absolute path is then replaced.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Final

from robosearch.orchestration.config import REPO_ROOT

__all__ = ["MAX_TAIL_CHARS", "scrub", "scrub_tail"]

MAX_TAIL_CHARS: Final[int] = 4000
_PATH: Final[str] = "<path>"
_SECRET_ENV: Final[tuple[str, ...]] = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "ROBOSEARCH_S3_ACCESS_KEY_ID",
    "ROBOSEARCH_S3_SECRET_ACCESS_KEY",
    "ROBOSEARCH_CLICKHOUSE_PASSWORD",
)
_MIN_SECRET_CHARS: Final[int] = 6

_SECRETS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"(?i)\bBearer\s+[^\s'\"]+"), "Bearer <redacted>"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "<redacted>"),
    (re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+@"), "<redacted>@"),
    (
        re.compile(
            r"(?i)((?:api[-_]?key|access[-_]?key|key|token|secret|password|passwd|credential)"
            r"[\"']?\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;&\"'}\])]+)"
        ),
        r"\1<redacted>",
    ),
)
_QUOTED_PATH: Final[re.Pattern[str]] = re.compile(
    r"(?P<q>['\"`])(?:file://|~/|/(?![\s/]))(?:(?!(?P=q))[^\n])*(?P=q)"
)
_BARE_PATH: Final[re.Pattern[str]] = re.compile(
    r"file://[^\s'\"`<>]*"
    r"|(?<![\w.])~/[^\s'\"`<>:,;]*"
    # also directly after ':' ("path:/x", PATH lists); "://" never matches: the first slash is
    # followed by a slash and the second is preceded by one
    r"|(?<![\w.<>/~-])/(?![\s/])[^\s'\"`<>:,;()\[\]{}]+"
)


def _known_roots(extra: Iterable[Path | str]) -> list[str]:
    roots: list[str] = [str(r) for r in extra]
    roots += [str(REPO_ROOT), tempfile.gettempdir(), sys.prefix, sys.base_prefix]
    home = os.environ.get("HOME", "")
    if home:
        roots.append(home)
    # longest first, so a nested root is removed as a whole; "/" and "" are never a root
    return sorted({r for r in roots if len(r) > 1}, key=len, reverse=True)


def scrub(text: str, *, roots: Iterable[Path | str] = ()) -> str:
    """``text`` without secrets and absolute paths. ``roots``: extra directories to remove."""
    for name in _SECRET_ENV:
        value = os.environ.get(name, "")
        if len(value) >= _MIN_SECRET_CHARS:
            text = text.replace(value, "<redacted>")
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    for root in _known_roots(roots):
        text = re.sub(re.escape(root) + r"(?![\w-])[^\s'\"`<>:,;]*", _PATH, text)
    text = _QUOTED_PATH.sub(lambda m: f"{m['q']}{_PATH}{m['q']}", text)
    return _BARE_PATH.sub(_PATH, text)


def scrub_tail(lines: Sequence[str], *, max_chars: int = MAX_TAIL_CHARS) -> str:
    """The scrubbed end of ``lines``, at most ``max_chars`` characters."""
    return scrub("\n".join(lines))[-max_chars:]
