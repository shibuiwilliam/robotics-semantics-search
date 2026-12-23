"""Scrub error text: no absolute paths, URLs, key-shaped tokens or object addresses (invariant 14).

Hand-written tokenizer (the ``re`` module is outside the allowed imports of contract C16).
"""

from __future__ import annotations

from typing import Final

_SEPARATORS: Final[frozenset[str]] = frozenset(" \t\r\n\"'`<>()[]{},;|")
_SECRET_PREFIXES: Final[tuple[str, ...]] = (
    "AIza",
    "sk-",
    "ghp_",
    "gho_",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "hf_",
)
_SECRET_WORDS: Final[tuple[str, ...]] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
)
_HOME_MARKERS: Final[tuple[str, ...]] = (
    "/Users/",
    "/home/",
    "/private/",
    "/var/",
    "/tmp/",
    "/etc/",
)
_HEX: Final[frozenset[str]] = frozenset("0123456789abcdefABCDEF")


def _scrub_token(token: str) -> str:
    core = token.rstrip(".:!?")
    tail = token[len(core) :]
    if len(core) <= 2:
        return token
    lowered = core.lower()
    if lowered.startswith("file:") or "://" in core:
        return "<url>" + tail
    if core.startswith("0x") and len(core) >= 6 and all(c in _HEX for c in core[2:]):
        return "<addr>" + tail
    if core.startswith(_SECRET_PREFIXES) and len(core) >= 12:
        return "<redacted>" + tail
    if "=" in core:
        left, _, right = core.partition("=")
        if any(word in left.upper() for word in _SECRET_WORDS) and right:
            return "<redacted>" + tail
    if (
        core.startswith(("/", "~", "./", "../"))
        or any(marker in core for marker in _HOME_MARKERS)
        or "\\" in core
        or (len(core) > 2 and core[1] == ":" and core[0].isalpha() and core[2] in "/\\")
        or core.count("/") >= 2
    ):
        return "<path>" + tail
    if (
        len(core) >= 32
        and any(c.isdigit() for c in core)
        and any(c.isalpha() for c in core)
        and all(c.isalnum() or c in "-_" for c in core)
    ):
        return "<redacted>" + tail
    return token


def scrub_text(text: str, limit: int = 300) -> str:
    """``text`` with paths, URLs, secrets and addresses replaced, cut to ``limit`` characters."""
    out: list[str] = []
    token: list[str] = []
    for ch in text:
        if ch in _SEPARATORS:
            if token:
                out.append(_scrub_token("".join(token)))
                token = []
            out.append(ch)
        else:
            token.append(ch)
    if token:
        out.append(_scrub_token("".join(token)))
    cleaned = "".join(out)
    if len(cleaned) > limit:
        cleaned = cleaned[: max(0, limit - 3)] + "..."
    return cleaned
