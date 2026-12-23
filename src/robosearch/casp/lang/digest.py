"""Canonical bytes of a plain value, the input of the result digest used by replay (ADR-0024 D-5).

Dict keys and set members are sorted by their own canonical bytes; floats are rendered with 12
significant digits (``-0.0`` equals ``0.0``); every string is length-prefixed so no escaping is
ambiguous. Handles are not plain values: they must be rendered by the runtime before digesting.
"""

from __future__ import annotations

import math
from typing import Any, Final

from .tables import kind_of

_MAX_DEPTH: Final[int] = 64


def canonical_value_bytes(value: object) -> bytes:
    """The canonical encoding of ``value`` (None, bool, int, float, str, list, tuple, dict, set).

    Raises ``TypeError`` for any other type, a non-finite float or nesting deeper than 64.
    """
    out: list[bytes] = []
    _encode(value, out, 0)
    return b"".join(out)


def _encode(value: Any, out: list[bytes], depth: int) -> None:
    if depth > _MAX_DEPTH:
        raise TypeError("value is nested too deeply to digest")
    kind = kind_of(value)
    if value is None:
        out.append(b"n")
    elif kind is bool:
        out.append(b"T" if value else b"F")
    elif kind is int:
        out.append(b"i" + str(value).encode("ascii") + b";")
    elif kind is float:
        assert isinstance(value, float)
        number = value
        if not math.isfinite(number):
            raise TypeError("a non-finite float is not a plain value")
        text = "0" if number == 0.0 else format(number, ".12g")
        out.append(b"f" + text.encode("ascii") + b";")
    elif kind is str:
        assert isinstance(value, str)
        raw = value.encode("utf-8", errors="surrogatepass")
        out.append(b"s" + str(len(raw)).encode("ascii") + b":" + raw)
    elif kind is list or kind is tuple:
        out.append(b"[" if kind is list else b"(")
        for item in value:
            _encode(item, out, depth + 1)
        out.append(b"]" if kind is list else b")")
    elif kind is dict:
        pairs: list[tuple[bytes, bytes]] = []
        for key, item in value.items():
            kb: list[bytes] = []
            _encode(key, kb, depth + 1)
            vb: list[bytes] = []
            _encode(item, vb, depth + 1)
            pairs.append((b"".join(kb), b"".join(vb)))
        pairs.sort()
        out.append(b"{")
        for kb2, vb2 in pairs:
            out.append(kb2)
            out.append(vb2)
        out.append(b"}")
    elif kind is set:
        members: list[bytes] = []
        for item in value:
            mb: list[bytes] = []
            _encode(item, mb, depth + 1)
            members.append(b"".join(mb))
        members.sort()
        out.append(b"S[")
        out.extend(members)
        out.append(b"]")
    else:
        raise TypeError(f"{kind.__name__} is not a plain value")
