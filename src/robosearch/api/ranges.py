"""HTTP ``Range`` header parsing (RFC 9110 section 14) for byte-range media streaming.

Pure functions, no I/O. Policy:

* no header, or a unit other than ``bytes``: the header is ignored (serve the whole file);
* several ranges (``bytes=0-1,5-6``): ignored too (RFC 9110 lets a server serve the whole
  representation; the video players this API serves only send single ranges);
* a malformed or unsatisfiable single range raises :class:`RangeNotSatisfiableError` (416).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

__all__ = ["ByteRange", "RangeNotSatisfiableError", "parse_range"]

_SPEC: Final[re.Pattern[str]] = re.compile(r"(\d{0,19})-(\d{0,19})")


class RangeNotSatisfiableError(ValueError):
    """The requested range is malformed or lies outside the representation."""


@dataclass(frozen=True, slots=True)
class ByteRange:
    """An inclusive byte range ``[start, end]`` of a representation."""

    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    def content_range(self, size: int) -> str:
        return f"bytes {self.start}-{self.end}/{size}"


def parse_range(header: str | None, size: int) -> ByteRange | None:
    """The single satisfiable range of ``header`` over ``size`` bytes, or ``None`` to serve all."""
    if header is None or not header.strip():
        return None
    unit, sep, spec = header.partition("=")
    if not sep or unit.strip().lower() != "bytes":
        return None
    spec = spec.strip()
    if "," in spec:
        return None
    match = _SPEC.fullmatch(spec)
    if match is None:
        raise RangeNotSatisfiableError(f"malformed Range header {header[:64]!r}")
    first, last = match.group(1), match.group(2)
    if not first and not last:
        raise RangeNotSatisfiableError("empty byte range")
    if not first:  # suffix: the last N bytes
        n = int(last)
        if n == 0 or size == 0:
            raise RangeNotSatisfiableError("empty suffix range")
        return ByteRange(max(0, size - n), size - 1)
    start = int(first)
    if start >= size:
        raise RangeNotSatisfiableError(f"range start {start} is beyond the {size} byte file")
    if not last:
        return ByteRange(start, size - 1)
    end = int(last)
    if end < start:
        raise RangeNotSatisfiableError("range end is before range start")
    return ByteRange(start, min(end, size - 1))
