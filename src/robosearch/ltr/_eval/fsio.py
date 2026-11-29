"""Atomic file output of the harness (nothing outside ``data/reports/p3-eval/`` is ever written)."""

from __future__ import annotations

import contextlib
import json
import os
import uuid
from pathlib import Path

__all__ = ["atomic_write_bytes", "canonical_json"]


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (temp file in the same directory, fsync, rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def canonical_json(obj: object, *, indent: int | None = None) -> str:
    """Sorted-key JSON without NaN (``indent`` for the human-readable files)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=None if indent else (",", ":"),
        indent=indent,
        allow_nan=False,
    )
