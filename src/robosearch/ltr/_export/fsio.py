"""Durable file primitives shared by the exporters (fsync file, fsync directory)."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["fsync_dir", "write_durable"]


def write_durable(path: Path, data: bytes) -> None:
    """Create ``path`` (must not exist), write ``data`` and fsync it before returning."""
    with open(path, "xb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def fsync_dir(path: Path) -> None:
    """fsync a directory so that its entries (new files / renames) survive a crash."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
