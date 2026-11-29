"""Dependency-free image helpers shared by the local providers (private).

``encode_png`` writes a deterministic 8-bit RGB PNG with ``zlib`` only (no Pillow), used for
the Ollama ``images`` field and for the temporary files ``mlx-vlm`` wants.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = ["check_frame", "encode_png"]

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def check_frame(frame: NDArray[np.uint8]) -> None:
    """Raise ``ValueError`` unless ``frame`` is a non-empty ``(H, W, 3)`` uint8 array."""
    if frame.dtype != np.uint8:
        raise ValueError(f"frames must be uint8, got {frame.dtype}")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError(f"frames must be (H, W, 3), got {frame.shape}")


def _chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))


def encode_png(frame: NDArray[np.uint8]) -> bytes:
    """Encode an ``(H, W, 3)`` uint8 RGB frame as PNG bytes (deterministic)."""
    check_frame(frame)
    height, width = int(frame.shape[0]), int(frame.shape[1])
    rows = np.ascontiguousarray(frame).reshape(height, width * 3)
    raw = np.concatenate([np.zeros((height, 1), dtype=np.uint8), rows], axis=1)  # filter 0
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        _PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
        + _chunk(b"IEND", b"")
    )


def encode_pngs(frames: Sequence[NDArray[np.uint8]]) -> list[bytes]:
    return [encode_png(f) for f in frames]
