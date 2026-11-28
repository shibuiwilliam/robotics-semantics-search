"""Fake render worker that leaves scratch files in the shard's temp dir (ffmpeg-like)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.unit.sim import _fake_shard_workers as fw


def scratch_then_render(payload: Any, send: fw.Send) -> None:
    """Write a file below ``payload.tmp_dir`` (the dir the parent must sweep), then delegate."""
    scratch = Path(payload.tmp_dir) / "scratch" / "frames.bin"
    scratch.parent.mkdir(parents=True, exist_ok=True)
    scratch.write_bytes(b"x" * 1024)
    fw.fake_render_shard(payload, send)
