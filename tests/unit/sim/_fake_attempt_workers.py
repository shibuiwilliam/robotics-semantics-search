"""Importable fake attempt workers for the spawn-based client tests (no mujoco, no GL).

``spawn`` children import their target by module path. The good worker does what the real one does
on the storage side (sealed outcome first, frames as the commit marker) with synthetic frames, so
the client's spawn, read-back, error and deadline handling run without a renderer.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome
from robosearch.sim._attempt.frames_io import StoredFrame, write_attempt_frames
from robosearch.sim._attempt.spec import AttemptPayload, rgb_sha256
from robosearch.sim.er_keyframes import encode_png_rgb8
from robosearch.storage.agent_store import write_sealed_outcome
from robosearch.storage.lake_paths import LakePaths

Send = Callable[[object], None]

FAKE_FAILURE_MODE = FailureMode.slip
FAKE_DURATION_SEC = 7.123456  # deliberately not one of the frame times
FRAME_TIMES = (0.0, 1.0, 2.0, 3.0)


def good(payload: AttemptPayload, send: Send) -> None:
    """Sealed outcome (a slip), then four synthetic frames; the parent never sees the outcome."""
    send(("start", payload.attempt_key))
    lake = LakePaths(root=payload.lake_root)
    if payload.mode == "initial":  # one frame at t = 0, no outcome of any kind
        image = np.full((payload.height, payload.width, 3), 77, dtype=np.uint8)
        write_attempt_frames(
            lake,
            payload.attempt_key,
            [StoredFrame(encode_png_rgb8(image), 0.0, rgb_sha256(image))],
            camera=payload.camera,
            width=payload.width,
            height=payload.height,
            provenance={"gl_backend": "fake"},
            initial=True,
        )
        send(("ok", payload.attempt_key))
        return
    write_sealed_outcome(
        lake,
        payload.attempt_key,
        ERAttemptOutcome(
            task_success=False, failure_mode=FAKE_FAILURE_MODE, duration_sec=FAKE_DURATION_SEC
        ),
    )
    if payload.mode == "reference":
        send(("ok", payload.attempt_key))
        return
    frames: list[StoredFrame] = []
    for j, t in enumerate(FRAME_TIMES):
        image = np.full((payload.height, payload.width, 3), 40 * j + 10, dtype=np.uint8)
        frames.append(StoredFrame(encode_png_rgb8(image), t, rgb_sha256(image)))
    write_attempt_frames(
        lake,
        payload.attempt_key,
        frames,
        camera=payload.camera,
        width=payload.width,
        height=payload.height,
        provenance={"gl_backend": "fake"},
    )
    send(("ok", payload.attempt_key))


def invalid(payload: AttemptPayload, send: Send) -> None:
    send(("invalid", payload.attempt_key, "invalid knobs: ValidationError"))


def crash(payload: AttemptPayload, send: Send) -> None:
    send(("start", payload.attempt_key))
    os._exit(3)


def raise_with_path(payload: AttemptPayload, send: Send) -> None:
    raise RuntimeError("cannot open /Users/someone/secret/lake/file.json")


def no_frames(payload: AttemptPayload, send: Send) -> None:
    """Reports success without committing frames (a broken worker)."""
    send(("ok", payload.attempt_key))


def hang(payload: Any, send: Send) -> None:
    send(("start", payload.attempt_key))
    time.sleep(600)
