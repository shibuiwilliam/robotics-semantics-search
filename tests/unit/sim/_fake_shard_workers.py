"""Importable fake shard workers for the spawn-based runner tests (no mujoco, no GL).

``spawn`` children import their target by module path, so these live in a small module of
their own instead of the (heavier) test module.
"""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from typing import Any

Send = Callable[[object], None]


def echo(payload: list[Any], send: Send) -> None:
    for item in payload:
        send(("item", item))


def record_times(payload: float, send: Send) -> None:
    """Report [start, end] wall-clock times so a test can measure concurrency."""
    start = time.time()
    time.sleep(payload)
    send(("span", start, time.time()))


def hang_with_grandchild(payload: Any, send: Send) -> None:
    """Start a long-lived grandchild (like ffmpeg), report both pids, then hang."""
    child = subprocess.Popen(["sleep", "600"])
    send(("pids", os.getpid(), child.pid))
    time.sleep(600)


def stall_after_one(payload: Any, send: Send) -> None:
    send(("first",))
    time.sleep(600)


def crash_after_one(payload: Any, send: Send) -> None:
    send(("first",))
    os._exit(3)


def raise_error(payload: Any, send: Send) -> None:
    send(("first",))
    raise RuntimeError("boom inside the worker")


def hang_on_h_else_fast(payload: Any, send: Send) -> None:
    """Payload: list of ids; the shard containing an id that ends in ``H`` hangs after it."""
    for item in payload:
        send(("item", item))
        if item.endswith("H"):
            time.sleep(600)


def exit_hang_after_done(payload: Any, send: Send) -> None:
    """Return normally but leave a non-daemon-like hang: block in an atexit-ish sleep."""
    send(("item", "x"))
    # the wrapper sends the completion sentinel and closes the pipe; the process then lingers
    import atexit

    atexit.register(time.sleep, 600)


def fake_render_shard(payload: Any, send: Send) -> None:
    """Stand-in for ``render_shard``: no GL. Episode ids ending in ``H`` hang, ``X`` crash the
    process, ``E`` report an error; every other episode is reported rendered."""
    from robosearch.sim.pass2_render import EpisodeRenderResult

    for episode_id, _mode in payload.episodes:
        send(("start", episode_id))
        if episode_id.endswith("H"):
            time.sleep(600)
        if episode_id.endswith("X"):
            os._exit(3)
        if episode_id.endswith("E"):
            send(("error", episode_id, "RuntimeError: injected failure"))
            continue
        send(
            (
                "ok",
                episode_id,
                EpisodeRenderResult(
                    episode_id=episode_id,
                    n_frames=30,
                    cameras=tuple(payload.cameras),
                    n_dropped_frames=0,
                    max_ts_error_sec=0.0005,
                    timestep_sec=0.002,
                    mp4_bytes=1000,
                    depth_bytes=2000,
                    seg_bytes=500,
                    render_sec=0.01,
                ),
            )
        )
