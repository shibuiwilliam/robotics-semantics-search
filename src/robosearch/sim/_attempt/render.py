"""The four frames of an attempt (worker side; imports ``mujoco``).

The frames are the stored rows nearest to ``0, T/3, 2T/3, T`` (``T`` = the attempt's duration, the
last stored time). Each is rendered by restoring the stored row into a fresh ``MjData`` and calling
``mj_forward`` before ``update_scene`` (``sim.camera.restore_step``, invariant 5); its time is the
exact stored ``time`` of that row (invariant 2), never ``k * T / 3``. The renderer lives in a
``with`` block of the calling worker process (one GL context on its main thread, invariant 10,
ADR-0007); this module never starts a thread or a process.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robosearch.sim import import_mujoco
from robosearch.sim._attempt.spec import frame_targets
from robosearch.sim.camera import TelemetryState, restore_step, step_for_time

__all__ = ["RenderedFrame", "render_frames", "render_initial_frame"]

mj: Any = import_mujoco()


@dataclass(frozen=True)
class RenderedFrame:
    """One rendered frame: pixels ``(H, W, 3)`` uint8 RGB and its stored time."""

    image: NDArray[np.uint8]  # shape: (H, W, 3)
    t_sec: float
    step: int


@contextlib.contextmanager
def _scratch_cwd() -> Generator[None]:
    """Run with the system temp dir as cwd (MuJoCo appends ``MUJOCO_LOG.TXT`` to the cwd)."""
    previous = Path.cwd()
    os.chdir(tempfile.gettempdir())
    try:
        yield
    finally:
        os.chdir(previous)


def _render_steps(
    model: Any, state: TelemetryState, steps: list[int], *, camera: str, width: int, height: int
) -> list[RenderedFrame]:
    if int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, camera)) < 0:
        raise ValueError(f"camera {camera!r} is not defined in the model")
    glob = model.vis.global_
    glob.offwidth = max(int(glob.offwidth), width)
    glob.offheight = max(int(glob.offheight), height)
    data: Any = mj.MjData(model)
    frames: list[RenderedFrame] = []
    with _scratch_cwd(), mj.Renderer(model, height=height, width=width) as renderer:
        for step in steps:
            restore_step(model, data, state, step, mujoco_module=mj)  # mj_forward inside
            renderer.update_scene(data, camera=camera)
            rgb = np.array(renderer.render(), dtype=np.uint8, copy=True)
            frames.append(RenderedFrame(rgb, float(state.time_sec[step]), step))
    return frames


def render_frames(
    model: Any, state: TelemetryState, *, camera: str, width: int, height: int
) -> list[RenderedFrame]:
    """Render the four frames of ``state`` from ``camera`` at ``width`` x ``height``.

    Raises:
        ValueError: ``camera`` is not defined in the model.
    """
    duration = float(state.time_sec[-1])
    steps = [step_for_time(state.time_sec, t) for t in frame_targets(duration)]
    return _render_steps(model, state, steps, camera=camera, width=width, height=height)


def render_initial_frame(
    model: Any, state: TelemetryState, *, camera: str, width: int, height: int
) -> RenderedFrame:
    """Render stored row 0 of ``state`` (its ``t = 0`` sample) through the same path as frame F0
    of :func:`render_frames`: a fresh ``MjData``, ``restore_step`` (``mj_forward``), one frame.

    Raises:
        ValueError: ``camera`` is not defined in the model.
    """
    return _render_steps(model, state, [0], camera=camera, width=width, height=height)[0]
