"""Frame times for Pass 2: video frame ``k`` is the stored physics step nearest to ``k / fps``.

CLAUDE.md 1.3 / invariant 2: ``data.time`` is the sync key. Frame ``k`` targets the *time*
``k / fps``; the replayed state is the stored step whose ``time`` is nearest (``searchsorted`` on
the stored axis, never ``round(t / dt)`` index arithmetic between 500 Hz and 30 fps) and the value
persisted in ``frame_timestamps_sec`` is that step's exact ``time`` (a member of the stored array
by construction). Pure NumPy; no mujoco, no I/O.

SLA bound: ``abs(ts[k] - k / fps) <= timestep / 2`` (plus ``BOUND_EPS_SEC`` of float slack, the
same tolerance ``storage.zarr_store.write_frame_timestamps`` enforces at write time). On a regular
grid the nearest step is always within half a step. On an irregular axis (a gap wider than one
step, or a first step later than ``timestep / 2``) the frames that cannot satisfy the bound are
not rendered: the plan keeps the longest valid *prefix* ``k = 0..K-1`` (frame index ``k`` must keep
meaning ``k / fps``) and reports how many were dropped; if frame 0 itself is out of bound the
episode cannot be rendered and ``ValueError`` is raised.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

__all__ = ["BOUND_EPS_SEC", "FramePlan", "plan_frames"]

BOUND_EPS_SEC: Final[float] = 1e-12
"""Float slack on the ``timestep / 2`` bound (equal to ``zarr_store``'s write-time check)."""

F64 = NDArray[np.float64]
I64 = NDArray[np.int64]


@dataclass(frozen=True)
class FramePlan:
    """Which stored step each video frame replays."""

    step_index: I64  # shape: (F,) index into the stored time axis
    timestamps_sec: F64  # shape: (F,) == time[step_index], exactly (float64 seconds)
    n_dropped: int  # frames beyond the valid prefix (0 on a regular grid)
    max_abs_error_sec: float  # max |timestamps_sec[k] - k / fps| over the kept frames

    @property
    def n_frames(self) -> int:
        return int(self.step_index.shape[0])


def plan_frames(time_sec: F64, fps: float, timestep_sec: float) -> FramePlan:
    """Map frames ``k = 0 .. floor(duration * fps)`` to nearest stored steps.

    Args:
        time_sec: stored ``data.time`` (float64, strictly increasing, shape ``(T,)``).
        fps: video frame rate (> 0).
        timestep_sec: physics timestep of the episode (> 0); half of it bounds the sync error.

    Ties (a target exactly midway between two steps) pick the earlier step. The last frame is
    the largest ``k`` with ``k / fps <= time[-1] + timestep / 2`` (the span the bound can cover).

    Raises:
        ValueError: invalid inputs, or frame 0 cannot be placed within ``timestep / 2``.
    """
    if not (math.isfinite(fps) and fps > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not (math.isfinite(timestep_sec) and timestep_sec > 0.0):
        raise ValueError(f"timestep_sec must be finite and > 0, got {timestep_sec!r}")
    time = np.asarray(time_sec, dtype=np.float64)
    if time.ndim != 1 or time.shape[0] < 1:
        raise ValueError("time must be 1-D with at least one step")
    if not bool(np.isfinite(time).all()):
        raise ValueError("time must be finite")
    if time.shape[0] > 1 and not bool((np.diff(time) > 0.0).all()):
        raise ValueError("time must be strictly increasing")

    half = timestep_sec / 2.0
    k_max = max(0, math.floor((float(time[-1]) + half) * fps + 1e-9))
    target = np.arange(k_max + 1, dtype=np.float64) / fps

    pos = np.searchsorted(time, target, side="left")
    hi = np.minimum(pos, time.shape[0] - 1)
    lo = np.maximum(pos - 1, 0)
    pick: I64 = np.where(np.abs(time[lo] - target) <= np.abs(time[hi] - target), lo, hi).astype(
        np.int64
    )
    error = np.abs(time[pick] - target)
    valid = error <= half + BOUND_EPS_SEC
    if not bool(valid[0]):
        raise ValueError(
            f"frame 0 (t = 0 s) has no stored step within timestep/2 = {half:.6g} s "
            f"(first stored time {time[0]:.6g} s); cannot satisfy the video-physics sync SLA"
        )
    n_valid = int(valid.shape[0]) if bool(valid.all()) else int(np.argmin(valid))
    pick = pick[:n_valid]
    stamps: F64 = np.array(time[pick], dtype=np.float64, copy=True)
    return FramePlan(
        step_index=pick,
        timestamps_sec=stamps,
        n_dropped=(k_max + 1) - n_valid,
        max_abs_error_sec=float(error[:n_valid].max()),
    )
