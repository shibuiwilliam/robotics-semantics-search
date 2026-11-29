"""Event-prioritised keyframe selection on PERSISTED frame timestamps (invariant 2).

Rule (ADR-0004 decision 3): of the ``count`` frames, up to ``max_event_frames`` go to the
nearest persisted frame of each event inside the segment window (earliest event first); the
remaining slots are uniformly spaced over the window frames and include its first and last
frame. The chosen indices are unique and time ordered; the times are always entries of
``frame_timestamps_sec``, never ``k / fps``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from robosearch.storage.video_io import frame_index_range

__all__ = ["KeyframePlan", "select_keyframes"]

F64 = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class KeyframePlan:
    """``indices`` into the video's frame array and the persisted ``times_sec`` of those frames."""

    indices: tuple[int, ...]
    times_sec: tuple[float, ...]


def _nearest(window_ts: F64, t_sec: float) -> int:
    """Index (into ``window_ts``) of the frame nearest to ``t_sec``; a tie goes to the earlier."""
    pos = int(np.searchsorted(window_ts, t_sec, side="left"))
    if pos <= 0:
        return 0
    if pos >= window_ts.shape[0]:
        return window_ts.shape[0] - 1
    return pos if abs(window_ts[pos] - t_sec) < abs(window_ts[pos - 1] - t_sec) else pos - 1


def select_keyframes(
    frame_timestamps_sec: F64,
    start_sec: float,
    end_sec: float,
    event_times_sec: Sequence[float],
    count: int,
    *,
    max_event_frames: int | None = None,
) -> KeyframePlan:
    """Pick at most ``count`` frames of the window ``[start_sec, end_sec]`` (inclusive).

    Args:
        frame_timestamps_sec: persisted ``(F,)`` float64 timestamps of the camera (strictly
            increasing), simulation seconds from episode start.
        start_sec, end_sec: segment window in the same frame.
        event_times_sec: times of the physics events of the segment (any order; times outside the
            window are ignored).
        count: number of keyframes wanted (``>= 1``).
        max_event_frames: cap on event-driven frames (default ``count - 2`` so the first and last
            frame of the window stay available, ``>= 0``).

    Returns:
        A plan with ``min(count, frames in window)`` frames; empty when the window holds none.
        A window with at most ``count`` frames returns all of them.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    cap = max(count - 2, 0) if max_event_frames is None else max_event_frames
    if cap < 0 or cap > count:
        raise ValueError(f"max_event_frames must be in [0, count], got {cap}")
    ts = np.asarray(frame_timestamps_sec, dtype=np.float64)
    i0, i1 = frame_index_range(ts, start_sec, end_sec)
    n = i1 - i0
    if n <= 0:
        return KeyframePlan((), ())
    window = ts[i0:i1]
    if n <= count:
        chosen = list(range(n))
    else:
        picked: list[int] = []
        for t in sorted(t for t in event_times_sec if np.isfinite(t) and start_sec <= t <= end_sec):
            j = _nearest(window, float(t))
            if j not in picked:
                picked.append(j)
            if len(picked) >= cap:
                break
        slots = count - len(picked)
        uniform = np.round(np.linspace(0, n - 1, num=max(slots, 1))).astype(np.int64).tolist()
        chosen = list(picked)
        if slots >= 1:
            chosen.extend(j for j in uniform[:slots] if j not in chosen)
        while len(chosen) < count:  # a uniform slot collided with an event frame: farthest point
            taken = np.asarray(sorted(chosen), dtype=np.int64)
            free = np.setdiff1d(np.arange(n, dtype=np.int64), taken, assume_unique=True)
            gap = np.abs(free[:, None] - taken[None, :]).min(axis=1)
            chosen.append(int(free[int(np.argmax(gap))]))  # argmax: first (earliest) maximiser
    ordered = sorted(chosen[:count])
    idx = tuple(i0 + j for j in ordered)
    return KeyframePlan(idx, tuple(float(ts[i]) for i in idx))
