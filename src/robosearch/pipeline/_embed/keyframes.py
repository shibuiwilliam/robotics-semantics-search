"""Keyframe selection and decode planning (invariant 2: persisted timestamps, never ``k*fps``)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from robosearch.storage.video_io import frame_index_range

__all__ = ["plan_runs", "select_keyframe_indices"]

I64 = NDArray[np.int64]
F64 = NDArray[np.float64]


def select_keyframe_indices(
    frame_timestamps_sec: F64, start_sec: float, end_sec: float, fractions: Sequence[float]
) -> I64:
    """Frame indices of the keyframes of a segment window ``[start_sec, end_sec]``.

    For every fraction ``f`` the target time is ``start + f * (end - start)``; the chosen frame is
    the PERSISTED frame (``frame_timestamps_sec[i]``) nearest to it among the frames lying inside
    the window (inclusive), ties going to the earlier frame. Duplicates (sparse frames, tiny
    windows) collapse, so the result is strictly increasing and may be shorter than ``fractions``.
    An empty result means the window holds no persisted frame. Time frame: simulation seconds
    from episode start.
    """
    ts = np.asarray(frame_timestamps_sec, dtype=np.float64)
    i0, i1 = frame_index_range(ts, start_sec, end_sec)
    if i1 <= i0:
        return np.zeros(0, dtype=np.int64)
    cand = ts[i0:i1]
    targets = start_sec + np.asarray(fractions, dtype=np.float64) * (end_sec - start_sec)
    pos = np.clip(np.searchsorted(cand, targets, side="left"), 1, max(cand.shape[0] - 1, 1))
    left = np.clip(pos - 1, 0, cand.shape[0] - 1)
    right = np.clip(pos, 0, cand.shape[0] - 1)
    pick_right = np.abs(cand[right] - targets) < np.abs(cand[left] - targets)  # tie -> earlier
    chosen = np.where(pick_right, right, left).astype(np.int64) + i0
    return np.unique(chosen)


def plan_runs(
    indices: Sequence[int], *, max_run_frames: int, merge_gap_frames: int
) -> list[tuple[int, int]]:
    """Group frame indices into contiguous decode runs ``[start, stop)``.

    Sorted unique indices are merged into one run while the gap to the previous needed index is
    at most ``merge_gap_frames`` and the run spans at most ``max_run_frames`` frames, so one
    ffmpeg call serves several keyframes (its start-up dominates the cost of a few extra frames).
    Every index lies in exactly one run.
    """
    if max_run_frames < 1 or merge_gap_frames < 1:
        raise ValueError("max_run_frames and merge_gap_frames must be >= 1")
    runs: list[tuple[int, int]] = []
    for idx in sorted({int(i) for i in indices}):
        if runs:
            start, stop = runs[-1]
            if idx - (stop - 1) <= merge_gap_frames and idx + 1 - start <= max_run_frames:
                runs[-1] = (start, idx + 1)
                continue
        runs.append((idx, idx + 1))
    return runs
