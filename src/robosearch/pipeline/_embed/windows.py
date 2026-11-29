"""Canonical segment windows -> fixed ``(window_len, C)`` model windows (``TSEmbedderSpec``)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = ["REASON_EMPTY_WINDOW", "REASON_NONFINITE_WINDOW", "to_model_windows"]

F32 = NDArray[np.float32]

REASON_EMPTY_WINDOW = "empty_window"
REASON_NONFINITE_WINDOW = "nonfinite_window"


def to_model_windows(
    window: F32,
    window_len: int,
    *,
    long_window: Literal["strided_mean", "centre_crop"] = "strided_mean",
    length_tolerance_samples: int = 2,
) -> tuple[F32, str | None]:
    """Cut/pad the ``canonical_50hz`` rows of one segment into model windows ``(k, L, C)``.

    ``window`` is ``(n, C)`` float32 at the encoder's sample rate (50 Hz, canonical frame);
    ``L = window_len``. Rules (``n`` = rows):

    * ``n == 0`` or any non-finite value: no window (``k == 0``) and a reason code;
    * ``n <= L``: one window, right-padded to ``L`` by repeating the last row (a short episode
      keeps its real samples; zero padding would invent a step);
    * ``L < n <= L + length_tolerance_samples``: one centre-cropped window (the right-closed last
      segment of an episode holds one extra sample);
    * longer (6 s segments): ``centre_crop`` keeps the central ``L`` rows; ``strided_mean`` returns
      overlapping windows at stride ``L // 2`` whose last window is end-anchored, so every row is
      covered; the caller embeds each and averages the rows.
    """
    if window.ndim != 2:
        raise ValueError(f"window must be (n, C), got shape {window.shape}")
    if window_len < 1:
        raise ValueError("window_len must be >= 1")
    n, channels = window.shape
    empty = np.zeros((0, window_len, channels), dtype=np.float32)
    if n == 0:
        return empty, REASON_EMPTY_WINDOW
    if not bool(np.isfinite(window).all()):
        return empty, REASON_NONFINITE_WINDOW
    x = np.ascontiguousarray(window, dtype=np.float32)
    if n <= window_len:
        pad = np.repeat(x[-1:], window_len - n, axis=0)
        return np.concatenate([x, pad], axis=0)[None], None
    if n <= window_len + length_tolerance_samples or long_window == "centre_crop":
        off = (n - window_len) // 2
        return x[off : off + window_len][None].copy(), None
    stride = max(window_len // 2, 1)
    starts = list(range(0, n - window_len + 1, stride))
    if starts[-1] != n - window_len:
        starts.append(n - window_len)
    return np.stack([x[s : s + window_len] for s in starts]), None
