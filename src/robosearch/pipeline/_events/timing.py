"""The one tolerance of event-time window membership.

Event times are raw ``float64`` seconds (``t_sec`` of a sample, possibly interpolated, e.g.
``2.0519999999999956``) while every segment bound lives on the integer **microsecond grid**
(``segmenter``: ``start_us / 1e6``; the event-phase intervals are even *rounded from* the event
times). A raw event time can therefore sit up to half a grid step (0.5 microseconds) plus float
noise on the wrong side of the bound that was rounded from it, and a half-open compare then loses
the very event that opened the phase.

``EVENT_TIME_ATOL_SEC`` is 1 microsecond: twice the worst grid rounding error (5e-7 s) and three
orders of magnitude below the 2 ms physics step, so it can never move an event across a real
sample. It is applied as a *shift* of both bounds (``start - atol <= t < end - atol``, the
convention of ``segmenter.window_slice``), never as a widening: every event belongs to exactly one
window of a partition, the one whose bound it was rounded to. The right-closed final window of an
episode accepts ``t <= end + atol`` instead.

Changing this value changes the annotation bytes: bump ``ANNOTATION_LAYOUT_VERSION``.
"""

from __future__ import annotations

from typing import Final

__all__ = ["EVENT_TIME_ATOL_SEC"]

EVENT_TIME_ATOL_SEC: Final[float] = 1.0e-6
