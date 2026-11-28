"""G1 bullet 6: a 2.0 s window read from a stored episode of at least 8 s takes < 10 ms.

CLAUDE.md section 7 Phase 1 gate: "2 s Zarr window read < 10 ms". Warm handle, median of
repeated reads over varying window offsets (a 0.5 s stride is not chunk aligned, CLAUDE.md 4.1);
the 10 ms bound is kept, with one retry of the whole measurement when the machine is loaded.
"""

from __future__ import annotations

import statistics
import time as clock

import numpy as np
import pytest

from robosearch.storage.zarr_store import TelemetryReader, open_telemetry
from tests.sim_smoke._g1_corpus import Corpus
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim

BOUND_SEC = 0.010
REPEATS = 9
WINDOW_SEC = 2.0


def _measure(reader: TelemetryReader, t_end: float) -> list[float]:
    # window starts 0.0, 0.5, ... (sliding_2s stride) inside the episode, cycled
    starts = [s for s in np.arange(0.0, t_end - WINDOW_SEC, 0.5)][:REPEATS] or [0.0]
    samples: list[float] = []
    for i in range(REPEATS):
        t0 = float(starts[i % len(starts)])
        began = clock.perf_counter()
        window = reader.read_window(t0, t0 + WINDOW_SEC)
        samples.append(clock.perf_counter() - began)
        assert len(window.time) == 1000, (
            f"2.0 s at 500 Hz must be 1000 rows, got {len(window.time)}"
        )
    return samples


def test_two_second_window_read_under_10_ms(g1_corpus: Corpus) -> None:
    long_eps = [e for e in g1_corpus.episodes if e.duration_sec >= 8.0]
    assert long_eps, "no stored episode of at least 8 s in the corpus"
    eid = long_eps[0].episode_id
    medians: list[float] = []
    with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
        t_end = float(reader.read_array("time")[-1])
        for _ in range(3):  # warm-up (handles, codecs, thread pools)
            reader.read_window(0.0, WINDOW_SEC)
        for _attempt in range(2):
            medians.append(statistics.median(_measure(reader, t_end)))
            if medians[-1] < BOUND_SEC:
                break
    assert medians[-1] < BOUND_SEC, (
        f"2.0 s window median read {medians[-1] * 1e3:.2f} ms (attempts: "
        f"{[round(m * 1e3, 2) for m in medians]} ms), bound {BOUND_SEC * 1e3:.0f} ms"
    )
    print(f"g1 zarr window median ms per attempt: {[round(m * 1e3, 3) for m in medians]}")


def test_window_content_is_the_half_open_time_slice(g1_corpus: Corpus) -> None:
    eid = next(e.episode_id for e in g1_corpus.episodes if e.duration_sec >= 8.0)
    with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
        time = reader.read_array("time")
        qpos = reader.read_array("qpos")
        w = reader.read_window(1.0, 3.0, ["qpos"])
        # half-open [1.0, 3.0); `time` is accumulated in float so boundary values may sit
        # a few ulp below the nominal bound: compare with a tolerance far below one step.
        inside = np.flatnonzero((time >= 1.0 - 1e-6) & (time < 3.0 - 1e-6))
        lo, hi = int(inside[0]), int(inside[-1]) + 1
        assert hi - lo == 1000
        assert (w.index_start, w.index_stop) == (lo, hi)
        assert np.array_equal(w.time, time[lo:hi])
        assert np.array_equal(w.arrays["qpos"], qpos[lo:hi])
        w50 = reader.read_window_50hz(1.0, 3.0)
        assert w50.arrays["canonical_50hz"].shape == (100, 16)
