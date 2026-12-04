"""Whole-host CPU busy fraction of the latency validity rule ``adr-0020-v1`` (ADR-0020 item 2).

Pure arithmetic over injected tick values; the real sources are touched only by the optional smoke
test at the end (skipped off darwin / Linux).
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from typing import Any

import pytest

from robosearch.ltr._eval.config import load_eval_config
from robosearch.ltr._eval.hostcpu import (
    MACH_SOURCE,
    PROC_STAT_SOURCE,
    CpuTicks,
    Sample,
    busy_fraction,
    default_tick_source,
    mach_tick_source,
    parse_proc_stat,
    proc_stat_tick_source,
    window_stats,
)
from robosearch.ltr._eval.latency import precondition_fields, wait_for_preconditions
from robosearch.ltr._eval.latency_gate import validity_problems

pytestmark = pytest.mark.unit

CFG = load_eval_config()
HC = CFG.latency.host_cpu

PROC_STAT = """\
cpu  1000 50 300 8000 200 10 20 5 7 0
cpu0 500 25 150 4000 100 5 10 3 4 0
cpu1 500 25 150 4000 100 5 10 2 3 0
intr 123456 1 2 3
ctxt 98765
btime 1700000000
"""


# ------------------------------------------------------------------------- tick-delta arithmetic
def test_busy_is_user_system_nice_over_all_ticks() -> None:
    prev = CpuTicks(user=100, system=50, nice=10, idle=840)
    cur = CpuTicks(user=130, system=60, nice=10, idle=1000)
    # busy delta 30 + 10 + 0 = 40, idle delta 160
    assert busy_fraction(prev, cur) == pytest.approx(40 / 200)


def test_an_idle_and_a_saturated_interval() -> None:
    base = CpuTicks(user=0, system=0, nice=0, idle=0)
    assert busy_fraction(base, CpuTicks(user=0, system=0, nice=0, idle=1800)) == 0.0
    assert busy_fraction(base, CpuTicks(user=900, system=800, nice=100, idle=0)) == 1.0


def test_wrapping_counters_are_taken_modulo() -> None:
    mod = 2**32
    prev = CpuTicks(user=mod - 10, system=5, nice=0, idle=mod - 30, modulus=mod)
    cur = CpuTicks(user=20, system=15, nice=0, idle=50, modulus=mod)
    # user delta 30, system 10, idle 80
    assert busy_fraction(prev, cur) == pytest.approx(40 / 120)


def test_no_sample_for_a_reset_counter_mixed_sources_or_no_ticks() -> None:
    prev = CpuTicks(user=100, system=50, nice=10, idle=840)
    assert busy_fraction(prev, CpuTicks(user=90, system=50, nice=10, idle=900)) is None
    assert busy_fraction(prev, prev) is None  # no tick elapsed
    wrapped = CpuTicks(user=130, system=60, nice=10, idle=1000, modulus=2**32)
    assert busy_fraction(prev, wrapped) is None


def test_window_stats_keep_only_the_last_window() -> None:
    samples = [Sample(float(t), float(t + 1), b) for t, b in enumerate([0.9, 0.1, 0.2, 0.3])]
    stats = window_stats(samples, now=4.0, window_sec=3.0)
    assert stats.n_samples == 3  # the sample ending at 1.0 is outside (1.0, 4.0]
    assert stats.mean == pytest.approx(0.2) and stats.max == pytest.approx(0.3)
    assert stats.wall_sec == 3.0
    empty = window_stats([], now=4.0, window_sec=3.0)
    assert (empty.mean, empty.max, empty.n_samples, empty.wall_sec) == (None, None, 0, 0.0)


# ------------------------------------------------------------------------------- /proc/stat
def test_proc_stat_aggregate_line_is_parsed() -> None:
    ticks = parse_proc_stat(PROC_STAT)
    # user 1000, nice 50, system 300 + irq 10 + softirq 20 + steal 5, idle 8000 + iowait 200
    assert ticks == CpuTicks(user=1000, system=335, nice=50, idle=8200)


def test_short_and_malformed_proc_stat() -> None:
    assert parse_proc_stat("cpu  1 2 3 4\n") == CpuTicks(user=1, system=3, nice=2, idle=4)
    assert parse_proc_stat("cpu  1 2 3\n") is None
    assert parse_proc_stat("cpu  1 x 3 4\n") is None
    assert parse_proc_stat("cpu0 1 2 3 4\n") is None  # only the aggregate line counts
    assert parse_proc_stat("") is None


def test_proc_stat_source_reads_a_file_and_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "stat"
    path.write_text(PROC_STAT, encoding="ascii")
    source = proc_stat_tick_source(path)
    assert source.name == PROC_STAT_SOURCE
    assert source.read() == parse_proc_stat(PROC_STAT)
    assert proc_stat_tick_source(tmp_path / "missing").read() is None


# --------------------------------------------------------------------- unavailable -> invalid
def test_an_unsupported_platform_has_no_source() -> None:
    assert default_tick_source("win32") is None
    assert default_tick_source("freebsd14") is None


def test_no_source_gives_an_invalid_block_without_waiting() -> None:
    sleeps: list[float] = []
    pre = wait_for_preconditions(
        CFG.latency,
        sampler=None,
        clock=lambda: 5.0,
        sleep=sleeps.append,
        process_check=lambda: False,
        lock_check=lambda: True,
    )
    assert pre.settled is False and pre.source is None and sleeps == []
    block = {
        "latency_valid": True,
        **precondition_fields(pre, lock_ok_at_start=True, n_cpu=4, host_cpu=HC),
    }
    problems = validity_problems(block, CFG)
    assert any("no host CPU sampler" in p for p in problems)
    assert any("settled is not true" in p for p in problems)


def test_a_source_that_always_fails_never_settles() -> None:
    from robosearch.ltr._eval.hostcpu import TickSource

    now = [0.0]

    def sleep(sec: float) -> None:
        now[0] += sec

    lat = CFG.latency.model_copy(update={"settle_max_wait_sec": 90.0})
    pre = wait_for_preconditions(
        lat,
        sampler=TickSource("broken", lambda: None),
        clock=lambda: now[0],
        sleep=sleep,
        process_check=lambda: False,
        lock_check=lambda: True,
    )
    assert pre.settled is False and pre.wait_sec == 90.0
    assert pre.stats is not None and pre.stats.n_samples == 0 and pre.stats.mean is None


# ------------------------------------------------------------------- the real source (smoke)
@pytest.mark.skipif(
    not (sys.platform == "darwin" or sys.platform.startswith("linux")),
    reason="the host CPU source exists on darwin and Linux only",
)
def test_the_real_source_reads_two_increasing_snapshots() -> None:
    source = default_tick_source()
    assert source is not None
    assert source.name == (MACH_SOURCE if sys.platform == "darwin" else PROC_STAT_SOURCE)
    first = source.read()
    second = source.read()
    assert first is not None and second is not None
    total_first = first.user + first.system + first.nice + first.idle
    assert total_first > 0
    busy = busy_fraction(first, second)
    assert busy is None or 0.0 <= busy <= 1.0  # back-to-back reads may see no tick


# ------------------------------------------------------------------- the Mach call (faked)
class _FakeFunc:
    """A ctypes foreign function stand-in: accepts argtypes / restype, forwards the call."""

    def __init__(self, impl: Any) -> None:
        self.impl = impl
        self.argtypes: list[Any] = []
        self.restype: Any = None

    def __call__(self, *args: Any) -> Any:
        return self.impl(*args)


class _FakeLibSystem:
    """``host_statistics`` fills CPU_STATE_USER, _SYSTEM, _IDLE, _NICE (in that order)."""

    def __init__(self, values: tuple[int, int, int, int], code: int = 0, count: int = 4) -> None:
        self.calls: list[tuple[int, int]] = []

        def host_statistics(host: int, flavor: int, buf: Any, count_ref: Any) -> int:
            self.calls.append((host, flavor))
            for i, value in enumerate(values):
                buf[i] = value
            count_ref._obj.value = count  # ctypes.byref(c_uint32)
            return code

        self.mach_host_self = _FakeFunc(lambda: 77)
        self.host_statistics = _FakeFunc(host_statistics)


def _patch_libsystem(monkeypatch: pytest.MonkeyPatch, lib: _FakeLibSystem) -> None:
    def cdll(path: str, *args: Any, **kwargs: Any) -> _FakeLibSystem:
        assert path == "/usr/lib/libSystem.dylib"
        return lib

    monkeypatch.setattr(ctypes, "CDLL", cdll)


def test_the_mach_counters_are_read_in_their_order(monkeypatch: pytest.MonkeyPatch) -> None:
    lib = _FakeLibSystem((11, 22, 33, 44))  # USER, SYSTEM, IDLE, NICE
    _patch_libsystem(monkeypatch, lib)
    source = mach_tick_source()
    assert source is not None and source.name == MACH_SOURCE
    assert source.read() == CpuTicks(user=11, system=22, nice=44, idle=33, modulus=2**32)
    assert lib.calls == [(77, 3)]  # mach_host_self(), HOST_CPU_LOAD_INFO


@pytest.mark.parametrize(("code", "count"), [(5, 4), (0, 3), (0, 5)])
def test_a_failed_mach_call_gives_no_ticks(
    monkeypatch: pytest.MonkeyPatch, code: int, count: int
) -> None:
    _patch_libsystem(monkeypatch, _FakeLibSystem((1, 2, 3, 4), code=code, count=count))
    source = mach_tick_source()
    assert source is not None and source.read() is None


def test_a_missing_libsystem_gives_no_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def cdll(path: str, *args: Any, **kwargs: Any) -> object:
        raise OSError("no such library")

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert mach_tick_source() is None
    assert default_tick_source("darwin") is None
