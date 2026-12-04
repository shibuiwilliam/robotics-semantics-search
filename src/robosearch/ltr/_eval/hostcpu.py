"""Whole-host CPU busy fraction for the latency validity rule ``adr-0020-v1`` (ADR-0020 item 2).

Busy over one sampling interval is ``(user + system + nice) / (user + system + nice + idle)`` of
the cumulative CPU tick counters summed over all logical CPUs, taken as deltas between two reads.
No new dependency (``psutil`` is deliberately not used):

* macOS: Mach ``host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, ...)`` through ``ctypes``
  (``/usr/lib/libSystem.dylib``); its four counters are 32-bit ``natural_t`` values that wrap, so
  deltas are taken modulo 2**32;
* Linux: the aggregate ``cpu`` line of ``/proc/stat``; ``irq``, ``softirq`` and ``steal`` count as
  system time, ``iowait`` as idle (``guest`` time is already inside ``user`` / ``nice``);
* anything else, or a failed read: no source (``None``), and the block is invalid (fail closed).

Everything except :func:`mach_tick_source` / :func:`proc_stat_tick_source` is pure: the statistics
run over an injected source, so tests never read the real host.
"""

from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "MACH_SOURCE",
    "PROC_STAT_SOURCE",
    "CpuTicks",
    "PreWindowStats",
    "Sample",
    "TickSource",
    "busy_fraction",
    "default_tick_source",
    "mach_tick_source",
    "parse_proc_stat",
    "proc_stat_tick_source",
    "window_stats",
]

MACH_SOURCE: Final[str] = "mach_host_statistics"
PROC_STAT_SOURCE: Final[str] = "proc_stat"
_HOST_CPU_LOAD_INFO: Final[int] = 3  # <mach/host_info.h>
_CPU_STATE_MAX: Final[int] = 4  # CPU_STATE_USER, _SYSTEM, _IDLE, _NICE (<mach/machine.h>)
_KERN_SUCCESS: Final[int] = 0
_NATURAL_MODULUS: Final[int] = 2**32


@dataclass(frozen=True, slots=True)
class CpuTicks:
    """Cumulative CPU ticks over all logical CPUs; ``modulus`` set when the counters wrap."""

    user: int
    system: int
    nice: int
    idle: int
    modulus: int | None = None


@dataclass(frozen=True, slots=True)
class TickSource:
    """A named tick reader; ``read()`` returns ``None`` when the read failed."""

    name: str
    read: Callable[[], CpuTicks | None]


@dataclass(frozen=True, slots=True)
class Sample:
    """The busy fraction of one interval ``[t_start, t_end]`` (monotonic seconds)."""

    t_start: float
    t_end: float
    busy: float


@dataclass(frozen=True, slots=True)
class PreWindowStats:
    """Busy statistics of the samples inside the pre-window (``None``: no sample)."""

    mean: float | None
    max: float | None
    n_samples: int
    wall_sec: float


def _delta(cur: int, prev: int, modulus: int | None) -> int:
    return (cur - prev) % modulus if modulus is not None else cur - prev


def busy_fraction(prev: CpuTicks, cur: CpuTicks) -> float | None:
    """Busy share of the interval between two reads, in ``[0, 1]``.

    ``None`` (no sample) when a counter went backwards (a reset without a known modulus), when the
    two reads come from sources with different wrap moduli, or when no tick elapsed.
    """
    if prev.modulus != cur.modulus:
        return None
    mod = cur.modulus
    busy_parts = (
        _delta(cur.user, prev.user, mod),
        _delta(cur.system, prev.system, mod),
        _delta(cur.nice, prev.nice, mod),
    )
    idle = _delta(cur.idle, prev.idle, mod)
    if idle < 0 or any(part < 0 for part in busy_parts):
        return None
    busy = sum(busy_parts)
    total = busy + idle
    if total <= 0:
        return None
    return busy / total


def window_stats(samples: Sequence[Sample], now: float, window_sec: float) -> PreWindowStats:
    """Statistics of the samples that ended within the last ``window_sec`` before ``now``."""
    inside = [s for s in samples if now - window_sec < s.t_end <= now]
    if not inside:
        return PreWindowStats(mean=None, max=None, n_samples=0, wall_sec=0.0)
    values = [s.busy for s in inside]
    return PreWindowStats(
        mean=math.fsum(values) / len(values),
        max=max(values),
        n_samples=len(values),
        wall_sec=inside[-1].t_end - inside[0].t_start,
    )


def parse_proc_stat(text: str) -> CpuTicks | None:
    """The aggregate ``cpu`` line of ``/proc/stat`` (``None`` when absent or malformed)."""
    for line in text.splitlines():
        fields = line.split()
        if not fields or fields[0] != "cpu":
            continue
        try:
            values = [int(v) for v in fields[1:]]
        except ValueError:
            return None
        if len(values) < 4 or any(v < 0 for v in values):
            return None
        padded = values + [0] * (8 - len(values)) if len(values) < 8 else values
        user, nice, system, idle, iowait, irq, softirq, steal = padded[:8]
        return CpuTicks(
            user=user, system=system + irq + softirq + steal, nice=nice, idle=idle + iowait
        )
    return None


def proc_stat_tick_source(path: Path | str = "/proc/stat") -> TickSource:
    """Linux: ticks from ``/proc/stat`` (a failed read gives ``None``)."""
    target = Path(path)

    def read() -> CpuTicks | None:
        try:
            return parse_proc_stat(target.read_text(encoding="ascii", errors="replace"))
        except OSError:
            return None

    return TickSource(PROC_STAT_SOURCE, read)


def mach_tick_source() -> TickSource | None:
    """macOS: ticks from Mach ``host_statistics(HOST_CPU_LOAD_INFO)`` (``None``: unavailable)."""
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.dylib")
        host_self = lib.mach_host_self
        host_self.argtypes = []
        host_self.restype = ctypes.c_uint32
        host_statistics = lib.host_statistics
        host_statistics.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        host_statistics.restype = ctypes.c_int
        host = int(host_self())  # one send right for the source's lifetime
    except (OSError, AttributeError):
        return None

    def read() -> CpuTicks | None:
        buf = (ctypes.c_uint32 * _CPU_STATE_MAX)()
        count = ctypes.c_uint32(_CPU_STATE_MAX)
        try:
            code = int(host_statistics(host, _HOST_CPU_LOAD_INFO, buf, ctypes.byref(count)))
        except (OSError, ctypes.ArgumentError):
            return None
        if code != _KERN_SUCCESS or count.value != _CPU_STATE_MAX:
            return None
        user, system, idle, nice = (int(buf[i]) for i in range(_CPU_STATE_MAX))
        return CpuTicks(user=user, system=system, nice=nice, idle=idle, modulus=_NATURAL_MODULUS)

    return TickSource(MACH_SOURCE, read)


def default_tick_source(platform: str | None = None) -> TickSource | None:
    """The host's tick source: Mach on darwin, ``/proc/stat`` on Linux, else ``None``.

    A source whose first read fails is also ``None`` (fail closed: no sampler, invalid block).
    """
    name = sys.platform if platform is None else platform
    if name == "darwin":
        source = mach_tick_source()
    elif name.startswith("linux"):
        source = proc_stat_tick_source()
    else:
        return None
    if source is None or source.read() is None:
        return None
    return source
