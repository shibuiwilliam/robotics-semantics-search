"""Process-per-shard runner (ADR-0007): spawn, bounded shards, deadline, kill and join.

Generic and mujoco-free. The parent starts at most ``max_workers`` workers, each a plain
``multiprocessing.Process`` from the **spawn** context handling one bounded shard and then
exiting (that is what bounds the per-episode ``Renderer`` leak). Never fork, never threads, never
``ProcessPoolExecutor(max_tasks_per_child=...)`` (deadlocks on Python 3.12, ADR-0007).

Protocol. ``target(payload, send)`` runs on the worker's *main thread*; ``send(message)`` ships
any picklable object to ``on_message(shard_id, message)`` in the parent. The wrapper appends a
completion sentinel after ``target`` returns; a shard is ``OK`` iff the sentinel arrived. An
exception in ``target`` is reported as a :class:`ShardFailure` message and exit code 1.

Transport is one ``Pipe(duplex=False)`` per worker rather than a shared ``Queue``: a worker
killed mid-write can only break its own pipe (the parent sees EOF), never a lock shared with the
other workers, and there is no feeder thread to lose messages at exit.

Kill semantics. Every worker calls ``os.setpgrp()`` first, so killing the *group* also takes the
worker's children (the ffmpeg encoder subprocess) with it. The parent kills a shard that exceeds
its ``deadline_sec`` (measured from its start) or sends nothing for ``stall_sec``, joins it, and
reports it; on any exit path of :func:`run_shards` (including ``KeyboardInterrupt`` and an
exception in ``on_message``) every live worker is killed and joined, so no process outlives the
call.

Orphan prevention (RV-1 A-1, ADR-0007 addendum). Because every worker leaves the parent's process
group, a terminal ``Ctrl-C``/``kill -- -pgid`` and the heavy-lock wrapper no longer reach it, so
the runner closes the gap itself:

* the parent installs ``SIGTERM`` / ``SIGHUP`` / ``SIGINT`` handlers for the duration of
  :func:`run_shards` (main thread only; a signal that was ignored on entry, e.g. ``nohup``'s
  ``SIGHUP``, stays ignored). The handler raises ``SystemExit(128 + signal)`` (``KeyboardInterrupt``
  for ``SIGINT``), the ``finally`` kills and joins every worker (their process groups too), and
  the previous handlers are restored. The process exits non-zero.
* a ``SIGKILL`` of the parent cannot be handled, so each worker runs a **parent-death watchdog**
  on a daemon thread: every ``parent_watch_sec`` it compares ``os.getppid()`` with the pid of the
  parent that started it and, when the parent is gone, kills its own process group (the ffmpeg
  child) and ``os._exit``s. The thread only monitors; it never renders (invariant 10).
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from multiprocessing.connection import Connection, wait
from multiprocessing.process import BaseProcess
from typing import Any, Final

__all__ = [
    "PARENT_WATCH_SEC",
    "SHARD_DONE",
    "ShardFailure",
    "ShardJob",
    "ShardReport",
    "ShardStatus",
    "ShardTarget",
    "run_shards",
]

SHARD_DONE: Final[str] = "__robosearch_shard_done__"
"""Completion sentinel sent by the wrapper after the target returns (never passed on)."""

type ShardTarget = Callable[[Any, Callable[[object], None]], None]

_MAX_ERROR_CHARS: Final[int] = 600

PARENT_WATCH_SEC: Final[float] = 0.5
"""Default poll interval of the worker's parent-death watchdog."""

_HANDLED_SIGNALS: Final[tuple[signal.Signals, ...]] = (
    signal.SIGTERM,
    signal.SIGHUP,
    signal.SIGINT,
)


@dataclass(frozen=True)
class ShardFailure:
    """Message sent by the wrapper when ``target`` raised (the worker then exits with 1)."""

    error: str


class ShardStatus(StrEnum):
    OK = "ok"  # the sentinel arrived
    CRASHED = "crashed"  # the process ended without the sentinel (exception, signal, os._exit)
    DEADLINE = "deadline"  # killed by the parent: shard deadline exceeded
    STALLED = "stalled"  # killed by the parent: no message for stall_sec


@dataclass(frozen=True)
class ShardJob:
    """One shard: an id, the picklable payload for the worker and its deadline in seconds."""

    shard_id: str
    payload: Any
    deadline_sec: float


@dataclass(frozen=True)
class ShardReport:
    shard_id: str
    status: ShardStatus
    exitcode: int | None
    pid: int | None
    elapsed_sec: float
    n_messages: int
    killed: bool  # the parent had to kill it (deadline, stall, or it would not exit)
    error: str | None = None
    survived_kill: bool = field(
        default=False
    )  # still alive after SIGKILL + grace (should be never)


def _die_with_group() -> None:
    """Kill this worker's process group (ffmpeg & co.) and itself; never returns."""
    if os.getpgrp() == os.getpid():  # only a group we lead: never the parent's own
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgrp(), signal.SIGKILL)
    os._exit(1)


def _watch_parent(parent_pid: int, interval_sec: float) -> None:
    """Daemon-thread body: end the worker as soon as its parent is gone (monitoring only)."""
    while True:
        if os.getppid() != parent_pid:
            _die_with_group()
        time.sleep(interval_sec)


def _shard_main(
    target: ShardTarget,
    payload: Any,
    conn: Connection,
    parent_pid: int | None = None,
    parent_watch_sec: float | None = None,
) -> None:
    """Worker entry point (top level so ``spawn`` can import it)."""
    with contextlib.suppress(OSError):
        os.setpgrp()  # own process group: the parent can kill ffmpeg & co. along with us
    if parent_pid is not None and parent_watch_sec is not None:
        threading.Thread(
            target=_watch_parent,
            args=(parent_pid, parent_watch_sec),
            name="robosearch-parent-watchdog",
            daemon=True,
        ).start()
    try:
        target(payload, conn.send)
    except BaseException as exc:
        with contextlib.suppress(Exception):
            conn.send(ShardFailure(f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]))
        conn.close()
        raise SystemExit(1) from exc
    conn.send(SHARD_DONE)
    conn.close()


@dataclass
class _Active:
    job: ShardJob
    proc: BaseProcess
    conn: Connection
    started: float
    last_message: float
    n_messages: int = 0
    done: bool = False
    error: str | None = None
    eof: bool = False


def _kill_group(proc: BaseProcess) -> None:
    pid = proc.pid
    if pid is not None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.kill()


type _Handlers = dict[signal.Signals, Any]


def _raise_for_signal(signum: int, _frame: object) -> None:
    if signum == signal.SIGINT:
        raise KeyboardInterrupt
    raise SystemExit(128 + signum)


def _install_signal_handlers() -> _Handlers:
    """Route SIGTERM/SIGHUP/SIGINT to an exception (main thread only); returns the old handlers."""
    if threading.current_thread() is not threading.main_thread():
        return {}
    previous: _Handlers = {}
    for sig in _HANDLED_SIGNALS:
        old = signal.getsignal(sig)
        if old is signal.SIG_IGN:  # deliberately ignored (nohup): keep it that way
            continue
        previous[sig] = old
        signal.signal(sig, _raise_for_signal)
    return previous


def _mask_signals(previous: _Handlers) -> None:
    for sig in previous:
        signal.signal(sig, signal.SIG_IGN)


def _restore_signals(previous: _Handlers) -> None:
    for sig, handler in previous.items():
        signal.signal(sig, handler)


def run_shards(
    jobs: Sequence[ShardJob],
    target: ShardTarget,
    *,
    max_workers: int,
    on_message: Callable[[str, object], None],
    stall_sec: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    poll_sec: float = 0.1,
    kill_grace_sec: float = 5.0,
    start_method: str = "spawn",
    parent_watch_sec: float | None = PARENT_WATCH_SEC,
) -> list[ShardReport]:
    """Run ``jobs`` with at most ``max_workers`` concurrent workers; returns one report per job.

    Jobs start in order. ``on_message`` runs in the parent for every message except the
    completion sentinel (an exception it raises aborts the run after all workers are killed and
    joined). Reports come back in completion order. ``parent_watch_sec`` is the workers'
    parent-death poll interval (``None`` disables the watchdog). On the main thread
    ``SIGTERM``/``SIGHUP``/``SIGINT`` kill and join the workers and exit the process non-zero
    (module docs).
    """
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    if stall_sec is not None and stall_sec <= 0:
        raise ValueError("stall_sec must be > 0")
    ids = [j.shard_id for j in jobs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate shard_id")
    if any(j.deadline_sec <= 0 for j in jobs):
        raise ValueError("deadline_sec must be > 0")

    ctx: Any = multiprocessing.get_context(start_method)
    queue: deque[ShardJob] = deque(jobs)
    active: dict[str, _Active] = {}
    reports: list[ShardReport] = []

    def start(job: ShardJob) -> None:
        recv_conn, send_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_shard_main,
            args=(target, job.payload, send_conn, os.getpid(), parent_watch_sec),
            name=f"robosearch-shard-{job.shard_id}",
        )
        try:
            proc.start()
        except BaseException:
            recv_conn.close()
            send_conn.close()
            raise
        send_conn.close()  # the parent keeps only the read end -> EOF when the worker dies
        now = clock()
        active[job.shard_id] = _Active(job, proc, recv_conn, started=now, last_message=now)

    def drain(act: _Active) -> None:
        """Deliver every message currently readable; sets ``eof`` when the pipe is closed."""
        while not act.eof:
            try:
                if not act.conn.poll(0):
                    return
                message = act.conn.recv()
            except (EOFError, OSError):
                act.eof = True
                return
            except Exception as exc:  # unpicklable / truncated message from a dying worker
                act.eof = True
                act.error = act.error or f"unreadable message: {type(exc).__name__}"
                return
            act.last_message = clock()
            if isinstance(message, str) and message == SHARD_DONE:
                act.done = True
            elif isinstance(message, ShardFailure):
                act.error = message.error
            else:
                act.n_messages += 1
                on_message(act.job.shard_id, message)

    def finish(act: _Active, status: ShardStatus | None, killed: bool) -> None:
        drain(act)
        if killed:
            _kill_group(act.proc)
        act.proc.join(timeout=kill_grace_sec)
        survived = act.proc.is_alive()
        if survived:
            _kill_group(act.proc)
            act.proc.join(timeout=kill_grace_sec)
            killed = True
            survived = act.proc.is_alive()
        if status is None:
            status = ShardStatus.OK if act.done else ShardStatus.CRASHED
        reports.append(
            ShardReport(
                shard_id=act.job.shard_id,
                status=status,
                exitcode=act.proc.exitcode,
                pid=act.proc.pid,
                elapsed_sec=clock() - act.started,
                n_messages=act.n_messages,
                killed=killed,
                error=act.error,
                survived_kill=survived,
            )
        )
        with contextlib.suppress(OSError):
            act.conn.close()
        active.pop(act.job.shard_id, None)

    previous = _install_signal_handlers()
    try:
        while queue or active:
            while queue and len(active) < max_workers:
                start(queue.popleft())
            wait([a.conn for a in active.values()], timeout=poll_sec)
            now = clock()
            for act in list(active.values()):
                drain(act)
                if act.eof or not act.proc.is_alive():
                    finish(act, None, killed=False)  # exited; remaining bytes drained inside
                elif now - act.started > act.job.deadline_sec:
                    act.error = act.error or f"deadline of {act.job.deadline_sec:g} s exceeded"
                    finish(act, ShardStatus.DEADLINE, killed=True)
                elif stall_sec is not None and now - act.last_message > stall_sec:
                    act.error = act.error or f"no message for {stall_sec:g} s"
                    finish(act, ShardStatus.STALLED, killed=True)
    finally:
        _mask_signals(previous)  # a second signal must not interrupt the clean-up
        try:
            for act in list(active.values()):
                _kill_group(act.proc)
            for act in list(active.values()):
                act.proc.join(timeout=kill_grace_sec)
                with contextlib.suppress(OSError):
                    act.conn.close()
            active.clear()
        finally:
            _restore_signals(previous)
    return reports
