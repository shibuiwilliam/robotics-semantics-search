"""The command lines of the orchestrated stages and the subprocess runner (ADR-0017).

This module is the ONE place that builds an argv. Only the four pipeline stages can be built
(``STAGES``); no command that trains, evaluates, promotes, simulates or retrains can. Every child
runs with ``ROBOSEARCH_ALLOW_API=0``. Each line a child prints is scrubbed before anyone sees it.

A stage runs in a process group of its own, which is EMPTY when :func:`run_command` returns or
raises, so no process of one stage runs beside the next (CLAUDE.md 10.6; the rules are those of
``scripts/heavy_lock.py``). Because the group is not the orchestrator's, SIGINT / SIGTERM /
SIGHUP received here are forwarded to it. A process that leaves the group cannot be ended; it is
reported when it still holds the output pipe, and the heavy lock it may have inherited stays held
until it exits (the lock is released by closing the descriptor, never by unlocking).
"""

from __future__ import annotations

import contextlib
import os
import selectors
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import FrameType, TracebackType
from typing import IO, Final, Self

from robosearch.orchestration.config import OrchestrationConfig
from robosearch.orchestration.scrub import scrub
from robosearch.settings import Settings

__all__ = [
    "DRAIN_TIMEOUT_SEC",
    "GROUP_GRACE_SEC",
    "READ_ONLY_COMMANDS",
    "STAGES",
    "TAIL_LINES",
    "TERM_GRACE_SEC",
    "CommandResult",
    "child_env",
    "cli_argv",
    "run_command",
    "run_stage",
    "stage_argv",
]

STAGES: Final[tuple[str, ...]] = ("pass1", "pass2", "annotate", "index")
"""The pipeline, in the only order it runs in (CLAUDE.md 2.1: strictly one after another)."""
READ_ONLY_COMMANDS: Final[tuple[tuple[str, str], ...]] = (
    ("corpus", "fingerprint"),
    ("corpus", "documents"),
)
"""The only other commands this package runs: the evidence of ``compare``."""

TAIL_LINES: Final[int] = 40
GROUP_GRACE_SEC: float = 5.0
"""How long the group may take to empty by itself after the stage exited (then SIGTERM)."""
TERM_GRACE_SEC: float = 2.0
"""How long after SIGTERM before SIGKILL, and after SIGKILL before giving up."""
DRAIN_TIMEOUT_SEC: float = 10.0
"""How long the output pipe may stay open once the group is empty: whoever still holds it then
has left the group."""
_TERMINATE_TIMEOUT_SEC: Final[float] = 30.0
"""Graceful stop of an interrupted stage (it releases its claims) before SIGKILL."""
_POLL_SEC: Final[float] = 0.2
_REAP_POLL_SEC: Final[float] = 0.02
_MAX_LINE_CHARS: Final[int] = 2000
_RELAYED: Final[tuple[signal.Signals, ...]] = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_ENDED_NOTE: Final[str] = "orchestration: ended processes the stage left running"


@dataclass(frozen=True, slots=True)
class CommandResult:
    returncode: int
    tail: tuple[str, ...] = ()
    """The last ``TAIL_LINES`` output lines (stdout and stderr), scrubbed."""
    problem: str | None = None
    """Why something of the stage may still be running: the run must not go on."""


def stage_argv(stage: str, config: OrchestrationConfig) -> list[str]:
    """The CLI arguments (after the global options) of ``stage``."""
    run_id = config.run_id
    if stage == "pass1":
        return [
            "pass1",
            "--config",
            config.pass1.config,
            "--episodes",
            str(config.pass1.episodes),
            "--seed",
            str(config.pass1.seed),
            "--run-id",
            run_id,
        ]
    if stage == "pass2":
        return ["pass2", "--run-id", run_id, "--max-render", str(config.pass2.max_render)]
    if stage == "annotate":
        return ["annotate", "--run-id", run_id]
    if stage == "index":
        return [
            "index",
            "--run-id",
            run_id,
            "--backend",
            "local",
            "--index-name",
            config.index.index_name,
        ]
    raise ValueError(f"{stage!r} is not an orchestrated stage ({', '.join(STAGES)})")


def cli_argv(args: Sequence[str], *, data_dir: Path, workers: int) -> list[str]:
    """``python -m robosearch.cli --data-dir D --workers W <args>`` with this interpreter."""
    return [
        sys.executable,
        "-m",
        "robosearch.cli",
        "--data-dir",
        str(data_dir),
        "--workers",
        str(workers),
        *args,
    ]


def child_env(settings: Settings, *, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment of every child: the parent's, with the API tier forced OFF."""
    env = dict(os.environ if base is None else base)
    env["ROBOSEARCH_ALLOW_API"] = "0"
    env["ROBOSEARCH_DATA_DIR"] = str(settings.data_dir)
    env["ROBOSEARCH_WORKERS"] = str(settings.workers)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _signal_group(group: int, signum: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(group, signum)


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class _SignalRelay:
    """Forward termination signals to the stage's process group, then handle them as before.

    The previous handler (Python's, or Dagster's) still runs; a signal whose default action
    would kill this process raises ``KeyboardInterrupt`` instead, so the group is emptied first.
    An ignored signal stays ignored. While the group is being stopped, a further signal only
    sets :attr:`escalate` ("hurry up"). Handlers can be installed in the main thread only;
    elsewhere nothing is forwarded and only the cleanup of :func:`run_command` applies.
    """

    def __init__(self) -> None:
        self.stopping = False
        self.escalate = False
        self.forwarded = False
        self._group: int | None = None
        self._early: list[int] = []
        self._previous: dict[int, Callable[[int, FrameType | None], object] | None] = {}

    def __enter__(self) -> Self:
        if threading.current_thread() is threading.main_thread():
            for signum in _RELAYED:
                previous = signal.getsignal(signum)
                if previous is None or previous == signal.SIG_IGN:
                    continue
                self._previous[signum] = previous if callable(previous) else None
                signal.signal(signum, self._handle)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for signum, previous in self._previous.items():
            signal.signal(signum, signal.SIG_DFL if previous is None else previous)
        if self._group is None:  # no stage was started: deliver what arrived meanwhile
            for signum in self._early:
                signal.raise_signal(signum)

    def attach(self, group: int) -> None:
        self._group = group
        early, self._early = self._early, []
        for signum in early:
            self._handle(signum, None)

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        if self._group is None:
            self._early.append(signum)
            return
        if self.stopping:
            self.escalate = True
            return
        _signal_group(self._group, signum)
        self.forwarded = True
        previous = self._previous.get(signum)
        try:
            if previous is None:
                raise KeyboardInterrupt
            previous(signum, frame)
        except BaseException:
            self.stopping = True  # at once: a repeated signal must not abort the cleanup
            raise


class _Output:
    """The stage's output pipe, split into lines."""

    def __init__(self, pipe: IO[bytes], emit: Callable[[bytes], None]) -> None:
        self.closed = False
        """End of file: no process holds the other end any more."""
        self._fd = pipe.fileno()
        self._emit = emit
        self._pending = b""
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._fd, selectors.EVENT_READ)

    def read(self, timeout: float) -> None:
        """Pass on what arrives within ``timeout`` (just waits after end of file)."""
        if self.closed:
            time.sleep(timeout)
            return
        if not self._selector.select(timeout=timeout):
            return
        chunk = os.read(self._fd, 65536)
        if not chunk:
            self.closed = True
            self._selector.unregister(self._fd)
            self.flush()
            return
        *lines, self._pending = (self._pending + chunk).split(b"\n")
        for raw in lines:
            self._emit(raw)

    def flush(self) -> None:
        pending, self._pending = self._pending, b""
        if pending:
            self._emit(pending)

    def close(self) -> None:
        self._selector.close()


def _empty_group(
    group: int, output: _Output, relay: _SignalRelay, grace: float
) -> tuple[bool, bool]:
    """Wait ``grace`` for the group to empty, then SIGTERM, then SIGKILL.

    Returns ``(empty, signalled)``. Output is read while waiting, so that a process blocked on a
    full pipe can exit.
    """
    signalled = False
    steps = (
        (None, grace),
        (signal.SIGTERM, TERM_GRACE_SEC),
        (signal.SIGKILL, TERM_GRACE_SEC),
    )
    for signum, wait in steps:
        if signum is not None:
            if not _group_alive(group):
                return True, signalled
            signalled = True
            _signal_group(group, signum)
        deadline = time.monotonic() + wait
        while _group_alive(group):
            hurry = relay.escalate and signum != signal.SIGKILL
            if hurry or time.monotonic() >= deadline:
                break
            output.read(_REAP_POLL_SEC)
        else:
            return True, signalled
    return not _group_alive(group), signalled


def _stop(process: subprocess.Popen[bytes], output: _Output, relay: _SignalRelay) -> None:
    """End an interrupted stage: time to clean up, then SIGKILL, then empty the group.

    The cleanup is asked for with SIGTERM at once, unless a signal was already forwarded to the
    stage: a second one on its heels could interrupt the cleanup, so SIGTERM follows only if the
    stage is still there ``GROUP_GRACE_SEC`` later.
    """
    relay.stopping = True
    started = time.monotonic()
    deadline = started + _TERMINATE_TIMEOUT_SEC
    terminate_at: float | None = started + (GROUP_GRACE_SEC if relay.forwarded else 0.0)
    while process.poll() is None and not relay.escalate and time.monotonic() < deadline:
        if terminate_at is not None and time.monotonic() >= terminate_at:
            _signal_group(process.pid, signal.SIGTERM)
            terminate_at = None
        output.read(_REAP_POLL_SEC)
    if process.poll() is None:
        _signal_group(process.pid, signal.SIGKILL)
        process.wait()
    _empty_group(process.pid, output, relay, 0.0)


def run_command(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    pass_fds: Sequence[int] = (),
    echo: Callable[[str], None] | None = None,
) -> CommandResult:
    """Run ``argv`` to completion and return its exit code and scrubbed output tail.

    The command leads a new session, so its process group holds everything it starts. The group
    is empty when this returns (processes still there ``GROUP_GRACE_SEC`` after the command exited
    are ended) and when it raises. ``pass_fds`` are inherited by the child: with the heavy-lock
    descriptor, the lock stays held while the child lives even if this process is killed.
    """
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    data_dir = env.get("ROBOSEARCH_DATA_DIR")
    roots = [data_dir] if data_dir else []
    muted = False

    def emit(raw: bytes) -> None:
        text = raw.decode("utf-8", errors="replace").rstrip("\r")
        line = scrub(text, roots=roots)[:_MAX_LINE_CHARS]
        tail.append(line)
        if echo is not None and not muted:
            echo(line)

    with _SignalRelay() as relay:
        process = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=dict(env),
            pass_fds=tuple(pass_fds),
            bufsize=0,
            start_new_session=True,
        )
        assert process.stdout is not None
        output = _Output(process.stdout, emit)
        try:
            relay.attach(process.pid)
            while process.poll() is None:
                output.read(_POLL_SEC)
            empty, signalled = _empty_group(process.pid, output, relay, GROUP_GRACE_SEC)
            deadline = time.monotonic() + DRAIN_TIMEOUT_SEC
            while empty and not output.closed and time.monotonic() < deadline:
                output.read(_REAP_POLL_SEC)
            output.flush()
        except BaseException:
            muted = True  # what interrupted us may have been the echo itself
            _stop(process, output, relay)
            raise
        finally:
            output.close()
            process.stdout.close()
    problem: str | None = None
    if not empty:
        problem = "processes of this stage could not be ended and may still be running"
    elif not output.closed:
        problem = "a process left the stage's process group and may still be running"
    if signalled:
        tail.append(_ENDED_NOTE)
    return CommandResult(process.returncode, tuple(tail), problem)


def run_stage(
    stage: str,
    config: OrchestrationConfig,
    *,
    settings: Settings,
    pass_fds: Sequence[int] = (),
    echo: Callable[[str], None] | None = None,
) -> CommandResult:
    argv = cli_argv(stage_argv(stage, config), data_dir=settings.data_dir, workers=settings.workers)
    return run_command(argv, env=child_env(settings), pass_fds=pass_fds, echo=echo)
