#!/usr/bin/env python3
"""Run a command while holding the machine-wide heavy-job lock (CLAUDE.md section 10.6).

    uv run python scripts/heavy_lock.py [--timeout SEC] [--label TEXT] [--lock-path PATH] \\
        [--grace SEC] [--status] -- COMMAND [ARGS...]

Waits for the lock (default ``${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock``; override with
``ROBOSEARCH_HEAVY_LOCK`` or ``--lock-path``), runs COMMAND with inherited stdio and environment
in its OWN session / process group, and exits with its exit code (killed by signal n -> 128+n).

* The lock descriptor is inherited by COMMAND and all its descendants, so the lock stays held
  as long as any of them lives, even if this wrapper is SIGKILLed (the job is not orphaned
  unlocked).
* SIGINT/SIGTERM/SIGHUP received by the wrapper are forwarded once to COMMAND's whole process
  group.
* When COMMAND exits (normally or not) the wrapper REAPS ITS WHOLE PROCESS GROUP before
  releasing: it waits up to ``--grace SEC`` (default 5) for the group to empty, then sends
  SIGTERM, waits 2 s, then SIGKILL. A second signal during the reap skips straight to SIGKILL.
  Only then does it release, by closing its descriptor (no LOCK_UN): a descendant that escaped
  the group (``setsid``) and still holds the inherited descriptor keeps the lock until it dies
  (``--status`` shows it, a new wrapper waits). A job that wants to leave a daemon running must
  therefore not use this lock. With no leftovers there is no added delay.

Exit codes: COMMAND's own; 2 usage error; 73 cannot create/open the lock; 75 timeout waiting
for the lock; 126/127 COMMAND not executable / not found; 128+n if the wrapper itself was
interrupted by signal n before COMMAND started. ``--status`` prints the current holder (or
``free``), never acquires for good, and exits 0.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType

from robosearch.storage.heavy_lock import (
    HeavyLock,
    HeavyLockTimeout,
    default_lock_path,
    describe_holder,
    format_holder,
    lock_is_held,
)

EXIT_USAGE = 2
EXIT_CANT_CREATE = 73
EXIT_TIMEOUT = 75
EXIT_NOT_EXECUTABLE = 126
EXIT_NOT_FOUND = 127
DEFAULT_GRACE_SEC = 5.0
TERM_GRACE_SEC = 2.0
RELAYED = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

_Handler = Callable[[int, FrameType | None], object] | int | signal.Handlers | None


class _Interrupted(Exception):
    """A termination signal arrived before the child started."""

    def __init__(self, signum: int) -> None:
        super().__init__(signum)
        self.signum = signum


class _SignalRelay:
    """Forward termination signals to the child's process group.

    Before the child exists the wrapper just aborts (``_Interrupted``). Around ``Popen`` the
    signals are blocked (``pthread_sigmask``) and unblocked only after :meth:`attach`, so a
    signal can never fall into the gap between spawning and knowing the child: it stays pending
    and is delivered to the handler once the child is attached.
    """

    def __init__(self) -> None:
        self.child: subprocess.Popen[bytes] | None = None
        self.escalate = False
        self._saved: dict[int, _Handler] = {}

    def install(self) -> None:
        for sig in RELAYED:
            self._saved[sig] = signal.signal(sig, self._handle)

    def restore(self) -> None:
        for sig, old in self._saved.items():
            signal.signal(sig, old)

    def attach(self, child: subprocess.Popen[bytes]) -> None:
        self.child = child

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        child = self.child
        if child is None:
            raise _Interrupted(signum)
        if child.returncode is not None:  # reaping the group: a repeat signal means "hurry up"
            self.escalate = True
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signum)  # child is its own session leader: pgid == pid


def _unblock_signals_in_child() -> None:
    signal.pthread_sigmask(signal.SIG_SETMASK, set())


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_group_empty(pgid: int, seconds: float, relay: _SignalRelay) -> bool:
    deadline = time.monotonic() + seconds
    while _group_alive(pgid):
        if relay.escalate or time.monotonic() >= deadline:
            return False
        time.sleep(0.02)
    return True


def _reap_group(pgid: int, grace: float, relay: _SignalRelay) -> None:
    """Empty the child's process group: wait ``grace``, then SIGTERM, 2 s, then SIGKILL."""
    if _wait_group_empty(pgid, grace, relay):
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    if _wait_group_empty(pgid, TERM_GRACE_SEC, relay):
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    _wait_group_empty(pgid, TERM_GRACE_SEC, relay)


def _exit_code(returncode: int) -> int:
    return 128 - returncode if returncode < 0 else returncode


def _split_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = list(argv).index("--")
        return list(argv[:i]), list(argv[i + 1 :])
    return list(argv), []


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="heavy_lock.py",
        description="Run COMMAND under the exclusive machine-wide heavy-job lock.",
        usage="%(prog)s [--timeout SEC] [--label TEXT] [--lock-path PATH] [--grace SEC] [--status] "
        "-- COMMAND [ARGS...]",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SEC",
        help="give up after SEC seconds (default: wait forever); exit 75",
    )
    p.add_argument(
        "--grace",
        type=float,
        default=DEFAULT_GRACE_SEC,
        metavar="SEC",
        help="after COMMAND exits, wait SEC for its process group to empty before "
        "SIGTERM/SIGKILL (default 5)",
    )
    p.add_argument("--label", default=None, help="free-text label recorded in the holder file")
    p.add_argument(
        "--lock-path",
        type=Path,
        default=None,
        help="lock file (default: ROBOSEARCH_HEAVY_LOCK or ~/.cache/robosearch/heavy.lock)",
    )
    p.add_argument(
        "--status",
        action="store_true",
        help="print the current holder (or 'free') and exit; never acquires for good",
    )
    return p


def _run(lock: HeavyLock, command: list[str], relay: _SignalRelay, grace: float) -> int:
    """Spawn ``command`` holding ``lock`` (inherited by the child) and wait for it."""
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, set(RELAYED))
    try:
        try:
            child = subprocess.Popen(
                command,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
                preexec_fn=_unblock_signals_in_child,
            )
        except FileNotFoundError:
            print(f"heavy_lock: command not found: {command[0]}", file=sys.stderr)
            return EXIT_NOT_FOUND
        except OSError as exc:
            print(f"heavy_lock: cannot execute {command[0]}: {exc.strerror}", file=sys.stderr)
            return EXIT_NOT_EXECUTABLE
        relay.attach(child)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)  # replays pending signals
    code = _exit_code(child.wait())
    _reap_group(child.pid, grace, relay)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    own, command = _split_argv(sys.argv[1:] if argv is None else argv)
    parser = _parser()
    args = parser.parse_args(own)
    timeout: float | None = args.timeout
    label: str | None = args.label
    status: bool = args.status
    grace: float = args.grace

    if status:
        status_path: Path = args.lock_path if args.lock_path is not None else default_lock_path()
        holder = describe_holder(status_path)
        if holder is not None:
            print(format_holder(holder))
        elif lock_is_held(status_path):
            print(format_holder(None))
        else:
            print("free")
        return 0
    if not command:
        parser.error("missing COMMAND (usage: ... -- COMMAND [ARGS...])")
    if timeout is not None and timeout < 0:
        parser.error("--timeout must be >= 0")
    if grace < 0:
        parser.error("--grace must be >= 0")

    relay = _SignalRelay()
    relay.install()
    try:
        lock_path: Path = args.lock_path if args.lock_path is not None else default_lock_path()
        lock = HeavyLock(lock_path, timeout_sec=timeout, label=label, command=shlex.join(command))
        try:
            lock.acquire()
        except HeavyLockTimeout as exc:
            print(f"heavy_lock: {exc}", file=sys.stderr)
            return EXIT_TIMEOUT
        except OSError as exc:
            print(
                f"heavy_lock: cannot use lock file {lock_path}: {exc.strerror or exc}",
                file=sys.stderr,
            )
            return EXIT_CANT_CREATE
        try:
            return _run(lock, command, relay, grace)
        finally:
            lock.release(unlock=False)  # close only: an escaped descendant keeps the lock
    except _Interrupted as exc:
        return 128 + exc.signum
    finally:
        relay.restore()


if __name__ == "__main__":
    sys.exit(main())
