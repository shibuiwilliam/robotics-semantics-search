"""Machine-wide heavy-job lock (CLAUDE.md sections 2.1 and 10.6).

Anything that loads ML weights, renders, runs Pass 1 above ``bench-tiny``, builds benchmark
corpora or starts Docker holds the exclusive lock so only one heavy job runs at a time on the
laptop. The default path is machine-wide, NOT derived from ``data_dir`` (worktrees use their own
data dirs): ``${XDG_CACHE_HOME:-~/.cache}/robosearch/heavy.lock``, overridable with
``ROBOSEARCH_HEAVY_LOCK`` (see ``Settings.heavy_lock_path``). The CLI wrapper is
``scripts/heavy_lock.py``; this module is the library core.

Mechanism:

* The lock is an OS-level advisory ``flock`` on the lock file. ``filelock`` was deliberately NOT
  used: it keeps its descriptor private (close-on-exec, no public handle), so a child process can
  never inherit the lock. Here the descriptor is a plain ``fcntl.flock`` fd that
  ``scripts/heavy_lock.py`` hands to the wrapped command (``pass_fds``). A ``flock`` belongs to
  the open file description, which every descendant shares, so the lock lives as long as ANY
  process holding that descriptor lives: ``kill -9`` of the wrapper does not free the machine
  while its job still runs, and the kernel frees the lock when the last holder dies.
* A *holder sidecar* ``<lock>.holder.json`` is written **after** acquisition (pid, hostname,
  command line with obvious secrets redacted, UTC start time, optional label) and removed on
  release by the process that wrote it. It is informational (the "waiting for ..." message,
  ``--status``). A sidecar whose pid is dead is *stale* unless some descendant still holds the
  lock (:func:`lock_is_held` probes that); :func:`describe_holder` ignores stale sidecars and the
  next holder overwrites them.
* Release policy. In-process library use releases with ``LOCK_UN`` (``release()``). The CLI
  wrapper instead reaps the job's whole process group first and then only *closes* its
  descriptor (``release(unlock=False)``), so a descendant that escaped the group (``setsid``) and
  still holds the inherited descriptor legitimately keeps the lock until it dies. A job that
  wants to leave a daemon running must therefore not run under this lock.
* Re-entrancy is refused: a process that already holds the lock and asks again gets a
  ``RuntimeError`` instead of a silent self-deadlock.

Only the lock's parent directory is created (on acquisition); nothing is written outside it.
Scope: one POSIX machine. Fork caveat: a ``os.fork()`` child inherits both the lock descriptor
(it shares the lock) and the re-entrancy registry; the project uses ``spawn`` for
multiprocessing, so this is documented rather than handled.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import shlex
import socket
import sys
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Final, Self, cast

from robosearch.settings import get_settings

__all__ = [
    "DEFAULT_POLL_SEC",
    "WAIT_NOTICE_SEC",
    "HeavyLock",
    "HeavyLockTimeout",
    "HolderInfo",
    "default_lock_path",
    "describe_holder",
    "format_holder",
    "heavy_lock",
    "holder_path_for",
    "lock_is_held",
    "redact_command",
]

DEFAULT_POLL_SEC: Final[float] = 0.5
WAIT_NOTICE_SEC: Final[float] = 10.0
_HOLDER_SUFFIX: Final[str] = ".holder.json"

# Lock paths held by this process (resolved). Guards same-process re-entrancy, which would
# otherwise block forever (two flock descriptors in one process conflict with each other).
_HELD: Final[set[str]] = set()
_HELD_GUARD: Final[threading.Lock] = threading.Lock()

_NAME = r"(?:api[-_]?key|access[-_]?key|secret|password|passwd|token(?!s)|auth|credential)"
_VALUE = r"""(?:'[^']*'|"[^"]*"|\S+)"""
# --api-key=VALUE / --token VALUE
_OPT_SECRET: Final[re.Pattern[str]] = re.compile(
    rf"(?i)(--?[\w-]*{_NAME}[\w-]*)(=|\s+)(?!-)({_VALUE})"
)
# OPENAI_API_KEY=VALUE (env-style assignment token)
_ENV_SECRET: Final[re.Pattern[str]] = re.compile(
    rf"(?i)(?<![\w-])([A-Za-z_]\w*(?:key|token(?!s)|secret|password|passwd|credential)\w*)="
    rf"({_VALUE})"
)
# well-known credential shapes, wherever they appear
_SECRET_SHAPE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|hf_[A-Za-z0-9]{20,})"
)


def redact_command(command: str) -> str:
    """Mask obvious secrets in a command line before it is stored in the holder sidecar.

    Covers ``--api-key=VALUE`` / ``--token VALUE`` options, ``KEY=value`` / ``*_TOKEN=value``
    environment-style assignments (also inside quoted ``sh -c`` strings) and well-known key
    shapes (``sk-...``, ``AIza...``, ``hf_...``). Best effort, not a security boundary.
    """
    out = _OPT_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2)}***", command)
    out = _ENV_SECRET.sub(lambda m: f"{m.group(1)}=***", out)
    return _SECRET_SHAPE.sub("***", out)


@dataclass(frozen=True)
class HolderInfo:
    """Who holds (or last held) the heavy lock, as recorded in the holder sidecar."""

    pid: int
    hostname: str
    command: str
    started_at: datetime
    label: str | None = None


class HeavyLockTimeout(RuntimeError):
    """Raised when the lock could not be acquired within ``timeout_sec``."""

    def __init__(self, message: str, holder: HolderInfo | None = None) -> None:
        super().__init__(message)
        self.holder = holder


def default_lock_path() -> Path:
    """``Settings.heavy_lock_path`` (machine-wide; ``ROBOSEARCH_HEAVY_LOCK`` overrides)."""
    return get_settings().heavy_lock_path


def holder_path_for(path: Path) -> Path:
    """Sidecar path for a lock file: ``<path>.holder.json``."""
    return path.with_name(path.name + _HOLDER_SUFFIX)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:  # kill(0)/kill(-n) would signal process groups, never a single holder
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists, owned by another user
    except OSError:
        return False
    return True


def _read_holder(path: Path) -> HolderInfo | None:
    try:
        loaded: object = json.loads(holder_path_for(path).read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            return None
        raw = cast("dict[str, object]", loaded)
        pid = raw["pid"]
        hostname = raw["hostname"]
        command = raw["command"]
        started_raw = raw["started_at"]
        label = raw.get("label")
        if (
            not isinstance(pid, int)
            or isinstance(pid, bool)
            or not isinstance(hostname, str)
            or not isinstance(command, str)
            or not isinstance(started_raw, str)
            or not (label is None or isinstance(label, str))
        ):
            return None
        started = datetime.fromisoformat(started_raw)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return HolderInfo(pid=pid, hostname=hostname, command=command, started_at=started, label=label)


def lock_is_held(path: Path) -> bool:
    """Whether some process currently holds the lock at ``path`` (probe; never creates it).

    Takes the lock for an instant when it is free, so a racing ``timeout_sec=0`` acquirer can
    in theory lose to the probe once; waiting acquirers just retry. Callers avoid the probe when
    the sidecar's pid is alive.
    """
    try:
        fd = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            return exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def describe_holder(path: Path | None = None) -> HolderInfo | None:
    """Current holder of the lock at ``path``, or ``None``.

    ``None`` when the sidecar is missing, unreadable, or stale: it names a pid that is dead on
    this host AND nothing holds the lock any more. A dead wrapper whose job (a descendant) still
    holds the inherited lock is still reported, since the lock is genuinely held. A sidecar from
    another host cannot be verified and is reported as is. Never acquires for good, never writes.
    """
    lock_path = path if path is not None else default_lock_path()
    info = _read_holder(lock_path)
    if info is None:
        return None
    if info.hostname != socket.gethostname() or _pid_alive(info.pid):
        return info
    return info if lock_is_held(lock_path) else None


def format_holder(info: HolderInfo | None) -> str:
    """One-line human description: ``held by <pid> (<command>) since <time>``."""
    if info is None:
        return "held by an unknown process"
    label = f" [{info.label}]" if info.label else ""
    since = info.started_at.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
    note = ""
    if info.hostname == socket.gethostname() and not _pid_alive(info.pid):
        note = "; holder exited, a descendant still holds the lock"
    return f"held by {info.pid} ({info.command}){label} since {since}{note}"


def _is_would_block(exc: OSError) -> bool:
    return exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)


class HeavyLock:
    """Exclusive machine-wide heavy-job lock; a context manager and ``acquire()/release()`` pair.

    ``timeout_sec=None`` waits forever; ``0`` tries exactly once. While waiting, a notice naming
    the holder is printed to stderr immediately and then every ``WAIT_NOTICE_SEC`` seconds.
    ``fileno()`` exposes the lock descriptor so a child can inherit the lock (``pass_fds``).
    ``OSError`` from creating the lock directory/file propagates.
    """

    def __init__(
        self,
        path: Path | None = None,
        *,
        timeout_sec: float | None = None,
        poll_sec: float = DEFAULT_POLL_SEC,
        label: str | None = None,
        command: str | None = None,
    ) -> None:
        self.path: Path = path if path is not None else default_lock_path()
        self.timeout_sec = timeout_sec
        self.poll_sec = poll_sec
        self.label = label
        raw_command = command if command is not None else shlex.join(sys.argv)
        self.command = redact_command(raw_command)
        self._fd: int | None = None
        self._key: str | None = None

    @property
    def holder_path(self) -> Path:
        return holder_path_for(self.path)

    @property
    def held(self) -> bool:
        return self._fd is not None

    def fileno(self) -> int:
        """The lock descriptor (only while held)."""
        if self._fd is None:
            raise RuntimeError("heavy lock is not held")
        return self._fd

    def acquire(self) -> None:
        """Block until the lock is held (or raise :class:`HeavyLockTimeout`)."""
        key = str(self.path.resolve())
        with _HELD_GUARD:
            if key in _HELD:
                raise RuntimeError(f"heavy lock already held by this process: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
        try:
            self._wait_for(fd)
            with _HELD_GUARD:
                if key in _HELD:  # raced with another thread of this process
                    raise RuntimeError(f"heavy lock already held by this process: {self.path}")
                _HELD.add(key)
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd
        self._key = key
        try:
            self._write_holder()
        except BaseException:
            self.release()
            raise

    def release(self, *, unlock: bool = True) -> None:
        """Drop our hold on the lock. Idempotent.

        ``unlock=True`` (library default): remove our sidecar and ``LOCK_UN`` the descriptor,
        which frees the lock for EVERY process sharing it (right for in-process use).
        ``unlock=False`` (the CLI wrapper): only close our descriptor. The kernel then keeps the
        lock for as long as any other process still holds the inherited descriptor (e.g. a
        descendant that escaped the wrapper's process group); our sidecar is removed only if the
        lock really became free, otherwise it stays so ``--status`` can name the job.
        """
        fd, key = self._fd, self._key
        if fd is None:
            return
        self._fd = None
        self._key = None
        try:
            if unlock:
                self._remove_own_sidecar()
        finally:
            try:
                if unlock:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                try:
                    os.close(fd)
                finally:
                    if key is not None:
                        with _HELD_GUARD:
                            _HELD.discard(key)
        if not unlock and not lock_is_held(self.path):
            self._remove_own_sidecar()

    def _remove_own_sidecar(self) -> None:
        info = _read_holder(self.path)
        if info is not None and info.pid == os.getpid():  # never another pid's sidecar
            with contextlib.suppress(FileNotFoundError):
                self.holder_path.unlink()

    def _wait_for(self, fd: int) -> None:
        start = time.monotonic()
        next_notice = start
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except OSError as exc:
                if not _is_would_block(exc):
                    raise
            now = time.monotonic()
            if self.timeout_sec is not None and now - start >= self.timeout_sec:
                holder = describe_holder(self.path)
                raise HeavyLockTimeout(
                    f"timed out after {self.timeout_sec:g}s waiting for heavy lock "
                    f"{format_holder(holder)}",
                    holder,
                )
            if now >= next_notice:
                holder = describe_holder(self.path)
                print(
                    f"waiting for heavy lock {format_holder(holder)}", file=sys.stderr, flush=True
                )
                next_notice = now + WAIT_NOTICE_SEC
            sleep = self.poll_sec
            if self.timeout_sec is not None:
                sleep = min(sleep, max(self.timeout_sec - (time.monotonic() - start), 0.0))
            time.sleep(sleep)

    def _write_holder(self) -> None:
        payload: dict[str, object] = {
            "pid": os.getpid(),
            "hostname": socket.gethostname(),
            "command": self.command,
            "started_at": datetime.now(UTC).isoformat(),
            "label": self.label,
        }
        tmp = self.holder_path.with_name(f"{self.holder_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, self.holder_path)

    def __enter__(self) -> Self:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


@contextmanager
def heavy_lock(
    path: Path | None = None,
    *,
    timeout_sec: float | None = None,
    poll_sec: float = DEFAULT_POLL_SEC,
    label: str | None = None,
    command: str | None = None,
) -> Generator[HeavyLock]:
    """Context manager form: ``with heavy_lock(): ...``."""
    lock = HeavyLock(path, timeout_sec=timeout_sec, poll_sec=poll_sec, label=label, command=command)
    lock.acquire()
    try:
        yield lock
    finally:
        lock.release()
