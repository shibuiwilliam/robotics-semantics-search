"""Orphan prevention of the Pass 2 shard runner (RV-1 A-1, ADR-0007 addendum).

Real subprocesses (a fake hanging worker with a ``sleep`` grandchild; no GL):

* the parent is SIGKILLed -> each worker's parent-death watchdog ends the worker and its process
  group (the grandchild) within seconds;
* the parent gets SIGTERM / SIGHUP / SIGINT -> the handlers kill and join the workers, the parent
  exits non-zero, and nothing is left running.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from robosearch.sim._pass2 import shards

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # a zombie that nobody reaps still answers kill(0); ask ps for its state
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, check=False
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


def _wait_gone(pids: list[int], timeout: float) -> list[int]:
    deadline = time.monotonic() + timeout
    alive = [p for p in pids if _alive(p)]
    while alive and time.monotonic() < deadline:
        time.sleep(0.1)
        alive = [p for p in alive if _alive(p)]
    return alive


class _Launched:
    def __init__(self, tmp_path: Path, watch: float = 0.2) -> None:
        self.pids_file = tmp_path / "pids.txt"
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.unit.sim._signal_parent",
                str(self.pids_file),
                str(watch),
            ],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.pids_file.is_file() and len(self.pids_file.read_text().split()) == 3:
                break
            if self.proc.poll() is not None:
                raise AssertionError(f"parent died early: {self.proc.stderr.read()!r}")  # pyright: ignore[reportOptionalMemberAccess]
            time.sleep(0.05)
        else:
            self.proc.kill()
            raise AssertionError("worker never reported its pids")
        parent, worker, grandchild = (int(x) for x in self.pids_file.read_text().split())
        assert parent == self.proc.pid
        self.worker, self.grandchild = worker, grandchild

    def cleanup(self) -> None:
        for pid in (self.worker, self.grandchild):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ProcessLookupError):
            self.proc.kill()
        self.proc.wait(timeout=10)
        if self.proc.stderr is not None:
            self.proc.stderr.close()


@pytest.fixture
def launched(tmp_path: Path):
    box = _Launched(tmp_path)
    try:
        yield box
    finally:
        box.cleanup()


def test_workers_exit_when_the_parent_is_sigkilled(launched: _Launched) -> None:
    assert _alive(launched.worker) and _alive(launched.grandchild)
    os.kill(launched.proc.pid, signal.SIGKILL)
    launched.proc.wait(timeout=10)
    survivors = _wait_gone([launched.worker, launched.grandchild], timeout=10.0)
    assert survivors == [], f"orphans still alive after the parent was SIGKILLed: {survivors}"


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_parent_signal_kills_and_joins_workers_and_exits_non_zero(
    launched: _Launched, sig: signal.Signals
) -> None:
    os.kill(launched.proc.pid, sig)
    code = launched.proc.wait(timeout=30)
    assert code != 0
    if sig is not signal.SIGINT:
        assert code == 128 + int(sig)
    survivors = _wait_gone([launched.worker, launched.grandchild], timeout=5.0)
    assert survivors == [], f"workers outlived the parent's {sig.name}: {survivors}"


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_ignored_signals_of_the_launcher_do_not_make_the_helper_parent_deaf(
    tmp_path: Path, sig: signal.Signals
) -> None:
    """B-90: ``SIG_IGN`` survives ``exec``. Another test (Dagster maps SIGTERM to SIGINT's
    handler) or a launcher (background job, ``nohup``) can leave these signals ignored in the
    pytest process; the helper parent must not inherit that."""
    watched = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)
    saved = {s: signal.getsignal(s) for s in watched}
    for s in watched:
        signal.signal(s, signal.SIG_IGN)
    try:
        box = _Launched(tmp_path)
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    try:
        os.kill(box.proc.pid, sig)
        code = box.proc.wait(timeout=30)
        assert code != 0
        survivors = _wait_gone([box.worker, box.grandchild], timeout=5.0)
        assert survivors == [], f"workers outlived the parent's {sig.name}: {survivors}"
    finally:
        box.cleanup()


def test_signal_handlers_are_restored_after_run_shards() -> None:
    from robosearch.sim._pass2.shards import ShardJob, run_shards
    from tests.unit.sim import _fake_shard_workers as fw

    before = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    run_shards(
        [ShardJob("s", ["a"], 60.0)], fw.echo, max_workers=1, on_message=lambda _id, _m: None
    )
    after = {s: signal.getsignal(s) for s in before}
    assert after == before


def test_run_shards_off_the_main_thread_does_not_touch_signals() -> None:
    """``signal.signal`` only works on the main thread: other threads must not try."""
    from robosearch.sim._pass2.shards import ShardJob, run_shards
    from tests.unit.sim import _fake_shard_workers as fw

    errors: list[BaseException] = []
    seen: list[object] = []

    def go() -> None:
        try:
            run_shards(
                [ShardJob("s", ["a"], 60.0)],
                fw.echo,
                max_workers=1,
                on_message=lambda _id, m: seen.append(m),
            )
        except BaseException as exc:
            errors.append(exc)

    t = threading.Thread(target=go)
    t.start()
    t.join(timeout=60)
    assert errors == [] and seen == [("item", "a")]


def test_watchdog_constants_are_sane() -> None:
    assert 0.0 < shards.PARENT_WATCH_SEC <= 2.0
