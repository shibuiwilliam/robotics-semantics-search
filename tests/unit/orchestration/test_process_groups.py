"""Each stage runs in its own process group, which is emptied before ``run_command`` returns, and
terminal / wrapper signals are forwarded to it (CLAUDE.md 10.6; ``scripts/heavy_lock.py``).
Real processes, short graces; no Dagster."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from robosearch.orchestration import stages
from tests.unit.orchestration.support import pid_gone, python_argv, wait_for_file

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def short_graces(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stages, "GROUP_GRACE_SEC", 0.3)
    monkeypatch.setattr(stages, "TERM_GRACE_SEC", 0.5)
    monkeypatch.setattr(stages, "DRAIN_TIMEOUT_SEC", 1.0)


@pytest.fixture
def pid_files(tmp_path: Path) -> Iterator[Path]:
    """A directory for ``*.pid`` files; whatever they name is killed afterwards."""
    directory = tmp_path / "pids"
    directory.mkdir()
    try:
        yield directory
    finally:
        for path in directory.glob("*.pid"):
            with contextlib.suppress(ProcessLookupError, ValueError):
                os.kill(int(path.read_text()), signal.SIGKILL)


def _stage_with_descendant(pid_file: Path, descendant: str, spawn: str, then: str = "") -> str:
    """Code of a stage that starts ``descendant`` (its pid goes to ``pid_file``)."""
    return textwrap.dedent(
        f"""
        import os, signal, subprocess, sys, time
        child = subprocess.Popen([sys.executable, "-c", {descendant!r}], {spawn})
        open({str(pid_file)!r}, "w").write(str(child.pid))
        print("stage started", flush=True)
        {then}
        """
    )


SLEEP = "import time; time.sleep(60)"
STUBBORN = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "signal.signal(signal.SIGINT, signal.SIG_IGN); time.sleep(60)"
)
DETACHED = "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL"


def test_each_stage_runs_in_a_process_group_of_its_own() -> None:
    result = stages.run_command(
        python_argv("import os; print(os.getpid(), os.getpgrp())"), env=dict(os.environ)
    )
    pid, group = result.tail[-1].split()
    assert pid == group != str(os.getpgrp())
    assert result.problem is None


@pytest.mark.parametrize(
    "spawn",
    [
        # inherits every descriptor (the heavy lock's included) and holds the output pipe
        "close_fds=False",
        # inherits nothing: only its process group links it to the stage
        f"close_fds=True, {DETACHED}",
    ],
)
@pytest.mark.parametrize("descendant", [SLEEP, STUBBORN])
def test_a_lingering_descendant_is_ended_before_the_call_returns(
    pid_files: Path, tmp_path: Path, spawn: str, descendant: str
) -> None:
    pid_file = pid_files / "descendant.pid"
    code = _stage_with_descendant(pid_file, descendant, spawn, then="time.sleep(0.5)")
    with (tmp_path / "lock").open("w") as handle:
        started = time.monotonic()
        result = stages.run_command(
            python_argv(code), env=dict(os.environ), pass_fds=(handle.fileno(),)
        )
    assert time.monotonic() - started < 15.0
    assert (result.returncode, result.problem) == (0, None), result
    assert pid_gone(int(pid_file.read_text()), timeout=0.0)
    assert any("left running" in line for line in result.tail), result.tail


def test_a_descendant_that_finishes_by_itself_is_waited_for_not_killed(tmp_path: Path) -> None:
    marker = tmp_path / "finished"
    late = f"import time; time.sleep(0.1); open({str(marker)!r}, 'w').write('x')"
    code = f"import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', {late!r}])\n"
    result = stages.run_command(python_argv(code), env=dict(os.environ))
    assert result.returncode == 0 and result.problem is None
    assert marker.exists()
    assert not any("left running" in line for line in result.tail)


def test_a_descendant_that_left_the_group_is_reported(pid_files: Path) -> None:
    pid_file = pid_files / "escaped.pid"
    code = _stage_with_descendant(pid_file, SLEEP, "start_new_session=True")  # keeps stdout
    result = stages.run_command(python_argv(code), env=dict(os.environ))
    assert result.returncode == 0
    assert result.problem is not None and "process group" in result.problem
    assert not pid_gone(int(pid_file.read_text()), timeout=0.0)  # out of reach: only reported


def test_an_exception_while_reading_ends_the_whole_group(pid_files: Path) -> None:
    pid_file = pid_files / "descendant.pid"
    code = _stage_with_descendant(pid_file, STUBBORN, DETACHED, then="time.sleep(60)")
    seen: list[str] = []

    def interrupt(line: str) -> None:
        seen.append(line)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        stages.run_command(python_argv(code), env=dict(os.environ), echo=interrupt)
    assert seen == ["stage started"]
    assert pid_gone(int(pid_file.read_text()), timeout=0.0)


# --------------------------------------------------------------------------- signals
_DRIVER = textwrap.dedent(
    """
    import os, signal, sys
    from robosearch.orchestration import stages

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGHUP, signal.SIG_DFL)
    stages.GROUP_GRACE_SEC, stages.TERM_GRACE_SEC = float(sys.argv[2]), 0.5
    try:
        stages.run_command([sys.executable, "-c", sys.argv[1]], env=dict(os.environ))
    except KeyboardInterrupt:
        print("interrupted")
        sys.exit(3)
    print("returned")
    """
)


def _recording_descendant(received: Path, ready: Path) -> str:
    """Appends the number of every signal it gets to ``received`` and keeps running."""
    return textwrap.dedent(
        f"""
        import os, signal, time
        log = os.open({str(received)!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        def note(signum, frame):
            os.write(log, f"{{signum}}\\n".encode())
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, note)
        open({str(ready)!r}, "w").write("ready")
        time.sleep(60)
        """
    )


def _start_driver(code: str, grace: float = 0.3) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _DRIVER, code, str(grace)],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,  # the test signals the driver alone, as a supervisor would
    )


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_a_signal_to_the_orchestrator_reaches_the_whole_group_which_is_emptied(
    pid_files: Path, tmp_path: Path, signum: signal.Signals
) -> None:
    pid_file, received, ready = pid_files / "d.pid", tmp_path / "received", tmp_path / "ready"
    descendant = _recording_descendant(received, ready)
    code = _stage_with_descendant(pid_file, descendant, DETACHED, then="time.sleep(60)")
    driver = _start_driver(code)
    try:
        wait_for_file(ready)
        driver.send_signal(signum)
        output, _ = driver.communicate(timeout=30)
    finally:
        driver.kill()
    assert driver.returncode == 3, output
    # forwarded to a process the orchestrator did not start itself (the kernel may run the
    # handlers of two close signals in either order, so only membership is asserted)
    assert str(int(signum)) in received.read_text().split()
    assert pid_gone(int(pid_file.read_text()), timeout=5.0)


def test_a_forwarded_signal_is_not_followed_at_once_by_another_one(
    tmp_path: Path,
) -> None:
    """The stage is cleaning up because of the forwarded signal: a SIGTERM on its heels would
    interrupt that (Pass 2 releases its claims there)."""
    received, ready, cleaned = tmp_path / "received", tmp_path / "ready", tmp_path / "cleaned"
    stage = textwrap.dedent(
        f"""
        import os, signal, sys, time
        log = os.open({str(received)!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        stopping = []
        def note(signum, frame):
            os.write(log, f"{{signum}}\\n".encode())
            stopping.append(signum)
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, note)
        open({str(ready)!r}, "w").write("ready")
        while not stopping:
            time.sleep(0.01)
        time.sleep(0.4)
        open({str(cleaned)!r}, "w").write("cleaned")
        """
    )
    driver = _start_driver(stage, grace=10.0)
    try:
        wait_for_file(ready)
        driver.send_signal(signal.SIGINT)
        output, _ = driver.communicate(timeout=30)
    finally:
        driver.kill()
    assert driver.returncode == 3, output
    assert cleaned.read_text() == "cleaned"
    assert received.read_text().split() == [str(int(signal.SIGINT))]


def test_a_second_signal_cuts_the_graceful_stop_short(pid_files: Path, tmp_path: Path) -> None:
    """The stage ignores every signal: the first one starts the 30 s graceful stop."""
    pid_file, ready = pid_files / "d.pid", tmp_path / "ready"
    code = _stage_with_descendant(
        pid_file,
        STUBBORN,
        DETACHED,
        then="signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "signal.signal(signal.SIGINT, signal.SIG_IGN); "
        f"open({str(ready)!r}, 'w').write('r'); time.sleep(60)",
    )
    driver = _start_driver(code)
    try:
        wait_for_file(ready)
        started = time.monotonic()
        driver.send_signal(signal.SIGINT)
        time.sleep(0.5)
        driver.send_signal(signal.SIGINT)
        output, _ = driver.communicate(timeout=30)
    finally:
        driver.kill()
    assert time.monotonic() - started < 15.0
    assert driver.returncode == 3, output
    assert pid_gone(int(pid_file.read_text()), timeout=5.0)
