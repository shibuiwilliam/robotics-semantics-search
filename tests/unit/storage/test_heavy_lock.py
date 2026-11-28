"""Heavy-job lock (P0-12): library core and the ``scripts/heavy_lock.py`` CLI."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from robosearch.storage.heavy_lock import (
    HeavyLock,
    HeavyLockTimeout,
    describe_holder,
    format_holder,
    heavy_lock,
    holder_path_for,
    lock_is_held,
    redact_command,
)

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts" / "heavy_lock.py"

_HOLDER_CODE = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from robosearch.storage.heavy_lock import HeavyLock

    lock = HeavyLock(Path(sys.argv[1]), label="holder-test")
    lock.acquire()
    print("ready", flush=True)
    sys.stdin.readline()
    lock.release()
    print("released", flush=True)
    """
)


@pytest.fixture
def lock_path(tmp_path: Path) -> Path:
    return tmp_path / "locks" / "heavy.lock"


@pytest.fixture
def holder_proc(lock_path: Path) -> Iterator[subprocess.Popen[str]]:
    """Another process holding the lock until a line arrives on its stdin."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLDER_CODE, str(lock_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "ready"
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()


def _release_holder(proc: subprocess.Popen[str]) -> None:
    assert proc.stdin is not None
    proc.stdin.write("go\n")
    proc.stdin.flush()


def _free(path: Path) -> bool:
    try:
        with HeavyLock(path, timeout_sec=0):
            return True
    except HeavyLockTimeout:
        return False


# --------------------------------------------------------------------------- library


def test_acquire_release_and_sidecar(lock_path: Path) -> None:
    assert describe_holder(lock_path) is None
    lock = HeavyLock(lock_path, label="unit", command="my-job --flag")
    lock.acquire()
    try:
        sidecar = holder_path_for(lock_path)
        assert sidecar.name == "heavy.lock.holder.json"
        raw = json.loads(sidecar.read_text(encoding="utf-8"))
        assert raw["pid"] == os.getpid()
        assert raw["hostname"] == socket.gethostname()
        assert raw["command"] == "my-job --flag"
        assert raw["label"] == "unit"
        assert raw["started_at"].endswith("+00:00")
        info = describe_holder(lock_path)
        assert info is not None
        assert info.pid == os.getpid()
        assert info.label == "unit"
        assert info.started_at.utcoffset() is not None
    finally:
        lock.release()
    assert not holder_path_for(lock_path).exists()
    assert describe_holder(lock_path) is None
    lock.release()  # idempotent
    assert _free(lock_path)


def test_only_lock_directory_is_touched(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "heavy.lock"
    with heavy_lock(path):
        pass
    assert {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")} == {
        "a",
        "a/b",
        "a/b/heavy.lock",
    }


def test_same_process_reacquire_raises(lock_path: Path) -> None:
    first = HeavyLock(lock_path)
    first.acquire()
    try:
        with pytest.raises(RuntimeError, match="already held by this process"):
            first.acquire()
        with pytest.raises(RuntimeError, match="already held by this process"):
            HeavyLock(lock_path, timeout_sec=0).acquire()
    finally:
        first.release()
    assert _free(lock_path)  # still usable afterwards


def test_second_process_blocks_then_succeeds(
    lock_path: Path, holder_proc: subprocess.Popen[str]
) -> None:
    assert not _free(lock_path)
    threading.Timer(0.6, _release_holder, args=(holder_proc,)).start()
    start = time.monotonic()
    with HeavyLock(lock_path, timeout_sec=20, poll_sec=0.05):
        waited = time.monotonic() - start
        assert waited >= 0.4
        info = describe_holder(lock_path)
        assert info is not None
        assert info.pid == os.getpid()
    assert holder_proc.wait(timeout=10) == 0


def test_timeout_carries_holder_info(
    lock_path: Path,
    holder_proc: subprocess.Popen[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(HeavyLockTimeout, match="timed out after") as err:
        HeavyLock(lock_path, timeout_sec=0.3, poll_sec=0.05).acquire()
    holder = err.value.holder
    assert holder is not None
    assert holder.pid == holder_proc.pid
    assert holder.label == "holder-test"
    assert str(holder_proc.pid) in str(err.value)
    assert isinstance(err.value, RuntimeError)
    waiting = capsys.readouterr().err
    assert f"waiting for heavy lock held by {holder_proc.pid} (" in waiting
    assert waiting.count("waiting for heavy lock") == 1  # throttled, not once per poll


def test_sigkill_releases_lock_and_stale_sidecar_is_ignored(
    lock_path: Path, holder_proc: subprocess.Popen[str]
) -> None:
    assert describe_holder(lock_path) is not None
    holder_proc.kill()
    holder_proc.wait(timeout=10)
    assert holder_path_for(lock_path).exists()  # stale sidecar left behind
    assert describe_holder(lock_path) is None  # ...and ignored
    start = time.monotonic()
    with HeavyLock(lock_path, timeout_sec=0):
        assert time.monotonic() - start < 2
        info = describe_holder(lock_path)
        assert info is not None
        assert info.pid == os.getpid()  # overwritten


def test_describe_holder_tolerates_garbage_and_foreign_hosts(lock_path: Path) -> None:
    lock_path.parent.mkdir(parents=True)
    sidecar = holder_path_for(lock_path)
    sidecar.write_text("{not json", encoding="utf-8")
    assert describe_holder(lock_path) is None
    sidecar.write_text(json.dumps({"pid": "x"}), encoding="utf-8")
    assert describe_holder(lock_path) is None
    foreign = {
        "pid": 2_000_000_000,
        "hostname": "some-other-host.invalid",
        "command": "remote job",
        "started_at": "2026-01-01T00:00:00+00:00",
        "label": None,
    }
    sidecar.write_text(json.dumps(foreign), encoding="utf-8")
    info = describe_holder(lock_path)  # cannot verify liveness off-host: reported as is
    assert info is not None
    assert info.command == "remote job"


def test_context_manager_releases_on_error(lock_path: Path) -> None:
    with pytest.raises(ValueError, match="boom"), heavy_lock(lock_path):
        raise ValueError("boom")
    assert _free(lock_path)


# ------------------------------------------------------------- library: hardening (P0-26)


def _dead_pid() -> int:
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def _write_sidecar(path: Path, **overrides: object) -> None:
    payload: dict[str, object] = {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "command": "job",
        "started_at": "2026-01-01T00:00:00+00:00",
        "label": None,
    }
    payload.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    holder_path_for(path).write_text(json.dumps(payload), encoding="utf-8")


def test_write_holder_failure_releases_the_lock(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: HeavyLock) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(HeavyLock, "_write_holder", boom)
    lock = HeavyLock(lock_path)
    with pytest.raises(OSError, match="disk full"):
        lock.acquire()
    assert not lock.held
    monkeypatch.undo()
    assert _free(lock_path)  # neither the OS lock nor the re-entrancy registry leaked


def test_release_never_removes_another_pids_sidecar(lock_path: Path) -> None:
    lock = HeavyLock(lock_path)
    lock.acquire()
    _write_sidecar(lock_path, pid=os.getppid(), command="someone else")
    lock.release()
    raw = json.loads(holder_path_for(lock_path).read_text(encoding="utf-8"))
    assert raw["pid"] == os.getppid()


def test_dead_wrapper_with_live_lock_is_still_reported(lock_path: Path) -> None:
    """A SIGKILLed wrapper leaves a sidecar with a dead pid while its job still holds the lock."""
    with HeavyLock(lock_path):
        _write_sidecar(lock_path, pid=_dead_pid(), command="orphaned job")
        info = describe_holder(lock_path)
        assert info is not None
        assert info.command == "orphaned job"
        assert "descendant still holds the lock" in format_holder(info)
        assert lock_is_held(lock_path)
    assert describe_holder(lock_path) is None  # lock gone => the sidecar is stale


def test_lock_is_held_probe(lock_path: Path) -> None:
    assert not lock_is_held(lock_path)
    assert not lock_path.parent.exists()  # the probe never creates anything
    assert _free(lock_path)
    assert not lock_is_held(lock_path)
    with HeavyLock(lock_path):
        assert lock_is_held(lock_path)
    assert not lock_is_held(lock_path)


def test_nonpositive_pids_are_dead(lock_path: Path) -> None:
    for pid in (0, -1):
        _write_sidecar(lock_path, pid=pid)
        assert describe_holder(lock_path) is None


def test_permission_error_on_pid_probe_means_alive(
    lock_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_sidecar(lock_path, pid=424242)
    assert describe_holder(lock_path) is None

    def deny(pid: int, sig: int) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "kill", deny)
    info = describe_holder(lock_path)
    assert info is not None
    assert info.pid == 424242


def test_sidecar_rejects_bool_pid_and_normalises_naive_time(lock_path: Path) -> None:
    _write_sidecar(lock_path, pid=True)
    assert describe_holder(lock_path) is None
    _write_sidecar(lock_path, hostname="elsewhere.invalid", started_at="2026-03-04T05:06:07", pid=7)
    info = describe_holder(lock_path)
    assert info is not None
    assert info.started_at.utcoffset() == timedelta(0)
    assert info.started_at.hour == 5


@pytest.mark.parametrize(
    ("raw", "gone"),
    [
        ("python run.py --api-key=sk-abcdefghijklmnop1234", "sk-abcdefghijklmnop1234"),
        ("tool --token abc123 --max-tokens 5", "abc123"),
        ("tool --password 'hunter two'", "hunter"),
        ("OPENAI_API_KEY=topsecret python x.py", "topsecret"),
        ("sh -c 'GEMINI_API_KEY=abc999 run'", "abc999"),
        ("curl hf_abcdefghijklmnopqrstuvwx", "hf_abcdefghijklmnopqrstuvwx"),
    ],
)
def test_redact_command(raw: str, gone: str) -> None:
    out = redact_command(raw)
    assert gone not in out
    assert "***" in out


def test_redact_command_keeps_benign_arguments() -> None:
    cmd = "python -m robosearch.cli --workers 2 --max-tokens 5 --model all-mpnet FOO=bar"
    assert redact_command(cmd) == cmd


def test_sidecar_stores_redacted_command(lock_path: Path) -> None:
    with HeavyLock(lock_path, command="job --api-key=sk-supersecretvalue99 X_TOKEN=abc"):
        text = holder_path_for(lock_path).read_text(encoding="utf-8")
    assert "supersecret" not in text
    assert "abc" not in text.replace("abcdef", "")  # no raw token value
    assert "--api-key=***" in text


def test_lock_fd_is_exposed_for_inheritance_and_not_inherited_by_default(
    lock_path: Path,
) -> None:
    with HeavyLock(lock_path) as lock:
        fd = lock.fileno()
        assert not os.get_inheritable(fd)  # opt-in via pass_fds only
    with pytest.raises(RuntimeError, match="not held"):
        lock.fileno()


# ------------------------------------------------------------ conftest network guard


def test_conftest_blocks_real_network_but_not_loopback_or_unix() -> None:
    with socket.socket(socket.AF_INET) as s, pytest.raises(AssertionError, match="blocked"):
        s.connect(("93.184.216.34", 80))
    with socket.socket(socket.AF_INET) as s, pytest.raises(AssertionError, match="blocked"):
        s.connect_ex(("example.com", 80))
    with socket.socket(socket.AF_INET6) as s, pytest.raises(AssertionError, match="blocked"):
        s.connect(("2001:db8::1", 80))
    with socket.socket(socket.AF_INET) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(8)
        port = int(server.getsockname()[1])
        with socket.socket(socket.AF_INET) as client:
            client.connect(("127.0.0.1", port))
        with socket.socket(socket.AF_INET) as client:
            assert client.connect_ex(("localhost", port)) == 0
    with (
        socket.socket(socket.AF_UNIX) as unix,
        pytest.raises(FileNotFoundError),  # got past the guard to the real (failing) connect
    ):
        unix.connect("/nonexistent-dir-for-test/s.sock")


# ----------------------------------------------------------------------------- CLI


@pytest.fixture
def cli_lock(tmp_path: Path) -> Path:
    return tmp_path / "cli-locks" / "heavy.lock"


@pytest.fixture
def cli_env(tmp_path: Path, cli_lock: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["ROBOSEARCH_DATA_DIR"] = str(tmp_path / "data")
    env["ROBOSEARCH_HEAVY_LOCK"] = str(cli_lock)
    return env


@pytest.fixture
def marker() -> Iterator[str]:
    """Unique number for ``sleep 600.<marker>`` processes; leftovers are killed on teardown."""
    tag = f"{os.getpid()}{time.monotonic_ns() % 100000}"
    yield tag
    for pid in _marked_pids(tag) + _marked_pids(tag, 81):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _marked_pids(tag: str, duration: int = 600) -> list[int]:
    out = subprocess.run(
        ["ps", "-axo", "pid=,args="], capture_output=True, text=True, check=True
    ).stdout
    needle = f"sleep {duration}.{tag}"
    return [
        int(line.split(None, 1)[0])
        for line in out.splitlines()
        if needle in line and "ps -axo" not in line
    ]


def _cli(
    args: list[str], env: dict[str, str], timeout: float = 60
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _py(code: str, *extra: str) -> list[str]:
    return [sys.executable, "-c", code, *extra]


def _wait_until(predicate: Callable[[], bool], what: str, timeout: float = 20) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _tree_command(tmp_path: Path, tag: str) -> tuple[list[str], Path, Path]:
    """sh child (pid file C) with a background grandchild ``sleep 600.<tag>`` (pid file G)."""
    cfile, gfile = tmp_path / "child.pid", tmp_path / "grandchild.pid"
    script = f"sleep 600.{tag} & echo $! > {gfile}; echo $$ > {cfile}; wait"
    return ["sh", "-c", script], cfile, gfile


def _read_pid(path: Path) -> int:
    return int(path.read_text(encoding="utf-8").strip())


def _spawn_wrapper(args: list[str], env: dict[str, str], **kwargs: Any) -> subprocess.Popen[str]:
    return subprocess.Popen([sys.executable, str(SCRIPT), *args], env=env, text=True, **kwargs)


@pytest.mark.parametrize("code", [0, 3])
def test_cli_propagates_exit_code(cli_env: dict[str, str], cli_lock: Path, code: int) -> None:
    res = _cli(["--", *_py(f"import sys; sys.exit({code})")], cli_env)
    assert res.returncode == code
    assert _free(cli_lock)


def test_cli_records_redacted_holder_and_removes_it(
    cli_env: dict[str, str], cli_lock: Path
) -> None:
    sidecar = holder_path_for(cli_lock)
    code = f"print(open({str(sidecar)!r}).read())"
    res = _cli(["--label", "cli-test", "--", *_py(code, "--api-key=topsecret")], cli_env)
    assert res.returncode == 0, res.stderr
    raw = json.loads(res.stdout)
    assert raw["label"] == "cli-test"
    assert "topsecret" not in res.stdout
    assert "-c" in raw["command"]
    assert cli_lock.exists()
    assert not sidecar.exists()


def test_cli_lock_is_inherited_by_the_child_but_not_leaked_when_done(
    cli_env: dict[str, str], cli_lock: Path
) -> None:
    # the lock fd number is unknown to the test: probe that SOME inherited fd is the lock file
    probe = textwrap.dedent(
        f"""
        import os
        lock = os.stat({str(cli_lock)!r})
        hits = []
        for fd in range(3, 64):
            try:
                st = os.fstat(fd)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) == (lock.st_dev, lock.st_ino):
                hits.append(fd)
        print(len(hits))
        """
    )
    res = _cli(["--", *_py(probe)], cli_env)
    assert res.returncode == 0, res.stderr
    assert int(res.stdout.strip()) >= 1
    assert _free(cli_lock)


def test_cli_default_lock_is_machine_wide_not_under_data_dir(
    tmp_path: Path, cli_env: dict[str, str]
) -> None:
    env = {k: v for k, v in cli_env.items() if k != "ROBOSEARCH_HEAVY_LOCK"}
    env["XDG_CACHE_HOME"] = str(tmp_path / "xdg")
    expected = (tmp_path / "xdg" / "robosearch" / "heavy.lock").resolve()
    for data in ("worktree-a", "worktree-b"):
        env["ROBOSEARCH_DATA_DIR"] = str(tmp_path / data)
        assert _cli(["--", *_py("pass")], env).returncode == 0
        assert not (tmp_path / data).exists()  # the wrapper never touches the data dir
    assert expected.exists()
    with HeavyLock(expected):
        for data in ("worktree-a", "worktree-b"):
            env["ROBOSEARCH_DATA_DIR"] = str(tmp_path / data)
            res = _cli(["--timeout", "0.2", "--", "true"], env)
            assert res.returncode == 75
            assert f"held by {os.getpid()} (" in res.stderr


def test_cli_signal_death_maps_to_128_plus_n(cli_env: dict[str, str], cli_lock: Path) -> None:
    res = _cli(["--", *_py("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")], cli_env)
    assert res.returncode == 128 + signal.SIGKILL
    assert _free(cli_lock)


def test_cli_command_not_found(cli_env: dict[str, str], cli_lock: Path) -> None:
    res = _cli(["--", "definitely-not-a-real-command-xyz"], cli_env)
    assert res.returncode == 127
    assert _free(cli_lock)


def test_cli_child_runs_in_its_own_session_with_signals_unblocked(
    cli_env: dict[str, str], tmp_path: Path
) -> None:
    out = tmp_path / "child.json"
    code = textwrap.dedent(
        f"""
        import json, os, signal
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, [])
        json.dump({{"pid": os.getpid(), "pgid": os.getpgrp(), "sid": os.getsid(0),
                   "ppid": os.getppid(),
                   "blocked": [int(s) for s in mask]}}, open({str(out)!r}, "w"))
        """
    )
    assert _cli(["--", *_py(code)], cli_env).returncode == 0
    info = json.loads(out.read_text(encoding="utf-8"))
    assert info["pgid"] == info["pid"] == info["sid"]  # own session and group leader
    assert info["pgid"] != os.getpgrp()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        assert int(sig) not in info["blocked"]  # the Popen-time mask is not inherited


def test_cli_sigterm_kills_the_whole_process_group_and_frees_the_lock(
    cli_env: dict[str, str], cli_lock: Path, tmp_path: Path, marker: str
) -> None:
    command, cfile, gfile = _tree_command(tmp_path, marker)
    proc = _spawn_wrapper(["--", *command], cli_env, stderr=subprocess.DEVNULL)
    try:
        _wait_until(lambda: cfile.exists() and gfile.exists(), "child tree")
        cpid, gpid = _read_pid(cfile), _read_pid(gfile)
        assert not _free(cli_lock)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=20) == 128 + signal.SIGTERM
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    _wait_until(lambda: not _pid_alive(cpid) and not _pid_alive(gpid), "tree to die", 10)
    assert _marked_pids(marker) == []
    assert _free(cli_lock)


def test_cli_sigint_is_delivered_to_the_child_exactly_once(
    cli_env: dict[str, str], tmp_path: Path
) -> None:
    log, ready = tmp_path / "sigint.log", tmp_path / "ready"
    code = textwrap.dedent(
        f"""
        import os, signal, time
        def handler(signum, frame):
            open({str(log)!r}, "a").write("int\\n")
        signal.signal(signal.SIGINT, handler)
        open({str(ready)!r}, "w").write(str(os.getpid()))
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            time.sleep(0.05)
        """
    )
    proc = _spawn_wrapper(["--", *_py(code)], cli_env)
    _wait_until(ready.exists, "child ready")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(timeout=20) == 0  # the child survived its (single) SIGINT and finished
    assert log.read_text(encoding="utf-8").splitlines() == ["int"]


def test_cli_kill9_wrapper_keeps_the_lock_while_any_descendant_lives(
    cli_env: dict[str, str], cli_lock: Path, tmp_path: Path, marker: str
) -> None:
    command, cfile, gfile = _tree_command(tmp_path, marker)
    proc = _spawn_wrapper(["--", *command], cli_env, stderr=subprocess.DEVNULL)
    try:
        _wait_until(lambda: cfile.exists() and gfile.exists(), "child tree")
        cpid, gpid = _read_pid(cfile), _read_pid(gfile)
        proc.kill()  # SIGKILL: no cleanup of any kind in the wrapper
        proc.wait(timeout=10)
        assert _pid_alive(cpid)  # the job was not orphaned-and-killed, it keeps running...

        status = _cli(["--status"], cli_env).stdout
        assert status.startswith("held by "), status  # ...and it still holds the lock
        assert "holder exited" in status
        blocked = _cli(["--timeout", "0", "--", "true"], cli_env)
        assert blocked.returncode == 75

        os.kill(cpid, signal.SIGKILL)  # the child dies; the grandchild alone keeps the lock
        _wait_until(lambda: not _pid_alive(cpid), "child death", 10)
        assert _pid_alive(gpid)
        assert _cli(["--status"], cli_env).stdout.startswith("held by ")
        assert _cli(["--timeout", "0", "--", "true"], cli_env).returncode == 75

        os.kill(gpid, signal.SIGKILL)  # last holder gone: the kernel frees the lock
        _wait_until(lambda: not _pid_alive(gpid), "grandchild death", 10)
        assert _cli(["--status"], cli_env).stdout.strip() == "free"
        assert _cli(["--timeout", "5", "--", "true"], cli_env).returncode == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_cli_sigterm_right_after_acquire_leaves_no_orphans(
    cli_env: dict[str, str], tmp_path: Path, marker: str
) -> None:
    """60 wrappers, each SIGTERMed as soon as it holds its (private) lock: no child survives."""
    runs = 60
    procs: list[tuple[subprocess.Popen[str], Path]] = []
    for batch in range(3):
        wave: list[tuple[subprocess.Popen[str], Path]] = []
        for i in range(batch * 20, batch * 20 + 20):
            lock = tmp_path / f"race-{i}" / "heavy.lock"
            wave.append(
                (
                    _spawn_wrapper(
                        ["--lock-path", str(lock), "--", "sleep", f"600.{marker}"],
                        cli_env,
                        stderr=subprocess.DEVNULL,
                    ),
                    holder_path_for(lock),
                )
            )
        deadline = time.monotonic() + 60
        for proc, sidecar in wave:
            while not sidecar.exists():
                assert time.monotonic() < deadline, "wrapper never acquired its lock"
                time.sleep(0.001)
            proc.send_signal(signal.SIGTERM)
        procs.extend(wave)
    codes = [proc.wait(timeout=60) for proc, _ in procs]
    assert len(codes) == runs
    assert codes == [128 + signal.SIGTERM] * runs
    _wait_until(lambda: _marked_pids(marker) == [], "no orphaned sleep processes", 10)


def test_cli_timeout_exits_75_naming_holder(cli_env: dict[str, str], cli_lock: Path) -> None:
    with HeavyLock(cli_lock, label="held-in-test"):
        res = _cli(["--timeout", "0.3", "--", *_py("print('should not run')")], cli_env)
    assert res.returncode == 75
    assert "should not run" not in res.stdout
    assert f"held by {os.getpid()} (" in res.stderr
    assert len(res.stderr.strip().splitlines()) <= 2  # waiting notice + one-line message


def test_cli_status_free_and_held(cli_env: dict[str, str], cli_lock: Path) -> None:
    free = _cli(["--status"], cli_env)
    assert free.returncode == 0
    assert free.stdout.strip() == "free"
    assert not cli_lock.parent.exists()  # --status never creates anything
    with HeavyLock(cli_lock, label="status-test"):
        held = _cli(["--status"], cli_env)
        assert held.returncode == 0
        assert f"held by {os.getpid()} (" in held.stdout
        assert "status-test" in held.stdout
    assert _cli(["--status"], cli_env).stdout.strip() == "free"


@pytest.mark.parametrize("args", [[], ["--"], ["--timeout", "5"], ["--timeout", "5", "--"]])
def test_cli_missing_command_is_usage_error(cli_env: dict[str, str], args: list[str]) -> None:
    res = _cli(args, cli_env)
    assert res.returncode == 2
    assert "COMMAND" in res.stderr


def test_cli_lock_path_override(cli_env: dict[str, str], tmp_path: Path, cli_lock: Path) -> None:
    custom = tmp_path / "elsewhere" / "x.lock"
    res = _cli(["--lock-path", str(custom), "--", *_py("pass")], cli_env)
    assert res.returncode == 0
    assert custom.exists()
    assert not cli_lock.exists()
    assert not (tmp_path / "data").exists()


def _assert_one_line_error(res: subprocess.CompletedProcess[str]) -> None:
    assert res.returncode == 73, res.stderr
    assert "Traceback" not in res.stderr
    lines = res.stderr.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("heavy_lock: cannot use lock file")


def test_cli_unusable_lock_directory_exits_73(cli_env: dict[str, str]) -> None:
    res = _cli(["--lock-path", "/dev/null/sub/heavy.lock", "--", "true"], cli_env)
    _assert_one_line_error(res)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permission bits")
def test_cli_permission_errors_exit_73(cli_env: dict[str, str], tmp_path: Path) -> None:
    locked = tmp_path / "ro"
    locked.mkdir()
    readonly_file = locked / "heavy.lock"
    readonly_file.touch()
    readonly_file.chmod(0o444)
    locked.chmod(0o500)
    try:
        _assert_one_line_error(_cli(["--lock-path", str(readonly_file), "--", "true"], cli_env))
        _assert_one_line_error(
            _cli(["--lock-path", str(locked / "sub" / "heavy.lock"), "--", "true"], cli_env)
        )
    finally:
        locked.chmod(0o700)


_WORKER = textwrap.dedent(
    """
    import sys, time
    name, log = sys.argv[1], sys.argv[2]
    with open(log, "a") as f:
        f.write(f"start {name}\\n"); f.flush()
    time.sleep(0.6)
    with open(log, "a") as f:
        f.write(f"end {name}\\n"); f.flush()
    """
)


def _assert_sequential(log: Path, names: list[str]) -> None:
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * len(names)
    for i in range(0, len(lines), 2):  # each start is immediately followed by its own end
        kind, name = lines[i].split()
        assert kind == "start"
        assert lines[i + 1] == f"end {name}"
    assert sorted(line.split()[1] for line in lines[::2]) == sorted(names)


def _race(envs: dict[str, dict[str, str]], tmp_path: Path) -> Path:
    log = tmp_path / "log.txt"
    worker = tmp_path / "worker.py"
    worker.write_text(_WORKER, encoding="utf-8")
    procs = [
        _spawn_wrapper(
            ["--", sys.executable, str(worker), name, str(log)],
            env,
            stderr=subprocess.DEVNULL,
        )
        for name, env in envs.items()
    ]
    for p in procs:
        assert p.wait(timeout=60) == 0
    return log


def test_cli_concurrent_wrappers_run_strictly_sequentially(
    cli_env: dict[str, str], cli_lock: Path, tmp_path: Path
) -> None:
    log = _race({"a": cli_env, "b": cli_env, "c": cli_env}, tmp_path)
    _assert_sequential(log, ["a", "b", "c"])
    assert _free(cli_lock)


def test_cli_wrappers_with_different_data_dirs_still_serialize(
    cli_env: dict[str, str], tmp_path: Path
) -> None:
    base = {k: v for k, v in cli_env.items() if k != "ROBOSEARCH_HEAVY_LOCK"}
    base["XDG_CACHE_HOME"] = str(tmp_path / "xdg")
    envs = {
        name: {**base, "ROBOSEARCH_DATA_DIR": str(tmp_path / f"worktree-{name}")}
        for name in ("a", "b")
    }
    log = _race(envs, tmp_path)
    _assert_sequential(log, ["a", "b"])
    assert (tmp_path / "xdg" / "robosearch" / "heavy.lock").exists()


# --------------------------------------------- release policy: reap the group, then close


def test_library_release_without_unlock_keeps_lock_for_other_fd_holders(lock_path: Path) -> None:
    lock = HeavyLock(lock_path)
    lock.acquire()
    inherited = os.dup(lock.fileno())  # stands in for a descendant's inherited descriptor
    try:
        lock.release(unlock=False)
        assert lock_is_held(lock_path)  # closing our fd alone does not free the lock
        assert holder_path_for(lock_path).exists()  # ...so the sidecar stays to name the job
    finally:
        os.close(inherited)
    assert not lock_is_held(lock_path)
    assert _free(lock_path)  # and the registry was cleared


def test_library_release_without_unlock_removes_sidecar_when_free(lock_path: Path) -> None:
    lock = HeavyLock(lock_path)
    lock.acquire()
    lock.release(unlock=False)
    assert not holder_path_for(lock_path).exists()
    assert not lock_is_held(lock_path)


def test_cli_background_leftover_is_reaped_before_the_lock_is_released(
    cli_env: dict[str, str], cli_lock: Path, marker: str
) -> None:
    res = _cli(
        ["--grace", "0.3", "--", "sh", "-c", f"sleep 81.{marker} & echo parent-done"], cli_env
    )
    assert res.returncode == 0, res.stderr
    assert "parent-done" in res.stdout
    assert _marked_pids(marker, 81) == []  # the background sleep did not survive the wrapper
    assert _free(cli_lock)


_FORK_POOL_JOB = textwrap.dedent(
    """
    import multiprocessing, os, signal, sys, time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    root = Path(sys.argv[1])

    def work(i):
        (root / f"worker{i}.pid").write_text(str(os.getpid()))
        time.sleep(600)

    pool = ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork"))
    for i in range(2):
        pool.submit(work, i)
    while not all((root / f"worker{i}.pid").exists() for i in range(2)):
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGKILL)  # OOM stand-in: no cleanup, workers are left behind
    """
)


def test_cli_fork_pool_job_that_sigkills_itself_leaves_no_workers_and_a_free_lock(
    cli_env: dict[str, str], cli_lock: Path, tmp_path: Path
) -> None:
    pids: list[int] = []
    try:
        res = _cli(["--grace", "0.3", "--", *_py(_FORK_POOL_JOB, str(tmp_path))], cli_env)
        pids = [_read_pid(tmp_path / f"worker{i}.pid") for i in range(2)]
        assert res.returncode == 128 + signal.SIGKILL, res.stderr
        _wait_until(lambda: not any(_pid_alive(p) for p in pids), "pool workers to be reaped", 10)
        assert _free(cli_lock)
    finally:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def test_cli_escaped_descendant_keeps_the_lock_until_it_dies(
    cli_env: dict[str, str], cli_lock: Path, tmp_path: Path
) -> None:
    pidfile = tmp_path / "escaped.pid"
    code = textwrap.dedent(
        f"""
        import os, time
        if os.fork() == 0:
            os.setsid()  # leaves the wrapper's process group, keeps the inherited lock fd
            null = os.open(os.devnull, os.O_RDWR)
            os.dup2(null, 1)  # release the capture pipes so the test's subprocess.run can end
            os.dup2(null, 2)
            open({str(pidfile)!r}, "w").write(str(os.getpid()))
            time.sleep(600)
            os._exit(0)
        while not os.path.exists({str(pidfile)!r}):
            time.sleep(0.02)
        """
    )
    escaped = 0
    try:
        res = _cli(["--grace", "0.3", "--", *_py(code)], cli_env)
        assert res.returncode == 0, res.stderr
        escaped = _read_pid(pidfile)
        assert _pid_alive(escaped)  # not in the group, so not reaped
        status = _cli(["--status"], cli_env).stdout
        assert status.startswith("held by "), status
        assert _cli(["--timeout", "0", "--", "true"], cli_env).returncode == 75
        os.kill(escaped, signal.SIGKILL)
        _wait_until(lambda: not _pid_alive(escaped), "escaped descendant death", 10)
        assert _cli(["--status"], cli_env).stdout.strip() == "free"
        assert _cli(["--timeout", "5", "--", "true"], cli_env).returncode == 0
    finally:
        if not escaped and pidfile.exists():
            escaped = _read_pid(pidfile)
        if escaped:
            with contextlib.suppress(ProcessLookupError):
                os.kill(escaped, signal.SIGKILL)


def test_cli_clean_job_adds_no_grace_delay(cli_env: dict[str, str], cli_lock: Path) -> None:
    start = time.monotonic()
    res = _cli(["--grace", "60", "--", "true"], cli_env)
    assert res.returncode == 0
    assert time.monotonic() - start < 30  # a 60 s grace wait would show up here
    assert _free(cli_lock)


def test_cli_negative_grace_is_a_usage_error(cli_env: dict[str, str]) -> None:
    res = _cli(["--grace", "-1", "--", "true"], cli_env)
    assert res.returncode == 2
    assert "--grace" in res.stderr
