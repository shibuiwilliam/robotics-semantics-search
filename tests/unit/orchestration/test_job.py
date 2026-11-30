"""The Dagster job and schedule over a fake stage runner (ADR-0017): order, failure, the heavy
lock, telemetry and what gets persisted. A persistent instance under a temporary data directory;
no daemon, no webserver; ``HOME`` is a decoy."""

from __future__ import annotations

import contextlib
import fcntl
import itertools
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from robosearch.orchestration import stages
from robosearch.orchestration.runner import RunSummary, run_job, tick_schedule
from robosearch.orchestration.stages import CommandResult
from robosearch.settings import Settings, override_settings
from robosearch.storage.heavy_lock import HeavyLock, lock_is_held
from tests.unit.orchestration.support import (
    FakeRunner,
    files_containing,
    isolated_env,
    make_config,
    pid_gone,
    wait_for_file,
)

if TYPE_CHECKING:
    import dagster
else:
    dagster = pytest.importorskip("dagster")

pytestmark = pytest.mark.unit

__all__ = ["isolated_env"]

REPO_ROOT = Path(__file__).resolve().parents[3]
T = datetime(2026, 11, 30, 3, 0, tzinfo=UTC)


@pytest.fixture
def settings(isolated_env: Path, tmp_path: Path) -> Settings:
    return override_settings(data_dir=tmp_path / "data", workers=2)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeRunner:
    runner = FakeRunner()
    monkeypatch.setattr(stages, "run_command", runner)
    return runner


def _statuses(summary: RunSummary) -> list[tuple[str, str, int | None]]:
    return [(s.stage, s.status, s.exit_code) for s in summary.stages]


def _assert_no_telemetry(settings: Settings, decoy_home: Path) -> None:
    for root in (settings.dagster_home, decoy_home):
        assert not list(root.rglob(".telemetry"))
        assert not list(root.rglob("event.log"))
    assert not (decoy_home / ".dagster").exists()


def test_run_executes_the_four_stages_in_order_with_the_lock_inherited(
    settings: Settings, fake: FakeRunner, isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    held: list[bool] = []
    fake.probe = lambda _call: held.append(lock_is_held(settings.heavy_lock_path))
    acquired: list[str] = []
    original = HeavyLock.acquire

    def counting(self: HeavyLock) -> None:
        acquired.append(self.command)
        original(self)

    monkeypatch.setattr(HeavyLock, "acquire", counting)
    summary = run_job(make_config(), settings)
    assert summary.success, summary.to_dict()
    assert fake.commands == list(stages.STAGES)
    assert _statuses(summary) == [(s, "success", 0) for s in stages.STAGES]
    assert summary.stages[0].output_tail == ("pass1 done",)
    assert summary.run_requests is None and summary.dagster_run_id
    for call in fake.calls:
        assert call.argv[:7] == [
            sys.executable,
            "-m",
            "robosearch.cli",
            "--data-dir",
            str(settings.data_dir),
            "--workers",
            "2",
        ]
        assert call.env["ROBOSEARCH_ALLOW_API"] == "0"
        assert len(call.pass_fds) == 1  # the heavy lock: a killed orchestrator keeps it held
    # one acquisition for the whole run, held during every stage and released afterwards
    assert len(acquired) == 1 and str(settings.data_dir) not in acquired[0]
    assert held == [True] * 4
    assert not lock_is_held(settings.heavy_lock_path)
    assert summary.telemetry_enabled is False and summary.nux_enabled is False
    _assert_no_telemetry(settings, isolated_env)
    leaks = files_containing(settings.dagster_home, [str(settings.data_dir), str(REPO_ROOT)])
    assert leaks == []


def test_a_failed_stage_fails_the_run_and_stops_the_chain(
    settings: Settings, fake: FakeRunner, isolated_env: Path
) -> None:
    secret = "sk-abcdefgh12345678"
    fake.results["annotate"] = CommandResult(
        3, ("annotate: working", f"error: cannot read {settings.data_dir}/lake/x key {secret}")
    )
    summary = run_job(make_config(), settings)
    assert not summary.success
    assert fake.commands == ["pass1", "pass2", "annotate"]
    assert _statuses(summary) == [
        ("pass1", "success", 0),
        ("pass2", "success", 0),
        ("annotate", "failed", 3),
    ]
    message = summary.stages[-1].message
    assert message is not None
    assert "stage annotate failed (exit 3)" in message and "cannot read <path>" in message
    assert secret not in message and str(settings.data_dir) not in message
    assert not lock_is_held(settings.heavy_lock_path)
    needles = [str(settings.data_dir), str(REPO_ROOT), str(Path(sys.prefix)), secret]
    assert files_containing(settings.dagster_home, needles) == []
    assert files_containing(settings.dagster_home, ["cannot read <path>"])  # it IS recorded


def test_an_error_while_starting_a_stage_is_recorded_scrubbed(
    settings: Settings, fake: FakeRunner
) -> None:
    fake.raises["pass2"] = OSError(f"cannot start {settings.data_dir}/x")
    summary = run_job(make_config(), settings)
    assert not summary.success and fake.commands == ["pass1", "pass2"]
    last = summary.stages[-1]
    assert (last.stage, last.status, last.exit_code) == ("pass2", "failed", None)
    assert last.message is not None and "OSError" in last.message
    assert str(settings.data_dir) not in last.message
    assert files_containing(settings.dagster_home, [str(settings.data_dir)]) == []


def test_a_second_run_waits_for_the_heavy_lock(settings: Settings, fake: FakeRunner) -> None:
    path = settings.heavy_lock_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    released: list[float] = []
    started: list[float] = []
    fake.probe = lambda _call: started.append(time.monotonic())

    def release() -> None:
        released.append(time.monotonic())
        fcntl.flock(fd, fcntl.LOCK_UN)

    timer = threading.Timer(2.0, release)
    timer.start()
    try:
        summary = run_job(make_config(heavy_lock_timeout_sec=60.0), settings)
    finally:
        timer.cancel()
        os.close(fd)
    assert summary.success
    assert released and started[0] >= released[0]


def test_a_lock_that_stays_held_fails_the_run_before_any_stage(
    settings: Settings, fake: FakeRunner
) -> None:
    path = settings.heavy_lock_path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    fcntl.flock(fd, fcntl.LOCK_EX)
    try:
        summary = run_job(make_config(heavy_lock_timeout_sec=0.0), settings)
    finally:
        os.close(fd)
    assert not summary.success and fake.calls == []
    message = summary.stages[0].message
    assert message is not None and "heavy lock" in message and str(path) not in message


def test_the_schedule_tick_yields_one_run_request_with_the_run_config(
    settings: Settings, fake: FakeRunner, isolated_env: Path
) -> None:
    config = make_config(pass1={"config": "configs/sim/pass1/smoke.yaml", "episodes": 4, "seed": 9})
    summary = tick_schedule(config, settings, at=T)
    assert summary.run_requests == 1 and summary.success
    assert fake.commands == list(stages.STAGES)
    assert fake.calls[0].argv[7:] == stages.stage_argv("pass1", config)
    assert "9" in fake.calls[0].argv
    _assert_no_telemetry(settings, isolated_env)


def test_the_definitions_hold_one_stopped_schedule_and_a_linear_in_process_job(
    isolated_env: Path,
) -> None:
    from robosearch.orchestration import definitions

    config = make_config(schedule={"cron": "15 4 * * 1", "timezone": "Asia/Tokyo"})
    defs = definitions.build_definitions(config)
    assert len(list(defs.schedules or [])) == 1 and len(list(defs.jobs or [])) == 1
    job = definitions.build_job()
    schedule = definitions.build_schedule(config, job)
    assert schedule.default_status == dagster.DefaultScheduleStatus.STOPPED
    assert schedule.cron_schedule == "15 4 * * 1"
    assert schedule.execution_timezone == "Asia/Tokyo"
    assert job.executor_def.name == "in_process"
    graph: Any = job.graph
    order = [str(node.name) for node in graph.nodes_in_topological_order]
    assert order == list(stages.STAGES)
    for earlier, later in itertools.pairwise(order):
        upstream = graph.dependency_structure.input_to_upstream_outputs_for_node(later)
        assert [h.node_name for outputs in upstream.values() for h in outputs] == [earlier]
    assert type(definitions.defs).__name__ == "Definitions"
    assert list(isolated_env.iterdir()) == []


def test_the_job_refuses_an_instance_with_telemetry_enabled(
    settings: Settings,
    fake: FakeRunner,
    isolated_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch through other tooling (daemon, UI) with its own instance settings."""
    from robosearch.orchestration import definitions

    monkeypatch.setenv("DAGSTER_DISABLE_TELEMETRY", "1")
    other = tmp_path / "other-home"
    other.mkdir()
    monkeypatch.setenv("DAGSTER_HOME", str(other))
    config = make_config()
    with dagster.DagsterInstance.local_temp(
        str(other), overrides={"telemetry": {"enabled": True}}
    ) as instance:
        assert instance.telemetry_enabled
        result = definitions.build_job().execute_in_process(
            run_config=definitions.run_config_for(config),
            instance=instance,
            raise_on_error=False,
        )
    assert not result.success and fake.calls == []
    reasons = [
        e.step_failure_data.user_failure_data for e in result.all_events if e.is_step_failure
    ]
    assert len(reasons) == 1 and reasons[0] is not None
    assert "telemetry is enabled" in str(reasons[0].description)


def test_a_failing_command_line_stage_never_reaches_the_next_one(settings: Settings) -> None:
    """The real CLI (no fake): a config that does not exist fails Pass 1 within seconds."""
    config = make_config(
        pass1={"config": "configs/orchestration/does-not-exist.yaml", "episodes": 1, "seed": 1}
    )
    summary = run_job(config, settings)
    assert not summary.success
    assert [s.stage for s in summary.stages] == ["pass1"]
    last = summary.stages[0]
    assert last.exit_code == 1
    assert last.message is not None and "config file not found" in last.message
    assert not settings.runs_dir.exists()
    needles = [str(settings.data_dir), str(REPO_ROOT)]
    assert files_containing(settings.dagster_home, needles) == []


# --------------------------------------------------------------------------- process groups
def _stage_code(monkeypatch: pytest.MonkeyPatch, code: str) -> None:
    """Replace the CLI by ``code`` (``sys.argv[1]`` = the stage), run by the real runner."""

    def argv(args: Sequence[str], **_: object) -> list[str]:
        return [sys.executable, "-c", code, args[0]]

    monkeypatch.setattr(stages, "cli_argv", argv)
    monkeypatch.setattr(stages, "GROUP_GRACE_SEC", 0.3)
    monkeypatch.setattr(stages, "TERM_GRACE_SEC", 0.5)
    monkeypatch.setattr(stages, "DRAIN_TIMEOUT_SEC", 1.0)


def _leaving_stage(directory: Path, spawn: str) -> str:
    """Pass 1 leaves a sleeping process behind; Pass 2 records whether it is still there."""
    pid_file, seen = str(directory / "left.pid"), str(directory / "seen")
    return textwrap.dedent(
        f"""
        import os, subprocess, sys
        if sys.argv[1] == "pass1":
            left = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"], {spawn},
                stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            open({pid_file!r}, "w").write(str(left.pid))
        elif sys.argv[1] == "pass2":
            try:
                os.kill(int(open({pid_file!r}).read()), 0)
                state = "alive"
            except ProcessLookupError:
                state = "gone"
            open({seen!r}, "w").write(state)
        """
    )


def _kill(pid_file: Path) -> None:
    with contextlib.suppress(OSError, ValueError):
        os.kill(int(pid_file.read_text()), signal.SIGKILL)


def test_the_next_stage_starts_only_when_the_previous_group_is_empty(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # same process group, but it holds neither the lock descriptor nor the output pipe
    _stage_code(monkeypatch, _leaving_stage(tmp_path, "close_fds=True, stdout=subprocess.DEVNULL"))
    try:
        summary = run_job(make_config(), settings)
        assert summary.success, summary.to_dict()
        assert (tmp_path / "seen").read_text() == "gone"
        assert not lock_is_held(settings.heavy_lock_path)
    finally:
        _kill(tmp_path / "left.pid")


def test_teardown_leaves_the_lock_to_a_process_that_still_holds_the_descriptor(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It left the group (and the pipe), so it cannot be ended or seen: the kernel lock it
    inherited must stay held until it exits (released by closing, never by unlocking)."""
    spawn = "start_new_session=True, close_fds=False, stdout=subprocess.DEVNULL"
    _stage_code(monkeypatch, _leaving_stage(tmp_path, spawn))
    try:
        summary = run_job(make_config(), settings)
        assert summary.success, summary.to_dict()
        assert lock_is_held(settings.heavy_lock_path)
        second = run_job(make_config(heavy_lock_timeout_sec=0.0), settings)
        assert not second.success
        _kill(tmp_path / "left.pid")
        assert pid_gone(int((tmp_path / "left.pid").read_text()), timeout=5.0)
        assert not lock_is_held(settings.heavy_lock_path)
    finally:
        _kill(tmp_path / "left.pid")


def test_a_stage_whose_process_escaped_with_the_pipe_fails_and_stops_the_chain(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = "start_new_session=True, close_fds=False"
    _stage_code(monkeypatch, _leaving_stage(tmp_path, spawn))
    try:
        summary = run_job(make_config(), settings)
        assert not summary.success
        assert _statuses(summary) == [("pass1", "failed", 0)]
        message = summary.stages[0].message
        assert message is not None and "process group" in message
        assert not (tmp_path / "seen").exists()
        assert lock_is_held(settings.heavy_lock_path)
    finally:
        _kill(tmp_path / "left.pid")


_JOB_DRIVER = textwrap.dedent(
    """
    import signal, sys
    from robosearch.orchestration import runner, stages
    from robosearch.settings import get_settings
    from tests.unit.orchestration.support import make_config

    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    stages.cli_argv = lambda args, **_: [sys.executable, "-c", sys.argv[1], args[0]]
    stages.GROUP_GRACE_SEC, stages.TERM_GRACE_SEC = 0.3, 0.5
    try:
        summary = runner.run_job(make_config(), get_settings())
        print("finished success=", summary.success)
    except BaseException as exc:
        print("raised", type(exc).__name__)
    """
)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_interrupting_a_run_ends_the_stage_group_and_frees_the_lock(
    settings: Settings, tmp_path: Path, signum: signal.Signals
) -> None:
    pid_file = tmp_path / "left.pid"
    stage = textwrap.dedent(
        f"""
        import subprocess, sys, time
        left = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        open({str(pid_file)!r}, "w").write(str(left.pid))
        time.sleep(60)
        """
    )
    driver = subprocess.Popen(
        [sys.executable, "-c", _JOB_DRIVER, stage],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        wait_for_file(pid_file, timeout=60.0)
        driver.send_signal(signum)
        output, _ = driver.communicate(timeout=60)
        assert driver.returncode == 0, output
        assert "finished success= True" not in output, output
        assert pid_gone(int(pid_file.read_text()), timeout=5.0)
        assert not lock_is_held(settings.heavy_lock_path)
    finally:
        driver.kill()
        _kill(pid_file)


# --------------------------------------------------------------------------- other launchers
NOOP_COMPUTE_LOGS = {
    "module": "dagster._core.storage.noop_compute_log_manager",
    "class": "NoOpComputeLogManager",
}


def _launch_elsewhere(home: Path, overrides: dict[str, object]) -> Any:
    """The job on an instance this package did not prepare (``dagster dev``, a daemon)."""
    from robosearch.orchestration import definitions

    home.mkdir()
    with dagster.DagsterInstance.local_temp(str(home), overrides=overrides) as instance:
        return definitions.build_job().execute_in_process(
            run_config=definitions.run_config_for(make_config()),
            instance=instance,
            raise_on_error=False,
        )


def test_another_launcher_persists_no_absolute_path_when_a_stage_fails(
    settings: Settings,
    fake: FakeRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing set ``DAGSTER_REDACT_USER_CODE_ERRORS``: the job itself must."""
    monkeypatch.setenv("DAGSTER_DISABLE_TELEMETRY", "1")
    home = tmp_path / "other-home"
    monkeypatch.setenv("DAGSTER_HOME", str(home))
    fake.results["pass1"] = CommandResult(1, ("error: boom",))
    result = _launch_elsewhere(
        home, {"telemetry": {"enabled": False}, "compute_logs": NOOP_COMPUTE_LOGS}
    )
    assert not result.success and fake.commands == ["pass1"]
    assert files_containing(home, ["error: boom"])  # the failure is recorded
    assert files_containing(home, [str(REPO_ROOT), str(Path(sys.prefix))]) == []
    assert os.environ["DAGSTER_REDACT_USER_CODE_ERRORS"] == "1"


def test_the_job_refuses_an_instance_that_stores_compute_logs(
    settings: Settings, fake: FakeRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DAGSTER_DISABLE_TELEMETRY", "1")
    home = tmp_path / "other-home"
    monkeypatch.setenv("DAGSTER_HOME", str(home))
    result = _launch_elsewhere(home, {"telemetry": {"enabled": False}})
    assert not result.success and fake.calls == []
    reasons = [
        e.step_failure_data.user_failure_data for e in result.all_events if e.is_step_failure
    ]
    assert reasons[0] is not None and "compute log" in str(reasons[0].description)
