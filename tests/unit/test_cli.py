"""Tests for the ``robosearch`` CLI skeleton (PLAN.md P0-13). Hermetic: data dir is a tmp dir."""

from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from typer.testing import CliRunner

from robosearch import __version__
from robosearch import cli as cli_module
from robosearch.cli import app
from robosearch.settings import Settings, get_settings
from robosearch.storage.run_manifest import create_run

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

_VOLATILE_ENV = ("PYTEST_CURRENT_TEST",)  # rewritten by pytest itself on every phase


def _environ_snapshot() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _VOLATILE_ENV}


@pytest.fixture(autouse=True)
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    """``override_settings`` (the CLI's global options) exports ``ROBOSEARCH_*`` variables that
    the autouse monkeypatch cannot know about: snapshot after isolation, restore before it undoes.
    Depending on ``_hermetic_environment`` orders this fixture inside it."""
    before = _environ_snapshot()
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k not in _VOLATILE_ENV]:
            del os.environ[key]
        os.environ.update(before)


@pytest.fixture(scope="module", autouse=True)
def _environ_unchanged_after_module() -> Iterator[None]:
    """No CLI test may leak environment variables past the end of this module.

    The baseline is taken when this module starts running (not at import), so a leak by an
    earlier test module is not blamed on the CLI tests."""
    baseline = _environ_snapshot()
    yield
    assert _environ_snapshot() == baseline


runner = CliRunner()

COMMANDS = (
    "pass1",
    "pass2",
    "corpus",
    "annotate",
    "index",
    "search",
    "train-ts",
    "serve",
    "train",
    "eval",
    "simulate",
    "retrain",
    "promote",
    "logs",
    "status",
    "doctor",
    "version",
)


def _probe_allow_api() -> bool:
    return get_settings().allow_api


# --------------------------------------------------------------------------- help / version
def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.stdout


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output
    assert "pass1" in result.output


def test_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.stdout.strip() == __version__


def test_unknown_command_exits_2() -> None:
    assert runner.invoke(app, ["no-such-command"]).exit_code == 2
    assert runner.invoke(app, ["--no-such-option", "version"]).exit_code == 2


# --------------------------------------------------------------------------- stage stubs
# (no stage is a stub any more: pass1/pass2/corpus since P1-13 in tests/unit/test_cli_phase1.py;
# annotate, index, search, train-ts and serve since P2-17 in test_cli_phase2.py; train and eval
# since P3-15 in test_cli_train_eval.py)


@pytest.mark.parametrize(
    "argv",
    [
        ["pass1", "--episodes", "0"],
        ["pass1", "--episodes", "abc"],
        ["pass1", "--seed", "-1"],
        ["pass2", "--max-render", "0"],
        ["index", "--backend", "elasticsearch"],
        ["train", "--profile", "nonsense"],
        ["pass1", "--bogus"],
    ],
)
def test_stage_option_validation_exits_2(argv: list[str]) -> None:
    assert runner.invoke(app, argv).exit_code == 2


def test_stage_help_documents_options() -> None:
    out = runner.invoke(app, ["pass1", "--help"]).stdout
    for option in ("--config", "--episodes", "--seed", "--run-id"):
        assert option in out
    assert "--export-vespa" in runner.invoke(app, ["index", "--help"]).stdout


# --------------------------------------------------------------------------- global options
def test_allow_api_flows_into_settings_and_spawned_child() -> None:
    assert get_settings().allow_api is False
    result = runner.invoke(app, ["--allow-api", "version"])
    assert result.exit_code == 0
    assert get_settings().allow_api is True
    assert os.environ["ROBOSEARCH_ALLOW_API"] == "1"
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        assert pool.submit(_probe_allow_api).result(timeout=120) is True


def test_no_allow_api_overrides_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    assert runner.invoke(app, ["--no-allow-api", "version"]).exit_code == 0
    assert get_settings().allow_api is False


def test_data_dir_and_workers_flow_into_settings(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    result = runner.invoke(app, ["--data-dir", str(target), "--workers", "2", "version"])
    assert result.exit_code == 0
    settings = get_settings()
    assert settings.data_dir == target.resolve()
    assert settings.workers == 2


def test_invalid_workers_exits_2() -> None:
    assert runner.invoke(app, ["--workers", "0", "version"]).exit_code == 2


def test_no_global_option_leaves_settings_untouched() -> None:
    assert runner.invoke(app, ["version"]).exit_code == 0
    assert "ROBOSEARCH_ALLOW_API" not in os.environ


# --------------------------------------------------------------------------- error handling
def test_unexpected_exception_is_one_line_exit_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> Any:
        raise RuntimeError("kaboom")

    monkeypatch.setattr("robosearch.cli._collect_runs", boom)
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 1
    assert result.stderr.strip() == "error: RuntimeError: kaboom"
    assert "Traceback" not in result.output


def test_verbose_prints_traceback(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> Any:
        raise RuntimeError("kaboom")

    monkeypatch.setattr("robosearch.cli._collect_runs", boom)
    result = runner.invoke(app, ["--verbose", "status"])
    assert result.exit_code == 1
    assert "Traceback" in result.stderr
    assert "error: RuntimeError: kaboom" in result.stderr


# --------------------------------------------------------------------------- status
def test_status_empty_runs_dir() -> None:
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    assert "No runs yet" in result.stdout
    payload = json.loads(runner.invoke(app, ["status", "--json"]).stdout)
    assert payload["runs"] == []
    assert payload["latest"] is None


def test_status_lists_runs_newest_first() -> None:
    runs_dir = get_settings().runs_dir
    older = create_run(runs_dir, "pass1", {"episodes": 1}, run_id="20250101T000000Z-aaaaaaaa")
    older.mark_done("ep-0")
    newer = create_run(runs_dir, "pass2", {"episodes": 2}, run_id="20250102T000000Z-bbbbbbbb")

    result = runner.invoke(app, ["status"])
    assert result.exit_code == 0
    out = result.stdout
    assert out.index(newer.run_id) < out.index(older.run_id)
    assert "stage=pass1" in out
    assert "done=1" in out
    assert f"LATEST -> {newer.run_id}" in out

    payload = json.loads(runner.invoke(app, ["status", "--json"]).stdout)
    assert [r["run_id"] for r in payload["runs"]] == [newer.run_id, older.run_id]
    assert payload["latest"] == newer.run_id
    assert payload["runs"][1]["stage"] == "pass1"
    assert payload["runs"][1]["shards"]["done"] == 1


def test_status_reports_unreadable_run_without_hiding_others() -> None:
    runs_dir = get_settings().runs_dir
    good = create_run(runs_dir, "pass1", {}, run_id="20250101T000000Z-aaaaaaaa")
    (runs_dir / "broken-run").mkdir()
    result = runner.invoke(app, ["status", "--json"])
    assert result.exit_code == 0
    by_id = {r["run_id"]: r for r in json.loads(result.stdout)["runs"]}
    assert by_id[good.run_id]["stage"] == "pass1"
    assert "error" in by_id["broken-run"]


# --------------------------------------------------------------------------- doctor
def test_doctor_runs_on_this_machine() -> None:
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    for name in ("python", "platform", "mujoco_gl", "device", "libomp", "ffmpeg", "disk"):
        assert f"{name}:" in result.stdout
    for name in ("data_dir", "providers", "api", "heavy_lock"):
        assert f"{name}:" in result.stdout
    assert "[FAIL]" not in result.stdout
    assert "allow_api=false" in result.stdout


def test_doctor_never_prints_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = "sk-FAKE-doctor-secret-123456"
    monkeypatch.setenv("OPENAI_API_KEY", fake)
    monkeypatch.setenv("GEMINI_API_KEY", fake + "-g")
    result = runner.invoke(app, ["--verbose", "--allow-api", "doctor"])
    assert result.exit_code == 0, result.output
    assert fake not in result.stdout
    assert fake not in result.stderr
    assert "FAKE-doctor" not in result.output
    assert "openai_api_key=present" in result.stdout
    assert "gemini_api_key=present" in result.stdout


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores directory permissions"
)
def test_doctor_fails_on_unwritable_data_dir(tmp_path: Path) -> None:
    data = tmp_path / "ro_data"
    data.mkdir()
    data.chmod(0o500)
    try:
        result = runner.invoke(app, ["--data-dir", str(data), "doctor"])
    finally:
        data.chmod(0o700)
    assert result.exit_code == 1
    assert "[FAIL] data_dir" in result.stdout
    assert "1 failure(s)" in result.stdout


def test_doctor_warns_when_heavy_lock_module_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "robosearch.storage.heavy_lock", None)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    assert "[WARN] heavy_lock: heavy lock module not available" in result.stdout


def test_doctor_reports_invalid_providers_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad = tmp_path / "providers.yaml"
    bad.write_text("text_embed: nonsense\n", encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(bad))
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "[FAIL] providers" in result.stdout


# --------------------------------------------------------------------------- process level
def _console_script() -> str | None:
    return shutil.which("robosearch", path=str(Path(sys.executable).parent))


def test_console_script_help_exits_zero() -> None:
    script = _console_script()
    assert script is not None, (
        f"robosearch console script not found next to {sys.executable}: the package must be "
        "installed (editable) in this environment, e.g. `uv sync` (see pyproject [project.scripts])"
    )
    proc = subprocess.run(
        [script, "--help"], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    for command in COMMANDS:
        assert command in proc.stdout


def test_import_is_light() -> None:
    code = (
        "import sys, robosearch.cli\n"
        "heavy = [m for m in ('torch', 'transformers', 'mujoco', 'zarr', 'numpy')"
        " if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_lint_imports_green_with_cli_present() -> None:
    exe = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert exe is not None, f"lint-imports not found next to {sys.executable} (dev dependency)"
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [exe, "--no-cache"], capture_output=True, text=True, timeout=300, cwd=root, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "robosearch.cli" in (root / "pyproject.toml").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- status: read-only
def _chmod_tree(root: Path, writable: bool) -> None:
    for path in [root, *root.rglob("*")]:
        mode = path.stat().st_mode
        path.chmod(mode | 0o200 if writable else mode & ~0o222)


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores directory permissions"
)
def test_status_works_on_read_only_runs_dir() -> None:
    runs_dir = get_settings().runs_dir
    older = create_run(runs_dir, "pass1", {}, run_id="20250101T000000Z-aaaaaaaa")
    older.mark_done("ep-0")
    newer = create_run(runs_dir, "pass2", {}, run_id="20250102T000000Z-bbbbbbbb")
    (runs_dir / "broken-run").mkdir()
    before = sorted(str(p.relative_to(runs_dir)) for p in runs_dir.rglob("*"))
    _chmod_tree(runs_dir, writable=False)
    try:
        result = runner.invoke(app, ["status", "--json"])
        after = sorted(str(p.relative_to(runs_dir)) for p in runs_dir.rglob("*"))
    finally:
        _chmod_tree(runs_dir, writable=True)
    assert result.exit_code == 0, result.output
    by_id = {r["run_id"]: r for r in json.loads(result.stdout)["runs"]}
    assert by_id[older.run_id]["shards"]["done"] == 1
    assert by_id[newer.run_id]["stage"] == "pass2"
    assert "error" in by_id["broken-run"]
    assert "PermissionError" not in result.stdout
    assert after == before  # status created no files (lock files, temp files)


def test_status_run_with_corrupt_event_log_does_not_hide_others() -> None:
    runs_dir = get_settings().runs_dir
    good = create_run(runs_dir, "pass1", {}, run_id="20250101T000000Z-aaaaaaaa")
    bad = create_run(runs_dir, "pass1", {}, run_id="20250102T000000Z-bbbbbbbb")
    (runs_dir / bad.run_id / "events.jsonl").write_text(
        "this is not json\n" + '{"event": "claim"}\n', encoding="utf-8"
    )
    result = runner.invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    by_id = {r["run_id"]: r for r in json.loads(result.stdout)["runs"]}
    assert by_id[good.run_id]["stage"] == "pass1"
    assert "error" in by_id[bad.run_id]


# --------------------------------------------------------------------------- broken pipe
@pytest.mark.parametrize("argv", [["version"], ["status", "--json"], ["doctor"]])
def test_closed_stdout_pipe_is_silent_and_exits_zero(argv: list[str]) -> None:
    script = _console_script()
    assert script is not None, "robosearch console script missing (see test above)"
    proc = subprocess.Popen(
        [script, *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=dict(os.environ)
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    proc.stdout.close()  # the reader (`head -1`) went away before the first byte was written
    stderr = proc.stderr.read().decode()
    returncode = proc.wait(timeout=120)
    proc.stderr.close()
    assert stderr == ""
    assert returncode == 0


# --------------------------------------------------------------------------- settings errors
def test_bad_workers_env_with_data_dir_flag_blames_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "abc")
    result = runner.invoke(app, ["--data-dir", str(tmp_path / "d"), "status"])
    assert result.exit_code == 2
    assert "invalid environment variable ROBOSEARCH_WORKERS" in result.stderr
    assert "--data-dir" not in result.stderr
    assert "Traceback" not in result.output


def test_bad_env_without_global_options_is_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "maybe")
    result = runner.invoke(app, ["status"])
    assert result.exit_code == 2
    assert "ROBOSEARCH_ALLOW_API" in result.stderr


def test_validation_error_on_overridden_option_names_the_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import ValidationError

    def invalid_workers(**_kwargs: Any) -> Settings:
        try:
            Settings(workers=0)
        except ValidationError as exc:
            raise exc from None
        raise AssertionError("workers=0 must be invalid")

    monkeypatch.setattr(cli_module, "override_settings", invalid_workers)
    result = runner.invoke(app, ["--workers", "3", "version"])
    assert result.exit_code == 2
    assert "invalid value for --workers" in result.stderr


def test_non_validation_override_failure_is_exit_2(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(**_kwargs: Any) -> Settings:
        raise ValueError("refused for test")

    monkeypatch.setattr(cli_module, "override_settings", refuse)
    result = runner.invoke(app, ["--allow-api", "version"])
    assert result.exit_code == 2
    assert "refused for test" in result.stderr


# --------------------------------------------------------------------------- doctor thresholds
class _Usage(NamedTuple):
    total: int
    used: int
    free: int


def _fake_disk(free_gb: float) -> Any:
    gb = 1024**3

    def disk_usage(_path: object) -> _Usage:
        return _Usage(1000 * gb, 0, int(free_gb * gb))

    return disk_usage


@pytest.mark.parametrize(
    ("free_gb", "level", "code"),
    [(2.0, "FAIL", 1), (4.9, "FAIL", 1), (5.0, "WARN", 0), (49.0, "WARN", 0), (50.0, "PASS", 0)],
)
def test_doctor_disk_thresholds(
    monkeypatch: pytest.MonkeyPatch, free_gb: float, level: str, code: int
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", _fake_disk(free_gb))
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == code, result.output
    assert f"[{level}] disk:" in result.stdout


@pytest.mark.parametrize(("spent", "level"), [(4.99, "PASS"), (5.0, "WARN"), (7.5, "WARN")])
def test_doctor_ledger_spent_vs_budget(
    monkeypatch: pytest.MonkeyPatch, spent: float, level: str
) -> None:
    from robosearch.providers.api_guard import ApiGuard

    ledger = get_settings().api_ledger_path
    ledger.parent.mkdir(parents=True)
    ledger.write_text("", encoding="utf-8")

    def fake_spent(_self: ApiGuard, task: str | None = None) -> float:
        return spent

    monkeypatch.setattr(ApiGuard, "spent_usd", fake_spent)
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0, result.output
    line = next(ln for ln in result.stdout.splitlines() if ln.startswith(f"[{level}] api:"))
    assert f"ledger ${spent:.4f} of $5.00" in line


def test_doctor_heavy_lock_line_shows_machine_wide_path() -> None:
    lock_path = get_settings().heavy_lock_path
    result = runner.invoke(app, ["doctor"])
    line = next(ln for ln in result.stdout.splitlines() if "heavy_lock:" in ln)
    assert str(lock_path) in line


def test_doctor_heavy_lock_missing_module_still_shows_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "robosearch.storage.heavy_lock", None)
    result = runner.invoke(app, ["doctor"])
    line = next(ln for ln in result.stdout.splitlines() if "heavy_lock:" in ln)
    assert "not available" in line
    assert str(get_settings().heavy_lock_path) in line


# --------------------------------------------------------------------------- doctor timeouts
def test_with_timeout_returns_value_and_reraises() -> None:
    assert cli_module._with_timeout(lambda: 41 + 1, 5.0) == 42  # pyright: ignore[reportPrivateUsage]

    def boom() -> int:
        raise KeyError("inner")

    with pytest.raises(KeyError, match="inner"):
        cli_module._with_timeout(boom, 5.0)  # pyright: ignore[reportPrivateUsage]


def test_with_timeout_raises_on_slow_probe() -> None:
    with pytest.raises(TimeoutError, match=r"timed out after 0\.1s"):
        cli_module._with_timeout(lambda: time.sleep(2), 0.1)  # pyright: ignore[reportPrivateUsage]


_CHECK_NAMES = (
    "python",
    "platform",
    "mujoco_gl",
    "device",
    "libomp",
    "ffmpeg",
    "disk",
    "data_dir",
    "providers",
    "api",
    "heavy_lock",
)


def _stub_checks_except(monkeypatch: pytest.MonkeyPatch, keep: str) -> None:
    """Replace every doctor check but ``keep`` with an instant PASS: no slow background probe."""
    for name in _CHECK_NAMES:
        if name == keep:
            continue

        def instant(*_args: object, _name: str = name) -> object:
            return cli_module._Check(_name, "PASS", "stubbed")  # pyright: ignore[reportPrivateUsage]

        monkeypatch.setattr(cli_module, f"_check_{name}", instant)


@pytest.fixture
def drained_probe_threads() -> Iterator[None]:
    """Await every probe thread ``doctor`` abandoned, so none outlives its test."""
    yield
    for thread in list(cli_module._PROBE_THREADS):  # pyright: ignore[reportPrivateUsage]
        thread.join(timeout=10)
    assert not [t for t in cli_module._PROBE_THREADS if t.is_alive()]  # pyright: ignore[reportPrivateUsage]
    cli_module._PROBE_THREADS.clear()  # pyright: ignore[reportPrivateUsage]


def test_doctor_reports_hung_probe_as_warn_not_hang(
    monkeypatch: pytest.MonkeyPatch, drained_probe_threads: None
) -> None:
    release = threading.Event()

    def hang(_settings: Settings) -> object:
        release.wait(timeout=10)
        return cli_module._Check("disk", "PASS", "late")  # pyright: ignore[reportPrivateUsage]

    _stub_checks_except(monkeypatch, "disk")
    monkeypatch.setattr(cli_module, "_CHECK_TIMEOUT_SEC", 0.2)
    monkeypatch.setattr(cli_module, "_check_disk", hang)
    started = time.monotonic()
    try:
        result = runner.invoke(app, ["doctor"])
        elapsed = time.monotonic() - started
    finally:
        release.set()  # let the abandoned probe finish; the fixture joins it
    assert elapsed < 5
    assert result.exit_code == 0, result.output
    assert "[WARN] disk: timed out after 0.2s" in result.stdout


def test_doctor_device_probe_timeout_leaves_environment_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The device probe runs in a child process: a hung one is killed and cannot write our env."""
    script = "import os, time; time.sleep(30); os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'"
    monkeypatch.setattr(cli_module, "_DEVICE_PROBE_SCRIPT", script)
    monkeypatch.setattr(cli_module, "_DEVICE_PROBE_TIMEOUT_SEC", 0.5)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    before = dict(os.environ)
    _stub_checks_except(monkeypatch, "device")
    started = time.monotonic()
    result = runner.invoke(app, ["doctor"])
    assert time.monotonic() - started < 25  # killed at 0.5 s, not waited out
    assert result.exit_code == 0, result.output
    assert "[WARN] device: timed out after 0.5s" in result.stdout
    time.sleep(0.2)
    assert "PYTORCH_ENABLE_MPS_FALLBACK" not in os.environ
    assert {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"} == {
        k: v for k, v in before.items() if k != "PYTEST_CURRENT_TEST"
    }


def test_doctor_device_probe_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_module, "_DEVICE_PROBE_SCRIPT", "raise SystemExit('probe exploded')")
    _stub_checks_except(monkeypatch, "device")
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 1
    assert "[FAIL] device: probe failed: probe exploded" in result.stdout


def test_doctor_leaves_environment_unchanged() -> None:
    before = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    assert runner.invoke(app, ["doctor"]).exit_code == 0
    after = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    assert after == before


# --------------------------------------------------------------------------- RV-2 fixes (P2-16f1)
_SECRET_PATH = "/Users/someone/private/data/lake/episodes/x"
_PROVIDERS_YAML = """\
text_embed: {tier: mock, provider: mock, dims: 16}
video_embed: {tier: mock, provider: mock, dims: 8}
ts_embed: {tier: mock, provider: mock, dims: 8}
captioner: {tier: mock, provider: mock}
router_llm: {tier: mock, provider: mock}
judge: {tier: mock, provider: mock}
"""


def _error_lines(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if ln.startswith("error:")]


def _echoed(payload: object) -> str:
    import contextlib
    import io

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_module._echo_json(payload)  # pyright: ignore[reportPrivateUsage]
    return buf.getvalue()


def test_echo_json_scrubs_every_string_value_but_not_keys_or_layout() -> None:
    payload = {
        "nested": [{"msg": f"see {_SECRET_PATH}\n  and  more"}, 3, None, True, 1.5],
        "caption": "Franka lifts the box; 摩擦 0.3 and/or slip",
        "uri": "file:///Users/someone/lake/episodes/x",
        "secret": "token=abcd1234efgh5678ijkl",
    }
    body = json.loads(_echoed(payload))
    assert body["nested"][0]["msg"] == "see <path>\n  and  more"  # whitespace is kept
    assert body["nested"][1:] == [3, None, True, 1.5]
    assert body["caption"] == payload["caption"] and "摩擦" in _echoed(payload)
    assert body["uri"] == "<path>"
    assert body["secret"] == "token=<redacted>"
    long_text = "word " * 400  # reports are scrubbed, never truncated
    assert json.loads(_echoed({"t": long_text}))["t"] == long_text


def test_annotate_and_index_json_reports_are_scrubbed(monkeypatch: pytest.MonkeyPatch) -> None:
    from robosearch.pipeline.annotator import AnnotateReport
    from robosearch.pipeline.indexer import IndexReport

    annotate = AnnotateReport(
        run_id="r",
        annotation_config_sha256="ab" * 32,
        episodes_total=1,
        failed={"e9": f"OSError: cannot read {_SECRET_PATH} or file:///Users/x/lake/a.mp4"},
    )
    index = IndexReport(
        index_name="r",
        run_id="r",
        annotation_config_sha256="cd" * 32,
        vector_fields={},
        failed={"e1": f"OSError: {_SECRET_PATH}"},
        errors=[f"bad doc in {_SECRET_PATH}"],
    )

    def fake_annotate(*_a: object, **_k: object) -> AnnotateReport:
        return annotate

    def fake_index(*_a: object, **_k: object) -> IndexReport:
        return index

    monkeypatch.setattr("robosearch.pipeline.annotator.annotate_run", fake_annotate)
    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", fake_index)
    out = runner.invoke(app, ["annotate", "--run-id", "r", "--json"])
    assert out.exit_code == 1  # a failed episode still fails the command
    assert "/Users" not in out.stdout
    assert json.loads(out.stdout)["failed"]["e9"] == "OSError: cannot read <path> or <path>"
    out = runner.invoke(app, ["index", "--run-id", "r", "--json"])
    assert out.exit_code == 1 and "/Users" not in out.stdout
    body = json.loads(out.stdout)
    assert body["failed"] == {"e1": "OSError: <path>"} and body["errors"] == ["bad doc in <path>"]


@pytest.mark.parametrize(
    "text",
    [
        "cannot read '/Users/John Doe/My Repo/ship.yaml' (gone)",
        "cannot read /Users/John Doe/My Repo/ship.yaml (gone)",
        'in "/Users/John Doe/My Repo/ship.yaml" (gone)',
        "cannot read file:///Users/John Doe/My Repo/ship.yaml (gone)",
    ],
)
def test_cli_errors_and_json_never_keep_the_tail_of_a_path_with_spaces(text: str) -> None:
    for out in (
        cli_module._scrub(text),  # pyright: ignore[reportPrivateUsage]
        json.loads(_echoed({"t": text}))["t"],
    ):
        for leak in ("John", "Doe", "Repo", "ship.yaml", "/Users"):
            assert leak not in out, (leak, out)
        assert "<path>" in out and out.endswith("(gone)")


def test_cli_error_lines_keep_prose_and_service_urls() -> None:
    scrub = cli_module._scrub  # pyright: ignore[reportPrivateUsage]
    url = "cannot reach http://127.0.0.1:11434/api and/or retry 3/4"
    assert scrub(url) == url
    assert scrub("cannot create /data and/or exit") == "cannot create <path> and/or exit"


@pytest.mark.parametrize("name", ["../evil", "a/b", "..", ".", "", "x y", "/abs/path", "a\\b"])
@pytest.mark.parametrize("command", ["index", "search", "serve"])
def test_an_invalid_index_name_is_a_usage_error_for_every_command(
    monkeypatch: pytest.MonkeyPatch, command: str, name: str
) -> None:
    importlib.import_module("robosearch.api.app")  # BEFORE patching: app.py binds the name

    called: list[str] = []

    def fake_index_run(*_a: object, **_k: object) -> None:
        called.append("index")

    def fake_build(*_a: object, **_k: object) -> None:
        called.append("build")

    monkeypatch.setattr("robosearch.pipeline.indexer.index_run", fake_index_run)
    monkeypatch.setattr("robosearch.api.state.build_default_services", fake_build)
    argv = {
        "index": ["index", "--run-id", "r", "--index-name", name],
        "search": ["search", "franka", "--index-name", name],
        "serve": ["serve", "--check", "--index-name", name],
    }[command]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert "invalid index name" in result.stderr and "Traceback" not in result.output
    assert called == []  # nothing was opened or built


def _mock_index_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    from robosearch.settings import clear_settings_cache

    providers = tmp_path / "providers.yaml"
    providers.write_text(_PROVIDERS_YAML, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers))
    clear_settings_cache()
    return get_settings()


def _build_index(settings: Settings, **manifest_update: Any) -> None:
    from robosearch.index.local_backend import LocalIndexBackendFactory
    from robosearch.schemas import uri_from_local_path
    from tests.integration.contract_support import (
        base_manifest,
        make_doc,
        replace_vector_field,
    )

    manifest = base_manifest()
    for vf in manifest.vector_fields:
        manifest = replace_vector_field(manifest, vf.field, model="mock", revision="mock")
    manifest = manifest.model_copy(update=manifest_update)
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(settings.index_dir / "default"), manifest, create=True
    )
    assert backend.feed([make_doc(i, episode=i) for i in range(3)]).n_failed == 0
    backend.close()


def test_search_and_serve_refuse_an_index_written_by_other_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _mock_index_settings(tmp_path, monkeypatch)
    _build_index(settings, feature_spec_hash="2" * 64)
    result = runner.invoke(app, ["search", "franka"])
    assert result.exit_code == 1
    [line] = _error_lines(result.stderr)
    assert "feature_spec_hash" in line and line.count("--rebuild") == 1  # hint is not doubled
    assert str(settings.data_dir) not in result.output
    serve = runner.invoke(app, ["serve", "--check"])
    assert serve.exit_code == 1 and "manifest_mismatch" in serve.stdout
    assert str(settings.data_dir) not in serve.output


def test_search_refuses_changed_embedding_options_and_accepts_an_absent_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.pipeline._embed.integrity import embedding_options_digest
    from robosearch.pipeline._index.sidecar import write_sidecar

    settings = _mock_index_settings(tmp_path, monkeypatch)
    _build_index(settings)
    index_path = settings.index_dir / "default"
    absent = runner.invoke(app, ["search", "franka"])  # no sidecar: accepted (warned in the log)
    assert absent.exit_code == 0, absent.output
    write_sidecar(index_path, embedding_options_digest(settings.load_providers()))
    assert runner.invoke(app, ["search", "franka"]).exit_code == 0
    write_sidecar(index_path, "0" * 64)
    result = runner.invoke(app, ["search", "franka"])
    assert result.exit_code == 1
    [line] = _error_lines(result.stderr)
    assert "embedding" in line and line.count("--rebuild") == 1
