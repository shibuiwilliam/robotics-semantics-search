"""Tests for the Phase 1 CLI commands (PLAN.md P1-13): ``pass1``, ``pass2``, ``corpus``.

Hermetic and fast: the sim modules are replaced by fakes (monkeypatched at the module the CLI
imports from lazily), so nothing simulates, renders or spawns. The real end-to-end smoke is run
by hand under the heavy lock (see the task report).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch import __version__
from robosearch.cli import app
from robosearch.settings import Settings, get_settings
from robosearch.sim._pass1.config import Pass1Config
from robosearch.sim.corpus import CorpusReport
from robosearch.sim.pass1_physics import Pass1Progress, Pass1Summary
from robosearch.sim.pass2_render import Pass2Config, Pass2Summary
from robosearch.storage.heavy_lock import HolderInfo
from robosearch.storage.run_manifest import ConfigMismatchError, create_run

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

_VOLATILE_ENV = ("PYTEST_CURRENT_TEST",)


def _environ_snapshot() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if k not in _VOLATILE_ENV}


@pytest.fixture(autouse=True)
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    """The CLI's global options export ``ROBOSEARCH_*`` variables: restore them after each test."""
    before = _environ_snapshot()
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k not in _VOLATILE_ENV]:
            del os.environ[key]
        os.environ.update(before)


@pytest.fixture(scope="module", autouse=True)
def _environ_unchanged_after_module() -> Iterator[None]:
    baseline = _environ_snapshot()
    yield
    assert _environ_snapshot() == baseline


runner = CliRunner()

DR_SPEC = "configs/sim/dr/default.yaml"  # repo-root relative: resolved by Pass1Config


# --------------------------------------------------------------------------- fakes
def _pass1_summary(**overrides: Any) -> Pass1Summary:
    fields: dict[str, Any] = {
        "run_id": "r1",
        "n_episodes": 4,
        "shards_total": 2,
        "shards_done": 2,
        "failed_shards": [],
        "skipped_shards": [],
        "episodes_done": 4,
        "episodes_run": 4,
        "episodes_recovered": 0,
        "failures_by_mode": {"none": 3, "slip": 1},
        "bytes_written": 3 * 1024 * 1024,
        "wall_sec": 8.0,
        "sec_per_episode": 2.0,
        "episodes_per_hour": 1800.0,
        "workers": 2,
    }
    fields.update(overrides)
    return Pass1Summary(**fields)


@dataclass
class Pass1Calls:
    configs: list[Pass1Config] = field(default_factory=lambda: [])
    run_ids: list[str | None] = field(default_factory=lambda: [])
    settings: list[Settings | None] = field(default_factory=lambda: [])
    summary: Pass1Summary | None = None
    raises: BaseException | None = None
    progress_events: list[Pass1Progress] = field(default_factory=lambda: [])
    side_effect: Callable[[Settings, str | None], None] | None = None


@pytest.fixture
def fake_pass1(monkeypatch: pytest.MonkeyPatch) -> Pass1Calls:
    calls = Pass1Calls()

    def run_pass1(
        config: Pass1Config,
        *,
        run_id: str | None = None,
        settings: Settings | None = None,
        progress: Callable[[Pass1Progress], None] | None = None,
        **_kwargs: object,
    ) -> Pass1Summary:
        calls.configs.append(config)
        calls.run_ids.append(run_id)
        calls.settings.append(settings)
        assert settings is not None
        if calls.side_effect is not None:
            calls.side_effect(settings, run_id)
        for event in calls.progress_events:
            assert progress is not None
            progress(event)
        if calls.raises is not None:
            raise calls.raises
        return calls.summary or _pass1_summary(run_id=run_id or "r1")

    monkeypatch.setattr("robosearch.sim.pass1_physics.run_pass1", run_pass1)
    return calls


def _pass2_summary(**overrides: Any) -> Pass2Summary:
    fields: dict[str, Any] = {
        "run_id": "p1",
        "selected": 2,
        "rendered": ("e1", "e2"),
        "skipped_rendered": 1,
        "skipped_diverged": 0,
        "skipped_missing": 0,
        "skipped_not_claimable": 0,
        "failed": {},
        "unprocessed": (),
        "shard_reports": (),
        "workers": 2,
        "n_shards": 2,
        "frames": 120,
        "wall_sec": 4.0,
        "mp4_bytes": 1000,
        "depth_bytes": 2000,
        "seg_bytes": 3000,
        "max_ts_error_sec": 0.0005,
    }
    fields.update(overrides)
    return Pass2Summary(**fields)


@dataclass
class Pass2Calls:
    configs: list[Pass2Config] = field(default_factory=lambda: [])
    kwargs: list[dict[str, Any]] = field(default_factory=lambda: [])
    summary: Pass2Summary | None = None
    raises: BaseException | None = None


@pytest.fixture
def fake_pass2(monkeypatch: pytest.MonkeyPatch) -> Pass2Calls:
    calls = Pass2Calls()

    def run_pass2(config: Pass2Config, **kwargs: Any) -> Pass2Summary:
        calls.configs.append(config)
        calls.kwargs.append(kwargs)
        if calls.raises is not None:
            raise calls.raises
        return calls.summary or _pass2_summary(run_id=kwargs["run_id"])

    monkeypatch.setattr("robosearch.sim.pass2_render.run_pass2", run_pass2)
    return calls


def _write_pass1_config(tmp_path: Path, name: str = "mycfg.yaml", **fields: object) -> Path:
    body = {"dr_spec": DR_SPEC, "n_episodes": 4, "run_seed": 1, **fields}
    path = tmp_path / name
    path.write_text("".join(f"{k}: {v}\n" for k, v in body.items()), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- help
def test_help_lists_phase1_commands() -> None:
    out = runner.invoke(app, ["--help"]).stdout
    for command in ("pass1", "pass2", "corpus", "annotate", "index", "train"):
        assert command in out


def test_corpus_help_lists_subcommands() -> None:
    result = runner.invoke(app, ["corpus", "--help"])
    assert result.exit_code == 0
    assert "build" in result.stdout
    assert "fingerprint" in result.stdout


def test_pass2_help_documents_options() -> None:
    out = runner.invoke(app, ["pass2", "--help"]).stdout
    for option in ("--run-id", "--max-render", "--episodes", "--config"):
        assert option in out


@pytest.mark.parametrize(
    "argv",
    [
        ["pass1", "--episodes", "0"],
        ["pass1", "--seed", "-1"],
        ["pass2", "--max-render", "0"],
        ["corpus", "build"],
        ["corpus", "fingerprint"],
        ["corpus", "nonsense"],
    ],
)
def test_phase1_usage_errors_exit_2(argv: list[str]) -> None:
    assert runner.invoke(app, argv).exit_code == 2


# --------------------------------------------------------------------------- pass1
def test_pass1_overrides_and_settings_reach_run_pass1(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg_path = _write_pass1_config(tmp_path)
    data = tmp_path / "datadir"
    result = runner.invoke(
        app,
        [
            "--data-dir", str(data), "--workers", "3",
            "pass1", "--config", str(cfg_path), "--episodes", "7", "--seed", "9",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    [cfg] = fake_pass1.configs
    assert (cfg.n_episodes, cfg.run_seed) == (7, 9)
    assert fake_pass1.run_ids == ["mycfg-s9-n7"]  # deterministic: repeating the command resumes
    [settings] = fake_pass1.settings
    assert settings is not None
    assert settings.data_dir == data.resolve()
    assert settings.workers == 3


def test_pass1_without_overrides_keeps_the_configs_values(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg_path = _write_pass1_config(tmp_path, n_episodes=6, run_seed=5)
    assert runner.invoke(app, ["pass1", "--config", str(cfg_path)]).exit_code == 0
    [cfg] = fake_pass1.configs
    assert (cfg.n_episodes, cfg.run_seed) == (6, 5)
    assert fake_pass1.run_ids == ["mycfg-s5-n6"]


def test_pass1_explicit_and_latest_run_id_are_passed_through(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    cfg_path = _write_pass1_config(tmp_path)
    for rid in ("clismoke", "latest"):
        result = runner.invoke(app, ["pass1", "--config", str(cfg_path), "--run-id", rid])
        assert result.exit_code == 0, result.output
    assert fake_pass1.run_ids == ["clismoke", "latest"]


def test_documented_config_path_finds_the_pass1_config(fake_pass1: Pass1Calls) -> None:
    """CLAUDE.md 9.3 spells ``configs/sim/franka_pick.yaml``; the file lives in ``pass1/``."""
    argv = ["pass1", "--config", "configs/sim/franka_pick.yaml", "--episodes", "3", "--seed", "42"]
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    [cfg] = fake_pass1.configs
    assert cfg.robot_models == ("franka_panda",)
    assert cfg.n_episodes == 3


def test_pass1_default_config_is_found(fake_pass1: Pass1Calls) -> None:
    assert runner.invoke(app, ["pass1", "--episodes", "2"]).exit_code == 0
    assert fake_pass1.configs[0].n_episodes == 2


def test_pass1_missing_config_is_one_scrubbed_line(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    result = runner.invoke(app, ["pass1", "--config", str(tmp_path / "nope.yaml")])
    assert result.exit_code == 1
    assert result.stderr.strip() == "error: FileNotFoundError: config file not found: nope.yaml"
    assert fake_pass1.configs == []


def test_pass1_invalid_config_exits_1(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    path = _write_pass1_config(tmp_path, bogus_field=1)
    result = runner.invoke(app, ["pass1", "--config", str(path)])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: ValidationError")
    assert len(result.stderr.strip().splitlines()) == 1


def test_pass1_prints_summary_on_stdout_and_progress_on_stderr(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.progress_events = [
        Pass1Progress(
            shards_total=2,
            shards_done=i,
            shards_failed=0,
            episodes_done=2 * i,
            last_shard_id=f"s{i}",
        )
        for i in (1, 2)
    ]
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "pass1 run_id=mycfg-s1-n4" in result.stdout
    assert "episodes: 4/4 done" in result.stdout
    assert "failure modes: none=3 slip=1" in result.stdout
    assert "2.00 s/episode" in result.stdout
    assert "1800 episodes/hour" in result.stdout
    assert "telemetry: 3.0 MB (3145728 B)" in result.stdout
    assert "pass1: 2/2 shards (0 failed), 4 episodes simulated" in result.stderr
    assert "error" not in result.stderr


def test_pass1_resumed_run_with_no_work_prints_summary(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.summary = _pass1_summary(
        episodes_run=0, sec_per_episode=None, episodes_per_hour=None, wall_sec=0.2
    )
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "nothing simulated in this call" in result.stdout


def test_pass1_partial_failure_is_nonzero_and_names_the_shards(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.summary = _pass1_summary(
        failed_shards=["shard-0001"], skipped_shards=["shard-0002"], shards_done=1, episodes_done=2
    )
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 1
    assert "episodes: 2/4 done" in result.stdout  # the summary is still printed
    [line] = [ln for ln in result.stderr.splitlines() if ln.startswith("error:")]
    assert "shard-0001" in line
    assert "shard-0002" in line
    assert "completed shards are saved" in line
    assert "--run-id r1" in line or "--run-id mycfg" in line


def test_pass1_failure_message_is_scrubbed(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    secret = "sk-ABCDEF1234567890"
    fake_pass1.raises = RuntimeError(
        f"worker crashed at /Users/someone/secret/data/ep.zarr with api_key={secret} "
        "and Bearer tok123456\nsecond line"
    )
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 1
    assert len(result.stderr.strip().splitlines()) == 1
    assert "/Users" not in result.stderr
    assert secret not in result.stderr
    assert "tok123456" not in result.stderr
    assert "<path>" in result.stderr


def test_pass1_config_mismatch_suggests_a_new_run_id(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    fake_pass1.raises = ConfigMismatchError(f"config differs from {tmp_path}/runs/x/manifest.json")
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 1
    assert "different configuration" in result.stderr
    assert "another --run-id" in result.stderr
    assert str(tmp_path) not in result.stderr


def test_pass1_broken_pipe_is_silent_exit_zero(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    fake_pass1.raises = BrokenPipeError()
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 0
    assert "error" not in result.stderr


def test_pass1_points_latest_at_its_run_even_when_resuming_an_older_one(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    runs_dir = get_settings().runs_dir
    create_run(runs_dir, "pass1", {"a": 1}, run_id="older")
    create_run(runs_dir, "pass1", {"b": 1}, run_id="newer")
    assert (runs_dir / "LATEST").read_text(encoding="utf-8").strip() == "newer"
    cfg = str(_write_pass1_config(tmp_path))
    result = runner.invoke(app, ["pass1", "--config", cfg, "--run-id", "older"])
    assert result.exit_code == 0, result.output
    assert (runs_dir / "LATEST").read_text(encoding="utf-8").strip() == "older"
    assert not list(runs_dir.glob(".LATEST*"))  # no temp file left behind


def test_pass1_creates_latest_when_none_exists(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    def make_run(settings: Settings, run_id: str | None) -> None:
        create_run(settings.runs_dir, "pass1", {}, run_id=run_id)

    fake_pass1.side_effect = make_run
    cfg = str(_write_pass1_config(tmp_path))
    assert runner.invoke(app, ["pass1", "--config", cfg]).exit_code == 0
    assert (get_settings().runs_dir / "LATEST").read_text(encoding="utf-8").strip() == (
        "mycfg-s1-n4"
    )


# --------------------------------------------------------------------------- heavy-lock advice
def test_big_pass1_prints_the_heavy_lock_hint(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    cfg = str(_write_pass1_config(tmp_path))
    big = runner.invoke(app, ["pass1", "--config", cfg, "--episodes", "21"])
    assert big.exit_code == 0, big.output
    assert "heavy job: run it as  uv run python scripts/heavy_lock.py -- robosearch pass1" in (
        big.stderr
    )
    assert "heavy job" not in big.stdout
    small = runner.invoke(app, ["pass1", "--config", cfg, "--episodes", "20"])
    assert small.exit_code == 0
    assert "heavy job" not in small.stderr


def _holder(pid: int, hostname: str = "other-host") -> HolderInfo:
    return HolderInfo(
        pid=pid,
        hostname=hostname,
        command="uv run robosearch pass1",
        started_at=datetime(2026, 11, 28, tzinfo=UTC),
    )


def _describe_returning(info: HolderInfo) -> Callable[[Path | None], HolderInfo]:
    def describe_holder(_path: Path | None = None) -> HolderInfo:
        return info

    return describe_holder


def test_lock_held_by_another_process_warns_but_does_not_block(
    fake_pass1: Pass1Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "robosearch.storage.heavy_lock.describe_holder", _describe_returning(_holder(1))
    )
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert "warning: heavy lock is held by 1" in result.stderr
    assert fake_pass1.configs  # it still ran


def test_lock_held_by_our_own_wrapper_is_silent(
    fake_pass1: Pass1Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = _holder(os.getpid(), hostname="this-host")
    monkeypatch.setattr("robosearch.storage.heavy_lock.describe_holder", _describe_returning(mine))
    cfg = str(_write_pass1_config(tmp_path))
    result = runner.invoke(app, ["pass1", "--config", cfg, "--episodes", "50"])
    assert result.exit_code == 0, result.output
    assert "heavy" not in result.stderr


def test_lock_probe_failure_never_fails_the_job(
    fake_pass1: Pass1Calls, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_p: object = None) -> HolderInfo:
        raise OSError("stale mount")

    monkeypatch.setattr("robosearch.storage.heavy_lock.describe_holder", boom)
    result = runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))])
    assert result.exit_code == 0, result.output
    assert fake_pass1.configs


# --------------------------------------------------------------------------- pass2
def _make_pass1_run(run_id: str = "p1") -> Path:
    runs_dir = get_settings().runs_dir
    create_run(runs_dir, "pass1", {"k": run_id}, run_id=run_id)
    return runs_dir


def test_pass2_max_render_overrides_the_fractional_budget(fake_pass2: Pass2Calls) -> None:
    _make_pass1_run()
    result = runner.invoke(app, ["pass2", "--run-id", "p1", "--max-render", "20"])
    assert result.exit_code == 0, result.output
    [cfg] = fake_pass2.configs
    assert cfg.selection.render_count == 20
    assert cfg.selection.render_fraction is None
    assert cfg.render.fps == 30.0  # the rest of the config is untouched
    [kwargs] = fake_pass2.kwargs
    assert kwargs["max_render"] == 20
    assert kwargs["run_id"] == "p1"
    assert kwargs["episode_ids"] is None


def test_pass2_without_max_render_keeps_the_configs_budget(fake_pass2: Pass2Calls) -> None:
    _make_pass1_run()
    assert runner.invoke(app, ["pass2", "--run-id", "p1"]).exit_code == 0
    [cfg] = fake_pass2.configs
    assert cfg.selection.render_fraction == pytest.approx(0.10)
    assert cfg.selection.render_count is None
    assert fake_pass2.kwargs[0]["max_render"] is None


def test_pass2_custom_config_and_explicit_episode_ids(
    fake_pass2: Pass2Calls, tmp_path: Path
) -> None:
    _make_pass1_run()
    cfg_path = tmp_path / "p2.yaml"
    cfg_path.write_text(
        "selection:\n  render_fraction: 0.5\nrender:\n  fps: 15.0\n", encoding="utf-8"
    )
    result = runner.invoke(
        app,
        [
            "pass2",
            "--run-id",
            "p1",
            "--config",
            str(cfg_path),
            "--episodes",
            "e1",
            "--episodes",
            "e2",
        ],
    )
    assert result.exit_code == 0, result.output
    [cfg] = fake_pass2.configs
    assert cfg.selection.render_fraction == 0.5
    assert cfg.render.fps == 15.0
    assert fake_pass2.kwargs[0]["episode_ids"] == ["e1", "e2"]


def test_pass2_latest_resolves_the_run_pass1_just_wrote(
    fake_pass1: Pass1Calls, fake_pass2: Pass2Calls, tmp_path: Path
) -> None:
    def make_run(settings: Settings, run_id: str | None) -> None:
        create_run(settings.runs_dir, "pass1", {}, run_id=run_id)

    fake_pass1.side_effect = make_run
    cfg = str(_write_pass1_config(tmp_path))
    assert runner.invoke(app, ["pass1", "--config", cfg, "--run-id", "clismoke"]).exit_code == 0
    result = runner.invoke(app, ["pass2", "--run-id", "latest", "--max-render", "2"])
    assert result.exit_code == 0, result.output
    assert fake_pass2.kwargs[-1]["run_id"] == "clismoke"


def test_pass2_latest_skips_the_pass2_manifest_that_became_latest(
    fake_pass2: Pass2Calls,
) -> None:
    """``run_pass2`` creates ``pass2-<id>`` and so repoints LATEST: a second ``pass2 --run-id
    latest`` must still render the Pass 1 run, not look for episodes of the Pass 2 run."""
    runs_dir = _make_pass1_run("p1")
    create_run(runs_dir, "pass2", {"fps": 30.0}, run_id="pass2-p1")
    assert (runs_dir / "LATEST").read_text(encoding="utf-8").strip() == "pass2-p1"
    assert runner.invoke(app, ["pass2", "--run-id", "latest"]).exit_code == 0
    assert fake_pass2.kwargs[-1]["run_id"] == "p1"


def test_pass2_unknown_run_is_a_scrubbed_exit_1(fake_pass2: Pass2Calls) -> None:
    result = runner.invoke(app, ["pass2", "--run-id", "nonexistent"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: FileNotFoundError")
    assert str(get_settings().runs_dir) not in result.stderr
    assert fake_pass2.configs == []


def test_pass2_without_any_run_is_a_clear_exit_1(fake_pass2: Pass2Calls) -> None:
    result = runner.invoke(app, ["pass2", "--run-id", "latest"])
    assert result.exit_code == 1
    assert "no LATEST run recorded" in result.stderr


def test_pass2_prints_summary(fake_pass2: Pass2Calls) -> None:
    _make_pass1_run()
    result = runner.invoke(app, ["pass2", "--run-id", "p1", "--max-render", "2"])
    assert result.exit_code == 0, result.output
    assert "pass2 run_id=p1" in result.stdout
    assert "rendered: 2 of 2 selected" in result.stdout
    assert "already rendered 1" in result.stdout
    assert "failed 0" in result.stdout
    assert "frames: 120 (30.0 fps" in result.stdout
    assert "bytes: 5.9 KB (mp4 1000, depth 2000, seg 3000)" in result.stdout


def test_pass2_failed_episodes_exit_1_with_scrubbed_ids_and_reasons(
    fake_pass2: Pass2Calls,
) -> None:
    _make_pass1_run()
    fake_pass2.summary = _pass2_summary(
        failed={"ep-bad": "RuntimeError at /Users/me/data/x.zarr"}, unprocessed=("ep-late",)
    )
    result = runner.invoke(app, ["pass2", "--run-id", "p1"])
    assert result.exit_code == 1
    assert "rendered: 2 of 2" in result.stdout
    [line] = [ln for ln in result.stderr.splitlines() if ln.startswith("error:")]
    assert "ep-bad" in line
    assert "ep-late" in line
    assert "/Users" not in result.stderr


def test_pass2_exception_is_scrubbed_exit_1(fake_pass2: Pass2Calls) -> None:
    _make_pass1_run()
    fake_pass2.raises = RuntimeError("GL failed, token=abc123 at /private/var/x")
    result = runner.invoke(app, ["pass2", "--run-id", "p1"])
    assert result.exit_code == 1
    assert "abc123" not in result.stderr
    assert "/private" not in result.stderr


def test_pass2_heavy_hint_depends_on_size(fake_pass2: Pass2Calls) -> None:
    _make_pass1_run()
    small = runner.invoke(app, ["pass2", "--run-id", "p1", "--max-render", "2"])
    assert "heavy job" not in small.stderr
    big = runner.invoke(app, ["pass2", "--run-id", "p1", "--max-render", "50"])
    assert "scripts/heavy_lock.py -- robosearch pass2" in big.stderr
    unknown = runner.invoke(app, ["pass2", "--run-id", "p1"])  # budget unknown until selection
    assert "scripts/heavy_lock.py -- robosearch pass2" in unknown.stderr


# --------------------------------------------------------------------------- corpus
@dataclass
class CorpusCalls:
    built: list[tuple[str, Settings | None]] = field(default_factory=lambda: [])
    balance_ok: bool = True


def _report(name: str, *, balance_ok: bool) -> CorpusReport:
    return CorpusReport(
        name=name,
        n_episodes=20,
        n_rendered=2,
        n_success=17,
        success_rate=0.85,
        failure_modes={"none": 17, "slip": 3},
        balance_ok=balance_ok,
        pass1_wall_sec=12.34567,
        pass2_wall_sec=3.0,
        telemetry_bytes=5 * 1024 * 1024,
        video_bytes=1000,
        depth_bytes=2000,
        seg_bytes=3000,
        total_bytes=6 * 1024 * 1024,
        telemetry_bytes_per_episode=262144.0,
        video_bytes_per_rendered_episode=500.0,
        depth_bytes_per_rendered_episode=1000.0,
        seg_bytes_per_rendered_episode=1500.0,
        total_bytes_per_episode=314572.8,
        fingerprint="ab" * 32,
        config_sha256="cd" * 32,
    )


@pytest.fixture
def fake_corpus(monkeypatch: pytest.MonkeyPatch) -> CorpusCalls:
    """Fake only the heavy functions; ``load_corpus_config`` stays real (bench-tiny/small YAML)."""
    calls = CorpusCalls()

    def build_corpus(
        name_or_path: str,
        *,
        settings: Settings | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> CorpusReport:
        calls.built.append((name_or_path, settings))
        assert progress is not None
        progress("pass1 ...")
        return _report(name_or_path, balance_ok=calls.balance_ok)

    def corpus_fingerprint(name: str, settings: Settings | None = None) -> str:
        return f"fp-{name}"

    monkeypatch.setattr("robosearch.sim.corpus.build_corpus", build_corpus)
    monkeypatch.setattr("robosearch.sim.corpus.corpus_fingerprint", corpus_fingerprint)
    return calls


def test_corpus_build_prints_the_report_table(fake_corpus: CorpusCalls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-tiny"])
    assert result.exit_code == 0, result.output
    assert fake_corpus.built[0][0] == "bench-tiny"
    assert fake_corpus.built[0][1] is not None
    out = result.stdout
    assert "name" in out
    assert "bench-tiny" in out
    assert re.search(r"failure_modes\s+none=17 slip=3", out)
    assert "success_rate" in out
    assert "0.85" in out
    assert "12.35" in out
    assert re.search(r"telemetry_bytes\s+5\.0 MB \(5242880 B\)", out)
    assert "pass1_wall_sec" in out
    assert "balance_ok" in out
    assert "True" in out
    assert "pass1 ..." in result.stderr  # the progress callback goes to stderr
    assert "warning" not in result.stderr
    assert "heavy job" not in result.stderr


def test_corpus_build_unbalanced_warns_but_exits_zero(fake_corpus: CorpusCalls) -> None:
    fake_corpus.balance_ok = False
    result = runner.invoke(app, ["corpus", "build", "bench-tiny"])
    assert result.exit_code == 0, result.output
    assert "balance_ok" in result.stdout
    assert "False" in result.stdout
    assert "warning: corpus is not balanced" in result.stderr


def test_corpus_build_big_corpus_prints_the_heavy_hint(fake_corpus: CorpusCalls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-small"])  # 200 episodes
    assert result.exit_code == 0, result.output
    assert "scripts/heavy_lock.py -- robosearch corpus build" in result.stderr


def test_corpus_build_failure_is_scrubbed_exit_1(
    fake_corpus: CorpusCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_a: object, **_k: object) -> None:
        raise ValueError("Pass 1 incomplete at /Users/me/data/runs/x")

    monkeypatch.setattr("robosearch.sim.corpus.build_corpus", fail)
    result = runner.invoke(app, ["corpus", "build", "bench-tiny"])
    assert result.exit_code == 1
    assert "/Users" not in result.stderr
    assert result.stderr.startswith("error: ValueError")


def test_corpus_build_unknown_name_is_exit_1(fake_corpus: CorpusCalls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-does-not-exist"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error:")
    assert len(result.stderr.strip().splitlines()) == 1
    assert fake_corpus.built == []


def test_corpus_fingerprint(fake_corpus: CorpusCalls) -> None:
    result = runner.invoke(app, ["corpus", "fingerprint", "bench-tiny"])
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "fp-bench-tiny"


# --------------------------------------------------------------------------- misc
def test_global_options_still_apply_before_phase1_commands(
    fake_pass1: Pass1Calls, tmp_path: Path
) -> None:
    result = runner.invoke(
        app, ["--allow-api", "pass1", "--config", str(_write_pass1_config(tmp_path))]
    )
    assert result.exit_code == 0, result.output
    assert fake_pass1.settings[0] is not None
    assert fake_pass1.settings[0].allow_api is True


def test_status_and_version_unaffected() -> None:
    assert runner.invoke(app, ["version"]).stdout.strip() == __version__
    assert "No runs yet" in runner.invoke(app, ["status"]).stdout


def test_phase1_commands_leave_the_environment_untouched(
    fake_pass1: Pass1Calls, fake_pass2: Pass2Calls, tmp_path: Path
) -> None:
    _make_pass1_run()
    before = _environ_snapshot()
    assert (
        runner.invoke(app, ["pass1", "--config", str(_write_pass1_config(tmp_path))]).exit_code == 0
    )
    assert runner.invoke(app, ["pass2", "--run-id", "p1", "--max-render", "2"]).exit_code == 0
    assert _environ_snapshot() == before


def test_python_dash_m_entry_point_has_no_import_side_effects() -> None:
    """Spawned workers re-import ``__main__``: running the module must not start the app."""
    code = (
        "import runpy, sys\n"
        "sys.argv = ['robosearch', 'version']\n"
        "try:\n"
        "    runpy.run_module('robosearch.cli', run_name='__main__')\n"
        "except SystemExit as e:\n"
        "    sys.exit(e.code)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == __version__
    imp = subprocess.run(
        [sys.executable, "-c", "import robosearch.cli"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert imp.returncode == 0
    assert imp.stdout == ""


# --------------------------------------------------------------------- RV-1 A-2: run id first
@pytest.mark.parametrize(
    "bad", ["../../d3/runs/killw", "/abs/run", "..", ".hidden", "a/b", "a..b", " ", "x" * 65]
)
def test_pass1_rejects_unsafe_run_ids_as_usage_errors(
    fake_pass1: Pass1Calls, tmp_path: Path, bad: str
) -> None:
    cfg = str(_write_pass1_config(tmp_path))
    result = runner.invoke(app, ["pass1", "--config", cfg, "--run-id", bad])
    assert result.exit_code == 2, result.output
    assert "invalid run id" in result.stderr
    assert fake_pass1.run_ids == [] and fake_pass1.configs == []


@pytest.mark.parametrize("bad", ["../../d3/runs/killw", "/abs/run", "..", ".hidden", "a/b"])
def test_pass2_rejects_unsafe_run_ids_before_touching_runs(
    fake_pass2: Pass2Calls, bad: str
) -> None:
    result = runner.invoke(app, ["pass2", "--run-id", bad])
    assert result.exit_code == 2, result.output
    assert "invalid run id" in result.stderr
    assert fake_pass2.configs == []


def test_pass1_default_run_id_is_always_valid(fake_pass1: Pass1Calls, tmp_path: Path) -> None:
    """A long or odd config file name must not produce an id the validator rejects."""
    from robosearch.sim.episode_ids import check_run_id

    long_cfg = _write_pass1_config(tmp_path, name="_" + "very-long-name_" * 8 + ".yaml")
    assert runner.invoke(app, ["pass1", "--config", str(long_cfg)]).exit_code == 0
    [rid] = fake_pass1.run_ids
    assert rid is not None and check_run_id(rid) == rid


# ------------------------------------------------------------------ RV-1 L9 / B-9: the scrubber
def test_scrub_redacts_bare_openai_style_keys() -> None:
    from robosearch.cli import _scrub  # pyright: ignore[reportPrivateUsage]

    for key in ("sk-ABCDEF1234567890", "sk-proj-abc_DEF-1234567890xyz"):
        out = _scrub(f"upstream rejected {key} (401)")
        assert key not in out and "<redacted>" in out and "upstream rejected" in out
    assert _scrub("sk-short") == "sk-short"  # fewer than 8 characters after the prefix


def test_scrub_does_not_mangle_ordinary_prose() -> None:
    from robosearch.cli import _scrub  # pyright: ignore[reportPrivateUsage]

    for text in (
        "passwd: top level must be a mapping, got list",
        "monkey: 3 turkeys",
        "smoke.yaml: top level must be a mapping, got NoneType",
        "unknown key: foo",
        "keyboard: interrupted",
    ):
        assert _scrub(text) == text, text


def test_scrub_still_redacts_assignments_and_header_forms() -> None:
    from robosearch.cli import _scrub  # pyright: ignore[reportPrivateUsage]

    for text, secret in (
        ("api_key=abc123 failed", "abc123"),
        ("OPENAI_API_KEY=hunter2", "hunter2"),
        ("password: hunter2 rejected", "hunter2"),
        ('{"token": "abcdef"}', "abcdef"),
        ("access_token: ya29.A0ARrdaM-xyz", "ya29.A0ARrdaM-xyz"),
        ("apiKey: AbC123xyz", "AbC123xyz"),
        ("Authorization: Bearer abc.def.ghi", "abc.def.ghi"),
    ):
        out = _scrub(text)
        assert secret not in out and "redacted" in out, (text, out)


def test_default_pass1_run_id_survives_dots_in_the_config_stem() -> None:
    from robosearch import cli
    from robosearch.sim.episode_ids import check_run_id

    make_run_id = cli._default_pass1_run_id  # pyright: ignore[reportPrivateUsage]

    for name in ("a..b.yaml", "..x.yaml", "weird name!.yaml", "...yaml"):
        check_run_id(make_run_id(Path(name), 5, 1))
