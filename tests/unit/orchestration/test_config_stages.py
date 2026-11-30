"""Orchestration config, the stage argv builder and the subprocess runner (ADR-0017). Pure: no
Dagster."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from robosearch.orchestration import stages
from robosearch.orchestration.config import (
    DEFAULT_CONFIG_PATH,
    OrchestrationConfigError,
    load_orchestration_config,
)
from robosearch.orchestration.scrub import scrub, scrub_tail
from robosearch.settings import Settings
from tests.unit.orchestration.support import make_config

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN = ("train", "eval", "promote", "simulate", "retrain", "serve", "corpus", "train-ts")


# --------------------------------------------------------------------------- config
def test_the_default_config_is_the_four_episode_smoke_pipeline() -> None:
    config = load_orchestration_config(None)
    assert DEFAULT_CONFIG_PATH == REPO_ROOT / "configs" / "orchestration" / "smoke.yaml"
    assert config.pass1.episodes == 4
    assert config.pass2.max_render == 1
    assert config.pass1.config == "configs/sim/pass1/smoke.yaml"
    assert (REPO_ROOT / config.pass1.config).is_file()
    assert config.heavy_lock_timeout_sec > 0
    assert load_orchestration_config(Path("configs/orchestration/smoke.yaml")) == config


@pytest.mark.parametrize(
    "overrides",
    [
        {"run_id": "latest"},
        {"run_id": "../x"},
        {"run_id": "Upper"},  # `corpus fingerprint` accepts lower case only
        {"run_id": "index-x"},  # collides with the index stage ledger
        {"run_id": "pass2-x"},
        {"run_id": "annotate-x"},
        {"pass1": {"config": "/abs/smoke.yaml", "episodes": 4, "seed": 1}},
        {"pass1": {"config": "~/smoke.yaml", "episodes": 4, "seed": 1}},
        {"pass1": {"config": "--help", "episodes": 4, "seed": 1}},
        {"pass1": {"config": "a.yaml", "episodes": 0, "seed": 1}},
        {"pass1": {"config": "a.yaml", "episodes": 4, "seed": -1}},
        {"pass2": {"max_render": 0}},
        {"index": {"index_name": "a/b"}},
        {"index": {"index_name": "latest"}},
        {"heavy_lock_timeout_sec": -1.0},
        {"unknown": 1},
    ],
)
def test_unsafe_or_unknown_config_values_are_refused(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        make_config(**overrides)


def test_a_missing_or_malformed_config_file_is_one_error_without_paths(tmp_path: Path) -> None:
    with pytest.raises(OrchestrationConfigError) as missing:
        load_orchestration_config(tmp_path / "nope.yaml")
    assert "nope.yaml" in str(missing.value) and str(tmp_path) not in str(missing.value)
    bad = tmp_path / "bad.yaml"
    bad.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(OrchestrationConfigError) as malformed:
        load_orchestration_config(bad)
    assert str(tmp_path) not in str(malformed.value)


# --------------------------------------------------------------------------- argv
def test_the_stages_are_exactly_the_four_pipeline_commands_in_order() -> None:
    assert stages.STAGES == ("pass1", "pass2", "annotate", "index")
    assert stages.READ_ONLY_COMMANDS == (("corpus", "fingerprint"), ("corpus", "documents"))


def test_stage_argv_is_the_documented_command_line() -> None:
    config = make_config()
    assert [stages.stage_argv(s, config) for s in stages.STAGES] == [
        [
            "pass1",
            "--config",
            "configs/sim/pass1/smoke.yaml",
            "--episodes",
            "4",
            "--seed",
            "1",
            "--run-id",
            "orch-unit",
        ],
        ["pass2", "--run-id", "orch-unit", "--max-render", "1"],
        ["annotate", "--run-id", "orch-unit"],
        ["index", "--run-id", "orch-unit", "--backend", "local", "--index-name", "orch-unit-index"],
    ]


def test_no_model_changing_command_and_no_api_option_can_be_built() -> None:
    config = make_config()
    for stage in stages.STAGES:
        argv = stages.stage_argv(stage, config)
        assert argv[0] not in FORBIDDEN
        assert not any(token in ("--allow-api", "vespa", "--vlm") for token in argv)
    for name in FORBIDDEN:
        with pytest.raises(ValueError, match="not an orchestrated stage"):
            stages.stage_argv(name, config)


def test_cli_argv_runs_this_interpreter_with_the_global_options(tmp_path: Path) -> None:
    argv = stages.cli_argv(["annotate"], data_dir=tmp_path, workers=2)
    assert argv == [
        sys.executable,
        "-m",
        "robosearch.cli",
        "--data-dir",
        str(tmp_path),
        "--workers",
        "2",
        "annotate",
    ]


def test_the_child_environment_forces_the_api_tier_off(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, workers=2, allow_api=True)
    base = {"ROBOSEARCH_ALLOW_API": "1", "KEEP": "x", "ROBOSEARCH_DATA_DIR": "/elsewhere"}
    env = stages.child_env(settings, base=base)
    assert env["ROBOSEARCH_ALLOW_API"] == "0"
    assert env["ROBOSEARCH_DATA_DIR"] == str(settings.data_dir)
    assert env["ROBOSEARCH_WORKERS"] == "2"
    assert env["KEEP"] == "x"
    assert base["ROBOSEARCH_ALLOW_API"] == "1"  # the parent's mapping is not changed


# --------------------------------------------------------------------------- the runner
def _python(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_run_command_returns_the_exit_code_and_a_scrubbed_tail() -> None:
    echoed: list[str] = []
    code = (
        "import sys\n"
        "for i in range(100): print('line', i)\n"
        "sys.stdout.flush()\n"
        "print('error: boom in /Users/someone/data/x token=abcdef123456', file=sys.stderr)\n"
        "sys.exit(3)\n"
    )
    result = stages.run_command(_python(code), env=dict(os.environ), echo=echoed.append)
    assert result.returncode == 3
    assert len(result.tail) == stages.TAIL_LINES
    assert result.tail[-1] == "error: boom in <path> token=<redacted>"
    assert result.tail[0].startswith("line ")
    assert len(echoed) == 101
    assert not any("/Users/someone" in line or "abcdef123456" in line for line in echoed)


def test_run_command_does_not_wait_forever_for_a_leftover_grandchild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(stages, "GROUP_GRACE_SEC", 0.5)
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
        "print('parent done', flush=True)\n"
    )
    result = stages.run_command(_python(code), env=dict(os.environ))
    assert result.returncode == 0 and result.problem is None
    assert result.tail == ("parent done", "orchestration: ended processes the stage left running")


def test_an_interrupted_run_terminates_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []

    def interrupt(line: str) -> None:
        seen.append(int(line))
        raise KeyboardInterrupt

    code = "import os, time\nprint(os.getpid(), flush=True)\ntime.sleep(60)\n"
    with pytest.raises(KeyboardInterrupt):
        stages.run_command(_python(code), env=dict(os.environ), echo=interrupt)
    with pytest.raises(ProcessLookupError):
        os.kill(seen[0], 0)


def test_the_child_inherits_the_descriptors_it_is_given(tmp_path: Path) -> None:
    with (tmp_path / "lock").open("w") as handle:
        code = f"import os\nos.fstat({handle.fileno()})\nprint('ok')\n"
        result = stages.run_command(
            _python(code), env=dict(os.environ), pass_fds=(handle.fileno(),)
        )
    assert result.returncode == 0, result.tail


# --------------------------------------------------------------------------- scrubbing
@pytest.mark.parametrize(
    "text",
    [
        "failed at /Users/me/project/data/lake/x.parquet",
        "failed at '/Volumes/My Disk/data dir/x'",
        "see ~/secret/file.txt",
        "uri file:///Users/me/data/lake",
        "Authorization: Bearer abc.def.ghi",
        "key sk-abcdefgh12345678",
        "url http://user:hunter2pass@127.0.0.1:8123/",
        "password=hunter2pass secret: 'hunter2pass'",
    ],
)
def test_scrub_removes_paths_and_secrets(text: str) -> None:
    out = scrub(text)
    for needle in ("/Users", "/Volumes", "My Disk", "~/", "abc.def", "sk-abc", "hunter2pass"):
        assert needle not in out, out


def test_scrub_removes_known_roots_with_spaces_and_secret_environment_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "a b c" / "data"
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_PASSWORD", "plain-word-value")
    out = scrub(f"cannot open {root}/runs/x with plain-word-value", roots=[root])
    assert str(tmp_path) not in out and "a b c" not in out and "plain-word-value" not in out
    assert "<path>" in out


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("path:/Volumes/x", "path:<path>"),
        ("PYTHONPATH=/opt/a/lib:/Volumes/b/lib", "PYTHONPATH=<path>:<path>"),
        ("error:/Volumes/disk/file.bin: denied", "error:<path>: denied"),
        ("dirs: [a:/srv/data]", "dirs: [a:<path>]"),
    ],
)
def test_scrub_removes_a_path_directly_after_a_colon(text: str, expected: str) -> None:
    assert scrub(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "GET http://127.0.0.1:8123/ping and https://example.org:443/a/b",
        "lake s3://bucket/prefix/episodes/e.mp4",
        "http://127.0.0.1:8080",
        "ratio 3:/ or a:// nothing",
    ],
)
def test_scrub_keeps_urls_that_are_not_local_paths(text: str) -> None:
    assert scrub(text) == text


def test_scrub_keeps_relative_names() -> None:
    text = "run: uv run python scripts/vespa_deploy.py deploy --layout 16,8,8,8,8 at 3/4"
    assert scrub(text) == text


def test_scrub_tail_keeps_the_end_within_the_limit() -> None:
    lines = [f"line {i} " + "x" * 200 for i in range(100)]
    out = scrub_tail(lines, max_chars=1000)
    assert len(out) <= 1000 and out.endswith(lines[-1])
