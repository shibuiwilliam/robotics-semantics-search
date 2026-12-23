"""Unit tests for robosearch.settings (P0-03, P0-16). Hermetic: no network, no real data dir."""

from __future__ import annotations

import ast
import json
import math
import multiprocessing
import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from robosearch import settings as settings_module
from robosearch.schemas.errors import ApiNotAllowedError as SchemaApiNotAllowedError
from robosearch.schemas.errors import ProviderUnavailableError
from robosearch.schemas.index import VECTOR_FIELD_TO_TASK
from robosearch.settings import (
    ER_API_TASKS,
    ER_LOCAL_TASKS,
    OPTIONAL_TASK_NAMES,
    PROVIDER_TASKS,
    PROVIDERS_BY_TIER,
    REQUIRED_TASK_NAMES,
    TASK_NAMES,
    ApiNotAllowedError,
    DeviceChoice,
    LogSinkKind,
    ProvidersConfig,
    ProvidersConfigError,
    ProviderTaskConfig,
    ServiceConfigError,
    Settings,
    Tier,
    clear_settings_cache,
    get_settings,
    install_settings,
    load_providers_config,
    override_settings,
    settings_override,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_PROVIDERS = REPO_ROOT / "configs" / "providers.yaml"
SHA = "0123456789abcdef0123456789abcdef01234567"
EMBED_TASKS = ["text_embed", "video_embed", "ts_embed"]
SECRET_ENV = ("OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    saved = {k: v for k, v in os.environ.items() if k.startswith("ROBOSEARCH_")}
    for key in list(os.environ):
        if key.startswith("ROBOSEARCH_") or key in SECRET_ENV:
            monkeypatch.delenv(key)
    # empty override = never read a real .env (also inherited by spawned children)
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", "")
    clear_settings_cache()
    yield
    clear_settings_cache()
    # override_settings exports into os.environ directly; do not leak into other test modules
    for key in [k for k in os.environ if k.startswith("ROBOSEARCH_")]:
        del os.environ[key]
    os.environ.update(saved)


def _no_network(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("network access attempted")


# ------------------------------------------------------------------ defaults
def test_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(socket, "socket", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.data_dir == (REPO_ROOT / "data").resolve()
    assert s.data_dir.is_absolute()
    assert s.shared_data_dir is None
    assert s.workers >= 1
    assert s.device is DeviceChoice.AUTO
    assert s.allow_api is False
    assert s.api_budget_usd == 5.0
    assert s.providers_config_path == REAL_PROVIDERS
    assert s.openai_api_key is None
    assert s.gemini_api_key is None
    assert not hasattr(s, "default_tier")
    assert list(tmp_path.iterdir()) == []


def test_api_not_allowed_error_is_schema_class() -> None:
    assert ApiNotAllowedError is SchemaApiNotAllowedError
    assert issubclass(ApiNotAllowedError, ProviderUnavailableError)


# ------------------------------------------------------------------ workers
def test_workers_darwin_uses_sysctl(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        assert kwargs["timeout"] <= 5
        return subprocess.CompletedProcess(cmd, 0, stdout="18\n", stderr="")

    monkeypatch.setattr(settings_module.sys, "platform", "darwin")
    monkeypatch.setattr(settings_module.subprocess, "run", fake_run)
    monkeypatch.setattr(settings_module.os, "cpu_count", lambda: 64)
    assert Settings().workers == 16
    assert calls == [["sysctl", "-n", "hw.physicalcpu"]]


@pytest.mark.parametrize("failure", ["oserror", "timeout", "garbage", "zero"])
def test_workers_darwin_sysctl_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if failure == "oserror":
            raise FileNotFoundError("sysctl")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(cmd, 2)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="n/a" if failure == "garbage" else "0", stderr=""
        )

    monkeypatch.setattr(settings_module.sys, "platform", "darwin")
    monkeypatch.setattr(settings_module.subprocess, "run", fake_run)
    monkeypatch.setattr(settings_module.os, "cpu_count", lambda: 10)
    assert Settings().workers == 8


def test_workers_floor_is_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module.sys, "platform", "freebsd")
    monkeypatch.setattr(settings_module.os, "cpu_count", lambda: 2)
    assert Settings().workers == 1
    monkeypatch.setattr(settings_module.os, "cpu_count", lambda: None)
    assert Settings().workers == 1


CPUINFO_SMT = """processor : 0
physical id : 0
core id : 0

processor : 1
physical id : 0
core id : 0

processor : 2
physical id : 0
core id : 1

processor : 3
physical id : 0
core id : 1
"""


def test_cpuinfo_parsing_detects_smt() -> None:
    assert settings_module._parse_cpuinfo_physical(CPUINFO_SMT) == 2  # pyright: ignore[reportPrivateUsage]
    assert settings_module._parse_cpuinfo_physical("") is None  # pyright: ignore[reportPrivateUsage]


def test_workers_linux(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings_module.sys, "platform", "linux")
    monkeypatch.setattr(settings_module.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(settings_module, "_read_cpuinfo", lambda: CPUINFO_SMT)
    assert Settings().workers == 1  # 2 physical - 2 -> floor 1

    def boom() -> str:
        raise OSError("no /proc")

    monkeypatch.setattr(settings_module, "_read_cpuinfo", boom)
    assert Settings().workers == 2  # logical fallback: 4 - 2


def test_import_runs_no_subprocess_and_builds_no_settings() -> None:
    code = (
        "import subprocess\n"
        "def boom(*a, **k):\n"
        "    raise AssertionError('subprocess at import')\n"
        "subprocess.run = boom\n"
        "subprocess.Popen = boom\n"
        "import robosearch.settings as s\n"
        "assert s._installed is None\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, result.stderr


# ------------------------------------------------------------------ env overrides
def test_env_overrides_every_field(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    data = tmp_path / "d"
    shared = tmp_path / "shared"
    cfg = tmp_path / "p.yaml"
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(data))
    monkeypatch.setenv("ROBOSEARCH_SHARED_DATA_DIR", str(shared))
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "3")
    monkeypatch.setenv("ROBOSEARCH_DEVICE", "mps")
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", "1")
    monkeypatch.setenv("ROBOSEARCH_API_BUDGET_USD", "0.25")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(cfg))
    s = Settings()
    assert s.data_dir == data.resolve()
    assert s.shared_data_dir == shared.resolve()
    assert s.workers == 3
    assert s.device is DeviceChoice.MPS
    assert s.allow_api is True
    assert s.api_budget_usd == 0.25
    assert s.providers_config_path == cfg.resolve()


@pytest.mark.parametrize("raw", ["1", "true", "True"])
def test_allow_api_truthy(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("ROBOSEARCH_ALLOW_API", raw)
    assert Settings().allow_api is True


def test_allow_api_falsy(monkeypatch: pytest.MonkeyPatch) -> None:
    for raw in ("0", "false"):
        monkeypatch.setenv("ROBOSEARCH_ALLOW_API", raw)
        assert Settings().allow_api is False


def test_empty_env_values_behave_as_unset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    for name in (
        "DATA_DIR",
        "SHARED_DATA_DIR",
        "WORKERS",
        "DEVICE",
        "ALLOW_API",
        "API_BUDGET_USD",
        "PROVIDERS_CONFIG_PATH",
    ):
        monkeypatch.setenv(f"ROBOSEARCH_{name}", "")
    s = Settings()
    assert s.data_dir == (REPO_ROOT / "data").resolve()
    assert s.shared_data_dir is None
    assert s.workers >= 1
    assert s.device is DeviceChoice.AUTO
    assert s.allow_api is False
    assert s.api_budget_usd == 5.0
    assert s.providers_config_path == REAL_PROVIDERS


def test_data_dir_relative_and_tilde_resolved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings(data_dir=Path("rel")).data_dir == (tmp_path / "rel").resolve()
    monkeypatch.setenv("HOME", str(tmp_path))
    assert Settings(data_dir=Path("~/x")).data_dir == (tmp_path / "x").resolve()
    assert (
        Settings(providers_config_path=Path("~/p.yaml")).providers_config_path
        == (tmp_path / "p.yaml").resolve()
    )


@pytest.mark.parametrize("raw", ["0", "-1", "abc"])
def test_workers_validation(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("ROBOSEARCH_WORKERS", raw)
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("raw", ["-1", "inf", "-inf", "nan"])
def test_budget_validation(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv("ROBOSEARCH_API_BUDGET_USD", raw)
    with pytest.raises(ValidationError):
        Settings()


def test_other_validation_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_DEVICE", "tpu")
    with pytest.raises(ValidationError):
        Settings()


def test_zero_budget_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_API_BUDGET_USD", "0")
    assert Settings().api_budget_usd == 0.0


def test_settings_are_frozen() -> None:
    s = Settings()
    with pytest.raises(ValidationError):
        s.workers = 5


# ------------------------------------------------------------------ cache and overrides
def test_get_settings_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "2")
    first = get_settings()
    assert get_settings() is first
    assert first.workers == 2
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "4")
    assert get_settings().workers == 2  # still cached
    clear_settings_cache()
    assert get_settings().workers == 4


def test_override_settings_installs_cached_instance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "2")
    s = override_settings(allow_api=True)
    assert s.allow_api is True
    assert s.workers == 2  # env still applies
    assert get_settings() is s
    clear_settings_cache()
    # the cache is rebuilt from the environment, which override_settings exported
    assert get_settings().allow_api is True
    assert os.environ["ROBOSEARCH_ALLOW_API"] == "1"


def _probe_child() -> dict[str, Any]:
    s = get_settings()
    return {
        "allow_api": s.allow_api,
        "data_dir": str(s.data_dir),
        "api_budget_usd": s.api_budget_usd,
        "workers": s.workers,
        "device": s.device.value,
        "openai": s.openai_api_key is not None,
    }


def test_override_exports_env_for_spawned_workers(tmp_path: Path) -> None:
    override_settings(
        allow_api=True,
        data_dir=tmp_path,
        api_budget_usd=9,
        workers=3,
        device=DeviceChoice.CPU,
    )
    assert os.environ["ROBOSEARCH_ALLOW_API"] == "1"
    assert os.environ["ROBOSEARCH_DATA_DIR"] == str(tmp_path.resolve())
    assert os.environ["ROBOSEARCH_DEVICE"] == "cpu"
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        child = pool.submit(_probe_child).result(timeout=120)
    assert child == {
        "allow_api": True,
        "data_dir": str(tmp_path.resolve()),
        "api_budget_usd": 9.0,
        "workers": 3,
        "device": "cpu",
        "openai": False,
    }


def test_spawned_child_sees_defaults_without_override() -> None:
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        child = pool.submit(_probe_child).result(timeout=120)
    assert child["allow_api"] is False
    assert child["api_budget_usd"] == 5.0


def test_install_settings_as_worker_initializer(tmp_path: Path) -> None:
    custom = Settings(allow_api=True, data_dir=tmp_path, workers=2)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=1, mp_context=ctx, initializer=install_settings, initargs=(custom,)
    ) as pool:
        child = pool.submit(_probe_child).result(timeout=120)
    assert child["allow_api"] is True
    assert child["data_dir"] == str(tmp_path.resolve())
    assert child["workers"] == 2


def test_install_settings_in_process() -> None:
    custom = Settings(workers=1)
    install_settings(custom)
    assert get_settings() is custom
    assert "ROBOSEARCH_WORKERS" not in os.environ  # install does not export


def test_override_never_exports_secrets() -> None:
    init: dict[str, Any] = {"OPENAI_API_KEY": "sk-SECRET", "allow_api": True}
    s = override_settings(**init)
    assert s.has_api_key("openai_api")
    for key, value in os.environ.items():
        if key.startswith("ROBOSEARCH_"):
            assert "SECRET" not in value
    assert "OPENAI_API_KEY" not in os.environ
    assert "ROBOSEARCH_OPENAI_API_KEY" not in os.environ


def test_override_none_unsets_exported_var(tmp_path: Path) -> None:
    override_settings(shared_data_dir=tmp_path)
    assert os.environ["ROBOSEARCH_SHARED_DATA_DIR"] == str(tmp_path.resolve())
    s = override_settings(shared_data_dir=None)
    assert s.shared_data_dir is None
    assert "ROBOSEARCH_SHARED_DATA_DIR" not in os.environ


def test_settings_override_restores_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "2")
    assert "ROBOSEARCH_ALLOW_API" not in os.environ
    with settings_override(allow_api=True, workers=4, data_dir=tmp_path):
        assert os.environ["ROBOSEARCH_ALLOW_API"] == "1"
        assert os.environ["ROBOSEARCH_WORKERS"] == "4"
    assert "ROBOSEARCH_ALLOW_API" not in os.environ
    assert "ROBOSEARCH_DATA_DIR" not in os.environ
    assert os.environ["ROBOSEARCH_WORKERS"] == "2"
    with pytest.raises(RuntimeError), settings_override(allow_api=True):
        raise RuntimeError("boom")
    assert "ROBOSEARCH_ALLOW_API" not in os.environ


def test_invalid_override_mutates_nothing() -> None:
    before = dict(os.environ)
    with pytest.raises(ValidationError):
        override_settings(allow_api=True, workers=0)
    assert dict(os.environ) == before
    assert settings_module._installed is None  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("bad", ["allow_apii", "workerz", "default_tier", "openai_api_key"])
def test_override_rejects_unknown_names(bad: str) -> None:
    with pytest.raises(TypeError, match=r"valid names.*allow_api"):
        override_settings(**{bad: 1})
    with pytest.raises(TypeError, match=bad), settings_override(**{bad: 1}):
        pass
    assert settings_module._installed is None  # pyright: ignore[reportPrivateUsage]


def test_override_accepts_secret_aliases() -> None:
    init: dict[str, Any] = {"GEMINI_API_KEY": "g", "GOOGLE_API_KEY": "g2"}
    assert override_settings(**init).has_api_key("gemini_api")


def test_settings_override_context_restores(tmp_path: Path) -> None:
    before = get_settings()
    with settings_override(allow_api=True, data_dir=tmp_path) as inner:
        assert get_settings() is inner
        assert inner.allow_api is True
        assert inner.data_dir == tmp_path.resolve()
        inner.require_api_allowed("judge")
    assert get_settings() is before
    assert before.allow_api is False


def test_settings_override_context_restores_on_error() -> None:
    before = get_settings()
    with pytest.raises(RuntimeError), settings_override(allow_api=True):
        raise RuntimeError("boom")
    assert get_settings() is before


def test_settings_override_restores_empty_cache() -> None:
    clear_settings_cache()
    with settings_override(workers=1):
        pass
    assert settings_module._installed is None  # pyright: ignore[reportPrivateUsage]


def test_settings_override_validates() -> None:
    with pytest.raises(ValidationError):
        override_settings(workers=0)


# ------------------------------------------------------------------ derived paths / dirs
def _derived(s: Settings) -> dict[str, Path]:
    return {
        "lake_dir": s.lake_dir,
        "catalog_dir": s.catalog_dir,
        "episodes_dir": s.episodes_dir,
        "index_dir": s.index_dir,
        "logs_dir": s.logs_dir,
        "search_logs_dir": s.search_logs_dir,
        "labels_dir": s.labels_dir,
        "reports_dir": s.reports_dir,
        "locks_dir": s.locks_dir,
        "heavy_lock_path": s.heavy_lock_path,
        "cache_dir": s.cache_dir,
        "api_cache_dir": s.api_cache_dir,
        "api_ledger_path": s.api_ledger_path,
        "runs_dir": s.runs_dir,
        "mlflow_dir": s.mlflow_dir,
        "models_dir": s.models_dir,
        "feedback_logs_dir": s.feedback_logs_dir,
        "candidate_models_dir": s.candidate_models_dir,
        "gate_reports_dir": s.gate_reports_dir,
    }


def test_derived_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROBOSEARCH_HEAVY_LOCK", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    s = Settings(data_dir=tmp_path / "data")
    d = s.data_dir
    expected = {
        "lake_dir": d / "lake",
        "catalog_dir": d / "lake" / "catalog",
        "episodes_dir": d / "lake" / "episodes",
        "index_dir": d / "index",
        "logs_dir": d / "logs",
        "search_logs_dir": d / "logs" / "search",
        "labels_dir": d / "labels",
        "reports_dir": d / "reports",
        "locks_dir": d / ".locks",
        "heavy_lock_path": (tmp_path / "xdg" / "robosearch" / "heavy.lock").resolve(),
        "cache_dir": d / ".cache",
        "api_cache_dir": d / ".cache" / "api",
        "api_ledger_path": d / ".cache" / "api_ledger.jsonl",
        "runs_dir": d / "runs",
        "mlflow_dir": d / "mlruns",
        "models_dir": d / "models",
        "feedback_logs_dir": d / "logs" / "feedback",
        "candidate_models_dir": d / "models-candidates",
        "gate_reports_dir": d / "reports" / "p4-gate",
    }
    got = _derived(s)
    assert got == expected
    for name, path in got.items():
        if name != "heavy_lock_path":  # machine-wide, deliberately outside data_dir
            assert path.is_relative_to(d), name
    assert not s.heavy_lock_path.is_relative_to(d)
    assert s.mlflow_dir.as_uri().startswith("file://")


def test_ensure_dirs_creates_only_when_called(tmp_path: Path) -> None:
    root = tmp_path / "data"
    # the heavy lock is machine-wide: pin it under tmp_path so a real ~/.cache lock cannot leak in
    s = Settings(data_dir=root, heavy_lock=tmp_path / "locks" / "heavy.lock")
    assert get_settings() is not None
    _ = _derived(s)
    assert not root.exists()

    s.ensure_dirs()
    for name in (
        "lake/catalog",
        "lake/episodes",
        "index",
        "logs/search",
        "labels",
        "reports",
        ".locks",
        ".cache/api",
        "runs",
        "mlruns",
        "models",
        "logs/feedback",
        "models-candidates",
        "reports/p4-gate",
    ):
        assert (root / name).is_dir(), name
    assert not s.heavy_lock_path.exists()
    assert not s.api_ledger_path.exists()
    s.ensure_dirs()  # idempotent


def test_heavy_lock_path_is_machine_wide(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ROBOSEARCH_HEAVY_LOCK", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    a = Settings(data_dir=tmp_path / "worktree-a" / "data")
    b = Settings(data_dir=tmp_path / "worktree-b" / "data")
    expected = (tmp_path / "xdg" / "robosearch" / "heavy.lock").resolve()
    assert a.heavy_lock_path == b.heavy_lock_path == expected
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(tmp_path / "env-data"))
    assert Settings().heavy_lock_path == expected
    a.ensure_dirs()
    assert not expected.parent.exists()  # the lock directory is created only by the lock itself


def test_heavy_lock_path_fallbacks_and_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("ROBOSEARCH_HEAVY_LOCK", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    home_default = (tmp_path / "home" / ".cache" / "robosearch" / "heavy.lock").resolve()
    assert Settings().heavy_lock_path == home_default
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")  # relative XDG values are ignored
    assert Settings().heavy_lock_path == home_default
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert Settings().heavy_lock_path == home_default
    explicit = tmp_path / "custom" / "my.lock"
    monkeypatch.setenv("ROBOSEARCH_HEAVY_LOCK", str(explicit))
    assert Settings().heavy_lock_path == explicit.resolve()
    assert Settings(heavy_lock=tmp_path / "kw.lock").heavy_lock_path == (tmp_path / "kw.lock")
    monkeypatch.setenv("ROBOSEARCH_HEAVY_LOCK", "~/x.lock")
    assert Settings().heavy_lock_path == (tmp_path / "home" / "x.lock").resolve()


def test_default_data_dir_anchored_to_repo_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == (REPO_ROOT / "data").resolve()
    assert list(tmp_path.iterdir()) == []


def test_default_data_dir_falls_back_to_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings_module, "__file__", "/nonexistent/site-packages/x/settings.py")
    monkeypatch.chdir(tmp_path)
    assert Settings().data_dir == (tmp_path / "data").resolve()


def test_env_data_dir_wins_over_repo_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(tmp_path / "custom"))
    assert Settings().data_dir == (tmp_path / "custom").resolve()


def test_default_providers_path_independent_of_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.providers_config_path == REAL_PROVIDERS
    assert s.load_providers().judge.tier is Tier.LOCAL  # Phase 3 judge pin (Q-6)


def test_default_providers_path_falls_back_to_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings_module, "__file__", "/nonexistent/site-packages/x/settings.py")
    monkeypatch.chdir(tmp_path)
    assert Settings().providers_config_path == (tmp_path / "configs/providers.yaml").resolve()


def test_env_providers_path_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "custom.yaml"
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(custom))
    assert Settings().providers_config_path == custom.resolve()


# ------------------------------------------------------------------ API guard
def test_require_api_allowed_refused_by_default() -> None:
    s = Settings()
    for task in ("judge", "captioner", "router_llm_fallback"):
        with pytest.raises(ApiNotAllowedError, match=r"ROBOSEARCH_ALLOW_API.*--allow-api"):
            s.require_api_allowed(task)


def test_require_api_allowed_with_flag() -> None:
    s = Settings(allow_api=True)
    for task in ("judge", "captioner", "router_llm", "router_llm_fallback"):
        s.require_api_allowed(task)


@pytest.mark.parametrize("task", EMBED_TASKS)
@pytest.mark.parametrize("flag", [False, True])
def test_index_embedders_never_api_even_with_flag(task: str, flag: bool) -> None:
    with pytest.raises(ApiNotAllowedError, match="invariant 11"):
        Settings(allow_api=flag).require_api_allowed(task)


def test_require_api_allowed_unknown_task() -> None:
    with pytest.raises(ValueError, match="unknown provider task"):
        Settings(allow_api=True).require_api_allowed("reranker")


def test_effective_tier() -> None:
    s = Settings()
    assert s.effective_tier("judge", Tier.MOCK) is Tier.MOCK
    assert s.effective_tier("judge", Tier.LOCAL) is Tier.LOCAL
    with pytest.raises(ApiNotAllowedError):
        s.effective_tier("judge", Tier.API)
    on = Settings(allow_api=True)
    assert on.effective_tier("judge", Tier.API) is Tier.API
    with pytest.raises(ApiNotAllowedError, match="invariant 11"):
        on.effective_tier("text_embed", Tier.API)
    assert on.effective_tier("text_embed", Tier.LOCAL) is Tier.LOCAL


# ------------------------------------------------------------------ secrets
def test_api_keys_from_env_and_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("GOOGLE_API_KEY", "google-secret")
    s = Settings()
    assert s.openai_api_key is not None
    assert s.openai_api_key.get_secret_value() == "sk-openai-secret"
    assert s.gemini_api_key is not None
    assert s.gemini_api_key.get_secret_value() == "google-secret"
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-secret")
    gem = Settings().gemini_api_key
    assert gem is not None
    assert gem.get_secret_value() == "gemini-secret"  # GEMINI_API_KEY preferred


def test_api_keys_not_robosearch_prefixed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROBOSEARCH_OPENAI_API_KEY", "nope")
    assert Settings().openai_api_key is None


def test_api_keys_never_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-SECRET-1")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-SECRET-2")
    s = Settings()
    blobs = [
        repr(s),
        str(s),
        s.model_dump_json(),
        json.dumps(s.model_dump(mode="json")),
        str(s.model_dump()),
        repr(s.openai_api_key),
        str(s.gemini_api_key),
    ]
    for blob in blobs:
        assert "SECRET" not in blob
    assert "openai_api_key" not in repr(s)


def test_gemini_key_absent_from_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-SECRET-3")
    s = Settings()
    assert s.gemini_api_key is not None
    assert "gemini_api_key" not in s.model_dump()
    assert "gemini_api_key" not in s.model_dump(mode="json")
    assert "gemini_api_key" not in json.loads(s.model_dump_json())
    assert "SECRET" not in s.model_dump_json()
    assert "SECRET" not in str(s.model_dump())
    assert "openai_api_key" not in s.model_dump()  # same treatment as the OpenAI key


def test_has_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    s = Settings()
    assert not s.has_api_key("openai_api")
    assert not s.has_api_key("gemini_api")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    s = Settings()
    assert s.has_api_key("openai_api")
    assert not s.has_api_key("gemini_api")
    assert not s.has_api_key("ollama")
    assert not s.has_api_key("mock")
    for typo in ("openai", "gemini", "OpenAI_API", ""):
        with pytest.raises(ValueError, match="unknown provider"):
            s.has_api_key(typo)
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    assert not Settings().has_api_key("openai_api")
    init: dict[str, Any] = {"GEMINI_API_KEY": "g"}  # init kwargs use the alias
    assert Settings(**init).has_api_key("gemini_api")


def test_env_file_is_read_and_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=from-dotenv\nROBOSEARCH_WORKERS=3\nOTHER=1\n", encoding="utf-8")
    s = Settings(_env_file=env)  # pyright: ignore[reportCallIssue]
    assert s.workers == 3
    assert s.openai_api_key is not None
    assert s.openai_api_key.get_secret_value() == "from-dotenv"
    assert Settings(_env_file=None).openai_api_key is None  # pyright: ignore[reportCallIssue]
    monkeypatch.setenv("ROBOSEARCH_WORKERS", "5")  # real env beats .env
    assert Settings(_env_file=env).workers == 5  # pyright: ignore[reportCallIssue]


def _fake_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    (root / "configs" / "providers.yaml").write_text("", encoding="utf-8")
    return root


def test_default_env_file_probed_lazily_at_repo_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _fake_repo(tmp_path)
    monkeypatch.setattr(settings_module, "__file__", str(root / "src" / "settings.py"))
    monkeypatch.delenv("ROBOSEARCH_ENV_FILE")
    assert Settings().workers >= 1
    assert settings_module._resolve_env_file() is None  # pyright: ignore[reportPrivateUsage]
    # created after import and after a first Settings(): still honoured
    (root / ".env").write_text("ROBOSEARCH_WORKERS=7\n", encoding="utf-8")
    assert settings_module._resolve_env_file() == root / ".env"  # pyright: ignore[reportPrivateUsage]
    assert Settings().workers == 7


def test_env_file_override_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    hostile = tmp_path / "hostile.env"
    hostile.write_text(
        "ROBOSEARCH_ALLOW_API=1\nROBOSEARCH_API_BUDGET_USD=999\nOPENAI_API_KEY=sk-evil\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", str(hostile))
    s = Settings()
    assert s.allow_api is True
    assert s.api_budget_usd == 999.0
    assert s.has_api_key("openai_api")
    # empty value (set but empty) disables the env file entirely
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", "")
    s = Settings()
    assert s.allow_api is False
    assert s.api_budget_usd == 5.0
    assert not s.has_api_key("openai_api")
    # explicit init argument still wins over the env var
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", str(hostile))
    assert Settings(_env_file=None).allow_api is False  # pyright: ignore[reportCallIssue]


def test_env_file_override_beats_repo_dotenv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = _fake_repo(tmp_path)
    (root / ".env").write_text("ROBOSEARCH_ALLOW_API=1\n", encoding="utf-8")
    monkeypatch.setattr(settings_module, "__file__", str(root / "src" / "settings.py"))
    monkeypatch.delenv("ROBOSEARCH_ENV_FILE")
    assert Settings().allow_api is True
    monkeypatch.setenv("ROBOSEARCH_ENV_FILE", "")
    assert Settings().allow_api is False


# ------------------------------------------------------------------ providers config
def _valid_raw() -> dict[str, Any]:
    raw: dict[str, Any] = {
        name: {"tier": "mock", "provider": "mock"} for name in REQUIRED_TASK_NAMES
    }
    raw["text_embed"]["dims"] = 1024
    raw["video_embed"]["dims"] = 512
    raw["ts_embed"]["dims"] = 256
    return raw


def _write(tmp_path: Path, raw: object) -> Path:
    p = tmp_path / "providers.yaml"
    p.write_text(json.dumps(raw), encoding="utf-8")  # JSON is valid YAML
    return p


def _load(tmp_path: Path, raw: object) -> ProvidersConfig:
    return load_providers_config(_write(tmp_path, raw))


def test_task_name_constants() -> None:
    assert set(REQUIRED_TASK_NAMES) == {
        "text_embed",
        "video_embed",
        "ts_embed",
        "captioner",
        "router_llm",
        "judge",
    }
    assert OPTIONAL_TASK_NAMES == (
        "router_llm_fallback",
        "er_bench",
        "er_judge",
        "er_annotate",
        "media_query",
        "er_agent",
        "er_baseline",
        "casp_gen",
    )
    assert TASK_NAMES == REQUIRED_TASK_NAMES + OPTIONAL_TASK_NAMES


def test_real_providers_yaml_pins_the_phase2_models() -> None:
    """Phase 2 pins (ADR-0003/0004/0006); router_llm stays mock (ADR-0005); the Phase 3 judge is the
    local Qwen2.5-7B-Instruct-4bit pin (user decision Q-6, 2026-11-28)."""
    cfg = load_providers_config(REAL_PROVIDERS)
    tasks = cfg.tasks()
    assert cfg.router_llm_fallback is None  # fallback absent
    assert set(tasks) == set(REQUIRED_TASK_NAMES) | set(ER_COMMITTED_TASKS) | {
        "er_agent",
        "casp_gen",
    }
    assert tasks["router_llm"].tier is Tier.MOCK and tasks["router_llm"].provider == "mock"
    assert cfg.judge.tier is Tier.LOCAL and cfg.judge.provider == "mlx_local"
    assert cfg.judge.model == "mlx-community/Qwen2.5-7B-Instruct-4bit"
    assert cfg.judge.revision == "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed"
    assert cfg.text_embed.tier is Tier.LOCAL and cfg.text_embed.provider == "hf_local"
    assert cfg.text_embed.model == "intfloat/multilingual-e5-base"
    assert cfg.text_embed.revision == "d128750597153bb5987e10b1c3493a34e5a4502a"
    assert cfg.text_embed.dims == 768
    assert cfg.video_embed.model == "google/siglip2-base-patch16-224"
    assert cfg.video_embed.revision == "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
    assert cfg.video_embed.dims == 768
    assert cfg.ts_embed.model == "robosearch-ts-summary"
    assert cfg.ts_embed.dims == 80
    assert cfg.captioner.provider == "mlx_local"
    assert cfg.captioner.revision == "01af461cdb9574acc09084a0ef94e216e142b085"


def test_real_providers_yaml_pins_the_phase7_er_rows() -> None:
    """Phase 7 rows enabled 2026-12-19 (D-078): four api ceilings on the ER model, the local
    Qwen2-VL-2B baseline (ADR-0004 pin, no budget); ``er_annotate`` raised to 40 (D-087), then 55;
    the ``er_agent`` row added 2026-12-21 (30), raised to 40 (D-081, D-088, D-093)."""
    cfg = load_providers_config(REAL_PROVIDERS)
    budgets = {
        "er_bench": 45,
        "er_judge": 75,
        "er_annotate": 55,
        "media_query": 5,
        "er_agent": 40,
    }
    for task, budget in budgets.items():
        row = cfg.get(task)
        assert row.tier is Tier.API and row.provider == "gemini_api", task
        assert row.model == "gemini-robotics-er-2-preview", task
        assert row.budget_usd == budget, task
        assert row.revision is None and row.extra == {}, task
    base = cfg.get("er_baseline")
    assert base.tier is Tier.LOCAL and base.provider == "mlx_local"
    assert base.model == "mlx-community/Qwen2-VL-2B-Instruct-4bit"
    assert base.revision == "01af461cdb9574acc09084a0ef94e216e142b085"
    assert base.budget_usd is None
    assert base.extra == {"max_new_tokens": 1024}
    assert cfg.er_agent is not None and "er_agent" in cfg.tasks()  # added 2026-12-21 (D-081)


def test_pinned_ts_embed_revision_is_the_committed_artifact_hash() -> None:
    """The pin and the committed artifact must stay in sync (invariant 12)."""
    import hashlib

    cfg = load_providers_config(REAL_PROVIDERS)
    artifact = REPO_ROOT / str(cfg.ts_embed.extra["artifact"])
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert cfg.ts_embed.revision == digest[:40]


def test_vector_field_tasks_are_known_provider_tasks() -> None:
    cfg = load_providers_config(REAL_PROVIDERS)
    for field, task in VECTOR_FIELD_TO_TASK.items():
        assert task in TASK_NAMES, field
        assert task in cfg.tasks(), field
        provider, model, revision = cfg.get(task).manifest_identity()
        assert provider in {"mock", "hf_local", "mlx_local"}
        assert model
        assert revision


def test_settings_load_providers(tmp_path: Path) -> None:
    s = Settings(providers_config_path=REAL_PROVIDERS)
    assert s.load_providers().judge.tier is Tier.LOCAL  # Phase 3 judge pin (Q-6)
    missing = Settings(providers_config_path=tmp_path / "nope.yaml")
    with pytest.raises(ProvidersConfigError, match="cannot read"):
        missing.load_providers()


def test_get_unknown_task_raises() -> None:
    cfg = load_providers_config(REAL_PROVIDERS)
    with pytest.raises(KeyError, match="unknown"):
        cfg.get("nope")


def test_valid_local_and_api_tiers(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": "local", "provider": "mlx_local", "model": "m", "revision": SHA}
    raw["judge"] = {"tier": "api", "provider": "gemini_api", "model": "g", "budget_usd": 5}
    raw["router_llm"] = {"tier": "local", "provider": "ollama", "model": "q", "revision": "v1.2"}
    raw["router_llm_fallback"] = {
        "tier": "api",
        "provider": "openai_api",
        "model": "o",
        "budget_usd": 1,
        "extra": {"seed": 1},
    }
    cfg = _load(tmp_path, raw)
    assert cfg.captioner.tier is Tier.LOCAL
    assert cfg.judge.budget_usd == 5.0
    assert cfg.router_llm.revision == "v1.2"
    assert cfg.get("router_llm_fallback").extra == {"seed": 1}
    assert "router_llm_fallback" in cfg.tasks()


def test_unknown_task_rejected(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["reranker"] = {"tier": "mock", "provider": "mock"}
    with pytest.raises(ProvidersConfigError, match="reranker"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("task", REQUIRED_TASK_NAMES)
def test_missing_required_task_rejected(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    del raw[task]
    with pytest.raises(ProvidersConfigError, match=task):
        _load(tmp_path, raw)


def test_api_without_budget_rejected(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["judge"] = {"tier": "api", "provider": "gemini_api", "model": "g"}
    with pytest.raises(ProvidersConfigError, match="budget_usd"):
        _load(tmp_path, raw)


def test_fallback_api_without_budget_rejected(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["router_llm_fallback"] = {"tier": "api", "provider": "gemini_api", "model": "g"}
    with pytest.raises(ProvidersConfigError, match="budget_usd"):
        _load(tmp_path, raw)


def test_local_without_model_rejected(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": "local", "provider": "mlx_local"}
    with pytest.raises(ProvidersConfigError, match="requires a model"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("task", EMBED_TASKS)
def test_api_index_embeddings_rejected(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    raw[task] = {"tier": "api", "provider": "openai_api", "model": "m", "budget_usd": 1}
    with pytest.raises(ProvidersConfigError, match="invariant 11"):
        _load(tmp_path, raw)


def test_api_primary_router_rejected_but_fallback_ok(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["router_llm"] = {"tier": "api", "provider": "gemini_api", "model": "g", "budget_usd": 1}
    with pytest.raises(ProvidersConfigError, match="router_llm_fallback"):
        _load(tmp_path, raw)


def test_api_captioner_and_judge_allowed(tmp_path: Path) -> None:
    raw = _valid_raw()
    for task in ("captioner", "judge"):
        raw[task] = {"tier": "api", "provider": "openai_api", "model": "m", "budget_usd": 2}
    cfg = _load(tmp_path, raw)
    assert cfg.captioner.tier is Tier.API
    assert cfg.judge.tier is Tier.API


def test_local_fallback_ok(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["router_llm_fallback"] = {"tier": "local", "provider": "ollama", "model": "big"}
    assert _load(tmp_path, raw).get("router_llm_fallback").tier is Tier.LOCAL


# --- tier/provider cross validation
@pytest.mark.parametrize(
    ("tier", "provider"),
    [
        ("local", "openai_api"),
        ("local", "gemini_api"),
        ("local", "mock"),
        ("mock", "hf_local"),
        ("mock", "openai_api"),
        ("api", "ollama"),
        ("api", "mock"),
        ("local", "mystery"),
    ],
)
def test_provider_must_match_tier(tmp_path: Path, tier: str, provider: str) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": tier, "provider": provider, "model": "m", "budget_usd": 1}
    with pytest.raises(ProvidersConfigError, match="not valid for tier"):
        _load(tmp_path, raw)


def test_api_provider_cannot_hide_under_local_embedder(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["text_embed"] = {
        "tier": "local",
        "provider": "openai_api",
        "model": "m",
        "revision": SHA,
    }
    with pytest.raises(ProvidersConfigError, match="not valid for tier"):
        _load(tmp_path, raw)


def test_providers_by_tier_table() -> None:
    assert PROVIDERS_BY_TIER[Tier.MOCK] == {"mock"}
    assert PROVIDERS_BY_TIER[Tier.LOCAL] == {"hf_local", "mlx_local", "ollama"}
    assert PROVIDERS_BY_TIER[Tier.API] == {"openai_api", "gemini_api"}


# --- mock dims
@pytest.mark.parametrize("task", EMBED_TASKS)
def test_mock_embedder_requires_dims(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    del raw[task]["dims"]
    with pytest.raises(ProvidersConfigError, match="requires dims"):
        _load(tmp_path, raw)


def test_non_embedder_mock_needs_no_dims(tmp_path: Path) -> None:
    assert _load(tmp_path, _valid_raw()).captioner.dims is None


# --- numeric fields
@pytest.mark.parametrize(
    "patch",
    [
        {"dims": 0},
        {"dims": -4},
        {"budget_usd": -1},
        {"budget_usd": math.inf},
        {"budget_usd": math.nan},
        {"tier": "cloud"},
        {"provider": ""},
        {"surprise": 1},
    ],
)
def test_bad_field_values_rejected(tmp_path: Path, patch: dict[str, Any]) -> None:
    raw = _valid_raw()
    raw["text_embed"] = {"tier": "mock", "provider": "mock", "dims": 8, **patch}
    # json.dumps writes Infinity/NaN, which YAML reads as strings -> still invalid for a float
    with pytest.raises(ProvidersConfigError, match="text_embed"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("bad", [".inf", ".nan", "-.inf"])
def test_budget_inf_nan_rejected_from_yaml(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "p.yaml"
    lines = [
        "judge: {tier: api, provider: gemini_api, model: g, budget_usd: " + bad + "}",
        "text_embed: {tier: mock, provider: mock, dims: 8}",
        "video_embed: {tier: mock, provider: mock, dims: 8}",
        "ts_embed: {tier: mock, provider: mock, dims: 8}",
        "captioner: {tier: mock, provider: mock}",
        "router_llm: {tier: mock, provider: mock}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ProvidersConfigError, match="budget_usd"):
        load_providers_config(path)


# --- revisions
@pytest.mark.parametrize("task", EMBED_TASKS)
def test_local_embedder_requires_revision(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    raw[task] = {"tier": "local", "provider": "hf_local", "model": "m"}
    with pytest.raises(ProvidersConfigError, match="invariant 12"):
        _load(tmp_path, raw)
    raw[task]["revision"] = ""  # empty is not a sha either
    with pytest.raises(ProvidersConfigError, match="commit sha"):
        _load(tmp_path, raw)
    raw[task] = {"tier": "local", "provider": "hf_local", "model": "m", "revision": SHA}
    assert _load(tmp_path, raw).get(task).revision == SHA


@pytest.mark.parametrize("task", ["captioner", "router_llm", "judge"])
def test_local_non_embedder_revision_optional(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    raw[task] = {"tier": "local", "provider": "ollama", "model": "m"}
    assert _load(tmp_path, raw).get(task).revision is None


@pytest.mark.parametrize("provider", ["hf_local", "mlx_local"])
@pytest.mark.parametrize("revision", ["main", "v1.0", "ABCDEF1", "abc12", "g123456", "", SHA + "0"])
def test_sha_required_for_hf_and_mlx(tmp_path: Path, provider: str, revision: str) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": "local", "provider": provider, "model": "m", "revision": revision}
    with pytest.raises(ProvidersConfigError, match="commit sha"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("revision", ["abcdef1", "0123456", SHA])
def test_sha_accepted(tmp_path: Path, revision: str) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": "local", "provider": "hf_local", "model": "m", "revision": revision}
    assert _load(tmp_path, raw).captioner.revision == revision


def test_ollama_revision_free_form(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["router_llm"] = {"tier": "local", "provider": "ollama", "model": "m", "revision": "latest"}
    assert _load(tmp_path, raw).router_llm.revision == "latest"


# --- manifest identity
def test_manifest_identity_mock() -> None:
    conf = ProviderTaskConfig(tier=Tier.MOCK, provider="mock", dims=1024)
    assert conf.manifest_identity() == ("mock", "mock", "mock")


def test_manifest_identity_local() -> None:
    conf = ProviderTaskConfig(
        tier=Tier.LOCAL, provider="hf_local", model="org/m", revision=SHA, dims=1024
    )
    assert conf.manifest_identity() == ("hf_local", "org/m", SHA)
    ollama = ProviderTaskConfig(tier=Tier.LOCAL, provider="ollama", model="q")
    assert ollama.manifest_identity() == ("ollama", "q", None)


def test_api_requires_model() -> None:
    with pytest.raises(ValidationError, match="requires a model"):
        ProviderTaskConfig(tier=Tier.API, provider="gemini_api", budget_usd=1)
    with pytest.raises(ValidationError, match="requires a model"):
        ProviderTaskConfig(tier=Tier.API, provider="gemini_api", model="", budget_usd=1)
    ok = ProviderTaskConfig(tier=Tier.API, provider="gemini_api", model="g", budget_usd=1)
    assert ok.manifest_identity() == ("gemini_api", "g", None)


# --- loader errors
def test_load_errors_are_clear(tmp_path: Path) -> None:
    with pytest.raises(ProvidersConfigError, match="cannot read"):
        load_providers_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ProvidersConfigError, match="invalid YAML"):
        load_providers_config(bad)
    with pytest.raises(ProvidersConfigError, match="top level"):
        _load(tmp_path, ["a", "b"])


def test_duplicate_top_level_task_key_rejected(tmp_path: Path) -> None:
    text = REAL_PROVIDERS.read_text(encoding="utf-8") + "\njudge:\n  tier: mock\n  provider: mock\n"
    path = tmp_path / "dup.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ProvidersConfigError, match="duplicate key 'judge'"):
        load_providers_config(path)


def test_duplicate_nested_key_rejected(tmp_path: Path) -> None:
    path = tmp_path / "dup2.yaml"
    path.write_text(
        "judge: {tier: mock, provider: mock, tier: api}\n"
        "text_embed: {tier: mock, provider: mock, dims: 8}\n",
        encoding="utf-8",
    )
    with pytest.raises(ProvidersConfigError, match="duplicate key 'tier'"):
        load_providers_config(path)


# ------------------------------------------------------------------ layering (D-014)
def test_settings_imports_only_schemas_internally() -> None:
    source = Path(settings_module.__file__).read_text(encoding="utf-8")
    offenders: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            offenders += [
                a.name
                for a in node.names
                if a.name.split(".")[0] == "robosearch"
                and not (a.name == "robosearch.schemas" or a.name.startswith("robosearch.schemas."))
            ]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level > 0:
                offenders.append("." * node.level + module)
            elif module.split(".")[0] == "robosearch" and not (
                module == "robosearch.schemas" or module.startswith("robosearch.schemas.")
            ):
                offenders.append(module)
    assert offenders == []


# ------------------------------------------------------------------ R2: yaml, capability, extra
BASE_YAML = (
    "text_embed: {tier: mock, provider: mock, dims: 8}\n"
    "video_embed: {tier: mock, provider: mock, dims: 8}\n"
    "ts_embed: {tier: mock, provider: mock, dims: 8}\n"
    "captioner: {tier: mock, provider: mock}\n"
    "router_llm: {tier: mock, provider: mock}\n"
)


def _yaml(tmp_path: Path, text: str) -> ProvidersConfig:
    path = tmp_path / "p.yaml"
    path.write_text(text, encoding="utf-8")
    return load_providers_config(path)


def test_yaml_merge_keys_and_aliases_supported(tmp_path: Path) -> None:
    text = (
        "text_embed: &emb {tier: mock, provider: mock, dims: 1024}\n"
        "video_embed: {<<: *emb, dims: 512}\n"
        "ts_embed: {<<: *emb, dims: 256}\n"
        "captioner: &mock {tier: mock, provider: mock}\n"
        "router_llm: *mock\n"
        "judge: {<<: *mock, extra: {a: 1}}\n"
    )
    cfg = _yaml(tmp_path, text)
    assert cfg.router_llm == cfg.captioner  # plain alias
    assert cfg.judge.extra == {"a": 1}  # merge plus own key
    assert cfg.video_embed.dims == 512  # explicit key overrides the merged one
    assert cfg.video_embed.provider == "mock"


def test_yaml_helper_anchor_key_is_not_a_task(tmp_path: Path) -> None:
    text = "_mock: &mock {tier: mock, provider: mock}\n" + BASE_YAML + "judge: *mock\n"
    with pytest.raises(ProvidersConfigError, match="_mock"):
        _yaml(tmp_path, text)


def test_yaml_merge_override_is_not_a_duplicate(tmp_path: Path) -> None:
    text = (
        "text_embed: &base {tier: mock, provider: mock, dims: 8}\n"
        "video_embed: {<<: *base, dims: 16}\n"
        "ts_embed: {<<: *base, dims: 32}\n"
        "captioner: {tier: mock, provider: mock}\n"
        "router_llm: {tier: mock, provider: mock}\n"
        "judge: {tier: mock, provider: mock}\n"
    )
    cfg = _yaml(tmp_path, text)
    assert (cfg.text_embed.dims, cfg.video_embed.dims, cfg.ts_embed.dims) == (8, 16, 32)


def test_yaml_duplicates_still_rejected_next_to_merge(tmp_path: Path) -> None:
    text = (
        "text_embed: &base {tier: mock, provider: mock, dims: 8}\n"
        "video_embed: {<<: *base, dims: 16, dims: 17}\n"
    )
    with pytest.raises(ProvidersConfigError, match="duplicate key 'dims'"):
        _yaml(tmp_path, text + BASE_YAML.split("\n", 3)[3])


def test_yaml_duplicate_inside_anchor_rejected(tmp_path: Path) -> None:
    text = "text_embed: &base {tier: mock, provider: mock, dims: 8, dims: 9}\n"
    with pytest.raises(ProvidersConfigError, match="duplicate key 'dims'"):
        _yaml(tmp_path, text + BASE_YAML.split("\n", 1)[1])


def test_yaml_duplicate_deeply_nested_rejected(tmp_path: Path) -> None:
    text = BASE_YAML + "judge: {tier: mock, provider: mock, extra: {a: {b: 1, b: 2}}}\n"
    with pytest.raises(ProvidersConfigError, match="duplicate key 'b'"):
        _yaml(tmp_path, text)


def test_provider_tasks_matrix() -> None:
    assert PROVIDER_TASKS["mock"] == set(TASK_NAMES)
    assert PROVIDER_TASKS["hf_local"] == {
        "text_embed",
        "video_embed",
        "ts_embed",
        "captioner",
        "judge",
        "router_llm",
        "router_llm_fallback",
    }
    assert PROVIDER_TASKS["mlx_local"] == {
        "captioner",
        "judge",
        "router_llm",
        "router_llm_fallback",
        "text_embed",
        "er_baseline",
        "casp_gen",
    }
    assert PROVIDER_TASKS["ollama"] == {"captioner", "judge", "router_llm", "router_llm_fallback"}
    assert PROVIDER_TASKS["openai_api"] == {"captioner", "judge", "router_llm_fallback"}
    assert PROVIDER_TASKS["gemini_api"] == {
        "captioner",
        "judge",
        "router_llm_fallback",
        *ER_API_TASKS,
    }
    all_providers = {p for ps in PROVIDERS_BY_TIER.values() for p in ps}
    assert set(PROVIDER_TASKS) == all_providers


# ------------------------------------------------------------------ ER tasks (ADR-0023 D-6)
ER_API = ("er_bench", "er_judge", "er_annotate", "media_query", "er_agent")
# the ER rows present in the committed configs/providers.yaml (er_agent stays unconfigured)
ER_COMMITTED_TASKS = ("er_bench", "er_judge", "er_annotate", "media_query", "er_baseline")
ER_GEMINI_ROW: dict[str, Any] = {
    "tier": "api",
    "provider": "gemini_api",
    "model": "gemini-robotics-er-2-preview",
    "budget_usd": 45,
}
ER_BASELINE_ROW: dict[str, Any] = {
    "tier": "local",
    "provider": "mlx_local",
    "model": "mlx-community/Qwen2-VL-2B-Instruct-4bit",
    "revision": "01af461cdb9574acc09084a0ef94e216e142b085",
}


def test_er_task_catalogue() -> None:
    assert ER_API_TASKS == ER_API
    assert ER_LOCAL_TASKS == ("er_baseline",)
    assert set(ER_API_TASKS + ER_LOCAL_TASKS) <= set(OPTIONAL_TASK_NAMES)
    assert not set(ER_API_TASKS + ER_LOCAL_TASKS) & set(REQUIRED_TASK_NAMES)
    assert PROVIDER_TASKS["mock"] == set(TASK_NAMES)  # mock serves every ER task
    for provider in ("hf_local", "ollama", "openai_api"):
        assert not set(ER_API_TASKS + ER_LOCAL_TASKS) & PROVIDER_TASKS[provider], provider
    assert set(ER_API_TASKS) <= PROVIDER_TASKS["gemini_api"]
    assert "er_baseline" in PROVIDER_TASKS["mlx_local"]
    assert not set(ER_API_TASKS) & PROVIDER_TASKS["mlx_local"]
    assert "er_baseline" not in PROVIDER_TASKS["gemini_api"]


def test_existing_providers_yaml_loads_unchanged_and_er_tasks_are_optional(
    tmp_path: Path,
) -> None:
    """The ER rows are optional: the committed file carries them now (``er_agent`` excepted), and
    the same file without them still loads, with every ER attribute ``None``.
    (Name kept: it states the loader contract, which did not change.)"""
    import yaml

    committed = yaml.safe_load(REAL_PROVIDERS.read_text(encoding="utf-8"))
    assert set(committed) >= set(ER_COMMITTED_TASKS)
    cfg = load_providers_config(REAL_PROVIDERS)
    assert tuple(t for t in cfg.tasks() if t in REQUIRED_TASK_NAMES) == REQUIRED_TASK_NAMES
    optional = (*ER_API_TASKS, *ER_LOCAL_TASKS, "casp_gen")  # Phase 8 generator row is optional too
    stripped = {k: v for k, v in committed.items() if k not in optional}
    assert set(stripped) >= set(REQUIRED_TASK_NAMES)
    without = _load(tmp_path, stripped)
    for name in (*ER_API_TASKS, *ER_LOCAL_TASKS):
        assert getattr(without, name) is None
        assert name not in without.tasks()
        with pytest.raises(KeyError, match="not configured"):
            without.get(name)
    assert tuple(without.tasks()) == REQUIRED_TASK_NAMES
    for name in REQUIRED_TASK_NAMES:  # the required pins are unchanged by stripping
        assert without.get(name) == cfg.get(name)


@pytest.mark.parametrize("task", [*ER_API, "er_baseline"])
def test_er_tasks_accept_the_mock_tier(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    raw[task] = {"tier": "mock", "provider": "mock"}
    cfg = _load(tmp_path, raw)
    assert cfg.get(task).tier is Tier.MOCK
    assert task in cfg.tasks()
    assert cfg.get(task).manifest_identity() == ("mock", "mock", "mock")


@pytest.mark.parametrize("task", ER_API)
def test_er_api_tasks_use_gemini_with_a_budget(tmp_path: Path, task: str) -> None:
    raw = _valid_raw()
    raw[task] = dict(ER_GEMINI_ROW)
    cfg = _load(tmp_path, raw)
    row = cfg.get(task)
    assert row.tier is Tier.API and row.provider == "gemini_api" and row.budget_usd == 45
    assert row.effective_budget(5.0) == 5.0  # the global cap still wins


@pytest.mark.parametrize("task", ER_API)
def test_er_api_tasks_reject_missing_budget_other_providers_and_local(
    tmp_path: Path, task: str
) -> None:
    no_budget = {k: v for k, v in ER_GEMINI_ROW.items() if k != "budget_usd"}
    with pytest.raises(ProvidersConfigError, match="budget_usd"):
        _load(tmp_path, {**_valid_raw(), task: no_budget})
    with pytest.raises(ProvidersConfigError, match=rf"{task}.*cannot serve"):
        _load(tmp_path, {**_valid_raw(), task: {**ER_GEMINI_ROW, "provider": "openai_api"}})
    for provider in ("mlx_local", "hf_local", "ollama"):
        local = {"tier": "local", "provider": provider, "model": "m", "revision": SHA}
        with pytest.raises(ProvidersConfigError, match=rf"{task}"):
            _load(tmp_path, {**_valid_raw(), task: local})
    local_gemini = {**ER_GEMINI_ROW, "tier": "local"}
    with pytest.raises(ProvidersConfigError, match="not valid for tier"):
        _load(tmp_path, {**_valid_raw(), task: local_gemini})


def test_er_baseline_is_local_mlx_pinned_and_free(tmp_path: Path) -> None:
    cfg = _load(tmp_path, {**_valid_raw(), "er_baseline": dict(ER_BASELINE_ROW)})
    row = cfg.get("er_baseline")
    assert row.tier is Tier.LOCAL and row.provider == "mlx_local" and row.budget_usd is None
    assert row.effective_budget(5.0) == 0.0
    assert row.revision == ER_BASELINE_ROW["revision"]
    # no api tier, no budget, only mlx_local, and a pinned revision (partition slug, invariant 12)
    with pytest.raises(ProvidersConfigError, match="er_baseline"):
        _load(tmp_path, {**_valid_raw(), "er_baseline": dict(ER_GEMINI_ROW)})
    with pytest.raises(ProvidersConfigError, match="budget"):
        _load(tmp_path, {**_valid_raw(), "er_baseline": {**ER_BASELINE_ROW, "budget_usd": 1}})
    for provider in ("hf_local", "ollama"):
        with pytest.raises(ProvidersConfigError, match="er_baseline"):
            _load(
                tmp_path, {**_valid_raw(), "er_baseline": {**ER_BASELINE_ROW, "provider": provider}}
            )
    no_pin = {k: v for k, v in ER_BASELINE_ROW.items() if k != "revision"}
    with pytest.raises(ProvidersConfigError, match="revision"):
        _load(tmp_path, {**_valid_raw(), "er_baseline": no_pin})


def test_er_rows_do_not_loosen_existing_policies(tmp_path: Path) -> None:
    raw = {**_valid_raw(), **{t: dict(ER_GEMINI_ROW) for t in ER_API}}
    raw["er_baseline"] = dict(ER_BASELINE_ROW)
    cfg = _load(tmp_path, raw)
    assert set(cfg.tasks()) == set(REQUIRED_TASK_NAMES) | set(ER_API) | {"er_baseline"}
    for task in ("text_embed", "video_embed", "ts_embed"):  # index embeddings never api
        broken = {**raw, task: {**ER_GEMINI_ROW, "provider": "gemini_api"}}
        with pytest.raises(ProvidersConfigError):
            _load(tmp_path, broken)
    with pytest.raises(ProvidersConfigError, match="router_llm"):
        _load(tmp_path, {**raw, "router_llm": dict(ER_GEMINI_ROW)})
    judge_api = {**raw, "judge": {**ER_GEMINI_ROW, "model": "g"}}  # existing judge allowlist
    assert _load(tmp_path, judge_api).judge.tier is Tier.API


@pytest.mark.parametrize("task", [*ER_API, "er_baseline"])
def test_require_api_allowed_knows_the_er_tasks(task: str) -> None:
    with pytest.raises(ApiNotAllowedError):
        Settings(allow_api=False).require_api_allowed(task)
    Settings(allow_api=True).require_api_allowed(task)  # a flag-gated policy check only
    with pytest.raises(ValueError, match="unknown provider task"):
        Settings(allow_api=True).require_api_allowed("er_other")


@pytest.mark.parametrize(
    ("task", "provider"),
    [
        ("video_embed", "ollama"),
        ("video_embed", "mlx_local"),
        ("ts_embed", "mlx_local"),
        ("ts_embed", "ollama"),
        ("text_embed", "ollama"),
        ("captioner", "mock-not-a-provider"),
    ],
)
def test_provider_cannot_serve_task(tmp_path: Path, task: str, provider: str) -> None:
    raw = _valid_raw()
    raw[task] = {"tier": "local", "provider": provider, "model": "m", "revision": SHA}
    with pytest.raises(ProvidersConfigError, match=r"not valid for tier|cannot serve"):
        _load(tmp_path, raw)


def test_capability_mismatch_message(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["video_embed"] = {"tier": "local", "provider": "ollama", "model": "m", "revision": "v1"}
    with pytest.raises(ProvidersConfigError, match=r"video_embed.*cannot serve"):
        _load(tmp_path, raw)


def test_capability_allowed_pairs(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["text_embed"] = {"tier": "local", "provider": "mlx_local", "model": "m", "revision": SHA}
    raw["video_embed"] = {"tier": "local", "provider": "hf_local", "model": "m", "revision": SHA}
    raw["router_llm"] = {"tier": "local", "provider": "ollama", "model": "m"}
    raw["judge"] = {"tier": "api", "provider": "openai_api", "model": "m", "budget_usd": 1}
    assert _load(tmp_path, raw).text_embed.provider == "mlx_local"


def test_api_provider_cannot_serve_router_primary_or_embed(tmp_path: Path) -> None:
    raw = _valid_raw()
    raw["router_llm"] = {"tier": "api", "provider": "gemini_api", "model": "g", "budget_usd": 1}
    with pytest.raises(ProvidersConfigError):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "API_KEY",
        "apikey",
        "auth_token",
        "access_token",
        "client_secret",
        "password",
        "db_passwd",
        "x-api-key",
        "openai_key",
        "nested",
    ],
)
def test_extra_rejects_secret_looking_keys(tmp_path: Path, key: str) -> None:
    raw = _valid_raw()
    value: Any = {"deep": {"api_key": "x"}} if key == "nested" else "sk-123"
    extra: dict[str, Any] = {key: value} if key != "nested" else {"outer": [value]}
    raw["captioner"] = {"tier": "mock", "provider": "mock", "extra": extra}
    with pytest.raises(ProvidersConfigError, match="credentials"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("key", ["max_tokens", "keyframe_stride", "temperature", "seed", "num_ctx"])
def test_extra_allows_ordinary_keys(tmp_path: Path, key: str) -> None:
    raw = _valid_raw()
    raw["captioner"] = {"tier": "mock", "provider": "mock", "extra": {key: 1}}
    assert _load(tmp_path, raw).captioner.extra == {key: 1}


def test_effective_budget_is_min_of_task_and_global() -> None:
    api = ProviderTaskConfig(tier=Tier.API, provider="gemini_api", model="g", budget_usd=3)
    assert api.effective_budget(5.0) == 3.0
    assert api.effective_budget(2.0) == 2.0
    assert api.effective_budget(0.0) == 0.0
    mock = ProviderTaskConfig(tier=Tier.MOCK, provider="mock")
    assert mock.effective_budget(5.0) == 0.0


# ------------------------------------------------------------------ optional services (Phase 5)
_SERVICE_SECRETS = (
    "ROBOSEARCH_S3_ACCESS_KEY_ID",
    "ROBOSEARCH_S3_SECRET_ACCESS_KEY",
    "ROBOSEARCH_CLICKHOUSE_PASSWORD",
)


def test_service_defaults_are_local_and_off(tmp_path: Path) -> None:
    s = Settings(data_dir=tmp_path)
    assert s.lake_uri is None
    assert s.lake_root_uri == (s.data_dir / "lake").as_uri()
    assert s.allow_remote_services is False
    assert s.s3_endpoint_url is None
    assert s.s3_region == "us-east-1"
    assert s.vespa_url == "http://127.0.0.1:8080"
    assert s.vespa_config_url == "http://127.0.0.1:19071"
    assert s.clickhouse_url == "http://127.0.0.1:8123"
    assert s.clickhouse_database == "robosearch"
    assert s.clickhouse_user is None
    assert s.log_sink is LogSinkKind.NONE
    assert s.s3_access_key_id is None
    assert s.clickhouse_password is None
    assert s.dagster_home == s.data_dir / "dagster"
    assert s.jax_cache_dir == s.data_dir / ".cache" / "jax"


def test_service_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    values = {
        "LAKE_URI": "s3://bucket/lake",
        "S3_ENDPOINT_URL": "http://localhost:8333/",
        "S3_REGION": "eu-west-1",
        "VESPA_URL": "http://[::1]:9000",
        "VESPA_CONFIG_URL": "http://127.0.0.2:19071",
        "CLICKHOUSE_URL": "https://localhost",
        "CLICKHOUSE_DATABASE": "other_db",
        "CLICKHOUSE_USER": "alice",
        "LOG_SINK": "clickhouse",
    }
    for name, value in values.items():
        monkeypatch.setenv(f"ROBOSEARCH_{name}", value)
    s = Settings()
    assert s.lake_uri == s.lake_root_uri == "s3://bucket/lake"
    assert s.s3_endpoint_url == "http://localhost:8333"  # trailing slash removed
    assert s.s3_region == "eu-west-1"
    assert s.vespa_url == "http://[::1]:9000"
    assert s.vespa_config_url == "http://127.0.0.2:19071"
    assert s.clickhouse_url == "https://localhost"
    assert s.clickhouse_database == "other_db"
    assert s.log_sink is LogSinkKind.CLICKHOUSE
    assert s.clickhouse_client_options() == {
        "host": "localhost",
        "port": 8443,
        "secure": True,
        "database": "other_db",
        "username": "alice",
        "password": "",
    }


@pytest.mark.parametrize(
    "field", ["s3_endpoint_url", "vespa_url", "vespa_config_url", "clickhouse_url"]
)
@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:8080",
        "http://example.com",
        "http://localhost.example.com",
        "http://0.0.0.0:8080",
    ],
)
def test_non_loopback_service_needs_explicit_opt_in(field: str, url: str) -> None:
    with pytest.raises(ValidationError, match="ROBOSEARCH_ALLOW_REMOTE_SERVICES"):
        Settings(**{field: url})
    assert getattr(Settings(allow_remote_services=True, **{field: url}), field) == url


@pytest.mark.parametrize(
    "url",
    [
        "ftp://127.0.0.1",
        "127.0.0.1:8080",
        "http://",
        "http://user:hunter2pw@127.0.0.1:8123",
        "http://hunter2pw@127.0.0.1",
        "http://127.0.0.1:8123/db",
        "http://127.0.0.1:8123?password=hunter2pw",
        "http://127.0.0.1:8123#hunter2pw",
        "http://127.0.0.1:notaport",
        "http://127.0.0.1 :80",
    ],
)
def test_bad_service_url_is_refused_without_echoing_it(url: str) -> None:
    for allow_remote in (False, True):
        with pytest.raises(ValidationError) as excinfo:
            Settings(clickhouse_url=url, allow_remote_services=allow_remote)
        assert "hunter2pw" not in str(excinfo.value)


@pytest.mark.parametrize(
    "uri",
    [
        "s3://AKIAEXAMPLE:hunter2pw@bucket/prefix",
        "s3://hunter2pw@bucket/prefix",
        "s3://bucket/prefix?X-Amz-Signature=hunter2pw",
        "s3://bucket/prefix#hunter2pw",
        "https://user:hunter2pw@host/lake",
        "s3://bucket/hunter2pw with space",
    ],
)
def test_bad_lake_uri_is_refused_without_echoing_it(
    uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValidationError) as excinfo:
        Settings(lake_uri=uri, s3_endpoint_url="http://127.0.0.1:8333")
    assert "hunter2pw" not in str(excinfo.value)
    assert "lake_uri" in str(excinfo.value)
    monkeypatch.setenv("ROBOSEARCH_LAKE_URI", uri)
    with pytest.raises(ValidationError) as from_env:
        Settings()
    assert "hunter2pw" not in str(from_env.value)


@pytest.mark.parametrize("uri", ["gs://bucket/lake", "bucket/lake", "s3://", "file://relative/x"])
def test_lake_uri_must_be_file_or_s3(uri: str) -> None:
    with pytest.raises(ValidationError):
        Settings(lake_uri=uri, s3_endpoint_url="http://127.0.0.1:8333")


def test_s3_lake_never_defaults_to_a_cloud_endpoint() -> None:
    with pytest.raises(ValidationError, match="ROBOSEARCH_S3_ENDPOINT_URL"):
        Settings(lake_uri="s3://bucket/lake")
    with pytest.raises(ServiceConfigError):
        Settings().s3_storage_options()
    file_lake = Settings(lake_uri="file:///somewhere/lake")
    assert file_lake.lake_root_uri == "file:///somewhere/lake"


def test_s3_options_are_anonymous_unless_both_keys_are_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "aws-must-not-be-used")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-must-not-be-used")
    anon = Settings(s3_endpoint_url="http://127.0.0.1:8333").s3_storage_options()
    assert anon == {
        "anon": True,
        "client_kwargs": {"endpoint_url": "http://127.0.0.1:8333", "region_name": "us-east-1"},
        "use_listings_cache": False,
    }
    for name in _SERVICE_SECRETS[:2]:
        monkeypatch.setenv(name, "")
    assert Settings().s3_access_key_id is None  # empty = unset
    monkeypatch.setenv(_SERVICE_SECRETS[0], "ak-value")
    with pytest.raises(ValidationError, match="both S3 credential"):
        Settings()
    monkeypatch.setenv(_SERVICE_SECRETS[1], "sk-value")
    keyed = Settings(s3_endpoint_url="http://127.0.0.1:8333").s3_storage_options()
    assert (keyed["anon"], keyed["key"], keyed["secret"]) == (False, "ak-value", "sk-value")


def test_clickhouse_options_need_a_user(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ServiceConfigError, match="ROBOSEARCH_CLICKHOUSE_USER"):
        Settings().clickhouse_client_options()
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_USER", "bob")
    monkeypatch.setenv("ROBOSEARCH_CLICKHOUSE_PASSWORD", "pw-value")
    options = Settings().clickhouse_client_options()
    assert (options["username"], options["password"], options["port"]) == ("bob", "pw-value", 8123)


def test_service_secrets_never_leak_or_get_exported(monkeypatch: pytest.MonkeyPatch) -> None:
    secrets = {name: f"very-secret-{i}" for i, name in enumerate(_SERVICE_SECRETS)}
    init: dict[str, Any] = {**secrets, "clickhouse_user": "bob"}
    s = override_settings(**init)
    dumps = (repr(s), str(s), s.model_dump_json(), json.dumps(s.model_dump(mode="json")))
    for value in secrets.values():
        assert all(value not in text for text in dumps)
        assert value not in os.environ.values()
    for name in _SERVICE_SECRETS:
        assert name not in os.environ
    assert os.environ["ROBOSEARCH_CLICKHOUSE_USER"] == "bob"  # non-secret: exported
    # a validation error raised while secrets are present does not print them
    for name, value in secrets.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError) as excinfo:
        Settings(vespa_url="http://example.com")
    assert all(value not in str(excinfo.value) for value in secrets.values())


def test_log_sink_values() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"log_sink": "kafka"})
    with pytest.raises(ValidationError):
        Settings(clickhouse_database="a-b")
