"""Shared helpers of the orchestration unit tests: a config, a fake stage runner and an isolated
environment (decoy ``HOME``, restored ``DAGSTER_*`` / ``ROBOSEARCH_*`` variables)."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from robosearch.orchestration.config import OrchestrationConfig
from robosearch.orchestration.stages import CommandResult
from robosearch.settings import clear_settings_cache

DAGSTER_VARS = ("DAGSTER_HOME", "DAGSTER_DISABLE_TELEMETRY", "DAGSTER_REDACT_USER_CODE_ERRORS")


def make_config(**overrides: object) -> OrchestrationConfig:
    raw: dict[str, object] = {
        "run_id": "orch-unit",
        "pass1": {"config": "configs/sim/pass1/smoke.yaml", "episodes": 4, "seed": 1},
        "pass2": {"max_render": 1},
        "index": {"index_name": "orch-unit-index"},
        "schedule": {"cron": "0 3 * * *", "timezone": "UTC"},
        "heavy_lock_timeout_sec": 5.0,
    }
    raw.update(overrides)
    return OrchestrationConfig.model_validate(raw)


@dataclass
class Call:
    argv: list[str]
    env: dict[str, str]
    pass_fds: tuple[int, ...]

    @property
    def command(self) -> str:
        """The CLI command of the call: the token after the two global options."""
        return self.argv[self.argv.index("--workers") + 2]


@dataclass
class FakeRunner:
    """Stands in for ``stages.run_command``: records the calls, answers per stage."""

    results: dict[str, CommandResult] = field(default_factory=lambda: {})
    raises: dict[str, BaseException] = field(default_factory=lambda: {})
    probe: Callable[[Call], None] | None = None
    calls: list[Call] = field(default_factory=lambda: [])

    def __call__(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str],
        pass_fds: Sequence[int] = (),
        echo: Callable[[str], None] | None = None,
    ) -> CommandResult:
        call = Call(list(argv), dict(env), tuple(pass_fds))
        self.calls.append(call)
        if self.probe is not None:
            self.probe(call)
        if call.command in self.raises:
            raise self.raises[call.command]
        return self.results.get(call.command, CommandResult(0, (f"{call.command} done",)))

    @property
    def commands(self) -> list[str]:
        return [c.command for c in self.calls]


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A decoy ``HOME`` plus full restoration of the variables the runner exports. Returns the
    decoy home."""
    before = dict(os.environ)
    home = tmp_path / "decoy-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in DAGSTER_VARS:
        monkeypatch.delenv(name, raising=False)
    try:
        yield home
    finally:
        for name in DAGSTER_VARS:
            if name in before:
                os.environ[name] = before[name]
            else:
                os.environ.pop(name, None)
        for name in [k for k in os.environ if k.startswith("ROBOSEARCH_") and k not in before]:
            del os.environ[name]
        clear_settings_cache()


def python_argv(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def pid_gone(pid: int, *, timeout: float) -> bool:
    """Whether ``pid`` no longer exists, waiting up to ``timeout`` (a just-killed orphan stays a
    zombie for a moment, so a little slack is always given)."""
    deadline = time.monotonic() + max(timeout, 0.5)
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def wait_for_file(path: Path, *, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not (path.is_file() and path.stat().st_size > 0):
        assert time.monotonic() < deadline, f"{path.name} was never written"
        time.sleep(0.02)


def tree_bytes(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def files_containing(root: Path, needles: Sequence[str]) -> list[tuple[str, str]]:
    """``(file, needle)`` for every file below ``root`` holding one of ``needles``."""
    hits: list[tuple[str, str]] = []
    for name, data in tree_bytes(root).items():
        hits.extend((name, needle) for needle in needles if needle.encode("utf-8") in data)
    return hits
