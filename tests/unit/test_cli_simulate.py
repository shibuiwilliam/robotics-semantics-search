"""``robosearch simulate run|fit-eta|verify`` (PLAN.md P4-08): the wiring of the simulator to the
in-process API.

The harness (``robosearch.ltr.simulation``) is replaced by a fake imported through a recording
finder, so the test sees ``OMP_NUM_THREADS`` at the moment it is IMPORTED. The real harness over
the real transport runs in ``tests/unit/api/test_inprocess_transport.py``.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli import app
from robosearch.settings import Settings

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

runner = CliRunner()
FAKE_NAME = "robosearch.ltr.simulation"


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    """The commands pin OMP_NUM_THREADS in ``os.environ``: undo it."""
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


class FakeSimulator:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.omp_at_import: list[str | None] = []
        self.main: Callable[[Sequence[str]], int] = lambda argv: 0


class _Loader(importlib.abc.Loader):
    def __init__(self, fake: FakeSimulator) -> None:
        self._fake = fake

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType | None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        fake = self._fake

        def main(argv: Sequence[str] | None = None, **kwargs: Any) -> int:
            fake.calls.append((list(argv or []), kwargs))
            return fake.main(list(argv or []))

        module.main = main  # type: ignore[attr-defined]


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, fake: FakeSimulator) -> None:
        self._fake = fake

    def find_spec(
        self, fullname: str, path: object = None, target: object = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != FAKE_NAME:
            return None
        self._fake.omp_at_import.append(os.environ.get("OMP_NUM_THREADS"))
        return importlib.util.spec_from_loader(fullname, _Loader(self._fake))


@pytest.fixture
def simulator(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSimulator]:
    import robosearch.ltr as ltr_package

    fake = FakeSimulator()
    original_module = sys.modules.pop(FAKE_NAME, None)
    original_attr = getattr(ltr_package, "simulation", None)
    monkeypatch.setattr(sys, "meta_path", [_Finder(fake), *sys.meta_path])
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    try:
        yield fake
    finally:
        sys.modules.pop(FAKE_NAME, None)
        if original_module is not None:
            sys.modules[FAKE_NAME] = original_module
        if original_attr is not None:
            ltr_package.simulation = original_attr  # type: ignore[attr-defined]
        elif hasattr(ltr_package, "simulation"):
            del ltr_package.simulation  # type: ignore[attr-defined]


def test_run_injects_the_in_process_transport_after_pinning_omp(
    simulator: FakeSimulator, tmp_path: Path
) -> None:
    data = tmp_path / "elsewhere"
    result = runner.invoke(app, ["--data-dir", str(data), "simulate", "run"])
    assert result.exit_code == 0, result.output
    assert simulator.omp_at_import == ["1"]
    [(argv, kwargs)] = simulator.calls
    assert argv == ["run"]
    from robosearch.api.inprocess import open_transport

    assert kwargs["open_transport"] is open_transport
    settings = kwargs["settings"]
    assert isinstance(settings, Settings) and settings.data_dir == data.resolve()
    assert "heavy_lock.py" in result.stderr


def test_run_passes_every_option(simulator: FakeSimulator, tmp_path: Path) -> None:
    config = tmp_path / "simulator.yaml"
    config.write_text("version: 1\n", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "simulate",
            "run",
            "--config",
            str(config),
            "--run-id",
            "r1",
            "--eta-true",
            "0.5",
            "--streams",
            "swap",
            "--corpus",
            "bench-small",
            "--index-name",
            "small",
            "--seed",
            "3",
            "--feedback-sessions",
            "5",
            "--swap-impressions",
            "7",
            "--no-verify",
        ],
    )
    assert result.exit_code == 0, result.output
    assert simulator.calls[0][0] == [
        "--config",
        str(config),
        "run",
        "--run-id",
        "r1",
        "--eta-true",
        "0.5",
        "--streams",
        "swap",
        "--corpus",
        "bench-small",
        "--index-name",
        "small",
        "--seed",
        "3",
        "--feedback-sessions",
        "5",
        "--swap-impressions",
        "7",
        "--no-verify",
    ]
    assert "--transport" not in simulator.calls[0][0]


@pytest.mark.parametrize("command", ["fit-eta", "verify"])
def test_the_report_commands(simulator: FakeSimulator, command: str) -> None:
    result = runner.invoke(app, ["simulate", command, "--run-id", "r1"])
    assert result.exit_code == 0, result.output
    assert simulator.calls[0][0] == [command, "--run-id", "r1"]
    assert simulator.omp_at_import == ["1"]
    assert runner.invoke(app, ["simulate", command]).exit_code == 2  # --run-id is required


@pytest.mark.parametrize("code", [0, 1, 2, 3])
def test_the_exit_status_of_the_harness_is_passed_on(simulator: FakeSimulator, code: int) -> None:
    simulator.main = lambda argv: code
    result = runner.invoke(app, ["simulate", "run"])
    assert result.exit_code == code, result.output
    if code == 1:
        assert "error: simulate run finished with status 1" in result.stderr
    if code == 3:
        assert "eta" in result.stderr


@pytest.mark.parametrize(("raised", "code"), [(2, 2), (5, 1), ("boom", 1)])
def test_a_system_exit_of_the_parser_is_mapped(
    simulator: FakeSimulator, raised: int | str, code: int
) -> None:
    def leave(argv: Sequence[str]) -> int:
        raise SystemExit(raised)

    simulator.main = leave
    assert runner.invoke(app, ["simulate", "verify", "--run-id", "x"]).exit_code == code


def test_the_summary_is_printed_without_absolute_paths(simulator: FakeSimulator) -> None:
    def speak(argv: Sequence[str]) -> int:
        print(json.dumps({"run_id": "r1", "problem": "cannot read /Users/me/secret/x.parquet"}))
        return 0

    simulator.main = speak
    result = runner.invoke(app, ["simulate", "verify", "--run-id", "r1"])
    assert result.exit_code == 0
    assert "/Users/me" not in result.stdout and json.loads(result.stdout)["run_id"] == "r1"


@pytest.mark.parametrize(("queries", "code"), [(0, 1), (3, 0)])
def test_a_verification_that_checked_nothing_is_a_failure(
    simulator: FakeSimulator, queries: int, code: int
) -> None:
    def vacuous(argv: Sequence[str]) -> int:
        check = {"ok": True, "feedback_queries": queries, "swap_queries": 0}
        print(json.dumps({"verification": check}, indent=1))
        return 0

    simulator.main = vacuous
    result = runner.invoke(app, ["simulate", "verify", "--run-id", "r1"])
    assert result.exit_code == code, result.output


def test_an_unsafe_index_name_is_a_usage_error(simulator: FakeSimulator) -> None:
    result = runner.invoke(app, ["simulate", "run", "--index-name", "../x"])
    assert result.exit_code == 2 and simulator.calls == []


def test_help_documents_the_commands_and_options() -> None:
    listed = runner.invoke(app, ["simulate", "--help"]).stdout
    for command in ("run", "fit-eta", "verify"):
        assert command in listed
    out = runner.invoke(app, ["simulate", "run", "--help"], env={"COLUMNS": "200"}).stdout
    for option in ("--run-id", "--eta-true", "--streams", "--feedback-sessions", "--no-verify"):
        assert option in out
