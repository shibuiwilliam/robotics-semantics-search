"""The in-process transport (``api/inprocess.py``) under the REAL simulator and the real default
wiring (mock-tier embedders, DTW on, LTR enabled without a model), then ``robosearch simulate``
over the logs it left."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from robosearch.api.inprocess import BASE_URL, open_transport
from robosearch.cli import app
from robosearch.ltr.simulation import (
    SimulationSetup,
    SimulatorConfig,
    build_setup,
    load_session_manifest,
    main,
)
from robosearch.settings import Settings
from tests.unit.ltr.test_simulation_support import build_index, plan_of, sim_config, table

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


def _builder(
    settings: Settings, config: SimulatorConfig, eta_true: float | None, run_id: str | None
) -> SimulationSetup:
    return build_setup(settings, config, eta_true, run_id, table=table(), plan_of=plan_of)


def test_the_transport_is_the_real_api_on_a_loopback_url(tmp_path: Path) -> None:
    settings = build_index(tmp_path)
    assert BASE_URL == "http://127.0.0.1:8000"
    with open_transport(settings, "default") as client:
        health = client.get("/v1/health").json()
    assert health["status"] == "ok"
    assert health["serving"]["reranker"]["kind"] == "ltr"  # LTR is enabled even without a model
    assert health["serving"]["logger"]["enabled"] is True
    assert health["serving"]["feedback"]["usable_for_training"] is True
    with open_transport(settings, "absent") as client:
        assert client.get("/v1/health").status_code == 503


def test_a_simulated_session_runs_through_it_and_the_cli_verifies_the_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = build_index(tmp_path)
    config = tmp_path / "simulator.yaml"
    values = sim_config(feedback={"sessions_per_profile": 8}, swap={"impressions": 5})
    config.write_text(
        yaml.safe_dump(values.model_dump(mode="json")),  # pyright: ignore[reportUnknownMemberType]
        encoding="utf-8",
    )
    command = ["--config", str(config), "run", "--run-id", "cli", "--streams", "feedback"]
    code = main(command, open_transport=open_transport, settings=settings, setup_builder=_builder)
    summary = json.loads(capsys.readouterr().out)
    assert code == 0, summary
    assert summary["status"] == "complete" and summary["verification"]["ok"] is True
    assert load_session_manifest(settings.data_dir / "reports/p4/sim/cli").status == "complete"

    runner = CliRunner()
    base = ["--data-dir", str(settings.data_dir), "simulate"]
    verify = runner.invoke(app, [*base, "verify", "--run-id", "cli", "--config", str(config)])
    assert verify.exit_code == 0, verify.output
    checked = json.loads(verify.stdout)["verification"]
    assert checked["ok"] is True and checked["orphan_events"] == 0
    # no swap session was run: the fit is unusable, status 3
    fit = runner.invoke(app, [*base, "fit-eta", "--run-id", "cli", "--config", str(config)])
    assert fit.exit_code == 3, fit.output
    missing = runner.invoke(app, [*base, "verify", "--run-id", "never", "--config", str(config)])
    assert missing.exit_code == 1 and str(tmp_path) not in missing.output
