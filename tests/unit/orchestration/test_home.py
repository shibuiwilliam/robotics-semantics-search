"""``DAGSTER_HOME`` preparation: telemetry off before any instance exists (ADR-0017)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

from robosearch.orchestration.home import DagsterHomeError, prepare_dagster_home
from robosearch.settings import Settings
from tests.unit.orchestration.support import DAGSTER_VARS, isolated_env

pytestmark = pytest.mark.unit

__all__ = ["isolated_env"]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data")


def test_a_new_home_gets_the_yaml_and_the_variables(isolated_env: Path, settings: Settings) -> None:
    home = prepare_dagster_home(settings)
    assert home == settings.dagster_home == settings.data_dir / "dagster"
    written = yaml.safe_load((home / "dagster.yaml").read_text(encoding="utf-8"))
    assert written["telemetry"] == {"enabled": False}
    assert written["nux"] == {"enabled": False}
    # compute logs would persist raw stderr (tracebacks with absolute paths): off (invariant 14)
    assert written["compute_logs"]["class"] == "NoOpComputeLogManager"
    assert os.environ["DAGSTER_HOME"] == str(home)
    assert os.environ["DAGSTER_DISABLE_TELEMETRY"] == "1"
    assert os.environ["DAGSTER_REDACT_USER_CODE_ERRORS"] == "1"
    assert sorted(p.name for p in home.iterdir()) == ["dagster.yaml"]
    assert list(isolated_env.iterdir()) == []


def test_preparing_twice_changes_nothing(isolated_env: Path, settings: Settings) -> None:
    path = prepare_dagster_home(settings) / "dagster.yaml"
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    prepare_dagster_home(settings)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


NOOP = (
    "compute_logs:\n  module: dagster._core.storage.noop_compute_log_manager\n"
    "  class: NoOpComputeLogManager\n"
)
OFF = "telemetry:\n  enabled: false\n"


@pytest.mark.parametrize(
    "text",
    [
        OFF,  # compute logs default to files holding raw stderr, absolute paths included
        OFF + "compute_logs:\n  module: dagster._core.storage.local_compute_log_manager\n"
        "  class: LocalComputeLogManager\n  config:\n    base_dir: logs\n",
        OFF + "compute_logs:\n  class: NoOpComputeLogManager\n",
        OFF + "compute_logs:\n  module: mine.logs\n  class: NoOpComputeLogManager\n",
        OFF + "compute_logs: false\n",
        NOOP,  # telemetry not disabled
    ],
)
def test_a_file_that_would_store_compute_logs_is_refused_and_told_what_to_add(
    isolated_env: Path, settings: Settings, text: str
) -> None:
    path = settings.dagster_home / "dagster.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DagsterHomeError) as refused:
        prepare_dagster_home(settings)
    message = str(refused.value)
    for needed in (
        "telemetry",
        "enabled: false",
        "compute_logs",
        "module: dagster._core.storage.noop_compute_log_manager",
        "class: NoOpComputeLogManager",
    ):
        assert needed in message, message
    assert str(settings.data_dir) not in message
    assert path.read_text(encoding="utf-8") == text


def test_an_existing_compliant_file_is_kept_as_it_is(
    isolated_env: Path, settings: Settings
) -> None:
    path = settings.dagster_home / "dagster.yaml"
    path.parent.mkdir(parents=True)
    text = "# mine\n" + OFF + NOOP + "run_monitoring:\n  enabled: true\n"
    path.write_text(text, encoding="utf-8")
    prepare_dagster_home(settings)
    assert path.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    "text",
    [
        "",
        "nux:\n  enabled: false\n",
        "telemetry:\n  enabled: true\n",
        "telemetry: {}\n",
        "telemetry:\n  enabled: 'false'\n",
        "telemetry:\n  enabled: 0\n",
        "telemetry: false\n",
        "- telemetry\n",
        "telemetry: [\n",
    ],
)
@pytest.mark.parametrize("name", ["dagster.yaml", "dagster.yml"])
def test_a_file_that_does_not_disable_telemetry_is_refused_and_not_edited(
    isolated_env: Path, settings: Settings, text: str, name: str
) -> None:
    path = settings.dagster_home / name
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DagsterHomeError, match="telemetry") as refused:
        prepare_dagster_home(settings)
    assert str(settings.data_dir) not in str(refused.value)
    assert path.read_text(encoding="utf-8") == text
    assert sorted(p.name for p in path.parent.iterdir()) == [name]
    assert not any(v in os.environ for v in DAGSTER_VARS)
