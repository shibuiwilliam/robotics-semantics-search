"""ADR-0015: the Pass 1 run manifest is bound to the lake of the settings given to ``run_pass1``,
not to the process-wide ones. No episode is simulated."""

from __future__ import annotations

from pathlib import Path

import pytest

from robosearch.schemas import uri_from_local_path
from robosearch.settings import Settings, get_settings
from robosearch.sim import pass1_physics
from robosearch.sim.pass1_physics import Pass1Config, run_pass1
from robosearch.storage.run_manifest import ConfigMismatchError, lake_identity, read_run_summary

pytestmark = pytest.mark.unit

CONFIG = Pass1Config(n_episodes=2, workers=0)


@pytest.fixture(autouse=True)
def no_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    def drive(*_: object) -> None:
        return None

    monkeypatch.setattr(pass1_physics, "_drive", drive)


def _settings(tmp_path: Path, lake: str | None) -> Settings:
    uri = None if lake is None else uri_from_local_path(tmp_path / lake)
    return Settings(data_dir=tmp_path / "data", lake_uri=uri)


def test_a_new_run_records_the_lake_of_the_given_settings(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "other-lake")
    assert lake_identity(get_settings()) is None
    run_pass1(CONFIG, run_id="r1", settings=settings)
    meta = read_run_summary(settings.runs_dir / "r1").meta
    assert meta.lake_sha256 == lake_identity(settings) is not None


def test_resuming_checks_the_lake_of_the_given_settings(tmp_path: Path) -> None:
    settings = _settings(tmp_path, "other-lake")
    run_pass1(CONFIG, run_id="r1", settings=settings)
    run_pass1(CONFIG, run_id="r1", settings=settings)  # same lake: resumes
    for other in (_settings(tmp_path, "third-lake"), _settings(tmp_path, None)):
        with pytest.raises(ConfigMismatchError, match="another data lake"):
            run_pass1(CONFIG, run_id="r1", settings=other)


def test_the_default_lake_leaves_the_manifest_without_a_lake(tmp_path: Path) -> None:
    settings = _settings(tmp_path, None)
    run_pass1(CONFIG, run_id="r2", settings=settings)
    assert read_run_summary(settings.runs_dir / "r2").meta.lake_sha256 is None
