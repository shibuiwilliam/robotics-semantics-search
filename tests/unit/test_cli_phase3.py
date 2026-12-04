"""Phase 3 options of ``robosearch serve`` (P3-10): LTR models, feature log, DTW prewarm.

``serve --check`` runs the real app lifespan over a tiny mock-tier index with real exported LTR
models behind real promoted pointers (ADR-0013 D-7); the long-running server itself is replaced by
a recording fake ``uvicorn.run``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig
from robosearch.cli import app
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.ltr.promotion import RRF_ONLY_REASON
from robosearch.ltr.ranker import model_version_of
from robosearch.schemas import uri_from_local_path
from robosearch.settings import Settings, clear_settings_cache, get_settings
from tests.integration.contract_support import make_doc
from tests.unit.api.phase3_support import (
    PROVIDERS_YAML,
    SCENE,
    SENSOR,
    TRAINING,
    demotion,
    export,
    mock_manifest,
    model_block,
    point,
    previous_of,
    promote,
    start_experiment,
    trained_model,
)

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("_restore_environ")]

runner = CliRunner()


@pytest.fixture
def _restore_environ(_hermetic_environment: None) -> Iterator[None]:
    before = dict(os.environ)
    try:
        yield
    finally:
        for key in [k for k in os.environ if k not in before and k != "PYTEST_CURRENT_TEST"]:
            del os.environ[key]
        os.environ.update(before)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers))
    clear_settings_cache()
    current = get_settings()
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(current.index_dir / "default"), mock_manifest(), create=True
    )
    assert backend.feed([make_doc(i, episode=i) for i in range(4)]).n_failed == 0
    backend.close()
    return current


def check_json(*extra: str) -> dict[str, Any]:
    result = runner.invoke(app, ["serve", "--check", "--json", *extra])
    assert result.exit_code == 0, result.output
    body: dict[str, Any] = json.loads(result.stdout)
    return body


def modes(body: dict[str, Any]) -> dict[str, str | None]:
    return {m["profile"]: m["model_version"] for m in body["serving"]["reranker"]["profiles"]}


def test_serve_check_prints_the_reranker_mode_per_profile(settings: Settings) -> None:
    promote(settings, SENSOR)
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    version = model_version_of(trained_model(SENSOR))
    assert "reranker LTRReranker" in result.stdout
    assert f"{SENSOR.value}={version}" in result.stdout
    assert f"{SCENE.value}=rrf" in result.stdout
    assert str(settings.data_dir) not in result.output


def test_serve_defaults_follow_the_models_dir(settings: Settings) -> None:
    body = check_json()  # no model exported: the identity reranker, nothing logged
    assert body["serving"]["reranker"]["kind"] == "identity"
    assert body["serving"]["logger"]["enabled"] is False
    assert body["serving"]["dtw"]["enabled"] is True


def test_no_ltr_serves_the_rrf_order_even_with_models(settings: Settings) -> None:
    export(settings, SENSOR)
    body = check_json("--no-ltr")
    assert body["reranker"] == "IdentityReranker"
    assert set(modes(body).values()) == {None}
    assert body["serving"]["logger"]["enabled"] is False


def test_no_ltr_log_keeps_the_models_but_writes_no_log(settings: Settings) -> None:
    promote(settings, SENSOR)
    body = check_json("--no-ltr-log")
    assert modes(body)[SENSOR.value] == model_version_of(trained_model(SENSOR))
    assert body["serving"]["logger"]["enabled"] is False
    assert not (settings.data_dir / "logs" / "search").exists()


def test_models_dir_selects_where_models_are_read(settings: Settings, tmp_path: Path) -> None:
    other = Settings(
        data_dir=tmp_path / "elsewhere", providers_config_path=settings.providers_config_path
    )
    promote(other, SENSOR)
    body = check_json("--models-dir", str(other.models_dir))
    assert modes(body)[SENSOR.value] == model_version_of(trained_model(SENSOR))
    assert modes(body)[SCENE.value] is None
    assert str(tmp_path) not in json.dumps(body)


def test_serve_check_lists_shipped_and_fallback_profiles_with_reasons(settings: Settings) -> None:
    promote(settings, SENSOR)
    promote(settings, TRAINING)  # shipped, but served by RRF only (ADR-0019 D-2)
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    assert "serving models: sensor_anomaly_debug;" in result.stdout
    assert f"shipped but serving RRF: training_data_mining ({RRF_ONLY_REASON})" in result.stdout
    assert f"rrf only: training_data_mining ({RRF_ONLY_REASON})" in result.stdout.splitlines()
    assert "rrf fallback: scene_discovery (Tier 1 MRR delta" in result.stdout
    assert "sim_config_match (rule_relearning raised" in result.stdout
    body = check_json()
    ship = body["serving"]["reranker"]["ship"]
    assert ship["status"] == "ok" and ship["error"] is None
    assert ship["shipped"] == ["sensor_anomaly_debug", "training_data_mining"]
    assert ship["serving_model"] == [SENSOR.value]
    assert ship["shipped_rrf"] == [{"profile": TRAINING.value, "reason": RRF_ONLY_REASON}]
    assert {f["profile"] for f in ship["rrf_fallback"]} == {"scene_discovery", "sim_config_match"}


def skips(body: dict[str, Any]) -> dict[str, str]:
    return {m["profile"]: m["code"] for m in body["serving"]["reranker"]["skipped_models"]}


def test_serve_check_reports_a_shipped_profile_without_a_model_as_rrf(settings: Settings) -> None:
    promote(settings, SENSOR)
    export(settings, TRAINING)  # exported, never promoted: not served (and RRF only anyway)
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    for text in (result.stdout, result.stderr):  # the health summary and the startup line
        assert "serving models: sensor_anomaly_debug;" in text
        assert f"shipped but serving RRF: training_data_mining ({RRF_ONLY_REASON})" in text
        assert f"rrf only: training_data_mining ({RRF_ONLY_REASON})" in text
    body = check_json()
    ship = body["serving"]["reranker"]["ship"]
    assert ship["serving_model"] == [SENSOR.value]
    assert [f["profile"] for f in ship["shipped_rrf"]] == [TRAINING.value]
    assert skips(body)[TRAINING.value] == "rrf_only"
    assert SENSOR.value not in skips(body)


@pytest.mark.parametrize("extra", [[], ["--no-ltr-log"]])
def test_a_wrong_models_dir_never_claims_a_shipped_model_is_served(
    settings: Settings, tmp_path: Path, extra: list[str]
) -> None:
    promote(settings, SENSOR)  # models exist, but --models-dir points elsewhere
    promote(settings, TRAINING)
    wrong = ["--models-dir", str(tmp_path / "wrong dir" / "models"), *extra]
    result = runner.invoke(app, ["serve", "--check", *wrong])
    assert result.exit_code == 0, result.output
    assert "shipped models" not in result.output
    for text in (result.stdout, result.stderr):
        assert "serving models: -;" in text
        assert "shipped but serving RRF: sensor_anomaly_debug (no promoted pointer" in text
        assert f"training_data_mining ({RRF_ONLY_REASON})" in text
    assert str(tmp_path) not in result.output and "wrong dir" not in result.output
    body = check_json(*wrong)
    reranker = body["serving"]["reranker"]
    assert reranker["kind"] == "identity" and set(modes(body).values()) == {None}
    assert reranker["ship"]["serving_model"] == []
    assert (skips(body)[SENSOR.value], skips(body)[TRAINING.value]) == (
        "not_promoted",
        "rrf_only",
    )


def test_a_fallback_profile_model_on_disk_is_not_served(settings: Settings) -> None:
    promote(settings, SENSOR)
    promote(settings, TRAINING)
    promote(settings, SCENE)  # bootstrap evidence never qualifies a fallback profile
    body = check_json()
    assert modes(body)[SENSOR.value] is not None
    assert modes(body)[SCENE.value] is None  # the model files exist but are not served
    [skipped] = [
        m for m in body["serving"]["reranker"]["skipped_models"] if m["profile"] == SCENE.value
    ]
    assert skipped["code"] == "rrf_fallback"
    assert "Tier 1 MRR delta" in skipped["reason"]


# ------------------------------------------------------ promotion status (ADR-0013 D-11, D-14)
def test_serve_check_reports_a_demotion_and_still_exits_zero(settings: Settings) -> None:
    block = model_block(export(settings, SENSOR))
    point(settings, SENSOR, None, demotions=(demotion(block),), previous=previous_of(block))
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output  # the app can search: a warning, not degraded
    [ltr_line] = [x for x in result.stdout.splitlines() if x.startswith("serving models:")]
    assert f"demoted to RRF: {SENSOR.value}" in ltr_line
    warning = f"warning: promotion: {SENSOR.value}: demoted to RRF (served model {block.version}"
    assert any(x.startswith(warning) for x in result.stdout.splitlines())
    assert str(settings.data_dir) not in result.output
    body = check_json()
    entry = next(e for e in body["serving"]["promotion"] if e["profile"] == SENSOR.value)
    assert entry["demoted"] is True and entry["served"]["skip_code"] == "demoted"


def test_serve_check_and_startup_show_the_arms_of_an_experiment(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    _new, _old, experiment = start_experiment(settings, SENSOR, share_bp=2500)
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    old = model_version_of(trained_model(SENSOR))
    line = (
        f"experiment {experiment.experiment_id} ({SENSOR.value}): treatment "
        f"robosearch-ltr-{SENSOR.value}:"
    )
    for text in (result.stdout, result.stderr):
        [found] = [x for x in text.splitlines() if line in x]
        assert found.endswith(f"at 2500 bp, control {old}")
    assert f"warning: promotion: {SENSOR.value}: the served model" in result.stdout
    # the helper writes pointers that cite gate runs but no ledger: the ledger guard (RV-4) fails
    # closed on that state, so the arms are served and reported as unverified
    assert "unverified (ledger_unreadable)" in result.stdout

    def run(application: Any, **kwargs: Any) -> None:
        del kwargs
        with TestClient(application):
            pass

    monkeypatch.setattr("uvicorn.run", run)
    served = runner.invoke(app, ["serve"])
    assert served.exit_code == 0, served.output
    assert any(x.startswith("ltr: " + line) for x in served.stderr.splitlines())


def test_a_missing_ship_config_serves_no_model_and_the_check_still_passes(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "robosearch.ltr.ship.default_ship_config_path", lambda: tmp_path / "no.yaml"
    )
    export(settings, SENSOR)
    body = check_json()
    assert set(modes(body).values()) == {None}  # fail safe: RRF for every profile
    ship = body["serving"]["reranker"]["ship"]
    assert ship["status"] == "unavailable" and ship["error"]
    assert str(tmp_path) not in json.dumps(body)
    assert any("ship config unavailable" in w for w in body["warnings"])
    text = runner.invoke(app, ["serve", "--check"])
    assert text.exit_code == 0, text.output
    assert "ship config unavailable" in text.stdout and "all profiles RRF" in text.stdout
    assert "serving models" not in text.output


def test_serve_logs_the_ship_summary_at_startup_but_not_with_no_ltr(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(application: Any, **kwargs: Any) -> None:
        del kwargs
        with TestClient(application):  # the startup that uvicorn would run
            pass

    monkeypatch.setattr("uvicorn.run", run)
    promote(settings, SENSOR)
    promote(settings, TRAINING)  # never served: RRF only (ADR-0019 D-2)
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0, result.output
    assert "ltr: serving models: sensor_anomaly_debug;" in result.stderr
    assert f"shipped but serving RRF: training_data_mining ({RRF_ONLY_REASON})" in result.stderr
    assert f"ltr: rrf only: training_data_mining ({RRF_ONLY_REASON})" in result.stderr
    assert "rrf fallback: scene_discovery (" in result.stderr
    quiet = runner.invoke(app, ["serve", "--no-ltr"])
    assert quiet.exit_code == 0, quiet.output
    assert "ltr:" not in quiet.stderr and "serving models" not in quiet.stderr


def test_a_degraded_serve_reports_no_ltr_state(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    export(settings, SENSOR)
    result = runner.invoke(app, ["serve", "--check", "--index-name", "nope"])
    assert result.exit_code == 1
    assert "ltr:" not in result.output and "serving models" not in result.output


def test_no_dtw_prewarm_leaves_the_cache_cold(settings: Settings) -> None:
    assert check_json("--no-dtw-prewarm")["serving"]["dtw"]["prewarm"]["status"] == "off"
    assert check_json()["serving"]["dtw"]["prewarm"]["status"] in {"done", "running"}


def test_the_options_reach_create_app_as_an_api_config(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[ApiConfig | None] = []
    real = create_app

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("config"))
        return real(*args, **kwargs)

    monkeypatch.setattr("robosearch.api.app.create_app", spy)
    models = settings.data_dir / "m"
    result = runner.invoke(
        app,
        [
            "serve",
            "--check",
            "--no-ltr",
            "--no-ltr-log",
            "--no-dtw-prewarm",
            "--models-dir",
            str(models),
        ],
    )
    assert result.exit_code == 0, result.output
    [config] = seen
    assert config is not None
    assert config.ltr.enabled is False and config.ltr.log is False
    assert config.ltr.models_dir == models.resolve()
    assert config.dtw.prewarm is False
    seen.clear()
    assert runner.invoke(app, ["serve", "--check"]).exit_code == 0
    [default] = seen
    assert default is not None
    assert default.ltr.enabled is None and default.ltr.log is True and default.dtw.prewarm is True


def test_serve_still_binds_loopback_by_default(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run(application: object, **kwargs: Any) -> None:
        calls.append({"app": application, **kwargs})

    monkeypatch.setattr("uvicorn.run", run)
    result = runner.invoke(app, ["serve", "--no-ltr"])
    assert result.exit_code == 0, result.output
    assert calls[0]["host"] == "127.0.0.1"


# ------------------------------------------------------------- OpenMP pin (torch + LightGBM)
def _record_env_at_import(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Replace ``robosearch.api.app`` by a stub that records OMP_NUM_THREADS when ``serve`` imports
    ``create_app`` from it (the moment torch / lightgbm could be pulled in)."""
    import sys
    import types

    seen: list[str | None] = []

    class Stub(types.ModuleType):
        def __getattr__(self, name: str) -> Any:
            seen.append(os.environ.get("OMP_NUM_THREADS"))
            raise AttributeError(name)

    monkeypatch.setitem(sys.modules, "robosearch.api.app", Stub("robosearch.api.app"))
    return seen


def test_serve_pins_omp_threads_before_importing_the_app(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    seen = _record_env_at_import(monkeypatch)
    runner.invoke(app, ["serve", "--check"])
    assert seen and seen[0] == "1"  # already "1" when the app module (lightgbm) was imported


def test_serve_keeps_a_larger_value_and_warns(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    seen = _record_env_at_import(monkeypatch)
    result = runner.invoke(app, ["serve", "--check"])
    assert seen and set(seen) == {"8"}  # never overridden: the operator's value stays
    assert "warning: OMP_NUM_THREADS='8'" in result.stderr and "OMP Error 179" in result.stderr


def test_serve_with_omp_already_one_does_not_warn(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    result = runner.invoke(app, ["serve", "--check"])
    assert result.exit_code == 0, result.output
    assert "OMP_NUM_THREADS" not in result.stderr


def test_importing_the_cli_loads_neither_torch_nor_lightgbm() -> None:
    import subprocess
    import sys

    code = (
        "import sys, robosearch.cli;print([m for m in ('torch', 'lightgbm') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "[]"
