"""``robosearch serve --feedback/--no-feedback`` (ADR-0013 D-12: off on a non-loopback bind).

The server is replaced by a recording fake ``uvicorn.run``; ``--check`` runs the real app lifespan
over a tiny mock-tier index.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.api.config import ApiConfig, FeedbackServingConfig
from robosearch.cli import app
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import uri_from_local_path
from robosearch.settings import Settings, clear_settings_cache, get_settings
from tests.integration.contract_support import make_doc
from tests.unit.api.phase3_support import PROVIDERS_YAML, SENSOR, export, mock_manifest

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
def served(monkeypatch: pytest.MonkeyPatch) -> list[ApiConfig]:
    """Record the ``ApiConfig`` ``serve`` builds; nothing is bound or started."""
    configs: list[ApiConfig] = []

    def create(*args: object, config: ApiConfig, **kwargs: object) -> object:
        del args, kwargs
        configs.append(config)
        return object()

    def run(app_: object, **kwargs: object) -> None:
        del app_, kwargs

    monkeypatch.setattr("robosearch.api.app.create_app", create)
    monkeypatch.setattr("uvicorn.run", run)
    return configs


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], FeedbackServingConfig(enabled=True, allow_non_loopback=False)),
        (["--host", "localhost"], FeedbackServingConfig(enabled=True)),
        (["--host", "::1"], FeedbackServingConfig(enabled=True)),
        (["--no-feedback"], FeedbackServingConfig(enabled=False)),
        (["--feedback"], FeedbackServingConfig(enabled=True, allow_non_loopback=False)),
        (["--host", "0.0.0.0", "--allow-remote"], FeedbackServingConfig(enabled=False)),
        (
            ["--host", "192.168.1.5", "--allow-remote", "--no-feedback"],
            FeedbackServingConfig(enabled=False),
        ),
        (
            ["--host", "0.0.0.0", "--allow-remote", "--feedback"],
            FeedbackServingConfig(enabled=True, allow_non_loopback=True),
        ),
    ],
)
def test_feedback_follows_the_bind_address_unless_asked_for(
    served: list[ApiConfig], args: list[str], expected: FeedbackServingConfig
) -> None:
    result = runner.invoke(app, ["serve", *args])
    assert result.exit_code == 0, result.output
    [config] = served
    assert config.feedback == expected


def test_a_non_loopback_bind_says_what_happens_to_feedback(served: list[ApiConfig]) -> None:
    remote = ["serve", "--host", "0.0.0.0", "--allow-remote"]
    off = runner.invoke(app, remote)
    assert "feedback is off on a non-loopback address" in off.stderr
    on = runner.invoke(app, [*remote, "--feedback"])
    assert "recording feedback on a non-loopback address" in on.stderr
    assert "anyone who can reach this port can write to the feedback log" in on.stderr
    assert "loopback Host header check of /v1/feedback is not access control" in on.stderr
    assert "still requires" not in on.stderr  # the old wording read like a protection (B-38)
    quiet = runner.invoke(app, [*remote, "--no-feedback"])
    assert "feedback" not in quiet.stderr
    local = runner.invoke(app, ["serve"])
    assert "feedback" not in local.stderr
    assert len(served) == 4


@pytest.mark.parametrize(
    ("args", "url"),
    [
        ([], "http://127.0.0.1:8000/ui/"),
        (["--host", "localhost", "--port", "9001"], "http://localhost:9001/ui/"),
        (["--host", "::1"], "http://[::1]:8000/ui/"),
        (["--host", "[::1]"], "http://[::1]:8000/ui/"),
    ],
)
def test_serve_names_the_web_ui_on_a_loopback_bind(
    served: list[ApiConfig], args: list[str], url: str
) -> None:
    result = runner.invoke(app, ["serve", *args])
    assert result.exit_code == 0, result.output
    assert f"web UI: {url}" in result.stderr.splitlines()


def test_serve_does_not_advertise_the_web_ui_on_a_non_loopback_bind(
    served: list[ApiConfig],
) -> None:
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--allow-remote"])
    assert result.exit_code == 0 and "web UI" not in result.stderr


def test_the_serve_help_does_not_present_the_host_check_as_protection() -> None:
    result = runner.invoke(app, ["serve", "--help"], env={"COLUMNS": "200"})
    text = " ".join(result.stdout.replace("\u2502", " ").split())
    assert "is not access control" in text
    assert "still need a loopback Host header" not in text


def test_a_refused_bind_still_refuses_with_the_feedback_flag(served: list[ApiConfig]) -> None:
    result = runner.invoke(app, ["serve", "--host", "0.0.0.0", "--feedback"])
    assert result.exit_code == 2 and served == []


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


def check(*extra: str) -> str:
    result = runner.invoke(app, ["serve", "--check", *extra])
    assert result.exit_code == 0, result.output
    return result.stdout


def feedback_line(output: str) -> str:
    [line] = [x for x in output.splitlines() if x.startswith("feedback:")]
    return line


def test_serve_check_reports_the_feedback_state(settings: Settings) -> None:
    # no exported model: the identity reranker writes no feature log
    unusable = feedback_line(check())
    assert unusable.startswith("feedback: on, not usable for training (")
    export(settings, SENSOR)
    assert feedback_line(check()) == "feedback: on"
    assert "not usable for training" in feedback_line(check("--no-ltr-log"))
    off = feedback_line(check("--no-feedback"))
    assert off == "feedback: off (feedback is disabled by configuration)"
    remote = feedback_line(check("--host", "0.0.0.0", "--allow-remote"))
    assert remote.startswith("feedback: off")


def test_serve_check_json_carries_the_feedback_block(settings: Settings) -> None:
    body: dict[str, Any] = json.loads(check("--json", "--no-feedback"))
    assert body["serving"]["feedback"]["enabled"] is False
    assert not (settings.data_dir / "logs" / "feedback").exists()
    assert str(settings.data_dir) not in check()
