"""Guards for the optional, inactive GitHub Actions workflow (P1-14).

The workflow has never been executed by GitHub; these tests only pin its static shape.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"

QUALITY_COMMANDS = [
    "uv run ruff check src tests scripts",
    "uv run ruff format --check src tests scripts",
    "uv run pyright",
    "uv run lint-imports",
    "uv run pytest tests/unit",
]


def _load() -> dict[Any, Any]:
    data = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return cast("dict[Any, Any]", data)


def _jobs() -> dict[str, dict[str, Any]]:
    return cast("dict[str, dict[str, Any]]", _load()["jobs"])


def _steps(job: str) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", _jobs()[job]["steps"])


def _text() -> str:
    """The workflow text with comment lines removed (comments may mention forbidden words)."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return "\n".join(line for line in lines if not line.lstrip().startswith("#"))


def test_file_parses_and_has_jobs() -> None:
    assert set(_jobs()) == {"quality", "sim-smoke"}


def test_only_workflow_dispatch_trigger() -> None:
    data = _load()
    # PyYAML follows YAML 1.1, where the bare key `on` is parsed as boolean True.
    key = "on" if "on" in data else True
    assert key in data, "no `on:` block"
    trigger = cast("object", data[key])
    names: set[object] = (
        set(cast("dict[object, object] | list[object]", trigger))
        if isinstance(trigger, (dict, list))
        else {trigger}
    )
    assert names == {"workflow_dispatch"}


def test_every_job_has_a_timeout() -> None:
    for name, job in _jobs().items():
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int) and 0 < timeout <= 120, name


def test_permissions_are_read_only() -> None:
    data = _load()
    assert data["permissions"] == {"contents": "read"}
    for job in _jobs().values():
        perms = job.get("permissions", {})
        assert all(v == "read" for v in perms.values())


def test_concurrency_cancels_superseded_runs() -> None:
    assert _load()["concurrency"]["cancel-in-progress"] is True


@pytest.mark.parametrize(
    "needle", ["--all-extras", "ROBOSEARCH_ALLOW_API", "egl", "MUJOCO_GL", "secrets.", "docker"]
)
def test_forbidden_content_is_absent(needle: str) -> None:
    assert needle.lower() not in _text().lower()


def test_quality_job_runs_exactly_the_gate_commands() -> None:
    runs = [s["run"].strip() for s in _steps("quality") if "run" in s]
    gates = [r for r in runs if r.startswith(("uv run ruff", "uv run pyright", "uv run lint-"))]
    gates += [r for r in runs if r.startswith("uv run pytest")]
    assert gates == QUALITY_COMMANDS
    assert "uv sync --frozen" in runs


def test_quality_job_is_hermetic_and_extra_free() -> None:
    env = cast("dict[str, str]", _load()["env"])
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "--extra" not in _text()


def test_sim_smoke_is_non_blocking_and_after_quality() -> None:
    job = _jobs()["sim-smoke"]
    assert job["continue-on-error"] is True
    assert job["needs"] == "quality"


def test_sim_smoke_builds_bench_tiny_in_a_temp_data_dir() -> None:
    steps = _steps("sim-smoke")
    assert any(s.get("run") == "uv run robosearch corpus build bench-tiny" for s in steps)
    assert "ROBOSEARCH_DATA_DIR=$RUNNER_TEMP/" in _text()


def test_actions_are_pinned_to_a_version() -> None:
    pin = re.compile(r"^[\w.-]+/[\w.-]+@(v\d+(\.\d+){0,2}|[0-9a-f]{40})$")
    uses = [s["uses"] for job in _jobs() for s in _steps(job) if "uses" in s]
    assert uses
    for ref in uses:
        assert pin.match(ref), ref
