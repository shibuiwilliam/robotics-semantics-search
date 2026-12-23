"""``robosearch corpus build --stage`` (ADR-0023 A-22): the option, the refusal of an ER-planned
corpus without it, and that a corpus built without the option is untouched.

Only the heavy functions are replaced; ``load_corpus_config`` is real (``bench-tiny`` and the
checked-in ``bench-erplan`` / ``bench-erplan-ref`` files).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
from typer.testing import CliRunner

from robosearch.cli import app
from robosearch.settings import Settings
from robosearch.sim.corpus import CorpusReport, CorpusStage, CorpusStageReport

pytestmark = pytest.mark.unit

runner = CliRunner()


def _report(name: str) -> CorpusReport:
    return CorpusReport(
        name=name,
        n_episodes=300,
        n_rendered=300,
        n_success=120,
        success_rate=0.4,
        failure_modes={"none": 120, "slip": 100, "drop": 80},
        balance_ok=False,
        pass1_wall_sec=1.0,
        pass2_wall_sec=2.0,
        telemetry_bytes=1024,
        video_bytes=10,
        depth_bytes=20,
        seg_bytes=30,
        total_bytes=2048,
        telemetry_bytes_per_episode=3.0,
        video_bytes_per_rendered_episode=1.0,
        depth_bytes_per_rendered_episode=1.0,
        seg_bytes_per_rendered_episode=1.0,
        total_bytes_per_episode=7.0,
        fingerprint="ab" * 32,
        config_sha256="cd" * 32,
    )


def _stage_report(name: str, stage: CorpusStage, *, with_report: bool) -> CorpusStageReport:
    return CorpusStageReport(
        name=name,
        stage=stage,
        config_sha256="cd" * 32,
        er_planned=True,
        n_candidate_slots=400,
        n_planned=300,
        n_rejected=40,
        n_unvisited=60,
        n_executed=300,
        n_no_plan=100,
        rejected_by_reason={"ik_unreachable": 30, "path_blocked": 10},
        planned_by_scenario={"bin_place": 80, "stack": 70},
        n_rendered=300 if with_report else None,
        pass1_wall_sec=1.0,
        pass2_wall_sec=2.0 if with_report else 0.0,
        report=_report(name) if with_report else None,
    )


@dataclass
class Calls:
    staged: list[dict[str, Any]] = field(default_factory=lambda: [])
    plain: list[str] = field(default_factory=lambda: [])


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()

    def build_corpus_stage(
        name_or_path: str,
        *,
        stage: CorpusStage,
        settings: Settings | None = None,
        progress: Callable[[str], None] | None = None,
        target_accepted: int | None = None,
    ) -> CorpusStageReport:
        assert progress is not None and settings is not None
        calls.staged.append(
            {"name": name_or_path, "stage": stage, "target_accepted": target_accepted}
        )
        progress(f"{stage.value} ...")
        return _stage_report(name_or_path, stage, with_report=stage is not CorpusStage.pass1)

    def build_corpus(
        name_or_path: str,
        *,
        settings: Settings | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> CorpusReport:
        calls.plain.append(name_or_path)
        return _report(name_or_path)

    monkeypatch.setattr("robosearch.sim.corpus.build_corpus_stage", build_corpus_stage)
    monkeypatch.setattr("robosearch.sim.corpus.build_corpus", build_corpus)
    return calls


def test_stage_pass1_prints_the_staged_report(fakes: Calls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-erplan", "--stage", "pass1"])
    assert result.exit_code == 0, result.output
    assert fakes.staged == [
        {"name": "bench-erplan", "stage": CorpusStage.pass1, "target_accepted": 300}
    ]
    assert fakes.plain == []
    out = result.stdout
    for key, value in (
        ("n_candidate_slots", "400"),
        ("n_planned", "300"),
        ("n_executed", "300"),
        ("n_no_plan", "100"),
    ):
        assert re.search(rf"^{key}\s+{value}$", out, re.MULTILINE), out
    assert re.search(r"rejected_by_reason\s+ik_unreachable=30 path_blocked=10", out)
    assert re.search(r"planned_by_scenario\s+bin_place=80 stack=70", out)
    assert "report." not in out  # Pass 2 has not run
    assert "pass1 ..." in result.stderr
    assert (
        "heavy job: run it as  uv run python scripts/heavy_lock.py -- robosearch corpus build"
        in (result.stderr)
    )


def test_stage_all_of_an_er_planned_corpus_prints_the_nested_report(fakes: Calls) -> None:
    result = runner.invoke(
        app, ["corpus", "build", "bench-erplan", "--stage", "all", "--target-accepted", "120"]
    )
    assert result.exit_code == 0, result.output
    assert fakes.staged[0]["target_accepted"] == 120
    assert re.search(r"report\.fingerprint\s+" + "ab" * 32, result.stdout)
    assert re.search(r"report\.failure_modes\s+none=120 slip=100 drop=80", result.stdout)
    assert "warning: corpus is not balanced" not in result.stderr  # not a balance corpus


def test_stage_pass2_is_passed_through(fakes: Calls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-erplan-ref", "--stage", "pass2"])
    assert result.exit_code == 0, result.output
    assert fakes.staged[0]["stage"] is CorpusStage.pass2 and fakes.plain == []


def test_stage_all_of_a_plain_corpus_is_exactly_the_plain_build(fakes: Calls) -> None:
    plain = runner.invoke(app, ["corpus", "build", "bench-tiny"])
    staged = runner.invoke(app, ["corpus", "build", "bench-tiny", "--stage", "all"])
    assert plain.exit_code == staged.exit_code == 0
    assert staged.stdout == plain.stdout
    assert fakes.plain == ["bench-tiny", "bench-tiny"] and fakes.staged == []


def test_an_invalid_stage_is_a_usage_error(fakes: Calls) -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-erplan", "--stage", "pass3"])
    assert result.exit_code == 2
    assert "invalid --stage 'pass3'" in result.stderr
    assert fakes.staged == [] and fakes.plain == []


def test_without_stage_an_er_planned_corpus_is_refused_with_the_stage_hint() -> None:
    result = runner.invoke(app, ["corpus", "build", "bench-erplan"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: CorpusError")
    assert "--stage pass1" in result.stderr and "er plan run" in result.stderr


def test_the_help_documents_the_stages() -> None:
    result = runner.invoke(app, ["corpus", "build", "--help"])
    assert result.exit_code == 0
    assert "--stage" in result.stdout and "--target-accepted" in result.stdout
