"""The offline deterministic report (ADR-0023 A-21 "Metrics", "No effect peeking")."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from robosearch.agentic.config import AgentConfig, load_agent_config
from robosearch.agentic.report import (
    ReportRefusedError,
    build_report,
    render_report,
    report_digest,
)
from robosearch.agentic.stats import mcnemar_exact, wilson_interval
from robosearch.providers.mock_er import MockERAgent
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAgentTraceRecord, ERAttemptOutcome
from robosearch.storage.agent_store import iter_agent_traces
from tests.unit.agentic.test_harness import Rig, Spy, small

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def base_config() -> AgentConfig:
    return load_agent_config()


def _done_rig(tmp_path: Path, config: AgentConfig, n: int = 8) -> Rig:
    rig = Rig(tmp_path, small(config, n))
    rig.experiment(Spy(MockERAgent(max_attempts=2, search_calls=2))).run()
    return rig


def _report(rig: Rig, **kwargs: Any) -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        build_report(
            config=rig.config,
            lake=rig.lake,
            partition_id=rig.partition.partition_id,
            run_dir=rig.run_dir,
            **kwargs,
        ),
    )


def _counted(trace: ERAgentTraceRecord) -> bool:
    chosen = trace.final.finish_attempt_index
    assert trace.reveal is not None
    return any(r.task_success for r in trace.reveal if r.attempt_index == chosen)


def test_report_matches_the_counts_recomputed_from_the_stored_traces(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = _done_rig(tmp_path, base_config)
    report = _report(rig)
    traces = {
        (t.task_id, t.arm): t for t in iter_agent_traces(rig.lake, rig.partition.partition_id)
    }
    ids = sorted({task for task, _ in traces})
    n_won = [_counted(traces[(i, "n")]) for i in ids]
    t_won = [_counted(traces[(i, "t")]) for i in ids]
    b = sum(1 for t, n in zip(t_won, n_won, strict=True) if t and not n)
    c = sum(1 for t, n in zip(t_won, n_won, strict=True) if n and not t)
    reference = [json.loads(x) for x in (rig.run_dir / "reference.jsonl").read_text().splitlines()]

    assert report["status"] == "complete" and report["interim"] is None
    assert report["pairs_analysed"] == 8 and report["excluded_pairs"] == []
    assert report["arm_success"]["n"]["successes"] == sum(n_won)
    assert report["arm_success"]["t"]["successes"] == sum(t_won)
    assert report["arm_success"]["s"]["successes"] == sum(r["task_success"] for r in reference)
    low, high = wilson_interval(sum(t_won), 8)
    assert report["arm_success"]["t"]["wilson95"] == [round(low, 6), round(high, 6)]
    primary = report["primary"]
    assert (primary["b_t_only"], primary["c_n_only"]) == (b, c)
    assert primary["mcnemar_exact_p"] == round(mcnemar_exact(b, c), 6)
    assert primary["delta_t_minus_n"] == round((sum(t_won) - sum(n_won)) / 8, 6)
    assert primary["resamples"] == 2000 and primary["alpha"] == 0.05
    assert (
        primary["bootstrap_interval"][0]
        <= primary["delta_t_minus_n"]
        <= primary["bootstrap_interval"][1]
    )
    assert primary["both"] + primary["neither"] + b + c == 8


def test_report_secondary_blocks(tmp_path: Path, base_config: AgentConfig) -> None:
    rig = _done_rig(tmp_path, base_config)
    secondary = _report(rig)["secondary"]
    assert secondary["label"] == "exploratory, no multiplicity correction"
    arms = secondary["arms"]
    # the mock policy: two attempts then finish for arm n; two searches first for arm t
    assert arms["n"]["attempts_mean"] == 2.0 and arms["t"]["attempts_mean"] == 2.0
    assert arms["n"]["tool_calls"] == {"finish": 8, "run_attempt": 16}
    assert arms["t"]["tool_calls"]["search_past_cases"] == 8
    assert arms["n"]["episodes_using_a_search_tool"]["successes"] == 0
    assert arms["t"]["episodes_using_a_search_tool"]["successes"] == 8
    assert arms["n"]["invalid_call_rate"] == 0.0 and arms["t"]["invalid_call_rate"] == 0.0
    assert arms["n"]["model_turns_mean"] == 3.0 and arms["t"]["model_turns_mean"] == 5.0
    assert arms["n"]["endings"] == {"finish": 8}
    assert arms["n"]["usd_per_episode"] == 0.0
    assert arms["n"]["cost_per_success"] is None or arms["n"]["cost_per_success"] == 0.0
    # rows per scenario and robot: every one is insufficient at this size (n < 20)
    for rows in (secondary["per_scenario"], secondary["per_robot"]):
        assert rows and all(row["insufficient"] for row in rows.values())
    assert sum(row["pairs"] for row in secondary["per_scenario"].values()) == 8
    assert set(secondary["per_robot"]) == {"franka_panda", "ur5e_2f85"}
    assert secondary["s_vs_n"]["pairs"] == 8 and secondary["s_vs_t"]["pairs"] == 8


def test_costs_flow_into_cost_per_success(tmp_path: Path, base_config: AgentConfig) -> None:
    rig = Rig(tmp_path, small(base_config, 6))
    rig.experiment(Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.01)).run()
    arms = _report(rig)["secondary"]["arms"]
    assert arms["n"]["usd_per_episode"] == pytest.approx(0.03)  # 3 turns x 0.01
    wins = arms["n"]["first_attempt_success"]  # sanity: the block is a rate block
    assert wins["n"] == 6
    if arms["n"]["cost_per_success"] is not None:
        assert arms["n"]["cost_per_success_interval"] is not None


def test_report_is_byte_identical_on_rerun_with_the_api_disabled(
    tmp_path: Path, base_config: AgentConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = _done_rig(tmp_path, base_config)
    monkeypatch.delenv("ROBOSEARCH_ALLOW_API", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    first = _report(rig)
    second = _report(rig)
    assert render_report(first) == render_report(second)
    assert first["digest"] == second["digest"] == report_digest(first)
    assert len(str(first["digest"])) == 64
    # the digest is of the content: change one stored outcome and it moves
    key = next(iter(rig.physics.outcomes))
    sealed = rig.physics.outcomes[key]
    reference = rig.run_dir / "reference.jsonl"
    lines = [json.loads(x) for x in reference.read_text().splitlines()]
    lines[0]["task_success"] = not lines[0]["task_success"]
    reference.write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))
    assert _report(rig)["digest"] != first["digest"]
    del sealed


def test_report_refuses_success_rates_until_the_run_is_complete(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 6))
    rig.experiment().run(pairs=2)
    with pytest.raises(ReportRefusedError, match="not computed until every pair is done"):
        _report(rig)
    interim = _report(rig, allow_partial=True)
    assert interim["interim"] == "interim, not for decision"
    assert interim["pairs_analysed"] == 2
    with pytest.raises(ReportRefusedError, match="no manifest"):
        build_report(
            config=rig.config,
            lake=rig.lake,
            partition_id=rig.partition.partition_id,
            run_dir=tmp_path / "nothing",
        )


def test_an_operationally_stopped_run_is_interim_and_needs_allow_partial(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 4))
    rig.run_dir.mkdir(parents=True)
    (rig.run_dir / "STOP").write_text("")
    rig.experiment().run()
    (rig.run_dir / "STOP").unlink()
    rig.experiment().run(pairs=1)  # one pair, then the run stays "running"... stop it for real
    (rig.run_dir / "STOP").write_text("")
    stopped = rig.experiment().run()
    assert stopped.status == "stopped"
    with pytest.raises(ReportRefusedError, match="stopped \\(stop_file\\)"):
        _report(rig)
    report = _report(rig, allow_partial=True)
    assert report["status"] == "stopped" and report["stop_reason"] == "stop_file"
    assert report["interim"] == "interim, not for decision"
    assert report["pairs_analysed"] == 1


def test_excluded_pairs_are_listed_and_flag_underpowered(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    strict = small(
        base_config,
        4,
        statistics=base_config.statistics.model_copy(update={"max_excluded_pairs": 0}),
    )
    rig = Rig(tmp_path, strict)
    rig.physics.crash_next = 2
    rig.experiment().run()
    report = _report(rig)
    assert report["excluded_pairs"] == ["t000"] and report["underpowered"] is True
    assert report["pairs_analysed"] == 3 and report["infrastructure_failures"] == 2


def test_the_leakage_audit_is_in_the_report_and_valid_when_clean(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = _done_rig(tmp_path, base_config, 4)
    audit = _report(rig)["leakage_audit"]
    assert audit["traces_revealed"] == 8 and audit["streams_read"] == 8
    assert audit["count"] == 0 and audit["valid"] is True
    assert "fail" in audit["stems"]
    # tamper with a stored request stream: the report counts it
    stream = rig.run_dir / "requests" / "t000__n.jsonl"
    outcome = rig.physics.outcomes
    modes = {
        o.failure_mode.value for o in outcome.values() if o.failure_mode is not FailureMode.none
    }
    assert modes
    with stream.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "turn": 1,
                    "role": "user",
                    "text": "task_success was false",
                    "frames": [],
                    "tool_results": [],
                }
            )
            + "\n"
        )
    audit = _report(rig)["leakage_audit"]
    assert audit["count"] >= 1 and audit["valid"] is False


def test_the_report_has_no_provider_dependency() -> None:
    import ast
    import inspect

    import robosearch.agentic.report as module

    tree = ast.parse(inspect.getsource(module))
    imported = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    assert not any(name.startswith("robosearch.providers") for name in imported)
    assert not any(name.startswith(("robosearch.sim", "robosearch.search")) for name in imported)


_ = ERAttemptOutcome
