"""``casp run`` for the systems B1, B4 and P end to end in the mock tier (real local index with
mock embedders, real catalog, scripted generators; nothing loads a model)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from robosearch import cli_casp
from robosearch.cli_casp import EXIT_INCOMPLETE, EXIT_USAGE
from robosearch.providers.base import GenerationResult, PolicyRequest, Usage
from robosearch.providers.mock_policy import MockPolicyGenerator, fenced
from tests.unit.casp.test_cli_casp import (
    CATALOG_POLICY,
    SEARCH_POLICY,
    World,
    build_world,
    invoke,
    run_dir,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    return build_world(tmp_path, monkeypatch)


def args(w: World, system: str, run_id: str, *extra: str, tasks: str = "casp-dev") -> list[str]:
    return [
        "run",
        "--tasks",
        tasks,
        "--system",
        system,
        "--run-id",
        run_id,
        "--p8-dir",
        str(w.p8_dir),
        "--mock",
        *w.args(),
        *extra,
    ]


def use_generator(monkeypatch: pytest.MonkeyPatch, generator: MockPolicyGenerator) -> None:
    def build(settings: object, mock: bool) -> MockPolicyGenerator:
        del settings, mock
        return generator

    monkeypatch.setattr(cli_casp, "POLICY_GENERATOR_BUILDER", build)


def scripted(**replies: str | list[str]) -> MockPolicyGenerator:
    return MockPolicyGenerator(scripts=dict(replies))


def result_of(w: World, run_id: str, task_id: str) -> dict[str, Any]:
    path = run_dir(w, run_id) / "results" / f"{task_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def costs_of(w: World, run_id: str) -> dict[str, dict[str, Any]]:
    lines = (run_dir(w, run_id) / "costs.jsonl").read_text(encoding="utf-8").splitlines()
    return {r["task_id"]: r for r in map(json.loads, lines)}


# ------------------------------------------------------------------------------------ P
def test_p_runs_the_generator_loop_stores_cells_results_and_generation_costs(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_generator(
        monkeypatch,
        scripted(
            **{
                "casp-dev-01": fenced(SEARCH_POLICY),
                "casp-dev-02": fenced(CATALOG_POLICY),
            }
        ),
    )
    out = invoke(args(world, "P", "p1"))
    assert out.exit_code == 0, out.output + out.stderr
    assert "system: P" in out.stdout and "results stored: 2/2" in out.stdout
    assert "task casp-dev-02: objective_satisfied" in out.stdout
    directory = run_dir(world, "p1")
    assert sorted(p.name for p in (directory / "cells").iterdir()) == [
        "casp-dev-01__c0.policy",
        "casp-dev-02__c0.policy",
    ]
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["pins"]["partition_id"].startswith("mock__casp-gen-v3__")
    assert manifest["pins"]["model_id"] == "mock"
    done = result_of(world, "p1", "casp-dev-02")
    assert done["fell_back"] is False and done["policy_id"] is not None
    cost = costs_of(world, "p1")["casp-dev-02"]
    assert cost["generation_attempts"] == 1 and cost["generated_tokens"] > 0
    assert cost["prompt_tokens"] > 0 and cost["repair_rounds"] == 0
    events = [
        json.loads(x)["event"]
        for x in (directory / "traces" / "casp-dev-02.jsonl").read_text().splitlines()
    ]
    assert events[0] == "objective" and "generate" in events and "validate" in events
    # the run is replayable: the stored policy is re-executed without the model
    replay = invoke(["replay", "--run-id", "p1", "--mock"])
    assert replay.exit_code == 0, replay.output + replay.stderr
    assert "digests equal: 2  differ: 0" in replay.stdout


def test_p_repairs_once_then_succeeds_and_counts_the_repair_round(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = "def policy(ctx, objective):\n    return ctx.nonexistent_primitive()\n"
    use_generator(
        monkeypatch,
        scripted(
            **{
                "casp-dev-01": fenced(SEARCH_POLICY),
                "casp-dev-02": [fenced(broken), fenced(CATALOG_POLICY)],
            }
        ),
    )
    out = invoke(args(world, "P", "p2"))
    assert out.exit_code == 0, out.output + out.stderr
    cost = costs_of(world, "p2")["casp-dev-02"]
    assert cost["generation_attempts"] == 2 and cost["repair_rounds"] == 1
    assert result_of(world, "p2", "casp-dev-02")["termination_reason"] == "objective_satisfied"
    assert len(list((run_dir(world, "p2") / "cells").glob("casp-dev-02__c*.policy"))) == 2


def test_p_falls_back_to_b1_and_marks_the_result_when_no_program_works(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_generator(monkeypatch, scripted(**{"casp-dev-01": "no code here", "casp-dev-02": "none"}))
    out = invoke(args(world, "P", "p3"))
    assert out.exit_code == 0, out.output + out.stderr
    assert "fell back to B1" in out.stdout
    result = result_of(world, "p3", "casp-dev-01")
    assert result["fell_back"] is True and result["policy_id"] is None
    assert result["items"] and all(i["kind"] == "segment" for i in result["items"])
    assert costs_of(world, "p3")["casp-dev-01"]["generation_attempts"] == 3  # 1 + 2 repair rounds


def test_a8_runs_without_a_repair_round_and_a1_and_a8_are_other_partitions(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_generator(monkeypatch, scripted(**{"casp-dev-01": "no code", "casp-dev-02": "no code"}))
    base = invoke(args(world, "P", "pb"))
    a8 = invoke(args(world, "P", "pa8", "--ablation", "A8"))
    a1 = invoke(args(world, "P", "pa1", "--ablation", "A1"))
    for out in (base, a8, a1):
        assert out.exit_code == 0, out.output + out.stderr
    assert costs_of(world, "pa8")["casp-dev-01"]["generation_attempts"] == 1  # repair off
    assert costs_of(world, "pb")["casp-dev-01"]["generation_attempts"] == 3
    partitions = {
        r: json.loads((run_dir(world, r) / "manifest.json").read_text())["pins"]["partition_id"]
        for r in ("pb", "pa8", "pa1")
    }
    assert len(set(partitions.values())) == 3  # the option set is part of the partition key
    options = {
        r: json.loads((run_dir(world, r) / "run_info.json").read_text())["generator_options"]
        for r in ("pb", "pa8", "pa1")
    }
    assert options["pa8"]["repair_rounds"] == 0 and options["pa8"]["ablations"] == ["A8"]
    assert options["pa1"]["workspace"] == "off" and options["pb"]["workspace"] == "on"
    assert options["pb"]["ablations"] == [] and options["pb"]["repair_rounds"] == 2


def observation_of(message: str) -> dict[str, Any]:
    """The observation JSON of a repair message (the line after ``[DATA observation]``)."""
    lines = message.splitlines()
    return json.loads(lines[lines.index("[DATA observation]") + 1])


def test_a1_shows_rows_instead_of_summaries_in_the_repair_observation(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Workspace off: the handle of the failed cell has no summary and its sample has more rows."""
    seen: list[str] = []

    class Spy(MockPolicyGenerator):
        def generate(
            self, request: PolicyRequest, *, timeout_sec: float | None = None
        ) -> GenerationResult:
            seen.append(request.messages[-1].content)
            return super().generate(request, timeout_sec=timeout_sec)

    failing = (
        "def policy(ctx, objective):\n"
        "    eps = ctx.episodes()\n"
        "    return ctx.result(table=ctx.group_by(eps, keys=['no_such_field']))\n"
    )
    observations: dict[str, dict[str, Any]] = {}
    for run_id, extra in (("w-on", ()), ("w-off", ("--ablation", "A1"))):
        seen.clear()
        scripts = {
            "casp-dev-01": [fenced(failing), fenced(SEARCH_POLICY)],
            "casp-dev-02": fenced(CATALOG_POLICY),
        }
        use_generator(monkeypatch, Spy(scripts=scripts))
        assert invoke(args(world, "P", run_id, *extra)).exit_code == 0
        observations[run_id] = observation_of(next(m for m in seen if "[DATA observation]" in m))
    on, off = observations["w-on"], observations["w-off"]
    assert on["handles"] and off["handles"]
    assert on["handles"][0]["summary"] != {} and off["handles"][0]["summary"] == {}
    assert len(off["samples"][0]["rows"]) > len(on["samples"][0]["rows"])


def test_ablations_are_refused_on_casp_v1_for_other_systems_and_when_unknown(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_generator(monkeypatch, MockPolicyGenerator(default=fenced(CATALOG_POLICY)))
    v1 = invoke(args(world, "P", "x1", "--ablation", "A8", tasks="casp-v1"))
    assert v1.exit_code == EXIT_USAGE and "casp-dev only" in v1.stderr
    other = invoke(args(world, "B1", "x2", "--ablation", "A1"))
    assert other.exit_code == EXIT_USAGE and "system P only" in other.stderr
    unknown = invoke(args(world, "P", "x3", "--ablation", "A9"))
    assert unknown.exit_code == EXIT_USAGE and "unknown ablation" in unknown.stderr
    assert not run_dir(world, "x1").exists() and not run_dir(world, "x3").exists()


def test_p_without_a_generator_row_uses_the_blind_mock_in_the_mock_tier(
    world: World,
) -> None:
    blind = invoke(args(world, "P", "blind"))
    assert blind.exit_code == 0, blind.output + blind.stderr
    result = result_of(world, "blind", "casp-dev-01")
    # a valid but empty policy is an honest empty answer: no fallback, and no invented item
    assert result["items"] == [] and result["fell_back"] is False
    assert result["termination_reason"] == "no_results"
    assert costs_of(world, "blind")["casp-dev-01"]["generation_attempts"] == 3


def test_p_stops_the_whole_run_when_an_abandoned_thread_still_runs(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    from robosearch.casp import generate

    use_generator(monkeypatch, MockPolicyGenerator(default=fenced(CATALOG_POLICY)))
    release = threading.Event()
    worker = threading.Thread(target=lambda: release.wait(10.0), daemon=True)
    worker.start()
    real = generate.execute_policy

    def with_live_thread(*a: Any, **k: Any) -> Any:
        run = real(*a, **k)
        return dataclasses.replace(run, abandoned_threads_alive=1, abandoned_threads=(worker,))

    monkeypatch.setattr(generate, "execute_policy", with_live_thread)
    monkeypatch.setattr(cli_casp, "ABANDONED_WAIT_SEC", 0.05)
    try:
        stopped = invoke(args(world, "P", "p-abandon"))
    finally:
        release.set()
        worker.join(2.0)
    assert stopped.exit_code == EXIT_INCOMPLETE, stopped.output + stopped.stderr
    assert "abandoned at the deadline still run" in stopped.stdout
    assert "results stored: 1/2" in stopped.stdout  # the second task never started
    monkeypatch.setattr(generate, "execute_policy", real)
    again = invoke(args(world, "P", "p-abandon"))
    assert again.exit_code == 0, again.output + again.stderr
    assert "resumed (skipped): 1" in again.stdout


def test_p_a_stop_file_halts_before_the_next_task(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.casp import runtime_dir

    use_generator(monkeypatch, MockPolicyGenerator(default=fenced(CATALOG_POLICY)))
    original = runtime_dir.RunDirectory.create

    def create_with_stop(*a: Any, **k: Any) -> Any:
        directory = original(*a, **k)
        directory.request_stop()
        return directory

    monkeypatch.setattr(runtime_dir.RunDirectory, "create", staticmethod(create_with_stop))
    out = invoke(args(world, "P", "p-stop"))
    assert out.exit_code == EXIT_INCOMPLETE and "results stored: 0/2" in out.stdout


# ------------------------------------------------------------------------------------ B1
def test_b1_answers_with_the_existing_path_segments_and_the_search_caveat(world: World) -> None:
    out = invoke(args(world, "B1", "b1"))
    assert out.exit_code == 0, out.output + out.stderr
    manifest = json.loads((run_dir(world, "b1") / "manifest.json").read_text())
    assert manifest["pins"]["partition_id"].startswith("b1__b1-existing-path__")
    result = result_of(world, "b1", "casp-dev-01")
    assert result["fell_back"] is False and result["policy_id"] is None
    assert result["items"] and {i["kind"] for i in result["items"]} == {"segment"}
    ranks = [i["rank"] for i in result["items"]]
    assert ranks == list(range(1, len(ranks) + 1))
    assert [c["code"] for c in result["caveats"]] == ["non_exhaustive_search"]
    assert any("existing search path" in u for u in result["unresolved"])
    assert result["table"] is None
    cost = costs_of(world, "b1")["casp-dev-01"]
    assert cost["generation_attempts"] == 0 and cost["primitive_calls"] == 0


def test_b1_is_not_replayable_and_says_so(world: World) -> None:
    assert invoke(args(world, "B1", "b1r")).exit_code == 0
    replay = invoke(["replay", "--run-id", "b1r", "--mock"])
    assert replay.exit_code == 1 and "nothing was replayable" in replay.stderr


def test_b1_reports_a_failing_search_as_an_error_result_not_a_crash(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from robosearch.search.orchestrator import SearchOrchestrator

    def boom(self: Any, *a: Any, **k: Any) -> Any:
        raise RuntimeError("every leg failed")

    monkeypatch.setattr(SearchOrchestrator, "search", boom)
    out = invoke(args(world, "B1", "b1e"))
    assert out.exit_code == 0, out.output + out.stderr
    result = result_of(world, "b1e", "casp-dev-01")
    assert result["termination_reason"] == "error" and result["items"] == []


# ------------------------------------------------------------------------------------ B4
class TurnGenerator(MockPolicyGenerator):
    """Replies with the call of the turn, read from how many observations the prompt holds."""

    def __init__(self, calls_by_task: dict[str, list[dict[str, Any]]]) -> None:
        super().__init__()
        self.calls_by_task = calls_by_task
        self.prompts: list[str] = []

    def generate(
        self, request: PolicyRequest, *, timeout_sec: float | None = None
    ) -> GenerationResult:
        text = request.messages[0].content
        self.prompts.append(text)
        task = text.split("TASK_ID: ", 1)[1].split()[0]
        turn = text.count("Observation ")
        calls = self.calls_by_task[task]
        reply = json.dumps(calls[min(turn, len(calls) - 1)])
        return GenerationResult(
            text=reply,
            usage=Usage(calls=1, input_tokens=len(text) // 4, output_tokens=len(reply) // 4),
            request_sha256=request.content_sha256,
        )


def test_b4_runs_one_tool_call_per_turn_through_the_json_adapter(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    count: list[dict[str, Any]] = [
        {"tool": "episodes", "kwargs": {}},
        {"tool": "group_by", "args": ["$h1"], "kwargs": {"keys": ["task_type"]}},
        {"tool": "table", "args": ["$h2"], "kwargs": {"n": {"call": "count"}}},
        {"tool": "result", "kwargs": {"table": "$h3"}},
    ]
    generator = TurnGenerator({"casp-dev-01": count, "casp-dev-02": count})
    use_generator(monkeypatch, generator)
    out = invoke(args(world, "B4", "b4"))
    assert out.exit_code == 0, out.output + out.stderr
    manifest = json.loads((run_dir(world, "b4") / "manifest.json").read_text())
    assert manifest["pins"]["partition_id"].startswith("mock__casp-b4-v3__")
    result = result_of(world, "b4", "casp-dev-01")
    assert result["table"]["columns"] == ["task_type", "n"] and result["policy_id"] is None
    assert sum(row[1] for row in result["table"]["rows"]) == 6  # the six synthetic episodes
    cost = costs_of(world, "b4")["casp-dev-01"]
    assert cost["generation_attempts"] == 4 and cost["turns"] == 4 and cost["tokens_shown"] > 0
    assert cost["primitive_calls"] == 4 and cost["tool_errors"] == 0
    # the turn cap is the frozen llm_calls_max of the task (4 in the synthetic file)
    assert len(generator.prompts) == 8 and "at most 4 tool calls" in generator.prompts[0]
    options = json.loads((run_dir(world, "b4") / "run_info.json").read_text())["generator_options"]
    assert options["system"] == "B4" and len(options["prompt_sha256"]) == 64


def test_b4_stops_at_the_turn_cap_when_the_model_never_answers(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop: list[dict[str, Any]] = [{"tool": "episodes", "kwargs": {}}]
    use_generator(monkeypatch, TurnGenerator({"casp-dev-01": loop, "casp-dev-02": loop}))
    out = invoke(args(world, "B4", "b4cap"))
    assert out.exit_code == 0, out.output + out.stderr
    result = result_of(world, "b4cap", "casp-dev-01")
    assert result["termination_reason"] == "budget_exhausted" and result["items"] == []
    assert costs_of(world, "b4cap")["casp-dev-01"]["generation_attempts"] == 4


def test_b4_needs_a_generator_and_refuses_a_missing_example_file(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import shutil

    broken = tmp_path / "cfg"
    shutil.copytree(Path(cli_casp.__file__).resolve().parents[2] / "configs" / "casp", broken)
    (broken / "b4" / "examples.yaml").unlink()
    out = invoke(args(world, "B4", "b4x", "--config-dir", str(broken)))
    assert out.exit_code == EXIT_USAGE and "cannot render the B4 prompt" in out.stderr
    assert not run_dir(world, "b4x").exists()


# ---------------------------------------------------------------------- B4 task params
def b4_calls() -> dict[str, list[dict[str, Any]]]:
    done: list[dict[str, Any]] = [{"tool": "result", "kwargs": {"items": []}}]
    return {"casp-dev-01": done, "casp-dev-02": done, "casp-v1-01": done, "casp-v1-02": done}


def partition_of(w: World, run_id: str) -> str:
    manifest = json.loads((run_dir(w, run_id) / "manifest.json").read_text())
    return manifest["pins"]["partition_id"]


def test_b4_task_params_is_a_new_partition_and_shows_the_params_block(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator = TurnGenerator(b4_calls())
    use_generator(monkeypatch, generator)
    plain = invoke(args(world, "B4", "b4plain"))
    assert plain.exit_code == 0, plain.output + plain.stderr
    assert not any("Parameters of the request" in p for p in generator.prompts)
    generator.prompts.clear()
    out = invoke(args(world, "B4", "b4par", "--task-params"))
    assert out.exit_code == 0, out.output + out.stderr
    assert "task params: on" in out.stdout
    assert generator.prompts and all("Parameters of the request" in p for p in generator.prompts)
    assert '{"filters":{"robot_model":"franka_panda"}}' in generator.prompts[0]
    assert partition_of(world, "b4par") != partition_of(world, "b4plain")
    assert partition_of(world, "b4par").startswith("mock__casp-b4-v3__")  # same prompt version
    info = json.loads((run_dir(world, "b4par") / "run_info.json").read_text())
    assert info["generator_options"]["task_params"] is True
    plain_info = json.loads((run_dir(world, "b4plain") / "run_info.json").read_text())
    assert "task_params" not in plain_info["generator_options"]
    # the same flag again is the same partition (so a run can be resumed)
    again = invoke(args(world, "B4", "b4par2", "--task-params"))
    assert again.exit_code == 0, again.output + again.stderr
    assert partition_of(world, "b4par2") == partition_of(world, "b4par")


@pytest.mark.parametrize("system", ["P", "B1", "O"])
def test_task_params_is_refused_for_every_system_but_b4(
    world: World, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    use_generator(monkeypatch, scripted())
    out = invoke(
        args(world, system, "np", "--task-params", "--policies-dir", str(world.policies_dir))
    )
    assert out.exit_code == EXIT_USAGE, out.output + out.stderr
    assert "--task-params applies to system B4 only" in out.stderr
    assert not run_dir(world, "np").exists()


def test_task_params_on_casp_v1_needs_dev_and_never_touches_the_counted_ledger(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_generator(monkeypatch, TurnGenerator(b4_calls()))
    refused = invoke(args(world, "B4", "v1par", "--task-params", tasks="casp-v1"))
    assert refused.exit_code == EXIT_USAGE, refused.output + refused.stderr
    assert "needs --dev" in refused.stderr and not run_dir(world, "v1par").exists()
    ok = invoke(args(world, "B4", "v1par", "--task-params", "--dev", tasks="casp-v1"))
    assert ok.exit_code == 0, ok.output + ok.stderr
    assert "dev, not counted" in ok.stdout
    looks = json.loads((run_dir(world, "v1par") / "prereg.json").read_text())["looks"]
    assert looks and all(look["dev"] is True for look in looks)
    # the counted B4 look of the plain partition is still available
    plain = invoke(args(world, "B4", "v1plain", tasks="casp-v1"))
    assert plain.exit_code == 0, plain.output + plain.stderr
    looks = json.loads((run_dir(world, "v1plain") / "prereg.json").read_text())["looks"]
    assert [look["dev"] for look in looks] == [False, False]


def test_prompts_and_dry_run_print_the_task_params_option_only_when_set(world: World) -> None:
    base = json.loads(invoke(["prompts", "--json"]).stdout)
    assert "b4_task_params" not in base
    flagged = json.loads(invoke(["prompts", "--json", "--task-params"]).stdout)
    assert flagged.pop("b4_task_params") is True and flagged == base  # no pin changes
    text = invoke(["prompts", "--task-params"])
    assert "b4_task_params: True" in text.stdout
    dry = ["dry-run", "--tasks", "casp-dev", "--p8-dir", str(world.p8_dir), "--json"]
    plain = json.loads(invoke([*dry, "--system", "B4"]).stdout)
    assert "task_params" not in plain
    with_params = json.loads(invoke([*dry, "--system", "B4", "--task-params"]).stdout)
    assert with_params["task_params"] is True
    assert with_params["prefill_tokens_max"] > plain["prefill_tokens_max"]
    refused = invoke([*dry, "--system", "P", "--task-params"])
    assert refused.exit_code == EXIT_USAGE and "B4 only" in refused.stderr
