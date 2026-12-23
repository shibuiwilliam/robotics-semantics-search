"""The paired experiment harness on the mock tier with a fake attempt runner (ADR-0023 A-21)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from robosearch.agentic.base import AgentTask
from robosearch.agentic.config import AgentConfig, build_partition, load_agent_config
from robosearch.agentic.harness import (
    AgentExperiment,
    DrawExhaustedError,
    RunSummary,
    pre_registered_stop,
)
from robosearch.agentic.tools import EmptyToolbox, RoboSearchToolbox
from robosearch.providers.base import ERAgentRequest, ERAgentTurn, Usage
from robosearch.providers.mock_er import MockERAgent
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import ERAttemptOutcome
from robosearch.storage.agent_store import iter_agent_traces, list_agent_records
from robosearch.storage.lake_paths import LakePaths
from tests.unit.agentic._fakes import (
    FakeCatalog,
    FakePhysics,
    FakeSearcher,
    FakeSim,
    FakeVault,
    corpus_digest,
    fake_draw,
    make_episode,
    make_segment_doc,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def base_config() -> AgentConfig:
    return load_agent_config()


def small(config: AgentConfig, n_tasks: int, **updates: Any) -> AgentConfig:
    changes: dict[str, Any] = {
        "experiment": config.experiment.model_copy(update={"n_tasks": n_tasks})
    }
    changes.update(updates)
    return config.model_copy(update=changes)


class Spy:
    """Wraps a reasoner: counts live calls, can add a cost, can die after N calls."""

    def __init__(
        self,
        inner: Any,
        *,
        cost: float = 0.0,
        die_after: int | None = None,
        on_turn: Any = None,
    ) -> None:
        self._inner = inner
        self._cost = cost
        self._die_after = die_after
        self._on_turn = on_turn
        self.calls = 0

    @property
    def info(self) -> Any:
        return self._inner.info

    def close(self) -> None:
        return None

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        if self._die_after is not None and self.calls >= self._die_after:
            raise RuntimeError("killed")
        self.calls += 1
        if self._on_turn is not None:
            self._on_turn(request)
        turn = self._inner.agent_turn(request, timeout_sec=timeout_sec)
        if self._cost:
            usage = Usage(calls=1, input_tokens=100, output_tokens=10, cost_usd=self._cost)
            turn = dataclasses.replace(turn, usage=usage)
        return turn


class Rig:
    """One run directory, one lake, one fake simulator; ``experiment()`` builds a fresh harness
    over them (a restart after a kill is a second ``experiment()``)."""

    def __init__(self, tmp_path: Path, config: AgentConfig) -> None:
        self.config = config
        self.run_dir = tmp_path / "run"
        self.lake = LakePaths(root=(tmp_path / "lake").as_uri())
        self.physics = FakePhysics()
        self.sim = FakeSim(self.physics)
        self.vault = FakeVault(self.physics)
        info = MockERAgent().info
        self.partition = build_partition(config, provider=info.provider, model=info.model)

    def toolbox(self, task: AgentTask, arm: str) -> Any:
        if arm == "n":
            return EmptyToolbox()
        return RoboSearchToolbox(
            searcher=FakeSearcher([make_segment_doc(i, task_success=False) for i in range(3)]),
            catalog=FakeCatalog([make_episode(i, success=False, mode="slip") for i in range(3)]),
            declarations=self.config.search_declarations(),
        )

    def experiment(self, reasoner: Any | None = None, **kwargs: Any) -> AgentExperiment:
        return AgentExperiment(
            config=self.config,
            run_id="test",
            run_dir=self.run_dir,
            lake=self.lake,
            partition=self.partition,
            reasoner=reasoner or Spy(MockERAgent(max_attempts=2, search_calls=2)),
            runner=self.sim,
            reference_runner=self.sim,
            vault=self.vault,
            initial_frames=self.sim,
            toolbox_factory=self.toolbox,
            draw=fake_draw,
            **kwargs,
        )

    def records(self) -> list[tuple[str, str]]:
        return list_agent_records(self.lake, self.partition.partition_id)


@pytest.fixture
def rig(tmp_path: Path, base_config: AgentConfig) -> Rig:
    return Rig(tmp_path, small(base_config, 6))


# ------------------------------------------------------------------------------------- tasks
def test_tasks_are_written_and_frozen_before_any_model_call(rig: Rig) -> None:
    spy = Spy(MockERAgent())
    experiment = rig.experiment(spy)
    tasks = experiment.prepare_tasks()
    assert spy.calls == 0 and rig.sim.physics.runs == 0
    text = (rig.run_dir / "tasks.jsonl").read_bytes()
    manifest = json.loads((rig.run_dir / "manifest.json").read_text())
    import hashlib

    assert manifest["tasks_sha256"] == hashlib.sha256(text).hexdigest()
    assert manifest["status"] == "prepared" and manifest["n_tasks"] == 6
    assert manifest["partition_id"] == rig.partition.partition_id
    assert manifest["prompt_version"] == "er-agent-v1"
    scenarios = rig.config.experiment.scenarios
    assert [t.task_type for t in tasks] == [scenarios[i % 7] for i in range(6)]  # round robin
    assert [t.robot_model for t in tasks] == ["franka_panda", "ur5e_2f85"] * 3  # alternating
    assert [t.task_id for t in tasks] == [f"t{i:03d}" for i in range(6)]
    assert all(t.goal_sentence.endswith(".") and t.target_shape in t.goal_sentence for t in tasks)
    # a second harness reads the frozen file; a tampered file is refused
    again = rig.experiment().prepare_tasks()
    assert [t.params_sha256 for t in again] == [t.params_sha256 for t in tasks]
    (rig.run_dir / "tasks.jsonl").write_bytes(text + b"\n")
    with pytest.raises(ValueError, match="differs from the digest"):
        rig.experiment().prepare_tasks()


def test_scene_seeds_are_the_tag_10_streams_and_fresh_against_the_corpus(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    config = small(base_config, 4)
    plain = Rig(tmp_path / "a", config).experiment().prepare_tasks()
    colliding = corpus_digest(config.experiment.scenarios, config.experiment.robots, 2)
    rig = Rig(tmp_path / "b", config)
    redrawn = rig.experiment(corpus_digests={colliding}).prepare_tasks()
    assert plain[2].params_sha256 == colliding
    assert redrawn[2].params_sha256 != colliding
    assert [t.params_sha256 for t in redrawn if t.task_id != "t002"] == [
        t.params_sha256 for t in plain if t.task_id != "t002"
    ]
    manifest = json.loads((rig.run_dir / "manifest.json").read_text())
    assert manifest["redraws"] == {"t002": 1}  # the draw index is recorded


def test_a_corpus_that_always_collides_is_an_error(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    config = small(base_config, 1)
    config = config.model_copy(
        update={"experiment": config.experiment.model_copy(update={"max_scene_redraws": 0})}
    )
    rig = Rig(tmp_path, config)
    digest = corpus_digest(config.experiment.scenarios, config.experiment.robots, 0)
    with pytest.raises(DrawExhaustedError):
        rig.experiment(corpus_digests={digest}).prepare_tasks()


def test_the_real_sampler_draws_reproducible_scenes_without_mujoco(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    config = small(base_config, 14)
    first = Rig(tmp_path / "a", config)
    second = Rig(tmp_path / "b", config)
    from robosearch.sim.attempt import draw_scene

    kwargs: dict[str, Any] = {"draw": draw_scene}
    a = AgentExperiment(**{**_kw(first), **kwargs}).prepare_tasks()
    b = AgentExperiment(**{**_kw(second), **kwargs}).prepare_tasks()
    assert [t.params_sha256 for t in a] == [t.params_sha256 for t in b]
    assert len({t.params_sha256 for t in a}) == 14
    assert sorted({t.task_type for t in a}) == list(config.experiment.scenarios)
    assert [t.robot_model for t in a[:4]] == ["franka_panda", "ur5e_2f85"] * 2


def _kw(rig: Rig) -> dict[str, Any]:
    return {
        "config": rig.config,
        "run_id": "test",
        "run_dir": rig.run_dir,
        "lake": rig.lake,
        "partition": rig.partition,
        "reasoner": Spy(MockERAgent()),
        "runner": rig.sim,
        "reference_runner": rig.sim,
        "vault": rig.vault,
        "initial_frames": rig.sim,
        "toolbox_factory": rig.toolbox,
    }


def test_arm_order_is_drawn_per_instance_with_tag_11(rig: Rig) -> None:
    import numpy as np

    experiment = rig.experiment()
    orders = [experiment.arm_order(i) for i in range(40)]
    for i, order in enumerate(orders):
        draw = int(
            np.random.default_rng(np.random.SeedSequence(7001, spawn_key=(11, i))).integers(0, 2)
        )
        assert order == (("n", "t") if draw == 0 else ("t", "n"))
    assert ("n", "t") in orders and ("t", "n") in orders


# ---------------------------------------------------------------------------- the e2e mock run
def test_end_to_end_mock_run_of_six_pairs(rig: Rig) -> None:
    baseline: dict[str, int] = {}

    def check_sealed(request: ERAgentRequest) -> None:
        # the vault is opened between episodes, never while an episode's turns are running
        if len(request.messages) == 1:  # turn 0 of a new episode
            baseline["revealed"] = len(rig.vault.revealed)
        assert len(rig.vault.revealed) == baseline["revealed"]

    spy = Spy(MockERAgent(max_attempts=2, search_calls=2), on_turn=check_sealed)
    experiment = rig.experiment(spy)
    summary = experiment.run()
    assert summary.status == "complete" and summary.stop_reason is None
    assert (summary.pairs_total, summary.pairs_done, summary.pairs_excluded) == (6, 6, 0)
    assert summary.episodes == 12 and summary.invalid_turns == 0
    # every pair has both arms, revealed, and an arm-S reference outcome
    assert len(rig.records()) == 12
    traces = list(iter_agent_traces(rig.lake, rig.partition.partition_id))
    assert all(t.reveal is not None for t in traces)
    assert {t.partition.partition_id for t in traces} == {rig.partition.partition_id}
    assert len(experiment.reference_outcomes()) == 6
    # arm n never touched a search tool; arm t did
    for trace in traces:
        names = {t.tool_call.name for t in trace.turns if t.tool_call}
        assert (names & {"search_past_cases", "similar_to_current"}) == (
            set() if trace.arm == "n" else {"search_past_cases", "similar_to_current"}
        )
    # the arms ran in the drawn order (costs.jsonl is written in run order)
    costs = [json.loads(line) for line in (rig.run_dir / "costs.jsonl").read_text().splitlines()]
    for i in range(6):
        ran = tuple(c["arm"] for c in costs if c["task_id"] == f"t{i:03d}")
        assert ran == experiment.arm_order(i)
    # the summary holds no success rate (no effect peeking)
    assert not any("success" in f.name for f in dataclasses.fields(RunSummary))
    # a second run does nothing: no model call, no physics
    calls, runs = spy.calls, rig.physics.runs
    assert experiment.run().status == "complete"
    assert (spy.calls, rig.physics.runs) == (calls, runs)
    # no leakage in the request streams
    manifest = json.loads((rig.run_dir / "manifest.json").read_text())
    assert manifest["status"] == "complete"
    assert not (rig.run_dir / "audit.jsonl").exists()


def test_a_pilot_runs_only_the_first_pairs_and_the_run_stays_open(rig: Rig) -> None:
    experiment = rig.experiment()
    summary = experiment.run(pairs=2)
    assert summary.pairs_done == 2 and summary.status == "running"
    assert len(rig.records()) == 4
    assert experiment.run().status == "complete"  # the rest follows


def test_a_killed_run_resumes_from_the_journal_without_repeating_a_turn(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    config = small(base_config, 3)
    whole = Rig(tmp_path / "whole", config)
    counter = Spy(MockERAgent(max_attempts=2, search_calls=2))
    whole.experiment(counter).run()
    total = counter.calls

    killed = Rig(tmp_path / "killed", config)
    first = Spy(MockERAgent(max_attempts=2, search_calls=2), die_after=total // 2)
    with pytest.raises(RuntimeError, match="killed"):
        killed.experiment(first).run()
    assert 0 < len(killed.records()) < len(whole.records())
    second = Spy(MockERAgent(max_attempts=2, search_calls=2))
    summary = killed.experiment(second).run()
    assert summary.status == "complete"
    assert first.calls + second.calls == total  # no turn was asked twice
    for key in whole.records():
        a = (whole.lake, key)
        b = (killed.lake, key)
        trace_a = next(
            t
            for t in iter_agent_traces(a[0], whole.partition.partition_id)
            if (t.task_id, t.arm) == key
        )
        trace_b = next(
            t
            for t in iter_agent_traces(b[0], killed.partition.partition_id)
            if (t.task_id, t.arm) == key
        )
        assert trace_a.canonical_bytes() == trace_b.canonical_bytes()


# ---------------------------------------------------------------------------------- kill switch
def test_the_stop_file_ends_the_run_cleanly_and_it_resumes(rig: Rig) -> None:
    rig.run_dir.mkdir(parents=True)
    (rig.run_dir / "STOP").write_text("")
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0))
    experiment = rig.experiment(spy)
    summary = experiment.run()
    assert summary.status == "stopped" and summary.stop_reason == "stop_file"
    assert spy.calls == 0
    (rig.run_dir / "STOP").unlink()
    assert experiment.run().status == "complete"


def test_the_stop_file_is_checked_before_every_model_turn(rig: Rig) -> None:
    def touch(request: ERAgentRequest) -> None:
        del request
        if spy.calls == 3:
            (rig.run_dir / "STOP").write_text("")

    spy = Spy(MockERAgent(max_attempts=2, search_calls=0), on_turn=touch)
    summary = rig.experiment(spy).run()
    assert summary.status == "stopped" and summary.stop_reason == "stop_file"
    assert spy.calls == 3  # the turn in flight finished; the next one never started


def test_max_usd_is_enforced_before_every_request_and_resumable(rig: Rig) -> None:
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.5)
    experiment = rig.experiment(spy, max_usd=1.0)
    summary = experiment.run()
    assert summary.status == "stopped" and summary.stop_reason == "max_usd"
    assert spy.calls == 2  # 0.5 + 0.5 reaches the cap; no third request
    assert summary.usd == 0.0  # the episode in flight has not finished: costs are per episode
    cheap = Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.01)
    done = rig.experiment(cheap, max_usd=100.0).run()
    assert done.status == "complete"
    assert cheap.calls == _TURNS_TOTAL - 2  # the two paid turns came back from the journal


_TURNS_TOTAL = 6 * 2 * 3  # 6 pairs x 2 arms x (attempt, attempt, finish)


def test_the_ledger_delta_can_stop_the_run(rig: Rig) -> None:
    spent = {"usd": 0.0}

    def tick(request: ERAgentRequest) -> None:
        del request
        spent["usd"] += 0.3

    spy = Spy(MockERAgent(max_attempts=2, search_calls=0), on_turn=tick)
    experiment = rig.experiment(spy, max_usd=1.0, spent_usd=lambda: spent["usd"])
    summary = experiment.run()
    assert summary.stop_reason == "max_usd" and spy.calls == 4  # 4 x 0.3 >= 1.0


def test_max_total_calls_stops_the_run(rig: Rig) -> None:
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.01)
    summary = rig.experiment(spy, max_total_calls=5).run()
    assert summary.status == "stopped" and summary.stop_reason == "max_total_calls"
    assert spy.calls == 5


# -------------------------------------------------------------------------- pre-registered stops
def test_pre_registered_stop_rule_pure_function() -> None:
    kw: dict[str, Any] = {
        "estimate_usd_per_pair": 0.175,
        "max_invalid_call_rate": 0.30,
        "max_cost_multiple": 1.5,
    }
    assert pre_registered_stop(turns=100, invalid_turns=30, usd=1.0, pairs=12, **kw) is None
    assert (
        pre_registered_stop(turns=100, invalid_turns=31, usd=1.0, pairs=12, **kw)
        == "invalid_call_rate"
    )
    assert pre_registered_stop(turns=100, invalid_turns=0, usd=12 * 0.2624, pairs=12, **kw) is None
    assert (
        pre_registered_stop(turns=100, invalid_turns=0, usd=12 * 0.27, pairs=12, **kw)
        == "cost_multiple"
    )
    assert pre_registered_stop(turns=0, invalid_turns=0, usd=0.0, pairs=0, **kw) is None


def test_invalid_call_rate_after_twelve_pairs_stops_the_run(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 14))
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0, invalid_call_every=2))
    experiment = rig.experiment(spy)
    summary = experiment.run()
    assert summary.status == "stopped" and summary.stop_reason == "invalid_call_rate"
    assert summary.pairs_done == 12 and (summary.invalid_call_rate or 0) > 0.30
    assert len(rig.records()) == 24
    # the stop is for the orchestrator: resuming it takes an explicit override
    again = experiment.run()
    assert again.status == "stopped" and again.pairs_done == 12
    resumed = experiment.run(override_stop=True)
    assert resumed.pairs_done == 14 and resumed.status == "complete"


def test_cost_multiple_after_twelve_pairs_stops_the_run(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    rig = Rig(tmp_path, small(base_config, 13))
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.2)
    summary = rig.experiment(spy, estimate_usd_per_pair=0.175).run()
    assert summary.stop_reason == "cost_multiple" and summary.pairs_done == 12
    # a generous estimate does not stop
    other = Rig(tmp_path / "other", small(base_config, 13))
    ok = other.experiment(
        Spy(MockERAgent(max_attempts=2, search_calls=0), cost=0.2), estimate_usd_per_pair=5.0
    )
    assert ok.run().status == "complete"


def test_no_pre_registered_stop_fires_before_twelve_pairs(rig: Rig) -> None:
    spy = Spy(MockERAgent(max_attempts=2, search_calls=0, invalid_call_every=2))
    summary = rig.experiment(spy).run()
    assert summary.status == "complete" and summary.pairs_done == 6
    assert (summary.invalid_call_rate or 0) > 0.30  # high, but the rule reads only 12 pairs


# ------------------------------------------------------------------- infrastructure failures
def test_an_infrastructure_failure_is_rerun_once(rig: Rig) -> None:
    rig.physics.crash_next = 1
    experiment = rig.experiment()
    summary = experiment.run()
    assert summary.status == "complete" and summary.pairs_done == 6 and summary.pairs_excluded == 0
    lines = (rig.run_dir / "infra_failures.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["error_class"] == "AttemptInfrastructureError"


def test_a_pair_that_fails_twice_is_excluded_from_both_arms(rig: Rig) -> None:
    rig.physics.crash_next = 2
    experiment = rig.experiment()
    summary = experiment.run()
    assert summary.pairs_excluded == 1 and summary.pairs_done == 5
    excluded = [json.loads(x) for x in (rig.run_dir / "excluded.jsonl").read_text().splitlines()]
    assert [e["task_id"] for e in excluded] == ["t000"]
    assert summary.status == "complete"
    # the excluded pair is not counted in the cost totals either
    assert summary.episodes == 10
    # a restart does not retry an excluded pair
    again = rig.experiment().run()
    assert again.pairs_excluded == 1 and again.pairs_done == 5


# --------------------------------------------------------------------------------- the audit
def test_a_leaking_prompt_stops_the_run_at_the_first_violation(
    tmp_path: Path, base_config: AgentConfig
) -> None:
    leaky = small(
        base_config,
        3,
        prompts=base_config.prompts.model_copy(
            update={"attempt_result": "Attempt {attempt_index} ran and the object did slip."}
        ),
    )
    rig = Rig(tmp_path, leaky)
    rig.physics.always = ERAttemptOutcome(
        task_success=False, failure_mode=FailureMode.slip, duration_sec=7.0
    )
    summary = rig.experiment().run()
    assert summary.status == "stopped" and summary.stop_reason == "leakage_audit"
    findings = [json.loads(x) for x in (rig.run_dir / "audit.jsonl").read_text().splitlines()]
    assert {f["term"] for f in findings} == {"slip"} and findings[0]["kind"] == "outcome"
    # an outcome that is a success has no failure word to leak
    clean = Rig(tmp_path / "clean", small(base_config, 2))
    clean.physics.always = ERAttemptOutcome(
        task_success=True, failure_mode=FailureMode.none, duration_sec=7.0
    )
    assert clean.experiment().run().status == "complete"


def test_request_streams_never_contain_a_physics_outcome(rig: Rig) -> None:
    """Guard 5: a scripted mock run over fake physics that fails often; no ground-truth string is
    in any message of any request (arm t: outside the rows of other, corpus episodes)."""
    spy = Spy(MockERAgent(max_attempts=2, search_calls=2))
    rig.experiment(spy).run()
    failing = {
        o.failure_mode.value
        for o in rig.physics.outcomes.values()
        if o.failure_mode is not FailureMode.none
    }
    assert failing  # not vacuous: the fake physics produced failures
    for stream in sorted((rig.run_dir / "requests").glob("*.jsonl")):
        arm = stream.stem.rsplit("__", 1)[1]
        for line in stream.read_text().splitlines():
            row = json.loads(line)
            if row["role"] == "model":
                continue
            texts = [row.get("text", "")]
            texts += [
                r["text"]
                for r in row.get("tool_results", [])
                if arm == "n" or r["name"] == "run_attempt"
            ]
            blob = " ".join(texts).lower()
            for word in (*failing, "task_success", "failure_mode"):
                assert word not in blob, (stream.name, word)
    # the sealed outcomes themselves were revealed only through the vault, after the episodes
    assert set(rig.vault.revealed) <= set(rig.physics.outcomes)
