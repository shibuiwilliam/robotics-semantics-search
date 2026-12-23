"""The E1 configuration and prompt set (ADR-0023 A-21, A-24)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from robosearch.agentic.audit import outcome_terms
from robosearch.agentic.config import (
    AgentConfig,
    AgentConfigError,
    build_partition,
    default_config_path,
    load_agent_config,
    prompt_set_sha256,
)
from robosearch.schemas.episode import FailureMode
from robosearch.schemas.er import AGENT_SEARCH_TOOL_NAMES, parse_partition_id

pytestmark = pytest.mark.unit

# Re-pinned at P7-RV3f (before any paid call): the frame labels carry no realised time (A-34), so
# the system instruction, the task prompt and `attempt_result` changed. The prompt version id stays
# er-agent-v1 because no run used the earlier text (previous pin 82adb2d98a86...).
PROMPT_SET_SHA256 = "03ce572f6737b4d965e60729d6f9f1f101d3acee66ce0a315469df037745513c"


@pytest.fixture(scope="module")
def config() -> AgentConfig:
    return load_agent_config()


def test_the_numbers_of_a21(config: AgentConfig) -> None:
    exp, limits, stats, stops = config.experiment, config.limits, config.statistics, config.stops
    assert exp.n_tasks == 100 and exp.scene_seed == 7001
    assert (exp.scene_tag, exp.order_tag) == (10, 11)
    assert exp.pilot_pairs == 6
    assert (limits.max_attempts, limits.max_turns, limits.max_tool_calls) == (3, 12, 6)
    assert config.generation.thinking_level == "low"
    assert config.generation.max_output_tokens == 2048
    assert config.tools.result_max_tokens == 600 and config.tools.min_group_n == 5
    assert config.tools.max_top_k == 5 and config.tools.default_top_k == 3
    assert stats.alpha == 0.05 and stats.bootstrap_resamples == 2000
    assert (stats.bootstrap_seed, stats.bootstrap_spawn_key) == (7001, (7, 101))
    assert stats.insufficient_n == 20 and stats.max_excluded_pairs == 5
    assert stops.check_after_pairs == 12
    assert stops.max_invalid_call_rate == 0.30 and stops.max_cost_multiple == 1.5
    assert stops.max_usd_multiple == 1.25 and stops.max_calls_multiple == 1.25
    assert config.version == "er-agent-v1"


def test_round_robin_gives_the_scenario_quotas(config: AgentConfig) -> None:
    scenarios = config.experiment.scenarios
    counts = [sum(1 for i in range(100) if i % len(scenarios) == k) for k in range(len(scenarios))]
    assert counts == [15, 15, 14, 14, 14, 14, 14]
    assert len(scenarios) == 7 and list(scenarios) == sorted(scenarios)


def test_prompt_set_is_pinned(config: AgentConfig) -> None:
    assert prompt_set_sha256(config) == PROMPT_SET_SHA256


def test_arms_n_and_t_differ_by_exactly_one_sentence(config: AgentConfig) -> None:
    kwargs = {
        "robot_model": "franka_panda",
        "task_type": "stack",
        "target_shape": "box",
        "goal_sentence": config.goal_sentence("stack", "box"),
    }
    n = config.task_prompt(arm="n", **kwargs)
    t = config.task_prompt(arm="t", **kwargs)
    assert t == f"{n} {config.prompts.tool_sentence}"
    assert "database of past simulated cases" in config.prompts.tool_sentence
    assert "database" not in n


def test_prompts_do_not_name_the_scene_material_or_controller_style(config: AgentConfig) -> None:
    text = " ".join(
        [
            config.prompts.system_instruction,
            config.prompts.task_prompt,
            *config.prompts.goal_sentences.values(),
        ]
    ).lower()
    for word in ("material", "mass", "friction", "style", "aggressive", "cautious"):
        assert word not in text


def test_no_harness_text_contains_an_outcome_word(config: AgentConfig) -> None:
    """The leakage audit greps the harness-written text for these strings; the prompt set must be
    free of them, or every run would be flagged."""
    terms = outcome_terms(m.value for m in FailureMode)
    prompts = config.prompts.model_dump()
    texts = [v for v in prompts.values() if isinstance(v, str)]
    texts += list(config.prompts.goal_sentences.values())
    for term in terms:
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", re.IGNORECASE)
        assert not any(pattern.search(t) for t in texts), term


def test_declarations_cover_the_six_tools_and_carry_their_schemas(config: AgentConfig) -> None:
    names = [d.name for d in config.all_declarations()]
    assert names == [*AGENT_SEARCH_TOOL_NAMES, "run_attempt", "finish"]
    assert [d.name for d in config.action_declarations()] == ["run_attempt", "finish"]
    run_attempt = config.declaration("run_attempt")
    assert set(run_attempt.parameters_schema["properties"]) == {  # type: ignore[arg-type]
        "grasp_strength",
        "approach_speed_mps",
        "lift_speed_mps",
        "ik_gain_per_sec",
    }


def test_partition_is_one_per_run_and_follows_the_d5_rule(config: AgentConfig) -> None:
    partition = build_partition(config, provider="gemini_api", model="gemini-robotics-er-2-preview")
    slug, version, hash8 = parse_partition_id(partition.partition_id)
    assert (slug, version) == ("gemini-robotics-er-2-preview", "er-agent-v1")
    assert hash8 == partition.options_sha256[:8]
    assert partition.options["store"] is False
    assert partition.options["thinking_level"] == "low"
    assert sorted(partition.options["tools"]) == sorted(  # type: ignore[arg-type]
        [*AGENT_SEARCH_TOOL_NAMES, "run_attempt", "finish"]
    )
    # a changed cap is a different partition
    changed = config.model_copy(
        update={"generation": config.generation.model_copy(update={"max_output_tokens": 1024})}
    )
    other = build_partition(changed, provider="gemini_api", model="gemini-robotics-er-2-preview")
    assert other.partition_id != partition.partition_id


def test_the_loader_rejects_malformed_files(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_config_path().read_text())
    bad = {**raw, "experiment": {**raw["experiment"], "scenarios": ["stack", "bin_place"]}}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(bad))  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(AgentConfigError, match="name order"):
        load_agent_config(path)
    missing = {**raw, "tools": {**raw["tools"], "descriptions": {"finish": "x"}}}
    path.write_text(yaml.safe_dump(missing))  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(AgentConfigError, match="descriptions"):
        load_agent_config(path)
    with pytest.raises(AgentConfigError, match="cannot read"):
        load_agent_config(tmp_path / "absent.yaml")


def test_the_initial_frame_is_rendered_not_an_attempt_so_the_knob_key_is_gone(
    config: AgentConfig, tmp_path: Path
) -> None:
    """``I0`` comes from ``render_initial`` (P7-E2c): ``experiment.initial_knobs`` no longer exists,
    and the file that still names it is rejected (``extra="forbid"``). Neither the prompt-set pin
    nor the partition id covers the ``experiment`` block, so both stay as they were."""
    assert "initial_knobs" not in type(config.experiment).model_fields
    raw = yaml.safe_load(default_config_path().read_text())
    assert "initial_knobs" not in raw["experiment"]
    stale = {**raw, "experiment": {**raw["experiment"], "initial_knobs": {"grasp_strength": 0.8}}}
    path = tmp_path / "stale.yaml"
    path.write_text(yaml.safe_dump(stale))  # pyright: ignore[reportUnknownMemberType]
    with pytest.raises(AgentConfigError, match="initial_knobs"):
        load_agent_config(path)
    assert prompt_set_sha256(config) == PROMPT_SET_SHA256


def test_the_budget_block_is_the_a21_arm_shapes(config: AgentConfig) -> None:
    budget = config.budget
    assert (budget.arm_n.turns, budget.arm_n.attempts, budget.arm_n.tool_calls) == (4, 2, 0)
    assert (budget.arm_t.turns, budget.arm_t.attempts, budget.arm_t.tool_calls) == (7, 2, 3)
    assert budget.expected_calls_per_pair == 11 == budget.arm_n.turns + budget.arm_t.turns
    assert budget.expected_usd_per_pair == 0.175
    assert budget.output_tokens_per_turn == 600 and budget.tool_result_tokens == 500


def test_an_inconsistent_budget_is_rejected(tmp_path: Path) -> None:
    raw = yaml.safe_load(default_config_path().read_text())
    path = tmp_path / "budget.yaml"
    for change, message in (
        ({"expected_calls_per_pair": 12}, "expected_calls_per_pair"),
        ({"arm_n": {"turns": 4, "attempts": 2, "tool_calls": 1}}, "arm n has no tools"),
        ({"arm_t": {"turns": 4, "attempts": 2, "tool_calls": 3}}, "turns must cover"),
    ):
        bad = {**raw, "budget": {**raw["budget"], **change}}
        path.write_text(yaml.safe_dump(bad))  # pyright: ignore[reportUnknownMemberType]
        with pytest.raises(AgentConfigError, match=message):
            load_agent_config(path)
