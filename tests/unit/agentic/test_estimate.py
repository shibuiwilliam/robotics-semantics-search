"""The dry-run estimate of an E1 run (ADR-0023 A-21 "Budget"): pure arithmetic over the config."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from robosearch.agentic.config import AgentConfig, load_agent_config
from robosearch.agentic.estimate import (
    TokenModel,
    arm_estimate,
    completed_pairs,
    run_estimate,
    usd_of,
)

pytestmark = pytest.mark.unit

MODEL = TokenModel(
    image_tokens=258,
    chars_per_token=4.0,
    tool_declaration_tokens=200,
    history_growth_tokens_per_turn=400,
    input_safety_factor=1.1,
)


@pytest.fixture(scope="module")
def config() -> AgentConfig:
    return load_agent_config()


def test_the_arm_shapes_are_those_of_a21(config: AgentConfig) -> None:
    n, t = arm_estimate(config, "n", MODEL), arm_estimate(config, "t", MODEL)
    assert (n.turns, t.turns) == (4, 7)
    assert n.output_tokens == 4 * 600 and t.output_tokens == 7 * 600
    assert t.input_tokens > 2 * n.input_tokens  # more turns, more declarations, tool results


def test_the_input_tokens_follow_the_formula_turn_by_turn(config: AgentConfig) -> None:
    """Arm N, 4 turns, 2 attempts: frames 1, 5, 9, 9 and growth 0, 1, 2, 3 earlier turns."""
    from robosearch.agentic.estimate import _prompt_tokens  # pyright: ignore[reportPrivateUsage]

    text = _prompt_tokens(config, "n", MODEL)
    expected = sum(
        math.ceil((frames * 258 + text + 2 * 200 + k * 400) * 1.1)
        for k, frames in enumerate((1, 5, 9, 9))
    )
    assert arm_estimate(config, "n", MODEL).input_tokens == expected


def test_arm_t_carries_the_tool_sentence_and_six_declarations(config: AgentConfig) -> None:
    from robosearch.agentic.estimate import _prompt_tokens  # pyright: ignore[reportPrivateUsage]

    assert _prompt_tokens(config, "t", MODEL) > _prompt_tokens(config, "n", MODEL)
    cheaper = TokenModel(258, 4.0, 0, 400, 1.1)
    assert (
        arm_estimate(config, "t", MODEL).input_tokens
        > arm_estimate(config, "t", cheaper).input_tokens
    )


def test_usd_and_the_run_totals(config: AgentConfig) -> None:
    est = run_estimate(
        config, MODEL, pairs=6, done_pairs=2, input_usd_per_mtok=2.0, output_usd_per_mtok=10.0
    )
    usd_n, usd_t = est.usd(est.arm_n), est.usd(est.arm_t)
    assert usd_n is not None and usd_t is not None
    per_pair = usd_n + usd_t
    assert est.usd_per_pair == pytest.approx(per_pair)
    assert est.calls_per_pair == 11 and est.total_calls == 66 and est.remaining_calls == 44
    assert est.remaining_pairs == 4
    assert est.total_usd == pytest.approx(6 * per_pair)
    assert est.remaining_usd == pytest.approx(4 * per_pair)
    assert usd_of(1_000_000, 1_000_000, 2.0, 10.0) == pytest.approx(12.0)
    # the ADR's reference ($0.175 per pair at $2 / $10) is within a factor of 1.5 of the model
    assert 0.67 < per_pair / config.budget.expected_usd_per_pair < 1.5


def test_without_prices_the_cost_is_none_but_calls_and_tokens_stay(config: AgentConfig) -> None:
    est = run_estimate(config, MODEL, pairs=100)
    assert est.usd_per_pair is None and est.total_usd is None and est.remaining_usd is None
    assert est.total_calls == 1100 and est.input_tokens_per_pair > 0


def test_done_pairs_never_exceed_the_total_and_bad_input_is_rejected(config: AgentConfig) -> None:
    assert run_estimate(config, MODEL, pairs=3, done_pairs=9).remaining_pairs == 0
    with pytest.raises(ValueError, match=">= 0"):
        run_estimate(config, MODEL, pairs=-1)
    with pytest.raises(ValueError, match="chars_per_token"):
        TokenModel(258, 0.0, 200, 400, 1.1)
    with pytest.raises(ValueError, match="input_safety_factor"):
        TokenModel(258, 4.0, 200, 400, 0.5)


def test_completed_pairs_counts_pairs_with_both_arms_that_are_not_excluded(tmp_path: Path) -> None:
    assert completed_pairs(tmp_path / "absent") == 0
    lines = [
        {"task_id": "t000", "arm": "n"},
        {"task_id": "t000", "arm": "t"},
        {"task_id": "t001", "arm": "n"},  # one arm only
        {"task_id": "t002", "arm": "n"},
        {"task_id": "t002", "arm": "t"},
        {"task_id": "t002", "arm": "t"},  # a re-run line of the same episode
        {"task_id": "t003", "arm": "n"},
        {"task_id": "t003", "arm": "t"},
    ]
    (tmp_path / "costs.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8"
    )
    (tmp_path / "excluded.jsonl").write_text(
        json.dumps({"task_id": "t003", "arm": "t", "reason": "infrastructure"}) + "\n",
        encoding="utf-8",
    )
    assert completed_pairs(tmp_path) == 2  # t000 and t002
