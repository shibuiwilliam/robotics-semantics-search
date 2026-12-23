"""The dry-run estimate of an E1 run: calls, tokens and USD per arm and in total (A-21 "Budget").

Pure arithmetic over :class:`~robosearch.agentic.config.AgentConfig` (the prompt text, the arm
shapes of the A-21 budget) and a :class:`TokenModel` (the coefficients of
``configs/pipeline/er/tokens.yaml`` ``er_agent``, filled in by the caller: ``agentic`` never imports
the provider module that reads them). No file access except :func:`completed_pairs`, no network, no
model.

Per model turn ``k`` of an episode (0-based) the input is

``(frames * image_tokens + prompt_text_tokens + declared * tool_declaration_tokens
   + k * history_growth_tokens_per_turn + tool_results_so_far * tool_result_tokens)
  * input_safety_factor``

where ``frames = 1 + 4 * attempts_so_far`` (``I0`` and four frames per attempt: the whole history is
resent every turn). An episode runs its tool calls first, then its attempts, then ``finish``; turns
beyond that (an invalid call, the forced finish) carry the full history. The output is
``output_tokens_per_turn`` per turn. The result is an ESTIMATE (the pilot replaces it); the
reference figure of the ADR (``expected_usd_per_pair``) is printed next to it, never used for a
limit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, cast

from robosearch.agentic.config import AgentConfig, ArmBudget
from robosearch.schemas.er import AGENT_ACTION_TOOL_NAMES, AGENT_SEARCH_TOOL_NAMES, AgentArm

__all__ = [
    "ArmEstimate",
    "RunEstimate",
    "TokenModel",
    "arm_estimate",
    "completed_pairs",
    "run_estimate",
    "usd_of",
]

FRAMES_PER_ATTEMPT: Final[int] = 4


@dataclass(frozen=True, slots=True)
class TokenModel:
    """Token coefficients (``tokens.yaml`` ``er_agent`` and the image rule); estimates."""

    image_tokens: int
    chars_per_token: float
    tool_declaration_tokens: int
    history_growth_tokens_per_turn: int
    input_safety_factor: float

    def __post_init__(self) -> None:
        if min(self.image_tokens, self.tool_declaration_tokens) < 0:
            raise ValueError("token counts must be >= 0")
        if self.history_growth_tokens_per_turn < 0:
            raise ValueError("history_growth_tokens_per_turn must be >= 0")
        if not (math.isfinite(self.chars_per_token) and self.chars_per_token > 0):
            raise ValueError("chars_per_token must be finite and > 0")
        if not (math.isfinite(self.input_safety_factor) and self.input_safety_factor >= 1.0):
            raise ValueError("input_safety_factor must be finite and >= 1")


@dataclass(frozen=True, slots=True)
class ArmEstimate:
    """One episode of one arm."""

    arm: AgentArm
    turns: int
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class RunEstimate:
    """``pairs`` pairs of arms N and T, of which ``done_pairs`` are already in the run directory.

    ``usd_*`` are ``None`` without a price. ``remaining_*`` are what the next ``run`` command will
    spend (the figure the user approves); ``total_*`` are the whole run (what the limits default
    to, because the harness counts a resumed run cumulatively).
    """

    pairs: int
    done_pairs: int
    arm_n: ArmEstimate
    arm_t: ArmEstimate
    input_usd_per_mtok: float | None
    output_usd_per_mtok: float | None

    @property
    def remaining_pairs(self) -> int:
        return max(0, self.pairs - self.done_pairs)

    @property
    def calls_per_pair(self) -> int:
        return self.arm_n.turns + self.arm_t.turns

    @property
    def input_tokens_per_pair(self) -> int:
        return self.arm_n.input_tokens + self.arm_t.input_tokens

    @property
    def output_tokens_per_pair(self) -> int:
        return self.arm_n.output_tokens + self.arm_t.output_tokens

    @property
    def total_calls(self) -> int:
        return self.calls_per_pair * self.pairs

    @property
    def remaining_calls(self) -> int:
        return self.calls_per_pair * self.remaining_pairs

    def usd(self, arm: ArmEstimate) -> float | None:
        if self.input_usd_per_mtok is None or self.output_usd_per_mtok is None:
            return None
        return usd_of(
            arm.input_tokens, arm.output_tokens, self.input_usd_per_mtok, self.output_usd_per_mtok
        )

    @property
    def usd_per_pair(self) -> float | None:
        n, t = self.usd(self.arm_n), self.usd(self.arm_t)
        return None if n is None or t is None else n + t

    @property
    def total_usd(self) -> float | None:
        per = self.usd_per_pair
        return None if per is None else per * self.pairs

    @property
    def remaining_usd(self) -> float | None:
        per = self.usd_per_pair
        return None if per is None else per * self.remaining_pairs


def usd_of(
    input_tokens: int, output_tokens: int, input_usd_per_mtok: float, output_usd_per_mtok: float
) -> float:
    """USD of a token count at per-million-token prices."""
    return (input_tokens * input_usd_per_mtok + output_tokens * output_usd_per_mtok) / 1_000_000.0


def _prompt_tokens(config: AgentConfig, arm: AgentArm, model: TokenModel) -> int:
    """Tokens of the system instruction and the task prompt (the longest goal sentence)."""
    goals = config.prompts.goal_sentences
    longest = max(goals, key=lambda name: len(goals[name]))
    task = config.task_prompt(
        arm=arm,
        robot_model="franka_panda",
        task_type=longest,
        target_shape="ellipsoid",
        goal_sentence=config.goal_sentence(longest, "ellipsoid"),
    )
    chars = len(config.prompts.system_instruction) + len(task)
    return math.ceil(chars / model.chars_per_token)


def arm_estimate(config: AgentConfig, arm: AgentArm, model: TokenModel) -> ArmEstimate:
    """Tokens of one mean episode of ``arm`` (module docstring)."""
    shape: ArmBudget = config.budget.arm_n if arm == "n" else config.budget.arm_t
    declared = len(AGENT_ACTION_TOOL_NAMES) + (len(AGENT_SEARCH_TOOL_NAMES) if arm == "t" else 0)
    text = _prompt_tokens(config, arm, model)
    input_tokens = 0
    for turn in range(shape.turns):
        tool_results = min(turn, shape.tool_calls)
        attempts = min(max(turn - shape.tool_calls, 0), shape.attempts)
        frames = 1 + FRAMES_PER_ATTEMPT * attempts
        raw = (
            frames * model.image_tokens
            + text
            + declared * model.tool_declaration_tokens
            + turn * model.history_growth_tokens_per_turn
            + tool_results * config.budget.tool_result_tokens
        )
        input_tokens += math.ceil(raw * model.input_safety_factor)
    return ArmEstimate(
        arm=arm,
        turns=shape.turns,
        input_tokens=input_tokens,
        output_tokens=shape.turns * config.budget.output_tokens_per_turn,
    )


def run_estimate(
    config: AgentConfig,
    model: TokenModel,
    *,
    pairs: int,
    done_pairs: int = 0,
    input_usd_per_mtok: float | None = None,
    output_usd_per_mtok: float | None = None,
) -> RunEstimate:
    """The estimate of ``pairs`` pairs (``done_pairs`` of them already finished)."""
    if pairs < 0 or done_pairs < 0:
        raise ValueError("pairs and done_pairs must be >= 0")
    return RunEstimate(
        pairs=pairs,
        done_pairs=done_pairs,
        arm_n=arm_estimate(config, "n", model),
        arm_t=arm_estimate(config, "t", model),
        input_usd_per_mtok=input_usd_per_mtok,
        output_usd_per_mtok=output_usd_per_mtok,
    )


def _task_ids(path: Path) -> Iterable[tuple[str, str | None]]:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = cast("dict[str, object]", json.loads(line))
            arm = row.get("arm")
            yield str(row["task_id"]), arm if isinstance(arm, str) else None


def completed_pairs(run_dir: Path) -> int:
    """Pairs of ``run_dir`` with a cost line for both arms and not excluded (what a resume skips).

    Reads ``costs.jsonl`` and ``excluded.jsonl`` only; a missing directory is 0.
    """
    arms: dict[str, set[str]] = {}
    for task_id, arm in _task_ids(run_dir / "costs.jsonl"):
        if arm is not None:
            arms.setdefault(task_id, set()).add(arm)
    excluded = {task_id for task_id, _ in _task_ids(run_dir / "excluded.jsonl")}
    return sum(
        1 for task_id, seen in arms.items() if {"n", "t"} <= seen and task_id not in excluded
    )
