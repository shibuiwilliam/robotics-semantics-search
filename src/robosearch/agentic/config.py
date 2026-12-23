"""The E1 agent experiment configuration and prompt set (ADR-0023 addendum A-21, A-24).

``configs/agentic/er_agent.yaml`` holds every number of the experiment (task count, quotas,
limits, caps, thinking level, stop rules, statistics) and the whole prompt set ``er-agent-v1`` (the
system instruction, the N and T task prompts, the tool descriptions and the loop's own messages).
Arms N and T share everything except the tool declarations and ONE sentence of the task prompt
(:attr:`PromptSet.tool_sentence`). :func:`prompt_set_sha256` pins the prompt set (a changed word is
a new prompt version, a new partition and discarded pilot data).

L6, imports ``schemas`` and ``providers.base`` only; no ``sim``, no model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, JsonValue, model_validator

from robosearch.providers.base import ERToolDeclaration
from robosearch.schemas.er import (
    AGENT_ACTION_TOOL_NAMES,
    AGENT_SEARCH_TOOL_NAMES,
    AGENT_TOOL_ARG_MODELS,
    AgentArm,
    ERPartition,
    ThinkingLevel,
    canonical_json_bytes,
    gemini_response_schema,
)

__all__ = [
    "ATTEMPT_RESOLUTION",
    "ATTEMPT_VIEW",
    "CONFIG_FILENAME",
    "KEYFRAME_RULE",
    "PRE_REGISTERED_STOPS",
    "AgentConfig",
    "AgentConfigError",
    "ArmBudget",
    "AuditSettings",
    "BudgetSettings",
    "ExperimentSettings",
    "GenerationSettings",
    "Limits",
    "PromptSet",
    "StatisticsSettings",
    "StopSettings",
    "ToolSettings",
    "build_partition",
    "default_config_path",
    "load_agent_config",
    "prompt_set_sha256",
]

CONFIG_FILENAME: Final[str] = "er_agent.yaml"
KEYFRAME_RULE: Final[str] = "attempt-4f-v1"
"""Frames of an attempt: the stored times nearest to ``0, T/3, 2T/3, T`` (A-21)."""
ATTEMPT_VIEW: Final[str] = "third_person_cam"
ATTEMPT_RESOLUTION: Final[str] = "320x240"
PRE_REGISTERED_STOPS: Final[frozenset[str]] = frozenset({"invalid_call_rate", "cost_multiple"})
"""Stop reasons of A-21 rule (a): they end the run for the orchestrator (resuming needs an explicit
override) and are the only stops whose report is not labelled interim (A-36 item 2)."""


class AgentConfigError(ValueError):
    """The agent configuration file is missing, malformed or inconsistent."""


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExperimentSettings(_Frozen):
    """Task set and seeds (A-21 "Tasks", A-24 seed tags)."""

    n_tasks: int = Field(gt=0)
    scene_seed: int = Field(ge=0)
    scene_tag: int = Field(ge=0)
    order_tag: int = Field(ge=0)
    scenarios: tuple[str, ...] = Field(min_length=1)
    robots: tuple[str, ...] = Field(min_length=1)
    pilot_pairs: int = Field(ge=0)
    max_scene_redraws: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if list(self.scenarios) != sorted(self.scenarios):
            raise ValueError("scenarios must be listed in name order (the quota order of A-21)")
        if len(set(self.scenarios)) != len(self.scenarios):
            raise ValueError("scenarios must be unique")
        if self.pilot_pairs > self.n_tasks:
            raise ValueError("pilot_pairs cannot exceed n_tasks")
        return self


class Limits(_Frozen):
    """Per-episode limits (A-21 "Limits")."""

    max_attempts: int = Field(gt=0)
    max_turns: int = Field(gt=1)
    max_tool_calls: int = Field(ge=0)


class GenerationSettings(_Frozen):
    thinking_level: ThinkingLevel
    max_output_tokens: int = Field(gt=0)


class ToolSettings(_Frozen):
    corpus_run_id: str = Field(min_length=1)
    result_max_tokens: int = Field(gt=0)
    min_group_n: int = Field(gt=0)
    caption_max_words: int = Field(gt=0)
    default_top_k: int = Field(gt=0)
    max_top_k: int = Field(gt=0)
    descriptions: Mapping[str, str]

    @model_validator(mode="after")
    def _complete(self) -> Self:
        names = set(AGENT_SEARCH_TOOL_NAMES) | set(AGENT_ACTION_TOOL_NAMES)
        if set(self.descriptions) != names:
            raise ValueError(f"descriptions must cover exactly {sorted(names)}")
        if any(not text.strip() for text in self.descriptions.values()):
            raise ValueError("tool descriptions must not be blank")
        return self


class StatisticsSettings(_Frozen):
    alpha: FiniteFloat = Field(gt=0.0, lt=1.0)
    bootstrap_resamples: int = Field(gt=0)
    bootstrap_seed: int = Field(ge=0)
    bootstrap_spawn_key: tuple[int, ...] = Field(min_length=1)
    insufficient_n: int = Field(gt=0)
    max_excluded_pairs: int = Field(ge=0)


class StopSettings(_Frozen):
    check_after_pairs: int = Field(gt=0)
    max_invalid_call_rate: FiniteFloat = Field(ge=0.0, le=1.0)
    max_cost_multiple: FiniteFloat = Field(gt=0.0)
    max_usd_multiple: FiniteFloat = Field(gt=0.0)
    max_calls_multiple: FiniteFloat = Field(gt=0.0)
    max_infrastructure_failures: int = Field(ge=1)


class AuditSettings(_Frozen):
    """The leakage audit's stem list (A-35): case-insensitive substrings searched in the text the
    harness wrote after the task prompt. The list may only grow (a removal is a new prompt
    version)."""

    stems: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _clean(self) -> Self:
        if any(not s.strip() or s != s.strip().lower() for s in self.stems):
            raise ValueError("audit stems must be non-empty, lower-case and trimmed")
        if len(set(self.stems)) != len(self.stems):
            raise ValueError("audit stems must be unique")
        return self


class ArmBudget(_Frozen):
    """The mean episode shape of one arm in the A-21 budget (the dry-run estimate's input)."""

    turns: int = Field(gt=0)
    attempts: int = Field(ge=0)
    tool_calls: int = Field(ge=0)

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.attempts + self.tool_calls + 1 > self.turns:
            raise ValueError("turns must cover the tool calls, the attempts and one finish turn")
        return self


class BudgetSettings(_Frozen):
    """A-21 "Budget": the pre-registered numbers behind ``er agent dry-run`` (replaced by the pilot
    measurement). ``expected_*`` are the reference figures; the arm shapes, the result size and the
    output size drive the token model of :mod:`robosearch.agentic.estimate`."""

    expected_usd_per_pair: FiniteFloat = Field(gt=0.0)
    expected_calls_per_pair: int = Field(gt=0)
    output_tokens_per_turn: int = Field(gt=0)
    tool_result_tokens: int = Field(ge=0)
    arm_n: ArmBudget
    arm_t: ArmBudget

    @model_validator(mode="after")
    def _calls_agree(self) -> Self:
        if self.arm_n.turns + self.arm_t.turns != self.expected_calls_per_pair:
            raise ValueError("expected_calls_per_pair must equal arm_n.turns + arm_t.turns")
        if self.arm_n.tool_calls != 0:
            raise ValueError("arm n has no tools")
        return self


class PromptSet(_Frozen):
    """Every sentence the model reads. Placeholders use ``str.format`` names."""

    system_instruction: str = Field(min_length=1)
    task_prompt: str = Field(min_length=1)
    tool_sentence: str = Field(min_length=1)
    forced_finish: str = Field(min_length=1)
    no_call_reminder: str = Field(min_length=1)
    attempt_result: str = Field(min_length=1)
    tool_budget_exhausted: str = Field(min_length=1)
    no_attempts_left: str = Field(min_length=1)
    extra_call_ignored: str = Field(min_length=1)
    bad_attempt_index: str = Field(min_length=1)
    finish_result: str = Field(min_length=1)
    finish_no_attempt: str = Field(min_length=1)
    empty_model_text: str = Field(min_length=1)
    goal_sentences: Mapping[str, str]


class AgentConfig(_Frozen):
    """The validated ``er_agent.yaml`` (see the module docstring)."""

    version: str = Field(pattern=r"^er-agent-v[0-9]+$")
    experiment: ExperimentSettings
    limits: Limits
    generation: GenerationSettings
    tools: ToolSettings
    statistics: StatisticsSettings
    stops: StopSettings
    budget: BudgetSettings
    audit: AuditSettings
    prompts: PromptSet

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        missing = sorted(set(self.experiment.scenarios) - set(self.prompts.goal_sentences))
        if missing:
            raise ValueError(f"goal_sentences lack scenarios {missing}")
        if self.tools.default_top_k > self.tools.max_top_k:
            raise ValueError("default_top_k must not exceed max_top_k")
        for text in (self.prompts.task_prompt, *self.prompts.goal_sentences.values()):
            if "{" in text:
                _check_placeholders(text)
        return self

    # ----------------------------------------------------------------------------- prompts
    def goal_sentence(self, task_type: str, target_shape: str) -> str:
        template = self.prompts.goal_sentences.get(task_type)
        if template is None:
            raise AgentConfigError(f"no goal sentence for task type {task_type!r}")
        return template.format(target_shape=target_shape)

    def task_prompt(
        self,
        *,
        arm: AgentArm,
        robot_model: str,
        task_type: str,
        target_shape: str,
        goal_sentence: str,
    ) -> str:
        """The first user message text. Arm ``t`` adds the one sentence :attr:`PromptSet.
        tool_sentence`; arm ``n`` is the same text without it."""
        text = self.prompts.task_prompt.format(
            robot_model=robot_model,
            task_type=task_type,
            target_shape=target_shape,
            goal_sentence=goal_sentence,
            max_attempts=self.limits.max_attempts,
            max_turns=self.limits.max_turns,
        )
        if arm == "t":
            text = f"{text} {self.prompts.tool_sentence}"
        return text

    # ---------------------------------------------------------------------- declarations
    def declaration(self, name: str) -> ERToolDeclaration:
        model = AGENT_TOOL_ARG_MODELS[name]
        return ERToolDeclaration(
            name=name,
            description=" ".join(self.tools.descriptions[name].split()),
            parameters_schema=gemini_response_schema(model),
        )

    def action_declarations(self) -> tuple[ERToolDeclaration, ...]:
        """``run_attempt`` and ``finish``: the tools of both arms, handled by the loop."""
        return tuple(self.declaration(name) for name in AGENT_ACTION_TOOL_NAMES)

    def search_declarations(self) -> tuple[ERToolDeclaration, ...]:
        """The four RoboSearch tools (arm ``t`` only)."""
        return tuple(self.declaration(name) for name in AGENT_SEARCH_TOOL_NAMES)

    def all_declarations(self) -> tuple[ERToolDeclaration, ...]:
        return (*self.search_declarations(), *self.action_declarations())


def _check_placeholders(text: str) -> None:
    try:
        text.format_map(_Probe())
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(f"bad placeholder in prompt text: {exc}") from None


class _Probe(dict[str, str]):
    def __missing__(self, key: str) -> str:
        return key


# ------------------------------------------------------------------------------------- loading
def default_config_path() -> Path:
    """``configs/agentic/er_agent.yaml`` of the repository that contains this file."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "configs" / "agentic" / CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    raise AgentConfigError(f"configs/agentic/{CONFIG_FILENAME} not found above this package")


def load_agent_config(path: Path | str | None = None) -> AgentConfig:
    """Load and validate the configuration (default: the repository's file)."""
    target = Path(path) if path is not None else default_config_path()
    try:
        raw: object = yaml.safe_load(target.read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    except (OSError, yaml.YAMLError) as exc:
        raise AgentConfigError(f"cannot read {target.name}: {exc}") from exc
    if not isinstance(raw, dict):
        raise AgentConfigError(f"{target.name}: the document must be a mapping")
    try:
        return AgentConfig.model_validate(raw)
    except ValueError as exc:
        raise AgentConfigError(f"{target.name}: {exc}") from exc


def prompt_set_sha256(config: AgentConfig) -> str:
    """sha256 of the canonical JSON of the prompt set and the tool descriptions (A-24 pin)."""
    material: dict[str, JsonValue] = {
        "version": config.version,
        "prompts": config.prompts.model_dump(mode="json"),
        "descriptions": dict(config.tools.descriptions),
    }
    return hashlib.sha256(canonical_json_bytes(material)).hexdigest()


def build_partition(
    config: AgentConfig, *, provider: str, model: str, revision: str | None = None
) -> ERPartition:
    """The partition of the run: ``<model-slug>__er-agent-v1__<hash8>`` (A-24).

    One partition holds both arms; ``options`` cover the thinking level, the caps, the keyframe
    rule, the view, the resolution, the six tool names with their schema digests and
    ``store: false``.
    """
    declarations: Sequence[ERToolDeclaration] = config.all_declarations()
    views: list[JsonValue] = [ATTEMPT_VIEW]
    tools: list[JsonValue] = [*sorted(d.name for d in declarations)]
    digests: dict[str, JsonValue] = {d.name: d.schema_sha256 for d in declarations}
    options: dict[str, JsonValue] = {
        "thinking_level": config.generation.thinking_level,
        "caps": {
            "max_output_tokens_per_turn": config.generation.max_output_tokens,
            "max_attempts": config.limits.max_attempts,
            "max_turns": config.limits.max_turns,
            "max_tool_calls": config.limits.max_tool_calls,
        },
        "keyframe_rule": KEYFRAME_RULE,
        "resolution": ATTEMPT_RESOLUTION,
        "views": views,
        "tools": tools,
        "schema_sha256": digests,
        "store": False,
    }
    return ERPartition.build(
        provider=provider,
        model=model,
        revision=revision,
        prompt_version=config.version,
        options=options,
    )
