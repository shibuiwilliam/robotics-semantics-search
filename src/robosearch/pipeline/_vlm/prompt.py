"""Prompt A2 (ADR-0004 decision 4): fact-injected, human-readable names, positive instruction only.

The readable vocabulary (robot, entity and event names) is the template-caption vocabulary
(``configs/pipeline/caption_templates.yaml``), so the VLM sees the same words the lexical index does
and never a raw identifier (``franka_panda``, ``object_box``, ``TANGENTIAL_SLIP``).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from robosearch.pipeline._vlm.config import PromptConfig
from robosearch.pipeline.captioner_template import CaptionTemplateConfig, default_caption_templates
from robosearch.schemas.events import PhysicsEventType

__all__ = ["build_prompt", "readable_entities", "readable_events", "readable_robot"]

_NONE_ENTITIES = "none listed"
_NONE_EVENTS = "none"


def _words(name: str) -> list[str]:
    return [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t and not t.isdigit()]


def readable_robot(robot_model: str, cfg: CaptionTemplateConfig) -> str:
    """Vocabulary name of the robot; an unknown model id has its separators replaced by spaces."""
    toks = set(_words(robot_model))
    for robot in cfg.robots:
        if toks & set(robot.match):
            return robot.en
    return " ".join(robot_model.replace("_", " ").split()) or "robot"


def readable_entities(entities: Sequence[str], cfg: CaptionTemplateConfig) -> list[str]:
    """Vocabulary names of the MJCF entities in first-appearance order, unique; unknown links,
    cameras and floors are never named."""
    names: list[str] = []
    for entity in entities:
        toks = _words(entity)
        for vocab in cfg.entities.values():
            if any(t in vocab.match for t in toks):
                if vocab.en not in names:
                    names.append(vocab.en)
                break
    return names


def readable_events(event_sequence_tokens: str, cfg: CaptionTemplateConfig) -> list[str]:
    """Template phrase of every event token, in the given (time) order."""
    return [cfg.events[PhysicsEventType(t)].en for t in event_sequence_tokens.split(" ") if t]


def build_prompt(
    *,
    robot_model: str,
    mjcf_entities: Sequence[str],
    event_sequence_tokens: str,
    peak_contact_force_n: float,
    task_success: bool,
    keyframe_times_sec: Sequence[float],
    config: PromptConfig,
    templates: CaptionTemplateConfig | None = None,
) -> str:
    """The full prompt text passed through ``CaptionRequest.prompt``."""
    vocab = templates if templates is not None else default_caption_templates()
    entities = readable_entities(mjcf_entities, vocab)
    events = readable_events(event_sequence_tokens, vocab)
    return config.template.format(
        n_frames=len(keyframe_times_sec),
        times=", ".join(f"{t:.2f}s" for t in keyframe_times_sec),
        max_words=config.max_words,
        robot=readable_robot(robot_model, vocab),
        entities=", ".join(entities) if entities else _NONE_ENTITIES,
        events="; ".join(events) if events else _NONE_EVENTS,
        peak_force=f"{peak_contact_force_n:.1f} N",
        success="yes" if task_success else "no",
    )
