"""Tier 2 (Silver+) judge prompt: grade anchors, deterministic segment rendering, ``JudgeInput``.

CLAUDE.md 4.6 (Labels, Tier 2) and 2.2 (judge is API-allowlisted; only keyframes and physics
facts are ever sent, never raw Zarr dumps).

The ``Judge`` Protocol (``providers.base``) takes a :class:`JudgeRequest` ``(query,
candidate_caption, facts, frames, prompt)``. This module fills it as data plus instructions:
``query`` is the natural-language query verbatim, ``candidate_caption`` is a compact, factual,
deterministic rendering of the segment (no rubric), ``facts`` is the structured ``PhysicsFacts``
of the segment, ``frames`` are keyframes (off by default) and, by default, ``prompt`` is the
complete judge prompt (task statement, query, segment rendering, the grading rubric with the five
grade anchors and the strict JSON answer format) that REPLACES the provider's generic prompt
(ADR-0004, update P3-05f1). With ``PromptOptions.include_rubric`` off, ``prompt`` is ``None`` and
the provider default prompt is used.

Everything that changes the text a judge sees is covered by :data:`PROMPT_VERSION` or by
:meth:`PromptOptions.options_hash`; both are part of the cache partition
(``judge_cache.JudgeIdentity``), so changing the prompt can never mix labels.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Final, Literal, get_args

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from robosearch.providers.base import JudgeRequest, PhysicsFacts
from robosearch.schemas import SegmentDocument
from robosearch.schemas.feature_log import query_hash_of

__all__ = [
    "DEFAULT_VARIANT",
    "GRADE_ANCHORS",
    "PROMPT_VERSION",
    "STRICT_ANCHORS",
    "VARIANTS",
    "JudgeInput",
    "KeyframeSource",
    "PromptOptions",
    "PromptVariant",
    "is_rendered",
    "prompt_version_of",
    "render_prompt",
    "render_rubric",
    "render_segment",
]

PromptVariant = Literal["v2", "v2s", "v3a", "v3b", "v3c", "v3d", "v3e"]
"""Content variants of the judge prompt (P3-06f1). The judge sees the same information in all of
them (query text + factual segment rendering); they differ only in the instructions.

- ``v2``: the lenient P3-05f1 rubric (one-sentence rationale). Kept to reproduce old caches.
- ``v2s``: the v2 content with an English-only rationale of at most 10 words naming the decisive
  requirement.
- ``v3a``: strict checklist: extract the explicit requirements, check each against the facts,
  hard grade caps (contradicted -> at most 1, unverifiable -> at most 2, grade 4 only if all met).
- ``v3b``: ``v3a`` plus one short worked example per grade anchor.
- ``v3c``: ``v3a`` with the rationale written FIRST as a verdict label (``CONTRADICTED`` /
  ``UNVERIFIED`` / ``ALL MET`` / ``NONE MET`` + the decisive requirement) before the grade.
- ``v3d``: ``v3a`` plus a field map (which line of the rendering holds which evidence) and a
  stricter requirement extraction (quote the query's literal words; phase and event order count
  only when the query mentions them).
- ``v3e``: ``v3d`` reworded so the judge cannot echo a stock label: a requirement the facts do not
  show is "not shown" (not "unverifiable"), the rationale follows a fixed template
  ``<requirement in the query's words>: met | contradicted | not shown``.
"""

VARIANTS: Final[tuple[PromptVariant, ...]] = get_args(PromptVariant)

DEFAULT_VARIANT: Final[PromptVariant] = "v2s"
"""The variant used when ``PromptOptions.variant`` is not set (config: ``prompt.variant``).

``v2s`` (P3-06f1 A/B on 478 planned pairs, local Qwen2.5-7B-Instruct-4bit): no candidate beat the
v2 content on gate AUC by more than the noise (v3a/v3d +0.03, SE 0.03, P(better) 0.86; v2s -0.015,
SE 0.012), so the v2 content is kept and only the rationale is fixed (English only, at most 10
words: 14% -> 1.7% non-English rationales, 17.8 -> 4.1 words, 0.87 -> 0.63 s/call).
"""

_VERSION_OF: Final[dict[PromptVariant, str]] = {
    "v2": "tier2-judge-v2",
    "v2s": "tier2-judge-v2s",
    "v3a": "tier2-judge-v3a",
    "v3b": "tier2-judge-v3b",
    "v3c": "tier2-judge-v3c",
    "v3d": "tier2-judge-v3d",
    "v3e": "tier2-judge-v3e",
}


def prompt_version_of(variant: PromptVariant) -> str:
    """The cache-partition prompt version of a variant (``tier2-judge-<variant>``)."""
    return _VERSION_OF[variant]


PROMPT_VERSION: Final = prompt_version_of(DEFAULT_VARIANT)
"""Prompt version of :data:`DEFAULT_VARIANT`. Bump (new variant name) on ANY change of
:data:`GRADE_ANCHORS`, :data:`STRICT_ANCHORS`, :func:`render_rubric`, :func:`render_segment` or
:func:`render_prompt`. v2: the rubric travels in ``JudgeRequest.prompt``, not in the caption."""

GRADE_ANCHORS: Final[tuple[tuple[int, str], ...]] = (
    (
        0,
        "irrelevant: a different robot behaviour and scene; it shares no requirement of the query.",
    ),
    (
        1,
        "marginal: it shares only a generic aspect (same robot or same task type) and misses "
        "the main requirement of the query.",
    ),
    (
        2,
        "partial: it meets some requirements of the query but contradicts or lacks at least one "
        "explicit requirement (for example the right robot but the wrong event or outcome).",
    ),
    (
        3,
        "good: it meets every explicit requirement of the query; only minor details (exact "
        "numeric values, event spacing, phase) differ or cannot be verified from the facts.",
    ),
    (
        4,
        "exact: it matches every explicit requirement (robot, task, outcome, events and their "
        "order, numeric bounds); a user searching with this query would be fully satisfied.",
    ),
)

STRICT_ANCHORS: Final[tuple[tuple[int, str], ...]] = (
    (
        0,
        "irrelevant: a different robot behaviour and scene; it shares no requirement of the query.",
    ),
    (
        1,
        "poor: at least one explicit requirement is CONTRADICTED by the facts (wrong robot, "
        "object shape, outcome, failure mode, number or event order), or only a generic aspect is "
        "shared.",
    ),
    (
        2,
        "partial: nothing is contradicted, but an explicit requirement is UNVERIFIABLE from the "
        "facts (for example a requested event does not appear in the event list) or only some "
        "requirements are met.",
    ),
    (
        3,
        "good: every explicit requirement is met, but one of them is only approximately met "
        "(a number slightly off, extra unrequested events).",
    ),
    (
        4,
        "exact: every explicit requirement is clearly confirmed by the facts and none is "
        "approximate; a user searching with this query would be fully satisfied.",
    ),
)

_ANSWER_FORMAT: Final = '{"grade": <integer 0-4>, "rationale": "<one sentence>"}'
_ANSWER_FORMAT_SHORT: Final = '{"grade": <integer 0-4>, "rationale": "<at most 10 words, English>"}'
_ANSWER_FORMAT_VERDICT: Final = (
    '{"rationale": "<VERDICT + decisive requirement, at most 10 words, English>", '
    '"grade": <integer 0-4>}'
)

_ANSWER_FORMAT_E: Final = '{"grade": <integer 0-4>, "rationale": "<requirement>: <verdict>"}'

_RATIONALE_RULE: Final = (
    "The rationale has at most 10 words, is written in English ONLY (even when the query is "
    "Japanese; never use Japanese or Chinese characters) and names the decisive requirement and "
    "whether it is met, contradicted or unverifiable. Never copy a grade definition."
)

_VOCABULARY: Final = (
    "How to read the facts. Failure modes: none, slip, drop, collision, timeout, divergence. "
    "Event tokens: CONTACT_START, CONTACT_END, FORCE_SPIKE_X/Y/Z (force peak along that axis), "
    "TANGENTIAL_SLIP (the object slips in the gripper), GRASP_ACQUIRED, GRASP_LOSS, OBJECT_DROP, "
    "COLLISION_UNEXPECTED, TORQUE_SATURATION (joint torque at its limit), JOINT_LIMIT_HIT. "
    "The query may be written in English or Japanese."
)

_FIELD_MAP: Final = (
    "Where the evidence is: the robot, task and control mode are on the Robot line; success, "
    "failure mode and stability score on the Episode outcome line; mass, friction and "
    "disturbance on the Parameters line; the object SHAPE (box or cylinder) and the phase "
    "(approach, contact, grasp/lift, manipulation, release, recovery) in the Caption and Segment "
    "lines; events on the Physics events line; peak forces, slip speed and torque on the Sensor "
    "statistics line."
)

_PROCEDURE_D: Final = (
    "Procedure:\n"
    "1. Extract the explicit requirements of the query, quoting its literal words. Kinds: robot, "
    "task, object shape or material, outcome or failure mode, physics events and their order, "
    "numeric values or ranges, phase. Count an event order or a phase only when the query "
    "literally mentions one (for example then, after, followed by, during the grasp). Words "
    "such as clean, successful, stable, smooth or without trouble require task success, failure "
    "mode none and, when a threshold is given, that stability score. A requirement the query "
    "does not state does not exist; never invent one and never mention one in the rationale.\n"
    "2. Check each requirement against the segment facts only, on the lines named above (the "
    "measured lines win over the caption). Mark it met, contradicted (the facts say otherwise: "
    "wrong robot, object shape, outcome, failure mode or number, or the requested event order "
    "reversed) or unverifiable (the facts do not show it, for example a requested event that is "
    "absent from the event list).\n"
    "3. Apply the hard caps below, then pick the grade."
)

_ANCHORS_E: Final[tuple[tuple[int, str], ...]] = (
    (
        0,
        "irrelevant: a different robot behaviour and scene; it shares no requirement of the query.",
    ),
    (
        1,
        "poor: the query states a requirement that the facts CONTRADICT (wrong robot, object "
        "shape, outcome, failure mode or number), or only a generic aspect is shared.",
    ),
    (
        2,
        "partial: nothing is contradicted, but a requirement the query states is NOT SHOWN by "
        "the facts (for example a requested event is missing from the event list), or only some "
        "requirements are met.",
    ),
    (
        3,
        "good: every requirement the query states is met, but one is only approximately met "
        "(a number slightly off, extra unrequested events).",
    ),
    (
        4,
        "exact: every requirement the query states is clearly confirmed by the facts and none "
        "is approximate; a user searching with this query would be fully satisfied.",
    ),
)

_PROCEDURE_E: Final = (
    "Procedure:\n"
    "1. List the requirements the query states, quoting its literal words. Kinds: robot, task, "
    "object shape or material, outcome or failure mode, physics events, numeric values or "
    "ranges, phase. Only when the query itself says then, after, followed by or before does the "
    "order of events matter. Words such as clean, successful, stable, smooth or without trouble "
    "mean task success, failure mode none and, when a threshold is given, that stability "
    "score. Anything the query does not say is not a requirement; never add one.\n"
    "2. For each requirement, look at the line named above (the measured lines win over the "
    "caption) and decide: met; contradicted (the facts show something else); or not shown (the "
    "facts say nothing about it).\n"
    "3. Apply the hard caps below, then pick the grade."
)

_CAPS_E: Final = (
    "Hard caps: if any stated requirement is contradicted the grade is at most 1; if any stated "
    "requirement is not shown (including a requested event that is missing) it is at most 2; "
    "grade 4 only when ALL stated requirements are met and none is approximate."
)

_RATIONALE_E: Final = (
    "The rationale is in English ONLY (even when the query is Japanese; never use Japanese or "
    "Chinese characters), has at most 10 words and follows the template "
    '"<the decisive requirement, translated to English if needed>: '
    '<met | contradicted | not shown>". '
    "Choose the requirement that decided the grade; for grade 4 name the most specific "
    "requirement that is met."
)

_PROCEDURE: Final = (
    "Procedure:\n"
    "1. Extract the explicit requirements of the query. Kinds: robot, task, object shape or "
    "material, outcome or failure mode, physics events and their order, numeric values or "
    "ranges, phase. Words such as clean, successful, stable, smooth or without trouble require "
    "task success, failure mode none and, when a threshold is given, that stability score. "
    "A requirement the query does not state does not exist; never invent one.\n"
    "2. Check each requirement against the segment facts only (the measured lines win over the "
    "caption). Mark it met, contradicted (the facts say otherwise: wrong robot, object shape, "
    "outcome, failure mode or number, or the requested event order reversed) or unverifiable "
    "(the facts do not show it, for example a requested event that is absent from the event "
    "list).\n"
    "3. Apply the hard caps below, then pick the grade."
)

_CAPS: Final = (
    "Hard caps: any contradicted explicit requirement caps the grade at 1; any unverifiable "
    "explicit requirement (including a requested event that is absent) caps it at 2; grade 4 "
    "only when ALL explicit requirements are met and none is approximate."
)

_EXAMPLES: Final = (
    "Worked examples (query | segment | answer):\n"
    '- "UR5e drops a box while lifting" | ur5e, lift-and-hold, box, failure mode drop, events '
    'TANGENTIAL_SLIP GRASP_LOSS OBJECT_DROP | {"grade": 4, "rationale": "robot, box and drop '
    'all confirmed"}\n'
    '- "franka lifts a 0.5 kg cylinder, friction 0.8" | franka, cylinder, mass 0.58 kg, friction '
    '0.8 | {"grade": 3, "rationale": "mass 0.58 kg only approximately 0.5"}\n'
    '- "force spike on z followed by a slip" | events TANGENTIAL_SLIP only | {"grade": 2, '
    '"rationale": "requested FORCE_SPIKE_Z absent from events"}\n'
    '- "franka picks up a cylinder" | franka, pick-and-place, box | {"grade": 1, "rationale": '
    '"object shape contradicted: cylinder requested, box shown"}\n'
    '- "UR5e drops a cylinder" | franka, success, no events | {"grade": 0, "rationale": "wrong '
    'robot, wrong outcome, no drop"}'
)

_CHARS_PER_TOKEN: Final = 4
_PROVIDER_OVERHEAD_CHARS: Final = 600  # the provider's own wrapper, facts block and JSON schema
_TOKENS_PER_FRAME: Final = 300  # rough cost of one keyframe for a VLM judge

KeyframeSource = Callable[[SegmentDocument, int], Sequence[NDArray[np.uint8]]]
"""``(segment, max_frames) -> (H, W, 3) uint8 RGB keyframes`` supplied by the caller.

The caller owns video decoding (``storage/video_io``); this module never decodes video. Frames
reach the judge only through ``JudgeRequest.frames`` (the provider image interface).
"""


class PromptOptions(BaseModel):
    """What the judge sees besides the always-present facts. Part of the cache partition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    variant: PromptVariant = DEFAULT_VARIANT  # content variant of the instructions (P3-06f1)
    include_rubric: bool = True  # put the 0-4 anchors + JSON format into the request text
    include_caption_ja: bool = False  # the English caption is canonical; JA only on request
    include_keyframes: bool = False  # only for rendered segments and with a ``KeyframeSource``
    max_keyframes: int = Field(default=4, ge=1, le=8)

    def options_hash(self) -> str:
        """First 8 hex chars of the sha256 of the canonical options JSON."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]


def render_rubric(variant: PromptVariant = DEFAULT_VARIANT) -> str:
    """The grading rubric of ``variant``: five anchors, rules and the strict JSON answer format."""
    if variant in ("v2", "v2s"):
        lines = ["Grading rubric. Grade how well the segment above answers the query:"]
        lines.extend(f"{grade} = {text}" for grade, text in GRADE_ANCHORS)
        lines.append(
            "Judge only from the segment facts above. Do not reward a fluent caption that "
            "contradicts the measured facts. If the query states a requirement that the facts "
            "cannot confirm, grade at most 3."
        )
        if variant == "v2":
            lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT}")
        else:
            lines.append(_RATIONALE_RULE)
            lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT_SHORT}")
        return "\n".join(lines)
    lines = ["Grading rubric. Grade how well the segment above answers the query.", _VOCABULARY]
    if variant == "v3e":
        lines.extend([_FIELD_MAP, _PROCEDURE_E, "Grade definitions:"])
        lines.extend(f"{grade} = {text}" for grade, text in _ANCHORS_E)
        lines.extend([_CAPS_E, _RATIONALE_E])
        lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT_E}")
        return "\n".join(lines)
    if variant == "v3d":
        lines.extend([_FIELD_MAP, _PROCEDURE_D, "Grade definitions:"])
    else:
        lines.extend([_PROCEDURE, "Grade definitions:"])
    lines.extend(f"{grade} = {text}" for grade, text in STRICT_ANCHORS)
    lines.append(_CAPS)
    if variant == "v3b":
        lines.append(_EXAMPLES)
    lines.append(_RATIONALE_RULE)
    if variant == "v3c":
        lines.append(
            "Write the rationale FIRST and start it with one verdict: CONTRADICTED, UNVERIFIED, "
            "ALL MET or NONE MET (CONTRADICTED beats UNVERIFIED), followed by the decisive "
            "requirement. The grade must agree with the verdict and the hard caps."
        )
        lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT_VERDICT}")
    else:
        lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT_SHORT}")
    return "\n".join(lines)


def render_prompt(
    query_text: str, segment_text: str, variant: PromptVariant = DEFAULT_VARIANT
) -> str:
    """The full judge prompt sent as ``JudgeRequest.prompt``: task, query, segment, rubric.

    Pure function: same inputs, same bytes. ``segment_text`` is :func:`render_segment` output.
    """
    task = (
        "You grade how relevant a robot-simulation segment is to a search query.\n"
        if variant in ("v2", "v2s")
        else "You are a strict relevance judge for a robot-simulation search engine.\n"
    )
    return f"{task}Query: {query_text}\n\nSegment:\n{segment_text}\n\n{render_rubric(variant)}"


def is_rendered(segment: SegmentDocument) -> bool:
    """True when the segment has at least one video pointer (keyframes can exist)."""
    uris = segment.uris
    return uris.video_wrist_uri is not None or uris.video_third_person_uri is not None


def _g(value: float) -> str:
    return f"{value:.3g}"


def render_segment(segment: SegmentDocument, options: PromptOptions) -> str:
    """Compact, deterministic, factual text rendering of one segment (no rubric).

    Pure function of the segment and ``options``: same input, same bytes. Units follow the
    schema suffixes. No ids of the episode, no scenario-family labels, no scores.
    """
    p = segment.params
    s = segment.sensor_stats
    phase = f", phase {segment.phase_label.value}" if segment.phase_label is not None else ""
    entities = ", ".join(segment.mjcf_entities) if segment.mjcf_entities else "none listed"
    events = segment.event_sequence_tokens or "none"
    outcome = "success" if p.task_success else "failure"
    lines = [
        f"Segment: {segment.segment_type.value}{phase}, "
        f"{_g(segment.start_sec)} s to {_g(segment.end_sec)} s of the episode",
        f"Robot: {p.robot_model}; task: {p.task_type}; control mode: {p.ctrl_mode.value}",
        f"Episode outcome: task {outcome}; failure mode: {p.failure_mode.value}; "
        f"physics stability score: {_g(p.physics_stability_score)}",
        f"Parameters: object mass {_g(p.object_mass_kg)} kg; surface friction "
        f"{_g(p.surface_friction)}; gravity {_g(p.gravity_mps2)} m/s^2; lighting "
        f"{p.lighting_preset}; disturbance force {_g(p.disturbance_force_n)} N",
        f"Scene entities: {entities}",
        f"Physics events in time order: {events}",
        f"Sensor statistics: peak contact force {_g(s.peak_contact_force_n)} N; mean contact "
        f"force {_g(s.mean_contact_force_n)} N; peak slip velocity "
        f"{_g(s.peak_slip_velocity_mps)} m/s; max joint torque ratio "
        f"{_g(s.max_joint_torque_ratio)}; torque saturation ratio {_g(s.torque_sat_ratio)}; "
        f"end-effector path length {_g(s.ee_path_length_m)} m",
        f"Caption (en, {segment.caption_source.value}): {segment.auto_caption_en}",
    ]
    if options.include_caption_ja:
        lines.append(f"Caption (ja): {segment.auto_caption_ja}")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True, eq=False)
class JudgeInput:
    """One (query, segment) pair, rendered for the judge.

    ``candidate_text`` is the exact ``candidate_caption`` the provider receives (the factual
    segment rendering, no rubric). ``prompt`` is the exact ``JudgeRequest.prompt`` (full rubric
    prompt) or ``None`` when ``PromptOptions.include_rubric`` is off. ``frames`` is empty unless
    keyframes were requested by the options, the segment is rendered and a source was given.
    ``eq=False``: identity semantics (frames are numpy arrays).
    """

    query_text: str
    query_hash: str
    segment_id: str
    candidate_text: str
    facts: PhysicsFacts
    frames: tuple[NDArray[np.uint8], ...] = ()
    prompt: str | None = None

    @classmethod
    def from_segment(
        cls,
        query_text: str,
        segment: SegmentDocument,
        options: PromptOptions | None = None,
        *,
        keyframe_source: KeyframeSource | None = None,
    ) -> JudgeInput:
        if not query_text.strip():
            raise ValueError("query text must be non-empty")
        opts = options if options is not None else PromptOptions()
        text = render_segment(segment, opts)
        prompt = render_prompt(query_text, text, opts.variant) if opts.include_rubric else None
        frames: tuple[NDArray[np.uint8], ...] = ()
        if opts.include_keyframes and keyframe_source is not None and is_rendered(segment):
            frames = tuple(keyframe_source(segment, opts.max_keyframes))[: opts.max_keyframes]
        return cls(
            query_text=query_text,
            query_hash=query_hash_of(query_text),
            segment_id=segment.segment_id,
            candidate_text=text,
            facts=PhysicsFacts.from_segment(segment),
            frames=frames,
            prompt=prompt,
        )

    def to_request(self) -> JudgeRequest:
        """The ``Judge`` Protocol request (frames are copied read-only by ``JudgeRequest``)."""
        return JudgeRequest(
            query=self.query_text,
            candidate_caption=self.candidate_text,
            facts=self.facts,
            frames=self.frames,
            prompt=self.prompt,
        )

    def approx_input_tokens(self) -> int:
        """Deterministic, price-table-free size heuristic (about 4 characters per token)."""
        # The override replaces the provider prompt, which already embeds query and segment text.
        body = (
            len(self.prompt)
            if self.prompt is not None
            else (len(self.query_text) + len(self.candidate_text))
        )
        chars = body + _PROVIDER_OVERHEAD_CHARS
        return math.ceil(chars / _CHARS_PER_TOKEN) + _TOKENS_PER_FRAME * len(self.frames)
