"""Tier 2 judge variants ``er-v`` and ``er-vf`` for the ER model, their partitions and qrels views.

ADR-0023 D-1 (keyframe rule), D-5 (partitions, refusal of mixtures), D-6 (error classes), D-8
(judge contracts); ADR-0011 (partition layout, qrels views, grade anchors, independence statement);
ADR-0009 D5 (a qrels set that mixes partitions is refused); CLAUDE.md 2.2 and 4.6, invariants 2, 11,
13 and 15.

Two variants, each its own label partition (a different prompt version):

* ``er-v`` (``er-v-v1``): the query verbatim, six labelled frames of the third-person camera and
  the rubric (the five grade anchors of :data:`~robosearch.ltr._labels.judge_prompt.GRADE_ANCHORS`
  verbatim). No physics fact and no caption: information independent of Tier 1.
* ``er-vf`` (``er-vf-v2``): ``er-v`` plus the v2s factual segment rendering
  (:func:`~robosearch.ltr._labels.judge_prompt.render_segment`) before the rubric, its own cap
  sentence (the requirement must be confirmed by the frames or the facts) and the rule that the
  facts win a disagreement. ``er-vf-v1`` (cap sentence "only from the labelled frames", which
  contradicted the facts block) was never sent to any API, is retired unused and is refused
  everywhere (ADR-0023 Addendum 2026-12-19, A-4); its name is never reused.

Frames come from the persisted ``frame_timestamps_sec`` through the existing ADR-0004 event-first
selector and the lake keyframe reader (never ``k / fps``). A candidate without a rendered video, a
stored frame inside its window or a decodable frame is written to ``skipped.jsonl`` with its reason
and is never graded from text. The judging loop reuses :class:`~robosearch.ltr._labels.judge.
JudgeRunner` and :class:`~robosearch.ltr._labels.judge_cache.JudgmentCache` (cache by
``(query_hash, segment_id)`` inside the partition, retries, dry run, failed entries without a
grade); this module adds the prompts, the frame preparation, the answer check (``ERJudgeAnswer``:
a rationale of more than ten words is an invalid answer), the error classes, the skipped log, the
partition manifest and the qrels views. Qrels views are read-only over ONE partition; a set that
mixes partitions is refused. Existing partitions and qrels views (the 7B ``v1`` to ``v5``) are never
read or written here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from robosearch.ltr._labels.judge import (
    Estimate,
    JudgeConfig,
    JudgeItem,
    JudgeRunner,
    JudgeRunNotConfirmedError,
    RunReport,
)
from robosearch.ltr._labels.judge_cache import (
    JudgeIdentity,
    JudgmentCache,
    PairKey,
    Tier2Qrels,
)
from robosearch.ltr._labels.judge_prompt import (
    GRADE_ANCHORS,
    JudgeInput,
    PromptOptions,
    render_segment,
)
from robosearch.pipeline._vlm.keyframes import select_keyframes
from robosearch.pipeline.vlm_captioner import KeyframeMedia
from robosearch.providers.api_guard import LedgerCorruptError, PaidCallError, PriceTable
from robosearch.providers.base import (
    Judge,
    JudgeRequest,
    JudgeVerdict,
    PhysicsFacts,
    ProviderInfo,
)
from robosearch.providers.gemini_robotics import (
    GeminiError,
    TokenConfig,
    load_token_config,
    run_must_stop,
)
from robosearch.schemas import SegmentDocument
from robosearch.schemas.er import (
    ERJudgeAnswer,
    ERPartition,
    ThinkingLevel,
    er_options,
    er_schemas_sha256,
)
from robosearch.schemas.errors import (
    ApiNotAllowedError,
    BudgetExceededError,
    ProviderError,
    StructuredOutputError,
)
from robosearch.schemas.feature_log import query_hash_of
from robosearch.settings import get_settings

__all__ = [
    "ER_PROMPT_VERSIONS",
    "ER_SYSTEM_INSTRUCTION",
    "ER_VARIANTS",
    "JUDGE_CAMERA",
    "JUDGE_FRAMES",
    "JUDGE_KEYFRAME_RULE",
    "RETIRED_PROMPT_VERSIONS",
    "ERJudgeConfig",
    "ERJudgeError",
    "ERJudgeInput",
    "ERJudgePair",
    "ERJudgeReport",
    "ERJudgeRunStoppedError",
    "ERPartitionMixedError",
    "ERQrelsView",
    "ERSkip",
    "ERVariant",
    "SkipReason",
    "SkippedRow",
    "combine_qrels",
    "er_image_tokens",
    "er_judge_identity",
    "er_judge_partition",
    "load_er_qrels_view",
    "open_er_cache",
    "prepare_er_input",
    "read_skipped",
    "render_er_prompt",
    "run_er_judge",
    "variant_of",
    "write_er_qrels_view",
]

ERVariant = Literal["er-v", "er-vf"]
SkipReason = Literal["not_rendered", "no_frame_in_window", "frame_decode_error"]

ER_VARIANTS: Final[tuple[ERVariant, ...]] = ("er-v", "er-vf")
ER_PROMPT_VERSIONS: Final[dict[ERVariant, str]] = {"er-v": "er-v-v1", "er-vf": "er-vf-v2"}
"""Prompt versions of the variants. Bump the version (``-v2``) on ANY change of the text built by
:func:`render_er_prompt`, of ``GRADE_ANCHORS`` or of :func:`render_segment` (ER rule, ADR-0023
D-14): a new version is a new partition. ``test_prompt_text_is_pinned`` guards the first."""

RETIRED_PROMPT_VERSIONS: Final[frozenset[str]] = frozenset({"er-vf-v1"})
"""Prompt versions that were retired unused (never sent to an API, no partition exists): the name is
never reused and every partition, identity and qrels-view entry point refuses it (ADR-0023
Addendum 2026-12-19, A-4)."""

ER_SYSTEM_INSTRUCTION: Final = "Be precise. Reply with ONLY the JSON."
"""System instruction of the judge (D-8). The ER provider's judge adapter sends the same text."""

JUDGE_CAMERA: Final = "third_person_cam"
JUDGE_FRAMES: Final = 6  # k of the event-first rule (D-1)
JUDGE_KEYFRAME_RULE: Final = "event-first-k6"
JUDGE_RESOLUTION: Final[tuple[int, int]] = (320, 240)  # (width, height), never upscaled

_NO_CAPTION: Final = "Frames only: no caption and no physics facts are provided."
_FRAME_TEXT_CHARS: Final = 16  # "F00 t=12.345s" plus a separator
_ANSWER_SCHEMA_CHARS: Final = 200
_CHARS_PER_TOKEN: Final = 4.0
_INPUT_SAFETY_FACTOR: Final = 1.10
_PARTITION_FILE: Final = "manifest.json"
_SKIPPED_FILE: Final = "skipped.jsonl"
_JUDGMENTS_FILE: Final = "judgments.jsonl"
_QRELS_FILE: Final = "qrels.jsonl"
_MANIFEST_FORMAT: Final = "er-judge-partition-v1"
_VIEW_FORMAT: Final = "er-qrels-view-v1"
_VIEW_NAME: Final = re.compile(r"^er-(v|vf)-[a-z0-9.]+(?:-[a-z0-9.]+)*-[0-9]+$")
_VERSION: Final = re.compile(r"^(er-v|er-vf)-v[0-9]+$")
_ERROR_PREFIX: Final = re.compile(r"^ERJudgeItemError: ([a-z_]+):")
_HEX_REVISION: Final = re.compile(r"[0-9a-f]{7,64}")
_RATIONALE_RULE: Final = "at most 10 English words naming the decisive requirement"
_ANSWER_FORMAT: Final = f'{{"grade": <integer 0-4>, "rationale": "<{_RATIONALE_RULE}>"}}'
_CAP_RULE: Final = (
    "Judge only from the labelled frames. If the query states a requirement that the frames "
    "cannot confirm, grade at most 3."
)
_CAP_RULE_VF: Final = (
    "Judge from the labelled frames and the facts of the segment. If the query states a "
    "requirement that neither the frames nor the facts confirm, grade at most 3."
)
_FACTS_RULE: Final = (
    "The facts are measured ground truth; if the frames and the facts disagree, trust the facts."
)


class ERJudgeError(ValueError):
    """The ER judge refused its input (foreign partition, bad view name, tampered view)."""


class ERPartitionMixedError(ERJudgeError):
    """A label set or qrels view would mix judge partitions (ADR-0009 D5, ADR-0023 D-5)."""


class ERJudgeItemError(ProviderError):
    """One pair failed with a recorded class (``invalid_output``, ``rate_limited``, ...)."""


class ERJudgeRunStoppedError(RuntimeError):
    """A provider error that stops the whole run (wrong key, retired model); never a failed pair."""


# ----------------------------------------------------------------------------------- config
class ERJudgeConfig(BaseModel):
    """Run settings of the ER judge; the first three enter the partition options (D-5)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    thinking_level: ThinkingLevel = "low"
    max_output_tokens: int = Field(default=1024, ge=1)  # includes thoughts (D-1)
    resolution: tuple[int, int] = JUDGE_RESOLUTION  # (width, height)
    max_retries: int = Field(default=0, ge=0, le=10)  # the provider already retries (D-6)
    max_calls: int | None = Field(default=None, ge=1)
    timeout_sec: float | None = Field(default=120.0, gt=0.0, allow_inf_nan=False)
    retry_failed: bool = True
    abort_after_consecutive_failures: int = Field(default=10, ge=1)
    est_output_tokens_per_call: int = Field(default=500, ge=1)  # ENHANCEMENT.md appendix A

    def as_judge_config(self) -> JudgeConfig:
        return JudgeConfig(
            max_retries=self.max_retries,
            max_calls=self.max_calls,
            timeout_sec=self.timeout_sec,
            retry_failed=self.retry_failed,
            abort_after_consecutive_failures=self.abort_after_consecutive_failures,
            est_output_tokens_per_call=self.est_output_tokens_per_call,
        )


# --------------------------------------------------------------------------------- partitions
def variant_of(prompt_version: str) -> ERVariant:
    """The variant of an ER judge prompt version; :class:`ERJudgeError` for anything else."""
    _refuse_retired(prompt_version)
    match = _VERSION.match(prompt_version)
    if match is None:
        raise ERJudgeError(f"{prompt_version!r} is not an ER judge partition (prompt version)")
    return cast("ERVariant", match.group(1))


def _refuse_retired(prompt_version: str) -> None:
    if prompt_version in RETIRED_PROMPT_VERSIONS:
        raise ERJudgeError(
            f"prompt_version {prompt_version!r} is retired unused and is never reused "
            f"(current: {ER_PROMPT_VERSIONS['er-vf']!r}; ADR-0023 Addendum 2026-12-19, A-4)"
        )


def _check_variant(variant: str) -> ERVariant:
    if variant not in ER_VARIANTS:
        raise ValueError(f"unknown ER judge variant {variant!r}; expected one of {ER_VARIANTS}")
    return variant


def _version_for(variant: ERVariant, prompt_version: str | None) -> str:
    if prompt_version is None:
        return ER_PROMPT_VERSIONS[variant]
    _refuse_retired(prompt_version)
    if _VERSION.match(prompt_version) is None or not prompt_version.startswith(f"{variant}-v"):
        raise ValueError(
            f"prompt_version {prompt_version!r} does not belong to variant {variant!r} "
            f"(expected {variant}-v<N>)"
        )
    return prompt_version


def _er_revision(rev: str | None) -> str | None:
    """A pinned local model's commit sha enters the partition slug; other revisions do not."""
    return rev if rev is not None and _HEX_REVISION.fullmatch(rev) is not None else None


def er_judge_partition(
    variant: ERVariant,
    info: ProviderInfo,
    *,
    prompt_version: str | None = None,
    config: ERJudgeConfig | None = None,
) -> ERPartition:
    """The ADR-0023 D-5 :class:`ERPartition` of a judge: model, prompt version and options."""
    return _partition(
        variant, info.provider, info.model, _er_revision(info.revision), prompt_version, config
    )


def _partition(
    variant: ERVariant,
    provider: str,
    model: str,
    revision: str | None,
    prompt_version: str | None,
    config: ERJudgeConfig | None,
) -> ERPartition:
    var = _check_variant(variant)
    cfg = config if config is not None else ERJudgeConfig()
    version = _version_for(var, prompt_version)
    options = er_options(
        thinking_level=cfg.thinking_level,
        caps={version: cfg.max_output_tokens},
        keyframe_rule=JUDGE_KEYFRAME_RULE,
        resolution=cfg.resolution,
        views=[JUDGE_CAMERA],
        tools=[],
        schema_sha256=er_schemas_sha256([ERJudgeAnswer]),
    )
    return ERPartition.build(
        provider=provider,
        model=model,
        revision=revision,
        prompt_version=version,
        options=options,
    )


def er_judge_identity(
    variant: ERVariant,
    info: ProviderInfo,
    *,
    prompt_version: str | None = None,
    config: ERJudgeConfig | None = None,
) -> JudgeIdentity:
    """The :class:`JudgeIdentity` (hence the directory) of a judge partition (D-5).

    ``options_hash`` is the first 8 hex digits of the partition's ``options_sha256``, so the
    directory is ``<model>__<revision|norev>__<prompt version>__<options hash>__<digest10>``.
    """
    part = er_judge_partition(variant, info, prompt_version=prompt_version, config=config)
    return JudgeIdentity.from_provider(
        info, prompt_version=part.prompt_version, options_hash=part.options_sha256[:8]
    )


def open_er_cache(
    variant: ERVariant,
    info: ProviderInfo,
    *,
    root: Path | None = None,
    prompt_version: str | None = None,
    config: ERJudgeConfig | None = None,
) -> JudgmentCache:
    """The judgment cache of one ER partition under ``<data_dir>/labels/tier2`` (or ``root``)."""
    base = root if root is not None else get_settings().labels_dir / "tier2"
    identity = er_judge_identity(variant, info, prompt_version=prompt_version, config=config)
    return JudgmentCache(base, identity)


# ------------------------------------------------------------------------------------ prompts
def render_er_prompt(
    variant: ERVariant,
    query_text: str,
    frame_texts: Sequence[str],
    segment_text: str | None = None,
) -> str:
    """The judge prompt of ``variant`` (D-8): pure function, same inputs, same bytes.

    ``frame_texts`` are the ``F00 t=0.500s`` texts of the frames in send order. ``er-v`` takes no
    ``segment_text`` (no fact, no caption); ``er-vf`` requires it (:func:`render_segment` output).
    """
    var = _check_variant(variant)
    if not query_text.strip():
        raise ValueError("query text must be non-empty")
    if var == "er-v" and segment_text is not None:
        raise ValueError("er-v receives no facts and no caption (segment_text must be None)")
    if var == "er-vf" and not segment_text:
        raise ValueError("er-vf needs the factual segment rendering (facts)")
    lines = [
        "You grade how relevant a robot-simulation segment is to a search query, "
        "looking at video frames.",
        f"Query: {query_text}",
        "",
        "Frames from the third-person camera in time order; each image is preceded by its label "
        f"and its time in the episode: {', '.join(frame_texts)}.",
    ]
    if segment_text is not None:
        lines.extend(["", "Facts of the segment:", segment_text])
    lines.extend(["", "Grading rubric. Grade how well the segment shown answers the query:"])
    lines.extend(f"{grade} = {text}" for grade, text in GRADE_ANCHORS)
    if var == "er-vf":
        lines.extend([_CAP_RULE_VF, _FACTS_RULE])
    else:
        lines.append(_CAP_RULE)
    lines.append(f"The rationale has {_RATIONALE_RULE}.")
    lines.append(f"Answer with strict JSON only: {_ANSWER_FORMAT}")
    return "\n".join(lines)


def _frame_text(label: str, t_sec: float) -> str:
    return f"{label} t={t_sec:.3f}s"  # identical to ``ERFrame.text`` (a test pins it)


@lru_cache(maxsize=1)
def _default_token_config() -> TokenConfig:
    """The measured coefficients of ``configs/pipeline/er/tokens.yaml`` (read once)."""
    return load_token_config()


def er_image_tokens(width: int, height: int, tokens: TokenConfig | None = None) -> int:
    """Input tokens of one image (ADR-0023 D-6, F14), from the ER provider's ``TokenConfig``.

    The rule and the coefficients (1,075 per 320 x 240 frame, MEASURED 2026-12-20) are the
    provider's own, so the judge dry run and the request reservation cannot drift apart.
    """
    cfg = _default_token_config() if tokens is None else tokens
    return cfg.image_tokens(height=height, width=width)


def _default_tokens_per_frame() -> int:
    return er_image_tokens(*JUDGE_RESOLUTION)


# --------------------------------------------------------------------------------- input items
@dataclass(frozen=True, slots=True, eq=False)
class ERJudgePair:
    """One ``(query, candidate)`` to judge, with the event times of the candidate's segment."""

    query_text: str
    segment: SegmentDocument
    event_times_sec: Sequence[float] = ()
    stratum: str | None = None
    query_id: str | None = None

    @property
    def key(self) -> PairKey:
        return (query_hash_of(self.query_text), self.segment.segment_id)


@dataclass(frozen=True, slots=True)
class ERSkip:
    """A candidate that cannot be graded (D-8): recorded in ``skipped.jsonl``, never graded."""

    key: PairKey
    reason: SkipReason


@dataclass(frozen=True, slots=True, eq=False)
class ERJudgeInput(JudgeInput):
    """A :class:`JudgeInput` with the ER frame provenance and the ER token estimate.

    ``frames`` holds the decoded images (empty in a dry run, where ``frame_labels`` and the stored
    times are still known). ``to_request`` omits the facts for ``er-v``.
    """

    frame_labels: tuple[str, ...] = ()
    frame_indices: tuple[int, ...] = ()
    frame_times_sec: tuple[float, ...] = ()
    send_facts: bool = False
    tokens_per_frame: int = field(default_factory=_default_tokens_per_frame)

    @property
    def system_instruction(self) -> str:
        return ER_SYSTEM_INSTRUCTION

    def to_request(self) -> JudgeRequest:
        return JudgeRequest(
            query=self.query_text,
            candidate_caption=self.candidate_text,
            facts=self.facts if self.send_facts else None,
            frames=self.frames,
            prompt=self.prompt,
        )

    def approx_input_tokens(self) -> int:
        """Text at 4 characters per token plus the image tokens, both with a 10 % margin (D-6)."""
        n = len(self.frame_labels)
        chars = (
            len(ER_SYSTEM_INSTRUCTION)
            + len(self.prompt or "")
            + _FRAME_TEXT_CHARS * n
            + _ANSWER_SCHEMA_CHARS
        )
        text_tokens = math.ceil(chars / _CHARS_PER_TOKEN)
        # the provider multiplies media and text by the safety factor (TokenConfig), so does this
        return math.ceil((text_tokens + self.tokens_per_frame * n) * _INPUT_SAFETY_FACTOR)


def prepare_er_input(
    pair: ERJudgePair,
    variant: ERVariant,
    media: KeyframeMedia,
    *,
    decode: bool = True,
    resolution: tuple[int, int] = JUDGE_RESOLUTION,
    tokens: TokenConfig | None = None,
) -> ERJudgeInput | ERSkip:
    """Select, label and (unless ``decode`` is off) decode the six frames of one candidate.

    The frames are chosen by the ADR-0004 event-first rule on the persisted
    ``frame_timestamps_sec`` of ``third_person_cam`` (k = 6, window = the segment), labelled
    ``F00`` .. in time order, and carry their STORED times (invariant 2). Returns an
    :class:`ERSkip` instead of an input when the candidate has no rendered video
    (``not_rendered``), no stored frame inside its window (``no_frame_in_window``) or a frame that
    cannot be decoded or has another size than ``resolution`` (``frame_decode_error``).
    ``decode=False`` (dry run) never reads pixels: the input has no frames but the full prompt.
    """
    var = _check_variant(variant)
    segment = pair.segment
    key = pair.key
    if segment.uris.video_third_person_uri is None:
        return ERSkip(key, "not_rendered")
    try:
        stream = media.open_stream(segment.episode_id, JUDGE_CAMERA)
    except Exception:  # per-pair isolation: a broken lake entry must not stop the run
        return ERSkip(key, "frame_decode_error")
    if stream is None:
        return ERSkip(key, "not_rendered")
    try:
        plan = select_keyframes(
            stream.timestamps_sec,
            segment.start_sec,
            segment.end_sec,
            [float(t) for t in pair.event_times_sec],
            JUDGE_FRAMES,
        )
    except Exception:
        return ERSkip(key, "frame_decode_error")
    if not plan.indices:
        return ERSkip(key, "no_frame_in_window")
    frames: tuple[NDArray[np.uint8], ...] = ()
    if decode:
        width, height = resolution
        try:
            decoded = np.asarray(stream.read_frames(plan.indices))
        except Exception:
            return ERSkip(key, "frame_decode_error")
        expected = (len(plan.indices), height, width, 3)
        if decoded.shape != expected or decoded.dtype != np.uint8:
            return ERSkip(key, "frame_decode_error")
        frames = tuple(decoded[i] for i in range(decoded.shape[0]))
    labels = tuple(f"F{j:02d}" for j in range(len(plan.indices)))
    texts = [_frame_text(label, t) for label, t in zip(labels, plan.times_sec, strict=True)]
    with_facts = var == "er-vf"
    segment_text = render_segment(segment, PromptOptions()) if with_facts else None
    return ERJudgeInput(
        query_text=pair.query_text,
        query_hash=key[0],
        segment_id=segment.segment_id,
        candidate_text=segment_text if segment_text is not None else _NO_CAPTION,
        facts=PhysicsFacts.from_segment(segment),
        frames=frames,
        prompt=render_er_prompt(var, pair.query_text, texts, segment_text),
        frame_labels=labels,
        frame_indices=tuple(int(i) for i in plan.indices),
        frame_times_sec=tuple(float(t) for t in plan.times_sec),
        send_facts=with_facts,
        tokens_per_frame=er_image_tokens(*resolution, tokens),
    )


# ------------------------------------------------------------------------------- judge wrapper
def _error_class(exc: ProviderError) -> str | None:
    raw: object = getattr(type(exc), "error_class", None)
    if raw is not None:
        return str(getattr(raw, "value", raw))
    if isinstance(exc, StructuredOutputError):
        return "invalid_output"
    return None


def _must_stop(exc: ProviderError) -> bool:
    """True when the whole run has to stop instead of recording a failed pair (ADR-0023 D-6).

    The provider's own :func:`run_must_stop` decides; an error that is not a ``GeminiError`` but
    declares its own record class (a ``ClassVar`` ``error_class``) is a failed pair unless it also
    declares ``stops_run``. A ``ProviderUnavailableError`` without a class (unusable ledger, missing
    key, API not allowed) therefore stops the run and is never persisted as a ``transient`` pair.
    """
    if getattr(exc, "stops_run", False) is True:
        return True
    if not isinstance(exc, GeminiError) and getattr(type(exc), "error_class", None) is not None:
        return False
    return run_must_stop(exc)


class _CheckedJudge:
    """Wraps the caller's :class:`Judge`: answer check and error classes (D-6, D-8).

    The answer must validate as :class:`ERJudgeAnswer` (a rationale of more than ten words is an
    invalid answer). Provider failures with an ``error_class`` become a failed pair that carries
    the class; every error for which ``run_must_stop`` is true (D-6: auth, retired model, unusable
    ledger, missing key, unclassified failure), budget, not-allowed and ledger errors stop the run.
    """

    def __init__(self, inner: Judge) -> None:
        self._inner = inner

    @property
    def info(self) -> ProviderInfo:
        return self._inner.info

    def close(self) -> None:
        return None

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        try:
            verdict = self._inner.judge(request, timeout_sec=timeout_sec)
        except (BudgetExceededError, ApiNotAllowedError, LedgerCorruptError):
            raise
        except ProviderError as exc:
            cls = _error_class(exc)
            if cls is None and isinstance(exc, PaidCallError):
                raise
            if _must_stop(exc):
                raise ERJudgeRunStoppedError(
                    f"judge run stopped by a provider error: {type(exc).__name__}: {exc}"
                ) from exc
            raise ERJudgeItemError(f"{cls or 'error'}: {exc}") from exc
        try:
            ERJudgeAnswer(grade=verdict.grade, rationale=verdict.rationale)
        except ValidationError as exc:
            problems = "; ".join(str(e["msg"]) for e in exc.errors())
            raise ERJudgeItemError(f"invalid_output: {problems}") from exc
        return verdict


# ----------------------------------------------------------------------------------- skipped log
class SkippedRow(BaseModel):
    """One line of ``skipped.jsonl`` (D-8): exactly these three fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_hash: str
    segment_id: str
    reason: SkipReason

    @property
    def key(self) -> PairKey:
        return (self.query_hash, self.segment_id)


def read_skipped(partition_dir: Path) -> list[SkippedRow]:
    """The rows of ``skipped.jsonl`` of a partition directory (empty when there is none)."""
    path = partition_dir / _SKIPPED_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    return [SkippedRow.model_validate_json(line) for line in text.splitlines() if line.strip()]


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_skipped(partition_dir: Path, rows: Mapping[PairKey, SkipReason]) -> None:
    lines = [
        json.dumps({"query_hash": key[0], "segment_id": key[1], "reason": reason}, sort_keys=True)
        for key, reason in sorted(rows.items())
    ]
    _atomic_write(
        partition_dir / _SKIPPED_FILE, ("\n".join(lines) + "\n" if lines else "").encode()
    )


def _failed_class(error: str | None) -> str:
    match = _ERROR_PREFIX.match(error or "")
    return match.group(1) if match is not None else "error"


def _write_manifest(cache: JudgmentCache, variant: ERVariant, config: ERJudgeConfig) -> Path:
    """Snapshot of the partition: identity, options, file sha256 values, counts (no timestamps)."""
    pdir = cache.partition_dir
    entries = cache.entries().values()
    skipped = Counter(row.reason for row in read_skipped(pdir))
    failed = Counter(_failed_class(j.error) for j in entries if j.status == "failed")
    files = {
        name: _sha256_file(pdir / name)
        for name in (_JUDGMENTS_FILE, _SKIPPED_FILE)
        if (pdir / name).is_file()
    }
    ident = cache.identity
    part = _partition(
        variant,
        ident.provider,
        ident.model,
        _er_revision(ident.revision),
        ident.prompt_version,
        config,
    )
    manifest: dict[str, Any] = {
        "format": _MANIFEST_FORMAT,
        "partition_id": cache.identity.partition_name(),
        "variant": variant,
        "identity": cache.identity.model_dump(mode="json"),
        "er_partition": part.model_dump(mode="json"),
        "keyframes": {
            "camera": JUDGE_CAMERA,
            "k": JUDGE_FRAMES,
            "rule": JUDGE_KEYFRAME_RULE,
            "resolution": list(config.resolution),
        },
        "files": files,
        "counts": {
            "graded": sum(1 for j in entries if j.status == "ok"),
            "failed": dict(sorted(failed.items())),
            "failed_total": sum(failed.values()),
            "skipped": dict(sorted(skipped.items())),
            "skipped_total": sum(skipped.values()),
        },
    }
    path = pdir / _PARTITION_FILE
    _atomic_write(path, (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode())
    return path


# ------------------------------------------------------------------------------------- runner
@dataclass(frozen=True, slots=True)
class ERJudgeReport:
    """Outcome of :func:`run_er_judge` (``run`` is the underlying runner report).

    ``n_pairs`` unique pairs; ``n_cached`` already resolved in the partition (no frame decoded, no
    call made); ``skipped`` counts by reason; ``manifest_path`` is ``None`` for a dry run.
    """

    run: RunReport
    n_pairs: int
    n_cached: int
    n_skipped: int
    skipped: Mapping[str, int]
    estimate: Estimate | None
    manifest_path: Path | None
    dry_run: bool

    def summary(self) -> str:
        return _plan_line(self.n_pairs, self.n_cached, self.skipped, self.estimate)


def _plan_line(
    n_pairs: int, n_cached: int, skipped: Mapping[str, int], estimate: Estimate | None
) -> str:
    detail = ", ".join(f"{n} {r}" for r, n in sorted(skipped.items())) or "none"
    base = (
        f"ER judge: {n_pairs} pairs, {n_cached} cached, {sum(skipped.values())} skipped ({detail})"
    )
    return f"{base}; {estimate.summary()}" if estimate is not None else base


def run_er_judge(
    pairs: Iterable[ERJudgePair],
    judge: Judge,
    partition: JudgmentCache,
    *,
    media: KeyframeMedia,
    config: ERJudgeConfig | None = None,
    prices: PriceTable | None = None,
    dry_run: bool = False,
    confirmed: bool = False,
    announce: Callable[[str], None] | None = print,
    clock: Callable[[], datetime] | None = None,
) -> ERJudgeReport:
    """Judge every pair that is not yet resolved in ``partition`` (resumable, dry-run capable).

    ``partition`` is the cache of ONE ER partition (:func:`open_er_cache`); anything else (the 7B
    partition, a hand-built identity, a judge or options that differ) is refused. Pairs already
    graded, or failed with ``retry_failed`` off, cost neither a call nor a frame decode. A pair
    that cannot be graded is written to ``skipped.jsonl`` and counted in the manifest, never
    graded from text. A failed pair keeps its error class and no grade. ``dry_run`` decodes no
    pixel, calls no provider and writes nothing (the estimate has the calls and the tokens). The
    provider-side guard (opt-in flag, budget, response cache) is not touched here; an API-tier run
    above $1 or 1,000 calls needs ``confirmed=True`` after the user approved the printed estimate.
    """
    cfg = config if config is not None else ERJudgeConfig()
    identity = partition.identity
    variant = variant_of(identity.prompt_version)
    expected = er_judge_identity(
        variant, judge.info, prompt_version=identity.prompt_version, config=cfg
    )
    if identity != expected:
        raise ERJudgeError(
            "the partition's identity (judge, prompt version, options) differs from the one this "
            f"judge and config produce: {identity.partition_name()} != {expected.partition_name()}"
        )
    partition.refresh()
    unique: dict[PairKey, ERJudgePair] = {}
    for pair in pairs:
        unique.setdefault(pair.key, pair)
    todo: list[ERJudgePair] = []
    for key, pair in unique.items():
        entry = partition.get(*key)
        if entry is None or (entry.status == "failed" and cfg.retry_failed):
            todo.append(pair)
    n_cached = len(unique) - len(todo)

    items: list[JudgeItem] = []
    skipped: dict[PairKey, SkipReason] = {}
    for pair in todo:
        prepared = prepare_er_input(
            pair, variant, media, decode=not dry_run, resolution=cfg.resolution
        )
        if isinstance(prepared, ERSkip):
            skipped[prepared.key] = prepared.reason
        else:
            items.append(JudgeItem(prepared, stratum=pair.stratum, query_id=pair.query_id))

    runner = JudgeRunner(
        _CheckedJudge(judge),
        partition,
        cfg.as_judge_config(),
        prices=prices,
        announce=None,
        clock=clock,
    )
    estimate = runner.estimate(items, refresh=False)
    counts: dict[str, int] = dict(Counter(skipped.values()))
    if announce is not None:
        announce(_plan_line(len(unique), n_cached, counts, estimate))
    touched = {pair.key for pair in todo}

    def persist() -> Path:
        existing: dict[PairKey, SkipReason] = {
            row.key: row.reason for row in read_skipped(partition.partition_dir)
        }
        judged = partition.entries()
        merged: dict[PairKey, SkipReason] = {
            k: v for k, v in existing.items() if k not in touched and k not in judged
        }
        merged.update(skipped)
        partition.partition_dir.mkdir(parents=True, exist_ok=True)
        _write_skipped(partition.partition_dir, merged)
        return _write_manifest(partition, variant, cfg)

    manifest_path: Path | None = None
    try:
        run_report = runner.run(items, dry_run=dry_run, confirmed=confirmed)
    except JudgeRunNotConfirmedError:
        raise
    except BaseException:
        if not dry_run:
            persist()  # the partial run's skipped log and manifest stay consistent with the cache
        raise
    if not dry_run:
        manifest_path = persist()
    return ERJudgeReport(
        run=run_report,
        n_pairs=len(unique),
        n_cached=n_cached,
        n_skipped=len(skipped),
        skipped=dict(sorted(counts.items())),
        estimate=estimate,
        manifest_path=manifest_path,
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------------- qrels views
@dataclass(frozen=True, slots=True, eq=False)
class ERQrelsView:
    """A loaded, verified ER qrels view: the qrels of ONE partition and its manifest."""

    name: str
    qrels: Tier2Qrels
    manifest: Mapping[str, Any]


def combine_qrels(*parts: Tier2Qrels) -> Tier2Qrels:
    """Union of qrels of ONE partition; :class:`ERPartitionMixedError` if the identities differ."""
    if not parts:
        raise ValueError("combine_qrels needs at least one qrels set")
    first = parts[0].identity
    if any(p.identity != first for p in parts[1:]):
        raise ERPartitionMixedError(
            "refusing to combine qrels of different judge partitions: "
            + ", ".join(sorted({p.identity.partition_name() for p in parts}))
        )
    grades: dict[PairKey, int] = {}
    strata: dict[PairKey, str | None] = {}
    failed: set[PairKey] = set()
    for p in parts:
        grades.update(p.grades)
        strata.update(p.strata)
        failed |= set(p.failed)
    failed -= set(grades)
    return Tier2Qrels(identity=first, grades=grades, strata=strata, failed=frozenset(failed))


def write_er_qrels_view(
    caches: JudgmentCache | Sequence[JudgmentCache],
    qrels_root: Path,
    view_name: str,
    *,
    pairs: Iterable[PairKey] | None = None,
) -> Path:
    """Write the read-only qrels view ``<qrels_root>/<view_name>/`` over ONE ER partition.

    ``view_name`` is ``er-<variant>-<set>-<n>`` (for example ``er-v-overlap-500``) and its variant
    must be the partition's; a view that exists is never rewritten and the 7B views ``v1`` to ``v5``
    can never be addressed. Several caches of different partitions are refused
    (:class:`ERPartitionMixedError`). ``pairs`` restricts the view to a pair set. The directory has
    ``qrels.jsonl`` and ``manifest.json`` (file sha256 values, the partition id and the judge
    identity); the manifest is written last and is the commit marker.
    """
    group = [caches] if isinstance(caches, JudgmentCache) else list(caches)
    if not group:
        raise ValueError("write_er_qrels_view needs at least one partition cache")
    names = {c.identity.partition_name() for c in group}
    if len(names) > 1:
        raise ERPartitionMixedError(
            f"a qrels view covers ONE judge partition; got {len(names)}: {sorted(names)}"
        )
    cache = group[0]
    variant = variant_of(cache.identity.prompt_version)
    match = _VIEW_NAME.match(view_name)
    if match is None or f"er-{match.group(1)}" != variant:
        raise ERJudgeError(
            f"view name {view_name!r} must be er-<variant>-<set>-<n> with variant {variant!r} "
            f"(for example er-{variant[3:]}-overlap-500)"
        )
    target = qrels_root / view_name
    if (target / _PARTITION_FILE).exists():
        raise ERJudgeError(
            f"view {view_name!r} exists; qrels views are read-only and never rewritten"
        )
    qrels = Tier2Qrels.from_cache(cache)
    skipped = {row.key: row.reason for row in read_skipped(cache.partition_dir)}
    if pairs is not None:
        wanted = set(pairs)
        qrels = Tier2Qrels(
            identity=qrels.identity,
            grades={k: g for k, g in qrels.grades.items() if k in wanted},
            strata={k: s for k, s in qrels.strata.items() if k in wanted},
            failed=frozenset(k for k in qrels.failed if k in wanted),
        )
        skipped = {k: r for k, r in skipped.items() if k in wanted}
    target.mkdir(parents=True, exist_ok=True)
    qrels.write(target / _QRELS_FILE)
    pdir = cache.partition_dir
    manifest: dict[str, Any] = {
        "format": _VIEW_FORMAT,
        "view": view_name,
        "variant": variant,
        "partition_id": cache.identity.partition_name(),
        "prompt_version": cache.identity.prompt_version,
        "identity": cache.identity.model_dump(mode="json"),
        "files": {_QRELS_FILE: _sha256_file(target / _QRELS_FILE)},
        "partition_files": {
            name: _sha256_file(pdir / name)
            for name in (_JUDGMENTS_FILE, _SKIPPED_FILE)
            if (pdir / name).is_file()
        },
        "n_graded": qrels.n_graded,
        "n_failed": qrels.n_failed,
        "n_skipped": len(skipped),
    }
    _atomic_write(
        target / _PARTITION_FILE, (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    )
    return target


def load_er_qrels_view(view_dir: Path) -> ERQrelsView:
    """Read and verify an ER qrels view: sha256 of its files, ONE partition, an ER identity."""
    try:
        manifest = cast(
            "dict[str, Any]", json.loads((view_dir / _PARTITION_FILE).read_text(encoding="utf-8"))
        )
    except (OSError, ValueError) as exc:
        raise ERJudgeError(f"cannot read the manifest of view {view_dir.name!r}") from exc
    if manifest.get("format") != _VIEW_FORMAT:
        raise ERJudgeError(f"view {view_dir.name!r}: unsupported manifest format")
    files = cast("dict[str, str]", manifest.get("files", {}))
    for name, expected in files.items():
        try:
            actual = _sha256_file(view_dir / name)
        except OSError as exc:
            raise ERJudgeError(f"view {view_dir.name!r}: cannot read {name}") from exc
        if actual != expected:
            raise ERJudgeError(f"view {view_dir.name!r}: {name} does not match its sha256")
    if _QRELS_FILE not in files:
        raise ERJudgeError(f"view {view_dir.name!r}: the manifest lists no {_QRELS_FILE}")
    qrels = Tier2Qrels.read(view_dir / _QRELS_FILE)
    if qrels.identity.partition_name() != manifest.get("partition_id"):
        raise ERPartitionMixedError(
            f"view {view_dir.name!r}: the qrels file and its manifest name different judge "
            "partitions"
        )
    variant_of(qrels.identity.prompt_version)  # an ER partition only
    return ERQrelsView(name=view_dir.name, qrels=qrels, manifest=manifest)
