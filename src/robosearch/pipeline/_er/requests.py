"""ER-Sim-Bench request builders (ADR-0023 D-1, Addendum 2026-12-19 A-1 and A-3).

L3 (``pipeline``). Everything that turns one rendered episode into the labelled requests of the
bench, as pure functions and small classes over an injected :class:`BenchEpisode` (no lake, no
renderer, no provider call, no network):

* the **prompt set** ``configs/pipeline/er/prompts.yaml`` (:func:`load_prompt_set`): versioned
  prompt texts, output caps and answer models; a change of any of them is a new prompt version and
  so a new partition (ER rule);
* the **keyframe rules**: ``kf2fps-v1`` (:func:`kf2fps_indices`, one labelled frame per ``1 / rate``
  seconds, the nearest STORED frame, ties to the lowest index) and the spatial frames K0 / K1 / K2
  (:func:`spatial_indices`, A-1: K1 is the first stored frame at or after the earliest
  ``CONTACT_START`` with the three fallbacks of A-1). Frame labels map to time only through the
  persisted ``frame_timestamps_sec`` of the frames that were sent (invariant 2). This module
  deliberately does NOT use ``pipeline._vlm.keyframes.select_keyframes`` (the event-first selector
  of the judge, A-3): the bench frames K0 / K1 / K2 and the ``kf2fps-v1`` frames are other rules;
* the **requests of D-1** per episode (:class:`EpisodeRequestBuilder`): ten unconditional plus up to
  three conditional ones, in the order temporal, point-named K0..K2, point-all, boxes, progress at
  three cuts, MP4, trajectory, count, contact. The combined temporal request comes first so that a
  partial record always holds the item the annotation audit shares (``erb-temporal-v1/all``);
* the **counterfactual pairs** (:func:`choose_counterfactual_pairs` and
  :func:`build_counterfactual_request`).

Item ids are ``<prompt id>/<tag>[#r<repeat>]`` with the prompt ids of ``scoring.yaml`` ``items``;
every spatial item has exactly one frame in ``frames[0]``; a temporal item lists all frames sent
(``F<nn>``, with a ``T`` / ``W`` suffix for two views); a progress item's last frame is its cut.
Randomness: only explicit ``np.random.Generator`` arguments (invariant 9).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol, Self, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from robosearch.providers.base import ERFrame, ERRequest
from robosearch.schemas.er import (
    ER_ANSWER_MODELS,
    ERFrameRef,
    ThinkingLevel,
    canonical_json_bytes,
)

__all__ = [
    "DEFAULT_PROMPTS_PATH",
    "PROMPT_IDS",
    "BenchEpisode",
    "BenchRequest",
    "CounterfactualPair",
    "EpisodeRequestBuilder",
    "Family",
    "FamilyMember",
    "FamilyRow",
    "KeyframeConfig",
    "PromptSet",
    "PromptSpec",
    "RequestError",
    "RequestOptions",
    "SpatialFrames",
    "T0Frame",
    "build_counterfactual_request",
    "choose_counterfactual_pairs",
    "families_from_rows",
    "kf2fps_indices",
    "load_prompt_set",
    "nearest_indices",
    "progress_cut_counts",
    "spatial_indices",
]

F64 = NDArray[np.float64]
U8 = NDArray[np.uint8]


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise FileNotFoundError("repository root (pyproject.toml) not found above _er/requests.py")


DEFAULT_PROMPTS_PATH: Final[Path] = _repo_root() / "configs" / "pipeline" / "er" / "prompts.yaml"

PROMPT_IDS: Final[tuple[str, ...]] = (
    "erb-point-named-v1",
    "erb-point-all-v1",
    "erb-boxes-v1",
    "erb-count-v1",
    "erb-contact-v1",
    "erb-traj-v1",
    "erb-temporal-v1",
    "erb-progress-v1",
    "erb-mp4-v1",
    "erb-cf-v1",
)
"""The ten prompt ids of ``scoring.yaml`` ``items`` (the scorer's item kinds)."""


class RequestError(ValueError):
    """A request cannot be built; ``reason`` is a stable code the caller counts."""

    def __init__(self, reason: str, detail: str = "") -> None:
        self.reason = reason
        super().__init__(f"{reason}: {detail}" if detail else reason)


# =================================================================================== prompt set
class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PromptSpec(_Frozen):
    """One prompt id: its template, answer model and output caps (``max_output_tokens``)."""

    answer_model: str
    cap_low: int = Field(gt=0)
    cap_high: int = Field(gt=0)
    template: str = Field(min_length=1)
    tag: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._:+-]+$")

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.answer_model not in ER_ANSWER_MODELS:
            raise ValueError(f"unknown answer model {self.answer_model!r}")
        if self.cap_high < self.cap_low:
            raise ValueError("cap_high must not be below cap_low")
        return self


class PromptSet(_Frozen):
    """``configs/pipeline/er/prompts.yaml`` (module docs of the file)."""

    version: Literal[1]
    prompt_version: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    description: str = ""
    system_instruction: str = Field(min_length=1)
    spatial_labels: tuple[str, str, str]
    task_sentences: Mapping[str, str]
    default_sentence: str = Field(min_length=1)
    trajectory_goals: Mapping[str, str]
    two_view_note: str = Field(min_length=1)
    axis_phrases: Mapping[str, str]
    prompts: Mapping[str, PromptSpec]

    @model_validator(mode="after")
    def _check(self) -> Self:
        if set(self.prompts) != set(PROMPT_IDS):
            raise ValueError(
                f"prompts must be exactly {sorted(PROMPT_IDS)}, differences: "
                f"{sorted(set(self.prompts) ^ set(PROMPT_IDS))}"
            )
        if len(set(self.spatial_labels)) != 3:
            raise ValueError("spatial_labels must be three distinct labels")
        return self

    def spec(self, prompt_id: str) -> PromptSpec:
        return self.prompts[prompt_id]

    def answer_schema(self, prompt_id: str) -> type[BaseModel]:
        """The answer model (pydantic class) of a prompt id."""
        return ER_ANSWER_MODELS[self.prompts[prompt_id].answer_model]

    def caps(self, cap_set: Literal["low", "high"]) -> dict[str, int]:
        """``prompt id -> max_output_tokens`` of the partition (D-1 caps table)."""
        return {
            pid: (spec.cap_low if cap_set == "low" else spec.cap_high)
            for pid, spec in sorted(self.prompts.items())
        }

    def schema_model_names(self) -> tuple[str, ...]:
        """Sorted distinct answer-model names (they enter ``schema_sha256`` of the options)."""
        return tuple(sorted({s.answer_model for s in self.prompts.values()}))

    def sentence(self, task_type: str, shape: str) -> str:
        template = self.task_sentences.get(task_type, self.default_sentence)
        return template.replace("{shape}", shape.replace("_", " ").strip() or "object")

    def digest(self) -> str:
        """sha256 of the canonical JSON of the parsed prompt set (independent of YAML layout)."""
        return hashlib.sha256(canonical_json_bytes(self.model_dump(mode="json"))).hexdigest()


def load_prompt_set(path: str | Path = DEFAULT_PROMPTS_PATH) -> PromptSet:
    """Parse and validate ``prompts.yaml`` (unknown keys are rejected)."""
    raw: object = yaml.safe_load(Path(path).read_text(encoding="utf-8"))  # pyright: ignore[reportUnknownMemberType]
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return PromptSet.model_validate(cast("Mapping[str, object]", raw))


# ============================================================================= keyframe config
class KeyframeConfig(_Frozen):
    """``bench.yaml`` ``keyframes`` (rule ``kf2fps-v1``, K1 rule of A-1)."""

    camera: str = Field(min_length=1)
    wrist_camera: str = Field(min_length=1)
    rule: str = Field(min_length=1)
    rate_hz: FiniteFloat = Field(gt=0.0)
    max_frames: int = Field(gt=0, le=100)
    k1_rule: str = Field(min_length=1)
    progress_cuts: int = Field(gt=0)

    @property
    def rule_id(self) -> str:
        """The partition's ``keyframe_rule``: the frame rule and the K1 rule (A-1)."""
        return f"{self.rule}+k1={self.k1_rule}"


@dataclass(frozen=True, slots=True)
class RequestOptions:
    """The request-side values of a partition's options (D-5): they change the request, not just
    the bookkeeping, so they are part of how a request is built."""

    thinking_level: ThinkingLevel
    cap_set: Literal["low", "high"]
    resolution: tuple[int, int]  # (width, height)
    views: tuple[str, ...]
    tools: tuple[str, ...] = ()


# ================================================================================ frame rules
def nearest_indices(timestamps_sec: F64, targets_sec: F64) -> tuple[int, ...]:
    """Stored index nearest to each target time (ties to the lowest index). Vectorised."""
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    taus = np.asarray(targets_sec, dtype=np.float64)
    n = int(ts.shape[0])
    if n == 0:
        raise RequestError("empty_timestamps")
    pos = np.searchsorted(ts, taus, side="left")
    lo = np.clip(pos - 1, 0, n - 1)
    hi = np.clip(pos, 0, n - 1)
    pick = np.where(np.abs(ts[lo] - taus) <= np.abs(ts[hi] - taus), lo, hi)
    return tuple(int(i) for i in pick)


def _check_axis(timestamps_sec: F64) -> F64:
    ts = np.asarray(timestamps_sec, dtype=np.float64)
    if ts.ndim != 1 or ts.shape[0] == 0 or not bool(np.isfinite(ts).all()):
        raise RequestError("bad_timestamps", "frame_timestamps_sec must be non-empty, 1-D, finite")
    if ts.shape[0] > 1 and not bool((np.diff(ts) > 0.0).all()):
        raise RequestError("bad_timestamps", "frame_timestamps_sec must be strictly increasing")
    return ts


def kf2fps_taus(timestamps_sec: F64, rate_hz: float, *, max_frames: int = 100) -> F64:
    """Target times ``tau_j = start + j / rate_hz``, ``j = 0 .. floor((t_last - start) * rate)``."""
    ts = _check_axis(timestamps_sec)
    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise RequestError("bad_rate", "rate_hz must be positive")
    start = float(ts[0])
    n = math.floor((float(ts[-1]) - start) * rate_hz + 1e-9) + 1
    if n > max_frames:
        raise RequestError(
            "too_many_frames", f"{n} labelled frames exceed the limit of {max_frames}"
        )
    return start + np.arange(n, dtype=np.float64) / rate_hz


def kf2fps_indices(
    timestamps_sec: F64, rate_hz: float, *, max_frames: int = 100
) -> tuple[int, ...]:
    """Stored frame indices of ``kf2fps-v1`` (ADR-0023 D-1).

    ``tau_j = start + j / rate_hz`` with ``start = timestamps_sec[0]``; the index is
    ``argmin |timestamps_sec[i] - tau_j|``, ties to the lowest index. The times are always entries
    of ``timestamps_sec`` (invariant 2). The audit calls this function (``er_audit.kf2fps_indices``
    only translates the error type); ``RequestError`` for an empty, non-finite or non-increasing
    axis or more than ``max_frames`` frames (labels are ``F00 .. F99``).
    """
    ts = _check_axis(timestamps_sec)
    return nearest_indices(ts, kf2fps_taus(ts, rate_hz, max_frames=max_frames))


def progress_cut_counts(n_frames: int, cuts: int = 3) -> tuple[int, ...]:
    """Frame counts of the progress cuts: ``ceil(c * J / cuts)`` for ``c = 1 .. cuts`` (D-1).

    The cut frame is the LAST frame of the request (index ``count - 1``); the last cut sends every
    frame. Strictly the counts are non-decreasing; for ``J < cuts`` two cuts may coincide (kept:
    each cut is its own item).
    """
    if n_frames <= 0 or cuts <= 0:
        raise RequestError("bad_cuts", f"n_frames={n_frames}, cuts={cuts}")
    return tuple(math.ceil(c * n_frames / cuts) for c in range(1, cuts + 1))


@dataclass(frozen=True, slots=True)
class SpatialFrames:
    """Stored indices of K0, K1, K2 and where K1 came from (A-1)."""

    k0: int
    k1: int
    k2: int
    k1_source: Literal["contact_start", "earliest_event", "after_last_frame", "mid_episode"]

    def by_tag(self, tag: str, labels: Sequence[str]) -> int:
        return (self.k0, self.k1, self.k2)[list(labels).index(tag)]


def spatial_indices(
    timestamps_sec: F64,
    *,
    contact_start_sec: float | None,
    earliest_event_sec: float | None,
    atol_sec: float = 1e-9,
) -> SpatialFrames:
    """K0 (first stored frame), K1 and K2 (last stored frame) of an episode (A-1).

    K1 is ``min { i : frame_timestamps_sec[i] >= t_cs - atol }`` for ``t_cs`` the earliest
    ``CONTACT_START``. Fallbacks, in order: (a) no ``CONTACT_START``: the same rule for the earliest
    event of any type; (b) no stored frame at or after that time: the last stored frame; (c) no
    event at all: the stored frame nearest to ``start + (t_last - start) / 2`` (ties to the lowest
    index). The returned time is always a stored value (invariant 2).
    """
    ts = _check_axis(timestamps_sec)
    n = int(ts.shape[0])
    source: Literal["contact_start", "earliest_event", "after_last_frame", "mid_episode"]
    t_event = contact_start_sec if contact_start_sec is not None else earliest_event_sec
    if t_event is None:
        mid = float(ts[0]) + (float(ts[-1]) - float(ts[0])) / 2.0
        k1 = nearest_indices(ts, np.asarray([mid], dtype=np.float64))[0]
        source = "mid_episode"
    else:
        if not math.isfinite(t_event):
            raise RequestError("bad_event_time", f"{t_event!r}")
        k1 = int(np.searchsorted(ts, t_event - atol_sec, side="left"))
        if k1 >= n:
            k1, source = n - 1, "after_last_frame"
        else:
            source = "contact_start" if contact_start_sec is not None else "earliest_event"
    return SpatialFrames(k0=0, k1=k1, k2=n - 1, k1_source=source)


# =================================================================================== the episode
class BenchEpisode(Protocol):
    """What the request builder needs from one open episode (the lake source and the tests).

    Times are stored values of the episode's ``time`` axis. ``read_frames`` decodes frames of one
    camera as ``(n, H, W, 3)`` uint8 RGB at the requested ``(width, height)`` (a size the episode
    cannot supply raises). ``visible_object_count`` and ``contact_in_image`` are ground-truth
    eligibility tests of the conditional requests (D-1 requests 12 and 13); they are asked for the
    stored frame index of the camera.
    """

    @property
    def episode_id(self) -> str: ...

    @property
    def task_type(self) -> str: ...

    @property
    def target_shape(self) -> str: ...

    @property
    def contact_start_sec(self) -> float | None: ...

    @property
    def earliest_event_sec(self) -> float | None: ...

    def timestamps_sec(self, camera: str) -> F64 | None:
        """Persisted ``frame_timestamps_sec`` of the camera, ``None`` if it was not rendered."""
        ...

    def read_frames(self, camera: str, indices: Sequence[int], size: tuple[int, int]) -> U8: ...

    def visible_object_count(self, index: int) -> int: ...

    def contact_in_image(self, index: int) -> bool: ...

    def read_video(self, camera: str) -> bytes: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True, eq=False)
class BenchRequest:
    """One request of the bench with what the record needs (item id, frame refs, schema).

    ``answer_labels`` are the frame labels an answer may name (``F07`` for the frames ``F07T`` and
    ``F07W``); empty for items whose answer carries no frame label.
    """

    item_id: str
    prompt_id: str
    tag: str
    repeat: int
    request: ERRequest
    schema: type[BaseModel]
    frames: tuple[ERFrameRef, ...]
    answer_labels: tuple[str, ...] = ()
    check_labels: bool = False


def _item_id(prompt_id: str, tag: str, repeat: int) -> str:
    return f"{prompt_id}/{tag}" + (f"#r{repeat}" if repeat > 1 else "")


class EpisodeRequestBuilder:
    """The requests of ADR-0023 D-1 for one episode (see the module docs for the order).

    ``only`` filters by item id WITHOUT a repeat suffix (``erb-point-all-v1/K1``); frames are
    decoded lazily, so an ablation of two items decodes only what they need. ``repeats`` are the
    run numbers to emit (``(1,)`` the base run, ``(2, 3)`` the repeatability ablation).
    """

    def __init__(
        self,
        episode: BenchEpisode,
        prompts: PromptSet,
        keyframes: KeyframeConfig,
        options: RequestOptions,
        *,
        atol_sec: float = 1e-9,
        only: Callable[[str], bool] | None = None,
        repeats: Sequence[int] = (1,),
    ) -> None:
        if any(r < 1 for r in repeats):
            raise ValueError("repeats are 1-based run numbers")
        if len(options.views) not in (1, 2) or keyframes.camera not in options.views:
            raise ValueError("views must be the third-person camera, optionally with the wrist one")
        self._ep = episode
        self._prompts = prompts
        self._kf = keyframes
        self._opt = options
        self._atol = atol_sec
        self._only = only
        self._repeats = tuple(repeats)
        self._caps = prompts.caps(options.cap_set)
        self._ts: F64 | None = None
        self._spatial: SpatialFrames | None = None
        self._spatial_images: dict[int, U8] = {}
        self._temporal: tuple[tuple[ERFrame, ...], tuple[ERFrameRef, ...], int] | None = None

    # ------------------------------------------------------------------------- lazy inputs
    def _stamps(self) -> F64:
        if self._ts is None:
            ts = self._ep.timestamps_sec(self._kf.camera)
            if ts is None:
                raise RequestError("no_rendered_frames", self._ep.episode_id)
            self._ts = _check_axis(ts)
        return self._ts

    def spatial(self) -> SpatialFrames:
        if self._spatial is None:
            self._spatial = spatial_indices(
                self._stamps(),
                contact_start_sec=self._ep.contact_start_sec,
                earliest_event_sec=self._ep.earliest_event_sec,
                atol_sec=self._atol,
            )
        return self._spatial

    def _decode(self, camera: str, indices: Sequence[int]) -> U8:
        images = np.asarray(
            self._ep.read_frames(camera, list(indices), self._opt.resolution), dtype=np.uint8
        )
        width, height = self._opt.resolution
        if images.ndim != 4 or images.shape[0] != len(indices) or images.shape[3] != 3:
            raise RequestError("bad_frame_array", f"shape {images.shape}")
        if (int(images.shape[2]), int(images.shape[1])) != (width, height):
            raise RequestError(
                "frame_size_mismatch",
                f"{images.shape[2]}x{images.shape[1]} stored, {width}x{height} in the partition",
            )
        return images

    def _spatial_frame(self, tag: str) -> tuple[ERFrame, ERFrameRef, int]:
        labels = self._prompts.spatial_labels
        index = self.spatial().by_tag(tag, labels)
        if index not in self._spatial_images:
            self._spatial_images[index] = self._decode(self._kf.camera, [index])[0]
        t_sec = float(self._stamps()[index])
        frame = ERFrame(
            image=self._spatial_images[index], t_sec=t_sec, camera=self._kf.camera, label=tag
        )
        return frame, ERFrameRef(label=tag, frame_index=index, t_sec=t_sec), index

    def _temporal_frames(self) -> tuple[tuple[ERFrame, ...], tuple[ERFrameRef, ...], int]:
        """All ``kf2fps-v1`` frames; two views interleave ``F<nn>T`` / ``F<nn>W`` at the same tau.

        The third element is the number of time steps ``J``.
        """
        if self._temporal is not None:
            return self._temporal
        ts = self._stamps()
        taus = kf2fps_taus(ts, self._kf.rate_hz, max_frames=self._kf.max_frames)
        third = nearest_indices(ts, taus)
        images_t = self._decode(self._kf.camera, third)
        frames: list[ERFrame] = []
        refs: list[ERFrameRef] = []
        if len(self._opt.views) == 1:
            for j, i in enumerate(third):
                t_sec = float(ts[i])
                label = f"F{j:02d}"
                frames.append(
                    ERFrame(image=images_t[j], t_sec=t_sec, camera=self._kf.camera, label=label)
                )
                refs.append(ERFrameRef(label=label, frame_index=i, t_sec=t_sec))
        else:
            wrist_ts = self._ep.timestamps_sec(self._kf.wrist_camera)
            if wrist_ts is None:
                raise RequestError("no_wrist_frames", self._ep.episode_id)
            wrist_axis = _check_axis(wrist_ts)
            wrist = nearest_indices(wrist_axis, taus)
            images_w = self._decode(self._kf.wrist_camera, wrist)
            for j, (i, w) in enumerate(zip(third, wrist, strict=True)):
                t3, tw = float(ts[i]), float(wrist_axis[w])
                lt, lw = f"F{j:02d}T", f"F{j:02d}W"
                frames.append(
                    ERFrame(image=images_t[j], t_sec=t3, camera=self._kf.camera, label=lt)
                )
                refs.append(ERFrameRef(label=lt, frame_index=i, t_sec=t3))
                frames.append(
                    ERFrame(image=images_w[j], t_sec=tw, camera=self._kf.wrist_camera, label=lw)
                )
                refs.append(ERFrameRef(label=lw, frame_index=w, t_sec=tw))
        self._temporal = (tuple(frames), tuple(refs), len(third))
        return self._temporal

    # --------------------------------------------------------------------------- one request
    def _wanted(self, prompt_id: str, tag: str) -> bool:
        return self._only is None or self._only(f"{prompt_id}/{tag}")

    def _make(
        self,
        prompt_id: str,
        tag: str,
        prompt: str,
        frames: tuple[ERFrame, ...],
        refs: tuple[ERFrameRef, ...],
        *,
        video: bytes | None = None,
        answer_labels: tuple[str, ...] = (),
        check_labels: bool = False,
    ) -> list[BenchRequest]:
        out: list[BenchRequest] = []
        for repeat in self._repeats:
            out.append(
                BenchRequest(
                    item_id=_item_id(prompt_id, tag, repeat),
                    prompt_id=prompt_id,
                    tag=tag,
                    repeat=repeat,
                    request=ERRequest(
                        prompt=prompt.strip(),
                        max_output_tokens=self._caps[prompt_id],
                        frames=frames,
                        video=video,
                        system_instruction=self._prompts.system_instruction,
                        thinking_level=self._opt.thinking_level,
                        tools=self._opt.tools,
                        repeat=repeat,
                    ),
                    schema=self._prompts.answer_schema(prompt_id),
                    frames=refs,
                    answer_labels=answer_labels,
                    check_labels=check_labels,
                )
            )
        return out

    def _text(self, prompt_id: str, **values: str) -> str:
        text = self._prompts.spec(prompt_id).template
        for key, value in values.items():
            text = text.replace("{" + key + "}", value)
        return text

    def _shape_word(self) -> str:
        return self._ep.target_shape.replace("_", " ").strip() or "object"

    def _task_sentence(self) -> str:
        return self._prompts.sentence(self._ep.task_type, self._ep.target_shape)

    # ------------------------------------------------------------------------------ build
    def build(self) -> list[BenchRequest]:
        """All requests of this episode that pass the filter, in the documented order."""
        out: list[BenchRequest] = []
        labels = self._prompts.spatial_labels
        k0, k1, _ = labels

        # 6. combined temporal request (first: a partial record holds what the audit shares)
        temporal_tag = self._prompts.spec("erb-temporal-v1").tag or "all"
        if self._wanted("erb-temporal-v1", temporal_tag):
            frames, refs, _ = self._temporal_frames()
            prompt = self._text("erb-temporal-v1", task_sentence=self._task_sentence())
            if len(self._opt.views) == 2:
                prompt = f"{prompt.rstrip()}\n{self._prompts.two_view_note.strip()}"
            answer_labels = tuple(dict.fromkeys(r.label[:3] for r in refs))
            out += self._make(
                "erb-temporal-v1",
                temporal_tag,
                prompt,
                frames,
                refs,
                answer_labels=answer_labels,
                check_labels=True,
            )

        # 1-3. point at the named shape, 4. point at everything, 5. boxes
        shape = self._shape_word()
        for tag in labels:
            if self._wanted("erb-point-named-v1", tag):
                frame, ref, _ = self._spatial_frame(tag)
                out += self._make(
                    "erb-point-named-v1",
                    tag,
                    self._text("erb-point-named-v1", shape=shape),
                    (frame,),
                    (ref,),
                )
        for pid in ("erb-point-all-v1", "erb-boxes-v1"):
            if self._wanted(pid, k1):
                frame, ref, _ = self._spatial_frame(k1)
                out += self._make(pid, k1, self._text(pid), (frame,), (ref,))

        # 7-9. progress at three cuts
        for c in range(1, self._kf.progress_cuts + 1):
            tag = f"c{c}"
            if self._wanted("erb-progress-v1", tag):
                frames, refs, n_steps = self._temporal_frames()
                per_step = len(self._opt.views)
                count = progress_cut_counts(n_steps, self._kf.progress_cuts)[c - 1] * per_step
                prompt = self._text("erb-progress-v1", task_sentence=self._task_sentence())
                if per_step == 2:
                    prompt = f"{prompt.rstrip()}\n{self._prompts.two_view_note.strip()}"
                out += self._make(
                    "erb-progress-v1",
                    tag,
                    prompt,
                    frames[:count],
                    refs[:count],
                    answer_labels=(),
                )

        # 10. documented-prompt MP4 mode
        mp4_tag = self._prompts.spec("erb-mp4-v1").tag or "all"
        if self._wanted("erb-mp4-v1", mp4_tag):
            video = self._ep.read_video(self._kf.camera)
            out += self._make(
                "erb-mp4-v1",
                mp4_tag,
                self._text("erb-mp4-v1", task_sentence=self._task_sentence()),
                (),
                (),
                video=video,
            )

        # 11. trajectory on K0, only for task types with a goal sentence
        goal = self._prompts.trajectory_goals.get(self._ep.task_type)
        if goal is not None and self._wanted("erb-traj-v1", k0):
            frame, ref, _ = self._spatial_frame(k0)
            out += self._make(
                "erb-traj-v1",
                k0,
                self._text("erb-traj-v1", shape=shape, goal=goal),
                (frame,),
                (ref,),
            )

        # 12. count on K0 when at least two objects are visible
        if self._wanted("erb-count-v1", k0):
            frame, ref, index = self._spatial_frame(k0)
            if self._ep.visible_object_count(index) >= 2:
                out += self._make("erb-count-v1", k0, self._text("erb-count-v1"), (frame,), (ref,))

        # 13. contact on K1 when a gripper-target contact projects into the image
        if self._wanted("erb-contact-v1", k1):
            frame, ref, index = self._spatial_frame(k1)
            if self._ep.contact_in_image(index):
                out += self._make(
                    "erb-contact-v1", k1, self._text("erb-contact-v1"), (frame,), (ref,)
                )
        return out


# ============================================================================== counterfactuals
@dataclass(frozen=True, slots=True)
class T0Frame:
    """The t = 0 frame of an episode (stored frame 0 or a keyframe render of step 0)."""

    image: U8
    t_sec: float
    frame_index: int


@dataclass(frozen=True, slots=True)
class FamilyRow:
    """One catalog episode that belongs to a variation family (``controller_params``)."""

    episode_id: str
    family_id: str
    axis: str
    member: int
    task_success: bool
    task_type: str
    target_shape: str
    axis_value: float | str


@dataclass(frozen=True, slots=True)
class FamilyMember:
    episode_id: str
    member: int
    task_success: bool
    axis_value: float | str
    target_shape: str


@dataclass(frozen=True, slots=True)
class Family:
    family_id: str
    axis: str
    task_type: str
    members: tuple[FamilyMember, ...]


def families_from_rows(rows: Sequence[FamilyRow]) -> tuple[Family, ...]:
    """Group rows by family id (members sorted by member index; families sorted by id).

    A family whose rows disagree on the axis or the task type is a data error (``RequestError``).
    """
    grouped: dict[str, list[FamilyRow]] = {}
    for row in rows:
        grouped.setdefault(row.family_id, []).append(row)
    families: list[Family] = []
    for fid in sorted(grouped):
        group = grouped[fid]
        if len({r.axis for r in group}) != 1 or len({r.task_type for r in group}) != 1:
            raise RequestError("inconsistent_family", fid)
        members = tuple(
            FamilyMember(r.episode_id, r.member, r.task_success, r.axis_value, r.target_shape)
            for r in sorted(group, key=lambda r: (r.member, r.episode_id))
        )
        families.append(Family(fid, group[0].axis, group[0].task_type, members))
    return tuple(families)


@dataclass(frozen=True, slots=True)
class CounterfactualPair:
    """One counterfactual item: attempts A and B, which one fails, the axis and the prior.

    ``host_episode_id`` (the lower episode id of the two members) is the episode whose lake record
    holds the item.
    """

    family_id: str
    axis: str
    task_type: str
    a: FamilyMember
    b: FamilyMember
    failing_choice: Literal["A", "B"]
    prior_choice: Literal["A", "B"] | None

    @property
    def host_episode_id(self) -> str:
        return min(self.a.episode_id, self.b.episode_id)

    @property
    def tag(self) -> str:
        return self.family_id


def _widest_pair(family: Family) -> tuple[FamilyMember, FamilyMember] | None:
    """(successful member, failing member) with the widest member gap; ties: lowest indices."""
    ok = [m for m in family.members if m.task_success]
    bad = [m for m in family.members if not m.task_success]
    if not ok or not bad:
        return None
    best = min(
        ((s, f) for s in ok for f in bad),
        key=lambda p: (
            -abs(p[0].member - p[1].member),
            min(p[0].member, p[1].member),
            max(p[0].member, p[1].member),
        ),
    )
    return best


def _prior_letter(rule: str | None, a: FamilyMember, b: FamilyMember) -> Literal["A", "B"] | None:
    if rule is None or isinstance(a.axis_value, str) or isinstance(b.axis_value, str):
        return None
    if a.axis_value == b.axis_value:
        return None
    a_lower = a.axis_value < b.axis_value
    if rule == "lower_value_fails":
        return "A" if a_lower else "B"
    if rule == "higher_value_fails":
        return "B" if a_lower else "A"
    raise ValueError(f"unknown prior rule {rule!r}")


def choose_counterfactual_pairs(
    families: Sequence[Family],
    *,
    axes: Sequence[str],
    max_pairs_per_axis: int,
    prior: Mapping[str, str],
    rng: np.random.Generator,
) -> tuple[CounterfactualPair, ...]:
    """One pair per qualifying family, at most ``max_pairs_per_axis`` per axis (ADR D-1).

    A family qualifies when it holds a successful and a failing member (twins, axis
    ``robot_model``, are not in ``axes``). Per axis in ``axes`` order the qualifying families are
    sorted by id and, above the cap, a seeded permutation keeps ``max_pairs_per_axis`` of them; the
    position of the failing attempt (A or B) is one seeded draw per kept pair. The draws depend only
    on the family set and ``axes``, never on input order. The result is sorted by (axis order,
    family id).
    """
    pairs: list[CounterfactualPair] = []
    for axis in axes:
        qualifying: list[tuple[Family, FamilyMember, FamilyMember]] = []
        for family in sorted((f for f in families if f.axis == axis), key=lambda f: f.family_id):
            widest = _widest_pair(family)
            if widest is not None:
                qualifying.append((family, widest[0], widest[1]))
        if len(qualifying) > max_pairs_per_axis:
            keep = sorted(int(i) for i in rng.permutation(len(qualifying))[:max_pairs_per_axis])
            qualifying = [qualifying[i] for i in keep]
        for family, success, failure in qualifying:
            failing_first = bool(rng.random() < 0.5)  # True: the failing attempt is shown as A
            a, b = (failure, success) if failing_first else (success, failure)
            pairs.append(
                CounterfactualPair(
                    family_id=family.family_id,
                    axis=axis,
                    task_type=family.task_type,
                    a=a,
                    b=b,
                    failing_choice="A" if failing_first else "B",
                    prior_choice=_prior_letter(prior.get(axis), a, b),
                )
            )
    return tuple(pairs)


def _axis_text(prompts: PromptSet, axis: str, value: float | str) -> str:
    phrase = prompts.axis_phrases.get(axis, axis + " {value}")
    rendered = f"{value:g}" if isinstance(value, float) else str(value)
    return phrase.replace("{value}", rendered).replace("_", " ")


def build_counterfactual_request(
    pair: CounterfactualPair,
    frame_a: T0Frame,
    frame_b: T0Frame,
    prompts: PromptSet,
    options: RequestOptions,
    keyframes: KeyframeConfig,
    *,
    repeat: int = 1,
) -> BenchRequest:
    """The ``erb-cf-v1`` request of a pair: two labelled t = 0 frames, the two axis values."""
    prompt_id = "erb-cf-v1"
    shape = "object" if pair.axis == "target_object" else pair.a.target_shape
    sentence = prompts.sentence(pair.task_type, shape)
    text = (
        prompts.spec(prompt_id)
        .template.replace("{a_text}", _axis_text(prompts, pair.axis, pair.a.axis_value))
        .replace("{b_text}", _axis_text(prompts, pair.axis, pair.b.axis_value))
        .replace("{task_sentence}", sentence)
    )
    frames = (
        ERFrame(image=frame_a.image, t_sec=frame_a.t_sec, camera=keyframes.camera, label="A"),
        ERFrame(image=frame_b.image, t_sec=frame_b.t_sec, camera=keyframes.camera, label="B"),
    )
    refs = (
        ERFrameRef(label="A", frame_index=frame_a.frame_index, t_sec=frame_a.t_sec),
        ERFrameRef(label="B", frame_index=frame_b.frame_index, t_sec=frame_b.t_sec),
    )
    cap = prompts.caps(options.cap_set)[prompt_id]
    return BenchRequest(
        item_id=_item_id(prompt_id, pair.tag, repeat),
        prompt_id=prompt_id,
        tag=pair.tag,
        repeat=repeat,
        request=ERRequest(
            prompt=text.strip(),
            max_output_tokens=cap,
            frames=frames,
            system_instruction=prompts.system_instruction,
            thinking_level=options.thinking_level,
            tools=options.tools,
            repeat=repeat,
        ),
        schema=prompts.answer_schema(prompt_id),
        frames=refs,
    )
