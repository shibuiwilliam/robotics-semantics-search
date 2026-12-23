"""Deterministic, network-free ER mock (ADR-0023; CLAUDE.md 2.2; invariants 9, 11, 13).

The ``mock`` tier of the ER tasks (``er_bench``, ``er_judge``, ``er_annotate``, ``media_query``,
``er_agent``, ``er_baseline``). Nothing here opens a socket, reads a file, imports a model library
or reports usage (a mock is free: ``usage`` is always ``None``).

Four behaviours, all deterministic per ``(request, seed)``:

* **Without an oracle** the mock answers every model of ``schemas.er.ER_ANSWER_MODELS`` with
  schema-valid, hash-seeded values: coordinates in ``0..1000``, ordered box corners, enum members,
  and frame labels taken ONLY from the labels of the request's :class:`ERFrame` objects (a label
  such as ``F07T`` of a two-view request answers as ``F07``; a request without ``F<nn>`` frames
  answers ``null``). The seed is ``sha256(request) + seed``; the same request therefore gets the
  same answer in every process, in any call order, and a repeat run (``ERRequest.repeat``) is an
  independent draw.
* **With an oracle** (``oracle(request, schema) -> BaseModel``, injected by the bench runner or a
  test; this L2 module never imports the L3 ground truth) the mock returns the oracle answer
  re-validated against the requested schema.
* **The agent mock** (:class:`MockERAgent`, task ``er_agent``): a deterministic scripted policy that
  implements ``ERAgentReasoner.agent_turn`` (module section "agent turns" below).
* **With a** :class:`NoiseSpec` the answer (oracle or generated) is perturbed by an explicit
  ``np.random.Generator`` seeded from the request hash plus ``NoiseSpec.seed`` (invariant 9), so
  the bench scorer can be validated against analytically expected metrics: zero noise scores
  perfectly, injected noise reproduces the spec rates within binomial tolerance. Perturbed answers
  are always schema-valid (clamped, re-ordered, re-validated); a failing call raises
  :class:`StructuredOutputError`, the failed-item path of the real providers.

The mock makes exactly one attempt per call; ``max_retries`` only sets the ``attempts`` reported by
an injected failure. ``call_count``, ``failed_count`` and ``calls_by_schema`` record the traffic
(thread safe).
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from robosearch.providers._agent_checks import PROVIDER_ERROR_PREFIX, agent_invalid_reason
from robosearch.providers.base import (
    CaptionRequest,
    CaptionResult,
    ClosableProviderMixin,
    ERAgentMessage,
    ERAgentRequest,
    ERAgentTurn,
    ERFrame,
    ERRequest,
    ERToolCall,
    JudgeRequest,
    JudgeVerdict,
    ProviderInfo,
    StructuredOutputError,
    StructuredResult,
)
from robosearch.schemas.er import (
    AGENT_SEARCH_TOOL_NAMES,
    ER_CAPTION_MAX_CHARS,
    ER_COORD_MAX,
    ER_MAX_BOXES,
    ER_MAX_COUNT,
    ER_MAX_POINTS,
    MAX_RATIONALE_WORDS,
    MEDIA_ENVIRONMENT_PARTS,
    MEDIA_FAILURE_KINDS,
    MEDIA_MATERIALS,
    MEDIA_MAX_OBJECTS,
    MEDIA_OUTCOMES,
    MEDIA_ROBOT_MODELS,
    MEDIA_SHAPES,
    MEDIA_TASK_TYPES,
    MEDIA_VISIBLE_EVENTS,
    ERBoxList,
    ERCaptionAnswer,
    ERCount,
    ERCounterfactualAnswer,
    ERErrorClass,
    ERJudgeAnswer,
    ERMoment,
    EROutcome,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERTemporalAnswer,
    ERTrajectory,
    MediaQueryParse,
)
from robosearch.schemas.errors import ProviderError
from robosearch.settings import Tier

__all__ = [
    "ERMockOracle",
    "MockERAgent",
    "MockERCaptioner",
    "MockERJudge",
    "MockEmbodiedReasoner",
    "NoiseSpec",
    "agent_response_text",
    "provider_error_class_extra",
]


def provider_error_class_extra(extra: Mapping[str, object]) -> str:
    """The ``provider_error_class`` entry of a mock ``er_agent`` row's ``extra`` (default
    ``"incomplete"``): a string (validated against ``ERErrorClass`` by :class:`MockERAgent`)."""
    value = extra.get("provider_error_class", "incomplete")
    if not isinstance(value, str):
        raise ValueError(f"extra.provider_error_class must be a string, got {value!r}")
    return value


ERMockOracle = Callable[[ERRequest, type[BaseModel]], BaseModel]
"""``oracle(request, schema) -> answer``: answers from ground truth; injected, never imported."""

_MOCK: Final = "mock"
_GENERATE_STREAM: Final = 1
_NOISE_STREAM: Final = 2
_JUDGE_MAX_OUTPUT_TOKENS: Final = 1024

_OBJECT_WORDS: Final[tuple[str, ...]] = (
    "box",
    "cylinder",
    "sphere",
    "capsule",
    "bin",
    "shelf",
    "obstacle",
    "gripper",
)
_ACTION_WORDS: Final[tuple[str, ...]] = ("move", "grasp", "lift", "carry", "place", "release")
_RATIONALE_WORDS: Final[tuple[str, ...]] = (
    "grasp",
    "visible",
    "object",
    "lifted",
    "placed",
    "slips",
    "matches",
    "requirement",
    "shelf",
    "contact",
)
_CAPTION_SUBJECTS: Final[tuple[str, ...]] = (
    "The robot arm",
    "The gripper",
    "The manipulator",
    "The end effector",
)
_CAPTION_VERBS: Final[tuple[str, ...]] = (
    "approaches",
    "grasps",
    "lifts",
    "carries",
    "places",
    "releases",
    "pushes",
)
_CAPTION_TAILS: Final[tuple[str, ...]] = (
    "and the task completes",
    "and the object slips",
    "and contact is made",
    "and the motion is steady",
    "before the object drops",
    "without any collision",
)
_ANSWER_LABEL: Final = re.compile(r"^(F[0-9]{2})[A-Z]?$")

type _Data = dict[str, Any]


# ----------------------------------------------------------------------------- noise
class NoiseSpec(BaseModel):
    """Seeded perturbation applied to a mock answer (all rates are per item, independent).

    Coordinates are in the ER ``0..1000`` grid (one unit is ``W / 1000`` px). ``point_jitter_units``
    and ``box_jitter_units`` add an integer uniform in ``[-j, +j]`` to every coordinate (points and
    trajectory waypoints; every box edge), clamped to the grid; box corners are re-ordered after
    jitter. ``drop_prob`` removes each list item (point, box, waypoint, object, visible event,
    environment part, count label) independently, and lowers an ``ERCount.count`` by a
    ``Binomial(count, drop_prob)`` draw. ``flip_prob`` replaces an enum or integer choice (outcome,
    progress bucket, counterfactual choice, judge grade, media enums) by a uniformly drawn OTHER
    member. ``label_confusion_prob`` replaces an object label by a uniformly drawn entry of
    ``confusion_labels`` that differs from it (default: one label that belongs to no known family).
    ``time_jitter_frames`` shifts a frame label by a uniform integer in ``[-j, +j]`` positions of
    the request's answer labels (clamped to the first and last label; a label that the request does
    not carry is left alone) and an ``ERMoment`` by the same number of ``frame_interval_sec``
    (clamped at 0). ``fail_prob`` is the chance that a call fails with
    :class:`StructuredOutputError` after all retries.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    point_jitter_units: int = Field(default=0, ge=0, le=1000)
    box_jitter_units: int = Field(default=0, ge=0, le=1000)
    drop_prob: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    flip_prob: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    label_confusion_prob: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    time_jitter_frames: int = Field(default=0, ge=0, le=1000)
    fail_prob: FiniteFloat = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = Field(default=0, ge=0)
    confusion_labels: tuple[str, ...] = Field(default=("unrelated item",), min_length=1)
    frame_interval_sec: FiniteFloat = Field(default=0.5, gt=0.0)

    def model_post_init(self, context: object, /) -> None:
        del context
        if any(not label.strip() for label in self.confusion_labels):
            raise ValueError("confusion_labels must be non-empty strings")

    @property
    def is_off(self) -> bool:
        """True when no perturbation is configured (``seed`` and the vocabularies are inert)."""
        return (
            self.point_jitter_units == 0
            and self.box_jitter_units == 0
            and self.drop_prob == 0.0
            and self.flip_prob == 0.0
            and self.label_confusion_prob == 0.0
            and self.time_jitter_frames == 0
            and self.fail_prob == 0.0
        )


# ----------------------------------------------------------------------------- hashing / helpers
def _put(digest: Any, tag: bytes, data: bytes) -> None:
    digest.update(tag)
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)


def _request_digest(request: ERRequest, schema: type[BaseModel]) -> bytes:
    """sha256 of everything that makes a request distinct (media by decoded-pixel hash)."""
    digest = hashlib.sha256()
    _put(digest, b"schema", schema.__name__.encode())
    _put(digest, b"prompt", request.prompt.encode())
    _put(digest, b"system", (request.system_instruction or "").encode())
    _put(digest, b"cap", str(request.max_output_tokens).encode())
    _put(digest, b"think", request.thinking_level.encode())
    _put(digest, b"tools", "\x00".join(request.tools).encode())
    _put(digest, b"repeat", str(request.repeat).encode())
    for frame in request.frames:
        _put(digest, b"frame", f"{frame.text}|{frame.camera}|{frame.image_sha256}".encode())
    if request.video is not None:
        _put(digest, b"video", hashlib.sha256(request.video).digest())
    return digest.digest()


def _rng(digest: bytes, seed: int, stream: int) -> np.random.Generator:
    words = [int.from_bytes(digest[i : i + 8], "big") for i in (0, 8, 16, 24)]
    return np.random.default_rng(np.random.SeedSequence([*words, seed], spawn_key=(stream,)))


def _answer_labels(request: ERRequest) -> tuple[str, ...]:
    """Frame labels an answer may use: ``F<nn>`` of the request (``F07T`` answers as ``F07``)."""
    found: dict[str, None] = {}
    for frame in request.frames:
        match = _ANSWER_LABEL.match(frame.label)
        if match is not None:
            found[match.group(1)] = None
    return tuple(found)


def _pick[T](rng: np.random.Generator, options: Sequence[T]) -> T:
    return options[int(rng.integers(len(options)))]


def _others[T](options: Sequence[T], current: T) -> list[T]:
    return [o for o in options if o != current]


def _maybe_label(
    rng: np.random.Generator, labels: Sequence[str], p_null: float = 0.2
) -> str | None:
    if not labels or rng.random() < p_null:
        return None
    return _pick(rng, labels)


# ----------------------------------------------------------------------------- generation
def _gen_points(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    n = int(rng.integers(0, min(ER_MAX_POINTS, 4) + 1))
    return {
        "items": [
            {
                "y": int(rng.integers(0, ER_COORD_MAX + 1)),
                "x": int(rng.integers(0, ER_COORD_MAX + 1)),
                "label": _pick(rng, _OBJECT_WORDS),
            }
            for _ in range(n)
        ]
    }


def _gen_boxes(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    items: list[_Data] = []
    for _i in range(int(rng.integers(0, min(ER_MAX_BOXES, 4) + 1))):
        ya, yb = sorted(int(v) for v in rng.integers(0, ER_COORD_MAX + 1, size=2))
        xa, xb = sorted(int(v) for v in rng.integers(0, ER_COORD_MAX + 1, size=2))
        items.append({"y": ya, "x": xa, "y2": yb, "x2": xb, "label": _pick(rng, _OBJECT_WORDS)})
    return {"items": items}


def _gen_trajectory(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    n = int(rng.integers(2, 7))
    return {
        "steps": [
            {
                "step": k,
                "y": int(rng.integers(0, ER_COORD_MAX + 1)),
                "x": int(rng.integers(0, ER_COORD_MAX + 1)),
                "action": _pick(rng, _ACTION_WORDS),
            }
            for k in range(n)
        ]
    }


def _gen_count(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    count = int(rng.integers(0, 10))
    n_labels = int(rng.integers(0, min(count, 3) + 1))
    return {"count": min(count, ER_MAX_COUNT), "labels": [_pick(rng, _OBJECT_WORDS)] * n_labels}


def _gen_moment(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    if rng.random() < 0.25:
        return {"completion_time_seconds": None}
    return {"completion_time_seconds": round(float(rng.uniform(0.0, 15.0)), 3)}


def _gen_temporal(rng: np.random.Generator, labels: Sequence[str]) -> _Data:
    outcome = _pick(rng, [o.value for o in EROutcome])
    completion = _maybe_label(rng, labels) if outcome == EROutcome.success.value else None
    failure = (
        _maybe_label(rng, labels)
        if outcome not in (EROutcome.success.value, EROutcome.unclear.value)
        else None
    )
    return {"completion_frame": completion, "failure_frame": failure, "outcome": outcome}


def _gen_progress(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    return {"progress": _pick(rng, [p.value for p in ERProgress])}


def _gen_counterfactual(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    return {"choice": _pick(rng, ("A", "B"))}


def _gen_judge(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    n_words = int(rng.integers(3, MAX_RATIONALE_WORDS + 1))
    words = [_pick(rng, _RATIONALE_WORDS) for _ in range(n_words)]
    return {"grade": int(rng.integers(0, 5)), "rationale": " ".join(words)}


def _gen_media(rng: np.random.Generator, labels: Sequence[str]) -> _Data:
    outcome = _pick(rng, MEDIA_OUTCOMES)
    if outcome == "failure":
        failure_kind = _pick(rng, [k for k in MEDIA_FAILURE_KINDS if k not in ("none", "unknown")])
    elif outcome == "success":
        failure_kind = "none"
    else:
        failure_kind = "unknown"
    n_events = int(rng.integers(0, 4))
    events = sorted(
        (_pick(rng, MEDIA_VISIBLE_EVENTS) for _ in range(n_events)),
        key=MEDIA_VISIBLE_EVENTS.index,
    )
    return {
        "robot_model": _pick(rng, (None, *MEDIA_ROBOT_MODELS)),
        "task_type": _pick(rng, (None, *MEDIA_TASK_TYPES)),
        "objects": [
            {"shape": _pick(rng, MEDIA_SHAPES), "material": _pick(rng, (None, *MEDIA_MATERIALS))}
            for _ in range(int(rng.integers(0, min(MEDIA_MAX_OBJECTS, 3) + 1)))
        ],
        "environment_parts": list(
            dict.fromkeys(
                _pick(rng, MEDIA_ENVIRONMENT_PARTS) for _ in range(int(rng.integers(0, 3)))
            )
        ),
        "outcome": outcome,
        "failure_kind": failure_kind,
        "visible_events": events,
        "failure_frame": _maybe_label(rng, labels) if outcome == "failure" else None,
        "confidence": round(float(rng.random()), 2),
    }


def _gen_caption(rng: np.random.Generator, _: Sequence[str]) -> _Data:
    """One to three short sentences (each at most about 90 characters, so well within 400)."""
    sentences = [
        f"{_pick(rng, _CAPTION_SUBJECTS)} {_pick(rng, _CAPTION_VERBS)} the "
        f"{_pick(rng, _OBJECT_WORDS)} {_pick(rng, _CAPTION_TAILS)}."
        for _ in range(int(rng.integers(1, 4)))
    ]
    return {"caption": " ".join(sentences)[:ER_CAPTION_MAX_CHARS]}


type _Generator = Callable[[np.random.Generator, Sequence[str]], _Data]

_GENERATORS: Final[tuple[tuple[type[BaseModel], str, _Generator], ...]] = (
    (ERPointList, "points", _gen_points),
    (ERBoxList, "boxes", _gen_boxes),
    (ERTrajectory, "trajectory", _gen_trajectory),
    (ERCount, "count", _gen_count),
    (ERMoment, "moment", _gen_moment),
    (ERTemporalAnswer, "temporal", _gen_temporal),
    (ERProgressAnswer, "progress", _gen_progress),
    (ERCounterfactualAnswer, "counterfactual", _gen_counterfactual),
    (ERJudgeAnswer, "judge", _gen_judge),
    (MediaQueryParse, "media", _gen_media),
    (ERCaptionAnswer, "caption", _gen_caption),
)


def _kind_of(schema: type[BaseModel]) -> tuple[str, _Generator] | None:
    for model, kind, generator in _GENERATORS:
        if issubclass(schema, model):
            return kind, generator
    return None


# ----------------------------------------------------------------------------- perturbation
class _Noiser:
    """Applies a :class:`NoiseSpec` to the JSON form of one answer with one generator."""

    def __init__(self, spec: NoiseSpec, rng: np.random.Generator, labels: Sequence[str]) -> None:
        self.spec = spec
        self.rng = rng
        self.labels = tuple(labels)

    def _hit(self, p: float) -> bool:
        return p > 0.0 and bool(self.rng.random() < p)

    def _jitter(self, value: int, units: int) -> int:
        if units == 0:
            return value
        shifted = value + int(self.rng.integers(-units, units + 1))
        return min(max(shifted, 0), ER_COORD_MAX)

    def _confuse(self, label: str) -> str:
        if not self._hit(self.spec.label_confusion_prob):
            return label
        options = _others(self.spec.confusion_labels, label)
        return _pick(self.rng, options) if options else label

    def _flip[T](self, value: T, members: Sequence[T]) -> T:
        if not self._hit(self.spec.flip_prob):
            return value
        options = _others(members, value)
        return _pick(self.rng, options) if options else value

    def _keep(self) -> bool:
        return not self._hit(self.spec.drop_prob)

    def _shift_frame(self, label: str | None) -> str | None:
        j = self.spec.time_jitter_frames
        if label is None or j == 0 or label not in self.labels:
            return label
        index = self.labels.index(label) + int(self.rng.integers(-j, j + 1))
        return self.labels[min(max(index, 0), len(self.labels) - 1)]

    # -- per kind
    def points(self, data: _Data) -> _Data:
        kept: list[_Data] = []
        for item in cast("list[_Data]", data["items"]):
            if not self._keep():
                continue
            j = self.spec.point_jitter_units
            kept.append(
                {
                    **item,
                    "y": self._jitter(int(item["y"]), j),
                    "x": self._jitter(int(item["x"]), j),
                    "label": self._confuse(str(item["label"])),
                }
            )
        return {"items": kept}

    def boxes(self, data: _Data) -> _Data:
        kept: list[_Data] = []
        j = self.spec.box_jitter_units
        for item in cast("list[_Data]", data["items"]):
            if not self._keep():
                continue
            y, y2 = sorted((self._jitter(int(item["y"]), j), self._jitter(int(item["y2"]), j)))
            x, x2 = sorted((self._jitter(int(item["x"]), j), self._jitter(int(item["x2"]), j)))
            kept.append(
                {"y": y, "x": x, "y2": y2, "x2": x2, "label": self._confuse(str(item["label"]))}
            )
        return {"items": kept}

    def trajectory(self, data: _Data) -> _Data:
        kept: list[_Data] = []
        j = self.spec.point_jitter_units
        for item in cast("list[_Data]", data["steps"]):
            if not self._keep():
                continue
            kept.append(
                {
                    "step": len(kept),
                    "y": self._jitter(int(item["y"]), j),
                    "x": self._jitter(int(item["x"]), j),
                    "action": item["action"],
                }
            )
        return {"steps": kept}

    def count(self, data: _Data) -> _Data:
        count = int(data["count"])
        if self.spec.drop_prob > 0.0 and count > 0:
            count -= int(self.rng.binomial(count, self.spec.drop_prob))
        labels = [self._confuse(str(label)) for label in data["labels"] if self._keep()]
        return {"count": count, "labels": labels[:count]}

    def moment(self, data: _Data) -> _Data:
        value = data["completion_time_seconds"]
        j = self.spec.time_jitter_frames
        if value is None or j == 0:
            return dict(data)
        shift = int(self.rng.integers(-j, j + 1)) * self.spec.frame_interval_sec
        return {"completion_time_seconds": round(max(0.0, float(value) + shift), 6)}

    def temporal(self, data: _Data) -> _Data:
        completion = self._shift_frame(data["completion_frame"])
        failure = self._shift_frame(data["failure_frame"])
        outcome = self._flip(str(data["outcome"]), [o.value for o in EROutcome])
        return {"completion_frame": completion, "failure_frame": failure, "outcome": outcome}

    def progress(self, data: _Data) -> _Data:
        return {"progress": self._flip(str(data["progress"]), [p.value for p in ERProgress])}

    def counterfactual(self, data: _Data) -> _Data:
        return {"choice": self._flip(str(data["choice"]), ("A", "B"))}

    def judge(self, data: _Data) -> _Data:
        return {"grade": self._flip(int(data["grade"]), range(5)), "rationale": data["rationale"]}

    def media(self, data: _Data) -> _Data:
        out = dict(data)
        for key, vocabulary in (
            ("robot_model", MEDIA_ROBOT_MODELS),
            ("task_type", MEDIA_TASK_TYPES),
            ("outcome", MEDIA_OUTCOMES),
            ("failure_kind", MEDIA_FAILURE_KINDS),
        ):
            if out[key] is not None:
                out[key] = self._flip(str(out[key]), vocabulary)
        for key in ("objects", "environment_parts", "visible_events"):
            out[key] = [item for item in cast("list[object]", out[key]) if self._keep()]
        out["failure_frame"] = self._shift_frame(out["failure_frame"])
        return out

    def caption(self, data: _Data) -> _Data:
        """``drop_prob`` removes sentences (the first one is kept: a caption is never blank) and
        ``label_confusion_prob`` replaces the object word of a sentence."""
        sentences = [part for part in str(data["caption"]).split(". ") if part]
        kept: list[str] = []
        for index, sentence in enumerate(sentences):
            if index > 0 and not self._keep():
                continue
            for word in _OBJECT_WORDS:
                token = f" the {word} "
                if token in sentence and self._hit(self.spec.label_confusion_prob):
                    options = _others(self.spec.confusion_labels, word)
                    if options:
                        sentence = sentence.replace(token, f" the {_pick(self.rng, options)} ", 1)
                    break
            kept.append(sentence.rstrip("."))
        return {"caption": (". ".join(kept) + ".")[:ER_CAPTION_MAX_CHARS]}


def _perturb(kind: str, data: _Data, noiser: _Noiser) -> _Data:
    handler: Callable[[_Data], _Data] = getattr(noiser, kind)
    return handler(data)


# ----------------------------------------------------------------------------- the reasoner
class MockEmbodiedReasoner(ClosableProviderMixin):
    """Mock :class:`EmbodiedReasoner` (module docstring): valid hash-seeded answers, an optional
    injected ``oracle`` and an optional seeded :class:`NoiseSpec`.

    ``seed`` (>= 0) seeds the oracle-free answers; ``noise.seed`` seeds the perturbation, so the
    same oracle can be measured under several noise draws. Deterministic per request in any call
    order and thread-safe (the only mutable state is the traffic counters, behind a lock).
    """

    def __init__(
        self,
        oracle: ERMockOracle | None = None,
        *,
        noise: NoiseSpec | None = None,
        seed: int = 0,
        task: str = "er_bench",
    ) -> None:
        if isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be an int >= 0, got {seed!r}")
        self._oracle = oracle
        self._noise = noise if noise is not None else NoiseSpec()
        self._seed = seed
        self._info = ProviderInfo(
            provider=_MOCK, model=_MOCK, revision=_MOCK, tier=Tier.MOCK, task=task
        )
        self._lock = threading.Lock()
        self._calls = 0
        self._failed = 0
        self._by_schema: dict[str, int] = {}

    @property
    def info(self) -> ProviderInfo:
        return self._info

    @property
    def call_count(self) -> int:
        """Number of ``reason_json`` calls (failed ones included)."""
        with self._lock:
            return self._calls

    @property
    def failed_count(self) -> int:
        """Number of calls that raised an injected :class:`StructuredOutputError`."""
        with self._lock:
            return self._failed

    @property
    def calls_by_schema(self) -> dict[str, int]:
        """Calls per answer-model class name (a copy)."""
        with self._lock:
            return dict(self._by_schema)

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del timeout_sec
        with self._lock:
            self._calls += 1
            self._by_schema[schema.__name__] = self._by_schema.get(schema.__name__, 0) + 1
        digest = _request_digest(request, schema)
        noise = self._noise
        noise_rng = _rng(digest, noise.seed, _NOISE_STREAM)
        if noise.fail_prob > 0.0 and noise_rng.random() < noise.fail_prob:
            with self._lock:
                self._failed += 1
            raise StructuredOutputError(
                f"MockEmbodiedReasoner injected a failure for {schema.__name__}",
                attempts=max(0, max_retries) + 1,
                validation_errors=["mock noise: injected invalid output"],
            )
        labels = _answer_labels(request)
        kind = _kind_of(schema)
        if self._oracle is not None:
            produced = self._oracle(request, schema)
            data = produced.model_dump(mode="json")
        elif kind is not None:
            data = kind[1](_rng(digest, self._seed, _GENERATE_STREAM), labels)
        else:
            return self._default(schema)
        if kind is not None and not noise.is_off:
            data = _perturb(kind[0], data, _Noiser(noise, noise_rng, labels))
        try:
            return StructuredResult(value=schema.model_validate(data), usage=None)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"MockEmbodiedReasoner answer does not validate against {schema.__name__}",
                attempts=1,
                last_raw_output=repr(data),
                validation_errors=[str(e["msg"]) for e in exc.errors()],
            ) from exc

    @staticmethod
    def _default[T: BaseModel](schema: type[T]) -> StructuredResult[T]:
        try:
            return StructuredResult(value=schema(), usage=None)
        except ValidationError as exc:
            raise StructuredOutputError(
                f"MockEmbodiedReasoner has no generator for {schema.__name__} and it has "
                "required fields; pass an oracle",
                attempts=1,
                validation_errors=[str(e["msg"]) for e in exc.errors()],
            ) from exc


# ----------------------------------------------------------------------------- role adapters
class MockERJudge(MockEmbodiedReasoner):
    """The ``er_judge`` mock: an :class:`EmbodiedReasoner` that is also a :class:`Judge`.

    ``judge`` turns a :class:`JudgeRequest` into an :class:`ERRequest` (frames labelled ``F00`` ..
    in order, the query and candidate caption appended to the prompt so the answer depends on
    them), asks for an :class:`ERJudgeAnswer` through :meth:`reason_json` (so an oracle and noise
    apply) and maps it to a :class:`JudgeVerdict` (``usage=None``). The rationale is at most
    ``MAX_RATIONALE_WORDS`` words.
    """

    def __init__(
        self,
        oracle: ERMockOracle | None = None,
        *,
        noise: NoiseSpec | None = None,
        seed: int = 0,
        task: str = "er_judge",
    ) -> None:
        super().__init__(oracle, noise=noise, seed=seed, task=task)

    def judge(self, request: JudgeRequest, *, timeout_sec: float | None = None) -> JudgeVerdict:
        data = f"Query: {request.query}\nCandidate: {request.candidate_caption}"
        prompt = data if request.prompt is None else f"{request.prompt}\n\n{data}"
        frames = tuple(
            ERFrame(image=image, t_sec=float(i), camera="third_person_cam", label=f"F{i:02d}")
            for i, image in enumerate(request.frames)
        )
        er_request = ERRequest(
            prompt=prompt, frames=frames, max_output_tokens=_JUDGE_MAX_OUTPUT_TOKENS
        )
        answer = self.reason_json(er_request, ERJudgeAnswer, timeout_sec=timeout_sec).value
        return JudgeVerdict(grade=answer.grade, rationale=answer.rationale, usage=None)


class MockERCaptioner(MockEmbodiedReasoner):
    """The ``er_annotate`` mock: an :class:`EmbodiedReasoner` that is also a :class:`Captioner`.

    ``caption`` is a deterministic template that restates every :class:`PhysicsFacts` field (English
    ``en`` or Japanese ``ja``; any other language raises ``ValueError``); ``usage`` is ``None``.
    """

    def __init__(
        self,
        oracle: ERMockOracle | None = None,
        *,
        noise: NoiseSpec | None = None,
        seed: int = 0,
        task: str = "er_annotate",
    ) -> None:
        super().__init__(oracle, noise=noise, seed=seed, task=task)

    def caption(
        self, request: CaptionRequest, *, timeout_sec: float | None = None
    ) -> CaptionResult:
        del timeout_sec
        facts = request.facts
        lang = request.language.lower()
        events = " ".join(t.replace("_", " ").lower() for t in facts.event_sequence_tokens.split())
        if lang.startswith("en"):
            entities = ", ".join(facts.mjcf_entities) or "no listed objects"
            outcome = "succeeded" if facts.task_success else "failed"
            text = (
                f"ER mock caption: {facts.robot_model} with {entities}; "
                f"events: {events or 'none'}; peak contact force "
                f"{facts.peak_contact_force_n:.1f} N; the task {outcome} "
                f"({len(request.frames)} keyframes)."
            )
            language = "en"
        elif lang.startswith("ja"):
            entities = "\u3001".join(facts.mjcf_entities) or "\u5bfe\u8c61\u7269\u306a\u3057"
            outcome = "\u6210\u529f" if facts.task_success else "\u5931\u6557"
            text = (
                f"ER\u30e2\u30c3\u30af\u30ad\u30e3\u30d7\u30b7\u30e7\u30f3: "
                f"{facts.robot_model}\u3001{entities}\u3001"
                f"\u30a4\u30d9\u30f3\u30c8 {events or '\u306a\u3057'}\u3001"
                f"\u6700\u5927\u63a5\u89e6\u529b {facts.peak_contact_force_n:.1f} N\u3001"
                f"\u30bf\u30b9\u30af{outcome}\uff08{len(request.frames)}\u679a\uff09\u3002"
            )
            language = "ja"
        else:
            raise ValueError(f"MockERCaptioner supports 'en' and 'ja', got {request.language!r}")
        return CaptionResult(text=text, language=language, model=self.info, usage=None)


# ----------------------------------------------------------------------------- agent turns
def agent_response_text(text: str, calls: Sequence[ERToolCall]) -> str:
    """The deterministic text whose sha256 a trace keeps as ``response_sha256``: the text parts,
    then one ``[call <name>] <canonical arguments JSON>`` line per call (call ids are not part of
    it). Shared by the mock and the Gemini adapter so both produce identical bytes."""
    lines = [text] if text else []
    lines.extend(f"[call {call.name}] {call.arguments_json}" for call in calls)
    return "\n".join(lines)


_RESULT_RUN_ATTEMPT: Final = "run_attempt"
_ATTEMPT_LABEL: Final = re.compile(r"^A([0-9]+)F[0-9]+$")
_CASE_ID: Final = re.compile(r"case_id\W{1,4}([A-Za-z0-9][A-Za-z0-9_.:\-]{2,127})")
_AGENT_STREAM: Final = 3


@dataclass(frozen=True, slots=True)
class _AgentScan:
    """What the policy reads from the history (it holds no state of its own)."""

    turns: int  # model messages so far
    searches: int  # search-tool calls made
    search_errors: int
    attempt_calls: int  # run_attempt calls made (valid or not)
    attempts_done: int  # run_attempt results that are not errors
    errors: int  # every error result
    last_attempt_index: int | None  # highest k of an ``A<k>F<j>`` label seen
    case_ids: tuple[str, ...]
    finish_requested: bool


def _scan(messages: Sequence[ERAgentMessage]) -> _AgentScan:
    turns = searches = search_errors = attempt_calls = attempts_done = errors = 0
    last_index: int | None = None
    case_ids: dict[str, None] = {}
    for message in messages:
        if message.role == "model":
            turns += 1
            for call in message.tool_calls:
                if call.name in AGENT_SEARCH_TOOL_NAMES:
                    searches += 1
                elif call.name == _RESULT_RUN_ATTEMPT:
                    attempt_calls += 1
        elif message.role == "tool":
            for result in message.tool_results:
                if result.is_error:
                    errors += 1
                    if result.name in AGENT_SEARCH_TOOL_NAMES:
                        search_errors += 1
                elif result.name == _RESULT_RUN_ATTEMPT:
                    attempts_done += 1
                if result.name in AGENT_SEARCH_TOOL_NAMES and not result.is_error:
                    for found in _CASE_ID.findall(result.text):
                        case_ids[found] = None
            for frame in message.frames:
                match = _ATTEMPT_LABEL.match(frame.label)
                if match is not None:
                    index = int(match.group(1))
                    last_index = index if last_index is None else max(last_index, index)
    last = messages[-1]
    requested = last.role == "user" and "call finish" in last.text.lower() and turns > 0
    return _AgentScan(
        turns=turns,
        searches=searches,
        search_errors=search_errors,
        attempt_calls=attempt_calls,
        attempts_done=attempts_done,
        errors=errors,
        last_attempt_index=last_index,
        case_ids=tuple(case_ids),
        finish_requested=requested,
    )


def _task_digest(request: ERAgentRequest) -> bytes:
    """The task identity: system text, the first user message (text and frames) and the tool
    names, so the two arms of one task draw different (but reproducible) values."""
    first = request.messages[0]
    digest = hashlib.sha256()
    _put(digest, b"system", request.system_instruction.encode())
    _put(digest, b"text", first.text.encode())
    for frame in first.frames:
        _put(digest, b"frame", f"{frame.text}|{frame.camera}|{frame.image_sha256}".encode())
    _put(digest, b"tools", "\x00".join(sorted(t.name for t in request.tools)).encode())
    return digest.digest()


class MockERAgent(MockEmbodiedReasoner):
    """The ``er_agent`` mock: an :class:`EmbodiedReasoner` that is also an ``ERAgentReasoner``.

    :meth:`agent_turn` is a pure function of ``(request, seed)``: no state is kept between turns
    (the policy re-reads the history), so any order, thread or process gives the same turn.

    Script, driven by the history of the request:

    1. Arm with tools (any of the four RoboSearch tools declared): up to ``search_calls`` read-only
       calls first, in the order ``search_past_cases``, then ``similar_to_current`` when an earlier
       result named a ``case_id`` (else ``outcome_stats``). An arm without those tools never calls
       one. A search that came back as an error stops further searching.
    2. ``run_attempt`` with the four knobs drawn from a generator seeded by the task digest, the
       seed and the number of run_attempt calls so far, until ``max_attempts`` valid attempts exist.
    3. ``finish`` naming the highest attempt number seen in the ``A<k>F<j>`` frame labels (``null``
       when there is none), also when the loop asks for it ("Call finish.") or after three error
       results.

    ``provider_error_every = n > 0`` makes every n-th turn (same counting) a provider failure as
    :class:`GeminiRobotics` returns it: ``text=''``, no calls, ``usage=None`` and
    ``invalid_reason = "provider_error: <provider_error_class>"`` (``provider_error_class`` is an
    ``ERErrorClass`` value, default ``"incomplete"``; the harness parses the prefix into the trace's
    ``error_class``). It takes precedence over ``invalid_call_every`` on the same turn.

    ``invalid_call_every = n > 0`` makes every n-th turn (1-based, by the number of model turns
    before it) call ``run_attempt`` with an out-of-range knob so the loop's failed-turn path can be
    exercised. ``strict_signatures`` raises ``ProviderError`` when a model message of the history
    lacks its ``thought_signature`` (the real service rejects such a request). Every turn carries a
    deterministic ``thought_signature``; ``usage`` is ``None``; ``noise`` and ``oracle`` do not
    apply to agent turns.
    """

    def __init__(
        self,
        oracle: ERMockOracle | None = None,
        *,
        noise: NoiseSpec | None = None,
        seed: int = 0,
        task: str = "er_agent",
        max_attempts: int = 2,
        search_calls: int = 2,
        strict_signatures: bool = False,
        invalid_call_every: int = 0,
        provider_error_every: int = 0,
        provider_error_class: str = "incomplete",
    ) -> None:
        super().__init__(oracle, noise=noise, seed=seed, task=task)
        if not 1 <= max_attempts <= 3:
            raise ValueError(
                f"max_attempts must be 1 to 3 (the experiment cap), got {max_attempts}"
            )
        if not 0 <= search_calls <= 6:
            raise ValueError(f"search_calls must be 0 to 6 (the tool cap), got {search_calls}")
        if invalid_call_every < 0:
            raise ValueError(f"invalid_call_every must be >= 0, got {invalid_call_every}")
        if provider_error_every < 0:
            raise ValueError(f"provider_error_every must be >= 0, got {provider_error_every}")
        try:
            self._provider_error_class = ERErrorClass(provider_error_class)
        except ValueError:
            raise ValueError(
                f"provider_error_class must be one of {[c.value for c in ERErrorClass]}, "
                f"got {provider_error_class!r}"
            ) from None
        self._provider_error_every = provider_error_every
        self._max_attempts = max_attempts
        self._search_calls = search_calls
        self._strict = strict_signatures
        self._invalid_every = invalid_call_every

    def agent_turn(
        self, request: ERAgentRequest, *, timeout_sec: float | None = None
    ) -> ERAgentTurn:
        del timeout_sec
        with self._lock:
            self._calls += 1
            self._by_schema["agent_turn"] = self._by_schema.get("agent_turn", 0) + 1
        if self._strict and any(
            m.role == "model" and m.thought_signature is None for m in request.messages
        ):
            raise ProviderError("a model message of the history lacks its thought_signature")
        declared = tuple(t.name for t in request.tools)
        scan = _scan(request.messages)
        digest = _task_digest(request)
        content = request.content_sha256
        request_sha256 = hashlib.sha256(f"mock-agent|{self._seed}|{content}".encode()).hexdigest()
        if self._provider_error_every > 0 and (scan.turns + 1) % self._provider_error_every == 0:
            return ERAgentTurn(
                text="",
                tool_calls=(),
                thought_signature=None,
                usage=None,
                request_sha256=request_sha256,
                response_text="",
                served_model_version=_MOCK,
                invalid_reason=f"{PROVIDER_ERROR_PREFIX}{self._provider_error_class.value}",
            )
        name, arguments, text = self._decide(declared, scan, digest)
        calls: tuple[ERToolCall, ...] = ()
        if name is not None:
            calls = (ERToolCall(call_id=f"call-{scan.turns}-0", name=name, arguments=arguments),)
        return ERAgentTurn(
            text=text,
            tool_calls=calls,
            thought_signature=f"mock-sig-{scan.turns}-{content[:12]}",
            usage=None,
            request_sha256=request_sha256,
            response_text=agent_response_text(text, calls),
            served_model_version=_MOCK,
            invalid_reason=agent_invalid_reason(calls, declared),
        )

    # ------------------------------------------------------------------ the policy
    def _decide(
        self, declared: Sequence[str], scan: _AgentScan, digest: bytes
    ) -> tuple[str | None, dict[str, Any], str]:
        if "finish" not in declared or _RESULT_RUN_ATTEMPT not in declared:
            return None, {}, "No applicable tool is declared."
        if self._invalid_every > 0 and (scan.turns + 1) % self._invalid_every == 0:
            return (
                _RESULT_RUN_ATTEMPT,
                _knobs(digest, self._seed, scan.attempt_calls) | {"grasp_strength": 2.0},
                "Trying an attempt.",
            )
        if scan.finish_requested or scan.errors >= 3 or scan.attempts_done >= self._max_attempts:
            return "finish", {"attempt_index": scan.last_attempt_index}, "Finishing."
        rng = _rng(digest, self._seed, _AGENT_STREAM)
        search = self._search(declared, scan, rng)
        if search is not None:
            return search[0], search[1], f"Consulting the database ({search[0]})."
        return (
            _RESULT_RUN_ATTEMPT,
            _knobs(digest, self._seed, scan.attempt_calls),
            f"Trying attempt {scan.attempts_done}.",
        )

    def _search(
        self, declared: Sequence[str], scan: _AgentScan, rng: np.random.Generator
    ) -> tuple[str, dict[str, Any]] | None:
        available = [n for n in AGENT_SEARCH_TOOL_NAMES if n in declared]
        if not available or scan.searches >= self._search_calls or scan.search_errors > 0:
            return None
        top_k = int(rng.integers(1, 4))
        wanted = ("search_past_cases", "similar_to_current", "outcome_stats")[scan.searches % 3]
        if wanted == "similar_to_current" and (
            "similar_to_current" not in available or not scan.case_ids
        ):
            wanted = "outcome_stats"
        if wanted not in available:
            wanted = available[0]
        if wanted == "search_past_cases":
            return wanted, {"top_k": top_k, "outcome": "failure"}
        if wanted == "similar_to_current":
            return wanted, {"reference": scan.case_ids[-1], "top_k": top_k, "outcome": "opposite"}
        return wanted, {}  # outcome_stats: every filter is optional


def _knobs(digest: bytes, seed: int, attempt_calls: int) -> dict[str, Any]:
    """Four knob values inside the bounds of ``RunAttemptArgs``, drawn per attempt number."""
    rng = _rng(digest, seed, _AGENT_STREAM + 1 + attempt_calls)
    return {
        "grasp_strength": round(float(rng.uniform(0.3, 1.0)), 3),
        "approach_speed_mps": round(float(rng.uniform(0.1, 0.6)), 3),
        "lift_speed_mps": round(float(rng.uniform(0.05, 0.4)), 3),
        "ik_gain_per_sec": round(float(rng.uniform(2.0, 20.0)), 2),
    }
