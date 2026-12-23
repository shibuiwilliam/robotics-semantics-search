"""Embodied-reasoning (ER) contracts: answers, partitions, lake records, trust policy (ADR-0023).

L1 module: pydantic v2 and the standard library only, plus sibling schema modules. Nothing here
calls a model, reads a file or knows a provider. It fixes

* the answer models that Gemini Robotics ER 2 (or the local baseline) must produce, with the
  coordinate and time conventions of ADR-0023 D-2 (normalised ``0..1000``, frame labels, never
  seconds), validators that reject out-of-range values, swapped corners and empty labels (no
  silent clamping), and :func:`gemini_response_schema`, which renders a model as a JSON schema that
  uses only keywords the Gemini structured output supports (the rest is enforced in code);
* :class:`MediaQueryParse`, the closed-vocabulary parse of an uploaded image or clip (D-11);
* :class:`ERPartition` and :class:`ERRecord`, the provenance and the canonical bytes of the lake
  records ``episodes/<episode_id>/er/<partition_id>.json`` (D-5; invariant 15: outputs of different
  models, prompt versions or options never mix);
* the trust policy (D-9): which use an ER capability earns on a stratum, derived from the Wilson
  lower bound of ``successes`` out of ``n``; every derived value is re-checked at load time, and a
  missing or version-0 policy is fail closed (everything ``audit_only``).

Coordinates: points are ``[y, x]`` and boxes ``y, x, y2, x2`` in ``0..1000`` of the image height
and width; ``box_2d = [ymin, xmin, ymax, xmax]`` and ``point = [y, x]`` (the layouts of the
published ER examples) are accepted on input and normalised. Pixel mapping: ``u = x / 1000 * W``,
``v = y / 1000 * H`` (``v`` is the row, frame ``image``).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import types
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum
from typing import Annotated, Final, Literal, Self, cast, get_args

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    JsonValue,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from ._json import assert_finite_json
from .episode import FailureMode, NonEmptyStr, Sha256Hex, UlidStr
from .errors import StructuredOutputError
from .usecase import OutcomeRelation, VariationAxis

# --------------------------------------------------------------------------------------- constants
ER_MODEL_ID: Final[str] = "gemini-robotics-er-2-preview"
"""The ER 2 standard endpoint model id (ADR-0023 D-1). A model id is data: other ids are legal."""

ER_COORD_MAX: Final[int] = 1000
ER_MAX_POINTS: Final[int] = 10
ER_MAX_BOXES: Final[int] = 20
ER_MAX_TRAJECTORY_STEPS: Final[int] = 20
ER_MAX_COUNT: Final[int] = 99
ER_MAX_COUNT_LABELS: Final[int] = 20
MAX_RATIONALE_WORDS: Final[int] = 10
"""A judge rationale has at most this many whitespace-separated words (ADR-0023 D-8)."""

FRAME_LABEL_PATTERN: Final[str] = r"^F[0-9]{2}$"
"""Labels of the ``kf2fps-v1`` keyframes (``F00`` ..); answers refer to frames only by label."""

ThinkingLevel = Literal["minimal", "low", "medium", "high"]
THINKING_LEVELS: Final[tuple[str, ...]] = get_args(ThinkingLevel)

ER_RECORD_SCHEMA: Final = "er-record-v1"

PARTITION_ID_PATTERN: Final[str] = r"^[a-z0-9][a-z0-9.-]*__[a-z0-9][a-z0-9.-]*__[0-9a-f]{8}$"
"""``<model-slug>__<prompt_version>__<options_hash8>``; the slug and the version hold no ``_``."""
_PROMPT_VERSION_PATTERN: Final[str] = r"^[a-z0-9][a-z0-9.-]*$"
_ITEM_ID_PATTERN: Final[str] = r"^[a-z0-9][a-z0-9.-]*/[A-Za-z0-9._:+-]+(#r[1-9][0-9]*)?$"

WILSON_Z_95: Final[float] = 1.959964
"""z of the two-sided 95 % interval used for every rate (ADR-0023 D-4)."""

GEMINI_SCHEMA_KEYWORDS: Final[frozenset[str]] = frozenset(
    {
        "type",
        "properties",
        "required",
        "items",
        "enum",
        "anyOf",
        "description",
        "minimum",
        "maximum",
        "minItems",
        "maxItems",
    }
)
"""JSON-schema keywords that :func:`gemini_response_schema` emits: the subset the Gemini structured
output honours. ``minLength``, ``maxLength``, ``pattern``, ``uniqueItems`` and
``additionalProperties`` are never sent; code validators enforce them (ADR-0023 D-1)."""


class _ERModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


_Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FrameLabel = Annotated[str, StringConstraints(pattern=FRAME_LABEL_PATTERN)]
_Coord = Annotated[int, Field(ge=0, le=ER_COORD_MAX)]


def canonical_json_bytes(value: object) -> bytes:
    """UTF-8 JSON with sorted keys, ``(",", ":")`` separators, no NaN and no ``\\u`` escaping.

    The one serialisation used for options hashes, schema hashes and record bytes, so every
    writer and reader derives the same bytes (no trailing newline; :class:`ERRecord` adds one).
    Raises ``ValueError`` on NaN or infinity.
    """
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


# ------------------------------------------------------------------------------------ input forms
def _sequence_of(value: object, size: int, what: str) -> list[object]:
    if isinstance(value, (list, tuple)) and len(cast("Sequence[object]", value)) == size:
        return list(cast("Sequence[object]", value))
    raise ValueError(f"{what} must be a list of {size} numbers")


def _expand_list_form(data: object, key: str, names: tuple[str, ...]) -> object:
    """``{"point": [y, x], ...}`` / ``{"box_2d": [ymin, xmin, ymax, xmax], ...}`` -> named keys."""
    if not isinstance(data, dict):
        return data
    raw = dict(cast("dict[str, object]", data))
    if key not in raw:
        return raw
    if any(name in raw for name in names):
        raise ValueError(f"give either {key!r} or {', '.join(names)}, not both")
    values = _sequence_of(raw.pop(key), len(names), key)
    raw.update(zip(names, values, strict=True))
    return raw


def _wrap_bare(data: object, field: str) -> object:
    """The documented ER answers are bare JSON lists; wrap them into the object schema."""
    if isinstance(data, (list, tuple)):
        return {field: list(cast("Sequence[object]", data))}
    return data


# --------------------------------------------------------------------------------- spatial answers
class ERPoint(_ERModel):
    """A labelled point: ``y`` (row) and ``x`` (column) in ``0..1000`` of the image size."""

    y: _Coord = Field(description="row, 0 (top) to 1000 (bottom)")
    x: _Coord = Field(description="column, 0 (left) to 1000 (right)")
    label: _Label

    @model_validator(mode="before")
    @classmethod
    def _documented_form(cls, data: object) -> object:
        return _expand_list_form(data, "point", ("y", "x"))

    def to_pixel(self, width: int, height: int) -> tuple[float, float]:
        """``(u, v)`` = ``(x / 1000 * W, y / 1000 * H)``; ``v`` is the row (ADR-0023 D-2)."""
        return (self.x / ER_COORD_MAX * width, self.y / ER_COORD_MAX * height)


class ERBox(_ERModel):
    """A labelled box ``y, x, y2, x2`` (top, left, bottom, right) in ``0..1000``.

    Input may also be ``box_2d = [ymin, xmin, ymax, xmax]``. Swapped corners are rejected; a
    zero-area box (``y == y2`` or ``x == x2``) is legal and is the scorer's business.
    """

    y: _Coord = Field(description="top row, 0 to 1000")
    x: _Coord = Field(description="left column, 0 to 1000")
    y2: _Coord = Field(description="bottom row, 0 to 1000, not above y")
    x2: _Coord = Field(description="right column, 0 to 1000, not left of x")
    label: _Label

    @model_validator(mode="before")
    @classmethod
    def _documented_form(cls, data: object) -> object:
        return _expand_list_form(data, "box_2d", ("y", "x", "y2", "x2"))

    @model_validator(mode="after")
    def _corners_are_ordered(self) -> Self:
        if self.y > self.y2 or self.x > self.x2:
            raise ValueError("box corners are swapped: need y <= y2 and x <= x2")
        return self

    def to_pixel_box(self, width: int, height: int) -> tuple[float, float, float, float]:
        """``(u0, v0, u1, v1)`` of the corners (ADR-0023 D-2 mapping)."""
        return (
            self.x / ER_COORD_MAX * width,
            self.y / ER_COORD_MAX * height,
            self.x2 / ER_COORD_MAX * width,
            self.y2 / ER_COORD_MAX * height,
        )


class ERTrajectoryStep(_ERModel):
    """One waypoint of a 2D trajectory on the image (``point = [y, x]`` is accepted on input)."""

    step: int = Field(ge=0, description="waypoint number in order")
    y: _Coord = Field(description="row, 0 to 1000")
    x: _Coord = Field(description="column, 0 to 1000")
    action: _Label

    @model_validator(mode="before")
    @classmethod
    def _documented_form(cls, data: object) -> object:
        return _expand_list_form(data, "point", ("y", "x"))


class ERPointList(_ERModel):
    """Points of a pointing request; a bare list (the documented form) is accepted on input."""

    items: tuple[ERPoint, ...] = Field(max_length=ER_MAX_POINTS)

    @model_validator(mode="before")
    @classmethod
    def _bare_list(cls, data: object) -> object:
        return _wrap_bare(data, "items")


class ERBoxList(_ERModel):
    """Boxes of a detection request; a bare list (the documented form) is accepted on input."""

    items: tuple[ERBox, ...] = Field(max_length=ER_MAX_BOXES)

    @model_validator(mode="before")
    @classmethod
    def _bare_list(cls, data: object) -> object:
        return _wrap_bare(data, "items")


class ERTrajectory(_ERModel):
    """A 2D trajectory (a bare list of steps is accepted on input)."""

    steps: tuple[ERTrajectoryStep, ...] = Field(max_length=ER_MAX_TRAJECTORY_STEPS)

    @model_validator(mode="before")
    @classmethod
    def _bare_list(cls, data: object) -> object:
        return _wrap_bare(data, "steps")


class ERCount(_ERModel):
    """Object count of a scene plus the optional names of what was counted."""

    count: int = Field(ge=0, le=ER_MAX_COUNT)
    labels: tuple[_Label, ...] = Field(default=(), max_length=ER_MAX_COUNT_LABELS)


# -------------------------------------------------------------------------------- temporal answers
class EROutcome(StrEnum):
    """What ER says happened (mapping to ``FailureMode``: ADR-0023 D-3)."""

    success = "success"
    object_dropped = "object_dropped"
    object_toppled = "object_toppled"
    collision = "collision"
    not_completed = "not_completed"
    unclear = "unclear"


class ERMoment(_ERModel):
    """The documented moment answer: seconds of the completion, or ``null`` if it never happens.

    Documented-prompt (MP4) mode only; the normative path answers with frame labels.
    """

    completion_time_seconds: FiniteFloat | None = Field(ge=0.0)


class ERTemporalAnswer(_ERModel):
    """Combined temporal answer over labelled keyframes: frame labels, never seconds (P5)."""

    completion_frame: FrameLabel | None = Field(
        description="label such as F07 of the first frame that shows the task completed, or null"
    )
    failure_frame: FrameLabel | None = Field(
        description="label such as F07 of the first frame that shows the failure, or null"
    )
    outcome: EROutcome


class ERProgress(StrEnum):
    """Progress of the task at the last frame of a cut, in five buckets of 20 points."""

    b0_20 = "0-20"
    b20_40 = "20-40"
    b40_60 = "40-60"
    b60_80 = "60-80"
    b80_100 = "80-100"

    @property
    def bucket_index(self) -> int:
        """0 for ``0-20`` .. 4 for ``80-100``."""
        return list(type(self)).index(self)

    @classmethod
    def from_index(cls, index: int) -> ERProgress:
        members = list(cls)
        if not 0 <= index < len(members):
            raise ValueError(f"progress bucket index must be 0..{len(members) - 1}, got {index}")
        return members[index]


class ERProgressAnswer(_ERModel):
    """The progress bucket (a bare ``"40-60"`` string is accepted on input)."""

    progress: ERProgress

    @model_validator(mode="before")
    @classmethod
    def _bare_value(cls, data: object) -> object:
        return {"progress": str(data)} if isinstance(data, str) else data


class ERCounterfactualAnswer(_ERModel):
    """Which of two labelled attempts fails (A or B)."""

    choice: Literal["A", "B"]


# --------------------------------------------------------------------------------------- judge
class ERJudgeAnswer(_ERModel):
    """Relevance grade 0..4 and a rationale of at most ten words (checked in code)."""

    grade: int = Field(ge=0, le=4)
    rationale: str = Field(description="at most 10 English words naming the decisive requirement")

    @field_validator("rationale")
    @classmethod
    def _short_rationale(cls, value: str) -> str:
        if len(value.split()) > MAX_RATIONALE_WORDS:
            raise ValueError(f"rationale has more than {MAX_RATIONALE_WORDS} words")
        return value


# ----------------------------------------------------------------------------------- media parse
MediaRobotModel = Literal["franka_panda", "ur5e_2f85", "other"]
MediaTaskType = Literal[
    "pick_and_place",
    "lift_and_hold_with_disturbance",
    "cluttered_pick",
    "bin_place",
    "shelf_place",
    "stack",
    "push_slide",
]
MediaShape = Literal["box", "cylinder", "sphere", "capsule", "ellipsoid", "other"]
MediaMaterial = Literal["wood", "plastic", "metal", "rubber"]
MediaEnvironmentPart = Literal["bin", "shelf", "obstacle", "distractor", "stack"]
MediaOutcome = Literal["success", "failure", "unknown"]
MediaFailureKind = Literal["slip", "drop", "collision", "timeout", "none", "unknown"]
MediaVisibleEvent = Literal[
    "CONTACT_START",
    "GRASP_ACQUIRED",
    "GRASP_LOSS",
    "OBJECT_DROP",
    "COLLISION_UNEXPECTED",
    "TANGENTIAL_SLIP",
]

MEDIA_ROBOT_MODELS: Final[tuple[str, ...]] = get_args(MediaRobotModel)
"""Catalog ``robot_model`` values plus ``other`` (not ``ur5e``: the catalog says ``ur5e_2f85``)."""
MEDIA_TASK_TYPES: Final[tuple[str, ...]] = get_args(MediaTaskType)
MEDIA_SHAPES: Final[tuple[str, ...]] = get_args(MediaShape)
MEDIA_MATERIALS: Final[tuple[str, ...]] = get_args(MediaMaterial)
MEDIA_ENVIRONMENT_PARTS: Final[tuple[str, ...]] = get_args(MediaEnvironmentPart)
MEDIA_OUTCOMES: Final[tuple[str, ...]] = get_args(MediaOutcome)
MEDIA_FAILURE_KINDS: Final[tuple[str, ...]] = get_args(MediaFailureKind)
MEDIA_VISIBLE_EVENTS: Final[tuple[str, ...]] = get_args(MediaVisibleEvent)
"""The ``PhysicsEventType`` tokens that a person can decide from pixels."""
MEDIA_MAX_OBJECTS: Final[int] = 5
MEDIA_MAX_VISIBLE_EVENTS: Final[int] = 6


class MediaObject(_ERModel):
    """One object seen in an uploaded image or clip."""

    shape: MediaShape
    material: MediaMaterial | None = None


class MediaQueryParse(_ERModel):
    """ER's reading of an uploaded image or clip, in closed vocabularies (ADR-0023 D-11).

    ``failure_frame`` is a frame label (principle P5), always ``null`` for a single image. Unknown
    and ``other`` values are dropped by the plan mapper in L4; ``confidence`` below 0.5 caps every
    value at ``soft_boost`` there.
    """

    robot_model: MediaRobotModel | None = None
    task_type: MediaTaskType | None = None
    objects: tuple[MediaObject, ...] = Field(default=(), max_length=MEDIA_MAX_OBJECTS)
    environment_parts: tuple[MediaEnvironmentPart, ...] = ()
    outcome: MediaOutcome
    failure_kind: MediaFailureKind
    visible_events: tuple[MediaVisibleEvent, ...] = Field(
        default=(), max_length=MEDIA_MAX_VISIBLE_EVENTS, description="in time order"
    )
    failure_frame: FrameLabel | None = Field(
        default=None, description="frame label such as F03 of the failure; null for an image"
    )
    confidence: FiniteFloat = Field(ge=0.0, le=1.0)

    @field_validator("environment_parts")
    @classmethod
    def _unique_parts(
        cls, value: tuple[MediaEnvironmentPart, ...]
    ) -> tuple[MediaEnvironmentPart, ...]:
        return tuple(dict.fromkeys(value))  # first-seen order; no uniqueItems reliance


# ----------------------------------------------------------------------------------------- caption
ER_CAPTION_MAX_CHARS: Final[int] = 400
"""Longest ER caption (characters); the code validator enforces it, the schema does not send it."""


class ERCaptionAnswer(_ERModel):
    """An ER caption of one segment (ADR-0023 addendum A-20, A-23).

    The class name, the field name and the field description enter ``schema_sha256`` and with it
    the partition id, so they are frozen: change none of them without a new partition. The
    deterministic post-check of the caption stage (not this model) decides whether a caption is
    used.
    """

    caption: str = Field(description="one to three sentences describing the segment")

    @field_validator("caption")
    @classmethod
    def _bounded_caption(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("caption must not be blank")
        if len(value) > ER_CAPTION_MAX_CHARS:
            raise ValueError(f"caption has more than {ER_CAPTION_MAX_CHARS} characters")
        return value


ER_ANSWER_MODELS: Final[Mapping[str, type[BaseModel]]] = types.MappingProxyType(
    {
        m.__name__: m
        for m in (
            ERPointList,
            ERBoxList,
            ERTrajectory,
            ERCount,
            ERMoment,
            ERTemporalAnswer,
            ERProgressAnswer,
            ERCounterfactualAnswer,
            ERJudgeAnswer,
            MediaQueryParse,
            ERCaptionAnswer,
        )
    }
)
"""Answer model by class name: the registry that :class:`ERRecordItem` validates ``answer`` with."""


# ---------------------------------------------------------------------------- JSON schema, parser
def _clean_schema(node: object, defs: Mapping[str, object], stack: tuple[str, ...]) -> object:
    if isinstance(node, list):
        return [_clean_schema(item, defs, stack) for item in cast("list[object]", node)]
    if not isinstance(node, dict):
        return node
    raw = cast("dict[str, object]", node)
    ref = raw.get("$ref")
    if isinstance(ref, str):
        name = ref.rsplit("/", 1)[-1]
        if name in stack:
            raise ValueError(f"recursive schema {name!r} cannot be sent to the model")
        target = {
            k: v for k, v in cast("dict[str, object]", defs[name]).items() if k != "description"
        }
        merged = {**target, **{k: v for k, v in raw.items() if k != "$ref"}}
        return _clean_schema(merged, defs, (*stack, name))
    out: dict[str, object] = {}
    for key, value in raw.items():
        if key == "properties":
            props = cast("dict[str, object]", value)
            out[key] = {name: _clean_schema(sub, defs, stack) for name, sub in props.items()}
        elif key == "const":
            out["enum"] = [value]
        elif key in ("items", "anyOf"):
            out[key] = _clean_schema(value, defs, stack)
        elif key in GEMINI_SCHEMA_KEYWORDS:
            out[key] = value
    return out


def gemini_response_schema(model: type[BaseModel]) -> dict[str, JsonValue]:
    """JSON schema of ``model`` restricted to :data:`GEMINI_SCHEMA_KEYWORDS`.

    ``$ref`` and ``$defs`` are inlined, ``title``, ``default``, ``pattern``, ``minLength``,
    ``maxLength``, ``uniqueItems`` and ``additionalProperties`` are dropped, and class docstrings
    are not sent as descriptions (only field descriptions are). The result is deterministic, so
    its hash can enter a partition's options. Raises ``ValueError`` for a recursive model.
    """
    schema = model.model_json_schema(mode="validation")
    defs = cast("Mapping[str, object]", schema.get("$defs", {}))
    root = {k: v for k, v in schema.items() if k != "description"}
    return cast("dict[str, JsonValue]", _clean_schema(root, defs, ()))


def er_schemas_sha256(models: Iterable[type[BaseModel]]) -> str:
    """sha256 of the Gemini schemas of ``models`` keyed by class name (order independent).

    This is the ``schema_sha256`` of a partition's options: a changed answer schema starts a new
    partition (ADR-0023 D-5).
    """
    schemas = {m.__name__: gemini_response_schema(m) for m in models}
    if not schemas:
        raise ValueError("er_schemas_sha256 needs at least one model")
    return hashlib.sha256(canonical_json_bytes(schemas)).hexdigest()


_FENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"\A```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```\Z", re.DOTALL
)


def _reject_constant(name: str) -> object:
    raise ValueError(f"non-finite JSON constant {name}")


def parse_er_json[T: BaseModel](text: str, schema: type[T]) -> T:
    """Parse one model response into ``schema``; raise :class:`StructuredOutputError` otherwise.

    Accepts the whole text as JSON, or as one fenced code block (a ```` ```json ```` fence is
    formatting, not prose). Prose around the JSON, NaN and infinity, truncated JSON and any schema
    or code-validator violation are an invalid answer (ADR-0023 D-6: a paid retry). The error keeps
    the raw text and the validation messages (which hold no input values).
    """

    def fail(*problems: str) -> StructuredOutputError:
        return StructuredOutputError(
            f"answer is not a valid {schema.__name__}",
            attempts=1,
            last_raw_output=text,
            validation_errors=problems,
        )

    body = text.strip()
    fenced = _FENCE_RE.match(body)
    if fenced is not None:
        body = fenced.group(1).strip()
    try:
        value: object = json.loads(body, parse_constant=_reject_constant)
    except ValueError as exc:
        raise fail(f"json: {exc}") from None
    try:
        return schema.model_validate(value)
    except ValidationError as exc:
        raise fail(
            *(f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in exc.errors())
        ) from None


# ------------------------------------------------------------------------------------ partitions
_OPTION_KEYS: Final[frozenset[str]] = frozenset(
    {
        "thinking_level",
        "caps",
        "keyframe_rule",
        "resolution",
        "views",
        "tools",
        "schema_sha256",
        "store",
    }
)
_HEX64: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")
_REVISION: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{7,64}")


def er_options(
    *,
    thinking_level: str,
    caps: Mapping[str, int],
    keyframe_rule: str,
    resolution: tuple[int, int],
    views: Iterable[str],
    tools: Iterable[str] = (),
    schema_sha256: str,
) -> dict[str, JsonValue]:
    """The options of a partition, exactly the keys of ADR-0023 D-5 (``store`` is always false).

    ``caps`` maps prompt ids to ``max_output_tokens`` (thoughts included); ``resolution`` is
    ``(width, height)``; ``views`` and ``tools`` are sorted and de-duplicated; ``schema_sha256``
    comes from :func:`er_schemas_sha256`. Any change of any value is a new partition.
    """
    if thinking_level not in THINKING_LEVELS:
        raise ValueError(f"thinking_level must be one of {', '.join(THINKING_LEVELS)}")
    if not caps or any(not k.strip() or v <= 0 for k, v in caps.items()):
        raise ValueError("caps must map prompt ids to positive output-token caps")
    if not keyframe_rule.strip():
        raise ValueError("keyframe_rule must be non-empty")
    if len(resolution) != 2 or resolution[0] <= 0 or resolution[1] <= 0:
        raise ValueError("resolution must be (width, height) with positive sizes")
    view_list = sorted(set(views))
    if not view_list or any(not v.strip() for v in view_list):
        raise ValueError("views must name at least one camera")
    if _HEX64.fullmatch(schema_sha256) is None:
        raise ValueError("schema_sha256 must be 64 lower-case hex digits")
    options: dict[str, JsonValue] = {
        "thinking_level": thinking_level,
        "caps": {k: int(v) for k, v in sorted(caps.items())},
        "keyframe_rule": keyframe_rule,
        "resolution": [int(resolution[0]), int(resolution[1])],
        "views": [*view_list],
        "tools": [*sorted(set(tools))],
        "schema_sha256": schema_sha256,
        "store": False,
    }
    return options


def er_model_slug(model: str, revision: str | None = None) -> str:
    """Lower-case ``model`` with every character outside ``[a-z0-9.-]`` replaced by ``-``.

    A pinned local model adds ``-r<first 8 hex of revision>`` (ADR-0023 D-5).
    """
    slug = re.sub(r"[^a-z0-9.-]", "-", model.lower())
    if not slug or not slug[0].isalnum():
        raise ValueError(f"model id {model!r} gives no usable slug")
    if revision is not None:
        if _REVISION.fullmatch(revision) is None:
            raise ValueError("revision must be a lower-case hex commit sha of 7 to 64 digits")
        slug = f"{slug}-r{revision[:8]}"
    return slug


def parse_partition_id(partition_id: str) -> tuple[str, str, str]:
    """``(model_slug, prompt_version, options_hash8)``; ``ValueError`` if malformed."""
    if re.fullmatch(PARTITION_ID_PATTERN, partition_id) is None:
        raise ValueError(f"malformed partition id {partition_id!r}")
    slug, version, hash8 = partition_id.split("__")
    return slug, version, hash8


def _check_options(options: Mapping[str, JsonValue]) -> None:
    keys = frozenset(options)
    if keys != _OPTION_KEYS:
        raise ValueError(
            f"options keys must be exactly {sorted(_OPTION_KEYS)}, differences: "
            f"{sorted(keys ^ _OPTION_KEYS)}"
        )
    if options["store"] is not False:
        raise ValueError("options.store must be false (ADR-0023 D-1: store=false always)")
    assert_finite_json(dict(options), "options")


class ERPartition(_ERModel):
    """Identity of one set of ER outputs: model, prompt version and options (ADR-0023 D-5).

    ``partition_id`` is ``<model-slug>__<prompt_version>__<options_hash8>``, where the hash is the
    first 8 hex digits of ``options_sha256``, the sha256 of the canonical JSON of ``options``.
    Records and label partitions of different partitions never mix. Build with :meth:`build`;
    validation recomputes every derived field, so a hand-edited id or hash is rejected.
    """

    partition_id: str = Field(pattern=PARTITION_ID_PATTERN)
    provider: NonEmptyStr
    model: NonEmptyStr
    revision: str | None = None  # pinned local models only; enters the slug
    prompt_version: str = Field(pattern=_PROMPT_VERSION_PATTERN)
    options: dict[str, JsonValue]
    options_sha256: Sha256Hex

    @classmethod
    def build(
        cls,
        *,
        provider: str,
        model: str,
        prompt_version: str,
        options: Mapping[str, JsonValue],
        revision: str | None = None,
    ) -> ERPartition:
        _check_options(options)
        digest = hashlib.sha256(canonical_json_bytes(dict(options))).hexdigest()
        slug = er_model_slug(model, revision)
        return cls(
            partition_id=f"{slug}__{prompt_version}__{digest[:8]}",
            provider=provider,
            model=model,
            revision=revision,
            prompt_version=prompt_version,
            options=dict(options),
            options_sha256=digest,
        )

    @model_validator(mode="after")
    def _identity_is_derived(self) -> Self:
        _check_options(self.options)
        digest = hashlib.sha256(canonical_json_bytes(self.options)).hexdigest()
        if digest != self.options_sha256:
            raise ValueError("options_sha256 does not match the canonical JSON of options")
        expected = (
            f"{er_model_slug(self.model, self.revision)}__{self.prompt_version}__{digest[:8]}"
        )
        if expected != self.partition_id:
            raise ValueError(f"partition_id must be {expected!r}")
        return self


# ---------------------------------------------------------------------------------------- records
class ERErrorClass(StrEnum):
    """Why an item failed (ADR-0023 D-6); run-stopping errors are never recorded."""

    invalid_request = "invalid_request"
    rate_limited = "rate_limited"
    transient = "transient"
    incomplete = "incomplete"
    invalid_output = "invalid_output"
    blocked = "blocked"


class ERFrameRef(_ERModel):
    """A frame that was sent: label, stored frame index and stored time (invariant 2)."""

    label: str = Field(pattern=r"^[A-Za-z0-9]{1,8}$")
    frame_index: int = Field(ge=0)
    t_sec: FiniteFloat = Field(ge=0.0)


class ERUsage(_ERModel):
    """Token counts of an item (no cost: prices live in the guard's ledger)."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    thought_tokens: int = Field(default=0, ge=0)


class ERRecordItem(_ERModel):
    """One request and its answer inside an :class:`ERRecord`.

    ``status`` ``ok``: ``answer`` is the canonical ``model_dump(mode="json")`` of the answer model
    named by ``schema_name`` (a registry key of :data:`ER_ANSWER_MODELS`) and the raw
    ``response_text`` is kept; ``failed``: ``error_class`` says why, there is no answer, and the raw
    text (if any) is kept for audit. ``request_sha256`` is the guard's cache key. No timestamps,
    no latency, no paths, no secrets.
    """

    item_id: str = Field(pattern=_ITEM_ID_PATTERN)  # <prompt id>/<frame tag>[#r<repeat>]
    status: Literal["ok", "failed"]
    error_class: ERErrorClass | None = None
    frames: tuple[ERFrameRef, ...] = ()
    request_sha256: Sha256Hex
    response_sha256: Sha256Hex | None = None
    response_text: str | None = None
    schema_name: str | None = None
    answer: JsonValue = None
    usage: ERUsage | None = None
    served_model_version: NonEmptyStr | None = None

    @classmethod
    def ok(
        cls,
        *,
        item_id: str,
        request_sha256: str,
        response_text: str,
        parsed: BaseModel,
        frames: Iterable[ERFrameRef] = (),
        usage: ERUsage | None = None,
        served_model_version: str | None = None,
    ) -> ERRecordItem:
        return cls(
            item_id=item_id,
            status="ok",
            frames=tuple(frames),
            request_sha256=request_sha256,
            response_sha256=hashlib.sha256(response_text.encode("utf-8")).hexdigest(),
            response_text=response_text,
            schema_name=type(parsed).__name__,
            answer=parsed.model_dump(mode="json"),
            usage=usage,
            served_model_version=served_model_version,
        )

    @classmethod
    def failed(
        cls,
        *,
        item_id: str,
        error_class: ERErrorClass,
        request_sha256: str,
        frames: Iterable[ERFrameRef] = (),
        response_text: str | None = None,
        usage: ERUsage | None = None,
        served_model_version: str | None = None,
    ) -> ERRecordItem:
        return cls(
            item_id=item_id,
            status="failed",
            error_class=error_class,
            frames=tuple(frames),
            request_sha256=request_sha256,
            response_sha256=(
                None
                if response_text is None
                else hashlib.sha256(response_text.encode()).hexdigest()
            ),
            response_text=response_text,
            usage=usage,
            served_model_version=served_model_version,
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.response_text is None) != (self.response_sha256 is None):
            raise ValueError("response_text and response_sha256 go together")
        if self.response_text is not None and (
            hashlib.sha256(self.response_text.encode("utf-8")).hexdigest() != self.response_sha256
        ):
            raise ValueError("response_sha256 is not the sha256 of response_text")
        if self.status == "failed":
            if self.error_class is None:
                raise ValueError("a failed item needs an error_class")
            if self.answer is not None or self.schema_name is not None:
                raise ValueError("a failed item has no answer")
            return self
        if self.error_class is not None:
            raise ValueError("an ok item has no error_class")
        if self.response_text is None:
            raise ValueError("an ok item keeps its response_text")
        model = ER_ANSWER_MODELS.get(self.schema_name or "")
        if model is None:
            raise ValueError(f"schema_name must be one of {sorted(ER_ANSWER_MODELS)}")
        if not isinstance(self.answer, dict):
            raise ValueError("an ok item needs an answer object")
        if model.model_validate(self.answer).model_dump(mode="json") != self.answer:
            raise ValueError("answer must be the canonical dump of its schema")
        return self


class ERRecord(_ERModel):
    """All items of one episode under one partition: ``episodes/<episode_id>/er/<partition>.json``.

    Canonical bytes (ADR-0023 D-5): UTF-8 JSON, sorted keys, ``(",", ":")`` separators, no NaN,
    items sorted by ``item_id``, one trailing newline; no timestamps, paths, latency or secrets, so
    a rewrite with an identical item set is byte-identical and :meth:`sha256` is a stable digest.
    The JSON key of ``record_schema`` is ``schema``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    record_schema: Literal["er-record-v1"] = Field(default=ER_RECORD_SCHEMA, alias="schema")
    episode_id: UlidStr
    partition: ERPartition
    items: tuple[ERRecordItem, ...]

    @field_validator("items")
    @classmethod
    def _sorted_unique(cls, value: tuple[ERRecordItem, ...]) -> tuple[ERRecordItem, ...]:
        ids = [item.item_id for item in value]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate item_id: {duplicates}")
        return tuple(sorted(value, key=lambda item: item.item_id))

    def canonical_bytes(self) -> bytes:
        """The bytes written to the lake (see the class docstring)."""
        return canonical_json_bytes(self.model_dump(mode="json", by_alias=True)) + b"\n"

    def sha256(self) -> str:
        """Hex digest of :meth:`canonical_bytes`."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_canonical_bytes(cls, data: bytes) -> ERRecord:
        """Parse a record file; ``ValueError`` unless ``data`` is exactly the canonical bytes."""
        record = cls.model_validate(json.loads(data.decode("utf-8")))
        if record.canonical_bytes() != data:
            raise ValueError("record bytes are not canonical (sorted keys, compact, one newline)")
        return record


# ------------------------------------------------------------------------------------- Wilson
def wilson_lower(successes: int, n: int, z: float = WILSON_Z_95) -> float:
    """Lower bound of the Wilson score interval of ``successes`` out of ``n`` (default 95 %).

    ``n == 0`` gives ``0.0`` (no evidence). Raises ``ValueError`` for ``successes`` outside
    ``0..n`` or a non-positive ``z``. Pure, deterministic, never NaN.
    """
    if n < 0 or successes < 0 or successes > n:
        raise ValueError(f"need 0 <= successes <= n, got {successes} of {n}")
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError(f"z must be a positive finite number, got {z}")
    if n == 0:
        return 0.0
    p = successes / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return min(1.0, max(0.0, (centre - margin) / (1 + z2 / n)))


# ----------------------------------------------------------------------------------- trust policy
TRUST_CAPABILITIES: Final[tuple[str, ...]] = (
    "point_named",
    "point_all",
    "boxes",
    "count",
    "contact",
    "trajectory",
    "outcome_binary",
    "outcome_mode",
    "completion",
    "failure_time",
    "progress",
    "progress_within1",
    "counterfactual",
    "media_parse.robot_model",
    "media_parse.task_type",
    "media_parse.shape",
    "media_parse.environment_part",
    "media_parse.outcome",
    "media_parse.failure_kind",
    "media_parse.visible_events",
    "media_parse.material",
)
"""The closed capability list of ADR-0023 D-9 (``media_parse.*`` rows: the D3 addendum)."""

TrustDimension = Literal[
    "scenario", "shape", "material", "controller_style", "robot", "lighting_preset", "outcome"
]
TRUST_DIMENSIONS: Final[tuple[str, ...]] = get_args(TrustDimension)
TRUST_DEFAULT_CAP_DIMENSIONS: Final[tuple[str, ...]] = ("scenario", "shape", "robot")
"""Dimensions whose weakest stratum vetoes the default for stratum-agnostic consumers (D-9)."""

_TRUST_EPS: Final[float] = 1e-12
_WILSON_TOLERANCE: Final[float] = 5e-5  # stored values are rounded to 4 decimals


class TrustUse(StrEnum):
    """What an ER output may be used for, best first. Allowed uses are cumulative."""

    hard_filter = "hard_filter"
    pseudo_label = "pseudo_label"
    soft_boost = "soft_boost"
    audit_only = "audit_only"

    @property
    def rank(self) -> int:
        """3 for ``hard_filter`` .. 0 for ``audit_only``; a larger rank is a stronger use."""
        return len(TrustUse) - 1 - list(TrustUse).index(self)

    def allowed_uses(self) -> tuple[TrustUse, ...]:
        """This tier and every weaker one, best first (``hard_filter`` allows all four)."""
        members = list(TrustUse)
        return tuple(members[members.index(self) :])


class TrustThresholds(_ERModel):
    """Wilson lower-bound thresholds per use, the minimum sample and the interval (D-9)."""

    hard_filter: FiniteFloat = Field(default=0.95, gt=0.0, le=1.0)
    pseudo_label: FiniteFloat = Field(default=0.85, gt=0.0, le=1.0)
    soft_boost: FiniteFloat = Field(default=0.80, gt=0.0, le=1.0)
    min_n: int = Field(default=20, ge=1)
    confidence: FiniteFloat = 0.95

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not self.soft_boost <= self.pseudo_label <= self.hard_filter:
            raise ValueError("need soft_boost <= pseudo_label <= hard_filter")
        if self.confidence != 0.95:
            raise ValueError("only the 95 % interval (z = 1.959964) is implemented")
        return self


def _tier_of_value(value: float, thresholds: TrustThresholds) -> TrustUse:
    if value + _TRUST_EPS >= thresholds.hard_filter:
        return TrustUse.hard_filter
    if value + _TRUST_EPS >= thresholds.pseudo_label:
        return TrustUse.pseudo_label
    if value + _TRUST_EPS >= thresholds.soft_boost:
        return TrustUse.soft_boost
    return TrustUse.audit_only


def trust_tier(value: float, n: int, thresholds: TrustThresholds) -> TrustUse:
    """Tier of a lower bound ``value`` measured on ``n`` units; fewer than ``min_n`` units is
    ``audit_only`` whatever the value."""
    if n < thresholds.min_n:
        return TrustUse.audit_only
    return _tier_of_value(value, thresholds)


class TrustCell(_ERModel):
    """``successes`` of ``n`` units, the Wilson lower bound (4 decimals) and the allowed uses.

    ``allowed_uses`` must be the cumulative set of one tier; the policy re-derives which tier.
    """

    n: int = Field(ge=0)
    successes: int = Field(ge=0)
    wilson_lower: FiniteFloat = Field(ge=0.0, le=1.0)
    allowed_uses: tuple[TrustUse, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.successes > self.n:
            raise ValueError("successes must not exceed n")
        if abs(self.wilson_lower - wilson_lower(self.successes, self.n)) > _WILSON_TOLERANCE:
            raise ValueError(
                f"wilson_lower {self.wilson_lower} does not match {self.successes} of {self.n}"
            )
        if frozenset(self.allowed_uses) not in {frozenset(t.allowed_uses()) for t in TrustUse} or (
            len(set(self.allowed_uses)) != len(self.allowed_uses)
        ):
            raise ValueError("allowed_uses must be the cumulative set of exactly one tier")
        return self


class TrustStratum(TrustCell):
    """A cell of one stratum, e.g. ``dimension: scenario, value: stack``."""

    dimension: TrustDimension
    value: NonEmptyStr


class TrustCapability(_ERModel):
    """One capability: its metric id, the default cell and the cells per stratum."""

    metric: NonEmptyStr
    default: TrustCell
    strata: tuple[TrustStratum, ...] = ()


def default_trust_tier(
    n: int, successes: int, strata: Sequence[TrustStratum], thresholds: TrustThresholds
) -> TrustUse:
    """Tier for consumers that do not know the stratum (ADR-0023 D-9).

    The tier of the overall Wilson lower bound, capped by the worst stratum of
    :data:`TRUST_DEFAULT_CAP_DIMENSIONS` with ``n >= min_n``: that stratum's POINT estimate (not
    its lower bound, which is limited by its small ``n``) is read like a lower bound, so a rate
    below 0.80 caps the default at ``audit_only``, below 0.85 at ``soft_boost``, below 0.95 at
    ``pseudo_label``. A cap never raises the tier.
    """
    tier = trust_tier(wilson_lower(successes, n), n, thresholds)
    for stratum in strata:
        if stratum.dimension in TRUST_DEFAULT_CAP_DIMENSIONS and stratum.n >= thresholds.min_n:
            cap = _tier_of_value(stratum.successes / stratum.n, thresholds)
            if cap.rank < tier.rank:
                tier = cap
    return tier


_AUDIT_ONLY: Final[tuple[TrustUse, ...]] = (TrustUse.audit_only,)


class TrustPolicy(_ERModel):
    """The trust policy file (``configs/pipeline/er/trust_policy.yaml``, ADR-0023 D-9).

    Validation re-derives every ``wilson_lower`` and ``allowed_uses`` from ``n`` and ``successes``
    (strata by the stratum rule, ``default`` by :func:`default_trust_tier`), so a hand-edited
    file cannot grant a use the numbers do not support. ``version == 0`` or a missing file
    (:meth:`fail_closed`) means every capability is ``audit_only``. The loader lives with each
    consumer; this model and :func:`wilson_lower` live in L1 so L4 does not import L3.
    """

    version: int = Field(ge=0)
    model: NonEmptyStr
    partitions: tuple[Annotated[str, StringConstraints(pattern=PARTITION_ID_PATTERN)], ...]
    thresholds: TrustThresholds
    capabilities: dict[str, TrustCapability]

    @field_validator("capabilities")
    @classmethod
    def _known_capabilities(cls, value: dict[str, TrustCapability]) -> dict[str, TrustCapability]:
        unknown = sorted(set(value) - set(TRUST_CAPABILITIES))
        if unknown:
            raise ValueError(f"unknown capability: {unknown}")
        return value

    @model_validator(mode="after")
    def _derived_values_match(self) -> Self:
        for name, cap in self.capabilities.items():
            seen: set[tuple[str, str]] = set()
            for s in cap.strata:
                key = (s.dimension, s.value)
                if key in seen:
                    raise ValueError(f"{name}: duplicate stratum {key}")
                seen.add(key)
                expected = trust_tier(wilson_lower(s.successes, s.n), s.n, self.thresholds)
                if set(s.allowed_uses) != set(expected.allowed_uses()):
                    raise ValueError(
                        f"{name}: stratum {key} allowed_uses must be tier {expected.value}"
                    )
            d = cap.default
            expected = default_trust_tier(d.n, d.successes, cap.strata, self.thresholds)
            if set(d.allowed_uses) != set(expected.allowed_uses()):
                raise ValueError(f"{name}: default allowed_uses must be tier {expected.value}")
        return self

    @classmethod
    def fail_closed(cls) -> TrustPolicy:
        """The policy of a missing file: nothing is measured, everything is ``audit_only``."""
        return cls(
            version=0,
            model=ER_MODEL_ID,
            partitions=(),
            thresholds=TrustThresholds(),
            capabilities={},
        )

    def uses_for(
        self, capability: str, *, dimension: str | None = None, value: str | None = None
    ) -> tuple[TrustUse, ...]:
        """Allowed uses (best first) of ``capability``, for a stratum or by the default rule.

        No ``dimension`` / ``value``: the stratum-agnostic default. With both: the stratum rule;
        an unmeasured stratum, an unmeasured capability and ``version == 0`` give ``audit_only``.
        Raises ``ValueError`` for an unknown capability or dimension, or only one of the two.
        """
        if capability not in TRUST_CAPABILITIES:
            raise ValueError(f"unknown capability {capability!r}")
        if (dimension is None) != (value is None):
            raise ValueError("dimension and value go together")
        if dimension is not None and dimension not in TRUST_DIMENSIONS:
            raise ValueError(f"unknown dimension {dimension!r}")
        cap = self.capabilities.get(capability)
        if self.version == 0 or cap is None:
            return _AUDIT_ONLY
        if dimension is None:
            return cap.default.allowed_uses
        for stratum in cap.strata:
            if stratum.dimension == dimension and stratum.value == value:
                return stratum.allowed_uses
        return _AUDIT_ONLY

    def allows(
        self,
        use: TrustUse,
        capability: str,
        *,
        dimension: str | None = None,
        value: str | None = None,
    ) -> bool:
        """Whether ``use`` is among :meth:`uses_for`."""
        return use in self.uses_for(capability, dimension=dimension, value=value)


# ===================================================== canonical files of the conditional waves
class _CanonicalFile(_ERModel):
    """Base of a lake file that is stored as canonical bytes (ADR-0023 D-5 rules, addendum A-20).

    UTF-8 JSON, sorted keys, ``(",", ":")`` separators, no NaN, one trailing newline, no
    timestamps, paths or secrets. The JSON key of the ``*_schema`` field is ``schema``. A rewrite of
    the same content is byte-identical, so :meth:`sha256` is a stable digest.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.model_dump(mode="json", by_alias=True)) + b"\n"

    def sha256(self) -> str:
        """Hex digest of :meth:`canonical_bytes`."""
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_canonical_bytes(cls, data: bytes) -> Self:
        """Parse a file; ``ValueError`` unless ``data`` is exactly the canonical bytes."""
        record = cls.model_validate(json.loads(data.decode("utf-8")))
        if record.canonical_bytes() != data:
            raise ValueError("bytes are not canonical (sorted keys, compact, one newline)")
        return record


# ----------------------------------------------------------------------------------- ER plans (E2)
AgentRobotModel = Literal["franka_panda", "ur5e_2f85"]
AgentObjectShape = Literal["box", "cylinder", "sphere", "capsule", "ellipsoid"]
AgentOutcomeFilter = Literal["success", "failure", "slip", "drop", "collision", "timeout"]
AgentControllerStyle = Literal["cautious", "nominal", "aggressive"]
ER_PLAN_EXEC_SCHEMA: Final = "er-plan-exec-v1"
ER_PLAN_SCHEMA: Final = "er-plan-v2"
ER_PLAN_MAX_VIA: Final[int] = 4
ER_PLAN_MAX_RADIUS_M: Final[float] = 2.0
"""Every plan point lies within this distance (m, frame ``world``) of the world origin."""

_PLAN_WAYPOINT_SOURCE: Final[str] = r"^(traj_step:[0-9]+|point_named)$"
_NonNegFloat = Annotated[FiniteFloat, Field(ge=0.0)]


def _checked_xy(value: tuple[float, float]) -> tuple[float, float]:
    # ``c + 0.0`` turns -0.0 into 0.0 so that equal plans have equal canonical bytes
    x, y = value[0] + 0.0, value[1] + 0.0
    if math.hypot(x, y) > ER_PLAN_MAX_RADIUS_M:
        raise ValueError(f"point must lie within {ER_PLAN_MAX_RADIUS_M} m of the world origin")
    return (x, y)


PlanXY = Annotated[tuple[FiniteFloat, FiniteFloat], AfterValidator(_checked_xy)]
"""``(x, y)`` in metres, frame ``world``, within :data:`ER_PLAN_MAX_RADIUS_M` of the origin."""


class ERPlanExec(_ERModel):
    """The only plan content that enters ``controller_params`` and the reproducibility tuple.

    ``pick_xy_m`` and ``place_xy_m`` are table-plane positions in the world frame (``place_xy_m``
    is ``null`` for ``cluttered_pick``); ``via_xy_m`` holds at most :data:`ER_PLAN_MAX_VIA`
    intermediate points. JSON key of ``plan_schema``: ``schema``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    plan_schema: Literal["er-plan-exec-v1"] = Field(default=ER_PLAN_EXEC_SCHEMA, alias="schema")
    pick_xy_m: PlanXY
    place_xy_m: PlanXY | None = None
    via_xy_m: tuple[PlanXY, ...] = Field(default=(), max_length=ER_PLAN_MAX_VIA)


def plan_exec_sha256(plan: ERPlanExec) -> str:
    """sha256 of the canonical JSON of ``plan`` (:func:`canonical_json_bytes`, no newline)."""
    return hashlib.sha256(
        canonical_json_bytes(plan.model_dump(mode="json", by_alias=True))
    ).hexdigest()


class ERPlanRejectReason(StrEnum):
    """Why the plan stage rejected an episode slot (ADR-0023 addendum A-20, A-22)."""

    no_valid_trajectory = "no_valid_trajectory"
    too_few_steps = "too_few_steps"
    depth_invalid = "depth_invalid"
    outside_workspace = "outside_workspace"
    ik_unreachable = "ik_unreachable"
    path_blocked = "path_blocked"


class ERPlanWaypoint(_ERModel):
    """One lifted waypoint: where it came from, its pixel, depth and world position.

    ``pixel`` is ``(u, v)`` of the stored frame (``v`` is the row); ``depth_mm`` and
    ``xyz_world_m`` are ``null`` when the depth at the pixel is invalid.
    """

    index: int = Field(ge=0)
    kind: Literal["pick", "via", "place"]
    source: str = Field(pattern=_PLAN_WAYPOINT_SOURCE)
    pixel: tuple[_NonNegFloat, _NonNegFloat]
    depth_mm: Annotated[FiniteFloat, Field(gt=0.0)] | None = None
    xyz_world_m: tuple[FiniteFloat, FiniteFloat, FiniteFloat] | None = None


class ERPlanCheck(_ERModel):
    """One blocking check with its outcome and its number (``null`` if it has none)."""

    name: NonEmptyStr
    passed: bool
    value: FiniteFloat | None = None


class ERPlanDiagnostics(_ERModel):
    """Recorded against the true target position; never blocking (ADR-0023 addendum A-20)."""

    pick_on_target: bool | None = None
    place_in_target_region: bool | None = None
    pick_nearest_entity: NonEmptyStr | None = None
    pick_xy_error_m: _NonNegFloat | None = None


class ERPlanRecord(_CanonicalFile):
    """``er-plan-v2``: one lifted ER plan of an episode slot, accepted or rejected.

    The record binds to its slot by ``episode_id`` plus the two digests of the Pass 0 scene facts
    that the plan was lifted from (``slot_key_sha256`` and ``mjcf_sha256``, the fields of
    ``sim/_pass0/facts.py`` ``SceneFacts``; ADR-0023 addendum P7-RV3a): a plan lifted for one layout
    never runs on a changed scene, and a record without them (``er-plan-v1``) is refused. Both are
    required, with no default.

    ``er_item_ids`` and ``er_request_sha256s`` are parallel (the ``ERRecordItem`` ids and request
    keys of the paid requests behind the plan, in the same partition ``er_partition_id``).
    ``image_size`` is ``(width, height)``. An accepted record has ``exec``, every check passed, no
    ``reject_reason``, one ``pick`` waypoint with depth and world position everywhere, and a
    ``place`` waypoint exactly when ``exec.place_xy_m`` is set; a ``cluttered_pick`` plan has no
    place point. A rejected record has a ``reject_reason`` and no ``exec``. Canonical bytes as
    :class:`_CanonicalFile`; the JSON key of ``plan_schema`` is ``schema``.
    """

    plan_schema: Literal["er-plan-v2"] = Field(default=ER_PLAN_SCHEMA, alias="schema")
    episode_id: UlidStr
    slot_key_sha256: Sha256Hex
    mjcf_sha256: Sha256Hex
    robot_model: NonEmptyStr
    task_type: MediaTaskType
    target_shape: AgentObjectShape
    camera: NonEmptyStr
    image_size: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]]
    status: Literal["accepted", "rejected"]
    reject_reason: ERPlanRejectReason | None = None
    waypoints: tuple[ERPlanWaypoint, ...] = ()
    checks: tuple[ERPlanCheck, ...] = ()
    diagnostics: ERPlanDiagnostics = ERPlanDiagnostics()
    exec: ERPlanExec | None = None
    er_partition_id: str = Field(pattern=PARTITION_ID_PATTERN)
    er_item_ids: tuple[Annotated[str, Field(pattern=_ITEM_ID_PATTERN)], ...] = ()
    er_request_sha256s: tuple[Sha256Hex, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if [w.index for w in self.waypoints] != list(range(len(self.waypoints))):
            raise ValueError("waypoint indices must be 0, 1, 2, ... in order")
        names = [c.name for c in self.checks]
        if len(set(names)) != len(names):
            raise ValueError("check names must be unique")
        if len(self.er_item_ids) != len(self.er_request_sha256s):
            raise ValueError("er_item_ids and er_request_sha256s are parallel lists")
        if self.status == "rejected":
            if self.reject_reason is None:
                raise ValueError("a rejected plan needs a reject_reason")
            if self.exec is not None:
                raise ValueError("a rejected plan has no exec")
            return self
        if self.reject_reason is not None:
            raise ValueError("an accepted plan has no reject_reason")
        if self.exec is None:
            raise ValueError("an accepted plan needs exec")
        if not all(c.passed for c in self.checks):
            raise ValueError("an accepted plan has no failed check")
        if self.task_type == "cluttered_pick" and self.exec.place_xy_m is not None:
            raise ValueError("a cluttered_pick plan has no place point")
        if sum(1 for w in self.waypoints if w.kind == "pick") != 1:
            raise ValueError("an accepted plan has exactly one pick waypoint")
        if any(w.depth_mm is None or w.xyz_world_m is None for w in self.waypoints):
            raise ValueError("an accepted plan has depth and world position at every waypoint")
        if any(w.kind == "place" for w in self.waypoints) != (self.exec.place_xy_m is not None):
            raise ValueError("a place waypoint exists exactly when exec.place_xy_m is set")
        return self


# -------------------------------------------------------------- agent tools (E1, function calls)
ER_AGENT_MAX_TOP_K: Final[int] = 5
ER_AGENT_TEXT_MAX_CHARS: Final[int] = 200
ER_AGENT_REF_MAX_CHARS: Final[int] = 128

_AgentText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=ER_AGENT_TEXT_MAX_CHARS),
]
_AgentRef = Annotated[str, StringConstraints(min_length=1, max_length=ER_AGENT_REF_MAX_CHARS)]


def _first_seen[T](values: tuple[T, ...]) -> tuple[T, ...]:
    return tuple(dict.fromkeys(values))  # no uniqueItems reliance (the schema does not send it)


class SearchPastCasesArgs(_ERModel):
    """``search_past_cases``: past simulated cases by text and facets (one result per episode).

    ``outcome = failure`` is any failure kind; the plan is built directly (no router).
    """

    text: _AgentText | None = Field(default=None, description="optional free-text query")
    robot_model: AgentRobotModel | None = None
    task_type: MediaTaskType | None = None
    object_shape: AgentObjectShape | None = None
    outcome: AgentOutcomeFilter | None = None
    top_k: int = Field(default=3, ge=1, le=ER_AGENT_MAX_TOP_K, description="results, 1 to 5")


class SimilarToCurrentArgs(_ERModel):
    """``similar_to_current``: variation search from a case returned earlier in the same run.

    ``reference`` must be a ``case_id`` that an earlier tool result of this run returned (closed
    reference). ``keep`` and ``vary`` are variation axes (ADR-0021); ``outcome`` is the outcome
    relation to the reference (``same``, ``opposite``, ``any``; ``null`` means ``any``).
    """

    reference: _AgentRef = Field(description="a case_id returned earlier in this run")
    keep: tuple[VariationAxis, ...] = Field(default=(), max_length=len(VariationAxis))
    vary: tuple[VariationAxis, ...] = Field(default=(), max_length=len(VariationAxis))
    outcome: OutcomeRelation | None = None
    top_k: int = Field(default=3, ge=1, le=ER_AGENT_MAX_TOP_K, description="results, 1 to 5")

    @field_validator("keep", "vary")
    @classmethod
    def _unique_axes(cls, value: tuple[VariationAxis, ...]) -> tuple[VariationAxis, ...]:
        return _first_seen(value)


class OutcomeStatsArgs(_ERModel):
    """``outcome_stats``: catalog aggregate over the cases that match every given field."""

    task_type: MediaTaskType | None = None
    object_shape: AgentObjectShape | None = None
    material_class: MediaMaterial | None = None
    controller_style: AgentControllerStyle | None = None
    robot_model: AgentRobotModel | None = None


class GetEpisodeFactsArgs(_ERModel):
    """``get_episode_facts``: facts of an episode id returned earlier in the same run."""

    episode_id: UlidStr = Field(description="an episode_id returned earlier in this run")


class RunAttemptArgs(_ERModel):
    """``run_attempt``: the four knobs of the scripted controller.

    The bounds equal those of ``ControllerParams`` (``sim/controllers/base.py``); a unit test
    compares them. A knob that does not apply to the task is accepted and has no effect.
    """

    grasp_strength: FiniteFloat = Field(ge=0.0, le=1.0, description="gripper command, 0 to 1")
    approach_speed_mps: FiniteFloat = Field(
        ge=0.05, le=1.0, description="approach speed in metres per second"
    )
    lift_speed_mps: FiniteFloat = Field(
        ge=0.02, le=1.0, description="lift speed in metres per second"
    )
    ik_gain_per_sec: FiniteFloat = Field(ge=1.0, le=30.0, description="inverse-kinematics gain")


class FinishArgs(_ERModel):
    """``finish``: end the episode and name the attempt to count.

    ``attempt_index`` is the attempt number used in the frame labels ``A<k>F<j>`` (the loop owns
    the numbering; the trace stores the same number); ``null`` counts the last attempt.
    """

    attempt_index: int | None = Field(default=None, ge=0, description="attempt to count, or null")


AGENT_SEARCH_TOOL_NAMES: Final[tuple[str, ...]] = (
    "search_past_cases",
    "similar_to_current",
    "outcome_stats",
    "get_episode_facts",
)
"""The read-only RoboSearch tools (arm ``t`` only)."""
AGENT_ACTION_TOOL_NAMES: Final[tuple[str, ...]] = ("run_attempt", "finish")
"""The tools of both arms."""
AGENT_TOOL_ARG_MODELS: Final[Mapping[str, type[BaseModel]]] = types.MappingProxyType(
    {
        "search_past_cases": SearchPastCasesArgs,
        "similar_to_current": SimilarToCurrentArgs,
        "outcome_stats": OutcomeStatsArgs,
        "get_episode_facts": GetEpisodeFactsArgs,
        "run_attempt": RunAttemptArgs,
        "finish": FinishArgs,
    }
)
"""Argument model by tool name: the JSON-schema source of the function declarations
(:func:`gemini_response_schema`) and of their ``schema_sha256``."""


# ------------------------------------------------------------------------------ agent trace (E1)
ER_AGENT_TRACE_SCHEMA: Final = "er-agent-trace-v1"
_AGENT_TASK_ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
AgentArm = Literal["n", "t"]
AgentEndedBy = Literal["finish", "step_cap", "attempt_cap_forced", "no_attempt"]


class ERAgentToolCallRecord(_ERModel):
    """A function call of the model: the name and the canonical JSON of its arguments."""

    name: NonEmptyStr
    arguments_json: str

    @field_validator("arguments_json")
    @classmethod
    def _canonical_object(cls, value: str) -> str:
        try:
            parsed: object = json.loads(value, parse_constant=_reject_constant)
        except ValueError as exc:
            raise ValueError(f"arguments_json is not finite JSON: {exc}") from None
        if not isinstance(parsed, dict):
            raise ValueError("arguments_json must be a JSON object")
        if canonical_json_bytes(cast("dict[str, object]", parsed)).decode("utf-8") != value:
            raise ValueError("arguments_json must be canonical JSON (sorted keys, compact)")
        return value


class ERAgentTurnRecord(_ERModel):
    """One model turn: request and response identity, the call it made and the result it got.

    ``status`` follows :class:`ERRecordItem`: ``ok`` = the model made one valid known call;
    ``failed`` = ``error_class`` says why (``invalid_output``: no call, unknown tool or arguments
    that fail validation; the raw text is kept). ``tool_result_text`` is what the loop answered
    (the error text for a failed turn). ``thought_signature`` is opaque and stored unchanged.
    """

    index: int = Field(ge=0)
    request_sha256: Sha256Hex
    response_sha256: Sha256Hex | None = None
    response_text: str | None = None
    thought_signature: str | None = None
    tool_call: ERAgentToolCallRecord | None = None
    tool_result_text: str | None = None
    status: Literal["ok", "failed"]
    error_class: ERErrorClass | None = None
    usage: ERUsage | None = None
    served_model_version: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.response_text is None) != (self.response_sha256 is None):
            raise ValueError("response_text and response_sha256 go together")
        if self.response_text is not None and (
            hashlib.sha256(self.response_text.encode("utf-8")).hexdigest() != self.response_sha256
        ):
            raise ValueError("response_sha256 is not the sha256 of response_text")
        if self.status == "failed":
            if self.error_class is None:
                raise ValueError("a failed turn needs an error_class")
            return self
        if self.error_class is not None:
            raise ValueError("an ok turn has no error_class")
        if self.tool_call is None:
            raise ValueError("an ok turn made a call")
        args_model = AGENT_TOOL_ARG_MODELS.get(self.tool_call.name)
        if args_model is None:
            raise ValueError(f"an ok turn calls one of {sorted(AGENT_TOOL_ARG_MODELS)}")
        args_model.model_validate_json(self.tool_call.arguments_json)
        return self


class ERAgentAttemptRecord(_ERModel):
    """One attempt: its knobs, key and the frames sent (times are stored values, invariant 2)."""

    index: int = Field(ge=0)
    args: RunAttemptArgs
    attempt_key: Sha256Hex
    frame_times_sec: tuple[_NonNegFloat, ...]
    frame_sha256s: tuple[Sha256Hex, ...]

    @model_validator(mode="after")
    def _frames_match(self) -> Self:
        if len(self.frame_times_sec) != len(self.frame_sha256s):
            raise ValueError("frame_times_sec and frame_sha256s are parallel lists")
        times = self.frame_times_sec
        if any(b < a for a, b in itertools.pairwise(times)):
            raise ValueError("frame_times_sec must not decrease")
        return self


class ERAgentFinal(_ERModel):
    """How the episode ended and which attempt counts (``null`` only without any attempt)."""

    finish_attempt_index: int | None = Field(default=None, ge=0)
    ended_by: AgentEndedBy


class ERAttemptOutcome(_ERModel):
    """The sealed physics outcome of an attempt (never in any request; ADR-0023 addendum A-21)."""

    task_success: bool
    failure_mode: FailureMode
    duration_sec: Annotated[FiniteFloat, Field(gt=0.0)]


class ERAgentReveal(ERAttemptOutcome):
    """:class:`ERAttemptOutcome` of the attempt numbered ``attempt_index``."""

    attempt_index: int = Field(ge=0)


class ERAgentTraceRecord(_CanonicalFile):
    """``er-agent-trace-v1``: one agent episode (``agent/<partition_id>/<task_id>__<arm>.json``).

    ``reveal`` is ``null`` until the harness adds the sealed outcomes after the run; it then
    lists exactly the attempts. Turn indices run 0, 1, 2, ...; attempt indices are consecutive.
    No timestamps, paths or secrets. Canonical bytes as :class:`_CanonicalFile`; the JSON key of
    ``trace_schema`` is ``schema``.
    """

    trace_schema: Literal["er-agent-trace-v1"] = Field(
        default=ER_AGENT_TRACE_SCHEMA, alias="schema"
    )
    task_id: str = Field(pattern=_AGENT_TASK_ID_PATTERN)
    arm: AgentArm
    partition: ERPartition
    turns: tuple[ERAgentTurnRecord, ...] = Field(min_length=1)
    attempts: tuple[ERAgentAttemptRecord, ...] = ()
    final: ERAgentFinal
    reveal: tuple[ERAgentReveal, ...] | None = None

    @field_validator("task_id")
    @classmethod
    def _no_separator(cls, value: str) -> str:
        if "__" in value:
            raise ValueError("task_id must not contain '__' (the file name separator)")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if [t.index for t in self.turns] != list(range(len(self.turns))):
            raise ValueError("turn indices must be 0, 1, 2, ... in order")
        indices = [a.index for a in self.attempts]
        if indices and indices != list(range(indices[0], indices[0] + len(indices))):
            raise ValueError("attempt indices must be consecutive")
        chosen = self.final.finish_attempt_index
        if chosen is None:
            if self.attempts:
                raise ValueError("finish_attempt_index is null only without attempts")
        elif chosen not in indices:
            raise ValueError("finish_attempt_index must name an attempt")
        if self.final.ended_by == "no_attempt" and chosen is not None:
            raise ValueError("ended_by no_attempt has no finish_attempt_index")
        if self.final.ended_by == "finish":
            last = self.turns[-1].tool_call
            if last is None or last.name != "finish":
                raise ValueError("ended_by finish needs a last turn that calls finish")
        if self.reveal is not None and [r.attempt_index for r in self.reveal] != indices:
            raise ValueError("reveal must list exactly the attempts, in order")
        return self
