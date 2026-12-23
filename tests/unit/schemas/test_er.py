"""Embodied-reasoning (ER) L1 contracts (ADR-0023 D-1, D-2, D-5, D-9, D-11).

Covers the answer models, both box layouts, range guards, the Gemini-compatible JSON schema
helper, the response parser, partition ids, ``ERRecord`` canonical bytes, the Wilson helper and
the trust policy (derived tiers, ``min_n``, the stratum-agnostic default, fail closed). The
contract fixtures live in ``tests/fixtures/er/`` (hand-curated, see its README).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from robosearch.schemas import (
    ER_ANSWER_MODELS,
    ER_COORD_MAX,
    ER_MAX_BOXES,
    ER_MAX_COUNT,
    ER_MAX_COUNT_LABELS,
    ER_MAX_POINTS,
    ER_MAX_TRAJECTORY_STEPS,
    ER_MODEL_ID,
    ER_RECORD_SCHEMA,
    FRAME_LABEL_PATTERN,
    GEMINI_SCHEMA_KEYWORDS,
    MAX_RATIONALE_WORDS,
    MEDIA_ENVIRONMENT_PARTS,
    MEDIA_FAILURE_KINDS,
    MEDIA_MATERIALS,
    MEDIA_MAX_OBJECTS,
    MEDIA_MAX_VISIBLE_EVENTS,
    MEDIA_OUTCOMES,
    MEDIA_ROBOT_MODELS,
    MEDIA_SHAPES,
    MEDIA_TASK_TYPES,
    MEDIA_VISIBLE_EVENTS,
    PARTITION_ID_PATTERN,
    THINKING_LEVELS,
    TRUST_CAPABILITIES,
    TRUST_DEFAULT_CAP_DIMENSIONS,
    TRUST_DIMENSIONS,
    WILSON_Z_95,
    ERBox,
    ERBoxList,
    ERCaptionAnswer,
    ERCount,
    ERCounterfactualAnswer,
    ERErrorClass,
    ERFrameRef,
    ERJudgeAnswer,
    ERMoment,
    EROutcome,
    ERPartition,
    ERPoint,
    ERPointList,
    ERProgress,
    ERProgressAnswer,
    ERRecord,
    ERRecordItem,
    ERTemporalAnswer,
    ERTrajectory,
    ERTrajectoryStep,
    ERUsage,
    MediaObject,
    MediaQueryParse,
    PhysicsEventType,
    StructuredOutputError,
    TrustCell,
    TrustPolicy,
    TrustStratum,
    TrustThresholds,
    TrustUse,
    canonical_json_bytes,
    default_trust_tier,
    er_model_slug,
    er_options,
    er_schemas_sha256,
    gemini_response_schema,
    parse_er_json,
    parse_partition_id,
    trust_tier,
    wilson_lower,
)
from tests import fixture_support as fs

pytestmark = pytest.mark.unit

ER_FIXTURES = fs.FIXTURE_ROOT / "er"
REPO = Path(__file__).resolve().parents[3]
ULID = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
SHA_A = hashlib.sha256(b"request").hexdigest()


def _schema(model: type[BaseModel]) -> dict[str, Any]:
    return cast("dict[str, Any]", gemini_response_schema(model))


def _bad(model: type[BaseModel], data: Any) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(data)


# ============================================================================ points
def test_point_valid_and_pixel_mapping() -> None:
    p = ERPoint(y=500, x=250, label="red cube")
    assert (p.y, p.x, p.label) == (500, 250, "red cube")
    # u = x / 1000 * W, v = y / 1000 * H (v is the row), ADR-0023 D-2
    assert p.to_pixel(320, 240) == pytest.approx((80.0, 120.0))
    assert ERPoint(y=0, x=0, label="a").to_pixel(320, 240) == (0.0, 0.0)
    assert ERPoint(y=1000, x=1000, label="a").to_pixel(320, 240) == (320.0, 240.0)


def test_point_documented_form_equals_canonical_form() -> None:
    documented = ERPoint.model_validate({"point": [500, 250], "label": "red cube"})
    assert documented == ERPoint(y=500, x=250, label="red cube")
    assert documented.model_dump() == {"y": 500, "x": 250, "label": "red cube"}


@pytest.mark.parametrize(
    "data",
    [
        {"y": 1001, "x": 0, "label": "a"},
        {"y": 0, "x": -1, "label": "a"},
        {"y": 5.5, "x": 1, "label": "a"},  # no silent rounding
        {"y": 1, "x": 1, "label": ""},
        {"y": 1, "x": 1, "label": "   "},
        {"y": 1, "x": 1},
        {"y": 1, "x": 1, "label": "a", "extra": 1},
        {"point": [1001, 5], "label": "a"},
        {"point": [1], "label": "a"},
        {"point": [1, 2, 3], "label": "a"},
        {"point": "12", "label": "a"},
        {"point": [1, 2], "y": 1, "label": "a"},
    ],
)
def test_point_rejects(data: dict[str, Any]) -> None:
    _bad(ERPoint, data)


def test_models_are_frozen() -> None:
    p = ERPoint(y=1, x=2, label="a")
    with pytest.raises(ValidationError):
        p.y = 3  # type: ignore[misc]


# ============================================================================ boxes
def test_box_both_layouts_give_one_model() -> None:
    a = ERBox(y=100, x=200, y2=300, x2=400, label="cube")
    b = ERBox.model_validate({"box_2d": [100, 200, 300, 400], "label": "cube"})
    assert a == b  # box_2d = [ymin, xmin, ymax, xmax]
    assert b.model_dump() == {"y": 100, "x": 200, "y2": 300, "x2": 400, "label": "cube"}
    assert a.to_pixel_box(320, 240) == pytest.approx((64.0, 24.0, 128.0, 72.0))  # u0 v0 u1 v1


def test_box_degenerate_is_allowed_swapped_is_not() -> None:
    assert ERBox(y=5, x=5, y2=5, x2=5, label="dot").y2 == 5
    _bad(ERBox, {"y": 400, "x": 0, "y2": 100, "x2": 10, "label": "a"})
    _bad(ERBox, {"y": 0, "x": 400, "y2": 10, "x2": 100, "label": "a"})
    _bad(ERBox, {"box_2d": [400, 200, 100, 400], "label": "a"})  # ymin > ymax
    _bad(ERBox, {"box_2d": [100, 400, 300, 200], "label": "a"})  # xmin > xmax


@pytest.mark.parametrize(
    "data",
    [
        {"y": 0, "x": 0, "y2": 1001, "x2": 5, "label": "a"},
        {"y": -1, "x": 0, "y2": 5, "x2": 5, "label": "a"},
        {"box_2d": [0, 0, 5, 1200], "label": "a"},
        {"box_2d": [0, 0, 5], "label": "a"},
        {"box_2d": [0, 0, 5, 5, 5], "label": "a"},
        {"box_2d": [0, 0, 5, 5], "y": 0, "label": "a"},
        {"box_2d": [0, 0, 5, 5], "label": ""},
        {"y": 0, "x": 0, "y2": 5, "x2": 5},
        {"y": 0, "x": 0, "y2": 5, "label": "a"},
    ],
)
def test_box_rejects(data: dict[str, Any]) -> None:
    _bad(ERBox, data)


# ============================================================================ lists, trajectory
def test_point_list_accepts_documented_bare_list_and_wrapper() -> None:
    bare = ERPointList.model_validate([{"point": [10, 20], "label": "a"}])
    wrapped = ERPointList.model_validate({"items": [{"y": 10, "x": 20, "label": "a"}]})
    assert bare == wrapped
    assert ERPointList.model_validate([]).items == ()  # an empty list is a legal refusal


def test_list_sizes_are_enforced_in_code() -> None:
    pt = {"y": 1, "x": 1, "label": "a"}
    bx = {"y": 1, "x": 1, "y2": 2, "x2": 2, "label": "a"}
    assert len(ERPointList.model_validate([pt] * ER_MAX_POINTS).items) == ER_MAX_POINTS
    _bad(ERPointList, [pt] * (ER_MAX_POINTS + 1))
    assert len(ERBoxList.model_validate([bx] * ER_MAX_BOXES).items) == ER_MAX_BOXES
    _bad(ERBoxList, [bx] * (ER_MAX_BOXES + 1))
    step = {"step": 1, "y": 1, "x": 1, "action": "move"}
    ERTrajectory.model_validate({"steps": [step] * ER_MAX_TRAJECTORY_STEPS})
    _bad(ERTrajectory, {"steps": [step] * (ER_MAX_TRAJECTORY_STEPS + 1)})


def test_trajectory_step_forms_and_ranges() -> None:
    a = ERTrajectoryStep(step=1, y=500, x=300, action="approach the box")
    b = ERTrajectoryStep.model_validate(
        {"step": 1, "point": [500, 300], "action": "approach the box"}
    )
    assert a == b
    _bad(ERTrajectoryStep, {"step": 1, "y": 1001, "x": 3, "action": "a"})
    _bad(ERTrajectoryStep, {"step": 1, "y": 1, "x": 3, "action": ""})
    _bad(ERTrajectoryStep, {"step": -1, "y": 1, "x": 3, "action": "a"})
    # the documented list form: [{"point": [y, x], "label": "1"}] is NOT a trajectory step
    _bad(ERTrajectoryStep, {"point": [1, 2], "label": "1"})


def test_count() -> None:
    assert ERCount(count=0).labels == ()
    assert ERCount(count=ER_MAX_COUNT, labels=("a",) * ER_MAX_COUNT_LABELS).count == ER_MAX_COUNT
    _bad(ERCount, {"count": -1})
    _bad(ERCount, {"count": ER_MAX_COUNT + 1})
    _bad(ERCount, {"count": 3, "labels": ["a"] * (ER_MAX_COUNT_LABELS + 1)})
    _bad(ERCount, {"count": 2.5})


# ============================================================================ temporal answers
def test_outcome_vocabulary_is_closed() -> None:
    assert {o.value for o in EROutcome} == {
        "success",
        "object_dropped",
        "object_toppled",
        "collision",
        "not_completed",
        "unclear",
    }


def test_moment_requires_the_key_and_a_finite_nonnegative_value() -> None:
    assert ERMoment(completion_time_seconds=3.5).completion_time_seconds == 3.5
    assert ERMoment(completion_time_seconds=None).completion_time_seconds is None
    _bad(ERMoment, {})
    _bad(ERMoment, {"completion_time_seconds": -0.1})
    _bad(ERMoment, {"completion_time_seconds": math.nan})
    _bad(ERMoment, {"completion_time_seconds": math.inf})
    _bad(ERMoment, {"completion_time_seconds": "soon"})


def test_temporal_answer_labels_or_null() -> None:
    a = ERTemporalAnswer(completion_frame="F07", failure_frame=None, outcome=EROutcome.success)
    assert a.completion_frame == "F07" and a.failure_frame is None
    n = ERTemporalAnswer.model_validate(
        {"completion_frame": None, "failure_frame": None, "outcome": "unclear"}
    )
    assert n.outcome is EROutcome.unclear
    assert re.fullmatch(FRAME_LABEL_PATTERN, "F00") and not re.fullmatch(FRAME_LABEL_PATTERN, "F0")
    for bad_label in ("F7", "f07", "F123", "frame 7", "7", "", "F07T"):
        _bad(
            ERTemporalAnswer,
            {"completion_frame": bad_label, "failure_frame": None, "outcome": "success"},
        )
    _bad(ERTemporalAnswer, {"completion_frame": None, "failure_frame": None, "outcome": "won"})
    _bad(ERTemporalAnswer, {"completion_frame": None, "outcome": "success"})  # key required


def test_progress_enum_and_answer() -> None:
    assert [p.value for p in ERProgress] == ["0-20", "20-40", "40-60", "60-80", "80-100"]
    assert [p.bucket_index for p in ERProgress] == [0, 1, 2, 3, 4]
    assert ERProgress.from_index(3) is ERProgress("60-80")
    with pytest.raises(ValueError, match="bucket"):
        ERProgress.from_index(5)
    assert ERProgressAnswer.model_validate({"progress": "40-60"}).progress is ERProgress("40-60")
    assert ERProgressAnswer.model_validate("80-100").progress is ERProgress("80-100")  # bare value
    _bad(ERProgressAnswer, {"progress": "100-120"})
    _bad(ERProgressAnswer, {"progress": "50"})


def test_counterfactual_choice() -> None:
    assert ERCounterfactualAnswer(choice="A").choice == "A"
    _bad(ERCounterfactualAnswer, {"choice": "C"})
    _bad(ERCounterfactualAnswer, {"choice": "a"})


# ============================================================================ judge
def test_judge_answer_grade_and_rationale_words() -> None:
    ok = ERJudgeAnswer(grade=4, rationale="matches wrist view of grasping tilted metal cylinder")
    assert ok.grade == 4
    assert ERJudgeAnswer(grade=0, rationale="").rationale == ""
    ten = " ".join(["w"] * MAX_RATIONALE_WORDS)
    assert ERJudgeAnswer(grade=2, rationale=ten).grade == 2
    _bad(ERJudgeAnswer, {"grade": 2, "rationale": ten + " w"})  # 11 words
    _bad(ERJudgeAnswer, {"grade": 2, "rationale": "a\nb c d e f g h i j k"})  # whitespace words
    _bad(ERJudgeAnswer, {"grade": 5, "rationale": "x"})
    _bad(ERJudgeAnswer, {"grade": -1, "rationale": "x"})
    _bad(ERJudgeAnswer, {"grade": 3.5, "rationale": "x"})
    _bad(ERJudgeAnswer, {"grade": 3})


# ============================================================================ media query parse
def _parse(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "robot_model": "franka_panda",
        "task_type": "pick_and_place",
        "objects": [{"shape": "cylinder", "material": "metal"}],
        "environment_parts": ["bin"],
        "outcome": "failure",
        "failure_kind": "drop",
        "visible_events": ["CONTACT_START", "GRASP_ACQUIRED", "OBJECT_DROP"],
        "failure_frame": "F03",
        "confidence": 0.8,
    }
    return {**base, **changes}


def test_media_query_parse_valid_and_defaults() -> None:
    parse = MediaQueryParse.model_validate(_parse())
    assert parse.objects == (MediaObject(shape="cylinder", material="metal"),)
    assert parse.visible_events[-1] == "OBJECT_DROP"
    empty = MediaQueryParse(
        robot_model=None,
        task_type=None,
        outcome="unknown",
        failure_kind="unknown",
        confidence=0.0,
    )
    assert empty.objects == () and empty.environment_parts == () and empty.failure_frame is None
    assert MediaObject(shape="box").material is None


def test_media_vocabularies_match_the_repository() -> None:
    """ADR-0023 D-11 closed lists, read against the real configs and L1 enums."""
    scenarios = sorted(p.stem for p in (REPO / "configs/sim/scenarios").glob("*.yaml"))
    assert sorted(MEDIA_TASK_TYPES) == scenarios and len(scenarios) == 7
    robots: set[str] = set()
    for path in (REPO / "configs/sim/scenarios").glob("*.yaml"):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        robots |= set(spec["params"]["robot_model"]["choices"])
    assert robots == {"franka_panda", "ur5e_2f85"}  # catalog values (not "ur5e")
    assert set(MEDIA_ROBOT_MODELS) == robots | {"other"}
    objects = yaml.safe_load((REPO / "configs/sim/library/objects.yaml").read_text("utf-8"))
    assert (
        set(MEDIA_SHAPES)
        == set(objects["shapes"]) | {"other"}
        == {
            "box",
            "cylinder",
            "sphere",
            "capsule",
            "ellipsoid",
            "other",
        }
    )
    materials = yaml.safe_load((REPO / "configs/sim/library/materials.yaml").read_text("utf-8"))
    assert set(MEDIA_MATERIALS) == set(materials["materials"])
    assert set(MEDIA_ENVIRONMENT_PARTS) == {"bin", "shelf", "obstacle", "distractor", "stack"}
    assert set(MEDIA_OUTCOMES) == {"success", "failure", "unknown"}
    assert set(MEDIA_FAILURE_KINDS) == {"slip", "drop", "collision", "timeout", "none", "unknown"}
    assert set(MEDIA_VISIBLE_EVENTS) <= {e.value for e in PhysicsEventType}
    assert set(MEDIA_VISIBLE_EVENTS) == {
        "CONTACT_START",
        "GRASP_ACQUIRED",
        "GRASP_LOSS",
        "OBJECT_DROP",
        "COLLISION_UNEXPECTED",
        "TANGENTIAL_SLIP",
    }


def test_media_literals_equal_the_vocabulary_tuples() -> None:
    props: dict[str, Any] = _schema(MediaQueryParse)["properties"]
    assert props["robot_model"]["anyOf"][0]["enum"] == list(MEDIA_ROBOT_MODELS)
    assert props["task_type"]["anyOf"][0]["enum"] == list(MEDIA_TASK_TYPES)
    assert props["outcome"]["enum"] == list(MEDIA_OUTCOMES)
    assert props["failure_kind"]["enum"] == list(MEDIA_FAILURE_KINDS)
    assert props["environment_parts"]["items"]["enum"] == list(MEDIA_ENVIRONMENT_PARTS)
    assert props["visible_events"]["items"]["enum"] == list(MEDIA_VISIBLE_EVENTS)
    obj = props["objects"]["items"]["properties"]
    assert obj["shape"]["enum"] == list(MEDIA_SHAPES)
    assert obj["material"]["anyOf"][0]["enum"] == list(MEDIA_MATERIALS)
    assert props["objects"]["maxItems"] == MEDIA_MAX_OBJECTS
    assert props["visible_events"]["maxItems"] == MEDIA_MAX_VISIBLE_EVENTS


@pytest.mark.parametrize(
    "changes",
    [
        {"robot_model": "ur5e"},  # appendix B spelling is not a catalog value
        {"task_type": "juggle"},
        {"outcome": "partial"},
        {"failure_kind": "melted"},
        {"objects": [{"shape": "cone"}]},
        {"objects": [{"shape": "box", "material": "glass"}]},
        {"objects": [{"shape": "box"}] * (MEDIA_MAX_OBJECTS + 1)},
        {"environment_parts": ["wall"]},
        {"visible_events": ["FORCE_SPIKE_Z"]},  # not visually decidable
        {"visible_events": ["CONTACT_START"] * (MEDIA_MAX_VISIBLE_EVENTS + 1)},
        {"failure_frame": "3.2s"},
        {"failure_frame": "F3"},
        {"confidence": 1.2},
        {"confidence": -0.1},
        {"confidence": math.nan},
        {"surprise": 1},
    ],
)
def test_media_query_parse_rejects(changes: dict[str, Any]) -> None:
    _bad(MediaQueryParse, _parse(**changes))


def test_media_environment_parts_are_deduplicated_in_first_seen_order() -> None:
    parse = MediaQueryParse.model_validate(_parse(environment_parts=["bin", "shelf", "bin"]))
    assert parse.environment_parts == ("bin", "shelf")


# ============================================================================ gemini json schema
ANSWER_MODELS: tuple[type[BaseModel], ...] = (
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
    ERCaptionAnswer,  # ADR-0023 addendum A-20 (P7-E0b)
)
FORBIDDEN_KEYWORDS = {
    "minLength",
    "maxLength",
    "pattern",
    "uniqueItems",
    "$ref",
    "$defs",
    "additionalProperties",
    "default",
    "title",
    "const",
    "allOf",
    "oneOf",
    "format",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
}


def _walk_schema_keywords(node: Any, found: set[str]) -> None:
    """Collect JSON-schema keywords (property names under ``properties`` are not keywords)."""
    if isinstance(node, dict):
        for key, value in cast("dict[str, Any]", node).items():
            found.add(key)
            if key == "properties":
                for sub in cast("dict[str, Any]", value).values():
                    _walk_schema_keywords(sub, found)
            else:
                _walk_schema_keywords(value, found)
    elif isinstance(node, list):
        for item in cast("list[Any]", node):
            _walk_schema_keywords(item, found)


def test_answer_registry_lists_every_answer_model() -> None:
    assert dict(ER_ANSWER_MODELS) == {m.__name__: m for m in ANSWER_MODELS}


@pytest.mark.parametrize("model", ANSWER_MODELS, ids=lambda m: m.__name__)
def test_gemini_schema_uses_only_supported_keywords(model: type[BaseModel]) -> None:
    schema = _schema(model)
    found: set[str] = set()
    _walk_schema_keywords(schema, found)
    assert found <= GEMINI_SCHEMA_KEYWORDS, sorted(found - GEMINI_SCHEMA_KEYWORDS)
    assert not (found & FORBIDDEN_KEYWORDS)
    assert schema["type"] == "object"
    json.dumps(schema, allow_nan=False)  # JSON-clean
    assert _schema(model) == schema  # deterministic


def test_gemini_schema_keeps_the_range_and_enum_keywords_it_does_support() -> None:
    box = _schema(ERBoxList)["properties"]["items"]["items"]["properties"]
    assert box["y"] == {"type": "integer", "minimum": 0, "maximum": ER_COORD_MAX, **_desc(box["y"])}
    judge = _schema(ERJudgeAnswer)["properties"]["grade"]
    assert (judge["minimum"], judge["maximum"]) == (0, 4)
    assert _schema(ERPointList)["properties"]["items"]["maxItems"] == ER_MAX_POINTS
    outcome = _schema(ERTemporalAnswer)["properties"]["outcome"]
    assert set(outcome["enum"]) == {o.value for o in EROutcome}
    assert _schema(ERCounterfactualAnswer)["properties"]["choice"]["enum"] == [
        "A",
        "B",
    ]
    frame = _schema(ERTemporalAnswer)["properties"]["completion_frame"]
    assert {"type": "null"} in frame["anyOf"]  # nullable via anyOf, no pattern reliance
    assert _schema(ERTemporalAnswer)["required"] == [
        "completion_frame",
        "failure_frame",
        "outcome",
    ]


def _desc(node: dict[str, Any]) -> dict[str, Any]:
    return {"description": node["description"]} if "description" in node else {}


def test_schemas_sha256_is_stable_and_sensitive() -> None:
    a = er_schemas_sha256([ERPointList, ERBoxList])
    assert re.fullmatch(r"[0-9a-f]{64}", a)
    assert er_schemas_sha256([ERBoxList, ERPointList]) == a  # order independent
    assert er_schemas_sha256([ERPointList]) != a
    with pytest.raises(ValueError, match="at least one"):
        er_schemas_sha256([])


# ============================================================================ response parser
def test_parse_er_json_accepts_plain_and_fenced_json() -> None:
    plain = '{"completion_time_seconds": 4.2}'
    assert parse_er_json(plain, ERMoment).completion_time_seconds == 4.2
    fenced = '```json\n[{"point": [10, 20], "label": "cube"}]\n```'
    assert parse_er_json(fenced, ERPointList).items[0] == ERPoint(y=10, x=20, label="cube")
    assert parse_er_json('"60-80"', ERProgressAnswer).progress is ERProgress("60-80")
    assert parse_er_json("\n  " + plain + "  \n", ERMoment).completion_time_seconds == 4.2


@pytest.mark.parametrize(
    "text",
    [
        "The cube is in the middle of the image.",
        'Here is the answer: {"completion_time_seconds": 4.2}',
        "",
        "```json\n```",
        '{"completion_time_seconds": NaN}',
        '{"completion_time_seconds": Infinity}',
        '{"completion_time_seconds": 4.2',  # truncated
        '[{"point": [1200, 5], "label": "cube"}]',  # out of range, wrong model anyway
    ],
)
def test_parse_er_json_rejects_with_structured_output_error(text: str) -> None:
    with pytest.raises(StructuredOutputError) as err:
        parse_er_json(text, ERMoment)
    assert err.value.attempts == 1 and err.value.validation_errors
    assert err.value.last_raw_output == text


def test_parse_er_json_reports_schema_violations() -> None:
    with pytest.raises(StructuredOutputError):
        parse_er_json('[{"point": [1200, 5], "label": "cube"}]', ERPointList)
    with pytest.raises(StructuredOutputError):
        parse_er_json('[{"box_2d": [400, 200, 100, 400], "label": "cube"}]', ERBoxList)


# ============================================================================ partitions
def test_model_slug() -> None:
    assert er_model_slug(ER_MODEL_ID) == "gemini-robotics-er-2-preview"
    assert er_model_slug("Org/Model_X:1") == "org-model-x-1"
    pinned = er_model_slug(
        "mlx-community/Qwen2-VL-2B-Instruct-4bit",
        revision="01af461cdb9574acc09084a0ef94e216e142b085",
    )
    assert pinned == "mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c"
    with pytest.raises(ValueError, match="revision"):
        er_model_slug("m", revision="nothex")


def _options(**changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "thinking_level": "low",
        "caps": {"erb-boxes-v1": 2048, "erb-point-named-v1": 1024},
        "keyframe_rule": "kf2fps-v1",
        "resolution": (320, 240),
        "views": ("third_person_cam",),
        "tools": (),
        "schema_sha256": er_schemas_sha256([ERPointList, ERBoxList]),
    }
    return er_options(**{**base, **changes})


def test_er_options_shape_and_determinism() -> None:
    opts = _options()
    assert set(opts) == {
        "thinking_level",
        "caps",
        "keyframe_rule",
        "resolution",
        "views",
        "tools",
        "schema_sha256",
        "store",
    }
    assert opts["store"] is False and opts["resolution"] == [320, 240]
    assert opts == _options(caps={"erb-point-named-v1": 1024, "erb-boxes-v1": 2048})
    assert _options(views=("wrist_cam", "third_person_cam"))["views"] == [
        "third_person_cam",
        "wrist_cam",
    ]
    json.dumps(opts, allow_nan=False)
    assert set(THINKING_LEVELS) == {"minimal", "low", "medium", "high"}
    with pytest.raises(ValueError, match="thinking_level"):
        _options(thinking_level="extreme")
    with pytest.raises(ValueError, match="caps"):
        _options(caps={"erb-boxes-v1": 0})
    with pytest.raises(ValueError, match="resolution"):
        _options(resolution=(0, 240))
    with pytest.raises(ValueError, match="schema_sha256"):
        _options(schema_sha256="abc")


def _partition(**changes: Any) -> ERPartition:
    base: dict[str, Any] = {
        "provider": "gemini_api",
        "model": ER_MODEL_ID,
        "prompt_version": "erb-v1",
        "options": _options(),
    }
    return ERPartition.build(**{**base, **changes})


def test_partition_id_format_and_builder() -> None:
    p = _partition()
    assert re.fullmatch(PARTITION_ID_PATTERN, p.partition_id)
    slug, version, h8 = parse_partition_id(p.partition_id)
    assert (slug, version) == ("gemini-robotics-er-2-preview", "erb-v1")
    assert h8 == p.options_sha256[:8]
    assert p.partition_id == f"gemini-robotics-er-2-preview__erb-v1__{h8}"
    expected = hashlib.sha256(
        json.dumps(p.options, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert p.options_sha256 == expected


def test_partition_id_changes_with_any_option_model_or_version() -> None:
    base = _partition().partition_id
    assert _partition().partition_id == base
    assert _partition(options=_options(thinking_level="high")).partition_id != base
    assert _partition(options=_options(caps={"erb-boxes-v1": 4096})).partition_id != base
    assert _partition(options=_options(resolution=(640, 480))).partition_id != base
    assert _partition(options=_options(tools=("code_execution",))).partition_id != base
    assert _partition(prompt_version="erb-v2").partition_id != base
    assert _partition(model="gemini-robotics-er-3-preview").partition_id != base


def test_pinned_local_partition_carries_the_revision() -> None:
    p = _partition(
        provider="mlx_local",
        model="mlx-community/Qwen2-VL-2B-Instruct-4bit",
        revision="01af461cdb9574acc09084a0ef94e216e142b085",
    )
    assert p.partition_id.startswith("mlx-community-qwen2-vl-2b-instruct-4bit-r01af461c__erb-v1__")


def test_partition_validation_recomputes_the_identity() -> None:
    p = _partition()
    data = p.model_dump(mode="json")
    assert ERPartition.model_validate(data) == p
    _bad(ERPartition, {**data, "partition_id": data["partition_id"][:-1] + "0"})
    _bad(ERPartition, {**data, "options_sha256": "0" * 64})
    _bad(ERPartition, {**data, "options": {**data["options"], "store": True}})
    _bad(
        ERPartition, {**data, "options": {k: v for k, v in data["options"].items() if k != "tools"}}
    )
    _bad(ERPartition, {**data, "prompt_version": "bad__version"})
    _bad(ERPartition, {**data, "extra": 1})
    with pytest.raises(ValueError, match="prompt_version"):
        _partition(prompt_version="Bad_Version")
    with pytest.raises(ValueError, match="store"):
        _partition(options={**_options(), "store": True})


def test_parse_partition_id_rejects_malformed() -> None:
    for bad in ("a__b", "a__b__zz", "A__b__00000000", "a__b__0000000", "a_b__c__00000000"):
        with pytest.raises(ValueError, match="partition id"):
            parse_partition_id(bad)


# ============================================================================ ERRecord
def _frames() -> tuple[ERFrameRef, ...]:
    return (
        ERFrameRef(label="F00", frame_index=0, t_sec=0.0),
        ERFrameRef(label="F01", frame_index=15, t_sec=0.5),
    )


def _ok_item(item_id: str = "erb-boxes-v1/K1", **changes: Any) -> ERRecordItem:
    parsed = ERBoxList.model_validate([{"box_2d": [1, 2, 30, 40], "label": "cube"}])
    kwargs: dict[str, Any] = {
        "item_id": item_id,
        "frames": _frames(),
        "request_sha256": SHA_A,
        "response_text": '[{"box_2d":[1,2,30,40],"label":"cube"}]',
        "parsed": parsed,
        "usage": ERUsage(input_tokens=300, output_tokens=40, thought_tokens=12),
        "served_model_version": "gemini-robotics-er-2-preview-0730",
    }
    return ERRecordItem.ok(**{**kwargs, **changes})


def _failed_item(item_id: str = "erb-count-v1/K0") -> ERRecordItem:
    return ERRecordItem.failed(
        item_id=item_id,
        error_class=ERErrorClass.invalid_output,
        frames=_frames()[:1],
        request_sha256=SHA_A,
        response_text="not json",
    )


def _record(*items: ERRecordItem) -> ERRecord:
    return ERRecord(episode_id=ULID, partition=_partition(), items=items or (_ok_item(),))


def test_record_item_ok_and_failed_constructors() -> None:
    ok = _ok_item()
    assert ok.status == "ok" and ok.error_class is None and ok.schema_name == "ERBoxList"
    assert ok.response_text is not None
    assert ok.response_sha256 == hashlib.sha256(ok.response_text.encode()).hexdigest()
    assert ERBoxList.model_validate(ok.answer) == ERBoxList.model_validate(
        [{"y": 1, "x": 2, "y2": 30, "x2": 40, "label": "cube"}]
    )
    failed = _failed_item()
    assert failed.status == "failed" and failed.answer is None and failed.schema_name is None
    assert failed.error_class is ERErrorClass.invalid_output
    assert {e.value for e in ERErrorClass} == {
        "invalid_request",
        "rate_limited",
        "transient",
        "incomplete",
        "invalid_output",
        "blocked",
    }


def test_record_item_invariants() -> None:
    good = _ok_item().model_dump(mode="json")
    failed = _failed_item().model_dump(mode="json")
    _bad(ERRecordItem, {**good, "response_sha256": "0" * 64})  # not the sha of the text
    _bad(ERRecordItem, {**good, "schema_name": "Nope"})
    _bad(ERRecordItem, {**good, "answer": {"items": [{"y": 1}]}})  # not an ERBoxList
    _bad(ERRecordItem, {**good, "answer": None})
    _bad(ERRecordItem, {**good, "error_class": "transient"})  # ok items have no error class
    _bad(ERRecordItem, {**good, "item_id": "no-slash"})
    _bad(ERRecordItem, {**good, "item_id": "erb/K1#r0"})
    _bad(ERRecordItem, {**failed, "error_class": None})
    _bad(ERRecordItem, {**failed, "answer": {"count": 1}, "schema_name": "ERCount"})
    _bad(ERRecordItem, {**good, "timestamp": "2026-12-18T00:00:00Z"})  # no timestamps
    _bad(ERRecordItem, {**good, "latency_sec": 1.5})  # no latency
    # a stored answer must be the canonical dump of the model (no box_2d spelling left over)
    _bad(
        ERRecordItem,
        {**good, "answer": {"items": [{"box_2d": [1, 2, 30, 40], "label": "cube"}]}},
    )
    assert ERRecordItem.model_validate(good) == _ok_item()
    assert ERRecordItem.model_validate(failed) == _failed_item()
    assert _ok_item("erb-boxes-v1/K1#r2").item_id.endswith("#r2")


def test_record_canonical_bytes_are_stable_sorted_and_hashable() -> None:
    rec = _record(_ok_item("erb-boxes-v1/K1"), _failed_item("erb-count-v1/K0"))
    data = rec.canonical_bytes()
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")
    assert data == rec.canonical_bytes()
    text = data.decode("utf-8")
    assert (
        text
        == json.dumps(
            json.loads(text),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )
    assert rec.sha256() == hashlib.sha256(data).hexdigest()
    loaded = json.loads(text)
    assert loaded["schema"] == ER_RECORD_SCHEMA == "er-record-v1"
    assert [i["item_id"] for i in loaded["items"]] == ["erb-boxes-v1/K1", "erb-count-v1/K0"]
    # item order of the constructor does not matter: items are sorted by item_id
    swapped = _record(_failed_item("erb-count-v1/K0"), _ok_item("erb-boxes-v1/K1"))
    assert swapped.canonical_bytes() == data and swapped == rec


def test_record_has_no_timestamps_paths_or_latency() -> None:
    text = _record(_ok_item(), _failed_item()).canonical_bytes().decode("utf-8")
    keys: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in cast("dict[str, Any]", node).items():
                keys.add(k)
                walk(v)
        elif isinstance(node, list):
            for v in cast("list[Any]", node):
                walk(v)

    walk(json.loads(text))
    assert not {
        k for k in keys if k in {"timestamp", "created_at", "latency", "latency_sec", "path"}
    }
    assert str(REPO) not in text and "file://" not in text


def test_record_round_trip_and_canonical_strictness() -> None:
    rec = _record(_ok_item(), _failed_item())
    assert ERRecord.from_canonical_bytes(rec.canonical_bytes()) == rec
    pretty = json.dumps(json.loads(rec.canonical_bytes()), indent=2).encode()
    with pytest.raises(ValueError, match="canonical"):
        ERRecord.from_canonical_bytes(pretty)
    with pytest.raises(ValueError, match="canonical"):
        ERRecord.from_canonical_bytes(rec.canonical_bytes().rstrip(b"\n"))
    with pytest.raises(ValueError):
        ERRecord.from_canonical_bytes(b"not json\n")


def test_record_rejects_duplicates_and_wrong_schema() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        _record(_ok_item("erb-boxes-v1/K1"), _ok_item("erb-boxes-v1/K1"))
    data = json.loads(_record().canonical_bytes())
    _bad(ERRecord, {**data, "schema": "er-record-v2"})
    _bad(ERRecord, {**data, "episode_id": "not-a-ulid"})
    _bad(ERRecord, {**data, "when": "now"})
    assert ERRecord.model_validate(data) == _record()


def test_record_text_may_be_non_ascii_and_stays_utf8() -> None:
    item = _ok_item(response_text='[{"box_2d":[1,2,30,40],"label":"赤い箱"}]')
    data = _record(item).canonical_bytes()
    assert "赤い箱".encode() in data
    assert ERRecord.from_canonical_bytes(data) == _record(item)


# ============================================================================ Wilson
def _wilson_reference(k: int, n: int, z: float) -> float:
    """Independent textbook form: (p + z^2/2n -/+ z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)."""
    p = k / n
    root = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p + z * z / (2 * n) - root) / (1 + z * z / n)


def test_wilson_known_values_of_the_adr() -> None:
    assert WILSON_Z_95 == 1.959964
    assert wilson_lower(28, 28) == pytest.approx(0.8794, abs=5e-5)
    assert wilson_lower(27, 28) >= 0.80 > wilson_lower(26, 28)
    assert wilson_lower(100, 100) >= 0.95 > wilson_lower(99, 100)
    assert wilson_lower(197, 200) >= 0.95 > wilson_lower(196, 200)
    assert wilson_lower(180, 200) >= 0.85 > wilson_lower(179, 200)
    assert wilson_lower(172, 200) >= 0.80 > wilson_lower(171, 200)
    assert wilson_lower(581, 600) >= 0.95 > wilson_lower(580, 600)


@pytest.mark.parametrize(("k", "n"), [(0, 1), (1, 1), (5, 17), (17, 17), (60, 100), (1, 600)])
def test_wilson_matches_the_reference_formula(k: int, n: int) -> None:
    assert wilson_lower(k, n) == pytest.approx(max(0.0, _wilson_reference(k, n, WILSON_Z_95)))
    assert wilson_lower(k, n, z=1.0) == pytest.approx(max(0.0, _wilson_reference(k, n, 1.0)))


def test_wilson_edge_cases_and_monotonicity() -> None:
    assert wilson_lower(0, 0) == 0.0  # no evidence, no NaN
    assert wilson_lower(0, 10) == 0.0
    values = [wilson_lower(k, 50) for k in range(51)]
    assert values == sorted(values) and all(0.0 <= v <= 1.0 for v in values)
    for k, n in ((-1, 5), (6, 5), (1, -1)):
        with pytest.raises(ValueError):
            wilson_lower(k, n)
    with pytest.raises(ValueError):
        wilson_lower(1, 2, z=0.0)


# ============================================================================ trust policy
TH = TrustThresholds()


def test_thresholds_defaults_and_validation() -> None:
    assert (TH.hard_filter, TH.pseudo_label, TH.soft_boost, TH.min_n, TH.confidence) == (
        0.95,
        0.85,
        0.80,
        20,
        0.95,
    )
    with pytest.raises(ValidationError):
        TrustThresholds(hard_filter=0.8, pseudo_label=0.85, soft_boost=0.8)  # not ordered
    with pytest.raises(ValidationError):
        TrustThresholds(confidence=0.99)  # only the 95 % interval is implemented
    with pytest.raises(ValidationError):
        TrustThresholds(min_n=0)
    with pytest.raises(ValidationError):
        TrustThresholds(hard_filter=1.2)


def test_use_order_and_cumulative_allowed_sets() -> None:
    assert [u.value for u in TrustUse] == [
        "hard_filter",
        "pseudo_label",
        "soft_boost",
        "audit_only",
    ]
    assert TrustUse.hard_filter.allowed_uses() == (
        TrustUse.hard_filter,
        TrustUse.pseudo_label,
        TrustUse.soft_boost,
        TrustUse.audit_only,
    )
    assert TrustUse.pseudo_label.allowed_uses() == (
        TrustUse.pseudo_label,
        TrustUse.soft_boost,
        TrustUse.audit_only,
    )
    assert TrustUse.soft_boost.allowed_uses() == (TrustUse.soft_boost, TrustUse.audit_only)
    assert TrustUse.audit_only.allowed_uses() == (TrustUse.audit_only,)
    assert TrustUse.audit_only.rank < TrustUse.soft_boost.rank < TrustUse.hard_filter.rank


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.99, TrustUse.hard_filter),
        (0.95, TrustUse.hard_filter),
        (0.9499, TrustUse.pseudo_label),
        (0.85, TrustUse.pseudo_label),
        (0.8499, TrustUse.soft_boost),
        (0.80, TrustUse.soft_boost),
        (0.7999, TrustUse.audit_only),
        (0.0, TrustUse.audit_only),
    ],
)
def test_trust_tier_thresholds(value: float, expected: TrustUse) -> None:
    assert trust_tier(value, 200, TH) is expected


def test_min_n_makes_any_rate_audit_only() -> None:
    assert trust_tier(1.0, TH.min_n - 1, TH) is TrustUse.audit_only
    assert trust_tier(1.0, TH.min_n, TH) is TrustUse.hard_filter
    assert trust_tier(1.0, 0, TH) is TrustUse.audit_only


def test_the_adr_consequence_a_stratum_of_28_never_reaches_hard_filter() -> None:
    assert trust_tier(wilson_lower(28, 28), 28, TH) is TrustUse.pseudo_label  # 0.879
    assert trust_tier(wilson_lower(27, 28), 28, TH) is TrustUse.soft_boost  # 0.823
    assert trust_tier(wilson_lower(26, 28), 28, TH) is TrustUse.audit_only  # 0.774


def _cell(n: int, k: int, **changes: Any) -> dict[str, Any]:
    lower = wilson_lower(k, n)
    base: dict[str, Any] = {
        "n": n,
        "successes": k,
        "wilson_lower": round(lower, 4),
        "allowed_uses": [u.value for u in trust_tier(lower, n, TH).allowed_uses()],
    }
    return {**base, **changes}


def _stratum(dimension: str, value: str, n: int, k: int, **changes: Any) -> dict[str, Any]:
    return {"dimension": dimension, "value": value, **_cell(n, k, **changes)}


def _policy(
    strata: list[dict[str, Any]] | None = None,
    *,
    overall: tuple[int, int] = (200, 200),
    default_uses: list[str] | None = None,
    version: int = 1,
    capability: str = "point_named",
) -> dict[str, Any]:
    strata = strata if strata is not None else []
    caps: dict[str, Any] = {}
    if version:
        tier = default_trust_tier(
            overall[0], overall[1], [TrustStratum.model_validate(s) for s in strata], TH
        )
        default = _cell(*overall)
        default["allowed_uses"] = default_uses or [u.value for u in tier.allowed_uses()]
        caps[capability] = {"metric": "hit_rate", "default": default, "strata": strata}
    return {
        "version": version,
        "model": ER_MODEL_ID,
        "partitions": [],
        "thresholds": {
            "hard_filter": 0.95,
            "pseudo_label": 0.85,
            "soft_boost": 0.80,
            "min_n": 20,
            "confidence": 0.95,
        },
        "capabilities": caps,
    }


def test_valid_policy_loads_and_answers_by_stratum_and_default() -> None:
    policy = TrustPolicy.model_validate(
        _policy([_stratum("scenario", "stack", 28, 21), _stratum("scenario", "bin_place", 28, 28)])
    )
    assert policy.uses_for("point_named", dimension="scenario", value="stack") == (
        TrustUse.audit_only,
    )
    assert policy.uses_for("point_named", dimension="scenario", value="bin_place")[0] is (
        TrustUse.pseudo_label
    )
    # the stack stratum (rate 0.75) vetoes the default: 200/200 would be hard_filter alone
    assert policy.uses_for("point_named") == (TrustUse.audit_only,)
    assert policy.allows(TrustUse.audit_only, "point_named")
    assert not policy.allows(TrustUse.soft_boost, "point_named")


def test_default_rule_uses_the_worst_stratum_point_estimate() -> None:
    # overall 200/200 -> hard_filter by the lower bound; worst stratum rates cap it
    def strata(rate_k: int) -> list[TrustStratum]:
        return [
            TrustStratum.model_validate(_stratum("scenario", "a", 100, 100)),
            TrustStratum.model_validate(_stratum("scenario", "b", 100, rate_k)),
        ]

    assert default_trust_tier(200, 200, strata(100), TH) is TrustUse.hard_filter
    assert (
        default_trust_tier(200, 200, strata(95), TH) is TrustUse.hard_filter
    )  # 0.95 is not < 0.95
    assert default_trust_tier(200, 200, strata(94), TH) is TrustUse.pseudo_label  # < 0.95
    assert default_trust_tier(200, 200, strata(84), TH) is TrustUse.soft_boost  # < 0.85
    assert default_trust_tier(200, 200, strata(79), TH) is TrustUse.audit_only  # < 0.80
    # a cap never raises the overall tier
    assert default_trust_tier(200, 180, strata(100), TH) is TrustUse.pseudo_label  # lower 0.8506
    assert default_trust_tier(200, 172, strata(100), TH) is TrustUse.soft_boost
    assert default_trust_tier(200, 171, strata(100), TH) is TrustUse.audit_only


def test_default_rule_ignores_small_strata_and_other_dimensions() -> None:
    weak_small = TrustStratum.model_validate(_stratum("scenario", "tiny", 19, 5))
    weak_material = TrustStratum.model_validate(_stratum("material", "metal", 100, 10))
    weak_style = TrustStratum.model_validate(_stratum("controller_style", "aggressive", 100, 10))
    assert default_trust_tier(200, 200, [weak_small], TH) is TrustUse.hard_filter  # n < min_n
    assert default_trust_tier(200, 200, [weak_material, weak_style], TH) is TrustUse.hard_filter
    assert set(TRUST_DEFAULT_CAP_DIMENSIONS) == {"scenario", "shape", "robot"}
    for dim in TRUST_DEFAULT_CAP_DIMENSIONS:
        weak = TrustStratum.model_validate(_stratum(dim, "x", 100, 70))
        assert default_trust_tier(200, 200, [weak], TH) is TrustUse.audit_only, dim
    assert default_trust_tier(19, 19, [], TH) is TrustUse.audit_only  # overall below min_n


def test_loader_derives_everything_from_n_and_successes() -> None:
    TrustPolicy.model_validate(_policy([_stratum("shape", "box", 28, 28)]))
    inflated = _stratum("scenario", "stack", 28, 21, allowed_uses=["soft_boost", "audit_only"])
    with pytest.raises(ValidationError, match="allowed_uses"):
        TrustPolicy.model_validate(_policy([inflated]))
    non_cumulative = _stratum("scenario", "x", 28, 28, allowed_uses=["pseudo_label"])
    with pytest.raises(ValidationError, match="allowed_uses"):
        TrustPolicy.model_validate(_policy([non_cumulative]))
    wrong_lower = _stratum("scenario", "x", 28, 28, wilson_lower=0.95)
    with pytest.raises(ValidationError, match="wilson_lower"):
        TrustPolicy.model_validate(_policy([wrong_lower]))
    with pytest.raises(ValidationError, match="default"):
        TrustPolicy.model_validate(
            _policy([_stratum("scenario", "stack", 28, 21)], default_uses=["hard_filter"])
        )
    # 19 of 19 has a Wilson bound of 0.83 (soft_boost by the number alone) but n < min_n
    below_min_n = _stratum("scenario", "x", 19, 19, allowed_uses=["soft_boost", "audit_only"])
    with pytest.raises(ValidationError, match="allowed_uses"):
        TrustPolicy.model_validate(_policy([below_min_n]))


def test_cell_and_policy_structural_rules() -> None:
    _bad(
        TrustCell,
        {"n": 10, "successes": 11, "wilson_lower": 0.5, "allowed_uses": ["audit_only"]},
    )  # successes > n
    _bad(TrustCell, {**_cell(10, 5), "n": -1})
    _bad(TrustCell, {**_cell(10, 5), "allowed_uses": []})
    _bad(TrustCell, {**_cell(10, 5), "allowed_uses": ["audit_only", "audit_only"]})
    _bad(TrustCell, {**_cell(10, 5), "allowed_uses": ["everything"]})
    _bad(TrustStratum, {**_stratum("planet", "mars", 10, 5)})
    for dim in TRUST_DIMENSIONS:
        TrustStratum.model_validate(_stratum(dim, "v", 30, 29))
    dup = [_stratum("scenario", "stack", 28, 21), _stratum("scenario", "stack", 30, 30)]
    with pytest.raises(ValidationError, match="duplicate"):
        TrustPolicy.model_validate(_policy(dup))
    with pytest.raises(ValidationError, match="capability"):
        TrustPolicy.model_validate(_policy(capability="telepathy"))
    for cap in TRUST_CAPABILITIES:
        TrustPolicy.model_validate(_policy(capability=cap))
    bad_partition = {**_policy(), "partitions": ["not-a-partition-id"]}
    _bad(TrustPolicy, bad_partition)
    _bad(TrustPolicy, {**_policy(), "version": -1})
    _bad(TrustPolicy, {**_policy(), "model": ""})
    _bad(TrustPolicy, {**_policy(), "extra": 1})


def test_capability_vocabulary_is_the_adr_list() -> None:
    plain = {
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
    }
    media = {
        f"media_parse.{f}"
        for f in (
            "robot_model",
            "task_type",
            "shape",
            "environment_part",
            "outcome",
            "failure_kind",
            "visible_events",
            "material",
        )
    }
    assert set(TRUST_CAPABILITIES) == plain | media
    assert set(TRUST_DIMENSIONS) == {
        "scenario",
        "shape",
        "material",
        "controller_style",
        "robot",
        "lighting_preset",
        "outcome",
    }


def test_fail_closed_policy_everything_is_audit_only() -> None:
    closed = TrustPolicy.fail_closed()
    assert closed.version == 0 and closed.capabilities == {}
    for cap in TRUST_CAPABILITIES:
        assert closed.uses_for(cap) == (TrustUse.audit_only,)
        assert closed.uses_for(cap, dimension="scenario", value="stack") == (TrustUse.audit_only,)
        assert not closed.allows(TrustUse.soft_boost, cap)
    # version 0 stays closed even if a file lists good-looking rows
    zero_raw = _policy()
    zero_raw["version"] = 0
    zero = TrustPolicy.model_validate(zero_raw)
    assert zero.uses_for("point_named") == (TrustUse.audit_only,)


def test_unknown_capability_or_stratum_is_audit_only() -> None:
    policy = TrustPolicy.model_validate(_policy([_stratum("scenario", "stack", 28, 28)]))
    assert policy.uses_for("boxes") == (TrustUse.audit_only,)  # not measured
    assert policy.uses_for("point_named", dimension="scenario", value="nowhere") == (
        TrustUse.audit_only,
    )
    with pytest.raises(ValueError, match="capability"):
        policy.uses_for("telepathy")
    with pytest.raises(ValueError, match="dimension"):
        policy.uses_for("point_named", dimension="scenario")  # value missing


# ============================================================================ contract fixtures
def test_fixture_answers_cases() -> None:
    cases = json.loads((ER_FIXTURES / "answers.json").read_text(encoding="utf-8"))["cases"]
    assert len({c["id"] for c in cases}) == len(cases)
    kinds = {c["id"] for c in cases}
    # the formats ADR-0023 / spec 4.8.14 requires on disk
    assert {
        "point_documented_fenced",
        "box_2d_documented",
        "box_yx_wrapper",
        "moment_null",
        "temporal_null_moment",
        "prose_instead_of_json",
        "point_out_of_range",
        "box_swapped_axes",
    } <= kinds
    invalid = {c["id"] for c in cases if c["expect"] == "invalid"}
    assert invalid == {  # written by hand, not derived from the parser under test
        "prose_instead_of_json",
        "prose_around_json",
        "truncated_json",
        "point_out_of_range",
        "point_empty_label",
        "box_swapped_axes",
        "box_out_of_range",
        "moment_nan",
        "temporal_label_not_sent",
        "temporal_seconds_instead_of_label",
        "judge_rationale_too_long",
    }
    by_id = {c["id"]: c for c in cases}
    assert by_id["box_2d_documented"]["expected"] == by_id["box_yx_wrapper"]["expected"]
    assert by_id["moment_null"]["expected"] == {"completion_time_seconds": None}
    assert by_id["point_empty_refusal"]["expected"] == {"items": []}
    for case in cases:
        model = ER_ANSWER_MODELS[case["schema"]]
        if case["expect"] == "ok":
            value = parse_er_json(case["raw_text"], model)
            assert value.model_dump(mode="json") == case["expected"], case["id"]
        else:
            assert case["expect"] == "invalid"
            with pytest.raises(StructuredOutputError):
                parse_er_json(case["raw_text"], model)


def test_fixture_media_query_parse_sample() -> None:
    data = json.loads((ER_FIXTURES / "media_query_parse.json").read_text(encoding="utf-8"))
    parse = MediaQueryParse.model_validate(data)
    assert parse.model_dump(mode="json") == data  # stored in canonical dump form


def test_fixture_trust_policy_samples() -> None:
    sample = yaml.safe_load((ER_FIXTURES / "trust_policy.yaml").read_text(encoding="utf-8"))
    policy = TrustPolicy.model_validate(sample)
    assert policy.version == 1 and policy.model == ER_MODEL_ID
    uses = {cap: policy.uses_for(cap) for cap in policy.capabilities}
    assert len({u for u in uses.values()}) >= 2  # the sample exercises more than one tier
    closed = yaml.safe_load((ER_FIXTURES / "trust_policy_fail_closed.yaml").read_text("utf-8"))
    assert TrustPolicy.model_validate(closed).uses_for("point_named") == (TrustUse.audit_only,)


def test_fixture_record_sample_is_canonical_and_pinned() -> None:
    raw = (ER_FIXTURES / "record.json").read_bytes()
    record = ERRecord.from_canonical_bytes(raw)  # strict: bytes must be canonical
    assert record.sha256() == hashlib.sha256(raw).hexdigest()
    pin = (ER_FIXTURES / "record.sha256").read_text(encoding="utf-8").strip()
    assert record.sha256() == pin
    statuses = {i.status for i in record.items}
    assert statuses == {"ok", "failed"}
    assert re.fullmatch(PARTITION_ID_PATTERN, record.partition.partition_id)


def test_canonical_json_bytes_helper() -> None:
    assert canonical_json_bytes({"b": 1, "a": [1.5, "é"]}) == '{"a":[1.5,"é"],"b":1}'.encode()
    with pytest.raises(ValueError):
        canonical_json_bytes({"a": math.nan})
