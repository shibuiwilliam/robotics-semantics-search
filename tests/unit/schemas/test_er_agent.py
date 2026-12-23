"""Conditional-wave ER contracts (ADR-0023 addendum A-20, row P7-E0b).

Covers ``ERCaptionAnswer`` and its registry entry, ``ERPlanExec`` / ``plan_exec_sha256``,
``ERPlanRecord``, the agent tool argument models, ``ERAgentTraceRecord`` and the additions of
``providers/base.py`` (tool declarations, agent messages and requests, the ``ERAgentReasoner``
Protocol). The fixtures live in ``tests/fixtures/er/`` (hand-curated, see its README). Pins of
schema hashes are deliberate: they enter partition ids, so a change is a new partition (ER rule).
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
from typing import Any, cast

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from robosearch.providers.base import (
    ERAgentMessage,
    ERAgentReasoner,
    ERAgentRequest,
    ERAgentTurn,
    ERFrame,
    ERToolCall,
    ERToolDeclaration,
    ERToolResult,
    Provider,
    ProviderInfo,
)
from robosearch.schemas import (
    AGENT_ACTION_TOOL_NAMES,
    AGENT_SEARCH_TOOL_NAMES,
    AGENT_TOOL_ARG_MODELS,
    ER_ANSWER_MODELS,
    ER_CAPTION_MAX_CHARS,
    ER_PLAN_EXEC_SCHEMA,
    ER_PLAN_MAX_VIA,
    ER_PLAN_SCHEMA,
    GEMINI_SCHEMA_KEYWORDS,
    ERAgentTraceRecord,
    ERCaptionAnswer,
    ERPlanExec,
    ERPlanRecord,
    ERRecordItem,
    FinishArgs,
    GetEpisodeFactsArgs,
    OutcomeStatsArgs,
    RunAttemptArgs,
    SearchPastCasesArgs,
    SimilarToCurrentArgs,
    StructuredOutputError,
    canonical_json_bytes,
    er_schemas_sha256,
    gemini_response_schema,
    parse_er_json,
    plan_exec_sha256,
)
from robosearch.settings import Tier
from tests import fixture_support as fs

pytestmark = pytest.mark.unit

ER_FIXTURES = fs.FIXTURE_ROOT / "er"
ULID = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _load(name: str) -> Any:
    return json.loads((ER_FIXTURES / name).read_text(encoding="utf-8"))


def _bytes(name: str) -> bytes:
    return (ER_FIXTURES / name).read_bytes()


def _pin(name: str) -> str:
    return (ER_FIXTURES / name).read_text(encoding="utf-8").strip()


def _bad(model: type[BaseModel], data: Any, match: str | None = None) -> None:
    with pytest.raises(ValidationError, match=match):
        model.model_validate(data)


# ================================================================================== caption answer
CAPTION_SCHEMA_SHA256 = "c532211cbf56191d7c377d24baa0eaa02f3eace754af2695b3df1bde5fd722eb"
LEGACY_REGISTRY_SHA256 = "c1674d8bc53ed8d95f96c4599b7fd7b71712e7246ce2fa4af57643dc635c5ed8"


def test_caption_answer_is_registered_and_its_schema_is_pinned() -> None:
    assert ER_ANSWER_MODELS["ERCaptionAnswer"] is ERCaptionAnswer
    schema = cast("dict[str, Any]", gemini_response_schema(ERCaptionAnswer))
    assert schema == {
        "type": "object",
        "properties": {
            "caption": {
                "type": "string",
                "description": "one to three sentences describing the segment",
            }
        },
        "required": ["caption"],
    }
    # name, field and description enter the partition id: the digest is a pin
    assert er_schemas_sha256([ERCaptionAnswer]) == CAPTION_SCHEMA_SHA256


def test_adding_the_caption_model_changes_no_existing_schema_hash() -> None:
    legacy = [m for name, m in ER_ANSWER_MODELS.items() if name != "ERCaptionAnswer"]
    assert len(legacy) == 10
    assert er_schemas_sha256(legacy) == LEGACY_REGISTRY_SHA256


def test_caption_answer_limits() -> None:
    assert ERCaptionAnswer(caption="x" * ER_CAPTION_MAX_CHARS).caption
    _bad(ERCaptionAnswer, {"caption": "x" * (ER_CAPTION_MAX_CHARS + 1)}, "400")
    _bad(ERCaptionAnswer, {"caption": ""})
    _bad(ERCaptionAnswer, {"caption": " \n\t"}, "blank")
    _bad(ERCaptionAnswer, {"caption": "ok", "extra": 1})
    _bad(ERCaptionAnswer, {})
    assert ERCaptionAnswer(caption=" kept as is ").caption == " kept as is "  # no silent strip


def test_caption_fixture_cases_parse_as_recorded() -> None:
    cases = _load("caption_answers.json")["cases"]
    assert {c["id"] for c in cases if c["expect"] == "invalid"} == {
        "caption_blank",
        "caption_too_long",
        "caption_extra_key",
        "caption_missing_key",
    }
    for case in cases:
        model = ER_ANSWER_MODELS[case["schema"]]
        if case["expect"] == "ok":
            assert (
                parse_er_json(case["raw_text"], model).model_dump(mode="json") == case["expected"]
            )
        else:
            with pytest.raises(StructuredOutputError):
                parse_er_json(case["raw_text"], model)


def test_a_caption_item_round_trips_through_er_record_item() -> None:
    parsed = ERCaptionAnswer(caption="The arm lifts the box.")
    text = '{"caption":"The arm lifts the box."}'
    item = ERRecordItem.ok(
        item_id="er-cap/S0001", request_sha256=_sha("r"), response_text=text, parsed=parsed
    )
    assert item.schema_name == "ERCaptionAnswer"
    assert item.answer == {"caption": "The arm lifts the box."}
    with pytest.raises(ValidationError):  # the answer must be a valid caption
        ERRecordItem.model_validate({**item.model_dump(), "answer": {"caption": " "}})


# ======================================================================================== plan exec
PLAN_EXEC = {"pick_xy_m": [0.42, -0.08], "place_xy_m": [0.38, 0.21], "via_xy_m": [[0.4, 0.02]]}


def test_plan_exec_fixture_bytes_and_digest() -> None:
    raw = _bytes("plan_exec.json")
    plan = ERPlanExec.model_validate(json.loads(raw))
    assert plan.plan_schema == ER_PLAN_EXEC_SCHEMA == "er-plan-exec-v1"
    # sha256 of the canonical JSON: sorted keys, compact, UTF-8, no trailing newline
    assert canonical_json_bytes(plan.model_dump(mode="json", by_alias=True)) == raw
    assert not raw.endswith(b"\n")
    assert plan_exec_sha256(plan) == hashlib.sha256(raw).hexdigest() == _pin("plan_exec.sha256")


def test_plan_exec_defaults_and_equal_plans_have_equal_digests() -> None:
    minimal = ERPlanExec(pick_xy_m=(0.3, 0.1))
    assert minimal.place_xy_m is None and minimal.via_xy_m == ()  # cluttered_pick form
    assert plan_exec_sha256(minimal) == plan_exec_sha256(
        ERPlanExec.model_validate(
            {
                "schema": "er-plan-exec-v1",
                "pick_xy_m": [0.3, 0.1],
                "place_xy_m": None,
                "via_xy_m": [],
            }
        )
    )
    # -0.0 and 0.0 are one plan: the sha256 must not depend on the sign of zero
    assert plan_exec_sha256(ERPlanExec(pick_xy_m=(-0.0, 0.5))) == plan_exec_sha256(
        ERPlanExec(pick_xy_m=(0.0, 0.5))
    )
    assert plan_exec_sha256(ERPlanExec(pick_xy_m=(0.3, 0.1))) != plan_exec_sha256(
        ERPlanExec(pick_xy_m=(0.3, 0.2))
    )


@pytest.mark.parametrize(
    "data",
    [
        {**PLAN_EXEC, "pick_xy_m": [1.9, 1.9]},  # 2.69 m from the origin
        {**PLAN_EXEC, "pick_xy_m": [math.nan, 0.0]},
        {**PLAN_EXEC, "pick_xy_m": [math.inf, 0.0]},
        {**PLAN_EXEC, "place_xy_m": [0.0, -2.01]},
        {**PLAN_EXEC, "via_xy_m": [[0.0, 0.0]] * (ER_PLAN_MAX_VIA + 1)},
        {**PLAN_EXEC, "via_xy_m": [[2.5, 0.0]]},
        {**PLAN_EXEC, "pick_xy_m": [0.1]},
        {**PLAN_EXEC, "extra": 1},
        {**PLAN_EXEC, "schema": "er-plan-exec-v2"},
        {"place_xy_m": None, "via_xy_m": []},  # pick is required
    ],
)
def test_plan_exec_rejects(data: Any) -> None:
    _bad(ERPlanExec, data)


def test_plan_exec_accepts_the_radius_limit_and_four_via_points() -> None:
    assert ERPlanExec(pick_xy_m=(2.0, 0.0), via_xy_m=((0.0, 0.0),) * ER_PLAN_MAX_VIA)
    assert _load("plan_exec_invalid.json")["pick_xy_m"] == [1.9, 1.9]
    _bad(ERPlanExec, _load("plan_exec_invalid.json"), "within")


# ===================================================================================== plan record
def _plan_record() -> dict[str, Any]:
    return json.loads(_bytes("plan_record.json"))


def test_plan_record_fixture_is_canonical_and_pinned() -> None:
    raw = _bytes("plan_record.json")
    record = ERPlanRecord.from_canonical_bytes(raw)
    assert record.canonical_bytes() == raw and raw.endswith(b"\n")
    assert record.sha256() == hashlib.sha256(raw).hexdigest() == _pin("plan_record.sha256")
    assert record.status == "accepted" and record.exec is not None
    assert plan_exec_sha256(record.exec) == _pin("plan_exec.sha256")
    assert json.loads(raw)["schema"] == ER_PLAN_SCHEMA == "er-plan-v2"
    assert record.slot_key_sha256 != record.mjcf_sha256
    assert [w.kind for w in record.waypoints] == ["pick", "via", "place"]


def test_rejected_plan_fixture_is_valid_and_has_no_exec() -> None:
    record = ERPlanRecord.from_canonical_bytes(_bytes("plan_record_rejected.json"))
    assert record.status == "rejected" and record.reject_reason == "depth_invalid"
    assert record.exec is None and record.waypoints[0].depth_mm is None


def test_invalid_plan_fixture_names_its_defect() -> None:
    _bad(ERPlanRecord, _load("plan_record_invalid.json"), "failed check")


def test_plan_record_refuses_non_canonical_bytes() -> None:
    pretty = json.dumps(_plan_record(), indent=2).encode()
    with pytest.raises(ValueError, match="canonical"):
        ERPlanRecord.from_canonical_bytes(pretty)
    with pytest.raises(ValueError, match="canonical"):
        ERPlanRecord.from_canonical_bytes(_bytes("plan_record.json").rstrip(b"\n"))


def _mut(path: str, value: Any) -> dict[str, Any]:
    data = _plan_record()
    node: Any = data
    *parents, last = path.split(".")
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    if last.isdigit():
        node[int(last)] = value
    else:
        node[last] = value
    return data


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (_mut("exec", None), "needs exec"),
        (_mut("reject_reason", "path_blocked"), "no reject_reason"),
        (_mut("checks.0.passed", False), "failed check"),
        (_mut("waypoints.0.depth_mm", None), "depth"),
        (_mut("waypoints.2.xyz_world_m", None), "depth"),
        (_mut("waypoints.1.index", 5), "indices"),
        (_mut("waypoints.2.kind", "pick"), "exactly one pick"),
        (_mut("waypoints.2.kind", "via"), "place waypoint"),
        (_mut("waypoints.1.source", "traj_step:x"), "source"),
        (_mut("task_type", "cluttered_pick"), "no place point"),
        (_mut("checks.1.name", "depth_valid"), "unique"),
        (_mut("er_request_sha256s", []), "parallel"),
        (_mut("er_partition_id", "not-a-partition"), "er_partition_id"),
        (_mut("er_item_ids", ["no slash", "x/y"]), "er_item_ids"),
        (_mut("image_size", [320, 0]), "image_size"),
        (_mut("target_shape", "torus"), "target_shape"),
        (_mut("schema", "er-plan-v1"), "schema"),
        (_mut("schema", "er-plan-v3"), "schema"),
        (_mut("slot_key_sha256", "abc"), "slot_key_sha256"),
        (_mut("slot_key_sha256", "A" * 64), "slot_key_sha256"),
        (_mut("slot_key_sha256", None), "slot_key_sha256"),
        (_mut("mjcf_sha256", "g" * 64), "mjcf_sha256"),
        (_mut("mjcf_sha256", None), "mjcf_sha256"),
        (_mut("status", "pending"), "status"),
        (_mut("episode_id", "not-a-ulid"), "episode_id"),
    ],
)
def test_plan_record_rejects(data: Any, match: str) -> None:
    _bad(ERPlanRecord, data, match)


@pytest.mark.parametrize("field", ["slot_key_sha256", "mjcf_sha256"])
def test_plan_record_binding_fields_are_required_without_default(field: str) -> None:
    """A record without the slot binding (an ``er-plan-v1`` file) never validates."""
    for fixture in ("plan_record.json", "plan_record_rejected.json"):
        data = json.loads(_bytes(fixture))
        del data[field]
        _bad(ERPlanRecord, data, field)
        data["schema"] = "er-plan-v1"
        _bad(ERPlanRecord, data, "schema")


def test_plan_record_binding_fields_change_the_digest() -> None:
    record = ERPlanRecord.from_canonical_bytes(_bytes("plan_record.json"))
    other = record.model_copy(update={"mjcf_sha256": "0" * 64})
    assert other.sha256() != record.sha256()
    other = record.model_copy(update={"slot_key_sha256": "0" * 64})
    assert other.sha256() != record.sha256()


def test_plan_record_binding_matches_the_pass0_facts_fields() -> None:
    """The two digests are the Pass 0 facts' own fields (L1 imports nothing, so compare names)."""
    names = {"slot_key_sha256", "mjcf_sha256"}
    assert names <= set(ERPlanRecord.model_fields)
    facts = importlib.import_module("robosearch.sim._pass0.facts")
    assert names <= set(facts.SceneFacts.model_fields)


def test_rejected_record_rules() -> None:
    rejected = json.loads(_bytes("plan_record_rejected.json"))
    _bad(ERPlanRecord, {**rejected, "reject_reason": None}, "reject_reason")
    _bad(ERPlanRecord, {**rejected, "exec": PLAN_EXEC}, "no exec")
    _bad(ERPlanRecord, {**rejected, "reject_reason": "other"}, "reject_reason")
    for reason in (
        "no_valid_trajectory",
        "too_few_steps",
        "depth_invalid",
        "outside_workspace",
        "ik_unreachable",
        "path_blocked",
    ):
        assert (
            ERPlanRecord.model_validate({**rejected, "reject_reason": reason}).reject_reason
            == reason
        )


def test_cluttered_pick_plan_has_no_place_point() -> None:
    data = _plan_record()
    data["task_type"] = "cluttered_pick"
    data["exec"]["place_xy_m"] = None
    data["waypoints"] = [w for w in data["waypoints"] if w["kind"] != "place"]
    assert ERPlanRecord.model_validate(data).exec is not None


# ================================================================ agent tool args
EXPECTED_ARG_SHA256 = {
    "search_past_cases": "c6d34edc5e75ab6bbad13eef33b9eebe81d56b7e174f4f20c79339e5e93394cf",
    "similar_to_current": "ae79255584d3c481243b62b43092d1ca2c87546e1675f44f6234d933639b65fe",
    "outcome_stats": "2a46b91aed0ea7409a5d2bd95e745b128676d82560337d3061a043b7a97134ce",
    "get_episode_facts": "3e6738325afd0ca684f69a37753f773ebb1f8aa15756fb0a83fa04d650ebc59e",
    "run_attempt": "47b038bf99909b6f75d593ecf517c7895b652195dce680eabc0cdf5e9f875d88",
    "finish": "95d84a0a135173200097ade7f8c08b4ff07402c51ca24d4ac7b5dd510d2426d3",
}


def _walk_keywords(node: Any, found: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in cast("dict[str, Any]", node).items():
            found.add(key)
            if key == "properties":
                for sub in cast("dict[str, Any]", value).values():
                    _walk_keywords(sub, found)
            else:
                _walk_keywords(value, found)
    elif isinstance(node, list):
        for item in cast("list[Any]", node):
            _walk_keywords(item, found)


def test_tool_registry_names_and_split() -> None:
    assert tuple(AGENT_TOOL_ARG_MODELS) == (*AGENT_SEARCH_TOOL_NAMES, *AGENT_ACTION_TOOL_NAMES)
    assert AGENT_SEARCH_TOOL_NAMES == (
        "search_past_cases",
        "similar_to_current",
        "outcome_stats",
        "get_episode_facts",
    )
    assert AGENT_ACTION_TOOL_NAMES == ("run_attempt", "finish")
    assert AGENT_TOOL_ARG_MODELS["run_attempt"] is RunAttemptArgs
    assert AGENT_TOOL_ARG_MODELS["finish"] is FinishArgs


@pytest.mark.parametrize("name", list(AGENT_TOOL_ARG_MODELS))
def test_tool_schemas_are_gemini_compatible_and_pinned(name: str) -> None:
    model = AGENT_TOOL_ARG_MODELS[name]
    schema = gemini_response_schema(model)
    found: set[str] = set()
    _walk_keywords(schema, found)
    assert found <= GEMINI_SCHEMA_KEYWORDS, sorted(found - GEMINI_SCHEMA_KEYWORDS)
    assert schema["type"] == "object"
    json.dumps(schema, allow_nan=False)
    assert er_schemas_sha256([model]) == EXPECTED_ARG_SHA256[name]  # a change is a new partition


def test_search_past_cases_args() -> None:
    assert SearchPastCasesArgs().top_k == 3  # every field optional
    full = SearchPastCasesArgs(
        text=" slip on a steel cylinder ",
        robot_model="franka_panda",
        task_type="pick_and_place",
        object_shape="cylinder",
        outcome="slip",
        top_k=5,
    )
    assert full.text == "slip on a steel cylinder"
    for outcome in ("success", "failure", "slip", "drop", "collision", "timeout"):
        assert SearchPastCasesArgs(outcome=outcome).outcome == outcome  # pyright: ignore[reportArgumentType]
    for bad in (
        {"top_k": 0},
        {"top_k": 6},
        {"text": "  "},
        {"text": "x" * 201},
        {"robot_model": "ur5"},
        {"task_type": "juggling"},
        {"object_shape": "torus"},
        {"outcome": "divergence"},
        {"unknown": 1},
    ):
        _bad(SearchPastCasesArgs, bad)


def test_similar_to_current_args() -> None:
    args = SimilarToCurrentArgs.model_validate(
        {
            "reference": "seg-1",
            "keep": ["robot_model", "robot_model", "task_type"],
            "vary": ["object"],
        }
    )
    assert [a.value for a in args.keep] == ["robot_model", "task_type"]  # de-duplicated
    assert args.outcome is None and args.top_k == 3
    assert SimilarToCurrentArgs(reference="seg-1", outcome="opposite").outcome == "opposite"  # pyright: ignore[reportArgumentType]
    for bad in (
        {},
        {"reference": ""},
        {"reference": "x" * 129},
        {"reference": "s", "keep": ["colour"]},
        {"reference": "s", "outcome": "failure"},
        {"reference": "s", "top_k": 6},
    ):
        _bad(SimilarToCurrentArgs, bad)


def test_outcome_stats_and_get_episode_facts_args() -> None:
    assert OutcomeStatsArgs().task_type is None
    assert OutcomeStatsArgs(material_class="metal", controller_style="aggressive")
    for bad in ({"material_class": "glass"}, {"controller_style": "reckless"}, {"top_k": 3}):
        _bad(OutcomeStatsArgs, bad)
    assert GetEpisodeFactsArgs(episode_id=ULID).episode_id == ULID
    _bad(GetEpisodeFactsArgs, {"episode_id": "ep-1"})
    _bad(GetEpisodeFactsArgs, {})


def test_run_attempt_and_finish_args() -> None:
    ok = {
        "grasp_strength": 0.5,
        "approach_speed_mps": 0.3,
        "lift_speed_mps": 0.2,
        "ik_gain_per_sec": 6,
    }
    assert RunAttemptArgs.model_validate(ok).ik_gain_per_sec == 6.0
    for key, value in (
        ("grasp_strength", 1.01),
        ("grasp_strength", -0.01),
        ("approach_speed_mps", 0.04),
        ("lift_speed_mps", 1.5),
        ("ik_gain_per_sec", 0.5),
        ("ik_gain_per_sec", 31),
        ("grasp_strength", math.nan),
    ):
        _bad(RunAttemptArgs, {**ok, key: value})
    _bad(RunAttemptArgs, {k: v for k, v in ok.items() if k != "lift_speed_mps"})
    _bad(RunAttemptArgs, {**ok, "waypoint_jitter_m": 0.01})  # the action space is four knobs
    assert FinishArgs().attempt_index is None and FinishArgs(attempt_index=2).attempt_index == 2
    _bad(FinishArgs, {"attempt_index": -1})
    _bad(FinishArgs, {"attempt_index": 1.5})


# ====================================================================================== agent trace
def _trace() -> dict[str, Any]:
    return json.loads(_bytes("agent_trace.json"))


def _tmut(**changes: Any) -> dict[str, Any]:
    data = _trace()
    data.update(changes)
    return data


def test_agent_trace_fixture_is_canonical_and_pinned() -> None:
    raw = _bytes("agent_trace.json")
    trace = ERAgentTraceRecord.from_canonical_bytes(raw)
    assert trace.sha256() == hashlib.sha256(raw).hexdigest() == _pin("agent_trace.sha256")
    assert json.loads(raw)["schema"] == "er-agent-trace-v1"
    assert [t.tool_call.name for t in trace.turns if t.tool_call] == [
        "search_past_cases",
        "run_attempt",
        "finish",
    ]
    assert len(trace.turns) == 3 and trace.reveal is None and trace.arm == "t"
    assert trace.partition.prompt_version == "er-agent-v1"
    assert all(t.thought_signature for t in trace.turns)  # opaque strings, stored unchanged
    assert trace.partition.options["store"] is False
    # no timestamps, paths or secrets anywhere in the file
    for forbidden in ("/Users", "file://", "api_key", "created_at", "timestamp"):
        assert forbidden not in raw.decode()


def test_invalid_agent_trace_fixture() -> None:
    _bad(ERAgentTraceRecord, _load("agent_trace_invalid.json"), "grasp_strength")


def test_agent_trace_accepts_the_harness_reveal_after_the_run() -> None:
    data = _tmut(
        reveal=[
            {"attempt_index": 1, "task_success": True, "failure_mode": "none", "duration_sec": 10.0}
        ]
    )
    trace = ERAgentTraceRecord.model_validate(data)
    assert trace.reveal is not None and trace.reveal[0].task_success is True
    assert ERAgentTraceRecord.from_canonical_bytes(trace.canonical_bytes()) == trace


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (_tmut(arm="s"), "arm"),
        (_tmut(task_id="e1__007"), "task_id"),
        (_tmut(task_id="a/b"), "task_id"),
        (_tmut(turns=[]), "turns"),
        (_tmut(schema="er-agent-trace-v2"), "schema"),
        (_tmut(final={"finish_attempt_index": 7, "ended_by": "finish"}), "name an attempt"),
        (_tmut(final={"finish_attempt_index": None, "ended_by": "finish"}), "only without"),
        (_tmut(final={"finish_attempt_index": 1, "ended_by": "no_attempt"}), "no_attempt"),
        (_tmut(final={"finish_attempt_index": 1, "ended_by": "sleep"}), "ended_by"),
        (
            _tmut(
                reveal=[
                    {
                        "attempt_index": 9,
                        "task_success": False,
                        "failure_mode": "slip",
                        "duration_sec": 4.0,
                    }
                ]
            ),
            "reveal",
        ),
        (
            _tmut(
                reveal=[
                    {
                        "attempt_index": 1,
                        "task_success": False,
                        "failure_mode": "melted",
                        "duration_sec": 4.0,
                    }
                ]
            ),
            "failure_mode",
        ),
        (
            _tmut(
                reveal=[
                    {
                        "attempt_index": 1,
                        "task_success": False,
                        "failure_mode": "slip",
                        "duration_sec": 0.0,
                    }
                ]
            ),
            "duration_sec",
        ),
    ],
)
def test_agent_trace_rejects(data: Any, match: str) -> None:
    _bad(ERAgentTraceRecord, data, match)


def _tm(path: str, value: Any) -> dict[str, Any]:
    data = _trace()
    node: Any = data
    *parents, last = path.split(".")
    for key in parents:
        node = node[int(key)] if key.isdigit() else node[key]
    node[int(last) if last.isdigit() else last] = value
    return data


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (_tm("turns.1.index", 4), "turn indices"),
        (_tm("turns.2.tool_call.name", "teleport"), "calls one of"),
        (_tm("turns.0.tool_call.name", "teleport"), "calls one of"),
        (_tm("turns.0.tool_call", None), "made a call"),
        (_tm("turns.0.tool_call.arguments_json", '{"top_k": 3}'), "canonical"),
        (_tm("turns.0.tool_call.arguments_json", '["a"]'), "object"),
        (_tm("turns.0.tool_call.arguments_json", "{"), "arguments_json"),
        (_tm("turns.0.tool_call.arguments_json", '{"top_k":9}'), "top_k"),
        (_tm("turns.0.response_sha256", "0" * 64), "sha256 of response_text"),
        (_tm("turns.0.response_text", None), "go together"),
        (_tm("turns.0.error_class", "transient"), "no error_class"),
        (_tm("turns.0.status", "failed"), "error_class"),
        (_tm("turns.0.status", "pending"), "status"),
        (_tm("turns.0.request_sha256", "xyz"), "request_sha256"),
        (_tm("attempts.0.frame_sha256s", []), "parallel"),
        (_tm("attempts.0.frame_times_sec", [0.0, 3.3, 3.0, 10.0]), "decrease"),
        (_tm("attempts.0.attempt_key", "abc"), "attempt_key"),
        (_tm("attempts.0.args.grasp_strength", 2.0), "grasp_strength"),
        (_tm("turns.0.usage", {"input_tokens": -1, "output_tokens": 0}), "input_tokens"),
    ],
)
def test_agent_trace_turn_and_attempt_rules(data: Any, match: str) -> None:
    _bad(ERAgentTraceRecord, data, match)


def test_failed_turn_keeps_raw_text_and_an_error_class() -> None:
    data = _trace()
    turn = data["turns"][0]
    turn.update(status="failed", error_class="invalid_output", tool_call=None)
    trace = ERAgentTraceRecord.model_validate(data)
    assert (
        trace.turns[0].status == "failed" and trace.turns[0].response_text == turn["response_text"]
    )


def test_ended_by_finish_needs_a_finish_call_and_other_endings_do_not() -> None:
    data = _trace()
    data["turns"] = data["turns"][:2]
    data["final"] = {"finish_attempt_index": 1, "ended_by": "finish"}
    _bad(ERAgentTraceRecord, data, "calls finish")
    for ended in ("step_cap", "attempt_cap_forced"):
        data["final"] = {"finish_attempt_index": 1, "ended_by": ended}
        assert ERAgentTraceRecord.model_validate(data).final.ended_by == ended
    data["attempts"], data["final"] = [], {"finish_attempt_index": None, "ended_by": "no_attempt"}
    assert ERAgentTraceRecord.model_validate(data).final.finish_attempt_index is None


def test_attempt_indices_must_be_consecutive() -> None:
    data = _trace()
    second = copy.deepcopy(data["attempts"][0])
    second["index"] = 3
    data["attempts"].append(second)
    _bad(ERAgentTraceRecord, data, "consecutive")
    second["index"] = 2
    data["final"] = {"finish_attempt_index": 2, "ended_by": "finish"}
    assert len(ERAgentTraceRecord.model_validate(data).attempts) == 2


# ============================================== providers.base: agent turn contracts
def _frame(label: str = "I0", t_sec: float = 0.0, value: int = 0) -> ERFrame:
    image = np.full((4, 6, 3), value, dtype=np.uint8)
    return ERFrame(image=image, t_sec=t_sec, camera="third_person_cam", label=label)


def _declaration(name: str = "finish", description: str = "End the episode.") -> ERToolDeclaration:
    return ERToolDeclaration(
        name=name,
        description=description,
        parameters_schema=gemini_response_schema(FinishArgs),
    )


def _history() -> tuple[ERAgentMessage, ...]:
    call = ERToolCall(call_id="c1", name="run_attempt", arguments={"grasp_strength": 0.5})
    return (
        ERAgentMessage(role="user", text="Task: lift the cylinder.", frames=(_frame(),)),
        ERAgentMessage(role="model", text="Trying.", tool_calls=(call,), thought_signature="sig1"),
        ERAgentMessage(
            role="tool",
            tool_results=(ERToolResult(call_id="c1", name="run_attempt", text="Attempt 1 ran."),),
            frames=(_frame("A1F0", 0.0, 7),),
        ),
    )


def _request(**changes: Any) -> ERAgentRequest:
    base: dict[str, Any] = {
        "system_instruction": "You control a robot arm.",
        "messages": _history(),
        "tools": (_declaration(),),
        "max_output_tokens": 2048,
    }
    base.update(changes)
    return ERAgentRequest(**base)


def test_tool_declaration_validation_and_digest() -> None:
    declaration = _declaration()
    assert declaration.schema_sha256 == _declaration().schema_sha256
    assert declaration.schema_sha256 != _declaration(description="Stop.").schema_sha256
    assert declaration.schema_sha256 != _declaration(name="finish2").schema_sha256
    for bad in ("Finish", "1finish", "fin ish", "", "x" * 65):
        with pytest.raises(ValidationError):
            _declaration(name=bad)
    with pytest.raises(ValidationError):
        _declaration(description=" ")
    with pytest.raises(ValidationError):
        ERToolDeclaration(name="f", description="d", parameters_schema={"type": "string"})
    with pytest.raises(ValidationError):
        ERToolDeclaration(
            name="f", description="d", parameters_schema={"type": "object", "minimum": math.nan}
        )


def test_tool_call_and_result() -> None:
    call = ERToolCall(call_id="c1", name="run_attempt", arguments={"b": 1, "a": [1.5, None]})
    assert call.arguments_json == '{"a":[1.5,null],"b":1}'
    assert ERToolCall(call_id="c2", name="finish").arguments == {}
    with pytest.raises(ValidationError):
        ERToolCall(call_id="c1", name="x", arguments={"v": math.nan})
    with pytest.raises(ValidationError):
        ERToolCall(call_id="", name="x")
    with pytest.raises(ValidationError):
        ERToolResult(call_id="c1", name="x", text="")
    assert ERToolResult(call_id="c1", name="x", text="boom", is_error=True).is_error


def test_agent_message_role_rules() -> None:
    call = ERToolCall(call_id="c1", name="finish")
    result = ERToolResult(call_id="c1", name="finish", text="ok")
    assert ERAgentMessage(role="user", frames=(_frame(),)).text == ""
    assert ERAgentMessage(role="model", tool_calls=(call,)).tool_calls == (call,)
    assert ERAgentMessage(role="tool", tool_results=(result,), text="note").text == "note"
    for kwargs in (
        {"role": "user"},  # empty
        {"role": "user", "text": "hi", "tool_calls": (call,)},
        {"role": "user", "text": "hi", "thought_signature": "s"},
        {"role": "model"},  # empty
        {"role": "model", "text": "hi", "frames": (_frame(),)},
        {"role": "model", "text": "hi", "tool_results": (result,)},
        {"role": "model", "tool_calls": (call, call)},  # duplicate call id
        {"role": "tool"},
        {"role": "tool", "tool_results": (result, result)},
        {"role": "tool", "tool_results": (result,), "tool_calls": (call,)},
        {"role": "tool", "tool_results": (result,), "thought_signature": "s"},
        {"role": "model", "text": "hi", "thought_signature": ""},
    ):
        with pytest.raises(ValueError):
            ERAgentMessage(**kwargs)  # pyright: ignore[reportArgumentType]


def test_agent_request_sequence_rules() -> None:
    request = _request()
    assert len(request.messages) == 3 and request.thinking_level == "low"
    user, model, tool = request.messages
    remind = ERAgentMessage(role="user", text="Call a tool.")
    answered = (user, model, tool, remind)
    assert len(_request(messages=answered).messages) == 4
    with pytest.raises(ValueError, match="first message"):
        _request(messages=(model, tool))
    with pytest.raises(ValueError, match="last message"):
        _request(messages=(user, model))
    with pytest.raises(ValueError, match="every tool call"):
        _request(messages=(user, model, remind))
    with pytest.raises(ValueError, match="answer exactly"):
        _request(messages=(user, tool))  # a result with no call before it
    wrong = ERAgentMessage(
        role="tool", tool_results=(ERToolResult(call_id="zz", name="run_attempt", text="x"),)
    )
    with pytest.raises(ValueError, match="answer exactly"):
        _request(messages=(user, model, wrong))
    # a model message without calls is answered by a user reminder, never by a tool message
    silent = ERAgentMessage(role="model", text="I think.")
    with pytest.raises(ValueError, match="answer exactly"):
        _request(messages=(user, silent, tool))
    assert len(_request(messages=(user, silent, remind)).messages) == 3
    # a call id may not be reused later in the history
    with pytest.raises(ValueError, match="unique"):
        _request(messages=(*request.messages, model, tool))


@pytest.mark.parametrize(
    "changes",
    [
        {"system_instruction": " "},
        {"max_output_tokens": 0},
        {"thinking_level": "extreme"},
        {"messages": ()},
        {"tools": ()},
        {"tools": (_declaration(), _declaration())},
    ],
)
def test_agent_request_rejects(changes: dict[str, Any]) -> None:
    with pytest.raises((ValueError, TypeError)):
        _request(**changes)


def test_agent_request_content_hash_is_stable_and_sensitive() -> None:
    digest = _request().content_sha256
    assert digest == _request().content_sha256 and len(digest) == 64
    assert _request(system_instruction="Other.").content_sha256 != digest
    assert _request(max_output_tokens=1024).content_sha256 != digest
    assert _request(thinking_level="high").content_sha256 != digest
    assert _request(tools=(_declaration(description="Stop."),)).content_sha256 != digest
    user, model, tool = _history()
    other_pixels = ERAgentMessage(role="user", text=user.text, frames=(_frame(value=1),))
    assert _request(messages=(other_pixels, model, tool)).content_sha256 != digest
    other_signature = ERAgentMessage(
        role="model", text=model.text, tool_calls=model.tool_calls, thought_signature="sig2"
    )
    assert _request(messages=(user, other_signature, tool)).content_sha256 != digest
    other_args = ERAgentMessage(
        role="model",
        text=model.text,
        tool_calls=(
            ERToolCall(call_id="c1", name="run_attempt", arguments={"grasp_strength": 0.6}),
        ),
        thought_signature="sig1",
    )
    assert _request(messages=(user, other_args, tool)).content_sha256 != digest
    # the frames are identified by their pixels, not by object identity
    same = ERAgentMessage(role="user", text=user.text, frames=(_frame(),))
    assert _request(messages=(same, model, tool)).content_sha256 == digest


def test_agent_turn_and_protocol() -> None:
    call = ERToolCall(call_id="c1", name="finish", arguments={"attempt_index": 1})
    turn = ERAgentTurn(
        text="",
        tool_calls=[call],  # pyright: ignore[reportArgumentType]
        thought_signature="sig",
        usage=None,
        request_sha256=_sha("r"),
        response_text="call finish",
    )
    assert turn.tool_calls == (call,) and turn.served_model_version is None
    with pytest.raises(ValueError, match="request_sha256"):
        ERAgentTurn(
            text="",
            tool_calls=(),
            thought_signature=None,
            usage=None,
            request_sha256="abc",
            response_text="x",
        )
    with pytest.raises(ValueError, match="thought_signature"):
        ERAgentTurn(
            text="",
            tool_calls=(),
            thought_signature="",
            usage=None,
            request_sha256=_sha("r"),
            response_text="x",
        )

    class _Agent:
        @property
        def info(self) -> ProviderInfo:
            return ProviderInfo(provider="mock", model="m", tier=Tier.MOCK, task="er_agent")

        def close(self) -> None:
            return None

        def agent_turn(
            self, request: ERAgentRequest, *, timeout_sec: float | None = None
        ) -> ERAgentTurn:
            return turn

    class _NoTurn:
        @property
        def info(self) -> ProviderInfo:
            return ProviderInfo(provider="mock", model="m", tier=Tier.MOCK)

        def close(self) -> None:
            return None

    assert isinstance(_Agent(), ERAgentReasoner) and isinstance(_Agent(), Provider)
    assert not isinstance(_NoTurn(), ERAgentReasoner)
    assert _Agent().agent_turn(_request()) is turn
