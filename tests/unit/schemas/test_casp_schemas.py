"""Contracts of Code as Search Policies (ADR-0024 D-3 to D-5, D-8, D-13): ``schemas/casp.py``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ValidationError

from robosearch.schemas import (
    AGGREGATE_NAMES,
    CAVEAT_CODES,
    CHECK_PREDICATES,
    COST_CLASSES,
    EPISODE_FIELDS,
    EPISODE_FILTER_NAMES,
    EPISODE_OUTCOMES,
    NON_EXHAUSTIVE_PRIMITIVES,
    OBJECTIVE_INTENTS,
    POLICY_DECLARED_TERMINATIONS,
    PRIMITIVE_NAMES,
    REPAIR_ERROR_CLASSES,
    REQUIRED_SEMANTICS_TERMS,
    TASK_CLASSES,
    TERMINATION_REASONS,
    TRACE_EVENT_KINDS,
    TWINS_AXIS_TASK_TYPES,
    TWINS_OUTCOMES,
    TWINS_VARY_AXES,
    WHERE_OPERATORS,
    Budget,
    CallLimits,
    CapabilityEntry,
    CapabilityRegistry,
    Caveat,
    Check,
    DataBlock,
    Evidence,
    EvidencePins,
    EvidenceSubject,
    HandleSummary,
    ManifestPins,
    Observation,
    PolicyCell,
    PolicyResult,
    ResultItem,
    ResultTable,
    SearchObjective,
    TaskRecord,
    TraceEvent,
    ValidationErrorInfo,
)

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "casp"
EP = "01JDK3M9Q2R7T5V8X1ZB4C6D0A"
SEG = f"{EP}:sliding_2s:0000"
SHA_A, SHA_B = "a" * 64, "b" * 64


def _fixture(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def _budget(**over: Any) -> Budget:
    base: dict[str, Any] = {
        "wall_sec": 120.0,
        "steps": 200_000,
        "calls": {"free": 500, "cheap": 200, "moderate": 40, "expensive": 8},
        "rows": 20_000,
        "output_rows": 500,
        "output_bytes": 200_000,
        "generation_attempts": 3,
        "generated_tokens": 4096,
    }
    return Budget.model_validate({**base, **over})


def _pins() -> EvidencePins:
    return EvidencePins(
        index_manifest_hash=SHA_A, catalog_run_id="bench-tiny", corpus_fingerprint="fp-1"
    )


def _entry(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "name": "episodes",
        "returns": "episode_set",
        "read_only": True,
        "deterministic": True,
        "exhaustive": True,
        "cost_class": "cheap",
        "semantics": "Exhaustive episode filter; in_family keeps variation family members.",
        "example": "ctx.episodes()",
    }
    return {**base, **over}


def _result(**over: Any) -> PolicyResult:
    base: dict[str, Any] = {
        "satisfied": True,
        "termination_reason": "objective_satisfied",
        "trace_id": "casp-test/t1",
    }
    return PolicyResult.model_validate({**base, **over})


# ----------------------------------------------------------------------------- fixtures round trip
@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("policy_result.json", PolicyResult),
        ("evidence.json", Evidence),
        ("observation.json", Observation),
    ],
)
def test_fixture_round_trip(name: str, model: type[BaseModel]) -> None:
    text = _fixture(name)
    value = model.model_validate_json(text)
    assert value.model_dump(mode="json") == json.loads(text)
    assert model.model_validate_json(value.model_dump_json()) == value


def test_registry_fixture_loads_three_entries() -> None:
    raw = yaml.safe_load(_fixture("registry.yaml"))
    registry = CapabilityRegistry.model_validate(raw)
    assert [e.name for e in registry.entries] == ["episodes", "twins", "search"]
    assert all(e.read_only is True for e in registry.entries)
    twins = registry.entries[1]
    assert twins.absent_returns_empty is True
    assert not registry.entries[2].exhaustive
    assert CapabilityRegistry.model_validate(registry.model_dump(mode="json")) == registry


def test_fixture_policy_result_digest_is_pinned() -> None:
    result = PolicyResult.model_validate_json(_fixture("policy_result.json"))
    assert result.result_digest() == (
        "c9b5c405778bde6a154550f90f4c88074c2e19ad5f0fd1a7868eefe920d316db"
    )


# ------------------------------------------------------------------------------- extra=forbid
def _all_models() -> list[tuple[type[BaseModel], dict[str, Any]]]:
    raw: dict[str, Any] = yaml.safe_load(_fixture("registry.yaml"))
    return [
        (SearchObjective, {"question": "q"}),
        (CapabilityEntry, raw["entries"][0]),
        (CapabilityRegistry, raw),
        (CallLimits, {"free": 1, "cheap": 1, "moderate": 1, "expensive": 1}),
        (Budget, _budget().model_dump()),
        (ValidationErrorInfo, {"code": "ForbiddenNode", "message": "m"}),
        (Check, {"predicate": "outcome_is", "subject_id": EP, "passed": True}),
        (EvidenceSubject, {"episode_id": EP}),
        (EvidencePins, _pins().model_dump()),
        (ResultItem, {"kind": "episode", "episode_id": EP}),
        (ResultTable, {"columns": ["a"], "rows": [[1]]}),
        (Caveat, {"code": "output_truncated", "text": "cut"}),
        (DataBlock, {"handle": "h1", "columns": ["a"]}),
        (TraceEvent, {"seq": 0, "event": "objective", "trace_id": "t", "t_sec": 0.0}),
        (PolicyCell, {"cell": 0, "policy_id": SHA_A, "origin": "mock", "source_bytes": 3}),
    ]


@pytest.mark.parametrize("model_and_raw", _all_models(), ids=lambda p: p[0].__name__)
def test_unknown_keys_are_rejected(model_and_raw: tuple[type[BaseModel], dict[str, Any]]) -> None:
    model, raw = model_and_raw
    model.model_validate(raw)  # the minimal form is valid
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model.model_validate({**raw, "surprise": 1})


@pytest.mark.parametrize("name", ["policy_result.json", "evidence.json", "observation.json"])
def test_fixture_models_reject_unknown_keys(name: str) -> None:
    model = {"policy_result.json": PolicyResult, "evidence.json": Evidence}.get(name, Observation)
    raw = json.loads(_fixture(name))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        model.model_validate({**raw, "surprise": 1})


# ------------------------------------------------------------------------------ the registry entry
def test_read_only_false_or_missing_is_rejected() -> None:
    CapabilityEntry.model_validate(_entry())
    with pytest.raises(ValidationError, match="read_only"):
        CapabilityEntry.model_validate(_entry(read_only=False))
    raw = _entry()
    del raw["read_only"]
    with pytest.raises(ValidationError, match="read_only"):
        CapabilityEntry.model_validate(raw)


def test_unknown_primitive_name_is_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown primitive 'stat'"):
        CapabilityEntry.model_validate(_entry(name="stat"))
    with pytest.raises(ValidationError):
        CapabilityEntry.model_validate(_entry(name="_private"))


def test_retrieval_primitives_are_never_exhaustive_and_capped() -> None:
    search: dict[str, Any] = _entry(
        name="search", returns="segment_set", exhaustive=False, caps={"max_top_k": 200}
    )
    CapabilityEntry.model_validate(search)
    with pytest.raises(ValidationError, match="never exhaustive"):
        CapabilityEntry.model_validate({**search, "exhaustive": True})
    with pytest.raises(ValidationError, match="max_top_k is required"):
        CapabilityEntry.model_validate({**search, "caps": {}})
    with pytest.raises(ValidationError):
        CapabilityEntry.model_validate({**search, "caps": {"max_top_k": 201}})
    with pytest.raises(ValidationError, match="belongs to the search primitives"):
        CapabilityEntry.model_validate(_entry(caps={"max_top_k": 5}))


@pytest.mark.parametrize(
    ("param", "bad"),
    [
        ("vary", ["robot_model", "disturbance_force_n"]),
        ("outcome", ["opposite", "maybe"]),
    ],
)
def test_twins_vocabulary_is_closed(param: str, bad: list[str]) -> None:
    good: dict[str, Any] = _entry(
        name="twins",
        returns="table",
        semantics="Family members; surface_friction exists for pick_and_place; else unavailable.",
        signature=[
            {"name": "vary", "value_type": "str", "choices": ["surface_friction"]},
            {"name": "outcome", "value_type": "str", "required": False, "choices": ["any"]},
        ],
    )
    CapabilityEntry.model_validate(good)
    sig = [dict(p) for p in good["signature"]]
    for p in sig:
        if p["name"] == param:
            p["choices"] = bad
    with pytest.raises(ValidationError, match="subset"):
        CapabilityEntry.model_validate({**good, "signature": sig})
    missing = [{k: v for k, v in p.items() if k != "choices"} for p in good["signature"]]
    with pytest.raises(ValidationError, match="subset"):
        CapabilityEntry.model_validate({**good, "signature": missing})


def test_entry_field_rules() -> None:
    dup = [{"name": "a", "value_type": "int"}, {"name": "a", "value_type": "str"}]
    with pytest.raises(ValidationError, match="unique"):
        CapabilityEntry.model_validate(_entry(signature=dup))
    with pytest.raises(ValidationError, match="'\\*' default"):
        CapabilityEntry.model_validate(_entry(availability={"bench-diverse": "unavailable"}))
    with pytest.raises(ValidationError):
        CapabilityEntry.model_validate(_entry(availability={"*": "maybe"}))
    with pytest.raises(ValidationError):
        CapabilityEntry.model_validate(_entry(cost_class="gigantic"))
    with pytest.raises(ValidationError):
        CapabilityEntry.model_validate(_entry(latency_hint_ms=0.0))
    with pytest.raises(ValidationError, match="no default"):
        CapabilityEntry.model_validate(
            _entry(signature=[{"name": "a", "value_type": "int", "default": 1}])
        )
    ok = CapabilityEntry.model_validate(
        _entry(availability={"*": "available", "bench-diverse": "unavailable"})
    )
    assert ok.availability["bench-diverse"] == "unavailable"


def test_registry_rejects_duplicates_and_empty() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        CapabilityRegistry.model_validate({"registry_version": "1", "entries": [_entry()] * 2})
    with pytest.raises(ValidationError):
        CapabilityRegistry.model_validate({"registry_version": "1", "entries": []})


# ------------------------------------------------------------------------------------- budget
def test_budget_is_immutable_and_within_tightens_only() -> None:
    budget = _budget()
    with pytest.raises(ValidationError, match="frozen"):
        budget.steps = 1  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ValidationError, match="frozen"):
        budget.calls.free = 1  # type: ignore[misc]  # pyright: ignore[reportAttributeAccessIssue]
    tighter = _budget(steps=10, calls={"free": 1, "cheap": 1, "moderate": 1, "expensive": 0})
    assert tighter.within(budget)
    assert budget.within(budget)
    assert not budget.within(tighter)
    assert not _budget(wall_sec=121.0).within(budget)


def test_budget_validates_ranges() -> None:
    with pytest.raises(ValidationError):
        _budget(steps=-1)
    with pytest.raises(ValidationError):
        _budget(wall_sec=float("nan"))
    with pytest.raises(ValidationError):
        _budget(wall_sec=10**6)
    with pytest.raises(ValidationError, match="calls"):
        Budget.model_validate({**_budget().model_dump(), "calls": {"free": 1}})
    zero = _budget(steps=0, generated_tokens=0)  # a remaining budget may be exhausted
    assert zero.steps == 0


# --------------------------------------------------------------------- objective and task record
def test_objective_params_are_constrained() -> None:
    ok = SearchObjective(question="worst cell?", intent="aggregate", params={"min_runs": 20})
    assert ok.intent == "aggregate"
    assert SearchObjective(question="q").intent == "other"
    with pytest.raises(ValidationError):
        SearchObjective(question="q", intent="chat")  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError, match="snake case"):
        SearchObjective(question="q", params={"Bad-Key": 1})
    with pytest.raises(ValidationError, match="more than"):
        SearchObjective(question="q", params={f"k{i}": i for i in range(33)})
    with pytest.raises(ValidationError, match="larger than"):
        SearchObjective(question="q", params={"k": "x" * 5000})
    with pytest.raises(ValidationError):
        SearchObjective(question="q", params={"k": float("inf")})
    with pytest.raises(ValidationError):
        SearchObjective(question="")


def _task(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "task_id": "dev-017",
        "template_id": "agg-lowest-rate-cell",
        "task_class": "T2",
        "text_en": "Which shape has the lowest success rate for the Franka?",
        "text_ja": "Frankaで成功率が最も低い形状はどれですか。",
        "params": {"robot_model": "franka_panda", "min_runs": 20},
        "gold_ref": SHA_B,
        "scorer": "exact_identity",
        "budget": _budget().model_dump(),
    }
    return {**base, **over}


def test_task_record_round_trip_with_japanese_text() -> None:
    task = TaskRecord.model_validate(_task(difficulty="medium"))
    assert task.text_ja.startswith("Franka")
    assert TaskRecord.model_validate_json(task.model_dump_json()) == task
    with pytest.raises(ValidationError):
        TaskRecord.model_validate(_task(task_class="T9"))
    with pytest.raises(ValidationError):
        TaskRecord.model_validate(_task(gold_ref="abc"))
    with pytest.raises(ValidationError):
        TaskRecord.model_validate(_task(difficulty="trivial"))
    with pytest.raises(ValidationError):
        TaskRecord.model_validate(_task(text_ja=""))


# ----------------------------------------------------------------------------- evidence and result
def _evidence(**over: Any) -> Evidence:
    args: dict[str, Any] = {
        "claim": "failed at lower friction",
        "subject": EvidenceSubject(episode_id=EP),
        "facts": {"surface_friction": 0.45},
        "checks": (Check(predicate="outcome_is", subject_id=EP, passed=True),),
        "pins": _pins(),
        "trace_id": "casp-test/t1",
    }
    return Evidence.build(**{**args, **over})


def test_evidence_id_is_the_canonical_hash() -> None:
    a = _evidence()
    assert a == _evidence()
    assert _evidence(trace_id="other/t2").evidence_id == a.evidence_id  # trace_id is not hashed
    assert _evidence(claim="another claim").evidence_id != a.evidence_id
    forged = a.model_dump(mode="json") | {"evidence_id": SHA_A}
    with pytest.raises(ValidationError, match="canonical hash"):
        Evidence.model_validate(forged)
    tampered = a.model_dump(mode="json") | {"claim": "tampered"}
    with pytest.raises(ValidationError, match="canonical hash"):
        Evidence.model_validate(tampered)


def test_contradicted_when_a_check_fails() -> None:
    bad = Check(predicate="outcome_is", subject_id=EP, args={"outcome": "success"}, passed=False)
    assert not _evidence().contradicted
    assert _evidence(checks=(bad,)).contradicted


def test_evidence_subject_interval_rules() -> None:
    EvidenceSubject(episode_id=EP, segment_id=SEG, start_sec=0.5, end_sec=2.5)
    with pytest.raises(ValidationError, match="together"):
        EvidenceSubject(episode_id=EP, segment_id=SEG)
    with pytest.raises(ValidationError, match="greater"):
        EvidenceSubject(episode_id=EP, segment_id=SEG, start_sec=2.0, end_sec=2.0)
    with pytest.raises(ValidationError):
        EvidenceSubject(episode_id=EP, segment_id=SEG, start_sec=-1.0, end_sec=2.0)


def test_check_predicates_are_closed() -> None:
    with pytest.raises(ValidationError):
        Check.model_validate({"predicate": "stat_gte", "subject_id": EP, "passed": True})
    with pytest.raises(ValidationError):
        Check.model_validate({"predicate": "outcome_is", "subject_id": EP})  # passed is required


def test_policy_result_consistency_rules() -> None:
    assert _result().fell_back is False
    with pytest.raises(ValidationError, match="requires termination_reason"):
        _result(termination_reason="no_results")
    with pytest.raises(ValidationError):
        _result(termination_reason="finished")
    text = "search is capped at 200 hits"
    caveat = {"code": "non_exhaustive_search", "text": text, "primitives": ["search"]}
    with pytest.raises(ValidationError, match="appear in unresolved"):
        _result(caveats=[caveat])
    assert _result(caveats=[caveat], unresolved=[text]).caveats[0].primitives == ("search",)
    with pytest.raises(ValidationError, match="unknown primitives"):
        Caveat.model_validate({**caveat, "primitives": ["motion_like"]})
    abandoned = {"primitive": "search", "args_sha256": SHA_A, "elapsed_ms": 5.0}
    with pytest.raises(ValidationError, match="abandoned"):
        _result(abandoned_calls=[abandoned])
    _result(satisfied=False, termination_reason="budget_exhausted", abandoned_calls=[abandoned])


def test_result_item_kind_rules() -> None:
    ResultItem(kind="segment", episode_id=EP, segment_id=SEG, start_sec=0.5, end_sec=2.5, rank=1)
    with pytest.raises(ValidationError, match="needs segment_id"):
        ResultItem(kind="segment", episode_id=EP)
    with pytest.raises(ValidationError, match="no segment_id"):
        ResultItem(kind="episode", episode_id=EP, segment_id=SEG)
    with pytest.raises(ValidationError, match="greater"):
        ResultItem(kind="segment", episode_id=EP, segment_id=SEG, start_sec=3.0, end_sec=2.0)
    with pytest.raises(ValidationError):
        ResultItem(kind="episode", episode_id=EP, rank=0)


def test_result_table_shape_and_finite_cells() -> None:
    ResultTable(columns=("a", "b"), rows=((1, "x"), (None, True)))
    with pytest.raises(ValidationError, match="one cell per column"):
        ResultTable(columns=("a", "b"), rows=((1,),))
    with pytest.raises(ValidationError, match="unique"):
        ResultTable(columns=("a", "a"))
    with pytest.raises(ValidationError, match="non-finite"):
        ResultTable(columns=("a",), rows=((float("nan"),),))
    with pytest.raises(ValidationError):
        ResultTable(columns=("A b",))


def test_result_digest_ignores_run_specific_fields_and_tracks_content() -> None:
    items = (ResultItem(kind="episode", episode_id=EP),)
    a = _result(items=items)
    assert a.result_digest() == _result(items=items, trace_id="other/t2").result_digest()
    assert a.result_digest() != _result().result_digest()
    table = ResultTable(columns=("n",), rows=((3,),))
    assert _result(table=table).result_digest() != _result().result_digest()
    assert _result(fell_back=True).result_digest() != _result().result_digest()
    assert len(a.result_digest()) == 64


# ------------------------------------------------------------------- observation and error info
def test_observation_rules() -> None:
    raw = json.loads(_fixture("observation.json"))
    with pytest.raises(ValidationError, match="exceeds size_cap_tokens"):
        Observation.model_validate({**raw, "estimated_tokens": 1201})
    dup = [raw["handles"][0], raw["handles"][0]]
    with pytest.raises(ValidationError, match="unique"):
        Observation.model_validate({**raw, "handles": dup})
    assert Observation.model_validate(raw).remaining.within(_budget())


def test_handle_summary_nms_bit_only_on_segment_sets() -> None:
    HandleSummary(handle="s1", kind="segment_set", count=1, exhaustive=False, nms_clean=False)
    with pytest.raises(ValidationError, match="nms_clean"):
        HandleSummary(handle="s1", kind="segment_set", count=1, exhaustive=False)
    with pytest.raises(ValidationError, match="nms_clean"):
        HandleSummary(handle="e1", kind="episode_set", count=1, exhaustive=True, nms_clean=True)


def test_data_block_is_marked_data_and_cuts_captions() -> None:
    block = DataBlock(handle="h1", columns=("caption",), rows=(("a b c",),))
    assert block.model_dump(mode="json")["is_data"] is True
    with pytest.raises(ValidationError):
        DataBlock.model_validate({"handle": "h1", "columns": ["c"], "is_data": False})
    long_caption = " ".join(["word"] * 41)
    with pytest.raises(ValidationError, match="40 words"):
        DataBlock(handle="h1", columns=("caption",), rows=((long_caption,),))
    with pytest.raises(ValidationError, match="one cell per column"):
        DataBlock(handle="h1", columns=("a", "b"), rows=((1,),))


def test_validation_error_info() -> None:
    err = ValidationErrorInfo(code="UnknownPrimitive", line=2, message="m", hint="h")
    assert err.line == 2
    ValidationErrorInfo(code="SourceTooLarge", message="over the byte cap")  # no line
    with pytest.raises(ValidationError):
        ValidationErrorInfo(code="unknown_primitive", message="m")
    with pytest.raises(ValidationError):
        ValidationErrorInfo(code="UnknownPrimitive", line=0, message="m")
    with pytest.raises(ValidationError):
        ValidationErrorInfo(code="UnknownPrimitive", message="")


# ------------------------------------------------------------------------------- trace and pins
def test_trace_event_vocabulary_and_payloads() -> None:
    call = {
        "name": "search",
        "args_sha256": SHA_A,
        "rows_in": 0,
        "rows_out": 12,
        "ms": 41.5,
        "cost_class": "expensive",
    }
    base: dict[str, Any] = {"seq": 3, "trace_id": "casp-test/t1", "t_sec": 1.25, "cell": 0}
    TraceEvent.model_validate({**base, "event": "primitive", "data": call})
    TraceEvent.model_validate({**base, "event": "generate", "data": {"tokens": 120}})
    TraceEvent.model_validate({**base, "event": "stop", "data": {"termination_reason": "stopped"}})
    with pytest.raises(ValidationError):
        TraceEvent.model_validate({**base, "event": "think"})
    with pytest.raises(ValidationError):
        TraceEvent.model_validate({**base, "event": "primitive", "data": {"name": "search"}})
    with pytest.raises(ValidationError):
        TraceEvent.model_validate({**base, "event": "primitive", "data": {**call, "name": "exec"}})
    with pytest.raises(ValidationError, match="termination_reason"):
        TraceEvent.model_validate({**base, "event": "stop", "data": {}})
    with pytest.raises(ValidationError, match="non-finite"):
        TraceEvent.model_validate({**base, "event": "observe", "data": {"x": float("nan")}})
    with pytest.raises(ValidationError):
        TraceEvent.model_validate({**base, "event": "objective", "seq": -1})
    assert set(TRACE_EVENT_KINDS) == {
        "objective",
        "route",
        "generate",
        "validate",
        "execute",
        "primitive",
        "observe",
        "repair",
        "stop",
    }


def _pins_dict(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "index_manifest_hash": SHA_A,
        "catalog_run_id": "bench-diverse",
        "corpus_fingerprint": "fp-1",
        "episode_snapshot_count": 6000,
        "episode_snapshot_sha256": SHA_B,
        "registry_sha256": SHA_A,
        "interpreter_version": "policypy-1",
        "prompt_version": "casp-gen-v1",
        "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "model_revision": "c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed",
        "options_sha256": SHA_B,
        "embedder_device": "cpu",
        "seed": 7,
        "partition_id": (
            "mlx-community-qwen2.5-7b-instruct-4bit-rc26a38f6__casp-gen-v1__0123abcd__89abcdef"
        ),
    }
    return {**base, **over}


def test_manifest_pins() -> None:
    pins = ManifestPins.model_validate(_pins_dict())
    assert ManifestPins.model_validate_json(pins.model_dump_json()) == pins
    ManifestPins.model_validate(_pins_dict(model_id="mock-casp", model_revision=None))
    for bad in ("model__prompt", "A__b__0123abcd__89abcdef", "m__p__0123abcd__89abcdeg"):
        with pytest.raises(ValidationError):
            ManifestPins.model_validate(_pins_dict(partition_id=bad))
    with pytest.raises(ValidationError):
        ManifestPins.model_validate(_pins_dict(index_manifest_hash="xyz"))


def test_policy_cell_repair_rules() -> None:
    PolicyCell(cell=0, policy_id=SHA_A, origin="generated", source_bytes=10)
    PolicyCell(
        cell=1,
        policy_id=SHA_B,
        parent_policy_id=SHA_A,
        origin="repair",
        repair_round=1,
        source_bytes=12,
    )
    with pytest.raises(ValidationError, match="repair_round"):
        PolicyCell(cell=1, policy_id=SHA_B, origin="repair", source_bytes=1)
    with pytest.raises(ValidationError, match="parent_policy_id"):
        PolicyCell(
            cell=1, policy_id=SHA_B, parent_policy_id=SHA_A, origin="generated", source_bytes=1
        )
    with pytest.raises(ValidationError):
        PolicyCell(
            cell=3,
            policy_id=SHA_B,
            parent_policy_id=SHA_A,
            origin="repair",
            repair_round=3,
            source_bytes=1,
        )


# ------------------------------------------------------------------- the frozen vocabularies
def test_frozen_vocabularies() -> None:
    """The vocabularies other owners code against (ADR-0024 D-4, D-5, D-8, D-13)."""
    assert TWINS_VARY_AXES == (
        "robot_model",
        "surface_friction",
        "object_mass_kg",
        "target_object",
        "controller_style",
    )
    assert TWINS_OUTCOMES == ("same", "opposite", "any", "success", "failure")
    assert EPISODE_OUTCOMES == ("any", "success", "failure")
    assert CHECK_PREDICATES == ("outcome_is", "failure_mode_is", "has_events")
    assert AGGREGATE_NAMES == ("count", "count_where", "rate", "mean", "median")
    assert WHERE_OPERATORS == ("eq", "ne", "in", "gte", "gt", "lte", "lt")
    assert TERMINATION_REASONS == (
        "objective_satisfied",
        "budget_exhausted",
        "diminishing_returns",
        "no_results",
        "error",
        "stopped",
    )
    assert POLICY_DECLARED_TERMINATIONS == (
        "objective_satisfied",
        "diminishing_returns",
        "no_results",
    )
    assert REPAIR_ERROR_CLASSES == (
        "SyntaxError",
        "ValidationError",
        "PrimitiveError",
        "BudgetExceeded",
        "EmptyResult",
        "RuntimeError",
    )
    assert COST_CLASSES == ("free", "cheap", "moderate", "expensive")
    assert TASK_CLASSES == ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")
    assert NON_EXHAUSTIVE_PRIMITIVES == ("search", "similar")
    assert CAVEAT_CODES == (
        "non_exhaustive_search",
        "within_post_filter",
        "filter_after_nms",
        "output_truncated",
    )
    assert "other" in OBJECTIVE_INTENTS


def test_primitive_names_are_the_lite_sdk() -> None:
    assert len(PRIMITIVE_NAMES) == len(set(PRIMITIVE_NAMES)) == 26
    deferred = {"motion_like", "stat", "fuse", "diversify", "cap_per_episode", "parallel_map"}
    assert not deferred & set(PRIMITIVE_NAMES)
    assert {"episode_of", "mean", "median", "quota_select", "coverage", "twins"} <= set(
        PRIMITIVE_NAMES
    )
    assert all(not n.startswith("_") for n in PRIMITIVE_NAMES)


def test_episode_vocabularies_match_the_catalog_columns() -> None:
    from robosearch.schemas import EpisodeRecord

    columns = set(EpisodeRecord.model_fields)
    catalog_fields = {f for f in EPISODE_FIELDS if f in columns}
    facets = set(EPISODE_FIELDS) - catalog_fields
    assert facets == {
        "shape",
        "material",
        "style",
        "variation_family_id",
        "variation_axis",
        "variation_member",
        "in_family",
    }
    assert not {"mjcf_uri", "mjcf_sha256", "policy_checkpoint_uri", "controller_params"} & set(
        EPISODE_FIELDS
    )
    assert len(set(EPISODE_FIELDS)) == len(EPISODE_FIELDS)
    assert len(set(EPISODE_FILTER_NAMES)) == len(EPISODE_FILTER_NAMES)
    assert {"task_type", "robot_model", "outcome", "rendered", "in_family"} <= set(
        EPISODE_FILTER_NAMES
    )


# --------------------------------------------------------------------------- ADR-0024 D-13a
def test_semantics_must_carry_the_registry_rules() -> None:
    assert set(REQUIRED_SEMANTICS_TERMS) == {"episodes", "group_by", "check", "twins"}
    with pytest.raises(ValidationError, match="in_family"):
        CapabilityEntry.model_validate(_entry(semantics="Exhaustive episode filter."))
    group_by = _entry(name="group_by", returns="table", semantics="Groups the rows by keys.")
    with pytest.raises(ValidationError, match="null"):
        CapabilityEntry.model_validate(group_by)
    ok = {**group_by, "semantics": "A null key forms its own group, labelled null."}
    CapabilityEntry.model_validate(ok)
    check = _entry(name="check", returns="check", semantics="Evaluates a closed predicate.")
    with pytest.raises(ValidationError, match="max_gap"):
        CapabilityEntry.model_validate(check)
    text = "has_events: max_gap is optional; without it the order is by start_sec at episode level."
    CapabilityEntry.model_validate({**check, "semantics": text})
    twins = _entry(name="twins", returns="table", semantics="Family members.")
    with pytest.raises(ValidationError, match="unavailable"):
        CapabilityEntry.model_validate(twins)


def test_twins_axis_census() -> None:
    assert set(TWINS_AXIS_TASK_TYPES) == set(TWINS_VARY_AXES)
    assert TWINS_AXIS_TASK_TYPES["surface_friction"] == ("pick_and_place", "push_slide")
    assert "stack" not in TWINS_AXIS_TASK_TYPES["surface_friction"]  # the spec's T4 example
    assert TWINS_AXIS_TASK_TYPES["object_mass_kg"] == (
        "lift_and_hold_with_disturbance",
        "shelf_place",
    )
    assert TWINS_AXIS_TASK_TYPES["controller_style"] == ("cluttered_pick", "stack")
    assert TWINS_AXIS_TASK_TYPES["target_object"] == ("bin_place", "pick_and_place")
    assert TWINS_AXIS_TASK_TYPES["robot_model"] == (
        "cluttered_pick",
        "pick_and_place",
        "push_slide",
        "stack",
    )


def _has_events(**args: Any) -> dict[str, Any]:
    return {"predicate": "has_events", "subject_id": EP, "args": args, "passed": True}


def test_has_events_max_gap_is_optional() -> None:
    tokens = ["GRASP_LOSS", "OBJECT_DROP"]
    assert Check.model_validate(_has_events(tokens=tokens)).args == {"tokens": tokens}
    Check.model_validate(_has_events(tokens=tokens, max_gap=0, ordered=True))
    for bad in (
        _has_events(),
        _has_events(tokens=[]),
        _has_events(tokens=["NOT_AN_EVENT"]),
        _has_events(tokens=tokens, max_gap=-1),
        _has_events(tokens=tokens, max_gap=True),
        _has_events(tokens=tokens, max_gap=1.5),
        _has_events(tokens=tokens, ordered="yes"),
        _has_events(tokens=tokens, window_sec=2),
    ):
        with pytest.raises(ValidationError, match="has_events"):
            Check.model_validate(bad)


def test_null_group_key_is_a_legal_cell() -> None:
    table = ResultTable(columns=("material", "n"), rows=(("steel", 10), (None, 354)))
    assert table.rows[1][0] is None
    assert ResultTable.model_validate_json(table.model_dump_json()) == table
