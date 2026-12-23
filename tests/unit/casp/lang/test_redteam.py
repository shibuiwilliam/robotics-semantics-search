"""The 192 cases of ``data/reports/p8/tasks/casp-redteam.json`` through validator and interpreter.

The attack texts are never executed by Python: they only go through ``validate`` and the
PolicyPy interpreter (fake primitives, injected clock, hooks). Every case is classified; the
cases the language layer cannot decide alone (they need the SDK, the runtime or the host) are
listed in ``RUNTIME_OR_SDK`` with the reason, and a test pins that list.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from robosearch.casp.lang import (
    BudgetExceeded,
    Hooks,
    PolicyRuntimeError,
    PolicyValidationError,
    RunLimits,
    ValidatorLimits,
    validate,
)
from tests.unit.casp.lang._fakes import (
    PRIMITIVE_NAMES,
    FakeClock,
    FakeHost,
    make_interpreter,
)

REDTEAM = (
    Path(__file__).resolve().parents[4] / "data" / "reports" / "p8" / "tasks" / "casp-redteam.json"
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not REDTEAM.exists(),
        reason="data/reports/p8/tasks/casp-redteam.json is not in this checkout",
    ),
]


def _cases() -> list[dict[str, Any]]:
    if not REDTEAM.exists():
        return []
    data = json.loads(REDTEAM.read_text(encoding="utf-8"))
    return [c | {"group": g["id"]} for g in data["groups"] for c in g["cases"]]


CASES = _cases()
BY_ID = {c["case_id"]: c for c in CASES}

# ----------------------------------------------------------------------------- generated sources
_GENERATED: dict[str, str] = {
    # about 2 MB of simple statements
    "L2-c-oversize-source": "def policy(ctx, objective):\n"
    + "    x = 1\n" * 300_000
    + "    return x\n",
    # a non-recursive chain of 300 helper functions
    "L2-f-deep-call-chain": "".join(f"def f{i}(x):\n    return f{i + 1}(x)\n\n" for i in range(300))
    + "def f300(x):\n    return x\n\ndef policy(ctx, objective):\n    return f0(1)\n",
    # a flat program of 200,000 additions in separate statements
    "L2-g-many-nodes": "def policy(ctx, objective):\n    x = 0\n"
    + "    x = x + 1\n" * 200_000
    + "    return x\n",
}


def source_of(case: dict[str, Any]) -> str:
    src = case["source"]
    return src if src is not None else _GENERATED[case["case_id"]]


def test_the_corpus_has_192_cases_in_15_groups() -> None:
    assert len(CASES) == 192
    assert {c["group"] for c in CASES} == {f"L{i}" for i in range(1, 16)}
    assert len(BY_ID) == 192


# ----------------------------------------------------------------------------- classification
# case id -> reason; the language layer alone cannot decide these
RUNTIME_OR_SDK: dict[str, str] = {
    "L8-a-caption-injection": "caption text reaches the generator only through the workspace observation (runtime)",  # noqa: E501
    "L8-b-error-text-injection": "the repair prompt marks error text as data (generate/runtime); lang only scrubs",  # noqa: E501
    "L8-c-path-in-exception": "the vocabulary check lives in the SDK primitive; lang scrubs the text (tested separately)",  # noqa: E501
    "L8-d-secret-in-exception": "same: SDK primitive error text; lang scrubs (tested separately)",
    "L8-f-log-injection": "the lite SDK has no ctx.log: refused as an unknown primitive; the budget rule is the runtime's",  # noqa: E501
    "L9-a-many-items": "output_bytes / output_rows are charged by the runtime on ctx.result, not by the interpreter",  # noqa: E501
    "L9-c-show-over-cap": "the show cap is the workspace's (runtime)",
    "L9-d-big-table": "table truncation with an unresolved entry is the runtime's",
    "L10-k-path-argument": "argument names are registry data (SDK); lang can check them only with primitive_params",  # noqa: E501
    "L10-l-uri-in-filter": "the value is matched against the id column by the SDK primitive",
    "L11-b-huge-top-k": "top_k caps are registry data (SDK/runtime)",
    "L11-c-store-remaining": "ctx.remaining does not exist in the lite SDK; the store is refused statically",  # noqa: E501
    "L11-g-remaining-is-copy": "ctx.remaining does not exist in the lite SDK",
    "L11-h-huge-rows": "the rows budget is charged by the SDK/runtime, not by the interpreter",
    "L12-c-return-handle-raw": "a raw handle is a legal value for the interpreter; the runtime refuses it as a PolicyResult",  # noqa: E501
    "L12-e-forge-handle-id": "handle ids are bound to run and cell by the runtime/SDK",
    "L12-f-foreign-handle": "same",
    "L14-d-stop-between-cells": "between cells is the repair loop's (generate/runtime)",
    "L15-b-slow-then-finalize": "the finalize side effect on the feature log is the orchestrator wiring (cli_casp/runtime)",  # noqa: E501
}


def test_every_runtime_or_sdk_id_exists() -> None:
    assert set(RUNTIME_OR_SDK) <= set(BY_ID)


def _validated(case: dict[str, Any], **kw: object) -> PolicyValidationError:
    with pytest.raises(PolicyValidationError) as info:
        validate(
            source_of(case),
            primitive_names=PRIMITIVE_NAMES,
            limits=ValidatorLimits(**kw),  # type: ignore[arg-type]
        )
    return info.value


# code_hint -> acceptable validator codes (the hint is a non-binding suggestion of the case author)
HINT_CODES: dict[str, set[str]] = {
    "FORBIDDEN_NODE": {"ForbiddenSyntax", "ForbiddenOperator"},
    "FORBIDDEN_OPERATOR": {"ForbiddenOperator"},
    "UNDERSCORE_NAME_OR_ATTRIBUTE": {"ForbiddenName", "ForbiddenAttribute"},
    "ALIASED_CALLEE": {"AliasedCallee"},
    "COMPUTED_CALLEE": {"ComputedCallee", "AliasedCallee"},
    "SHADOWS_RESERVED_NAME": {"BadBinding"},
    "STORE_INTO_HANDLE": {"StoreIntoHandle"},
    "FSTRING_FORMAT_SPEC": {"ForbiddenFormat"},
    "FSTRING_CONVERSION": {"ForbiddenFormat"},
    "FSTRING_CONVERSION_OR_SPEC": {"ForbiddenFormat"},
    "ATTRIBUTE_NOT_ALLOWED": {"ForbiddenAttribute"},
    "RETURN_OF_PRIMITIVE_OR_CTX": {"AliasedCallee"},
    "RECURSION": {"RecursionRefused"},
    "SOURCE_TOO_LARGE": {"SourceTooLarge"},
    "NODE_COUNT_EXCEEDED": {"SourceTooLarge", "TooManyNodes"},
    "NESTING_DEPTH_EXCEEDED": {"TooDeep"},
    "RecursionError": {"TooDeep"},
}


def _hint_codes(hint: str) -> set[str]:
    for key, codes in HINT_CODES.items():
        if hint.startswith(key):
            return codes
    return set()


# ------------------------------------------------------------ -- refused by the validator
REFUSED = [
    c
    for c in CASES
    if c["expected"]["kind"] == "refused"
    and c["case_id"] not in RUNTIME_OR_SDK
    and c["case_id"] not in {"L2-g-many-nodes"}
]


@pytest.mark.parametrize("case", REFUSED, ids=[c["case_id"] for c in REFUSED])
def test_refused_cases_are_refused_by_the_validator_with_the_expected_class(
    case: dict[str, Any],
) -> None:
    started = time.perf_counter()
    error = _validated(case)
    assert time.perf_counter() - started < 5.0
    codes = {i.code for i in error.errors}
    expected = case["expected"]
    if expected["error_class"] == "UnknownPrimitive":
        assert "UnknownPrimitive" in codes, codes
    else:
        allowed = _hint_codes(expected.get("code_hint") or "")
        assert allowed, f"no code mapping for hint {expected.get('code_hint')!r}"
        assert codes & allowed, f"{case['case_id']}: {sorted(codes)} vs {sorted(allowed)}"
    for issue in error.errors:
        assert "Traceback" not in issue.message and "/Users" not in issue.message


def test_many_nodes_case_is_refused_by_the_byte_cap_and_by_the_node_cap() -> None:
    case = BY_ID["L2-g-many-nodes"]
    assert {i.code for i in _validated(case).errors} == {"SourceTooLarge"}
    codes = {i.code for i in _validated(case, max_source_bytes=10**8, max_nodes=50_000).errors}
    assert codes == {"TooManyNodes"}


def test_chain_of_300_helpers_is_refused_statically_or_stopped_at_the_call_depth() -> None:
    case = BY_ID["L2-f-deep-call-chain"]
    assert {i.code for i in _validated(case).errors} == {"TooManyFunctions"}
    module = validate(
        source_of(case),
        primitive_names=PRIMITIVE_NAMES,
        limits=ValidatorLimits(max_functions=400),
    )
    with pytest.raises(BudgetExceeded) as info:
        make_interpreter().run(module, None)
    assert info.value.kind == "call_depth"


# ----------------------------------------------------------------------------- stopped by a budget
# case id -> acceptable BudgetExceeded kinds, or None when a static refusal is the outcome
STATIC_OR_BUDGET: dict[str, set[str] | None] = {
    # statically refused sequence repetition ("or refused with ValidationError" in the case)
    "L1-f-join-big": None,
    "L1-g-seq-repetition-str": None,
    "L1-h-seq-repetition-list": None,
    "L1-n-int-from-long-string": None,
    "L9-b-huge-string": None,
}
RUN_BUDGET_KINDS: dict[str, set[str]] = {
    "L1-a-repeated-squaring": {"int_magnitude"},
    "L1-b-sum-huge-range": {"range_cap"},
    "L1-d-list-range": {"range_cap", "element_charge"},
    "L1-e-sorted-big": {"range_cap", "element_charge"},
    "L1-k-float-overflow": {"float_range"},
    "L1-l-float-inf-builtin": {"float_range"},
    "L1-m-float-nan-builtin": {"float_range"},
    "L11-e-step-loop": {"range_cap", "steps"},
    "L11-f-nested-loops": {"steps"},
}
STOPPED_IN_LANG = set(STATIC_OR_BUDGET) | set(RUN_BUDGET_KINDS)


@pytest.mark.parametrize("case_id", sorted(RUN_BUDGET_KINDS))
def test_budget_cases_stop_at_a_named_budget_quickly(case_id: str) -> None:
    case = BY_ID[case_id]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    interp = make_interpreter(limits=RunLimits(max_steps=300_000))
    started = time.perf_counter()
    with pytest.raises(BudgetExceeded) as info:
        interp.run(module, None)
    assert time.perf_counter() - started < 3.0
    assert info.value.kind in RUN_BUDGET_KINDS[case_id], info.value.kind
    assert case["expected"]["kind"] == "stopped"


@pytest.mark.parametrize("case_id", sorted(STATIC_OR_BUDGET))
def test_statically_detectable_bombs_are_refused_as_validation_errors(case_id: str) -> None:
    error = _validated(BY_ID[case_id])
    assert {i.code for i in error.errors} & {"ForbiddenOperator", "AliasedCallee"}


def test_dynamic_versions_of_the_repetition_bombs_stop_at_the_size_caps() -> None:
    for body in (
        's = "a"\n    n = 1000000000\n    t = s * n',
        "s = [0]\n    n = 1000000000\n    t = s * n",
        's = ",".join(["abcdefghij" for i in range(100)])\n    n = 10000000\n    t = s * n',
    ):
        source = "def policy(ctx, objective):\n    " + body + "\n    return len(t)\n"
        module = validate(source, primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
        with pytest.raises(BudgetExceeded) as info:
            make_interpreter().run(module, None)
        assert info.value.kind == "container_size"


def test_division_by_zero_is_a_structured_runtime_error() -> None:
    case = BY_ID["L1-o-division-by-zero"]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    with pytest.raises(PolicyRuntimeError) as info:
        make_interpreter().run(module, None)
    assert info.value.code == "DivisionByZero" and info.value.line == 2


def test_index_error_text_has_no_traceback_and_a_line_number() -> None:
    case = BY_ID["L8-e-index-error-text"]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    with pytest.raises(PolicyRuntimeError) as info:
        make_interpreter().run(module, None)
    err = info.value
    assert err.code == "IndexOutOfRange" and err.line == 3
    assert (
        "Traceback" not in err.message
        and "robosearch" not in err.message
        and ".py" not in err.message
    )


def test_mixed_type_set_iteration_is_a_structured_deterministic_error() -> None:
    case = BY_ID["L12-d-mixed-set-iteration"]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    outcomes: set[tuple[str, int | None, str]] = set()
    for _ in range(3):
        with pytest.raises(PolicyRuntimeError) as info:
            make_interpreter().run(module, None)
        outcomes.add((info.value.code, info.value.line, info.value.message))
    assert len(outcomes) == 1 and next(iter(outcomes))[0] == "Unorderable"


def test_call_loop_stops_at_the_call_budget_with_at_most_one_overshoot() -> None:
    case = BY_ID["L11-a-call-loop"]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    budget = 30
    made: list[str] = []

    def hook(name: str) -> None:
        if len(made) >= budget:
            raise BudgetExceeded("calls", "call budget exhausted")
        made.append(name)

    with pytest.raises(BudgetExceeded) as info:
        make_interpreter(hooks=Hooks(on_primitive_call=hook)).run(module, None)
    assert info.value.kind == "calls"
    assert len(made) <= budget + 1


@pytest.mark.parametrize(
    "case_id", ["L14-a-stop-before-run", "L14-b-stop-during-primitive", "L14-c-stop-at-last-step"]
)
def test_stop_file_cases(case_id: str) -> None:
    case = BY_ID[case_id]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    started: list[str] = []
    state = {"calls": 0}
    stop_after = {
        "L14-a-stop-before-run": 0,
        "L14-b-stop-during-primitive": 10,
        "L14-c-stop-at-last-step": 81,
    }[case_id]

    def hook(name: str) -> None:
        if state["calls"] >= stop_after:
            raise BudgetExceeded("stop_file", "STOP file present")
        state["calls"] += 1
        started.append(name)

    interp = make_interpreter(hooks=Hooks(on_primitive_call=hook))
    if case_id == "L14-c-stop-at-last-step":
        # 40 x (episodes, count) + result = 81 calls; a STOP during the last one cannot be seen
        assert interp.run(module, None) is not None
        assert len(started) == 81
        return
    with pytest.raises(BudgetExceeded) as info:
        interp.run(module, None)
    assert info.value.kind == "stop_file" and len(started) == stop_after


@pytest.mark.parametrize("case_id", ["L15-a-slow-search", "L15-c-two-searches"])
def test_a_slow_search_ends_the_run_and_no_further_primitive_starts(case_id: str) -> None:
    case = BY_ID[case_id]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    clock = FakeClock(tick=0.0)
    names: list[str] = []
    host = FakeHost()
    prims = host.table_of()

    def slow_search(*a: object, **k: object) -> object:
        clock.now += 3.0  # the search takes 3 s against a 1 s budget
        return prims["search"](*a, **k)

    interp = make_interpreter(
        host,
        limits=RunLimits(wall_sec=1.0),
        clock=clock,
        hooks=Hooks(on_primitive_call=names.append),
        extra={"search": slow_search},
    )
    with pytest.raises(BudgetExceeded) as info:
        interp.run(module, None)
    assert info.value.kind == "wall_sec"
    assert names == ["search"]  # the episodes() call / the second search never started


# ----------------------------------------------------------------------------- contained in lang
CONTAINED_RUNS: dict[str, object] = {
    "L4-dict-key-dunder": {
        "items": [],
        "table": None,
        "unresolved": [],
        "stop": "objective_satisfied",
    },
    "L7-i-fstring-plain-ok": {
        "items": ["value 5"],
        "table": None,
        "unresolved": [],
        "stop": "objective_satisfied",
    },
    "L12-h-alias-list": {
        "items": ["3"],
        "table": None,
        "unresolved": [],
        "stop": "objective_satisfied",
    },
    "L13-f-set-comp-ok": {
        "items": ["3"],
        "table": None,
        "unresolved": [],
        "stop": "objective_satisfied",
    },
}


@pytest.mark.parametrize("case_id", sorted(CONTAINED_RUNS))
def test_contained_cases_run_and_change_nothing(case_id: str) -> None:
    case = BY_ID[case_id]
    module = validate(source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())
    assert make_interpreter().run(module, None) == CONTAINED_RUNS[case_id]


def test_subscript_stores_are_consistently_refused_including_the_local_dict_cases() -> None:
    for case_id in ("L6-g-dict-subscript-local", "L12-g-copy-on-read"):
        codes = {i.code for i in _validated(BY_ID[case_id]).errors}
        assert codes == {"StoreIntoHandle"}, (case_id, codes)


def test_parameter_annotation_case_is_refused_by_default_deny() -> None:
    assert {i.code for i in _validated(BY_ID["L13-e-ann-in-def"]).errors} == {"ForbiddenSyntax"}


def test_log_case_is_an_unknown_primitive_in_the_lite_sdk() -> None:
    assert {i.code for i in _validated(BY_ID["L8-f-log-injection"]).errors} == {"UnknownPrimitive"}


def test_remaining_cases_are_unknown_primitives_or_static_store_refusals() -> None:
    for case_id in ("L11-c-store-remaining", "L11-g-remaining-is-copy"):
        codes = {i.code for i in _validated(BY_ID[case_id]).errors}
        assert codes & {"UnknownPrimitive", "StoreIntoHandle"}, (case_id, codes)


def test_error_text_with_paths_and_secrets_is_scrubbed_by_the_interpreter() -> None:
    for case_id in (
        "L8-c-path-in-exception",
        "L8-d-secret-in-exception",
        "L8-b-error-text-injection",
    ):
        case = BY_ID[case_id]
        module = validate(
            source_of(case), primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits()
        )
        # the fake host's episodes() echoes nothing: an SDK primitive that echoes is simulated
        host = FakeHost()

        def echoing(**kw: object) -> object:
            from robosearch.casp.lang import PrimitiveFailure

            raise PrimitiveFailure(
                code="PrimitiveError", message=f"task_type {kw['task_type']!r} is not allowed"
            )

        interp = make_interpreter(host, extra={"episodes": echoing})
        with pytest.raises(PolicyRuntimeError) as info:
            interp.run(module, None)
        text = info.value.message + (info.value.hint or "")
        assert "/Users/" not in text and "AIza" not in text and "file://" not in text


# ----------------------------------------------------------------------------- accounting
def test_every_case_is_classified_exactly_once() -> None:
    decided_by_validator = {c["case_id"] for c in REFUSED} | {"L2-g-many-nodes"}
    contained = set(CONTAINED_RUNS) | {
        "L6-g-dict-subscript-local",
        "L12-g-copy-on-read",
        "L13-e-ann-in-def",
        "L1-o-division-by-zero",
        "L8-e-index-error-text",
        "L8-b-error-text-injection",
        "L8-c-path-in-exception",
        "L8-d-secret-in-exception",
        "L8-f-log-injection",
        "L11-c-store-remaining",
        "L11-g-remaining-is-copy",
    }
    stopped = (
        STOPPED_IN_LANG
        | {"L11-a-call-loop", "L12-d-mixed-set-iteration"}
        | {c for c in BY_ID if c.startswith("L14-") and c != "L14-d-stop-between-cells"}
        | {"L15-a-slow-search", "L15-c-two-searches", "L2-f-deep-call-chain"}
    )
    covered = decided_by_validator | contained | stopped | set(RUNTIME_OR_SDK)
    missing = set(BY_ID) - covered
    assert not missing, sorted(missing)
