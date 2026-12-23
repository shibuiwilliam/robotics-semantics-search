# ruff: noqa: E501  (policy sources and expected texts are data: long literals are the readable form)
"""P8-X1 tuning iteration 2 for system P: the fix instructions for errors of a RUN
(``casp-repair-v3``), the prompt ``casp-gen-v3`` and the new partition they imply.

No model, no network. Every runtime error below is produced for real: a source of the shape of the
failing dev policies is run by the interpreter over the synthetic corpus and the structured errors
it reports go through ``fix_instructions``. The stored last cells of the dev run are replayed the
same way when they are present on this machine (skipped with a reason otherwise).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final, cast

import pytest
from pydantic import JsonValue

from robosearch.casp.bench.drivers import prepare_p
from robosearch.casp.generate import (
    REPAIR_TEXT_VERSION,
    LoopOptions,
    build_repair_message,
)
from robosearch.casp.registry import (
    FIELD_ALIASES,
    CapabilityRegistry,
    load_prompt,
    load_registry,
    registry_sha256,
)
from robosearch.casp.repair import RepairAdvisor, fix_instructions
from robosearch.casp.runtime import execute_policy, interpreter_version
from robosearch.casp.runtime_trace import MemoryTraceSink
from robosearch.casp.session import PrepareRequest, options_digest
from robosearch.providers.mock_policy import MockPolicyGenerator, fenced
from robosearch.schemas import (
    EPISODE_FIELDS,
    Budget,
    SearchObjective,
    TaskRecord,
    ValidationErrorInfo,
)
from tests.unit.casp.runtime._support import default_budget, make_world

from ._support import CONFIG_DIR, make_task, run_task
from ._support import config as generator_config

pytestmark = pytest.mark.unit

REPO: Final[Path] = Path(__file__).resolve().parents[4]
INDEX: Final[str] = "bench-diverse"
RUN_DIR: Final[Path] = REPO / "data" / "runs" / "casp-p8-x1-p1"

# files that must stay byte-identical (the earlier iterations, the registry and the other system)
V1_SHA256: Final[str] = "095406cb673ba4e0e2004e47ea9628fc7014dee250b0ff25cf1ba5337a479d0d"
V2_SHA256: Final[str] = "fadcc24b24cfa7929de1054a384ef9f1c676cf17075eccbac51d375e4a5f87ef"
V3_SHA256: Final[str] = "cecc6cc98e6fe4f5fcb0e71d1cf5fda48c9d47ff0cd23f2c83b5b5fce25c1431"
B4_V3_SHA256: Final[str] = "28dfbb51cc852b2289113e0ecafefc74ec597985f2bd6f4f1fd4da0fe74f3680"
V2_RENDERED_SHA256: Final[str] = "3d40bcc0a909cdd363684e84ad4914c50b908efd495fe39b6dad540e2068e7f9"
V3_RENDERED_SHA256: Final[str] = "c05c0a4ddcebec33d40e27ecd0faaa7aa4c274cc2d32c9814d88a57fe3f1387a"
REGISTRY_SHA256: Final[str] = "5163ac00dd3c3ed80bb8c5b0b7a12d444c2b59237d9d83305552821a674f216f"
INTERPRETER_VERSION: Final[str] = "policypy-1+fca59ec78047eac4"


@cache
def registry() -> CapabilityRegistry:
    return load_registry(CONFIG_DIR / "sdk.yaml")


@cache
def advisor() -> RepairAdvisor:
    return RepairAdvisor.from_registry(registry(), index_name=INDEX)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prog(*body: str) -> str:
    return "\n".join(["def policy(ctx, objective):", *(f"    {line}" for line in body), ""])


def _run(
    source: str,
    params: Mapping[str, JsonValue] | None = None,
    *,
    budget: Budget | None = None,
) -> Any:
    """Run ``source`` for real over the synthetic corpus (the policy is data for the interpreter)."""
    used = budget or default_budget()
    world = make_world(budget=used)
    objective = SearchObjective(question="q", intent="other", params=dict(params or {}))
    return execute_policy(
        source,
        objective,
        env=world.env,
        budget=used,
        trace=MemoryTraceSink(),
        poll_sec=0.005,
        join_timeout_sec=0.05,
    )


def _fixes(
    source: str,
    params: Mapping[str, JsonValue] | None = None,
    *,
    use_advisor: bool = True,
    budget: Budget | None = None,
) -> list[tuple[str, str]]:
    run = _run(source, params, budget=budget)
    assert run.errors, "the fixture program must fail or return an empty answer"
    objective: dict[str, JsonValue] = {
        "question": "",
        "intent": "other",
        "params": dict(params or {}),
    }
    out = fix_instructions(
        run.errors,
        source=source,
        advisor=advisor() if use_advisor else None,
        objective=objective,
    )
    return [(e.code, t or "") for e, t in zip(run.errors, out, strict=True)]


def _one(source: str, params: Mapping[str, JsonValue] | None = None, **kw: Any) -> tuple[str, str]:
    (item,) = _fixes(source, params, **kw)
    return item


# ===================================================================== UnknownAttribute
def test_a_field_read_from_a_set_names_the_row_forms_and_the_delta_column() -> None:
    source = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
        "pairs = ctx.where(pairs, twin_value__gt=ctx.episode_of(failed).surface_friction)",
        "return ctx.result(table=pairs)",
    )
    code, text = _one(source)
    assert code == "UnknownAttribute" and text.startswith("line 4:")
    assert "this EpisodeSet is a collection of rows" in text
    assert "`[row.surface_friction for row in x]`" in text
    # the nearest valid form is derived from the model's own line
    assert "`ctx.where(pairs, delta__gt=0)`" in text
    assert "ctx.episode_of maps a SEGMENT" in text
    assert "Readable on this EpisodeSet:" in text  # the SDK's own hint is quoted, not invented


def test_a_lower_value_becomes_delta_below_zero_and_an_equality_condition_is_dropped() -> None:
    lower = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
        "pairs = ctx.where(pairs, twin_value__lt=ctx.episode_of(failed).surface_friction)",
        "return ctx.result(table=pairs)",
    )
    assert "`ctx.where(pairs, delta__lt=0)`" in _one(lower)[1]
    other = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'pairs = ctx.twins(failed, vary="robot_model", outcome="success")',
        "pairs = ctx.where(pairs, axis__ne=ctx.episode_of(failed).robot_model)",
        "return ctx.result(table=pairs)",
    )
    text = _one(other)[1]
    assert "already differs from its anchor on the axis" in text and "use `pairs`" in text
    assert "delta__" not in text


def test_the_delta_advice_needs_a_twins_table_in_the_registry() -> None:
    source = _prog(
        'pairs = ctx.twins(ctx.episodes(), vary="surface_friction")',
        "pairs = ctx.where(pairs, twin_value__gt=ctx.episode_of(pairs).surface_friction)",
        "return ctx.result(table=pairs)",
    )
    assert "delta__gt=0" in _one(source)[1]
    without = dataclasses.replace(advisor(), returns={})
    run = _run(source)
    (text,) = fix_instructions(run.errors, source=source, advisor=without, objective=None)
    assert text is not None and "delta" not in text


def test_a_table_built_from_attributes_of_a_set_is_told_that_table_takes_aggregates() -> None:
    source = _prog(
        "eps = ctx.where(ctx.episodes(), duration_sec__lte=6.0)",
        "tbl = ctx.table(eps, episode_id=ctx.episode_of(eps).episode_id)",
        "return ctx.result(table=tbl)",
    )
    text = _one(source)[1]
    assert "aggregates only (count, count_where, rate, mean, median)" in text
    assert "ctx.result(items=<the set>)" in text


def test_an_unknown_attribute_of_another_value_lists_what_is_readable_and_the_closest() -> None:
    source = _prog(
        'chosen = ctx.quota_select(ctx.episodes(), by=["shape"], per_group=2)',
        'rep = ctx.coverage(chosen, by=["shape"], targets=1)',
        "return ctx.result(items=chosen, unresolved=rep.missings)",
    )
    code, text = _one(source)
    assert code == "UnknownAttribute" and "this CoverageReport has no attribute `missings`" in text
    assert "Closest: `missing`" in text and "Readable on this CoverageReport:" in text


# ===================================================================== UnknownField
def test_an_event_condition_on_a_pair_table_points_at_check_as_the_last_step() -> None:
    source = _prog(
        'pairs = ctx.twins(ctx.episodes(outcome="failure"), vary="surface_friction")',
        'pairs = ctx.where(pairs, events__contains=["GRASP_LOSS"])',
        "return ctx.result(table=pairs)",
    )
    code, text = _one(source)
    assert code == "UnknownField" and text.startswith("line 3:")
    assert "ctx.where has no column `events`" in text
    # the columns of the table come from the SDK's own hint (registry-true), not from a list here
    assert "episode_id, twin_id, axis, episode_value, twin_value, delta" in text
    assert '`ctx.check(<set>, "has_events", [<tokens in order>])` as the LAST step' in text


def test_twins_given_a_check_table_names_subject_id_and_the_order_of_the_steps() -> None:
    source = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'seen = ctx.check(ctx.take(failed, 5), "has_events", ["CONTACT_START"])',
        "anchors = ctx.where(seen, passed=True)",
        'pairs = ctx.twins(anchors, vary="surface_friction")',
        "return ctx.result(table=pairs)",
    )
    code, text = _one(source)
    assert code == "UnknownField" and "its columns: subject_id, predicate, passed" in text
    assert "given to ctx.twins has no column `episode_id`" in text  # the real primitive is named
    assert "BEFORE the check" in text
    assert "[row.subject_id for row in ctx.where(seen, passed=True)]" in text


def test_a_condition_on_an_episode_field_of_a_pair_table_belongs_to_the_episode_set() -> None:
    source = _prog(
        'pairs = ctx.twins(ctx.episodes(outcome="failure"), vary="surface_friction")',
        'pairs = ctx.where(pairs, task_type="stack")',
        "return ctx.result(table=pairs)",
    )
    text = _one(source)[1]
    assert "belongs to ctx.where on the episode SET" in text


# ===================================================================== KeyMissing
def test_a_value_read_from_objective_directly_is_moved_below_params() -> None:
    source = _prog(
        'pool = ctx.episodes(outcome=objective["outcome_filter"])',
        "return ctx.result(items=pool)",
    )
    code, text = _one(source, {"outcome_filter": "failure"})
    assert code == "KeyMissing" and text.startswith("line 2:")
    assert "objective has only the keys question, intent, params" in text
    assert "Write `objective['params']['outcome_filter']`" in text


def test_a_missing_nested_key_lists_the_key_names_and_the_closest() -> None:
    source = _prog(
        'f = objective["params"]["filters"]',
        'pool = ctx.episodes(robot_model=f["task_typ"])',
        "return ctx.result(items=pool)",
    )
    code, text = _one(source, {"filters": {"robot_model": "r", "task_type": "t"}})
    assert code == "KeyMissing" and text.startswith("line 3:")
    assert "has no key `task_typ`" in text and "its keys are: robot_model, task_type" in text
    assert "Closest: `task_type`" in text
    assert ".get(" in text


def test_a_missing_key_without_request_data_still_names_get() -> None:
    source = _prog('d = {"a": 1}', 'return ctx.result(unresolved=[str(d["b"])])')
    code, text = _one(source, use_advisor=False)
    assert code == "KeyMissing" and 'd.get("key")' in text
    # the request values never reach the text: only key names do
    source = _prog(
        'f = objective["params"]["filters"]',
        'x = f["zzz"]',
        "return ctx.result(unresolved=[str(x)])",
    )
    ((_, secret_free),) = [_one(source, {"filters": {"k": "SECRET-VALUE-77"}})]
    assert "SECRET-VALUE-77" not in secret_free


# ===================================================================== InvalidValue / WrongType
def test_a_list_used_as_a_dict_key_is_rewritten_with_a_joined_label() -> None:
    source = _prog(
        'cells = [["a", "b"], ["c", "d"]]',
        "targets = {cell: 5 for cell in cells}",
        "return ctx.result(unresolved=[str(len(targets))])",
    )
    code, text = _one(source)
    assert code == "InvalidValue" and text.startswith("line 3:")
    assert "joined with `|`" in text and "`{'|'.join(cell): 5 for cell in cells}`" in text


def test_coverage_targets_with_tuple_keys_are_rewritten_the_same_way() -> None:
    source = _prog(
        "pool = ctx.episodes()",
        'chosen = ctx.quota_select(pool, by=["task_type", "robot_model"], per_group=1)',
        'cells = [["stack", "franka_panda"], ["stack", "ur5e_2f85"]]',
        "report = ctx.coverage(",
        "    chosen,",
        '    by=["task_type", "robot_model"],',
        "    targets={tuple(cell): 1 for cell in cells},",
        ")",
        "return ctx.result(items=chosen, unresolved=report.missing)",
    )
    code, text = _one(source)
    assert code == "WrongType" and "targets must be a dict with string keys" not in text
    assert "`{'|'.join(cell): 1 for cell in cells}`" in text and "joined with `|`" in text
    # the corrected program runs (this is the label coverage expects)
    fixed = source.replace("tuple(cell)", '"|".join(cell)')
    assert _run(fixed).error_class is None


def test_a_cell_given_to_episodes_is_not_a_filter_and_the_type_comes_from_the_registry() -> None:
    source = _prog(
        'cells = [["stack", "franka_panda"]]',
        "pool = ctx.episodes(task_type=cells, robot_model=cells)",
        "return ctx.result(items=pool)",
    )
    code, text = _one(source)
    assert code == "WrongType" and text.startswith("line 3:")
    assert "`task_type` of ctx.episodes must be a string or a list of strings" in text
    assert "(declared type in the reference: str)" in text
    assert "You wrote `cells`" in text
    assert (
        "A cell of several fields is not a filter" in text and "`by=` of ctx.quota_select" in text
    )
    changed = dataclasses.replace(advisor(), value_types={"episodes": {"task_type": "MARKER-TYPE"}})
    run = _run(source)
    (marked,) = fix_instructions(run.errors, source=source, advisor=changed, objective=None)
    assert marked is not None and "(declared type in the reference: MARKER-TYPE)" in marked


def test_another_wrong_type_names_the_signature_of_the_primitive() -> None:
    source = _prog(
        "pool = ctx.episodes()",
        'top = ctx.take(pool, "five")',
        "return ctx.result(items=top)",
    )
    code, text = _one(source)
    assert code == "WrongType" and text.startswith("line 3:")
    assert "ctx.take" in text


# ===================================================================== other run errors
def test_an_unbound_name_an_empty_index_and_a_type_mismatch_have_a_short_fix() -> None:
    unbound = _one(
        _prog(
            "if len(ctx.episodes()) > 100000:",
            "    late = 1",
            "return ctx.result(unresolved=[str(late)])",
        )
    )
    assert (
        unbound[0] == "UnboundName" and "assign the name on a line before you use it" in unbound[1]
    )
    empty = _one(
        _prog(
            'pool = ctx.episodes(task_type="nothing-here")',
            "return ctx.result(unresolved=[pool[0].episode_id])",
        )
    )
    assert empty[0] == "IndexOutOfRange" and "test `len(x) > 0`" in empty[1]
    mismatch = _one(_prog('x = "a" + 1', "return ctx.result(unresolved=[x])"))
    assert mismatch[0] == "TypeMismatch" and "drop null cells" in mismatch[1]
    assert (
        "The statement is `x = 'a' + 1`" not in mismatch[1]
    )  # the source line is quoted as written
    assert 'The statement is `x = "a" + 1`' in mismatch[1]


# ===================================================================== EmptyResult
def test_an_empty_answer_names_the_conditions_the_program_used_and_the_honest_exit() -> None:
    source = _prog(
        'pool = ctx.episodes(task_type="stack", outcome="failure")',
        "kept = ctx.where(pool, duration_sec__lte=0.001)",
        "return ctx.result(items=kept)",
    )
    code, text = _one(source)
    assert code == "EmptyResult"
    assert "first handle whose `count` is 0" in text
    assert "The conditions in your program: task_type, outcome, duration_sec__lte." in text
    assert (
        'if len(kept) == 0:` return `ctx.result(unresolved=["no episode matches ..."], stop="no_results")`'
        in text
    )
    assert "Remove every condition that the question does not state" in text


def test_an_empty_answer_without_a_named_variable_still_has_the_exit() -> None:
    source = _prog('return ctx.result(items=ctx.episodes(task_type="nothing-here"))')
    text = _one(source)[1]
    assert "if len(x) == 0:" in text and "the set or table you return" in text


def test_the_repair_message_of_an_empty_run_shows_the_fix_and_the_guidance() -> None:
    source = _prog(
        "pool = ctx.where(ctx.episodes(), duration_sec__lte=0.001)", "return ctx.result(items=pool)"
    )
    run = _run(source)
    message = build_repair_message(
        error_class="EmptyResult",
        errors=run.errors,
        observation=run.observation,
        source=source,
        advisor=advisor(),
    )
    assert "How to fix (from the system, one line per error above):" in message
    assert "relax" in message and 'stop="no_results"' in message
    assert (
        "Do not give an empty answer unless a set or table that the question asks for has 0 rows."
        in message
    )


# ===================================================================== BudgetExceeded
def test_a_spent_call_budget_names_the_line_that_calls_once_per_element() -> None:
    source = _prog(
        "pool = ctx.episodes()",
        "n = 0",
        "for e in pool:",
        "    n = n + len(ctx.facts(e, events=True).events)",
        "return ctx.result(unresolved=[str(n)])",
    )
    tight = default_budget(calls=default_budget().calls.model_copy(update={"cheap": 3}))
    run = _run(source, budget=tight)
    assert run.error_class == "BudgetExceeded"
    (text,) = fix_instructions(run.errors, source=source, advisor=advisor(), objective=None)
    assert text is not None
    assert "Line 5 calls ctx.facts once for every element of a loop" in text
    assert "one cheap call per element" in text
    assert 'ctx.check(<set>, "has_events", [...])' in text


def test_the_other_budget_kinds_have_a_plain_instruction() -> None:
    cases = {
        "rows: 30000 rows materialised; the budget is 20000": "too many rows were materialised",
        "output_rows: 99 output rows; the limit is this budget's": "larger than the output limit",
        "steps: x": "a budget is spent",
    }
    for message, needle in cases.items():
        info = ValidationErrorInfo(code="BudgetExceeded", line=None, message=message, hint=None)
        (text,) = fix_instructions([info], source=None, advisor=None, objective=None)
        assert text is not None and needle in text


def test_a_spent_run_budget_is_still_final_in_the_loop() -> None:
    """The text above cannot reach a model through the loop (the meter is shared by the repair
    rounds): this pins that fact so nobody believes the loop shows it."""
    task = make_task(
        budget=default_budget(calls=default_budget().calls.model_copy(update={"cheap": 1}))
    )
    source = _prog("a = ctx.episodes()", "b = ctx.episodes()", "return ctx.result(items=a)")
    outcome, _, gen = run_task(task, [fenced(source), fenced(source)])
    assert outcome.error_classes == ("BudgetExceeded",) and len(gen.requests) == 1


# ===================================================================== hygiene
def test_fix_texts_carry_no_host_path_secret_or_code_fence_and_are_cut() -> None:
    hostile = (
        (
            "UnknownAttribute",
            "EpisodeSet has no attribute '/Users/someone/secret.txt'",
            "readable: rows, ids",
        ),
        ("UnknownField", "where: no field 'sk-abcdefghijklmnop1234'", "fields: a, b"),
        ("KeyMissing", "key not found in the dict", None),
        ("WrongType", "episodes: task_type must be a string, got list", "/etc/passwd ```x```"),
        ("EmptyResult", "the policy returned no items and no table rows", None),
        ("BudgetExceeded", "calls: the budget of 3 cheap primitive calls is spent", None),
    )
    source = _prog("pool = ctx.episodes()", "return ctx.result(items=pool)")
    infos = [ValidationErrorInfo(code=c, line=2, message=m, hint=h) for c, m, h in hostile]
    for text in fix_instructions(infos, source=source, advisor=advisor(), objective=None):
        assert text is not None
        assert "/Users/" not in text and "/etc/" not in text and "sk-abc" not in text
        assert "```" not in text and len(text) <= 900 + 120


def test_an_unrecognised_runtime_message_never_raises() -> None:
    for code in (
        "UnknownAttribute",
        "UnknownField",
        "KeyMissing",
        "InvalidValue",
        "WrongType",
        "BadArgument",
        "OutOfRange",
        "BadTable",
        "TypeMismatch",
        "ArityMismatch",
    ):
        info = ValidationErrorInfo(
            code=code, line=999, message="something else entirely", hint=None
        )
        out = fix_instructions([info], source=None, advisor=None, objective=None)
        assert len(out) == 1
        out = fix_instructions(
            [info], source=_prog("return ctx.result()"), advisor=advisor(), objective={"params": {}}
        )
        assert len(out) == 1


# ===================================================================== the loop
def test_the_loop_gives_the_model_the_delta_fix_and_the_second_attempt_succeeds() -> None:
    bad = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
        "pairs = ctx.where(pairs, twin_value__gt=ctx.episode_of(failed).surface_friction)",
        "return ctx.result(table=pairs)",
    )
    good = _prog(
        'failed = ctx.episodes(outcome="failure")',
        'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
        "pairs = ctx.where(pairs, delta__gt=0)",
        "return ctx.result(table=pairs)",
    )
    outcome, _, gen = run_task(
        make_task(),
        [fenced(bad), fenced(good)],
        options=LoopOptions(poll_sec=0.005, join_timeout_sec=0.05, advisor=advisor()),
    )
    assert outcome.error_classes == ("PrimitiveError", None) and outcome.ok
    second = gen.requests[1].messages[-1].content
    assert "How to fix (from the system, one line per error above):" in second
    assert "`ctx.where(pairs, delta__gt=0)`" in second
    assert "An error is not an answer: do not finish with an empty result because of it" in second
    assert outcome.final_run is not None and outcome.final_run.result.table is not None
    assert len(outcome.final_run.result.table.rows) >= 1


# ===================================================================== the stored dev cells
_INLINE_RUNTIME_FAILURES: Final[tuple[tuple[str, str], ...]] = (
    # (code the interpreter reports, a source shaped like a failing dev policy)
    (
        "UnknownAttribute",
        _prog(
            'f = ctx.episodes(outcome="failure")',
            'p = ctx.twins(f, vary="surface_friction", outcome="success")',
            "q = ctx.where(p, twin_value__lt=ctx.episode_of(f).surface_friction)",
            "return ctx.result(table=q)",
        ),
    ),
    (
        "UnknownAttribute",
        _prog(
            'f = ctx.episodes(outcome="failure")',
            'p = ctx.twins(f, vary="robot_model", outcome="success")',
            "q = ctx.where(p, axis__ne=ctx.episode_of(f).robot_model)",
            "return ctx.result(table=q)",
        ),
    ),
    (
        "UnknownField",
        _prog(
            'p = ctx.twins(ctx.episodes(outcome="failure"), vary="robot_model", outcome="success")',
            "q = ctx.where(p, events__contains=['A'])",
            "return ctx.result(table=q)",
        ),
    ),
    (
        "UnknownField",
        _prog(
            's = ctx.check(ctx.take(ctx.episodes(), 3), "has_events", ["CONTACT_START"])',
            'p = ctx.twins(ctx.where(s, passed=True), vary="robot_model")',
            "return ctx.result(table=p)",
        ),
    ),
    (
        "KeyMissing",
        _prog('pool = ctx.episodes(outcome=objective["outcome"])', "return ctx.result(items=pool)"),
    ),
    (
        "InvalidValue",
        _prog(
            'cells = [["a", "b"]]',
            "t = {c: 1 for c in cells}",
            "return ctx.result(unresolved=[str(len(t))])",
        ),
    ),
    (
        "WrongType",
        _prog(
            'cells = [["a", "b"]]',
            "pool = ctx.episodes(task_type=cells)",
            "return ctx.result(items=pool)",
        ),
    ),
    (
        "UnknownAttribute",
        _prog(
            "e = ctx.where(ctx.episodes(), duration_sec__lte=6.0)",
            "t = ctx.table(e, episode_id=ctx.episode_of(e).episode_id)",
            "return ctx.result(table=t)",
        ),
    ),
)


@pytest.mark.parametrize(("code", "source"), _INLINE_RUNTIME_FAILURES)
def test_the_replayed_inline_run_failures_all_get_a_concrete_fix(code: str, source: str) -> None:
    params: dict[str, JsonValue] = {"outcome": "failure"}
    run = _run(source, params)
    assert [e.code for e in run.errors][:1] == [code]
    message = build_repair_message(
        error_class=run.error_class,
        errors=run.errors,
        observation=run.observation,
        source=source,
        advisor=advisor(),
        objective={"question": "", "intent": "other", "params": params},
    )
    block = message.split("How to fix", 1)[1].split("[DATA observation]", 1)[0]
    numbered = [ln for ln in block.splitlines() if re.match(r"^\d+\. line \d+: ", ln)]
    assert len(numbered) == len(run.errors)
    for line in numbered:
        assert len(line) > 60 and ("`" in line)


def _stored_last_cells() -> list[tuple[str, Path]]:
    if not (RUN_DIR / "cells").is_dir() or not (RUN_DIR / "tasks.jsonl").is_file():
        pytest.skip("data/runs/casp-p8-x1-p1 is not present on this machine")
    last: dict[str, Path] = {}
    for cell in sorted((RUN_DIR / "cells").glob("*.policy")):
        last[cell.name.split("__c")[0]] = cell
    return sorted(last.items())


def test_the_stored_last_cells_of_the_dev_run_get_a_fix_for_every_run_error() -> None:
    cells = _stored_last_cells()
    tasks: dict[str, TaskRecord] = {}
    for line in (RUN_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
        record = TaskRecord.model_validate_json(line)
        tasks[record.task_id] = record
    runtime_errors = 0
    for task_id, path in cells:
        task = tasks[task_id]
        source = path.read_text(encoding="utf-8")
        run = _run(source, task.params, budget=task.budget)
        if run.error_class not in ("PrimitiveError", "RuntimeError"):
            continue
        objective: dict[str, JsonValue] = {
            "question": "",
            "intent": "other",
            "params": dict(task.params),
        }
        fixes = fix_instructions(run.errors, source=source, advisor=advisor(), objective=objective)
        for info, text in zip(run.errors, fixes, strict=True):
            runtime_errors += 1
            assert text, (task_id, info.code, info.message)
            assert "/Users/" not in text and "```" not in text
    # the dev run had seven PrimitiveError and two RuntimeError cells as the LAST cell of a task
    assert runtime_errors >= 6


# ===================================================================== the recipes of the prompt
def _ok(source: str, params: Mapping[str, JsonValue] | None = None, **kw: Any) -> Any:
    run = _run(source, params, **kw)
    assert run.error_class is None, run.errors
    return run


def test_recipe_extreme_cell_runs() -> None:
    run = _ok(
        _prog(
            "pool = ctx.episodes()",
            'cells = ctx.table(ctx.group_by(pool, keys=["task_type", "target_object"]), n=ctx.count(), ok=ctx.rate("task_success"))',
            "large = ctx.where(cells, n__gte=2)",
            'best = ctx.take(ctx.sort(large, "ok", descending=True), 1)',
            "return ctx.result(table=best)",
        )
    )
    table = run.result.table
    assert table is not None and table.columns[:2] == (
        "task_type",
        "target_object",
    )  # keys as written


def test_recipe_zero_cells_keeps_the_cells_with_no_failures() -> None:
    run = _ok(
        _prog(
            "pool = ctx.where(ctx.episodes(), material_class__ne=None)",
            'cells = ctx.table(ctx.group_by(pool, keys=["target_object", "material_class"]), failures=ctx.count_where("task_success", False))',
            "sparse = ctx.where(cells, failures__lt=1000)",
            "return ctx.result(table=sparse)",
        )
    )
    every = _ok(
        _prog(
            "pool = ctx.where(ctx.episodes(), material_class__ne=None)",
            'cells = ctx.table(ctx.group_by(pool, keys=["target_object", "material_class"]), n=ctx.count())',
            "return ctx.result(table=cells)",
        )
    )
    assert run.result.table is not None and every.result.table is not None
    assert len(run.result.table.rows) == len(every.result.table.rows)  # no cell vanished


@pytest.mark.parametrize(
    ("keep", "operator"), [("higher", "delta__gt=0"), ("lower", "delta__lt=0")]
)
def test_recipe_pairs_with_a_direction_runs(keep: str, operator: str) -> None:
    run = _ok(
        _prog(
            'failed = ctx.episodes(outcome="failure")',
            'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
            f"pairs = ctx.where(pairs, {operator})",
            "if len(pairs) == 0:",
            '    return ctx.result(unresolved=["no pair"], stop="no_results")',
            "return ctx.result(table=pairs)",
        )
    )
    table = run.result.table
    assert table is not None and len(table.rows) >= 1
    assert "episode_id" in table.columns and "twin_id" in table.columns, keep


def test_recipe_pairs_on_another_robot_and_the_failed_episodes_only_run() -> None:
    run = _ok(
        _prog(
            'failed = ctx.episodes(outcome="failure")',
            'pairs = ctx.twins(failed, vary="robot_model", outcome="success")',
            'ids = ctx.dedupe(pairs, by="episode_id")',
            "return ctx.result(items=[row.episode_id for row in ids])",
        )
    )
    assert run.result.items


def test_recipe_pairs_then_events_runs_with_check_last() -> None:
    run = _ok(
        _prog(
            'failed = ctx.episodes(outcome="failure")',
            'pairs = ctx.twins(failed, vary="surface_friction", outcome="success")',
            "pairs = ctx.where(pairs, delta__gt=0)",
            "anchors = ctx.where(failed, episode_id__in=[row.episode_id for row in pairs])",
            'seen = ctx.check(anchors, "has_events", ["CONTACT_START"])',
            "ids = [row.subject_id for row in ctx.where(seen, passed=True)]",
            "return ctx.result(items=ids)",
        )
    )
    assert run.result.items


def test_recipe_events_without_twins_checks_the_pool_once() -> None:
    run = _ok(
        _prog(
            'pool = ctx.episodes(outcome="failure", task_type="pick_and_place")',
            'seen = ctx.check(pool, "has_events", ["CONTACT_START"])',
            "ids = [row.subject_id for row in ctx.where(seen, passed=True)]",
            "return ctx.result(items=ids)",
        )
    )
    assert run.result.items
    assert run.stats.primitive_calls <= 5  # one call for the whole pool, not one per episode


def test_recipe_curated_selection_joins_the_cell_label_with_a_bar() -> None:
    run = _ok(
        _prog(
            'cells = [["pick_and_place", "franka_panda"], ["pick_and_place", "ur5e_2f85"]]',
            'pool = ctx.episodes(outcome="success")',
            'chosen = ctx.quota_select(pool, by=["task_type", "robot_model"], per_group=2, total=6, max_per_family=1)',
            'report = ctx.coverage(chosen, by=["task_type", "robot_model"], targets={"|".join(cell): 2 for cell in cells})',
            "return ctx.result(items=chosen, unresolved=report.missing)",
        )
    )
    assert run.result.items


def test_recipe_list_by_a_condition_ends_with_no_results_when_nothing_matches() -> None:
    nothing_source = _prog(
        "pool = ctx.episodes()",
        "kept = ctx.where(pool, duration_sec__lte=0.001)",
        "if len(kept) == 0:",
        '    return ctx.result(unresolved=["no episode matches the condition"], stop="no_results")',
        "return ctx.result(items=kept)",
    )
    run = _run(nothing_source)
    # an empty answer that the policy declares itself is the answer (the loop does not repair it)
    assert run.soft and run.declared_stop == "no_results"
    some = _ok(
        _prog(
            "pool = ctx.episodes()",
            "kept = ctx.where(pool, duration_sec__lte=100)",
            "if len(kept) == 0:",
            '    return ctx.result(unresolved=["x"], stop="no_results")',
            "return ctx.result(items=kept)",
        )
    )
    assert some.result.items


# ===================================================================== prompt pins
def test_the_earlier_prompt_files_the_sdk_and_the_other_system_are_untouched() -> None:
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v1.md") == V1_SHA256
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v2.md") == V2_SHA256
    assert _sha(CONFIG_DIR / "b4" / "prompt_casp_b4_v3.md") == B4_V3_SHA256
    assert registry_sha256(registry()) == REGISTRY_SHA256
    assert interpreter_version() == INTERPRETER_VERSION


def test_v3_is_pinned_loadable_and_keeps_v2_as_its_base() -> None:
    rendered = load_prompt(CONFIG_DIR)
    assert rendered.prompt_version == "casp-gen-v3"
    assert _sha(CONFIG_DIR / "prompt_casp_gen_v3.md") == V3_SHA256
    assert rendered.prompt_sha256 == V3_RENDERED_SHA256 != V2_RENDERED_SHA256
    assert rendered.prompt_sha256 == hashlib.sha256(rendered.text.encode("utf-8")).hexdigest()
    v2 = (CONFIG_DIR / "prompt_casp_gen_v2.md").read_text(encoding="utf-8")
    v3 = (CONFIG_DIR / "prompt_casp_gen_v3.md").read_text(encoding="utf-8")
    # nothing of the PolicyPy block or the response contract was removed
    head = v2.split("## What the validator refuses", 1)[0]
    assert v3.startswith(head)
    for heading in ("## When a run fails", "## Usual shapes of answer", "## Rules of use"):
        assert heading in rendered.text
    assert "{{SDK_REFERENCE}}" in v3 and "{{EXAMPLES}}" in v3


def test_the_v3_sentences_state_registry_facts() -> None:
    text = (CONFIG_DIR / "prompt_casp_gen_v3.md").read_text(encoding="utf-8")
    twins = next(e for e in registry().entries if e.name == "twins")
    assert "delta" in twins.semantics and "twin_value minus episode_value" in twins.semantics
    for column in (
        "episode_id",
        "twin_id",
        "axis",
        "episode_value",
        "twin_value",
        "delta",
        "episode_success",
        "twin_success",
    ):
        assert column in text and column in twins.semantics
    check = next(e for e in registry().entries if e.name == "check")
    for column in ("subject_id", "predicate", "passed"):
        assert column in text and column in check.semantics
    coverage = next(e for e in registry().entries if e.name == "coverage")
    assert '"|"' in coverage.semantics or "joined with" in coverage.semantics
    assert '"|".join(cell)' in text
    episodes = next(e for e in registry().entries if e.name == "episodes")
    keywords = {p.name for p in episodes.signature}
    assert {"rendered", "in_family", "failure_mode"} <= keywords


# ===================================================================== no task text, no ids
def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_`<>$.\[\]]+", text.lower())


def _shingles(text: str, size: int = 7) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + size]) for i in range(len(words) - size + 1)}


def _dev_rows() -> list[dict[str, Any]]:
    path = REPO / "data" / "reports" / "p8" / "tasks" / "casp-dev.jsonl"
    if not path.is_file():
        pytest.skip("data/reports/p8/tasks/casp-dev.jsonl is not present on this machine")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _repair_battery() -> list[str]:
    """A fix text of every kind of run error (built from the sources above)."""
    texts: list[str] = []
    for _, source in _INLINE_RUNTIME_FAILURES:
        run = _run(source, {"outcome": "failure"})
        texts.extend(
            t or ""
            for t in fix_instructions(
                run.errors, source=source, advisor=advisor(), objective={"params": {"outcome": "x"}}
            )
        )
    return texts


def test_the_v3_prompt_and_the_repair_texts_hold_no_task_id() -> None:
    template = (CONFIG_DIR / "prompt_casp_gen_v3.md").read_text(encoding="utf-8")
    source = (REPO / "src" / "robosearch" / "casp" / "repair.py").read_text(encoding="utf-8")
    for text in (template, source, "\n".join(_repair_battery())):
        assert not re.search(r"casp-(dev|v1)-\d", text)
        assert "casp-v1" not in text and "casp-dev" not in text


def test_no_seven_word_run_of_a_dev_task_text_is_in_the_v3_rules_or_the_repair_texts() -> None:
    rows = _dev_rows()
    template = (CONFIG_DIR / "prompt_casp_gen_v3.md").read_text(encoding="utf-8")
    source = (REPO / "src" / "robosearch" / "casp" / "repair.py").read_text(encoding="utf-8")
    ours = _shingles(template) | _shingles(source) | _shingles("\n".join(_repair_battery()))
    for row in rows:
        assert not (_shingles(str(row["text_en"])) & ours), str(row["text_en"])[:60]
        assert not (_shingles(str(row["text_ja"])) & ours)
        assert str(row["task_id"]) not in template


def test_the_template_parameter_names_of_the_dev_tasks_are_not_written_into_the_prompt() -> None:
    """The prompt says where the key names are (the parameters JSON); it never lists them."""
    rows = _dev_rows()
    template = (CONFIG_DIR / "prompt_casp_gen_v3.md").read_text(encoding="utf-8")
    known = {p.name for e in registry().entries for p in e.signature}
    known |= set(FIELD_ALIASES) | set(EPISODE_FIELDS)
    known |= {"task_type", "robot_model", "failure_mode", "in_family", "max_per_family"}
    keys: set[str] = set()

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for k, v in cast("dict[str, object]", value).items():
                keys.add(k)
                walk(v)

    for row in rows:
        walk(row["params"])
    distinctive = {k for k in keys if "_" in k and k not in known and len(k) >= 8}
    assert distinctive  # the data has such keys; otherwise this test checks nothing
    for key in distinctive:
        assert key not in template, key


# ===================================================================== the new partition
def test_the_repair_text_and_the_prompt_version_change_the_partition() -> None:
    request = PrepareRequest(
        system="P",
        tasks=(),
        config_dir=CONFIG_DIR,
        generator=generator_config(),
        mock=True,
        policy_generator=MockPolicyGenerator({}),
    )
    pins = prepare_p(request)
    assert pins.options["repair_text"] == REPAIR_TEXT_VERSION == "casp-repair-v3"
    assert pins.prompt_version == "casp-gen-v3"
    wiring: dict[str, object] = {"index_name": INDEX}
    now = options_digest({"generator": dict(pins.options), "wiring": wiring})
    for older in ("casp-repair-v2", "casp-repair-v1"):
        before = {**pins.options, "repair_text": older}
        assert now != options_digest({"generator": before, "wiring": wiring})
    assert pins.prompt_version != "casp-gen-v2"
    # the wiring hash of generator.yaml (prompt file and version) is part of the partition too
    other = {**wiring, "generator_config_sha256": "0" * 64}
    assert now != options_digest({"generator": dict(pins.options), "wiring": other})


def test_the_sequence_of_the_runtime_codes_is_the_one_the_interpreter_can_report() -> None:
    """Every code the repair module treats as a run error is a real code of the SDK or of the
    interpreter or the loop (so the dispatch table does not rot)."""
    from robosearch.casp.repair import _RUNTIME_CODES  # pyright: ignore[reportPrivateUsage]

    sources = ""
    for rel in ("lang/interpreter.py", "sdk", "runtime.py"):
        path = REPO / "src" / "robosearch" / "casp" / rel
        files: Sequence[Path] = [path] if path.is_file() else sorted(path.glob("*.py"))
        sources += "\n".join(f.read_text(encoding="utf-8") for f in files)
    for code in _RUNTIME_CODES:
        assert f'"{code}"' in sources, code
