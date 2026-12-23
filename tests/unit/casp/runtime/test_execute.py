# ruff: noqa: E501  (policy sources are data: long one-line literals are the readable form)
"""``execute_policy``: validation, run, error classes, budgets, STOP and the deadline watcher."""

from __future__ import annotations

import hashlib
import threading
import time

import pytest

from robosearch.casp.lang import BudgetExceeded
from robosearch.casp.runtime import execute_policy
from robosearch.casp.runtime_trace import MemoryTraceSink
from robosearch.casp.sdk import NullMeter, SdkEnv
from robosearch.casp.structure import IndexStructureReader
from robosearch.schemas import REPAIR_ERROR_CLASSES, CallLimits, PrimitiveCallData

from ._support import (
    FakeClock,
    FakeRetrieval,
    default_budget,
    make_world,
    objective,
    overlapping_payloads,
    run_policy,
)

pytestmark = pytest.mark.unit

T2 = """
def policy(ctx, objective):
    eps = ctx.episodes(robot_model="franka_panda")
    groups = ctx.group_by(eps, keys=["task_type"])
    t = ctx.table(groups, n=ctx.count(), rate=ctx.rate("task_success"))
    return ctx.result(table=t, stop="objective_satisfied")
"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------------------- a clean run
def test_a_clean_run_returns_the_result_and_accounts_the_cell() -> None:
    world = make_world()
    run = run_policy(world, T2)
    assert run.error_class is None and run.ok and not run.final
    result = run.result
    assert result.termination_reason == "objective_satisfied" and result.satisfied
    assert result.policy_id == _sha(T2) == run.policy_id
    assert result.table is not None and result.table.columns == ("task_type", "n", "rate")
    assert [r[0] for r in result.table.rows] == ["pick_and_place", "push_slide", "stack"]
    assert run.stats.primitive_calls == 6 and run.stats.steps > 0
    assert run.stats.calls["free"] == 5 and run.stats.calls["cheap"] == 1
    assert run.stats.output_rows == 3
    assert not run.abandoned_calls and run.abandoned_threads_alive == 0
    assert result.trace_id == world.env.trace_id
    assert result.unresolved == () and result.caveats == ()


def test_the_objective_reaches_the_policy_as_plain_data() -> None:
    world = make_world()
    source = """
def policy(ctx, objective):
    if objective["question"] == "which cell is worst?":
        return ctx.result(items=[], unresolved="seen the question", stop="no_results")
    return ctx.result(items=[], unresolved="wrong question", stop="no_results")
"""
    run = run_policy(world, source)
    assert run.result.unresolved == ("seen the question",)


# ------------------------------------------------------------------------ validator classes
def test_a_validator_refusal_is_a_structured_validation_error() -> None:
    world = make_world()
    run = run_policy(world, "import os\ndef policy(ctx, objective):\n    return ctx.result()\n")
    assert run.error_class == "ValidationError" and not run.ok and not run.executed
    assert run.errors and run.errors[0].code in {"ForbiddenSyntax", "ForbiddenName"}
    assert run.errors[0].line == 1
    assert run.result.termination_reason == "error" and not run.result.items
    assert run.stats.primitive_calls == 0  # nothing ran


def test_a_syntax_error_has_its_own_class() -> None:
    run = run_policy(make_world(), "def policy(ctx, objective:\n    return 1\n")
    assert run.error_class == "SyntaxError"
    assert run.errors[0].code == "SyntaxError" and run.errors[0].line is not None


def test_unknown_primitive_and_argument_come_with_close_match_hints() -> None:
    world = make_world()
    unknown = run_policy(
        world,
        "def policy(ctx, objective):\n    return ctx.episods()\n",
    )
    assert unknown.error_class == "ValidationError"
    assert unknown.errors[0].code == "UnknownPrimitive"
    assert unknown.errors[0].hint is not None and "ctx.episodes" in unknown.errors[0].hint
    bad_arg = run_policy(
        world,
        "def policy(ctx, objective):\n    return ctx.result(item=[])\n",
    )
    assert bad_arg.error_class == "ValidationError"
    assert bad_arg.errors[0].code == "UnknownArgument"
    assert bad_arg.errors[0].hint is not None and "items" in bad_arg.errors[0].hint


def test_an_oversize_source_is_refused_before_it_is_parsed() -> None:
    run = run_policy(make_world(), "x = 1\n" * 40_000)
    assert run.error_class == "ValidationError" and run.errors[0].code == "SourceTooLarge"
    assert run.errors[0].line is None


# --------------------------------------------------------------------------- run-time classes
def test_a_primitive_error_carries_code_message_and_hint() -> None:
    source = 'def policy(ctx, objective):\n    return ctx.episodes(outcome="maybe")\n'
    run = run_policy(make_world(), source)
    assert run.error_class == "PrimitiveError" and run.executed
    assert run.errors[0].code == "UnknownValue" and run.errors[0].line == 2
    assert run.errors[0].hint is not None
    assert run.result.termination_reason == "error"


def test_a_python_level_runtime_error_is_the_runtime_error_class() -> None:
    source = "def policy(ctx, objective):\n    x = 0\n    return 1 // x\n"
    run = run_policy(make_world(), source)
    assert run.error_class == "RuntimeError"
    assert run.errors[0].code == "DivisionByZero" and run.errors[0].line == 3


@pytest.mark.parametrize(
    "body", ["return ctx.episodes()", "return None", 'return "done"', "return [1, 2]"]
)
def test_returning_anything_but_ctx_result_is_refused(body: str) -> None:
    run = run_policy(make_world(), f"def policy(ctx, objective):\n    {body}\n")
    assert run.error_class == "RuntimeError" and run.errors[0].code == "NotAResult"
    assert run.errors[0].hint is not None and "ctx.result" in run.errors[0].hint
    assert not run.result.items


def test_a_result_handle_of_another_run_is_refused() -> None:
    from robosearch.casp.runtime_result import ResultDraft, ResultHandle

    foreign = ResultHandle(ResultDraft((), (), None, (), None), owner=object())
    world = make_world()

    def leaked(*args: object, **kwargs: object) -> object:
        return foreign

    run = run_policy(
        world,
        'def policy(ctx, objective):\n    return ctx.facts("x")\n',
        primitives_extra={"facts": leaked},
    )
    assert run.error_class == "RuntimeError" and run.errors[0].code == "NotAResult"


def test_an_empty_result_is_the_soft_class_and_still_a_result() -> None:
    run = run_policy(make_world(), "def policy(ctx, objective):\n    return ctx.result(items=[])\n")
    assert run.error_class == "EmptyResult" and run.soft and run.ok and not run.final
    assert run.result.termination_reason == "no_results" and not run.result.satisfied
    assert run.errors[0].code == "EmptyResult" and run.errors[0].hint is not None
    declared = run_policy(
        make_world(),
        'def policy(ctx, objective):\n    return ctx.result(items=[], stop="no_results")\n',
    )
    assert declared.soft and declared.declared_stop == "no_results"


def test_every_error_class_is_in_the_repair_vocabulary() -> None:
    world = make_world()
    sources = [
        "def policy(ctx, objective:\n    return 1\n",
        "import os\n",
        'def policy(ctx, objective):\n    return ctx.episodes(outcome="maybe")\n',
        "def policy(ctx, objective):\n    return 1 // 0\n",
        "def policy(ctx, objective):\n    return ctx.result(items=[])\n",
    ]
    classes = {run_policy(world, s).error_class for s in sources}
    assert classes == {
        "SyntaxError",
        "ValidationError",
        "PrimitiveError",
        "RuntimeError",
        "EmptyResult",
    }
    assert classes <= set(REPAIR_ERROR_CLASSES)


# ------------------------------------------------------------- never a bare Python exception
@pytest.mark.parametrize(
    "boom",
    [
        ValueError("bad /Users/someone/secret/path.txt"),
        KeyError("k"),
        OSError("disk /private/var/x"),
        ZeroDivisionError(),
        RuntimeError("GEMINI_API_KEY=AIzaSyFAKEFAKEFAKEFAKEFAKEFAKEFAKE00"),
    ],
)
def test_a_primitive_that_raises_a_bare_exception_becomes_a_structured_error(
    boom: Exception,
) -> None:
    world = make_world()

    def broken(*args: object, **kwargs: object) -> object:
        raise boom

    run = run_policy(
        world,
        "def policy(ctx, objective):\n    return ctx.episode_of(1)\n",
        primitives_extra={"episode_of": broken},
    )
    assert run.error_class == "RuntimeError" and run.errors[0].code == "PrimitiveFailed"
    blob = run.errors[0].model_dump_json() + run.result.model_dump_json()
    assert "/Users" not in blob and "/private" not in blob and "AIza" not in blob


def test_mis_wired_calls_are_the_only_exceptions() -> None:
    world = make_world()
    with pytest.raises(ValueError):
        execute_policy(T2, objective(), env=world.env, budget=default_budget(wall_sec=1.0))
    with pytest.raises(ValueError):
        run_policy(world, T2, primitives_extra={"nonsense": lambda: None})
    with pytest.raises(ValueError):
        run_policy(world, T2, primitives_extra={"result": lambda: None})
    plain = SdkEnv.open(world.catalog, IndexStructureReader(world.backend), run_id=world.env.run_id)
    with pytest.raises(ValueError):
        execute_policy(T2, objective(), env=plain, budget=world.budget)
    assert isinstance(plain.meter, NullMeter)


def test_extra_primitives_replace_sdk_ones() -> None:
    world = make_world()
    fake = FakeRetrieval(world, {"hit": list(overlapping_payloads(0)[:1])})
    run = run_policy(
        world,
        'def policy(ctx, objective):\n    hits = ctx.search("hit")\n    return ctx.result(items=hits)\n',
        primitives_extra=fake.extras(),
    )
    assert run.error_class is None and len(run.result.items) == 1
    assert fake.calls == ["hit"]


# ---------------------------------------------------------------------------- budgets
def test_a_spent_call_budget_ends_the_run_and_no_call_starts_past_the_limit() -> None:
    world = make_world(
        budget=default_budget(calls=CallLimits(free=100, cheap=2, moderate=5, expensive=5))
    )
    source = """
def policy(ctx, objective):
    n = 0
    for i in range(40):
        n = ctx.count(ctx.episodes(task_type="stack"))
    return ctx.result(items=[])
"""
    run = run_policy(world, source)
    assert run.error_class == "BudgetExceeded" and run.final
    assert run.result.termination_reason == "budget_exhausted" and run.budget_kind == "calls"
    assert world.meter.calls_by_class()["cheap"] == 2  # episodes() ran twice, never a third time
    assert world.meter.calls_by_name()["episodes"] == 3  # the third call was started and refused
    assert world.meter.primitive_calls <= 2 * 2 + 1 + 1  # overshoot of one primitive at most


def test_a_spent_row_budget_overshoots_by_at_most_one_primitive() -> None:
    world = make_world(budget=default_budget(rows=100))
    source = """
def policy(ctx, objective):
    a = ctx.episodes()
    b = ctx.episodes()
    c = ctx.episodes()
    return ctx.result(items=a)
"""
    run = run_policy(world, source)
    assert run.budget_kind == "rows" and run.error_class == "BudgetExceeded"
    assert world.meter.calls_by_name()["episodes"] == 2  # the primitive that crossed the limit
    assert world.meter.rows <= 100 + 72


def test_the_step_budget_ends_a_loop() -> None:
    world = make_world(budget=default_budget(steps=300))
    source = """
def policy(ctx, objective):
    n = 0
    for i in range(10000):
        n = n + 1
    return ctx.result(items=[])
"""
    run = run_policy(world, source)
    assert run.error_class == "BudgetExceeded" and run.budget_kind in {"steps", "range_cap"}
    assert run.stats.steps <= 301 + 50


def test_a_second_cell_sees_the_remaining_budget_of_the_first() -> None:
    world = make_world(budget=default_budget(steps=3_000))
    source = "def policy(ctx, objective):\n    return ctx.result(items=[])\n"
    first = run_policy(world, source)
    second = run_policy(world, source, cell=1)
    assert world.meter.steps == first.stats.steps + second.stats.steps
    assert world.meter.remaining().steps == 3_000 - world.meter.steps


# ------------------------------------------------------------------------------ STOP file
def test_a_stop_before_the_run_ends_it_without_running_anything() -> None:
    world = make_world()
    world.stop.set()
    run = run_policy(world, T2)
    assert run.termination_reason == "stopped" and run.error_class is None
    assert run.final and not run.ok and run.stats.primitive_calls == 0
    assert run.budget_kind == "stop_file"


def test_a_stop_during_a_primitive_takes_effect_before_the_next_primitive() -> None:
    world = make_world()
    started: list[str] = []

    def stopping_facts(*args: object, **kwargs: object) -> object:
        started.append("facts")
        world.stop.set()  # the STOP appears while this primitive runs
        return 5

    source = """
def policy(ctx, objective):
    a = ctx.episodes()
    b = ctx.facts("x")
    c = ctx.episodes()
    return ctx.result(items=c)
"""
    run = run_policy(world, source, primitives_extra={"facts": stopping_facts})
    assert run.termination_reason == "stopped" and run.error_class is None
    assert started == ["facts"]  # facts finished
    assert world.meter.calls_by_name() == {
        "episodes": 1,
        "facts": 1,
    }  # the next episodes() never started
    assert not run.result.items


def test_stop_between_cells_is_visible_to_the_driver_through_the_meter() -> None:
    world = make_world()
    first = run_policy(world, "def policy(ctx, objective):\n    return ctx.result(items=[])\n")
    assert first.soft
    world.stop.set()
    with pytest.raises(BudgetExceeded) as info:
        world.meter.check_stop()  # the repair loop calls this before asking the model again
    assert info.value.kind == "stop_file"


# ---------------------------------------------------------------------- deadline watcher
SEARCH_POLICY = """
def policy(ctx, objective):
    first = ctx.search("grasp")
    second = ctx.search("grasp")
    n = ctx.episodes()
    return ctx.result(items=first)
"""


def test_a_primitive_that_returns_late_ends_the_run_and_no_further_call_starts() -> None:
    clock = FakeClock()
    world = make_world(budget=default_budget(wall_sec=1.0), clock=clock)
    phase, _ = overlapping_payloads(0)
    fake = FakeRetrieval(
        world, {"grasp": [phase]}, on_call=lambda _: setattr(clock, "now", clock.now + 3.0)
    )
    run = run_policy(world, SEARCH_POLICY, primitives_extra=fake.extras(), clock=clock)
    assert run.termination_reason == "budget_exhausted" and run.budget_kind == "wall_sec"
    assert run.error_class == "BudgetExceeded" and not run.result.items
    assert fake.calls == ["grasp"]  # the second search and episodes() never started
    assert world.meter.calls_by_name() == {"search": 1}
    assert len(run.abandoned_calls) == 1
    abandoned = run.abandoned_calls[0]
    assert abandoned.primitive == "search" and len(abandoned.args_sha256) == 64
    assert abandoned.elapsed_ms >= 3000.0
    assert run.result.abandoned_calls == run.abandoned_calls
    assert run.abandoned_threads_alive == 0
    assert world.meter.aborted == "wall_sec"


def test_a_primitive_that_blocks_is_abandoned_at_the_deadline_and_the_thread_is_reported() -> None:
    release = threading.Event()
    late_charges: list[str] = []
    world = make_world(budget=default_budget(wall_sec=0.12))
    phase, _ = overlapping_payloads(0)

    def blocked(key: str) -> None:
        release.wait(5.0)
        try:
            world.env.meter.charge_rows(7)  # a late worker must not be able to spend anything
        except BudgetExceeded as exc:
            late_charges.append(exc.kind)

    fake = FakeRetrieval(world, {"grasp": [phase]}, on_call=blocked)
    started = time.monotonic()
    try:
        run = run_policy(world, SEARCH_POLICY, primitives_extra=fake.extras())
        waited = time.monotonic() - started
        assert waited < 1.5, "the runtime must not wait for the blocked primitive"
        assert run.termination_reason == "budget_exhausted" and run.budget_kind == "wall_sec"
        assert [a.primitive for a in run.abandoned_calls] == ["search"]
        assert run.abandoned_threads_alive == 1  # a Python thread cannot be killed
        assert run.stats.primitive_calls == 1
    finally:
        release.set()
    deadline = time.monotonic() + 2.0
    while not late_charges and time.monotonic() < deadline:
        time.sleep(0.01)
    assert late_charges == ["wall_sec"]  # the meter refused the late worker
    assert world.meter.rows == 0


def test_the_watcher_waits_a_bounded_time_for_the_thread_at_the_end() -> None:
    release = threading.Event()
    world = make_world(budget=default_budget(wall_sec=0.05))
    fake = FakeRetrieval(world, {}, on_call=lambda _: release.wait(0.3))
    started = time.monotonic()
    run = run_policy(world, SEARCH_POLICY, primitives_extra=fake.extras(), join_timeout_sec=0.5)
    elapsed = time.monotonic() - started
    release.set()
    assert run.abandoned_calls and run.abandoned_threads_alive == 0  # it finished inside the wait
    assert elapsed < 1.5


def test_an_exception_inside_a_slow_primitive_reaches_the_policy_as_its_own_class() -> None:
    world = make_world()

    def bad_search(*args: object, **kwargs: object) -> object:
        from robosearch.casp.sdk import SdkError

        raise SdkError("BadQuery", "the query is empty", "write a query")

    run = run_policy(
        world,
        'def policy(ctx, objective):\n    return ctx.search("")\n',
        primitives_extra={"search": bad_search},
    )
    assert run.error_class == "PrimitiveError" and run.errors[0].code == "BadQuery"
    assert run.errors[0].hint == "write a query"


def test_fast_primitives_do_not_start_threads() -> None:
    before = threading.active_count()
    run_policy(make_world(), T2)
    assert threading.active_count() == before


# ------------------------------------------------------------------------------ the trace
def test_the_trace_has_the_event_kinds_in_order_with_valid_primitive_data() -> None:
    world = make_world()
    sink = MemoryTraceSink()
    run = run_policy(world, T2, trace=sink)
    kinds = [e.event for e in sink.events]
    assert kinds[:2] == ["validate", "execute"] and kinds[-1] == "execute"
    assert kinds.count("primitive") == run.stats.primitive_calls == 6
    assert [e.seq for e in sink.events] == list(range(len(sink.events)))
    primitives = [
        PrimitiveCallData.model_validate(e.data) for e in sink.events if e.event == "primitive"
    ]
    assert [p.name for p in primitives] == [
        "episodes",
        "group_by",
        "count",
        "rate",
        "table",
        "result",
    ]
    assert primitives[0].rows_out == 36 and primitives[0].cost_class == "cheap"
    assert primitives[-1].cost_class == "free"
    assert all(len(p.args_sha256) == 64 for p in primitives)
    assert sink.events[-1].data["termination_reason"] == "objective_satisfied"
    times = [e.t_sec for e in sink.events]
    assert times == sorted(times)


def test_a_trace_sink_that_cannot_write_ends_the_run_with_error() -> None:
    class Broken:
        def emit(self, event: object) -> None:
            raise OSError("disk full at /Users/someone/x")

        def close(self) -> None:
            return None

    run = run_policy(make_world(), T2, trace=Broken())
    assert run.termination_reason == "error" and run.error_class == "RuntimeError"
    assert run.errors[0].code == "TraceWriteFailed" and run.trace_failed
    assert "/Users" not in run.result.model_dump_json()


def test_the_stop_event_is_written_for_a_final_termination() -> None:
    world = make_world(
        budget=default_budget(calls=CallLimits(free=100, cheap=0, moderate=1, expensive=1))
    )
    sink = MemoryTraceSink()
    run_policy(world, T2, trace=sink)
    stop = [e for e in sink.events if e.event == "stop"]
    assert len(stop) == 1 and stop[0].data["termination_reason"] == "budget_exhausted"


def test_an_unfinished_run_still_answers_with_the_run_level_caveat() -> None:
    world = make_world(
        budget=default_budget(
            wall_sec=30.0, calls=CallLimits(free=1000, cheap=1000, moderate=1000, expensive=1)
        )
    )
    phase, _ = overlapping_payloads(0)
    fake = FakeRetrieval(world, {"grasp": [phase]})
    run = run_policy(world, SEARCH_POLICY, primitives_extra=fake.extras())
    assert run.budget_kind == "calls"
    assert [c.code for c in run.result.caveats] == ["non_exhaustive_search"]
    assert run.result.caveats[0].text in run.result.unresolved


# ------------------------------------------------------------------ limits come from the Budget
def test_the_budget_not_the_run_limits_decides_the_wall_and_step_caps() -> None:
    from robosearch.casp.lang import RunLimits

    world = make_world(budget=default_budget(wall_sec=120.0, steps=400_000))
    cramped = RunLimits(wall_sec=0.0001, max_steps=5, max_call_depth=4)
    run = run_policy(world, T2, limits=cramped)
    assert run.error_class is None and run.stats.steps > 5  # the Budget rules, not RunLimits
    deep = (
        "def a(x):\n    return b(x)\n\ndef b(x):\n    return c(x)\n\n"
        "def c(x):\n    return d(x)\n\ndef d(x):\n    return e(x)\n\n"
        "def e(x):\n    return x\n\n"
        "def policy(ctx, objective):\n    return ctx.result(items=[a(1)])\n"
    )
    stopped = run_policy(make_world(), deep, limits=cramped)  # structural caps still apply
    assert stopped.budget_kind == "call_depth"


def test_the_policy_id_is_the_sha256_of_the_source_text() -> None:
    run = run_policy(make_world(), T2)
    assert run.policy_id == hashlib.sha256(T2.encode()).hexdigest()
    assert run.result.policy_id == run.policy_id


def test_a_keyword_the_sdk_signature_lacks_is_refused_by_the_validator() -> None:
    run = run_policy(
        make_world(),
        "def policy(ctx, objective):\n    return ctx.result(items=ctx.take(ctx.episodes(), count=3))\n",
    )
    assert run.error_class == "ValidationError" and run.errors[0].code == "UnknownArgument"
    assert "count" in run.errors[0].message and run.stats.primitive_calls == 0
