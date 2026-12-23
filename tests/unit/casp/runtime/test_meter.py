"""``BudgetMeter``: the immutable Budget is the only source of limits (ADR-0024 D-5)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from robosearch.casp.lang import BudgetExceeded
from robosearch.casp.runtime_meter import STOP_KIND, BudgetMeter
from robosearch.casp.sdk import Meter
from robosearch.schemas import Budget, CallLimits

from ._support import FakeClock, default_budget

pytestmark = pytest.mark.unit


def test_it_satisfies_the_sdk_meter_protocol() -> None:
    assert isinstance(BudgetMeter(default_budget()), Meter)


@pytest.mark.parametrize("cost_class", ["free", "cheap", "moderate", "expensive"])
def test_each_cost_class_has_its_own_limit_and_the_over_limit_call_is_refused(
    cost_class: str,
) -> None:
    calls = {"free": 50, "cheap": 50, "moderate": 50, "expensive": 50, cost_class: 3}
    meter = BudgetMeter(default_budget(calls=CallLimits(**calls)))
    for _ in range(3):
        meter.charge_call(cost_class)
    with pytest.raises(BudgetExceeded) as info:
        meter.charge_call(cost_class)
    assert info.value.kind == "calls"
    assert meter.calls_by_class()[cost_class] == 3  # the refused call was not counted
    for other in {"free", "cheap", "moderate", "expensive"} - {cost_class}:
        meter.charge_call(other)  # the other classes are unaffected


def test_unknown_cost_class_is_a_programming_error() -> None:
    with pytest.raises(ValueError):
        BudgetMeter(default_budget()).charge_call("huge")


def test_rows_overshoot_is_at_most_the_one_primitive_that_crossed_the_limit() -> None:
    meter = BudgetMeter(default_budget(rows=100))
    meter.charge_rows(60)
    meter.charge_rows(40)  # exactly the budget: still fine
    with pytest.raises(BudgetExceeded) as info:
        meter.charge_rows(1)
    assert info.value.kind == "rows"
    assert meter.rows == 101  # one primitive past the limit, no more


def test_call_overshoot_bound_is_zero_started_calls_past_the_limit() -> None:
    meter = BudgetMeter(default_budget(calls=CallLimits(free=0, cheap=5, moderate=0, expensive=0)))
    started = 0
    with pytest.raises(BudgetExceeded):
        while True:
            meter.charge_call("cheap")
            started += 1
    assert started == 5  # never more than the limit; the H6 bound (limit + 1) holds a fortiori


def test_wall_deadline_uses_the_injected_clock() -> None:
    clock = FakeClock(10.0)
    meter = BudgetMeter(default_budget(wall_sec=5.0), clock=clock)
    assert meter.deadline == 15.0
    clock.now = 15.0
    meter.check_deadline()  # exactly at the deadline is still inside
    clock.now = 15.01
    with pytest.raises(BudgetExceeded) as info:
        meter.check_deadline()
    assert info.value.kind == "wall_sec"
    assert meter.elapsed() == pytest.approx(5.01)


def test_hook_checks_stop_deadline_and_counts_calls() -> None:
    clock = FakeClock()
    flag = {"stop": False}
    meter = BudgetMeter(
        default_budget(wall_sec=1.0), clock=clock, stop_requested=lambda: flag["stop"]
    )
    meter.on_primitive_call("episodes")
    meter.on_primitive_call("episodes")
    meter.on_primitive_call("count")
    assert meter.primitive_calls == 3 and meter.calls_by_name() == {"episodes": 2, "count": 1}
    flag["stop"] = True
    with pytest.raises(BudgetExceeded) as stopped:
        meter.on_primitive_call("episodes")
    assert stopped.value.kind == STOP_KIND
    assert meter.primitive_calls == 3  # the call that saw STOP never started
    flag["stop"] = False
    clock.now += 2.0
    with pytest.raises(BudgetExceeded) as late:
        meter.on_primitive_call("episodes")
    assert late.value.kind == "wall_sec"


def test_output_accounting_refuses_more_than_the_limits() -> None:
    meter = BudgetMeter(default_budget(output_rows=10, output_bytes=1000))
    assert meter.output_limits() == (10, 1000)
    meter.note_output(10, 1000)
    with pytest.raises(BudgetExceeded) as rows:
        meter.note_output(11, 10)
    assert rows.value.kind == "output_rows"
    with pytest.raises(BudgetExceeded) as size:
        meter.note_output(1, 1001)
    assert size.value.kind == "output_bytes"


def test_generation_attempts_and_tokens_are_budgeted() -> None:
    meter = BudgetMeter(default_budget(generation_attempts=2, generated_tokens=100))
    meter.charge_generation(tokens=60)
    with pytest.raises(BudgetExceeded) as tokens:
        meter.charge_generation(tokens=60)
    assert tokens.value.kind == "generated_tokens"
    meter2 = BudgetMeter(default_budget(generation_attempts=1, generated_tokens=100))
    meter2.charge_generation(tokens=1)
    with pytest.raises(BudgetExceeded) as attempts:
        meter2.charge_generation(tokens=1)
    assert attempts.value.kind == "generation_attempts"


def test_remaining_is_a_read_only_snapshot_with_zeros_allowed() -> None:
    clock = FakeClock()
    budget = default_budget(wall_sec=10.0, steps=1000, rows=50)
    meter = BudgetMeter(budget, clock=clock)
    meter.charge_call("cheap")
    meter.charge_rows(20)
    meter.note_steps(400)
    clock.now += 4.0
    left = meter.remaining()
    assert isinstance(left, Budget)
    assert left.wall_sec == pytest.approx(6.0) and left.steps == 600 and left.rows == 30
    assert left.calls.cheap == budget.calls.cheap - 1
    assert left is not meter.budget and meter.budget == budget  # the limits themselves are intact
    with pytest.raises(ValidationError):  # frozen: a snapshot cannot be edited into a new limit
        left.rows = 10**6  # type: ignore[misc]
    clock.now += 100.0
    meter.charge_rows(30)
    assert meter.remaining().wall_sec == 0.0 and meter.remaining().rows == 0


def test_an_aborted_meter_refuses_every_charge() -> None:
    meter = BudgetMeter(default_budget())
    meter.abort("wall_sec")
    for action in (
        lambda: meter.charge_call("free"),
        lambda: meter.charge_rows(1),
        lambda: meter.check_deadline(),
        lambda: meter.on_primitive_call("episodes"),
    ):
        with pytest.raises(BudgetExceeded) as info:
            action()
        assert info.value.kind == "wall_sec"


def test_usage_has_only_numbers() -> None:
    usage = BudgetMeter(default_budget()).usage()
    assert all(isinstance(v, int | float) for v in usage.values())
