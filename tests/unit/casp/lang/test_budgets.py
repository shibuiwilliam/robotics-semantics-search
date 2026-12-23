"""Metering of the PolicyPy interpreter: every bomb stops at a named budget (P8-L2, D-2)."""

from __future__ import annotations

import time

import pytest

from robosearch.casp.lang import (
    BudgetExceeded,
    Hooks,
    PolicyRuntimeError,
    RunLimits,
    ValidatedModule,
    ValidatorLimits,
)
from tests.unit.casp.lang._fakes import (
    FakeClock,
    FakeHost,
    deep_sum_tree,
    make_interpreter,
    ret,
    run_source,
    run_unchecked,
    unchecked,
)

pytestmark = pytest.mark.unit


def _budget(source: str, *, limits: RunLimits | None = None, **kw: object) -> BudgetExceeded:
    started = time.perf_counter()
    with pytest.raises(BudgetExceeded) as info:
        run_source(source, limits=limits, **kw)  # type: ignore[arg-type]
    assert time.perf_counter() - started < 3.0, "a bomb must stop promptly"
    return info.value


def _policy(*body: str) -> str:
    return "def policy(ctx, objective):\n" + "".join(f"    {line}\n" for line in body)


# ----------------------------------------------------------------------------- integers and floats
def test_repeated_squaring_stops_at_the_int_cap_with_few_steps() -> None:
    source = _policy("x = 3", *["x = x * x"] * 26, "return x")
    interp = make_interpreter()
    from tests.unit.casp.lang._fakes import compile_policy

    started = time.perf_counter()
    with pytest.raises(BudgetExceeded) as info:
        interp.run(compile_policy(source), None)
    assert time.perf_counter() - started < 1.0
    assert info.value.kind == "int_magnitude"
    assert interp.last_stats is not None and interp.last_stats.steps < 200


def test_int_cap_is_exactly_two_to_the_63() -> None:
    assert run_source(_policy("x = 9223372036854775807", "return x + 1")) == 2**63
    assert (
        _budget(_policy("x = 9223372036854775807", "y = x + 1", "return y + 1")).kind
        == "int_magnitude"
    )
    assert run_source(_policy("x = -9223372036854775807", "return x - 1")) == -(2**63)
    assert (
        _budget(_policy("x = -9223372036854775807", "y = x - 1", "return y - 1")).kind
        == "int_magnitude"
    )


@pytest.mark.parametrize(
    "body",
    [
        "x = 4611686018427387904\n    return x * 4",
        "x = 3037000500\n    return x * x",
        "x = 9223372036854775807\n    y = x + x\n    return y",
        "x = 9223372036854775807\n    return -x - 5",
        "return sum([9223372036854775807, 9223372036854775807])",
        "return abs(-9223372036854775807) * 2",
        "x = 9223372036854775807\n    return x * 9223372036854775807 // 1",
    ],
)
def test_every_arithmetic_result_is_checked_against_the_int_cap(body: str) -> None:
    assert _budget("def policy(ctx, objective):\n    " + body + "\n").kind == "int_magnitude"


def test_int_from_a_long_string_is_refused_before_conversion() -> None:
    source = _policy("s = '9'", "n = 5000", "t = s * n", "return int(t)")
    assert _budget(source).kind == "int_magnitude"


def test_float_overflow_and_non_finite_values_are_budget_errors() -> None:
    for body in (
        "x = 1e308\n    return x * 10.0",
        "x = 1e308\n    return x + x",
        "return float('inf')",
        "return float('nan')",
        "return float('1e999')",
        "return 1e308 * 1e308",
    ):
        assert _budget("def policy(ctx, objective):\n    " + body + "\n").kind == "float_range", (
            body
        )


def test_division_by_zero_is_a_runtime_error_not_a_budget_error() -> None:
    with pytest.raises(PolicyRuntimeError) as info:
        run_source(_policy("x = 0.0", "return 1.0 / x"))
    assert info.value.code == "DivisionByZero"


# ----------------------------------------------------------------------------- range and builtins
def test_huge_range_is_refused_at_the_call() -> None:
    assert _budget(ret("sum(range(1000000000000))")).kind == "range_cap"
    assert _budget(ret("list(range(100000000))")).kind == "range_cap"
    assert (
        _budget(_policy("for i in range(100000000):", "    pass", "return 1")).kind == "range_cap"
    )
    assert _budget(ret("range(0, 10, 1)[0] + len(range(1, 1000000000, 1))")).kind == "range_cap"


def test_range_cap_is_configurable_and_exact() -> None:
    limits = RunLimits(max_range_len=10)
    assert run_source(ret("len(range(10))"), limits=limits) == 10
    assert _budget(ret("len(range(11))"), limits=limits).kind == "range_cap"
    assert run_source(ret("len(range(0, 100, 10))"), limits=limits) == 10


def test_builtins_are_charged_by_element_count_before_the_work() -> None:
    limits = RunLimits(max_steps=2_000, max_range_len=10**7, max_container_len=10**7)
    for expr in (
        "sum(range(1000000))",
        "len(list(range(1000000)))",
        "len(sorted(range(1000000)))",
        "any(range(1000000))",
        "all(range(1000000))",
        "len(set(range(1000000)))",
        "len(tuple(range(1000000)))",
        "max(range(1000000))",
        "len(list(reversed(range(1000000))))",
        "len(list(enumerate(range(1000000))))",
        "len(list(zip(range(1000000), range(1000000))))",
    ):
        assert _budget(ret(expr), limits=limits).kind == "element_charge", expr


def test_join_split_and_comprehension_are_charged() -> None:
    limits = RunLimits(max_steps=3_000, max_range_len=10**6, max_container_len=10**6)
    source = _policy("xs = ['ab' for i in range(2500)]", "return len(','.join(xs))")
    assert _budget(source, limits=limits).kind in {"steps", "element_charge"}
    source2 = _policy("s = 'a,' ", "n = 10000", "t = s * n", "return len(t.split(','))")
    assert _budget(source2, limits=limits).kind in {"element_charge", "steps"}


def test_a_charged_builtin_that_fits_runs_normally() -> None:
    limits = RunLimits(max_steps=20_000)
    assert run_source(ret("sum(range(1000))"), limits=limits) == sum(range(1000))


def test_sort_is_charged_super_linearly() -> None:
    limits = RunLimits(max_steps=100_000, max_range_len=10**6, max_container_len=10**6)
    assert run_source(ret("len(sorted(range(100)))"), limits=limits) == 100
    assert _budget(ret("len(sorted(range(200000)))"), limits=limits).kind == "element_charge"


# ----------------------------------------------------------------------------- sizes
def test_sequence_repetition_is_capped_before_allocation() -> None:
    limits = RunLimits(max_string_len=1000, max_container_len=100)
    assert (
        _budget(_policy("s = 'a'", "n = 1000000000", "return s * n"), limits=limits).kind
        == "container_size"
    )
    assert (
        _budget(_policy("s = [0]", "n = 1000000000", "return n * s"), limits=limits).kind
        == "container_size"
    )
    assert (
        _budget(_policy("s = (0,)", "n = 1000000000", "return s * n"), limits=limits).kind
        == "container_size"
    )
    assert run_source(_policy("s = 'ab'", "n = 3", "return s * n"), limits=limits) == "ababab"
    assert run_source(_policy("s = [1]", "n = -4", "return s * n"), limits=limits) == []
    assert run_source(_policy("s = [1]", "n = 0", "return s * n"), limits=limits) == []


def test_container_and_string_growth_is_capped() -> None:
    limits = RunLimits(max_container_len=50, max_string_len=64)
    grow = _policy("xs = []", "for i in range(100):", "    xs.append(i)", "return len(xs)")
    assert _budget(grow, limits=limits).kind == "container_size"
    extend = _policy("xs = [1, 2]", "for i in range(40):", "    xs.extend(xs)", "return len(xs)")
    assert _budget(extend, limits=limits).kind == "container_size"
    double = _policy("s = 'ab'", "for i in range(40):", "    s = s + s", "return len(s)")
    assert _budget(double, limits=limits).kind == "container_size"
    comp = ret("[i for i in range(100)]")
    assert _budget(comp, limits=limits).kind == "container_size"
    dict_comp = ret("{i: i for i in range(100)}")
    assert _budget(dict_comp, limits=limits).kind == "container_size"
    fstring = _policy(
        "s = 'abcdefghij'", "for i in range(20):", "    s = f'{s}{s}'", "return len(s)"
    )
    assert _budget(fstring, limits=limits).kind == "container_size"
    join = _policy("xs = ['abcdefghij' for i in range(40)]", "return ','.join(xs)")
    assert _budget(join, limits=RunLimits(max_string_len=100)).kind == "container_size"


def test_concatenation_cost_is_charged_so_quadratic_loops_stop() -> None:
    limits = RunLimits(max_steps=20_000, max_string_len=10**6, max_container_len=10**6)
    source = _policy(
        "s = ''", "for i in range(100000):", "    s = s + 'xxxxxxxxxxxxxxxx'", "return len(s)"
    )
    assert _budget(source, limits=limits).kind in {"steps", "element_charge"}


def test_a_loop_cannot_build_a_shared_structure_that_blows_up_exponentially() -> None:
    """``x = [x, x]`` forty times would be 2**40 logical elements if sharing were allowed."""
    source = _policy("x = [1]", *["x = [x, x]"] * 40, "return len(x)")
    err = _budget(source, limits=RunLimits(max_steps=100_000, max_container_len=10_000))
    assert err.kind in {"element_charge", "steps", "container_size", "call_depth"}


# ----------------------------------------------------------------------------- steps, depth, time
def test_step_budget_stops_loops() -> None:
    limits = RunLimits(max_steps=1000)
    assert (
        _budget(
            _policy("n = 0", "for i in range(100000):", "    n = n + 1", "return n"), limits=limits
        ).kind
        == "steps"
    )
    nested = _policy(
        "n = 0",
        "for i in range(1000):",
        "    for j in range(1000):",
        "        n = n + 1",
        "return n",
    )
    assert _budget(nested, limits=limits).kind == "steps"


def test_node_visits_are_charged_individually() -> None:
    limits = RunLimits(max_steps=15)
    long_expr = ret(" + ".join(["1"] * 12))
    run_source(long_expr, limits=RunLimits(max_steps=100))
    assert _budget(long_expr, limits=limits).kind == "steps"


def test_call_depth_is_capped_at_run_time() -> None:
    n = 20
    helpers = (
        "".join(f"def f{i}(x):\n    return f{i + 1}(x)\n\n" for i in range(n))
        + f"def f{n}(x):\n    return x\n\n"
    )
    source = helpers + "def policy(ctx, objective):\n    return f0(1)\n"
    err = _budget(
        source,
        limits=RunLimits(max_call_depth=12),
        validator_limits=ValidatorLimits(max_functions=64),
    )
    assert err.kind == "call_depth"
    assert (
        run_source(
            source,
            limits=RunLimits(max_call_depth=40),
            validator_limits=ValidatorLimits(max_functions=64),
        )
        == 1
    )


def test_recursion_in_an_unvalidated_tree_hits_the_depth_cap_not_python() -> None:
    source = "def f(n):\n    return f(n + 1)\n\ndef policy(ctx, objective):\n    return f(1)\n"
    with pytest.raises(BudgetExceeded) as info:
        run_unchecked(source)
    assert info.value.kind == "call_depth"


def test_an_absurdly_deep_tree_is_a_budget_error_never_a_python_recursion_error() -> None:
    tree = deep_sum_tree(5000)
    module = ValidatedModule(
        tree=tree, functions=(), source_sha256="0" * 64, source_bytes=0, node_count=0
    )
    with pytest.raises(BudgetExceeded) as info:
        make_interpreter().run(module, None)
    assert info.value.kind == "call_depth"


def test_long_operator_chain_within_the_validator_depth_runs() -> None:
    expr = " + ".join(["1"] * 40)
    assert run_source(ret(expr)) == 40


def test_deadline_is_checked_with_a_fake_clock_every_n_steps() -> None:
    clock = FakeClock(tick=1.0)
    limits = RunLimits(wall_sec=5.0, deadline_check_every=16, max_steps=10**7)
    source = _policy("n = 0", "for i in range(100000):", "    n = n + 1", "return n")
    assert _budget(source, limits=limits, clock=clock).kind == "wall_sec"
    assert clock.reads >= 6


def test_deadline_is_checked_before_every_primitive_call() -> None:
    clock = FakeClock(tick=0.0)
    host = FakeHost()
    names: list[str] = []

    def hook(name: str) -> None:
        names.append(name)

    def slow() -> int:
        clock.now += 100.0
        return 1

    source = _policy("a = ctx.slow()", "b = ctx.count(ctx.episodes())", "return b")
    limits = RunLimits(wall_sec=10.0, deadline_check_every=10**9)
    err = _budget(
        source,
        limits=limits,
        clock=clock,
        host=host,
        hooks=Hooks(on_primitive_call=hook),
        extra={"slow": slow},
    )
    assert err.kind == "wall_sec"
    # the slow call ran; its late result was discarded and no further primitive started
    assert names == ["slow"]


def test_deadline_is_checked_after_a_primitive_returns() -> None:
    clock = FakeClock(tick=0.0)

    def slow() -> int:
        clock.now += 100.0
        return 7

    source = _policy("x = ctx.slow()", "y = [x]", "return y")
    err = _budget(
        source,
        limits=RunLimits(wall_sec=10.0, deadline_check_every=10**9),
        clock=clock,
        extra={"slow": slow},
    )
    assert err.kind == "wall_sec"


def test_deadline_before_the_first_primitive_means_zero_calls() -> None:
    clock = FakeClock(tick=100.0)
    names: list[str] = []
    err = _budget(
        _policy("return ctx.count(ctx.episodes())"),
        limits=RunLimits(wall_sec=1.0, deadline_check_every=10**9),
        clock=clock,
        hooks=Hooks(on_primitive_call=names.append),
    )
    assert err.kind == "wall_sec" and names == []


# ----------------------------------------------------------------------------- hooks (calls, STOP)
def test_the_call_hook_can_stop_the_run_after_n_calls() -> None:
    count = {"n": 0}

    def hook(name: str) -> None:
        count["n"] += 1
        if count["n"] > 50:
            raise BudgetExceeded("calls", "call budget exhausted")

    host = FakeHost()
    source = _policy("for i in range(100000):", "    n = ctx.count(ctx.episodes())", "return n")
    err = _budget(source, hooks=Hooks(on_primitive_call=hook), host=host)
    assert err.kind == "calls"
    assert count["n"] == 51  # overshoot: the hook that refused was the 51st; nothing ran after it


def test_a_stop_before_the_run_means_zero_primitive_calls() -> None:
    seen: list[str] = []

    def hook(name: str) -> None:
        seen.append(name)
        raise BudgetExceeded("stop_file", "STOP file present")

    err = _budget(
        _policy(
            "n = 0",
            "for i in range(40):",
            "    n = ctx.count(ctx.episodes(task_type='stack'))",
            "return n",
        ),
        hooks=Hooks(on_primitive_call=hook),
    )
    assert err.kind == "stop_file" and seen == ["episodes"]


def test_a_stop_during_primitive_k_lets_k_finish_and_never_starts_k_plus_one() -> None:
    state = {"calls": 0, "stop": False}
    order: list[str] = []

    def hook(name: str) -> None:
        if state["stop"]:
            raise BudgetExceeded("stop_file", "STOP file present")
        state["calls"] += 1
        order.append(f"start:{name}")

    def finish() -> int:
        state["stop"] = state["calls"] >= 10
        order.append("finish")
        return 1

    source = _policy("for i in range(40):", "    ctx.finish()", "return 1")
    err = _budget(source, hooks=Hooks(on_primitive_call=hook), extra={"finish": finish})
    assert err.kind == "stop_file"
    assert state["calls"] == 10 and order[-1] == "finish"


def test_errors_raised_by_hooks_propagate_unchanged() -> None:
    class Custom(Exception):
        pass

    def hook(name: str) -> None:
        raise Custom("x")

    with pytest.raises(Custom):
        run_source(_policy("return ctx.count(ctx.episodes())"), hooks=Hooks(on_primitive_call=hook))


# ----------------------------------------------------------------------------- defence in depth
@pytest.mark.parametrize(
    ("source", "codes"),
    [
        ("def policy(ctx, objective):\n    while True:\n        pass\n", {"ForbiddenSyntax"}),
        ("import os\n\ndef policy(ctx, objective):\n    return 1\n", {"ForbiddenSyntax"}),
        ("def policy(ctx, objective):\n    return 2 ** 100\n", {"ForbiddenOperator"}),
        ("def policy(ctx, objective):\n    return 1 << 100\n", {"ForbiddenOperator"}),
        ("def policy(ctx, objective):\n    return ().__class__\n", {"ForbiddenAttribute"}),
        ("def policy(ctx, objective):\n    return ctx.__dict__\n", {"ForbiddenAttribute"}),
        (
            "def policy(ctx, objective):\n    return __import__('os')\n",
            {"ForbiddenName", "UnboundName"},
        ),
        (
            "def policy(ctx, objective):\n    ctx = 1\n    return 1\n",
            {"ForbiddenName", "BadBinding"},
        ),
        (
            "def policy(ctx, objective):\n    f = ctx.search\n    return 1\n",
            {"AliasedCallee", "ForbiddenName"},
        ),
        ("def policy(ctx, objective):\n    return ctx\n", {"AliasedCallee", "ForbiddenName"}),
        (
            "def policy(ctx, objective):\n    g = len\n    return 1\n",
            {"AliasedCallee", "ForbiddenName", "UnboundName"},
        ),
        ("def policy(ctx, objective):\n    a = [1]\n    return a is a\n", {"ForbiddenOperator"}),
        (
            "def policy(ctx, objective):\n    x = 5\n    return f'{x:>99999999}'\n",
            {"ForbiddenFormat", "ForbiddenSyntax"},
        ),
        (
            "def policy(ctx, objective):\n    x = 5\n    return f'{x!r}'\n",
            {"ForbiddenFormat", "ForbiddenSyntax"},
        ),
        (
            "def policy(ctx, objective):\n    xs = [1]\n    xs[0] = 2\n    return xs\n",
            {"StoreIntoHandle", "ForbiddenSyntax"},
        ),
        (
            "def policy(ctx, objective):\n    t = ctx.episodes()\n    t.n = 1\n    return 1\n",
            {"StoreIntoHandle", "ForbiddenSyntax"},
        ),
        ("def policy(ctx, objective):\n    return sum(i for i in range(3))\n", {"ForbiddenSyntax"}),
        ("def policy(ctx, objective):\n    return '%s' % 'x'\n", {"ForbiddenOperator"}),
        ("def policy(ctx, objective):\n    return '{}'.format(1)\n", {"ForbiddenAttribute"}),
        (
            "def policy(ctx, objective):\n    if (y := 3):\n        pass\n    return 1\n",
            {"ForbiddenSyntax"},
        ),
        (
            "def policy(ctx, objective):\n    return open('x')\n",
            {"UnboundName", "ForbiddenName", "UnknownPrimitive"},
        ),
        (
            "def policy(ctx, objective):\n    return getattr(ctx, 'x')\n",
            {"UnboundName", "ForbiddenName", "UnknownPrimitive"},
        ),
        ("def policy(ctx, objective):\n    return b'x'\n", {"ForbiddenSyntax"}),
        (
            "def policy(ctx, objective):\n    return [1][0:1, 0]\n",
            {"ForbiddenSyntax", "TypeMismatch"},
        ),
        (
            "def policy(ctx, objective):\n    return type(1)\n",
            {"UnboundName", "UnknownPrimitive", "ForbiddenName"},
        ),
        (
            "def policy(ctx, objective):\n    for i in [1]:\n        pass\n    else:\n        pass\n    return 1\n",  # noqa: E501
            {"ForbiddenSyntax"},
        ),
        ("def policy(ctx, objective):\n    del ctx\n", {"ForbiddenSyntax"}),
        ("def policy(ctx, objective):\n    return lambda: 1\n", {"InvalidValue"}),
    ],
)
def test_an_unvalidated_tree_is_still_contained_by_the_interpreter(
    source: str, codes: set[str]
) -> None:
    with pytest.raises(PolicyRuntimeError) as info:
        make_interpreter().run(unchecked(source), None)
    assert info.value.code in codes, (info.value.code, info.value.message)


def test_a_primitive_name_cannot_be_rebound_even_in_an_unvalidated_tree() -> None:
    with pytest.raises(PolicyRuntimeError):
        run_unchecked("def policy(ctx, objective):\n    episodes = 1\n    return episodes\n")


def test_budget_exceeded_has_no_python_object_reprs_or_paths() -> None:
    err = _budget(_policy("x = 3", *["x = x * x"] * 26, "return x"))
    for text in (err.message, str(err)):
        assert "0x" not in text and "Traceback" not in text and "/Users" not in text
