"""PolicyPy interpreter (P8-L2): reference policies on a fake host, language semantics, handles."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from robosearch.casp.lang import (
    Hooks,
    PolicyRuntimeError,
    PrimitiveFailure,
    RunLimits,
    canonical_value_bytes,
)
from tests.unit.casp.lang._fakes import (
    CORPUS,
    FakeHost,
    FakeRow,
    FakeSet,
    compile_policy,
    make_interpreter,
    ret,
    run_source,
)
from tests.unit.casp.lang._policies import REFERENCE_POLICIES

pytestmark = pytest.mark.unit

H = FakeHost()


def _by(rows: list[FakeRow], *keys: str) -> dict[tuple[object, ...], list[FakeRow]]:
    out: dict[tuple[object, ...], list[FakeRow]] = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(str(v) for v in kv[0])))


def _result(
    items: list[object] | None = None,
    table: list[dict[str, object]] | None = None,
    unresolved: list[object] | None = None,
    stop: str = "objective_satisfied",
) -> dict[str, object]:
    return {"items": items or [], "table": table, "unresolved": unresolved or [], "stop": stop}


# ----------------------------------------------------------------------------- expected values
def _expected() -> dict[str, tuple[object, object]]:
    """(objective, expected result) per reference policy, computed in plain Python."""
    franka = [r for r in CORPUS if r["robot_model"] == "franka_panda"]
    cells = [
        (k[0], k[1], len(v), sum(1 for r in v if r["task_success"]) / len(v))
        for k, v in _by(franka, "task_type", "target_object").items()
    ]
    cells = [c for c in cells if c[2] >= 2]
    worst = min(cells, key=lambda c: (c[3], str(c)))
    t2 = _result(
        table=[
            {
                "task_type": worst[0],
                "target_object": worst[1],
                "n": worst[2],
                "success_rate": worst[3],
            }
        ]
    )

    stack = [r for r in CORPUS if r["task_type"] == "stack"]
    t3_rows = [
        {
            "robot_model": k[0],
            "target_object": k[1],
            "n": len(v),
            "success_rate": sum(1 for r in v if r["task_success"]) / len(v),
            "slips": sum(1 for r in v if r["failure_mode"] == "slip"),
        }
        for k, v in _by(stack, "robot_model", "target_object").items()
    ]
    t3 = _result(table=t3_rows)

    pairs: list[object] = []
    for ep in [r for r in CORPUS if r["task_type"] == "pick_and_place" and not r["task_success"]]:
        for tw in CORPUS:
            if (
                tw["family_id"] == ep["family_id"]
                and tw["episode_id"] != ep["episode_id"]
                and tw["task_success"]
                and tw["surface_friction"] > ep["surface_friction"]  # type: ignore[operator]
            ):
                pairs.append(f"{ep['episode_id']}>{tw['episode_id']}")
    t4 = _result(items=sorted(pairs, key=str))

    sel = H.quota_select(
        H.episodes(outcome="success"), by=["target_object"], per_group=3, max_per_family=1, seed=7
    )
    report = H.coverage(sel, by=["target_object"], targets={"*": 3})
    if report["missing"]:
        extra = H.quota_select(
            H.episodes(outcome="success", robot_model="ur5e"),
            by=["target_object"],
            per_group=3,
            max_per_family=1,
            seed=7,
        )
        sel = H.union(sel, extra)
    t5 = _result(items=[str(e["episode_id"]) for e in sel], unresolved=report["missing"])  # type: ignore[arg-type]

    kept: list[str] = []
    for seg in H.search(event=["SLIP", "OBJECT_DROP"], top_k=100):
        for tw in CORPUS:
            if (
                tw["family_id"] == seg["family_id"]
                and tw["episode_id"] != seg["episode_id"]
                and tw["task_success"]
            ):
                kept.append(str(seg["episode_id"]))
    t6 = _result(items=list[object](sorted(set(kept))))

    sparse = [
        {
            "task_type": k[0],
            "target_object": k[1],
            "failures": sum(1 for r in v if r["task_success"] is False),
        }
        for k, v in _by(list(CORPUS), "task_type", "target_object").items()
    ]
    t7 = _result(table=[c for c in sparse if c["failures"] < 1])  # type: ignore[operator]

    ur = [r for r in CORPUS if r["robot_model"] == "ur5e"]
    n_ur = len(ur)
    fails_ur = sum(1 for r in ur if not r["task_success"])
    helper = _result(items=[round(fails_ur / n_ur, 3), n_ur, round(1 / 3, 2)])

    stack_rows = sorted(
        [(str(r["episode_id"]), r["surface_friction"]) for r in stack],
        key=lambda t: (t[1], t[0]),  # type: ignore[arg-type,return-value]
        reverse=True,
    )[:3]
    lam = _result(items=[f"{i}:{eid}" for i, (eid, _) in enumerate(stack_rows)])

    failing = [r for r in CORPUS if not r["task_success"]]
    loop = _result(
        items=[str(r["episode_id"]).upper() for r in failing[:4]], unresolved=["stopped after 4"]
    )

    modes = sorted({str(r["failure_mode"]) for r in failing})
    counts = {m: len([r for r in failing if r["failure_mode"] == m]) for m in modes}
    best_mode = max(counts, key=lambda m: counts[m])
    sets = _result(items=[best_mode, counts[best_mode], len(counts)])

    def rate(rows: list[FakeRow]) -> float:
        return len([r for r in rows if r["task_success"]]) / len(rows)

    a = rate(franka)
    b = rate(ur)
    closure = _result(items=[round(a, 4), round(b, 4), a > b])

    n_f = len(failing)
    cond = _result(
        items=[
            "many" if n_f > 5 else "few",
            ",".join(str(r["episode_id"]) for r in failing[:3]),
            f"{n_f} rows",
            (n_f * 2 + 1) // 3,
            n_f % 5,
            -n_f,
        ]
    )
    return {
        "t2_extreme_cell": (None, t2),
        "t3_wide_table": (None, t3),
        "t4_twin_pairs": (None, t4),
        "t5_quota_with_repair": (None, t5),
        "t6_multi_hop": (None, t6),
        "t7_sparse_cells": (None, t7),
        "helper_with_defaults": ({"robot_model": "ur5e"}, helper),
        "lambda_sort_slice_enumerate": (None, lam),
        "loop_break_continue": (None, loop),
        "set_dict_comprehensions": (None, sets),
        "nested_function_closure": (None, closure),
        "conditional_arithmetic_strings": (None, cond),
    }


EXPECTED = _expected()


def test_every_reference_policy_has_an_expectation() -> None:
    assert set(EXPECTED) == set(REFERENCE_POLICIES)


@pytest.mark.parametrize("name", sorted(REFERENCE_POLICIES))
def test_reference_policies_run_on_the_fake_host(name: str) -> None:
    objective, expected = EXPECTED[name]
    got = run_source(REFERENCE_POLICIES[name], objective)
    assert got == expected


def test_reference_t4_and_t6_are_not_trivially_empty() -> None:
    assert EXPECTED["t4_twin_pairs"][1]["items"]  # type: ignore[index]
    assert EXPECTED["t6_multi_hop"][1]["items"]  # type: ignore[index]
    assert EXPECTED["t7_sparse_cells"][1]["table"]  # type: ignore[index]


def test_two_runs_give_identical_result_digests() -> None:
    for name, source in REFERENCE_POLICIES.items():
        objective = EXPECTED[name][0]
        a = canonical_value_bytes(run_source(source, objective))
        b = canonical_value_bytes(run_source(source, objective))
        assert a == b, name


def test_run_statistics_are_reported() -> None:
    interp = make_interpreter()
    interp.run(compile_policy(REFERENCE_POLICIES["t7_sparse_cells"]), None)
    stats = interp.last_stats
    assert stats is not None and stats.steps > 20 and stats.primitive_calls >= 6


def test_the_interpreter_can_be_reused_and_runs_do_not_leak_state() -> None:
    interp = make_interpreter()
    module = compile_policy(
        "def policy(ctx, objective):\n    xs = [objective]\n    xs.append(1)\n    return xs\n"
    )
    assert interp.run(module, 5) == [5, 1]
    assert interp.run(module, 6) == [6, 1]


# ----------------------------------------------------------------------------- language semantics
VALUES: list[tuple[str, object]] = [
    ("1 + 2 * 3", 7),
    ("7 // 2", 3),
    ("-7 // 2", -4),
    ("7 % 3", 1),
    ("-7 % 3", 2),
    ("7 / 2", 3.5),
    ("2 * 3.5", 7.0),
    ("True + True", 2),
    ("10 - 3 - 2", 5),
    ("7.5 // 2", 3.0),
    ("-(-9223372036854775808)", 9223372036854775808),
    ("'ab' + 'cd'", "abcd"),
    ("[1] + [2]", [1, 2]),
    ("(1,) + (2,)", (1, 2)),
    ("'a,b'.split(',')", ["a", "b"]),
    ("'a b  c'.split()", ["a", "b", "c"]),
    ("' x '.strip()", "x"),
    ("'xxhixx'.strip('x')", "hi"),
    ("'Ab'.lower()", "ab"),
    ("'Ab'.upper()", "AB"),
    ("'abc'.startswith('a')", True),
    ("'abc'.endswith('b')", False),
    ("','.join(['a', 'b', 'c'])", "a,b,c"),
    ("[1, 2, 3][1:]", [2, 3]),
    ("[1, 2, 3][::-1]", [3, 2, 1]),
    ("[1, 2, 3][-1]", 3),
    ("'abc'[1]", "b"),
    ("'abcdef'[1:4]", "bcd"),
    ("(1, 2, 3)[1:]", (2, 3)),
    ("len([1, 2])", 2),
    ("len({'a': 1})", 1),
    ("len('abc')", 3),
    ("sorted([3, 1, 2])", [1, 2, 3]),
    ("sorted([3, 1, 2], reverse=True)", [3, 2, 1]),
    ("sorted(['bb', 'a', 'ccc'], key=lambda s: -len(s))", ["ccc", "bb", "a"]),
    ("sorted({3, 1, 2})", [1, 2, 3]),
    ("min([3, 1, 2])", 1),
    ("max(3, 5, 4)", 5),
    ("max([], default=0)", 0),
    ("max(['a', 'bb'], key=lambda s: len(s))", "bb"),
    ("sum([1, 2, 3])", 6),
    ("sum([1.5, 2])", 3.5),
    ("sum([1, 2], 10)", 13),
    ("any([0, 1])", True),
    ("any([])", False),
    ("all([])", True),
    ("all([1, 0])", False),
    ("list(range(3))", [0, 1, 2]),
    ("list(range(2, 8, 3))", [2, 5]),
    ("list(range(5, 0, -2))", [5, 3, 1]),
    ("list(enumerate(['a', 'b'], start=1))", [(1, "a"), (2, "b")]),
    ("list(zip([1, 2], [3, 4, 5]))", [(1, 3), (2, 4)]),
    ("list(reversed([1, 2, 3]))", [3, 2, 1]),
    ("abs(-3)", 3),
    ("abs(-2.5)", 2.5),
    ("round(2.5)", 2),
    ("round(3.5)", 4),
    ("round(2.567, 2)", 2.57),
    ("round(7, -1)", 10),
    ("int('12')", 12),
    ("int(3.9)", 3),
    ("int(-3.9)", -3),
    ("int(True)", 1),
    ("float('1.5')", 1.5),
    ("float(2)", 2.0),
    ("str(12)", "12"),
    ("str(1.5)", "1.5"),
    ("str(None)", "None"),
    ("str(True)", "True"),
    ("str([1, 'a', None])", "[1, 'a', None]"),
    ("str((1,))", "(1,)"),
    ("str({'a': 1})", "{'a': 1}"),
    ("bool([])", False),
    ("bool('x')", True),
    ("tuple([1, 2])", (1, 2)),
    ("set([2, 1, 2])", {1, 2}),
    ("dict([('a', 1)])", {"a": 1}),
    ("dict({'a': 1})", {"a": 1}),
    ("{'a': 1}.get('b', 5)", 5),
    ("{'a': 1}.get('a')", 1),
    ("{'a': 1}.get('b')", None),
    ("list({'a': 1, 'b': 2}.keys())", ["a", "b"]),
    ("list({'a': 1, 'b': 2}.values())", [1, 2]),
    ("list({'a': 1, 'b': 2}.items())", [("a", 1), ("b", 2)]),
    ("[1, 2].index(2)", 1),
    ("[1, 1, 2].count(1)", 2),
    ("(1, 2, 2).count(2)", 2),
    ("(5, 6).index(6)", 1),
    ("{1, 2}.union({3})", {1, 2, 3}),
    ("{1, 2}.intersection({2, 3})", {2}),
    ("{1, 2}.difference({2})", {1}),
    ("{1, 2} - {2}", {1}),
    ("1 < 2 < 3", True),
    ("1 < 2 > 3", False),
    ("'a' < 'b'", True),
    ("[1, 2] < [1, 3]", True),
    ("(1, 2) == (1, 2)", True),
    ("1 == 1.0", True),
    ("None is None", True),
    ("2 is not None", True),
    ("'a' in 'abc'", True),
    ("2 in [1, 2]", True),
    ("2 not in [1, 2]", False),
    ("'k' in {'k': 1}", True),
    ("3 in {1, 2}", False),
    ("0 or 'x'", "x"),
    ("1 and 2", 2),
    ("0 and 2", 0),
    ("not []", True),
    ("1 if 0 else 2", 2),
    ("[x * 2 for x in range(4) if x % 2 == 0]", [0, 4]),
    ("[(i, j) for i in range(2) for j in range(2)]", [(0, 0), (0, 1), (1, 0), (1, 1)]),
    ("{x % 3 for x in range(9)}", {0, 1, 2}),
    ("{x: x * x for x in range(3)}", {0: 0, 1: 1, 2: 4}),
    ("[a + b for a, b in [(1, 2), (3, 4)]]", [3, 7]),
    ("f'{1 + 1}-{\"a\"}-{None}'", "2-a-None"),
    ("f'{1.5}'", "1.5"),
    ("[1, 2, 3][1:2]", [2]),
    ("[[1, 2], [3]][0][1]", 2),
    ("{'a': {'b': 7}}['a']['b']", 7),
    ("{(1, 2): 'x'}[1, 2]", "x"),
    ("[0] and 1", 1),
]


@pytest.mark.parametrize(("expr", "expected"), VALUES, ids=[v[0] for v in VALUES])
def test_expression_semantics_match_python(expr: str, expected: object) -> None:
    got = run_source(ret(expr))
    assert got == expected
    assert type(got) is type(expected)


def test_loops_break_continue_and_augmented_assignment() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    total = 0\n"
        "    for i in range(10):\n"
        "        if i % 2 == 0:\n"
        "            continue\n"
        "        if i > 7:\n"
        "            break\n"
        "        total += i\n"
        "    return total\n"
    )
    assert run_source(source) == 1 + 3 + 5 + 7


def test_nested_functions_closures_defaults_and_keyword_calls() -> None:
    source = (
        "def add(a, b=10):\n"
        "    return a + b\n\n"
        "def policy(ctx, objective):\n"
        "    base = 100\n"
        "    def bump(x, step=1):\n"
        "        return x + step + base\n"
        "    return [add(1), add(1, 2), add(b=5, a=1), bump(1), bump(1, step=5)]\n"
    )
    assert run_source(source) == [11, 3, 6, 102, 106]


def test_helper_defined_after_use_and_nested_def_scoping() -> None:
    source = "def policy(ctx, objective):\n    return later(3)\n\ndef later(n):\n    return n * 2\n"
    assert run_source(source) == 6


def test_aliasing_of_policy_local_lists_is_python_like() -> None:
    source = "def policy(ctx, objective):\n    a = [1, 2]\n    b = a\n    b.append(3)\n    return len(a)\n"  # noqa: E501
    assert run_source(source) == 3


def test_storing_a_container_into_a_container_copies_it() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    inner = [1]\n"
        "    outer = [inner]\n"
        "    inner.append(2)\n"
        "    outer.append(inner)\n"
        "    inner.append(3)\n"
        "    return outer\n"
    )
    assert run_source(source) == [[1], [1, 2]]


def test_tuple_unpacking_and_swaps() -> None:
    source = "def policy(ctx, objective):\n    a, b = 1, 2\n    a, b = b, a\n    (c, d), e = (3, 4), 5\n    return [a, b, c, d, e]\n"  # noqa: E501
    assert run_source(source) == [2, 1, 3, 4, 5]


def test_iterating_a_set_is_sorted_and_a_dict_is_insertion_ordered() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    out = []\n"
        "    for x in {5, 3, 9, 1}:\n"
        "        out.append(x)\n"
        "    for k in {'b': 1, 'a': 2}:\n"
        "        out.append(k)\n"
        "    return out\n"
    )
    assert run_source(source) == [1, 3, 5, 9, "b", "a"]


def test_objective_is_available_and_copied() -> None:
    objective = {"k": [1, 2]}
    source = "def policy(ctx, objective):\n    objective['k'].append(3)\n    return objective\n"
    assert run_source(source, objective) == {"k": [1, 2, 3]}
    assert objective == {"k": [1, 2]}


# ----------------------------------------------------------------------------- runtime errors
ERRORS: list[tuple[str, str, int]] = [
    ("x = 1 / 0", "DivisionByZero", 2),
    ("x = 5 // 0", "DivisionByZero", 2),
    ("x = 5 % 0", "DivisionByZero", 2),
    ("x = [1][5]", "IndexOutOfRange", 2),
    ("x = 'abc'[9]", "IndexOutOfRange", 2),
    ("x = {'a': 1}['b']", "KeyMissing", 2),
    ("x = 1 + 'a'", "TypeMismatch", 2),
    ("x = 'a' < 1", "TypeMismatch", 2),
    ("x = [1] < 'a'", "TypeMismatch", 2),
    ("x = len(5)", "TypeMismatch", 2),
    ("x = -'a'", "TypeMismatch", 2),
    ("x = 'a' - 'b'", "TypeMismatch", 2),
    ("x = int('abc')", "InvalidValue", 2),
    ("x = [1, 2].index(5)", "InvalidValue", 2),
    ("a, b = [1]", "InvalidValue", 2),
    ("a, b = 5", "TypeMismatch", 2),
    ("x = {[1]: 2}", "InvalidValue", 2),
    ("x = {1, [2]}", "InvalidValue", 2),
    ("x = max([])", "InvalidValue", 2),
    ("x = sum(['a'])", "TypeMismatch", 2),
    ("x = range(1.5)", "TypeMismatch", 2),
    ("x = range(0, 5, 0)", "InvalidValue", 2),
    ("x = [1, 2][::0]", "InvalidValue", 2),
    ("x = 'abc'.upper(1)", "ArityMismatch", 2),
    ("x = [1].append()", "ArityMismatch", 2),
    ("x = 1\n    if x > 5:\n        y = 2\n    z = y", "UnboundName", 5),
    ("x = 1\n    y = 'a'.real", "ForbiddenAttribute", 3),
    ("s = 'a'\n    u = 'b'\n    t = s * u", "TypeMismatch", 4),
    ("x = {1, 'a'}\n    for i in x:\n        pass", "Unorderable", 3),
    ("x = sorted([1, 'a'])", "TypeMismatch", 2),
    ("x = str(ctx.episodes())", "InvalidValue", 2),
    ("x = [ctx.episodes()]\n    y = str(x)", "InvalidValue", 3),
    ("x = 'a'\n    y = x % 2", "ForbiddenOperator", 3),
    ("x = 1\n    for i in x:\n        pass", "TypeMismatch", 3),
    ("x = 1\n    y = x[0]", "TypeMismatch", 3),
    ("x = 1\n    y = 2 in x", "TypeMismatch", 3),
]


@pytest.mark.parametrize(
    ("body", "code", "line"), ERRORS, ids=[e[0].splitlines()[0] for e in ERRORS]
)
def test_runtime_errors_are_structured(body: str, code: str, line: int) -> None:
    source = "def policy(ctx, objective):\n    " + body + "\n    return 1\n"
    with pytest.raises(PolicyRuntimeError) as info:
        run_source(source)
    err = info.value
    assert err.code == code, (err.code, err.message)
    assert err.line == line
    for leak in ("0x", "Traceback", "robosearch", "/Users", "object at"):
        assert leak not in err.message, err.message


def test_arity_and_keyword_errors_on_helpers() -> None:
    base = "def f(a, b=2):\n    return a\n\ndef policy(ctx, objective):\n    return "
    for call in ("f()", "f(1, 2, 3)", "f(1, c=3)", "f(1, a=2)"):
        with pytest.raises(PolicyRuntimeError) as info:
            run_source(base + call + "\n")
        assert info.value.code == "ArityMismatch", call


def test_attribute_allow_list_is_per_type_and_per_name() -> None:
    row_ok = "def policy(ctx, objective):\n    return ctx.facts(ctx.take(ctx.episodes(), 1)).episode_id\n"  # noqa: E501
    assert run_source(row_ok) == "ep00"
    for src in (
        "return ctx.facts(ctx.take(ctx.episodes(), 1)).secret",
        "return ctx.episodes().rows",
        "return ctx.episodes().exhaustive",
        "return ctx.episodes().count",
    ):
        with pytest.raises(PolicyRuntimeError) as info:
            run_source("def policy(ctx, objective):\n    " + src + "\n")
        assert info.value.code == "ForbiddenAttribute", src


def test_a_method_call_on_a_handle_is_refused() -> None:
    with pytest.raises(PolicyRuntimeError) as info:
        run_source("def policy(ctx, objective):\n    return ctx.episodes().get('x')\n")
    assert info.value.code in {"ForbiddenAttribute", "ForbiddenCall"}


def test_handles_support_iteration_len_subscript_and_dict_copy() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    eps = ctx.episodes(task_type='stack')\n"
        "    first = ctx.take(eps, 1)\n"
        "    row = ctx.facts(first)\n"
        "    d = dict(row)\n"
        "    return [len(eps), [r.episode_id for r in first], row['robot_model'], d['task_type'], len(d)]\n"  # noqa: E501
    )
    got = run_source(source)
    stack = [r for r in CORPUS if r["task_type"] == "stack"]
    assert got == [len(stack), [stack[0]["episode_id"]], stack[0]["robot_model"], "stack", 8]


def test_returning_a_handle_is_allowed_and_returning_internals_is_not() -> None:
    assert isinstance(
        run_source("def policy(ctx, objective):\n    return ctx.episodes()\n"), FakeSet
    )
    for src in (
        "def policy(ctx, objective):\n    f = lambda x: x\n    return f\n",
        "def policy(ctx, objective):\n    return [lambda x: x]\n",
        "def policy(ctx, objective):\n    return range(3)\n",
    ):
        with pytest.raises(PolicyRuntimeError) as info:
            run_source(src)
        assert info.value.code == "InvalidValue", src


# ----------------------------------------------------------------------------- primitives
def test_primitive_failure_becomes_a_runtime_error_with_its_code_and_scrubbed_message() -> None:
    def bad(**kw: object) -> object:
        raise PrimitiveFailure(
            code="PrimitiveError",
            message="task_type /Users/someone/project/data/lake is not in the vocabulary",
            hint="use one of the listed values",
        )

    source = 'def policy(ctx, objective):\n    return ctx.bad(task_type="x")\n'
    with pytest.raises(PolicyRuntimeError) as info:
        run_source(source, extra={"bad": bad})
    err = info.value
    assert err.code == "PrimitiveError" and err.line == 2
    assert "/Users/" not in err.message and err.hint == "use one of the listed values"


def test_unexpected_primitive_exception_does_not_leak_its_message() -> None:
    def boom() -> object:
        raise RuntimeError("secret sk-abcdefghijklmnopqrstuvwxyz at /Users/x/y 0xdeadbeef")

    with pytest.raises(PolicyRuntimeError) as info:
        run_source("def policy(ctx, objective):\n    return ctx.boom()\n", extra={"boom": boom})
    assert info.value.code == "PrimitiveFailed"
    assert "secret" not in info.value.message and "/Users" not in info.value.message
    assert "RuntimeError" in info.value.message


def _returning(value: object) -> Callable[[], object]:
    def primitive() -> object:
        return value

    return primitive


def _ignoring(x: object) -> int:
    return 1


def test_primitive_returning_an_unregistered_type_is_refused() -> None:
    class Leak:
        pass

    for value in (Leak(), object(), lambda: 1, 10**30, float("inf"), {"k": Leak()}):
        with pytest.raises(PolicyRuntimeError) as info:
            run_source(
                "def policy(ctx, objective):\n    return ctx.leak()\n",
                extra={"leak": _returning(value)},
            )
        assert info.value.code == "InvalidValue", value


def test_primitive_results_are_copied_on_read() -> None:
    shared: list[object] = [1, [2, 3]]

    def blob() -> list[object]:
        return shared

    source = (
        "def policy(ctx, objective):\n"
        "    a = ctx.blob()\n"
        "    a.append(99)\n"
        "    a[1].append(98)\n"
        "    b = ctx.blob()\n"
        "    return [a, b]\n"
    )
    got = run_source(source, extra={"blob": blob})
    assert got == [[1, [2, 3, 98], 99], [1, [2, 3]]]
    assert shared == [1, [2, 3]]


def test_arguments_are_copied_before_a_primitive_sees_them() -> None:
    seen: list[list[int]] = []

    def keep(xs: list[int]) -> int:
        seen.append(xs)
        xs.append(7)
        return len(xs)

    source = "def policy(ctx, objective):\n    xs = [1]\n    n = ctx.keep(xs)\n    return [n, xs]\n"
    assert run_source(source, extra={"keep": keep}) == [2, [1]]
    assert seen == [[1, 7]]


def test_closures_and_ranges_cannot_be_passed_to_primitives() -> None:
    for expr in ("lambda x: x", "range(3)"):
        with pytest.raises(PolicyRuntimeError) as info:
            run_source(
                f"def policy(ctx, objective):\n    return ctx.keep({expr})\n",
                extra={"keep": _ignoring},
            )
        assert info.value.code == "InvalidValue", expr


def test_unknown_primitive_at_run_time_is_refused() -> None:
    from robosearch.casp.lang import Interpreter

    module = compile_policy("def policy(ctx, objective):\n    return ctx.search()\n")
    interp = Interpreter({}, {}, RunLimits(), lambda: 0.0)
    with pytest.raises(PolicyRuntimeError) as info:
        interp.run(module, None)
    assert info.value.code == "UnknownPrimitive"


def test_primitive_arguments_are_evaluated_before_the_hook_and_the_call() -> None:
    log: list[str] = []
    hooks = Hooks(on_primitive_call=lambda name: log.append(name))
    host = FakeHost()
    run_source(
        "def policy(ctx, objective):\n    return ctx.count(ctx.episodes(task_type='stack'))\n",
        host=host,
        hooks=hooks,
    )
    assert log == ["episodes", "count"]


def test_custom_attribute_reader_hook_is_used() -> None:
    class Opaque:
        pass

    seen: list[tuple[type, str]] = []

    def reader(obj: object, name: str) -> object:
        seen.append((type(obj), name))
        return 41 + 1

    from robosearch.casp.lang import Interpreter

    interp = Interpreter(
        {"make": lambda: Opaque()},
        {Opaque: frozenset({"width"})},
        RunLimits(),
        lambda: 0.0,
        Hooks(read_attribute=reader),
    )
    from robosearch.casp.lang import ValidatorLimits, validate

    module = validate(
        "def policy(ctx, objective):\n    return ctx.make().width\n",
        primitive_names=frozenset({"make"}),
        limits=ValidatorLimits(),
    )
    assert interp.run(module, None) == 42
    assert seen == [(Opaque, "width")]


def test_helper_functions_use_the_global_ctx_but_cannot_take_it_as_a_parameter() -> None:
    source = (
        "def count_stack():\n"
        "    return ctx.count(ctx.episodes(task_type='stack'))\n\n"
        "def policy(ctx, objective):\n"
        "    return [count_stack(), ctx.count(ctx.episodes())]\n"
    )
    assert run_source(source) == [12, 24]


class _Dynamic:
    """A handle whose every non-underscore attribute may be read (like a row of an SDK)."""


def _dynamic_interpreter(reader: Callable[[object, str], object]) -> object:
    from robosearch.casp.lang import Interpreter

    return Interpreter(
        {"make": lambda: _Dynamic()},
        {_Dynamic: frozenset()},
        RunLimits(),
        lambda: 0.0,
        attribute_reader=reader,
    )


def _run_dynamic(
    source: str, reader: Callable[[object, str], object], *, checked: bool = True
) -> object:
    from robosearch.casp.lang import Interpreter, ValidatorLimits, validate
    from tests.unit.casp.lang._fakes import unchecked

    interp = _dynamic_interpreter(reader)
    assert isinstance(interp, Interpreter)
    if checked:
        module = validate(source, primitive_names=frozenset({"make"}), limits=ValidatorLimits())
    else:
        module = unchecked(source)
    return interp.run(module, None)


def test_attribute_reader_is_the_only_way_and_ignores_the_frozenset() -> None:
    seen: list[str] = []

    def reader(obj: object, name: str) -> object:
        seen.append(name)
        return len(name)

    src = "def policy(ctx, objective):\n    h = ctx.make()\n    return [h.alpha, h.any_field_at_all]\n"  # noqa: E501
    assert _run_dynamic(src, reader) == [5, 16]
    assert seen == ["alpha", "any_field_at_all"]


def test_names_with_an_underscore_never_reach_the_attribute_reader() -> None:
    seen: list[str] = []

    def reader(obj: object, name: str) -> object:
        seen.append(name)
        return 1

    for body in (
        "return ctx.make()._secret",
        "return ctx.make().__class__",
        "return ctx.make().__dict__",
    ):
        src = f"def policy(ctx, objective):\n    {body}\n"
        with pytest.raises(PolicyRuntimeError) as info:
            _run_dynamic(src, reader, checked=False)
        assert info.value.code == "ForbiddenAttribute"
    assert seen == []


def test_the_attribute_reader_may_refuse_with_a_structured_error() -> None:
    def reader(obj: object, name: str) -> object:
        raise PrimitiveFailure(code="ForbiddenAttribute", message="no such field /Users/x/y")

    src = "def policy(ctx, objective):\n    return ctx.make().nothing\n"
    with pytest.raises(PolicyRuntimeError) as info:
        _run_dynamic(src, reader)
    assert info.value.code == "ForbiddenAttribute" and "/Users/" not in info.value.message


def test_values_of_unregistered_types_have_no_attributes_even_with_a_reader() -> None:
    src = "def policy(ctx, objective):\n    return [1].real\n"
    with pytest.raises(PolicyRuntimeError) as info:
        _run_dynamic(src, lambda obj, name: 1)
    assert info.value.code == "ForbiddenAttribute"
