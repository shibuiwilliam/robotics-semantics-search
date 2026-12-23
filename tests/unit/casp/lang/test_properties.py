"""Property tests: determinism, differential arithmetic against Python, unobservable identity."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from typing import Any, cast

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from robosearch.casp.lang import (
    BudgetExceeded,
    PolicyRuntimeError,
    canonical_value_bytes,
)
from tests.unit.casp.lang._fakes import run_source

pytestmark = pytest.mark.unit

SETTINGS = settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
    derandomize=True,
)


@dataclass(frozen=True)
class Expr:
    source: str
    value: int
    peak: int  # the largest |intermediate| of the evaluation


def _leaf() -> st.SearchStrategy[Expr]:
    return st.integers(min_value=-1000, max_value=1000).map(
        lambda n: Expr(f"({n})" if n < 0 else str(n), n, abs(n))
    )


def _combine(children: st.SearchStrategy[Expr]) -> st.SearchStrategy[Expr]:
    @st.composite
    def build(draw: st.DrawFn) -> Expr:
        a = draw(children)
        b = draw(children)
        op = draw(st.sampled_from(["+", "-", "*", "//", "%"]))
        if op in ("//", "%") and b.value == 0:
            b = Expr("1", 1, 1)
        if op == "+":
            value = a.value + b.value
        elif op == "-":
            value = a.value - b.value
        elif op == "*":
            value = a.value * b.value
        elif op == "//":
            value = a.value // b.value
        else:
            value = a.value % b.value
        return Expr(f"({a.source} {op} {b.source})", value, max(a.peak, b.peak, abs(value)))

    return build()


EXPRS = st.recursive(_leaf(), _combine, max_leaves=8)


@SETTINGS
@given(EXPRS)
def test_integer_arithmetic_matches_python_semantics(expr: Expr) -> None:
    source = f"def policy(ctx, objective):\n    return {expr.source}\n"
    if expr.peak > 2**63:
        with pytest.raises(BudgetExceeded):
            run_source(source)
    else:
        assert run_source(source) == expr.value


@SETTINGS
@given(EXPRS, st.lists(st.integers(-50, 50), min_size=0, max_size=12))
def test_two_runs_give_identical_digests(expr: Expr, xs: list[int]) -> None:
    source = (
        "def policy(ctx, objective):\n"
        f"    ys = sorted([x * 3 - 1 for x in objective])\n"
        f"    return [{expr.source}, ys, sum(ys), {{x % 5 for x in ys}}]\n"
    )
    first = canonical_value_bytes(run_source(source, xs))
    second = canonical_value_bytes(run_source(source, list(xs)))
    assert first == second


@SETTINGS
@given(st.lists(st.one_of(st.integers(-5, 5), st.text(max_size=3)), min_size=0, max_size=8))
def test_set_iteration_is_sorted_or_a_structured_error(items: list[int | str]) -> None:
    source = "def policy(ctx, objective):\n    out = []\n    for x in set(objective):\n        out.append(x)\n    return out\n"  # noqa: E501
    kinds = {type(i) for i in items}
    if len(kinds) > 1:
        with pytest.raises(PolicyRuntimeError) as info:
            run_source(source, items)
        assert info.value.code == "Unorderable"
    else:
        assert run_source(source, items) == sorted(set(items))  # type: ignore[type-var]


@SETTINGS
@given(st.lists(st.tuples(st.text(alphabet="abc", max_size=2), st.integers(0, 3)), max_size=10))
def test_dict_iteration_is_insertion_ordered(pairs: list[tuple[str, int]]) -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    d = {k: v for k, v in objective}\n"
        "    return [list(d.keys()), list(d.values()), list(d.items()), [k for k in d]]\n"
    )
    expected: dict[str, int] = {}
    for k, v in pairs:
        expected[k] = v
    got = run_source(source, [list(p) for p in pairs])
    assert got == [list(expected), list(expected.values()), list(expected.items()), list(expected)]


def test_set_iteration_does_not_depend_on_the_hash_seed() -> None:
    code = textwrap.dedent(
        """
        import hashlib
        from robosearch.casp.lang import canonical_value_bytes
        from tests.unit.casp.lang._fakes import run_source
        src = (
            "def policy(ctx, objective):\\n"
            "    a = {'pear', 'apple', 'fig', 'kiwi', 'plum', 'lime'}\\n"
            "    b = {(i, str(i)) for i in range(20)}\\n"
            "    out = []\\n"
            "    for x in a:\\n"
            "        out.append(x)\\n"
            "    for y in b:\\n"
            "        out.append(y)\\n"
            "    return [out, sorted(a), list(a), list(b)]\\n"
        )
        print(hashlib.sha256(canonical_value_bytes(run_source(src))).hexdigest())
        """
    )
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
    digests: set[str] = set()
    for seed in ("1", "2", "31337"):
        env = {
            **os.environ,
            "PYTHONHASHSEED": seed,
            "PYTHONPATH": os.pathsep.join([root, os.path.join(root, "src")]),
        }
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-600:]
        digests.add(done.stdout.strip())
    assert len(digests) == 1


# ------------------------------------------------------------ -- identity and addresses
def test_a_policy_cannot_observe_identity_or_addresses() -> None:
    """No id/hash/repr of an object: the names are unknown and ``is`` is restricted."""
    from robosearch.casp.lang import PolicyValidationError

    for expr in (
        "id([])",
        "hash('a')",
        "repr(object())",
        "type([])",
        "object()",
        "vars()",
        "dir()",
        "callable(len)",
    ):
        with pytest.raises(PolicyValidationError) as info:
            run_source(f"def policy(ctx, objective):\n    return {expr}\n")
        assert info.value.errors[0].code == "UnknownPrimitive", expr
    with pytest.raises(PolicyValidationError):
        run_source("def policy(ctx, objective):\n    a = []\n    b = []\n    return a is b\n")


def test_str_of_values_never_contains_an_address() -> None:
    source = (
        "def policy(ctx, objective):\n"
        "    xs = [1, 2.5, 'a', None, True, (1, 2), {'k': [1]}]\n"
        "    return [str(x) for x in xs] + [str(xs), f'{xs}', f'{ctx.count(ctx.episodes())}']\n"
    )
    out = run_source(source)
    assert isinstance(out, list)
    texts: list[Any] = cast("list[Any]", out)
    for item in texts:
        assert isinstance(item, str) and "0x" not in item and " at " not in item


def test_handles_have_no_repr_in_any_policy_visible_path() -> None:
    for body in (
        "return str(ctx.episodes())",
        "return f'{ctx.episodes()}'",
        "return str([ctx.episodes()])",
        "return ','.join([ctx.episodes()])",
    ):
        with pytest.raises(PolicyRuntimeError):
            run_source("def policy(ctx, objective):\n    " + body + "\n")
