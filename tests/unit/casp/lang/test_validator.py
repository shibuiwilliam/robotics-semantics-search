"""PolicyPy validator (P8-L1): accepted references, a forbidden corpus, limits, structure."""

from __future__ import annotations

import ast
import hashlib

import pytest

import robosearch.casp.lang.validator as validator_module
from robosearch.casp.lang import (
    PolicyValidationError,
    ValidatedModule,
    ValidatorLimits,
    validate,
)
from tests.unit.casp.lang._fakes import (
    PRIMITIVE_NAMES,
    compile_policy,
    deep_sum_tree,
    future_node_tree,
)
from tests.unit.casp.lang._policies import FORBIDDEN, REFERENCE_POLICIES

pytestmark = pytest.mark.unit


def _refusal(source: str, **kw: object) -> PolicyValidationError:
    with pytest.raises(PolicyValidationError) as info:
        validate(
            source,
            primitive_names=PRIMITIVE_NAMES,
            limits=ValidatorLimits(**kw),  # type: ignore[arg-type]
        )
    return info.value


# --------------------------------------------------------------------------- acceptance
def test_there_are_twelve_reference_policies() -> None:
    assert len(REFERENCE_POLICIES) == 12


@pytest.mark.parametrize("name", sorted(REFERENCE_POLICIES))
def test_reference_policies_are_accepted(name: str) -> None:
    source = REFERENCE_POLICIES[name]
    module = compile_policy(source)
    assert isinstance(module, ValidatedModule)
    assert module.source_sha256 == hashlib.sha256(source.encode("utf-8")).hexdigest()
    assert module.source_bytes == len(source.encode("utf-8"))
    assert module.node_count > 10
    assert "policy" in [f.name for f in module.functions]
    assert isinstance(module.tree, ast.Module)


def test_function_table_lists_helpers_nested_functions_and_calls() -> None:
    module = compile_policy(REFERENCE_POLICIES["helper_with_defaults"])
    table = {f.name: f for f in module.functions}
    assert set(table) == {"share", "policy"}
    assert table["share"].params == ("part", "whole", "digits")
    assert table["policy"].params == ("ctx", "objective")
    assert "share" in table["policy"].calls
    nested = compile_policy(REFERENCE_POLICIES["nested_function_closure"])
    assert {f.name for f in nested.functions} == {"rate_of", "policy"}
    assert {f.name: f.nested for f in nested.functions} == {"rate_of": True, "policy": False}


@pytest.mark.parametrize(
    "body",
    [
        "x = None\n    y = x is None\n    z = x is not None\n    return ctx.result(items=[y, z])",
        "x = True\n    y = 1 if x is True else 2\n    return ctx.result(items=[y])",
        "a = [1, 2, 3]\n    return ctx.result(items=[a[0], a[-1], a[1:], a[::2], a[:2]])",
        "return ctx.result(items=[1 < 2 < 3, 1 == 1 != 2, 2 in [1, 2], 3 not in {1, 2}])",
        "x = 5\n    if x > 3:\n        y = 1\n    elif x > 1:\n        y = 2\n    else:\n        y = 3\n    return ctx.result(items=[y])",  # noqa: E501
        "d = {1: 'a', (1, 2): 'b'}\n    return ctx.result(items=[d[1], d[(1, 2)], d[1, 2]])",
        "s = {i for i in range(3)}\n    d = {i: i for i in range(3)}\n    return ctx.result(items=[len(s), len(d)])",  # noqa: E501
        "x = 1 if True else 2\n    y = not x\n    z = -x + +x\n    return ctx.result(items=[x, y, z])",  # noqa: E501
        "pass\n    return ctx.result(items=[])",
        "x = 1\n    x += 2\n    x -= 1\n    x *= 3\n    x //= 2\n    x %= 5\n    return ctx.result(items=[x / 2])",  # noqa: E501
        "xs = [[i * j for j in range(3) if j != 1] for i in range(3)]\n    return ctx.result(items=xs)",  # noqa: E501
        "a, b = 1, 2\n    [c, d] = [3, 4]\n    return ctx.result(items=[a + b + c + d])",
        "return ctx.result(items=[x for x in [1, 2, 3] if x > 1 if x < 3])",
        '"""docstring"""\n    return ctx.result(items=[])',
        "f = lambda x, y=2: x + y\n    return ctx.result(items=sorted([3, 1], key=f))",
        'return ctx.result(items=[f"{len([1])} and {objective}", "a" + "b", "a,b".split(",")])',
        "return ctx.result(items=[str(1), int('2'), float('2.5'), bool(0), abs(-1), round(2.567, 1)])",  # noqa: E501
    ],
)
def test_assorted_allowed_constructs_are_accepted(body: str) -> None:
    compile_policy("def policy(ctx, objective):\n    " + body + "\n")


def test_docstring_at_module_level_and_blank_lines_are_fine() -> None:
    compile_policy(
        '"""A policy."""\n\n\ndef helper():\n    return 1\n\n\ndef policy(ctx, objective):\n    return helper()\n'  # noqa: E501
    )


# --------------------------------------------------------------------------- refusal corpus
def test_the_forbidden_corpus_has_at_least_sixty_programs() -> None:
    assert len(FORBIDDEN) >= 60
    assert len({case_id for case_id, _, _ in FORBIDDEN}) == len(FORBIDDEN)


@pytest.mark.parametrize(("case_id", "source", "codes"), FORBIDDEN, ids=[c[0] for c in FORBIDDEN])
def test_every_forbidden_program_is_refused_with_the_right_code(
    case_id: str, source: str, codes: frozenset[str]
) -> None:
    error = _refusal(source)
    got = {issue.code for issue in error.errors}
    assert got & codes, f"{case_id}: got {sorted(got)}, wanted one of {sorted(codes)}"
    for issue in error.errors:
        assert issue.message
        assert issue.line is None or issue.line >= 1
        assert "Traceback" not in issue.message and "0x" not in issue.message


def test_errors_are_structured_ordered_and_capped() -> None:
    source = "def policy(ctx, objective):\n" + "".join(
        f"    while {i}:\n        pass\n" for i in range(100)
    )
    error = _refusal(source, max_errors=7)
    issues = list(error.errors)
    assert len(issues) <= 7
    lines = [e.line for e in issues if e.line is not None]
    assert lines == sorted(lines)
    first = issues[0]
    assert first.code == "ForbiddenSyntax" and first.line == 2 and first.col is not None


def test_all_errors_of_a_program_are_reported_not_only_the_first() -> None:
    source = "def policy(ctx, objective):\n    x = 2 ** 3\n    y = ctx.nope()\n    while True:\n        pass\n    return ctx.result(items=[])\n"  # noqa: E501
    codes = [e.code for e in _refusal(source).errors]
    assert {"ForbiddenOperator", "UnknownPrimitive", "ForbiddenSyntax"} <= set(codes)


def test_unknown_primitive_carries_a_close_match_hint() -> None:
    error = _refusal("def policy(ctx, objective):\n    return ctx.serch('x')\n")
    issue = error.errors[0]
    assert issue.code == "UnknownPrimitive"
    assert issue.hint is not None and "search" in issue.hint


def test_unknown_name_hint_suggests_a_builtin_or_local() -> None:
    error = _refusal(
        "def policy(ctx, objective):\n    xs = [1]\n    return ctx.result(items=[lenn(xs)])\n"
    )
    assert any(i.hint and "len" in i.hint for i in error.errors)


def test_optional_signature_check_rejects_unknown_keyword_with_hint() -> None:
    source = 'def policy(ctx, objective):\n    return ctx.episodes(taskk_type="stack")\n'
    with pytest.raises(PolicyValidationError) as info:
        validate(
            source,
            primitive_names=PRIMITIVE_NAMES,
            limits=ValidatorLimits(),
            primitive_params={"episodes": frozenset({"task_type", "robot_model"})},
        )
    issue = info.value.errors[0]
    assert issue.code == "UnknownArgument" and issue.hint is not None and "task_type" in issue.hint
    # no table: not checked; a table without the primitive: not checked
    compile_policy(source)
    validate(source, primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits(), primitive_params={})


# --------------------------------------------------------------------------- limits and robustness
def test_byte_cap_is_checked_before_the_parse() -> None:
    source = "x = (\n" * 100  # a syntax error if it were parsed
    error = _refusal(source, max_source_bytes=50)
    assert [e.code for e in error.errors] == ["SourceTooLarge"]
    assert error.errors[0].line is None


def test_byte_cap_counts_bytes_not_characters() -> None:
    source = "def policy(ctx, objective):\n    return '" + "あ" * 30 + "'\n"
    assert len(source) < 80 < len(source.encode("utf-8"))
    assert _refusal(source, max_source_bytes=80).errors[0].code == "SourceTooLarge"
    compile_policy(source, max_source_bytes=len(source.encode("utf-8")))


def test_parse_is_never_reached_for_an_oversize_source(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> ast.Module:
        raise AssertionError("ast.parse must not be called")

    monkeypatch.setattr(validator_module.ast, "parse", boom)
    assert _refusal("x" * 1000, max_source_bytes=10).errors[0].code == "SourceTooLarge"


def test_node_cap() -> None:
    source = (
        "def policy(ctx, objective):\n"
        + "    x = 1 + 1\n" * 40
        + "    return ctx.result(items=[])\n"
    )
    assert _refusal(source, max_nodes=100).errors[0].code == "TooManyNodes"
    compile_policy(source, max_nodes=1000)


def test_depth_cap() -> None:
    nested = (
        "def policy(ctx, objective):\n    return ctx.result(items=["
        + "[" * 30
        + "1"
        + "]" * 30
        + "])\n"
    )
    assert _refusal(nested, max_depth=20).errors[0].code == "TooDeep"
    compile_policy(nested, max_depth=64)


def test_thousand_term_chain_is_a_structured_error() -> None:
    source = (
        "def policy(ctx, objective):\n    x = "
        + " + ".join(["1"] * 1000)
        + "\n    return ctx.result(items=[x])\n"
    )
    error = _refusal(source)
    assert error.errors[0].code == "TooDeep"


def test_deeply_nested_parentheses_are_a_structured_error() -> None:
    source = (
        "def policy(ctx, objective):\n    x = " + "(" * 400 + "1" + ")" * 400 + "\n    return 1\n"
    )
    assert _refusal(source).errors[0].code in {"TooDeep"}


@pytest.mark.parametrize(
    ("raised", "code"),
    [
        (RecursionError("maximum recursion depth exceeded"), "TooDeep"),
        (MemoryError(), "TooDeep"),
        (ValueError("source code string cannot contain null bytes"), "SyntaxError"),
        (OverflowError("too big"), "SyntaxError"),
    ],
)
def test_exceptions_of_ast_parse_become_structured_errors(
    monkeypatch: pytest.MonkeyPatch, raised: BaseException, code: str
) -> None:
    def boom(*_a: object, **_k: object) -> ast.Module:
        raise raised

    monkeypatch.setattr(validator_module.ast, "parse", boom)
    error = _refusal("def policy(ctx, objective):\n    return 1\n")
    assert [e.code for e in error.errors] == [code]


def test_the_walk_is_iterative_not_recursive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A hand-built tree far deeper than the Python recursion limit must not crash the walk."""
    tree = deep_sum_tree(20000)

    def fake_parse(*_a: object, **_k: object) -> ast.Module:
        return tree

    monkeypatch.setattr(validator_module.ast, "parse", fake_parse)
    error = _refusal("def policy(ctx, objective):\n    return 1\n", max_nodes=1_000_000)
    assert error.errors[0].code == "TooDeep"
    # with generous limits the whole 20000-deep tree is walked without RecursionError
    module = validate(
        "def policy(ctx, objective):\n    return 1\n",
        primitive_names=PRIMITIVE_NAMES,
        limits=ValidatorLimits(max_depth=100_000, max_nodes=1_000_000),
    )
    assert module.node_count > 20000


def test_unknown_node_types_are_denied_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    tree = future_node_tree()

    def fake_parse(*_a: object, **_k: object) -> ast.Module:
        return tree

    monkeypatch.setattr(validator_module.ast, "parse", fake_parse)
    error = _refusal("def policy(ctx, objective):\n    return 1\n")
    assert error.errors[0].code == "ForbiddenSyntax" and "FutureNode" in error.errors[0].message


def test_function_count_cap() -> None:
    helpers = "".join(f"def h{i}():\n    return {i}\n\n" for i in range(40))
    source = helpers + "def policy(ctx, objective):\n    return h0()\n"
    assert _refusal(source, max_functions=32).errors[0].code == "TooManyFunctions"
    compile_policy(source, max_functions=64)


def test_validation_is_deterministic_and_pure() -> None:
    a = compile_policy(REFERENCE_POLICIES["t4_twin_pairs"])
    b = compile_policy(REFERENCE_POLICIES["t4_twin_pairs"])
    assert a.source_sha256 == b.source_sha256 and a.node_count == b.node_count
    assert [f.name for f in a.functions] == [f.name for f in b.functions]


def test_validator_signature_rejects_non_str_source() -> None:
    with pytest.raises(TypeError):
        validate(b"x", primitive_names=PRIMITIVE_NAMES, limits=ValidatorLimits())  # type: ignore[arg-type]
