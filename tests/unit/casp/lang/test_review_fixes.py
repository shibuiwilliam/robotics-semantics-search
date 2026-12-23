# ruff: noqa: E501  (policy sources are data: long one-line literals are the readable form)
"""P8-V1 review fixes in the interpreter: bounded text rendering, handle subscripts, the
iterable-handle allow-list and the catch-all of ``Interpreter.run``."""

from __future__ import annotations

import tracemalloc

import pytest

from robosearch.casp.lang import (
    BudgetExceeded,
    Hooks,
    Interpreter,
    PolicyRuntimeError,
    RunLimits,
    ValidatorLimits,
    validate,
)
from robosearch.casp.sdk import ATTRIBUTES, ITERABLE_TYPES
from tests.unit.casp.lang._fakes import (
    ATTRIBUTES as FAKE_ATTRIBUTES,
)
from tests.unit.casp.lang._fakes import (
    FakeClock,
    FakeRow,
    compile_policy,
    make_interpreter,
    ret,
    run_source,
    run_unchecked,
)

pytestmark = pytest.mark.unit


def _policy(*lines: str) -> str:
    return "def policy(ctx, objective):\n" + "".join(f"    {line}\n" for line in lines)


# ------------------------------------------------------------------ MAJOR 1: bounded rendering
BIG_STRINGS = _policy(
    "x = 'a'",
    "for i in range(19):",
    "    x = x + x",
    "y = [x for i in range(300)]",
    "s = str(y)",
    "return len(s)",
)


def test_str_of_a_list_of_huge_strings_fails_before_materialising() -> None:
    """300 strings of 524,288 chars would be 157 MB; the cap (1,000,000) stops after two."""
    module = compile_policy(BIG_STRINGS)
    interp = make_interpreter()
    tracemalloc.start()
    try:
        with pytest.raises(BudgetExceeded) as info:
            interp.run(module, None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert info.value.kind == "container_size"
    assert peak < 12_000_000, f"peak {peak} bytes: the text was built before the cap was checked"


def test_the_fstring_path_is_bounded_the_same_way() -> None:
    source = BIG_STRINGS.replace("str(y)", "f'{y}'")
    with pytest.raises(BudgetExceeded) as info:
        run_source(source)
    assert info.value.kind == "container_size"


@pytest.mark.parametrize(
    "container",
    ["y", "tuple(y)", "set(y)", "{i: x for i in range(300)}", "[y, [y]]", "[(x,), {1: [x]}]"],
)
def test_every_container_kind_is_bounded(container: str) -> None:
    source = _policy(
        "x = 'a'",
        "for i in range(19):",
        "    x = x + x",
        "y = [x + str(i) for i in range(300)]",
        f"return len(str({container}))",
    )
    with pytest.raises(BudgetExceeded) as info:
        run_source(source)
    assert info.value.kind == "container_size"


def test_one_string_longer_than_the_remaining_room_is_refused_before_repr() -> None:
    limits = RunLimits(max_string_len=1_500)
    source = _policy("x = 'a'", "for i in range(10):", "    x = x + x", "return str([x, x])")
    with pytest.raises(BudgetExceeded) as info:
        run_source(source, limits=limits)
    assert info.value.kind == "container_size"


def test_rendering_charges_steps_by_text_length() -> None:
    interp = make_interpreter()
    module = compile_policy(
        _policy("x = 'a'", "for i in range(19):", "    x = x + x", "return len(str([x]))")
    )
    assert interp.run(module, None) == len(repr("a" * 524_288)) + 2
    assert interp.last_stats is not None
    cheap = make_interpreter()
    cheap.run(
        compile_policy(_policy("x = 'a'", "for i in range(19):", "    x = x + x", "return 1")),
        None,
    )
    assert cheap.last_stats is not None
    assert interp.last_stats.steps - cheap.last_stats.steps >= 524_290 // 1024


def test_text_of_small_values_is_unchanged() -> None:
    assert run_source(ret("str([1, 'a', (2,), (), {3}, set(), {'k': [1.5, None, True]}])")) == (
        "[1, 'a', (2,), (), {3}, set(), {'k': [1.5, None, True]}]"
    )
    assert run_source(ret("f'{[1, 2]}-{(1,)}'")) == "[1, 2]-(1,)"


# ------------------------------------------------------------------ MINOR 3: subscripts
def test_subscript_of_an_unknown_field_is_a_structured_error_with_a_step_count() -> None:
    interp = make_interpreter()
    module = compile_policy(_policy("for r in ctx.episodes():", "    return r['nope']", "return 0"))
    with pytest.raises(PolicyRuntimeError) as info:
        interp.run(module, None)
    assert info.value.code == "ForbiddenAttribute"  # the same refusal as ``r.nope``
    assert interp.last_stats is not None and interp.last_stats.steps > 0
    with pytest.raises(PolicyRuntimeError) as attr:
        run_source(_policy("for r in ctx.episodes():", "    return r.nope", "return 0"))
    assert attr.value.code == info.value.code


def test_subscript_by_name_uses_the_attribute_reader_translation() -> None:
    from robosearch.casp.lang import PrimitiveFailure

    class Handle:
        pass

    def reader(obj: object, name: str) -> object:
        if name == "width":
            return 3
        raise PrimitiveFailure("UnknownField", f"no column {name!r}", "did you mean width?")

    interp = Interpreter(
        {"make": lambda: Handle()},
        {Handle: frozenset()},
        RunLimits(),
        lambda: 0.0,
        attribute_reader=reader,
    )
    ok = validate(
        _policy("return ctx.make()['width']"),
        primitive_names=frozenset({"make"}),
        limits=ValidatorLimits(),
    )
    assert interp.run(ok, None) == 3
    bad = validate(
        _policy("return ctx.make()['widht']"),
        primitive_names=frozenset({"make"}),
        limits=ValidatorLimits(),
    )
    with pytest.raises(PolicyRuntimeError) as info:
        interp.run(bad, None)
    assert info.value.code == "UnknownField" and info.value.hint == "did you mean width?"
    assert interp.last_stats is not None and interp.last_stats.steps > 0


@pytest.mark.parametrize("key", ["'_private'", "'__class__'"])
def test_underscore_keys_are_refused_on_handles(key: str) -> None:
    with pytest.raises(PolicyRuntimeError) as info:
        run_source(_policy("for r in ctx.episodes():", f"    return r[{key}]", "return 0"))
    assert info.value.code == "ForbiddenAttribute"


def test_a_value_of_a_handle_read_by_name_works_as_before() -> None:
    value = run_source(
        _policy("for r in ctx.episodes():", "    return r['episode_id']", "return 0")
    )
    assert value == run_source(
        _policy("for r in ctx.episodes():", "    return r.episode_id", "return 0")
    )


def test_ordinary_exceptions_become_a_structured_error_without_host_details() -> None:
    class Handle:
        pass

    def reader(obj: object, name: str) -> object:
        raise OSError("/Users/someone/secret/path.zarr")

    interp = Interpreter(
        {"make": lambda: Handle()},
        {Handle: frozenset()},
        RunLimits(),
        lambda: 0.0,
        attribute_reader=reader,
    )
    module = validate(
        _policy("return ctx.make().width"),
        primitive_names=frozenset({"make"}),
        limits=ValidatorLimits(),
    )
    with pytest.raises(PolicyRuntimeError) as info:
        interp.run(module, None)
    assert info.value.code == "InternalError"
    assert "OSError" in info.value.message
    assert "secret" not in info.value.message and "/Users" not in info.value.message
    assert info.value.__cause__ is None
    assert interp.last_stats is not None


def test_a_defect_of_the_primitive_hook_still_propagates_unchanged() -> None:
    class Custom(Exception):
        pass

    def hook(name: str) -> None:
        raise Custom("x")

    with pytest.raises(Custom):
        run_source(_policy("return ctx.count(ctx.episodes())"), hooks=Hooks(on_primitive_call=hook))


def test_an_unchecked_module_with_an_internal_failure_is_structured() -> None:
    with pytest.raises(PolicyRuntimeError):
        run_unchecked("def policy(ctx, objective):\n    return [1][0:1:0]\n")


# ------------------------------------------------------------------ MINOR 4: iteration allow-list
def test_a_handle_type_outside_the_iterable_set_cannot_be_iterated_or_converted() -> None:
    row = FakeRow({"episode_id": "e1", "task_success": True})
    interp = Interpreter(
        {"make": lambda: row},
        FAKE_ATTRIBUTES,
        RunLimits(),
        FakeClock(),
        iterable_types=frozenset(),
    )
    for expr in ("dict(r)", "list(r)", "[k for k in r]", "tuple(r)"):
        module = validate(
            _policy("r = ctx.make()", f"return {expr}"),
            primitive_names=frozenset({"make"}),
            limits=ValidatorLimits(),
        )
        with pytest.raises(PolicyRuntimeError) as info:
            interp.run(module, None)
        assert info.value.code == "TypeMismatch", expr


def test_the_default_of_the_interpreter_registers_no_iterable_handle() -> None:
    row = FakeRow({"episode_id": "e1"})
    interp = Interpreter({"make": lambda: row}, FAKE_ATTRIBUTES, RunLimits(), FakeClock())
    module = validate(
        _policy("return [k for k in ctx.make()]"),
        primitive_names=frozenset({"make"}),
        limits=ValidatorLimits(),
    )
    with pytest.raises(PolicyRuntimeError) as info:
        interp.run(module, None)
    assert info.value.code == "TypeMismatch"


def test_the_sdk_declares_only_sets_and_tables_iterable() -> None:
    names = sorted(t.__name__ for t in ITERABLE_TYPES)
    assert names == ["EpisodeSet", "SegmentSet", "Table"]
    assert set(ATTRIBUTES) >= ITERABLE_TYPES


# ------------------------------------------------------------------ NIT (a): ctx in defaults
@pytest.mark.parametrize(
    "default", ["ctx.episodes()", "ctx", "[ctx.count(ctx.episodes())]", "len(ctx.episodes())"]
)
def test_ctx_cannot_appear_in_a_helper_default_argument(default: str) -> None:
    from robosearch.casp.lang import PolicyValidationError

    source = (
        f"def helper(x={default}):\n    return x\n\ndef policy(ctx, objective):\n    return 1\n"
    )
    with pytest.raises(PolicyValidationError) as info:
        compile_policy(source)
    assert "ForbiddenSyntax" in {i.code for i in info.value.errors}


def test_plain_defaults_are_still_allowed() -> None:
    source = "def helper(x=3, y=[1, 2]):\n    return x + len(y)\n\ndef policy(ctx, objective):\n    return helper()\n"
    assert run_source(source) == 5
