"""Canonical value bytes (used by replay): sorted keys, 12 significant digits for floats."""

from __future__ import annotations

import pytest

from robosearch.casp.lang import canonical_value_bytes

pytestmark = pytest.mark.unit


def test_dict_order_does_not_matter() -> None:
    a = {"b": 1, "a": [1, 2], "c": {"y": 1, "x": 2}}
    b = {"c": {"x": 2, "y": 1}, "a": [1, 2], "b": 1}
    assert canonical_value_bytes(a) == canonical_value_bytes(b)


def test_floats_are_rounded_to_twelve_significant_digits() -> None:
    assert canonical_value_bytes(0.1 + 0.2) == canonical_value_bytes(0.3)
    assert canonical_value_bytes(1.0000000000001) == canonical_value_bytes(1.0)
    assert canonical_value_bytes(1.0001) != canonical_value_bytes(1.0)
    assert canonical_value_bytes(-0.0) == canonical_value_bytes(0.0)


def test_types_are_distinguished() -> None:
    values: list[object] = [None, True, False, 0, 1, "1", "", [1], (1,), {1}, {"1": 1}, 1.5, "a"]
    encoded = [canonical_value_bytes(v) for v in values]
    assert len(set(encoded)) == len(values)


def test_int_and_float_with_equal_value_differ() -> None:
    assert canonical_value_bytes(1) != canonical_value_bytes(1.0)


def test_sets_are_sorted_and_strings_escaped() -> None:
    assert canonical_value_bytes({3, 1, 2}) == canonical_value_bytes({2, 3, 1})
    assert canonical_value_bytes('a"b\n') != canonical_value_bytes("a'b ")
    assert isinstance(canonical_value_bytes("caf\u00e9"), bytes)


def test_non_plain_values_and_non_finite_floats_are_refused() -> None:
    class Handle:
        pass

    for bad in (Handle(), float("nan"), float("inf"), {1: Handle()}):
        with pytest.raises(TypeError):
            canonical_value_bytes(bad)


def test_deep_nesting_is_refused_not_a_crash() -> None:
    value: object = []
    for _ in range(500):
        value = [value]
    with pytest.raises(TypeError):
        canonical_value_bytes(value)
