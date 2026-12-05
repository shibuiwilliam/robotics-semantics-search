"""Hard filters as YQL (ADR-0014).

The client validates every filter first (an unknown field or a wrong value type raises
``ValueError``, also for filters that bypassed the ``RangeFilter`` validator). Numbers are written
with ``repr(float)`` on ``double`` attributes, which is exact (``nextafter`` bounds included). A
condition no stored value can satisfy (an empty or unholdable string, an empty ``in``, a
non-finite number) is reported as ``None`` instead of being sent.

The list field ``mjcf_entities`` (ADR-0021 D-8) is the ``array<string>`` attribute
``entities_set`` (``match: cased``): ``eq: v`` is ``entities_set contains "v"`` (an element equals
``v``, exactly and case-sensitively) and ``in`` an ``or`` of such conditions.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from robosearch.index._local.columns import (
    bool_of,
    check_filter,
    check_hard_filter,
    number_of,
    string_of,
)
from robosearch.index._local.entities import entity_conditions
from robosearch.schemas import FilterKind, RangeFilter

from .encoding import boost_label, normalise_zero, server_holds
from .layout import LIST_FILTER_ATTRIBUTES, column_name

__all__ = ["BoostInputs", "boost_inputs", "filter_clause", "filter_clauses", "quote"]

_MAX: Final[float] = sys.float_info.max
_SMALLEST_NORMAL: Final[float] = sys.float_info.min
"""As a LOWER bound the server mishandles this one value (measured on Vespa 8.796.11: ``>=``,
``=``, ``range`` and ``>`` of its predecessor drop in-range documents). Upper bounds, and every
other value, are exact."""
_ESCAPES: Final[dict[int, str]] = str.maketrans(
    {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}
)


def quote(value: str) -> str:
    """A YQL string literal."""
    return f'"{value.translate(_ESCAPES)}"'


def _number(value: float) -> str:
    return repr(normalise_zero(value))


def _at_least(column: str, value: float) -> str:
    """``column >= value``, exact for every finite double."""
    if value != _SMALLEST_NORMAL:
        return f"{column} >= {_number(value)}"
    below = _number(math.nextafter(value, 0.0))  # the largest subnormal, exact as ">=" and "="
    return f"{column} >= {below} and !({column} = {below})"


def _equals(column: str, value: float) -> str:
    if value != _SMALLEST_NORMAL:
        return f"{column} = {_number(value)}"
    return f"{_at_least(column, value)} and {column} <= {_number(value)}"


def _any_of(clauses: Sequence[str]) -> str | None:
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    grouped = (f"({c})" if " and " in c else c for c in clauses)
    return "(" + " or ".join(grouped) + ")"


def _bounds(column: str, gte: float | None, lte: float | None) -> str | None:
    lo = None if gte is None else float(gte)
    hi = None if lte is None else float(lte)
    for bound in (lo, hi):
        if bound is not None and math.isnan(bound):
            return None
    if lo == math.inf or hi == -math.inf:
        return None
    lo = None if lo is None else max(lo, -_MAX)
    hi = None if hi is None else min(hi, _MAX)
    if lo is None:
        assert hi is not None
        return f"{column} <= {_number(hi)}"
    if hi is None:
        return _at_least(column, lo)
    if lo > hi:
        return None
    if lo == _SMALLEST_NORMAL:
        return f"{_at_least(column, lo)} and {column} <= {_number(hi)}"
    return f"range({column}, {_number(lo)}, {_number(hi)})"


def _list_clause(f: RangeFilter) -> str | None:
    """``contains`` on the multi-value attribute of a list field (validated like the local
    backend); ``None`` when no document can satisfy it."""
    attribute = LIST_FILTER_ATTRIBUTES[f.field]
    parts: list[str] = []
    for names in entity_conditions(f):
        held = [name for name in names if name and server_holds(name)]
        clause = _any_of([f"{attribute} contains {quote(name)}" for name in held])
        if clause is None:
            return None
        parts.append(clause)
    return " and ".join(parts)


def filter_clause(f: RangeFilter) -> str | None:
    """The YQL condition of one filter, or ``None`` when no document can satisfy it."""
    col = check_hard_filter(f)
    if col is None:
        return _list_clause(f)
    column = column_name(col.path)
    parts: list[str | None] = []
    if col.kind is FilterKind.numeric:
        if (f.gte is not None and f.lte is not None) or f.gte is not None or f.lte is not None:
            parts.append(_bounds(column, f.gte, f.lte))
        if f.eq is not None:
            v = number_of(f.field, f.eq)
            parts.append(_equals(column, v) if math.isfinite(v) else None)
        if f.in_ is not None:
            numbers = [number_of(f.field, v) for v in f.in_]
            held = dict.fromkeys(normalise_zero(v) for v in numbers if math.isfinite(v))
            parts.append(_any_of([_equals(column, v) for v in held]))
    elif col.kind is FilterKind.boolean:
        if f.eq is not None:
            parts.append(f"{column} = {'true' if bool_of(f.field, f.eq) else 'false'}")
        if f.in_ is not None:
            flags = dict.fromkeys(bool_of(f.field, v) for v in f.in_)
            parts.append(_any_of([f"{column} = {'true' if v else 'false'}" for v in flags]))
    else:
        if f.eq is not None:
            s = string_of(f.field, f.eq)
            parts.append(f"{column} contains {quote(s)}" if s and server_holds(s) else None)
        if f.in_ is not None:
            strings = [string_of(f.field, v) for v in f.in_]
            held = dict.fromkeys(s for s in strings if s and server_holds(s))
            parts.append(f"{column} in ({', '.join(quote(s) for s in held)})" if held else None)
    clauses = [p for p in parts if p is not None]
    return " and ".join(clauses) if len(clauses) == len(parts) else None


def filter_clauses(filters: Sequence[RangeFilter]) -> tuple[str, ...] | None:
    """One condition per filter (a conjunction), or ``None`` when they can match nothing.

    Every filter is validated, also after one that already matches nothing.
    """
    clauses = [filter_clause(f) for f in filters]
    held = tuple(c for c in clauses if c is not None)
    return held if len(held) == len(clauses) else None


@dataclass(frozen=True, slots=True)
class BoostInputs:
    """The tensor cells of one soft boost (``rs_param`` profile); all empty = matches nothing."""

    lo: dict[str, float]
    """``column -> inclusive lower bound`` of a numeric range."""
    hi: dict[str, float]
    """``column -> inclusive upper bound`` of a numeric range."""
    cat: dict[str, float]
    """``column=value label -> 1.0``: any of them matches (``eq`` / ``in``)."""


def boost_inputs(f: RangeFilter) -> BoostInputs:
    """Validate a soft boost's filter like a hard filter and translate it."""
    col = check_filter(f)
    column = column_name(col.path)
    has_range = f.gte is not None or f.lte is not None
    if sum((has_range, f.eq is not None, f.in_ is not None)) != 1:
        raise ValueError(f"a soft boost on {f.field!r} needs exactly one of gte/lte, eq, in")
    if has_range:
        lo = -_MAX if f.gte is None else float(f.gte)
        hi = _MAX if f.lte is None else float(f.lte)
        if math.isnan(lo) or math.isnan(hi) or lo == math.inf or hi == -math.inf:
            return BoostInputs({}, {}, {})
        lo, hi = normalise_zero(max(lo, -_MAX)), normalise_zero(min(hi, _MAX))
        return BoostInputs({column: lo}, {column: hi}, {})
    values = f.in_ if f.in_ is not None else () if f.eq is None else (f.eq,)
    labels: list[str] = []
    for value in values:
        if col.kind is FilterKind.numeric:
            number = number_of(f.field, value)
            if math.isfinite(number):
                labels.append(boost_label(column, number))
        elif col.kind is FilterKind.boolean:
            labels.append(boost_label(column, bool_of(f.field, value)))
        else:
            text = string_of(f.field, value)
            if text and server_holds(text):
                labels.append(boost_label(column, text))
    return BoostInputs({}, {}, {label: 1.0 for label in labels})
