"""The 29 mirrored ``FILTERABLE_FIELDS``: column spec, row extraction, in-memory store, filters.

Every filterable field is mirrored in three places (ADR-0002 decision 1, schema rule of CLAUDE.md
9.2): a DuckDB column (persistence), a tantivy fast field (filter-first lexical queries) and the
in-memory column of this module (exact boolean masks for the vector, event and ``param_only``
paths). Numerics are ``float64`` everywhere so that comparisons at a bound equal Python's.

The list field ``mjcf_entities`` (``LIST_FILTERABLE_FIELDS``, ADR-0021 D-8) is NOT mirrored as a
column: its exact membership lives in the in-memory :class:`~.entities.EntityStore` that the
column store carries alongside (derived from the stored documents, see :mod:`.entities`).
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    FILTERABLE_FIELDS,
    LIST_FILTERABLE_FIELDS,
    FilterKind,
    RangeFilter,
    SegmentDocument,
)

from .arrays import GrowArray
from .entities import EntityStore, EntityView, check_list_filter, entity_mask, is_list_filter

BoolArray = NDArray[np.bool_]
F64Array = NDArray[np.float64]
I32Array = NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class FilterColumn:
    """One mirrored filterable field."""

    path: str
    kind: FilterKind
    name: str
    getter: Callable[[SegmentDocument], object]

    @property
    def categorical(self) -> bool:
        return self.kind in (FilterKind.enum, FilterKind.string)


def column_name(path: str) -> str:
    """DuckDB column / tantivy field name of a filterable path (``params.ctrl_mode`` ->
    ``c_params__ctrl_mode``)."""
    return "c_" + path.replace(".", "__")


FILTER_COLUMNS: Final[tuple[FilterColumn, ...]] = tuple(
    FilterColumn(path, kind, column_name(path), operator.attrgetter(path))
    for path, kind in FILTERABLE_FIELDS.items()
)
COLUMN_BY_PATH: Final[Mapping[str, FilterColumn]] = {c.path: c for c in FILTER_COLUMNS}
NUMERIC_COLUMNS: Final[tuple[FilterColumn, ...]] = tuple(
    c for c in FILTER_COLUMNS if c.kind is FilterKind.numeric
)
BOOLEAN_COLUMNS: Final[tuple[FilterColumn, ...]] = tuple(
    c for c in FILTER_COLUMNS if c.kind is FilterKind.boolean
)
CATEGORICAL_COLUMNS: Final[tuple[FilterColumn, ...]] = tuple(
    c for c in FILTER_COLUMNS if c.categorical
)

ColumnValue = float | bool | str | None


def _normalise(col: FilterColumn, value: object) -> ColumnValue:
    if value is None:
        return None
    if col.kind is FilterKind.numeric:
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
        return float(value)
    if col.kind is FilterKind.boolean:
        assert isinstance(value, bool)
        return value
    if isinstance(value, Enum):
        return str(value.value)
    assert isinstance(value, str)
    return value


def extract_row(doc: SegmentDocument) -> list[ColumnValue]:
    """The filterable values of ``doc`` in ``FILTER_COLUMNS`` order (enums as their values)."""
    return [_normalise(c, c.getter(doc)) for c in FILTER_COLUMNS]


# ------------------------------------------------------------------------------ store and view
class CategoricalColumn:
    """Dictionary-encoded string column: ``int32`` codes (``-1`` = null), append-only dictionary.

    Dictionary entries are never removed or renumbered, so a code seen by one snapshot means the
    same string in every later one; a reader looking a value up may see codes created after its
    snapshot, which simply do not occur in the rows it can see.
    """

    def __init__(self) -> None:
        self.codes: GrowArray[np.int32] = GrowArray(np.int32)
        self.lookup: dict[str, int] = {}

    def append(self, values: Sequence[str | None]) -> None:
        lookup = self.lookup
        out = np.empty(len(values), dtype=np.int32)
        for i, v in enumerate(values):
            if v is None:
                out[i] = -1
            else:
                code = lookup.get(v)
                if code is None:
                    code = len(lookup)
                    lookup[v] = code
                out[i] = code
        self.codes.extend(out)

    def load(self, codes: I32Array, dictionary: Sequence[str]) -> None:
        """Bulk-load from an Arrow dictionary encoding (only into an empty column)."""
        assert self.codes.size == 0 and not self.lookup
        self.lookup = {s: i for i, s in enumerate(dictionary)}
        self.codes.extend(codes)


@dataclass(frozen=True, slots=True)
class ColumnView:
    """Immutable per-snapshot view of the filter columns (``n`` rows each) and of the exact
    entity membership of the list field ``mjcf_entities``."""

    n: int
    numeric: Mapping[str, F64Array]
    boolean: Mapping[str, BoolArray]
    codes: Mapping[str, I32Array]
    lookups: Mapping[str, Mapping[str, int]]
    entities: EntityView


class ColumnStore:
    """Writer-owned growable columns; ``view(n)`` produces the snapshot view."""

    def __init__(self) -> None:
        self.numeric: dict[str, GrowArray[np.float64]] = {
            c.path: GrowArray(np.float64) for c in NUMERIC_COLUMNS
        }
        self.boolean: dict[str, GrowArray[np.bool_]] = {
            c.path: GrowArray(np.bool_) for c in BOOLEAN_COLUMNS
        }
        self.categorical: dict[str, CategoricalColumn] = {
            c.path: CategoricalColumn() for c in CATEGORICAL_COLUMNS
        }
        self.entities = EntityStore()
        self.size = 0

    def append_rows(
        self,
        rows: Sequence[Sequence[ColumnValue]],
        entities: Sequence[Sequence[str]] | None = None,
    ) -> None:
        """Append rows given in ``FILTER_COLUMNS`` order, with each row's ``mjcf_entities``
        (``None``: no entities for any of them)."""
        m = len(rows)
        if entities is not None and len(entities) != m:
            raise ValueError(f"{len(entities)} entity lists for {m} rows")
        for j, col in enumerate(FILTER_COLUMNS):
            values = [row[j] for row in rows]
            if col.kind is FilterKind.numeric:
                nums = np.asarray([v for v in values if isinstance(v, float)], dtype=np.float64)
                assert len(nums) == m
                self.numeric[col.path].extend(nums)
            elif col.kind is FilterKind.boolean:
                flags = np.asarray([bool(v) for v in values], dtype=np.bool_)
                self.boolean[col.path].extend(flags)
            else:
                self.categorical[col.path].append(
                    [v if isinstance(v, str) else None for v in values]
                )
        self.entities.append(entities if entities is not None else [()] * m)
        self.size += m

    def view(self, n: int) -> ColumnView:
        return ColumnView(
            n=n,
            numeric={p: a.view(n) for p, a in self.numeric.items()},
            boolean={p: a.view(n) for p, a in self.boolean.items()},
            codes={p: c.codes.view(n) for p, c in self.categorical.items()},
            lookups={p: c.lookup for p, c in self.categorical.items()},
            entities=self.entities.view(n),
        )


# ------------------------------------------------------------------------------ filter semantics
def check_filter(f: RangeFilter) -> FilterColumn:
    """The mirrored column of a SCALAR filter ``f``; ``ValueError`` for a field outside
    ``FILTERABLE_FIELDS`` (also when the ``RangeFilter`` validator was bypassed with
    ``model_construct``), including a list field: soft boosts are scalar (ADR-0021 D-8), and
    hard filters go through :func:`check_hard_filter`."""
    col = COLUMN_BY_PATH.get(f.field)
    if col is None:
        if f.field in LIST_FILTERABLE_FIELDS:
            raise ValueError(
                f"{f.field!r} is a list field; it is only valid as a hard filter (eq/in)"
            )
        raise ValueError(f"unknown filter field {f.field!r}")
    if col.kind is not FilterKind.numeric and (f.gte is not None or f.lte is not None):
        raise ValueError(f"{f.field!r} is {col.kind.value}; only eq/in are allowed")
    if f.gte is None and f.lte is None and f.eq is None and f.in_ is None:
        raise ValueError(f"filter on {f.field!r} has no condition (gte/lte, eq or in)")
    return col


def check_hard_filter(f: RangeFilter) -> FilterColumn | None:
    """Validate a HARD filter: the mirrored column of a scalar filter, or ``None`` for a valid
    list-field filter; ``ValueError`` for a field outside ``ALL_FILTERABLE_FIELDS`` or a
    condition the field's kind does not allow."""
    if is_list_filter(f):
        check_list_filter(f)
        return None
    return check_filter(f)


def number_of(field: str, v: object) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{field!r} needs numeric values, got {v!r}")
    return float(v)


def string_of(field: str, v: object) -> str:
    if not isinstance(v, str):
        raise ValueError(f"{field!r} needs str values, got {v!r}")
    return v


def bool_of(field: str, v: object) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{field!r} needs bool values, got {v!r}")
    return v


def filter_mask(view: ColumnView, f: RangeFilter) -> BoolArray:
    """Exact boolean mask of the rows of ``view`` that satisfy ``f`` (bounds inclusive; list
    fields: contains / contains any)."""
    col = check_hard_filter(f)
    if col is None:
        return entity_mask(view.entities, f)
    n = view.n
    mask = np.ones(n, dtype=np.bool_)
    if col.kind is FilterKind.numeric:
        arr = view.numeric[col.path]
        if f.gte is not None:
            mask &= arr >= float(f.gte)
        if f.lte is not None:
            mask &= arr <= float(f.lte)
        if f.eq is not None:
            mask &= arr == number_of(f.field, f.eq)
        if f.in_ is not None:
            mask &= np.isin(arr, np.asarray([number_of(f.field, v) for v in f.in_], np.float64))
        return mask
    if col.kind is FilterKind.boolean:
        flags = view.boolean[col.path]
        if f.eq is not None:
            mask &= flags == bool_of(f.field, f.eq)
        if f.in_ is not None:
            wanted = {bool_of(f.field, v) for v in f.in_}
            mask &= np.isin(flags, np.asarray(sorted(wanted), dtype=np.bool_))
        return mask
    codes = view.codes[col.path]
    lookup = view.lookups[col.path]
    if f.eq is not None:
        code = lookup.get(string_of(f.field, f.eq))
        if code is None:
            return np.zeros(n, dtype=np.bool_)
        mask &= codes == code
    if f.in_ is not None:
        found = [lookup[s] for s in (string_of(f.field, v) for v in f.in_) if s in lookup]
        if not found:
            return np.zeros(n, dtype=np.bool_)
        mask &= np.isin(codes, np.asarray(found, dtype=np.int32))
    return mask


def combine_filters(
    view: ColumnView, alive: BoolArray, filters: Sequence[RangeFilter]
) -> BoolArray:
    """``alive`` AND every filter (a conjunction; no filters returns ``alive`` itself)."""
    for f in filters:  # validate every filter even on an empty index
        check_hard_filter(f)
    if view.n == 0:
        return alive
    mask: BoolArray | None = None
    for f in filters:
        m = filter_mask(view, f)
        mask = m if mask is None else (mask & m)
    return alive if mask is None else (mask & alive)
