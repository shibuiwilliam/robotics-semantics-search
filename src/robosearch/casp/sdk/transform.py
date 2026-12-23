"""Pure transforms over sets and tables: ``group_by``, ``table``, the aggregates, ``where``,
``sort``, ``take``, ``dedupe``, ``union`` (ADR-0024 D-4, D-13a).

Rules that hold for all of them:

* deterministic: groups are ordered by key (null last), sorting is stable with ties broken by
  ``episode_id`` (then ``segment_id``), ``union`` keeps operand order and drops later duplicates;
* a **null key** (``material`` of an episode without a material label) is its own group and its
  key cell is ``None`` in the table; it is never dropped and never merged with another group;
* an aggregate over no values is ``None`` (never NaN), a group of no rows cannot exist;
* segment sets: ``take``, ``count`` and the like run NMS first (invariant 7,
  ``SdkEnv.ensure_clean``);
  ``sort`` and ``union`` make a set unclean.
"""

from __future__ import annotations

import math
from typing import Final

from robosearch.schemas import AGGREGATE_NAMES, WHERE_OPERATORS, CandidatePayload, CellValue

from ._common import (
    FIELD_ALIASES,
    RowCollection,
    as_collection,
    as_int,
    as_scalar,
    as_scalar_list,
    as_str,
    as_str_list,
    begin,
    charge_rows,
    check_row_cap,
    columns_of,
    data_of,
    order_key,
    resolve_column,
    tuple_order_key,
    unique_names,
    wrong_type,
)
from .env import SdkEnv
from .errors import SdkError, describe, unknown_name
from .values import (
    MAX_ROWS,
    Aggregate,
    EpisodeSet,
    Groups,
    Provenance,
    Row,
    SegmentSet,
    Table,
    make_table,
)

__all__ = [
    "count",
    "count_where",
    "dedupe",
    "group_by",
    "mean",
    "median",
    "rate",
    "sort",
    "table",
    "take",
    "union",
    "where",
]

_ORDERING_OPS: Final[frozenset[str]] = frozenset({"gte", "gt", "lte", "lt"})


def _prov(x: RowCollection) -> Provenance:
    return x.provenance


def _data_collection(primitive: str, param: str, value: object) -> EpisodeSet | Table:
    """An episode set or a table (segment sets are refused with the reason)."""
    coll = as_collection(primitive, param, value)
    if isinstance(coll, SegmentSet):
        raise SdkError(
            "WrongType",
            f"{primitive}: {param} is a segment set; {primitive} works on episode sets and tables",
            "use episode_of(hits) for the episodes of a search, or segments_of() for the structure",
        )
    return coll


# ------------------------------------------------------------------------------- group_by
def group_by(env: SdkEnv, x: object, keys: object) -> Groups:
    """Partition an episode set or a table by the named fields (at most 8).

    A null key forms its own group, labelled null (``None``); groups are ordered by key, null
    last. Pass the result to ``table``. ``target_object``, ``material_class`` and
    ``controller_style`` are accepted for ``shape``, ``material`` and ``style``.
    """
    begin(env, "group_by")
    source = _data_collection("group_by", "x", x)
    names = as_str_list("group_by", "keys", keys)
    unique_names("group_by", names, "keys")
    columns = columns_of(source)
    indices = tuple(resolve_column("group_by", n, columns) for n in names)
    buckets: dict[tuple[CellValue, ...], list[int]] = {}
    for position, row in enumerate(data_of(source)):
        buckets.setdefault(tuple(row[i] for i in indices), []).append(position)
    check_row_cap(len(buckets), "group_by")
    ordered = sorted(buckets.items(), key=lambda item: tuple_order_key(item[0]))
    members = tuple((key, tuple(rows)) for key, rows in ordered)
    return Groups(source, tuple(names), indices, members)


# -------------------------------------------------------------------------------- aggregates
def _split_args(
    primitive: str, args: tuple[object, ...], n_spec: int
) -> tuple[object | None, tuple[object, ...]]:
    """``(collection, spec args)``: the direct form passes a set or table first."""
    if args and isinstance(args[0], EpisodeSet | Table | SegmentSet):
        if len(args) != n_spec + 1:
            raise SdkError(
                "BadArgument", f"{primitive}: expected a set followed by {n_spec} argument(s)"
            )
        return args[0], args[1:]
    if len(args) != n_spec:
        raise SdkError(
            "BadArgument",
            f"{primitive}: expected {n_spec} argument(s) (to use it inside table()) "
            f"or a set followed by {n_spec}",
        )
    return None, args


def _apply_direct(env: SdkEnv, collection: object, agg: Aggregate) -> CellValue:
    source = as_collection(agg.kind, "x", collection)
    if isinstance(source, SegmentSet):
        raise SdkError("WrongType", f"{agg.kind}: field aggregates work on episode sets and tables")
    columns = columns_of(source)
    data = data_of(source)
    return _compute(agg, columns, data, range(len(data)))


def count(env: SdkEnv, x: object = None) -> Aggregate | int:
    """``count()`` is the row-count aggregate for ``table``; ``count(x)`` is the size of a set or
    table (a segment set is NMS-cleaned first)."""
    begin(env, "count")
    if x is None:
        return Aggregate("count")
    source = as_collection("count", "x", x)
    if isinstance(source, SegmentSet):
        source = env.ensure_clean(source)
    return len(source)


def count_where(env: SdkEnv, *args: object) -> Aggregate | int:
    """``count_where(field, value)`` counts the rows of each group whose field equals the value
    (a null value counts the nulls); ``count_where(x, field, value)`` does it for one set."""
    begin(env, "count_where")
    target, rest = _split_args("count_where", args, 2)
    agg = Aggregate(
        "count_where",
        as_str("count_where", "field", rest[0]),
        as_scalar("count_where", "value", rest[1]),
    )
    if target is None:
        return agg
    result = _apply_direct(env, target, agg)
    return 0 if result is None else int(result)  # pyright: ignore[reportArgumentType]


def _field_aggregate(env: SdkEnv, name: str, args: tuple[object, ...]) -> Aggregate | CellValue:
    begin(env, name)
    target, rest = _split_args(name, args, 1)
    agg = Aggregate(name, as_str(name, "field", rest[0]))
    return agg if target is None else _apply_direct(env, target, agg)


def rate(env: SdkEnv, *args: object) -> Aggregate | CellValue:
    """``rate(field)``: share of true among the non-null cells of a boolean field (``None`` when
    there are none). ``rate(x, field)`` computes it for one set."""
    return _field_aggregate(env, "rate", args)


def mean(env: SdkEnv, *args: object) -> Aggregate | CellValue:
    """``mean(field)``: mean of the non-null numbers of a numeric field (``None`` when none)."""
    return _field_aggregate(env, "mean", args)


def median(env: SdkEnv, *args: object) -> Aggregate | CellValue:
    """``median(field)``: median (mean of the two middle numbers for an even count) of the
    non-null numbers of a numeric field (``None`` when none)."""
    return _field_aggregate(env, "median", args)


def _numbers(agg: Aggregate, cells: list[CellValue]) -> list[float]:
    out: list[float] = []
    for cell in cells:
        if cell is None:
            continue
        if isinstance(cell, bool) or not isinstance(cell, int | float):
            hint = (
                "use rate() for a boolean field"
                if isinstance(cell, bool)
                else "the field is not numeric"
            )
            raise SdkError(
                "WrongFieldType",
                f"{agg.kind}({agg.field}) needs numbers, found {describe(cell)}",
                hint,
            )
        out.append(float(cell))
    return out


def _compute(
    agg: Aggregate,
    columns: tuple[str, ...],
    data: list[tuple[CellValue, ...]],
    members: range | tuple[int, ...] | list[int],
) -> CellValue:
    if agg.kind == "count":
        return len(members)
    assert agg.field is not None
    i = resolve_column(agg.kind, agg.field, columns)
    cells = [data[m][i] for m in members]
    if agg.kind == "count_where":
        return sum(1 for c in cells if c == agg.value)
    if agg.kind == "rate":
        present = [c for c in cells if c is not None]
        if not all(isinstance(c, bool) for c in present):
            raise SdkError(
                "WrongFieldType",
                f"rate({agg.field}) needs a boolean field",
                "use mean() for numbers",
            )
        return None if not present else sum(1 for c in present if c is True) / len(present)
    values = _numbers(agg, cells)
    if not values:
        return None
    if agg.kind == "mean":
        result = math.fsum(values) / len(values)
    else:
        values.sort()
        mid = len(values) // 2
        result = values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2.0
    if not math.isfinite(result):
        raise SdkError("NonFinite", f"{agg.kind}({agg.field}) is not a finite number")
    return result


def table(env: SdkEnv, groups: object, **aggregates: object) -> Table:
    """One row per group: the key columns, then one column per keyword aggregate
    (``n=count()``, ``ok=rate("task_success")``,
    ``failures=count_where("task_success", False)``, ``med=median("duration_sec")``). An episode
    set or a table instead of groups gives a single row over all rows. Null keys keep their own
    group row (key cell ``None``)."""
    begin(env, "table")
    if isinstance(groups, Groups):
        source = groups.source
        key_names = groups.key_names
        members: list[tuple[tuple[CellValue, ...], tuple[int, ...]]] = list(groups.members)
    elif isinstance(groups, EpisodeSet | Table):
        source = groups
        key_names = ()
        members = [((), tuple(range(len(groups))))]
    else:
        raise wrong_type(
            "table", "groups", "the result of group_by, an episode set or a table", groups
        )
    specs: list[tuple[str, Aggregate]] = []
    for name, agg in aggregates.items():
        if not isinstance(agg, Aggregate):
            raise SdkError(
                "WrongType",
                f"table: {name} must be an aggregate (count, count_where, rate, mean or median)",
                f"got {describe(agg)}",
            )
        if agg.kind not in AGGREGATE_NAMES:
            raise unknown_name("aggregate", agg.kind, AGGREGATE_NAMES)
        specs.append((name, agg))
    names = [*key_names, *(n for n, _ in specs)]
    columns = columns_of(source)
    data = data_of(source)
    rows: list[tuple[CellValue, ...]] = []
    for key, member in members:
        rows.append((*key, *(_compute(agg, columns, data, member) for _, agg in specs)))
    charge_rows(env, len(rows))
    return make_table(names, rows, _prov(source).then("table"))


# ---------------------------------------------------------------------------------- where
def _condition(
    columns: tuple[str, ...], key: str, value: object
) -> tuple[int, str, CellValue | frozenset[CellValue]]:
    """``(column index, operator, comparison value)`` of one ``field__operator`` keyword."""
    if key in columns or key in FIELD_ALIASES:
        field, op = key, "eq"
    elif "__" in key:
        head, _, tail = key.rpartition("__")
        if tail in WHERE_OPERATORS:
            field, op = head, tail
        else:
            resolve_column("where", head, columns)
            raise unknown_name("operator", tail, WHERE_OPERATORS, code="UnknownOperator")
    else:
        field, op = key, "eq"
    index = resolve_column("where", field, columns)
    if op == "in":
        members = as_scalar_list("where", key, value)
        return index, op, frozenset(members)
    scalar = as_scalar("where", key, value)
    if op in _ORDERING_OPS and scalar is None:
        raise SdkError(
            "BadArgument",
            f"where: {key} compares with a number or a string",
            "use eq or ne for null",
        )
    return index, op, scalar


def _compare[T: (str, float)](op: str, a: T, b: T) -> bool:
    if op == "gte":
        return a >= b
    if op == "gt":
        return a > b
    if op == "lte":
        return a <= b
    return a < b


def _ordered(key: str, cell: CellValue, bound: CellValue, op: str) -> bool:
    if cell is None:
        return False
    if isinstance(cell, str) and isinstance(bound, str):
        return _compare(op, cell, bound)
    if not isinstance(cell, str) and bound is not None and not isinstance(bound, str):
        return _compare(op, float(cell), float(bound))
    raise SdkError(
        "TypeMismatch",
        f"where: {key} compares a {describe(cell)} cell with a {describe(bound)} value",
        "the field holds " + ("text" if isinstance(cell, str) else "numbers"),
    )


def where(env: SdkEnv, x: object, **conditions: object) -> EpisodeSet | Table:
    """Keep the rows that satisfy every ``field__operator=value`` (operators ``eq`` (default),
    ``ne``, ``in``, ``gte``, ``gt``, ``lte``, ``lt``). Order is kept. ``eq``, ``ne`` and ``in`` use
    plain equality (null equals null; ``ne`` keeps nulls); the ordering operators drop nulls."""
    begin(env, "where")
    source = _data_collection("where", "x", x)
    if not conditions:
        raise SdkError(
            "BadArgument", "where needs at least one condition", "for example where(t, n__gte=20)"
        )
    columns = columns_of(source)
    parsed = [(key, *_condition(columns, key, value)) for key, value in conditions.items()]
    keep: list[int] = []
    for position, row in enumerate(data_of(source)):
        ok = True
        for key, index, op, bound in parsed:
            cell = row[index]
            if op == "eq":
                ok = cell == bound
            elif op == "ne":
                ok = cell != bound
            elif op == "in":
                ok = cell in bound  # pyright: ignore[reportOperatorIssue]
            else:
                ok = _ordered(key, cell, bound, op)  # pyright: ignore[reportArgumentType]
            if not ok:
                break
        if ok:
            keep.append(position)
    charge_rows(env, len(keep))
    return source.select(keep, "where")


# ------------------------------------------------------------------------------------ sort
def sort(env: SdkEnv, x: object, key: object, descending: object = False) -> RowCollection:
    """Stable sort by one field or a list of fields (earlier fields dominate), nulls last, ties
    broken by ``episode_id`` (then ``segment_id``). A segment set becomes unclean (NMS runs
    again before it is truncated, counted or shown)."""
    begin(env, "sort")
    source = as_collection("sort", "x", x)
    names = as_str_list("sort", "key", key)
    if not isinstance(descending, bool):
        raise wrong_type("sort", "descending", "true or false", descending)
    columns = columns_of(source)
    indices = [resolve_column("sort", n, columns) for n in names]
    data = data_of(source)
    order = list(range(len(data)))
    tie = [columns.index(c) for c in ("episode_id", "segment_id") if c in columns]
    if tie:
        order.sort(key=lambda p: tuple_order_key(tuple(data[p][i] for i in tie)))
    for col in reversed(indices):
        present = [p for p in order if data[p][col] is not None]
        nulls = [p for p in order if data[p][col] is None]
        present.sort(key=lambda p, c=col: order_key(data[p][c]), reverse=descending)
        order = present + nulls
    charge_rows(env, len(order))
    if isinstance(source, SegmentSet):
        return source.select(order, "sort", nms_clean=False)
    return source.select(order, "sort")


# ------------------------------------------------------------------------------------ take
def take(env: SdkEnv, x: object, n: object) -> RowCollection:
    """The first ``n`` rows (a segment set is NMS-cleaned before it is cut)."""
    begin(env, "take")
    source = as_collection("take", "x", x)
    limit = as_int("take", "n", n, minimum=0, maximum=MAX_ROWS)
    if isinstance(source, SegmentSet):
        source = env.ensure_clean(source)
    keep = list(range(min(limit, len(source))))
    charge_rows(env, len(keep))
    if isinstance(source, SegmentSet):
        return source.select(keep, "take", nms_clean=True)
    return source.select(keep, "take")


# --------------------------------------------------------------------------------- dedupe
def dedupe(env: SdkEnv, x: object, by: object) -> RowCollection:
    """Keep the first row of each distinct value of the field (or tuple of fields) ``by``."""
    begin(env, "dedupe")
    source = as_collection("dedupe", "x", x)
    names = as_str_list("dedupe", "by", by)
    columns = columns_of(source)
    indices = [resolve_column("dedupe", n, columns) for n in names]
    seen: set[tuple[CellValue, ...]] = set()
    keep: list[int] = []
    for position, row in enumerate(data_of(source)):
        k = tuple(row[i] for i in indices)
        if k not in seen:
            seen.add(k)
            keep.append(position)
    charge_rows(env, len(keep))
    return source.select(keep, "dedupe")


# ---------------------------------------------------------------------------------- union
def union(env: SdkEnv, *sets: object) -> RowCollection:
    """The ordered union of sets of one kind: operand order, later duplicates dropped (episodes by
    ``episode_id``, segments by ``segment_id``, table rows by their full content). A union of
    segment sets is unclean."""
    begin(env, "union")
    if not sets:
        raise SdkError("BadArgument", "union needs at least one set")
    colls = [as_collection("union", f"argument {i + 1}", s) for i, s in enumerate(sets)]
    first = colls[0]
    if any(type(c) is not type(first) for c in colls):
        raise SdkError(
            "WrongType",
            "union: all arguments must be of the same kind (episode sets, tables or segment sets)",
            "got " + ", ".join(describe(c) for c in colls),
        )
    if len(colls) == 1:
        return first
    prov = Provenance.merge([c.provenance for c in colls], "union")
    if isinstance(first, EpisodeSet):
        seen_ids: dict[str, None] = {}
        rows: list[Row] = []
        for c in colls:
            assert isinstance(c, EpisodeSet)
            for r in c.rows:
                if str(r.values[0]) not in seen_ids:
                    seen_ids[str(r.values[0])] = None
                    rows.append(r)
        check_row_cap(len(rows), "union")
        charge_rows(env, len(rows))
        return EpisodeSet(tuple(rows), prov)
    if isinstance(first, SegmentSet):
        seen_seg: dict[str, None] = {}
        cands: list[CandidatePayload] = []
        for c in colls:
            assert isinstance(c, SegmentSet)
            for cand in c.candidates:
                if cand.segment_id not in seen_seg:
                    seen_seg[cand.segment_id] = None
                    cands.append(cand)
        check_row_cap(len(cands), "union")
        charge_rows(env, len(cands))
        return SegmentSet.build(cands, nms_clean=False, provenance=prov)
    seen_rows: set[tuple[CellValue, ...]] = set()
    data: list[tuple[CellValue, ...]] = []
    for c in colls:
        assert isinstance(c, Table)
        if c.columns != first.columns:
            raise SdkError(
                "WrongType",
                "union: tables must have the same columns",
                f"{', '.join(first.columns)} versus {', '.join(c.columns)}",
            )
        for d in c.data:
            if d not in seen_rows:
                seen_rows.add(d)
                data.append(d)
    charge_rows(env, len(data))
    return make_table(first.columns, data, prov)
