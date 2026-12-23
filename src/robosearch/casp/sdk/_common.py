"""Shared helpers of the SDK primitives: charging, column resolution, argument coercion, ordering.

Private to ``casp/sdk``. Every helper raises :class:`~.errors.SdkError` with a close-match hint on
a bad argument; none of them reads a store.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Final, cast

from robosearch.schemas import EPISODE_FIELDS, CellValue

from .env import PRIMITIVE_COST_CLASS, SdkEnv
from .errors import SdkError, close_matches, describe, quote
from .values import (
    MAX_ROWS,
    SEGMENT_SET_COLUMNS,
    EpisodeSet,
    Row,
    SegmentSet,
    Table,
)

FIELD_ALIASES: Final[Mapping[str, str]] = {
    "target_object": "shape",
    "material_class": "material",
    "controller_style": "style",
}
"""Names of ``controller_params`` entries that may be used where a field is named (``group_by``,
``where``, ``sort``, aggregates, ``quota_select``, ``coverage``): they resolve to the episode
fields ``shape``, ``material`` and ``style``. The output column keeps the name the policy used."""

MAX_KEYS: Final[int] = 8
MAX_LIST: Final[int] = 10_000

RowCollection = EpisodeSet | Table | SegmentSet


def begin(env: SdkEnv, primitive: str) -> None:
    """Deadline check and the call charge of ``primitive`` (before any work)."""
    env.meter.check_deadline()
    env.meter.charge_call(PRIMITIVE_COST_CLASS[primitive])


def charge_rows(env: SdkEnv, n: int) -> None:
    env.meter.charge_rows(n)


def check_row_cap(n: int, what: str) -> None:
    if n > MAX_ROWS:
        raise SdkError(
            "RowCap",
            f"{what} would have {n} rows, the cap is {MAX_ROWS}",
            "narrow the input with where() or take()",
        )


# ------------------------------------------------------------------------------- type checks
def wrong_type(primitive: str, param: str, expected: str, got: object) -> SdkError:
    return SdkError(
        "WrongType", f"{primitive}: {param} must be {expected}, got {describe(got)}", None
    )


def as_collection(primitive: str, param: str, value: object) -> RowCollection:
    if isinstance(value, EpisodeSet | Table | SegmentSet):
        return value
    raise wrong_type(primitive, param, "an episode set, a table or a segment set", value)


def as_int(
    primitive: str,
    param: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise wrong_type(primitive, param, "an integer", value)
    if minimum is not None and value < minimum:
        raise SdkError("OutOfRange", f"{primitive}: {param} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise SdkError("OutOfRange", f"{primitive}: {param} must be at most {maximum}")
    return value


def as_items(value: object) -> list[object] | None:
    """The elements of a list, tuple or set (a fresh list), or ``None`` for any other value."""
    if isinstance(value, list | tuple | set | frozenset):
        return list(cast("Iterable[object]", value))
    return None


def _ordered_items(value: object) -> list[object] | None:
    """The elements of a list or tuple (order is meaningful), ``None`` for sets and the rest."""
    if isinstance(value, list | tuple):
        return list(cast("Iterable[object]", value))
    return None


def as_str(primitive: str, param: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise wrong_type(primitive, param, "a non-empty string", value)
    return value


def as_bool(primitive: str, param: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise wrong_type(primitive, param, "true or false", value)
    return value


def as_str_list(primitive: str, param: str, value: object, *, limit: int = MAX_KEYS) -> list[str]:
    """A non-empty list of strings from a string or a list/tuple of strings."""
    if isinstance(value, str):
        items: list[object] = [value]
    else:
        listed = _ordered_items(value)
        if listed is None:
            raise wrong_type(primitive, param, "a string or a list of strings", value)
        items = listed
    if not items or len(items) > limit:
        raise SdkError("BadArgument", f"{primitive}: {param} needs 1 to {limit} names")
    out: list[str] = []
    for item in items:
        out.append(as_str(primitive, param, item))
    return out


def as_scalar(primitive: str, param: str, value: object) -> CellValue:
    if value is None or isinstance(value, str | bool | int | float):
        return value
    raise wrong_type(primitive, param, "a string, number, boolean or null", value)


def as_scalar_list(primitive: str, param: str, value: object) -> list[CellValue]:
    items = as_items(value)
    if items is None:
        raise wrong_type(primitive, param, "a list of values", value)
    if len(items) > MAX_LIST:
        raise SdkError("BadArgument", f"{primitive}: {param} has more than {MAX_LIST} values")
    return [as_scalar(primitive, param, v) for v in items]


# ----------------------------------------------------------------------- columns and fields
def columns_of(x: RowCollection) -> tuple[str, ...]:
    if isinstance(x, EpisodeSet):
        return EPISODE_FIELDS
    if isinstance(x, SegmentSet):
        return SEGMENT_SET_COLUMNS
    return x.columns


def data_of(x: RowCollection) -> list[tuple[CellValue, ...]]:
    """The row values of a collection as plain tuples (a fresh list)."""
    if isinstance(x, Table):
        return list(x.data)
    return [r.values for r in x.rows]


def resolve_column(primitive: str, name: str, columns: Sequence[str]) -> int:
    """The index of column ``name`` (an alias such as ``target_object`` resolves to ``shape``)."""
    if name in columns:
        return columns.index(name)
    alias = FIELD_ALIASES.get(name)
    if alias is not None and alias in columns:
        return columns.index(alias)
    candidates = [*columns, *(a for a, c in FIELD_ALIASES.items() if c in columns)]
    close = close_matches(name, candidates)
    hint = (f"did you mean {', '.join(close)}? " if close else "") + f"fields: {', '.join(columns)}"
    raise SdkError("UnknownField", f"{primitive}: no field {quote(name)}", hint)


# -------------------------------------------------------------------------------- ordering
def order_key(cell: CellValue) -> tuple[int, float, str]:
    """A total order over cells: numbers (and booleans), then strings, then null (last)."""
    if cell is None:
        return (2, 0.0, "")
    if isinstance(cell, str):
        return (1, 0.0, cell)
    return (0, float(cell), "")


def tuple_order_key(cells: tuple[CellValue, ...]) -> tuple[tuple[int, float, str], ...]:
    return tuple(order_key(c) for c in cells)


# ----------------------------------------------------------------------- subject extraction
def episode_id_of(value: object) -> str | None:
    """The episode id of a row with an ``episode_id`` column, or of a string; else ``None``."""
    if isinstance(value, str):
        return value or None
    if isinstance(value, Row) and value.has("episode_id"):
        cell = value.get("episode_id")
        return cell if isinstance(cell, str) and cell else None
    return None


def episode_ids_of(
    primitive: str, param: str, value: object, *, column: str | None = None
) -> list[str]:
    """The distinct episode ids of an episode set, table, segment set, row or id (order kept).

    ``column`` names the id column of a table (default ``episode_id``).
    """
    name = column or "episode_id"
    ids: dict[str, None] = {}
    if isinstance(value, EpisodeSet):
        for r in value.rows:
            ids.setdefault(str(r.values[0]), None)
    elif isinstance(value, SegmentSet):
        for eid in value.episode_ids:
            ids.setdefault(eid, None)
    elif isinstance(value, Table):
        i = resolve_column(primitive, name, value.columns)
        for d in value.data:
            cell = d[i]
            if isinstance(cell, str) and cell:
                ids.setdefault(cell, None)
    else:
        one = episode_id_of(value)
        if one is None:
            raise wrong_type(
                primitive, param, "an episode (row or id), an episode set or a table", value
            )
        ids.setdefault(one, None)
    return list(ids)


def is_single(value: object) -> bool:
    """True for a single subject (a row or an id string), False for a collection."""
    return isinstance(value, Row | str)


def unique_names(primitive: str, names: Sequence[str], what: str) -> None:
    if len(set(names)) != len(names):
        raise SdkError("BadArgument", f"{primitive}: {what} must be distinct")
