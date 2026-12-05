"""Exact membership of the list-valued filter field ``mjcf_entities`` (ADR-0021 D-8).

The local index persists entity names only as analysed text (``object_box`` -> ``object box``,
not exact) and exactly inside the zlib document JSON (``doc_z``). Exact membership is therefore
DERIVED, never persisted: at open it is read back from ``doc_z`` (so a legacy index filters
exactly without a rebuild and nothing is written), and every ``feed`` appends to it. The DuckDB
table, the tantivy schema, ``LAYOUT_VERSION``, the sidecar and the manifest are unchanged.

Per entity name the store keeps an append-only array of the ordinals whose document lists it.
Ordinals only grow, so each array is ascending and a published prefix is never mutated (the
snapshot rule of :mod:`.arrays`). Deletes and replacements need no update: a retired ordinal is
hidden by the alive mask of the snapshot, exactly like every other column.

Semantics (``schemas.search.RangeFilter``, ``index.base.IndexBackend.recall``): ``eq: v`` keeps a
document whose list contains ``v``; ``in: [a, b]`` keeps one whose list contains at least one of
them; exact and case-sensitive on whole names; ``gte`` / ``lte`` raise ``ValueError``.
"""

from __future__ import annotations

import json
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import LIST_FILTERABLE_FIELDS, RangeFilter

from .arrays import GrowArray
from .errors import IndexCorruptedError

__all__ = [
    "ENTITY_FIELD",
    "EntityStore",
    "EntityView",
    "check_list_filter",
    "entities_of_blob",
    "entity_conditions",
    "entity_mask",
    "entity_ordinals",
    "is_list_filter",
]

BoolArray = NDArray[np.bool_]
I64Array = NDArray[np.int64]

ENTITY_FIELD: Final[str] = "mjcf_entities"
"""The one list field of the contract (``LIST_FILTERABLE_FIELDS``)."""
if set(LIST_FILTERABLE_FIELDS) != {ENTITY_FIELD}:
    raise RuntimeError("a new list field needs a backend decision")

_EMPTY: Final[I64Array] = np.zeros(0, dtype=np.int64)
_EMPTY.flags.writeable = False


# ------------------------------------------------------------------------------ store and view
@dataclass(frozen=True, slots=True)
class EntityView:
    """Immutable per-snapshot view: entity name -> ascending ordinals (only those ``< n``)."""

    n: int
    ordinals: Mapping[str, I64Array]

    def members(self, name: str) -> I64Array:
        """Ascending ordinals ``< n`` whose document lists ``name`` (alive or not)."""
        found = self.ordinals.get(name)
        if found is None:
            return _EMPTY
        return found[: int(np.searchsorted(found, self.n, side="left"))]


class EntityStore:
    """Writer-owned entity -> ordinals index; :meth:`view` produces the snapshot view."""

    def __init__(self) -> None:
        self._ordinals: dict[str, GrowArray[np.int64]] = {}
        self.size = 0

    def _extend(self, grouped: Mapping[str, Sequence[int]]) -> None:
        for name, ordinals in grouped.items():
            column = self._ordinals.get(name)
            if column is None:
                column = GrowArray(np.int64, capacity=max(16, len(ordinals)))
                self._ordinals[name] = column
            column.extend(np.asarray(ordinals, dtype=np.int64))

    def append(self, lists: Sequence[Sequence[str]]) -> None:
        """Append the entity lists of the next ``len(lists)`` ordinals."""
        base = self.size
        grouped: dict[str, list[int]] = {}
        for i, names in enumerate(lists):
            for name in dict.fromkeys(names):
                grouped.setdefault(name, []).append(base + i)
        self._extend(grouped)
        self.size = base + len(lists)

    def load(self, n: int, grouped: Mapping[str, Sequence[int]]) -> None:
        """Bulk-load ``n`` rows (only into an empty store); each ordinal list ascending, ``< n``."""
        assert self.size == 0 and not self._ordinals
        for name, ordinals in grouped.items():
            arr = np.asarray(ordinals, dtype=np.int64)
            if arr.size and (int(arr[-1]) >= n or bool(np.any(np.diff(arr) <= 0))):
                raise IndexCorruptedError(
                    f"entity ordinals of {name!r} are not ascending in 0..n-1"
                )
        self._extend(grouped)
        self.size = n

    def view(self, n: int) -> EntityView:
        return EntityView(
            n=n,
            ordinals=MappingProxyType({name: c.view() for name, c in self._ordinals.items()}),
        )


# ------------------------------------------------------------------------------ hydration source
def entities_of_blob(blob: bytes) -> tuple[str, ...]:
    """The ``mjcf_entities`` of one stored ``doc_z`` (zlib JSON of the document)."""
    try:
        data: object = json.loads(zlib.decompress(blob))
    except (zlib.error, ValueError) as exc:
        raise IndexCorruptedError(f"unreadable stored document: {type(exc).__name__}") from None
    value: object = (
        cast("dict[str, object]", data).get(ENTITY_FIELD) if isinstance(data, dict) else None
    )
    if isinstance(value, list):
        names = tuple(cast("list[object]", value))
        if all(isinstance(v, str) for v in names):
            return cast("tuple[str, ...]", names)
    raise IndexCorruptedError(f"a stored document has no valid {ENTITY_FIELD!r} list")


# ------------------------------------------------------------------------------ filter semantics
def is_list_filter(f: RangeFilter) -> bool:
    return f.field in LIST_FILTERABLE_FIELDS


def check_list_filter(f: RangeFilter) -> None:
    """``ValueError`` unless ``f`` is a valid list-field filter (also for a filter that bypassed
    the ``RangeFilter`` validator): ``eq`` and / or ``in`` with ``str`` values, no range."""
    if f.field not in LIST_FILTERABLE_FIELDS:
        raise ValueError(f"{f.field!r} is not a list field")
    if f.gte is not None or f.lte is not None:
        raise ValueError(f"{f.field!r} is a list field (string_list); only eq/in are allowed")
    if f.eq is None and f.in_ is None:
        raise ValueError(f"filter on {f.field!r} has no condition (eq or in)")
    values = ([] if f.eq is None else [f.eq]) + list(f.in_ or ())
    for v in values:
        if not isinstance(v, str):
            raise ValueError(f"{f.field!r} needs str values, got {v!r}")


def entity_conditions(f: RangeFilter) -> list[tuple[str, ...]]:
    """The validated conjunction of disjunctions of ``f``: ``eq`` -> ``[(v,)]``, ``in`` ->
    ``[(a, b)]`` (both, if a bypassed filter carries both). An empty ``in`` matches nothing."""
    check_list_filter(f)
    out: list[tuple[str, ...]] = []
    if f.eq is not None:
        assert isinstance(f.eq, str)
        out.append((f.eq,))
    if f.in_ is not None:
        out.append(tuple(dict.fromkeys(str(v) for v in f.in_)))
    return out


def entity_mask(view: EntityView, f: RangeFilter) -> BoolArray:
    """Exact boolean mask (``view.n`` rows) of the documents that satisfy ``f``."""
    mask = np.ones(view.n, dtype=np.bool_)
    for names in entity_conditions(f):
        hit = np.zeros(view.n, dtype=np.bool_)
        for name in names:
            hit[view.members(name)] = True
        mask &= hit
    return mask


def entity_ordinals(view: EntityView, f: RangeFilter) -> I64Array:
    """Ascending unique ordinals ``< view.n`` that satisfy ``f`` (alive or not)."""
    result: I64Array | None = None
    for names in entity_conditions(f):
        parts = [view.members(name) for name in names]
        union = np.unique(np.concatenate(parts)) if parts else _EMPTY
        result = union if result is None else np.intersect1d(result, union, assume_unique=True)
    return _EMPTY if result is None else result.astype(np.int64, copy=False)
