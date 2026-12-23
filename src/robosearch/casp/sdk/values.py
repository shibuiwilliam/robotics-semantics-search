"""Value types of the CaSP SDK (ADR-0024 D-2 "Values", D-4): handles a policy can hold.

Every value is immutable (frozen dataclasses of tuples and JSON scalars), so a policy never aliases
the backing data of a handle and mutation of a returned value is impossible (copy-on-read).
Nothing here reads a store or calls a primitive.

* :class:`Row` -- one named record (an episode, a segment, a table row, a fact sheet). Its
  attributes are its column names.
* :class:`EpisodeSet` -- ordered episode rows with :class:`Provenance` (the primitives that
  produced it, ``exhaustive``, ``capped_at``, notes, shortfalls). Iterating yields :class:`Row`.
* :class:`SegmentSet` -- the payloads a search returned (``CandidatePayload``), the ``nms_clean``
  bit (ADR-0024 D-4; S2 fills it) and the segment rows derived from them.
* :class:`Table` -- named columns and rows of JSON scalars (``None`` is a legal cell: a null group
  key is its own group). :class:`Groups`, :class:`Aggregate` and :class:`CoverageReport` are the
  intermediate values of ``group_by``/``table``/``coverage``.

:data:`ATTRIBUTES` lists, per type, the attribute names a policy may read; :func:`read_attribute`
is the single place that resolves an attribute (no ``getattr`` is needed by an interpreter).
:class:`Row` attributes are dynamic: its static entry lists the known episode, segment, pair and
check column names, and ``read_attribute`` also accepts any column the row actually has.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Final

from robosearch.schemas import (
    EPISODE_FIELDS,
    CandidatePayload,
    CellValue,
    Check,
    Evidence,
    ResultTable,
)

from .errors import SdkError, close_matches, quote

__all__ = [
    "ATTRIBUTES",
    "CHECK_COLUMNS",
    "DYNAMIC_ATTRIBUTE_TYPES",
    "FACT_EXTRA",
    "FACT_FIELDS",
    "ITERABLE_TYPES",
    "MAX_ROWS",
    "SEGMENT_COLUMNS",
    "SEGMENT_SET_COLUMNS",
    "TWIN_COLUMNS",
    "Aggregate",
    "CoverageReport",
    "EpisodeSet",
    "Groups",
    "Provenance",
    "Row",
    "SegmentSet",
    "Table",
    "make_table",
    "read_attribute",
    "read_surface_sha256",
    "segment_row",
]

MAX_ROWS: Final[int] = 20_000
"""Row cap of every set and table (ADR-0024 D-4: 20,000)."""

_MAX_NOTES: Final[int] = 8
_MAX_NOTE_CHARS: Final[int] = 240
_MAX_CHAIN: Final[int] = 16
_IDENT: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

FACT_EXTRA: Final[tuple[str, ...]] = ("n_events", "events")
FACT_FIELDS: Final[tuple[str, ...]] = (*EPISODE_FIELDS, *FACT_EXTRA)
"""Columns of ``facts``: the episode fields plus the number of ordered event tokens and the first
30 of them, space separated (``None`` when the structure was not read or the episode is absent)."""

SEGMENT_COLUMNS: Final[tuple[str, ...]] = (
    "segment_id",
    "episode_id",
    "segment_type",
    "start_sec",
    "end_sec",
    "phase_label",
    "events",
)
"""Columns of ``segments_of``: stored interval in seconds, phase label, ordered event tokens."""

SEGMENT_SET_COLUMNS: Final[tuple[str, ...]] = (*SEGMENT_COLUMNS, "rank")
"""Columns of the rows of a :class:`SegmentSet`: ``rank`` is the 1-based position in the set."""

TWIN_COLUMNS: Final[tuple[str, ...]] = (
    "episode_id",
    "twin_id",
    "axis",
    "episode_value",
    "twin_value",
    "delta",
    "episode_success",
    "twin_success",
)
"""Columns of a set-level ``twins`` table; ``delta`` = ``twin_value - episode_value`` for numeric
axes (``None`` otherwise)."""

CHECK_COLUMNS: Final[tuple[str, ...]] = ("subject_id", "predicate", "passed")


# ---------------------------------------------------------------------------------- provenance
@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a handle came from: the primitives used, whether it is exhaustive, its cap.

    ``exhaustive`` is False once any input came from a capped search; ``capped_at`` is then the
    smallest cap that applied. ``notes`` are short warnings a policy or the generator can read
    (a filter value that matches nothing); ``shortfalls`` list what a selection could not fill.
    """

    primitives: tuple[str, ...] = ()
    exhaustive: bool = True
    capped_at: int | None = None
    notes: tuple[str, ...] = ()
    shortfalls: tuple[str, ...] = ()

    def then(self, primitive: str) -> Provenance:
        if self.primitives and self.primitives[-1] == primitive:
            return self
        chain = (*self.primitives, primitive)[-_MAX_CHAIN:]
        return Provenance(chain, self.exhaustive, self.capped_at, self.notes, self.shortfalls)

    def with_notes(self, *notes: str) -> Provenance:
        merged = list(self.notes)
        for note in notes:
            text = note if len(note) <= _MAX_NOTE_CHARS else note[: _MAX_NOTE_CHARS - 1] + "…"
            if text not in merged:
                merged.append(text)
        return Provenance(
            self.primitives,
            self.exhaustive,
            self.capped_at,
            tuple(merged[:_MAX_NOTES]),
            self.shortfalls,
        )

    def with_shortfalls(self, *shortfalls: str) -> Provenance:
        return Provenance(
            self.primitives,
            self.exhaustive,
            self.capped_at,
            self.notes,
            (*self.shortfalls, *shortfalls)[: _MAX_NOTES * 8],
        )

    @staticmethod
    def merge(items: Sequence[Provenance], primitive: str) -> Provenance:
        """The provenance of a result built from several handles (``union``)."""
        chain: list[str] = []
        notes: list[str] = []
        caps: list[int] = []
        exhaustive = True
        for item in items:
            for name in item.primitives:
                if name not in chain:
                    chain.append(name)
            for note in item.notes:
                if note not in notes:
                    notes.append(note)
            exhaustive = exhaustive and item.exhaustive
            if item.capped_at is not None:
                caps.append(item.capped_at)
        if primitive not in chain:
            chain.append(primitive)
        return Provenance(
            tuple(chain[-_MAX_CHAIN:]),
            exhaustive,
            min(caps) if caps else None,
            tuple(notes[:_MAX_NOTES]),
        )


# ------------------------------------------------------------------------------------------ row
@lru_cache(maxsize=512)
def _column_index(columns: tuple[str, ...]) -> Mapping[str, int]:
    return {name: i for i, name in enumerate(columns)}


@dataclass(frozen=True, slots=True)
class Row:
    """One record: shared ``columns`` and this row's ``values`` (JSON scalars, ``None`` = null)."""

    columns: tuple[str, ...]
    values: tuple[CellValue, ...]

    def has(self, name: str) -> bool:
        return name in _column_index(self.columns)

    def get(self, name: str) -> CellValue:
        """The cell of column ``name``; an unknown column is an ``SdkError`` with close matches."""
        index = _column_index(self.columns).get(name)
        if index is None:
            raise _unknown_column(name, self.columns)
        return self.values[index]

    def as_dict(self) -> dict[str, CellValue]:
        """A fresh dict of the cells (a copy: it never aliases the row)."""
        return dict(zip(self.columns, self.values, strict=True))

    def __len__(self) -> int:
        return len(self.columns)

    def __bool__(self) -> bool:
        return len(self.columns) > 0

    def __getitem__(self, name: str) -> CellValue:
        return self.get(name)


def _unknown_column(name: str, columns: Sequence[str]) -> SdkError:
    close = close_matches(name, columns)
    hint = (
        f"did you mean {', '.join(close)}? " if close else ""
    ) + f"columns: {', '.join(columns)}"
    return SdkError("UnknownField", f"no column {quote(name)}", hint)


# ---------------------------------------------------------------------------------- episode set
@dataclass(frozen=True, slots=True)
class EpisodeSet:
    """Ordered episode rows (columns :data:`~robosearch.schemas.EPISODE_FIELDS`) with provenance."""

    rows: tuple[Row, ...]
    provenance: Provenance

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(str(row.values[0]) for row in self.rows)

    def select(self, indices: Sequence[int], primitive: str) -> EpisodeSet:
        return EpisodeSet(tuple(self.rows[i] for i in indices), self.provenance.then(primitive))

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)

    def __getitem__(self, index: int) -> Row:
        return self.rows[index]


# --------------------------------------------------------------------------------- segment set
def segment_row(candidate: CandidatePayload, rank: int) -> Row:
    """The row of one searched segment: stored interval (seconds), phase, event tokens, rank."""
    seg = candidate.segment
    return Row(
        SEGMENT_SET_COLUMNS,
        (
            seg.segment_id,
            seg.episode_id,
            seg.segment_type.value,
            float(seg.start_sec),
            float(seg.end_sec),
            None if seg.phase_label is None else seg.phase_label.value,
            seg.event_sequence_tokens,
            rank,
        ),
    )


@dataclass(frozen=True, slots=True)
class SegmentSet:
    """Segments returned by the orchestrator (the payloads, not bare ids) and the NMS bit.

    ``nms_clean`` is True for a set that came out of the orchestrator (Temporal IoU NMS has run);
    ``union``, ``sort`` and the like produce an unclean set, and every truncating, counting,
    presenting or emitting operation runs NMS first (ADR-0024 D-4, invariant 7). ``rows`` are
    derived from ``candidates`` (same order); build one with :meth:`build`.
    """

    candidates: tuple[CandidatePayload, ...]
    rows: tuple[Row, ...]
    nms_clean: bool
    provenance: Provenance

    @classmethod
    def build(
        cls, candidates: Sequence[CandidatePayload], *, nms_clean: bool, provenance: Provenance
    ) -> SegmentSet:
        cands = tuple(candidates)
        rows = tuple(segment_row(c, i + 1) for i, c in enumerate(cands))
        return cls(cands, rows, nms_clean, provenance)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(c.segment_id for c in self.candidates)

    @property
    def episode_ids(self) -> tuple[str, ...]:
        """Distinct episode ids in order of first appearance."""
        seen: dict[str, None] = {}
        for c in self.candidates:
            seen.setdefault(c.segment.episode_id, None)
        return tuple(seen)

    def select(
        self, indices: Sequence[int], primitive: str, *, nms_clean: bool | None = None
    ) -> SegmentSet:
        """A new set of the items at ``indices`` (ranks are recomputed)."""
        cands = tuple(self.candidates[i] for i in indices)
        return SegmentSet.build(
            cands,
            nms_clean=self.nms_clean if nms_clean is None else nms_clean,
            provenance=self.provenance.then(primitive),
        )

    def __len__(self) -> int:
        return len(self.candidates)

    def __iter__(self) -> Iterator[Row]:
        return iter(self.rows)

    def __getitem__(self, index: int) -> Row:
        return self.rows[index]


# ------------------------------------------------------------------------------------- table
@dataclass(frozen=True, slots=True)
class Table:
    """Named columns and rows of JSON scalars. Iterating yields :class:`Row`."""

    columns: tuple[str, ...]
    data: tuple[tuple[CellValue, ...], ...]
    provenance: Provenance

    @property
    def rows(self) -> tuple[Row, ...]:
        return tuple(Row(self.columns, d) for d in self.data)

    def column(self, name: str) -> tuple[CellValue, ...]:
        if name not in self.columns:
            raise _unknown_column(name, self.columns)
        i = self.columns.index(name)
        return tuple(d[i] for d in self.data)

    def select(self, indices: Sequence[int], primitive: str) -> Table:
        return Table(
            self.columns, tuple(self.data[i] for i in indices), self.provenance.then(primitive)
        )

    def to_result_table(self) -> ResultTable:
        """The ``ResultTable`` of the schema (what ``ctx.result(table=...)`` stores)."""
        return ResultTable(columns=self.columns, rows=self.data)

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self) -> Iterator[Row]:
        columns = self.columns
        return (Row(columns, d) for d in self.data)

    def __getitem__(self, index: int) -> Row:
        return Row(self.columns, self.data[index])


def make_table(
    columns: Sequence[str],
    data: Sequence[Sequence[CellValue]],
    provenance: Provenance,
) -> Table:
    """A validated table: unique snake-case column names, equal-width rows, finite numbers."""
    cols = tuple(columns)
    if not cols:
        raise SdkError("BadTable", "a table needs at least one column")
    if len(set(cols)) != len(cols):
        raise SdkError("BadTable", "column names must be unique", f"columns: {', '.join(cols)}")
    for name in cols:
        if not _IDENT.fullmatch(name):
            raise SdkError(
                "BadColumnName",
                f"column name {quote(name)} is not lower snake case",
                "use [a-z][a-z0-9_]*",
            )
    if len(data) > MAX_ROWS:
        raise SdkError(
            "RowCap",
            f"a table has at most {MAX_ROWS} rows, this one would have {len(data)}",
            "narrow the input with where() or take()",
        )
    rows = tuple(tuple(r) for r in data)
    width = len(cols)
    for r in rows:
        if len(r) != width:
            raise SdkError("BadTable", "every row needs one cell per column")
        for cell in r:
            if isinstance(cell, float) and not math.isfinite(cell):
                raise SdkError("NonFinite", "a table cell is not a finite number")
    return Table(cols, rows, provenance)


# ------------------------------------------------------------------------- intermediate values
@dataclass(frozen=True, slots=True)
class Aggregate:
    """An aggregate to compute per group in ``table``: ``count``, ``count_where``, ``rate``,
    ``mean`` or ``median`` over ``field`` (``value`` is the comparison value of ``count_where``)."""

    kind: str
    field: str | None = None
    value: CellValue = None


@dataclass(frozen=True, slots=True)
class Groups:
    """The result of ``group_by``: ``source`` rows partitioned by ``key_names`` (the names the
    policy used; the output columns). ``members`` maps each key tuple (sorted, null last) to the
    row indices of ``source``. A null key cell is its own group."""

    source: EpisodeSet | Table
    key_names: tuple[str, ...]
    key_indices: tuple[int, ...]
    members: tuple[tuple[tuple[CellValue, ...], tuple[int, ...]], ...]

    def __len__(self) -> int:
        return len(self.members)


@dataclass(frozen=True, slots=True)
class CoverageReport:
    """Exact bucket counts of ``coverage``: ``missing`` lists the buckets below their target (one
    short text each, a policy can pass it as ``unresolved``); ``table`` holds every bucket."""

    table: Table
    missing: tuple[str, ...]
    satisfied: bool
    total: int


# ------------------------------------------------------------------------------- attributes
ATTRIBUTES: Final[Mapping[type, frozenset[str]]] = {
    Row: frozenset({*FACT_FIELDS, *SEGMENT_SET_COLUMNS, *TWIN_COLUMNS, *CHECK_COLUMNS}),
    EpisodeSet: frozenset({"rows", "ids", "exhaustive", "capped_at", "notes", "shortfalls"}),
    SegmentSet: frozenset(
        {"rows", "ids", "episode_ids", "exhaustive", "capped_at", "nms_clean", "notes"}
    ),
    Table: frozenset({"rows", "columns", "exhaustive", "capped_at", "notes"}),
    Groups: frozenset({"keys", "size"}),
    Aggregate: frozenset({"kind", "field"}),
    CoverageReport: frozenset({"missing", "satisfied", "table", "total"}),
    Check: frozenset({"predicate", "subject_id", "passed"}),
    Evidence: frozenset({"evidence_id", "claim", "contradicted"}),
}
"""Per type, the attribute names a policy may read. ``Row`` is dynamic: any column of the row is
readable too (:data:`DYNAMIC_ATTRIBUTE_TYPES`); a name starting with ``_`` is never readable."""

DYNAMIC_ATTRIBUTE_TYPES: Final[frozenset[type]] = frozenset({Row})

ITERABLE_TYPES: Final[frozenset[type]] = frozenset({EpisodeSet, SegmentSet, Table})
"""The handle types a policy may iterate or index by position (they yield :class:`Row`). Every
other handle (``Check``, ``Evidence``, ``Row``, ...) is readable only through :data:`ATTRIBUTES`:
iterating a pydantic model would otherwise return all its fields, bypassing the allow-list."""


def read_surface_sha256() -> str:
    """sha256 of what a policy can read off a handle: per type its name, the sorted attribute
    names, whether it is iterable and whether its attributes are dynamic.

    NOT part of ``registry_sha256`` nor of ``interpreter_version()`` (their frozen pins must not
    move silently): a change of :data:`ATTRIBUTES` or :data:`ITERABLE_TYPES` changes this digest
    only. Wiring it into a pin is a new-partition matter (CLAUDE.md 9.2, CaSP rule).
    """
    view = [
        [
            t.__name__,
            sorted(names),
            t in ITERABLE_TYPES,
            t in DYNAMIC_ATTRIBUTE_TYPES,
        ]
        for t, names in sorted(ATTRIBUTES.items(), key=lambda item: item[0].__name__)
    ]
    text = json.dumps(view, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_attribute(obj: object, name: str) -> object:
    """The value of attribute ``name`` of a handle, or an ``SdkError`` (unknown name).

    Containers are returned as tuples of immutable values, so the caller cannot alias or change
    the handle (copy-on-read).
    """
    if name.startswith("_"):
        raise SdkError("ForbiddenAttribute", "names starting with an underscore are not readable")
    if isinstance(obj, Row):
        if obj.has(name):
            return obj.get(name)
        raise _unknown_column(name, obj.columns)
    allowed = ATTRIBUTES.get(type(obj))
    if allowed is None:
        raise SdkError("NoAttributes", f"a {type(obj).__name__} has no readable attributes")
    if name not in allowed:
        close = close_matches(name, sorted(allowed))
        hint = (
            (f"did you mean {', '.join(close)}? " if close else "")
            + "readable: "
            + ", ".join(sorted(allowed))
        )
        raise SdkError(
            "UnknownAttribute", f"{type(obj).__name__} has no attribute {quote(name)}", hint
        )
    return _attribute(obj, name)


def _attribute(obj: object, name: str) -> object:
    if isinstance(obj, EpisodeSet):
        if name == "rows":
            return obj.rows
        if name == "ids":
            return obj.ids
        return _provenance_attribute(obj.provenance, name)
    if isinstance(obj, SegmentSet):
        if name == "rows":
            return obj.rows
        if name == "ids":
            return obj.ids
        if name == "episode_ids":
            return obj.episode_ids
        if name == "nms_clean":
            return obj.nms_clean
        return _provenance_attribute(obj.provenance, name)
    if isinstance(obj, Table):
        if name == "rows":
            return obj.rows
        if name == "columns":
            return obj.columns
        return _provenance_attribute(obj.provenance, name)
    if isinstance(obj, Groups):
        return obj.key_names if name == "keys" else len(obj.members)
    if isinstance(obj, Aggregate):
        return obj.kind if name == "kind" else obj.field
    if isinstance(obj, CoverageReport):
        if name == "missing":
            return obj.missing
        if name == "satisfied":
            return obj.satisfied
        if name == "table":
            return obj.table
        return obj.total
    if isinstance(obj, Check):
        if name == "predicate":
            return obj.predicate
        if name == "subject_id":
            return obj.subject_id
        return obj.passed
    if isinstance(obj, Evidence):
        if name == "evidence_id":
            return obj.evidence_id
        if name == "claim":
            return obj.claim
        return obj.contradicted
    raise SdkError("NoAttributes", f"a {type(obj).__name__} has no readable attributes")


def _provenance_attribute(prov: Provenance, name: str) -> object:
    if name == "exhaustive":
        return prov.exhaustive
    if name == "capped_at":
        return prov.capped_at
    if name == "notes":
        return prov.notes
    if name == "shortfalls":
        return prov.shortfalls
    raise SdkError("UnknownAttribute", f"no attribute {quote(name)}")
