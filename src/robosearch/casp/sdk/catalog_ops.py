"""Catalog-side primitives: ``episodes``, ``twins``, ``facts``, ``segments_of``, ``episode_of``.

Episode-level reads are served from the run-scoped snapshot (exhaustive, no search cap); segment
structure comes from the ``StructureReader`` through the per-run cache. A lookup of something
absent returns an empty value, never an error (ADR-0024 D-13 flag 4).
"""

from __future__ import annotations

from typing import Final

from robosearch.schemas import (
    EPISODE_FIELDS,
    EPISODE_OUTCOMES,
    TWINS_AXIS_TASK_TYPES,
    TWINS_OUTCOMES,
    TWINS_VARY_AXES,
    CellValue,
    FailureMode,
    SegmentType,
)

from ._common import (
    as_bool,
    as_items,
    as_str,
    begin,
    charge_rows,
    check_row_cap,
    episode_id_of,
    episode_ids_of,
    is_single,
    wrong_type,
)
from .env import MAX_EVENTS_IN_FACTS, SdkEnv
from .errors import SdkError, close_matches, quote, unknown_name
from .values import (
    FACT_FIELDS,
    SEGMENT_COLUMNS,
    TWIN_COLUMNS,
    EpisodeSet,
    Provenance,
    Row,
    SegmentSet,
    Table,
    make_table,
)

__all__ = ["episode_of", "episodes", "facts", "segments_of", "twins"]

_COL: Final[dict[str, int]] = {name: i for i, name in enumerate(EPISODE_FIELDS)}
_AXIS_COLUMN: Final[dict[str, str]] = {
    "robot_model": "robot_model",
    "surface_friction": "surface_friction",
    "object_mass_kg": "object_mass_kg",
    "target_object": "shape",
    "controller_style": "style",
}
_STRING_FILTERS: Final[tuple[tuple[str, str], ...]] = (
    ("task_type", "task_type"),
    ("robot_model", "robot_model"),
    ("shape", "shape"),
    ("material", "material"),
    ("style", "style"),
    ("failure_mode", "failure_mode"),
    ("family", "variation_family_id"),
)


def _base_provenance(x: object) -> Provenance:
    if isinstance(x, EpisodeSet | Table | SegmentSet):
        return x.provenance
    return Provenance()


def _absent_row(columns: tuple[str, ...], episode_id: str | None) -> Row:
    values: list[CellValue] = [None] * len(columns)
    if episode_id is not None and "episode_id" in columns:
        values[columns.index("episode_id")] = episode_id
    return Row(columns, tuple(values))


# ------------------------------------------------------------------------------- episodes
def _string_values(name: str, value: object) -> frozenset[str]:
    if isinstance(value, str):
        return frozenset({value})
    items = as_items(value)
    if items is None or not all(isinstance(v, str) for v in items):
        raise wrong_type("episodes", name, "a string or a list of strings", value)
    return frozenset(str(v) for v in items)


def episodes(
    env: SdkEnv,
    *,
    task_type: object = None,
    robot_model: object = None,
    shape: object = None,
    material: object = None,
    style: object = None,
    outcome: object = None,
    failure_mode: object = None,
    rendered: object = None,
    family: object = None,
    in_family: object = None,
) -> EpisodeSet:
    """Exhaustive filter of the run's episodes (equality, or any of a list, per filter; ANDed).

    ``outcome`` is ``any``, ``success`` or ``failure``; ``in_family`` keeps (true) or drops (false)
    the episodes that belong to a variation family. A value that matches no episode is not an
    error: the set is empty and a note says so.
    """
    begin(env, "episodes")
    raw: dict[str, object] = {
        "task_type": task_type,
        "robot_model": robot_model,
        "shape": shape,
        "material": material,
        "style": style,
        "failure_mode": failure_mode,
        "family": family,
    }
    snapshot = env.snapshot
    notes: list[str] = []
    conds: list[tuple[int, frozenset[str]]] = []
    for name, column in _STRING_FILTERS:
        value = raw[name]
        if value is None:
            continue
        wanted = _string_values(name, value)
        if name == "failure_mode":
            valid = [m.value for m in FailureMode]
            for v in sorted(wanted):
                if v not in valid:
                    raise unknown_name("failure mode", v, valid, code="UnknownValue")
        elif name != "family":
            known = snapshot.distinct(column)
            for v in sorted(wanted - set(known)):
                close = close_matches(v, known)
                hint = f" (close: {', '.join(close)})" if close else ""
                notes.append(f"{name}={quote(v)} matches no episode{hint}")
        conds.append((_COL[column], wanted))
    success: bool | None = None
    if outcome is not None:
        text = as_str("episodes", "outcome", outcome)
        if text not in EPISODE_OUTCOMES:
            raise unknown_name("outcome", text, EPISODE_OUTCOMES, code="UnknownValue")
        success = None if text == "any" else text == "success"
    want_rendered = None if rendered is None else as_bool("episodes", "rendered", rendered)
    want_family = None if in_family is None else as_bool("episodes", "in_family", in_family)
    i_success = _COL["task_success"]
    i_rendered = _COL["rendered"]
    i_in_family = _COL["in_family"]
    kept: list[Row] = []
    for row in snapshot.rows:
        v = row.values
        if success is not None and v[i_success] is not success:
            continue
        if want_rendered is not None and v[i_rendered] is not want_rendered:
            continue
        if want_family is not None and v[i_in_family] is not want_family:
            continue
        if any(v[i] not in wanted for i, wanted in conds):
            continue
        kept.append(row)
    charge_rows(env, len(kept))
    prov = Provenance(("episodes",), exhaustive=True).with_notes(*notes)
    return EpisodeSet(tuple(kept), prov)


# --------------------------------------------------------------------------------- twins
def twins(
    env: SdkEnv, episode: object, vary: object, outcome: object = "any"
) -> EpisodeSet | Table:
    """Other members of the variation family of an episode that differ on one axis.

    ``vary`` must be the family's axis, else the result is empty (the axis does not exist for
    the episode's scenario). ``outcome`` is relative to the anchor (``same``, ``opposite``) or
    absolute (``success``, ``failure``) or ``any``. One episode gives an :class:`EpisodeSet` of
    twins; a set (or a table with an ``episode_id`` column) gives a :class:`Table` of
    ``(episode, twin)`` pairs with the axis values and ``delta = twin - episode``.
    """
    begin(env, "twins")
    axis = as_str("twins", "vary", vary)
    if axis not in TWINS_VARY_AXES:
        raise unknown_name("axis", axis, TWINS_VARY_AXES, code="UnknownValue")
    relation = as_str("twins", "outcome", outcome)
    if relation not in TWINS_OUTCOMES:
        raise unknown_name("outcome", relation, TWINS_OUTCOMES, code="UnknownValue")
    ids = episode_ids_of("twins", "episode", episode)
    snapshot = env.snapshot
    i_success = _COL["task_success"]
    i_family = _COL["variation_family_id"]
    i_axis = _COL["variation_axis"]
    i_value = _COL[_AXIS_COLUMN[axis]]
    found: list[tuple[Row, Row]] = []
    for eid in ids:
        index = snapshot.by_id.get(eid)
        if index is None:
            continue
        anchor = snapshot.rows[index]
        fid = anchor.values[i_family]
        if not isinstance(fid, str) or anchor.values[i_axis] != axis:
            continue
        for j in snapshot.families.get(fid, ()):
            if j == index:
                continue
            twin = snapshot.rows[j]
            same = twin.values[i_success] is anchor.values[i_success]
            if (
                (relation == "same" and not same)
                or (relation == "opposite" and same)
                or (relation == "success" and twin.values[i_success] is not True)
                or (relation == "failure" and twin.values[i_success] is not False)
            ):
                continue
            found.append((anchor, twin))
    prov = _base_provenance(episode).then("twins")
    if not found and ids:
        census = TWINS_AXIS_TASK_TYPES.get(axis, ())
        prov = prov.with_notes(
            f"no twin on axis {axis}: families on this axis exist for task types "
            f"{', '.join(census) or 'none'} (census of bench-diverse)"
        )
    if is_single(episode):
        seen: dict[str, Row] = {}
        for _, twin in found:
            seen.setdefault(str(twin.values[0]), twin)
        charge_rows(env, len(seen))
        return EpisodeSet(tuple(seen.values()), prov)
    check_row_cap(len(found), "twins")
    data: list[tuple[CellValue, ...]] = []
    for anchor, twin in found:
        a, t = anchor.values[i_value], twin.values[i_value]
        delta: float | None = None
        if (
            isinstance(a, int | float)
            and isinstance(t, int | float)
            and not isinstance(a, bool)
            and not isinstance(t, bool)
        ):
            delta = float(t) - float(a)
        data.append(
            (
                anchor.values[0],
                twin.values[0],
                axis,
                a,
                t,
                delta,
                anchor.values[i_success],
                twin.values[i_success],
            )
        )
    charge_rows(env, len(data))
    return make_table(TWIN_COLUMNS, data, prov)


# --------------------------------------------------------------------------------- facts
def facts(env: SdkEnv, x: object, events: object = None) -> Row | Table:
    """The fact sheet of an episode: its fields plus ``n_events`` and the first 30 ordered event
    tokens (``events``, space separated). Absent episode: a row of nulls (never an error).

    One episode (row or id) gives a :class:`Row` and reads the event tokens; a set or table gives
    a :class:`Table` and reads them only with ``events=True`` (a structure read per episode).
    """
    begin(env, "facts")
    single = is_single(x)
    read_events = single if events is None else as_bool("facts", "events", events)
    ids = episode_ids_of("facts", "x", x)
    rows: list[tuple[CellValue, ...]] = []
    for eid in ids:
        base = env.snapshot.row(eid)
        if base is None:
            rows.append(_absent_row(FACT_FIELDS, eid).values)
            continue
        if read_events:
            tokens = env.structure.get(eid).events
            rows.append((*base.values, len(tokens), " ".join(tokens[:MAX_EVENTS_IN_FACTS])))
        else:
            rows.append((*base.values, None, None))
    if single:
        charge_rows(env, 1)
        return Row(FACT_FIELDS, rows[0])
    check_row_cap(len(rows), "facts")
    charge_rows(env, len(rows))
    return make_table(FACT_FIELDS, rows, _base_provenance(x).then("facts"))


# ---------------------------------------------------------------------------- segments_of
def segments_of(env: SdkEnv, episode: object, types: object = None) -> Table:
    """Structure rows of the segments of an episode (or of every episode of a set), by start time.

    Columns: ``segment_id, episode_id, segment_type, start_sec, end_sec, phase_label, events``
    (stored seconds, event tokens in order). These are structure data, never a ranking: a segment
    reaches a result only through a search. ``types`` keeps ``sliding_2s``, ``sliding_6s`` or
    ``event_phase`` segments. An unknown episode gives no rows.
    """
    begin(env, "segments_of")
    wanted: frozenset[str] | None = None
    if types is not None:
        values = [types] if isinstance(types, str) else as_items(types)
        if values is None:
            raise wrong_type("segments_of", "types", "a string or a list of strings", types)
        valid = [t.value for t in SegmentType]
        chosen: set[str] = set()
        for t in values:
            name = as_str("segments_of", "types", t)
            if name not in valid:
                raise unknown_name("segment type", name, valid, code="UnknownValue")
            chosen.add(name)
        wanted = frozenset(chosen)
    ids = episode_ids_of("segments_of", "episode", episode)
    i_type = SEGMENT_COLUMNS.index("segment_type")
    data: list[tuple[CellValue, ...]] = []
    for eid in ids:
        for seg in env.structure.get(eid).segment_rows:
            if wanted is None or seg[i_type] in wanted:
                data.append(seg)
        check_row_cap(len(data), "segments_of")
    charge_rows(env, len(data))
    return make_table(SEGMENT_COLUMNS, data, _base_provenance(episode).then("segments_of"))


# ----------------------------------------------------------------------------- episode_of
def _episode_from_text(text: str) -> str:
    """The episode id of a segment id ``<episode_id>:<type>:<ordinal>`` (or of an episode id)."""
    return text.split(":", 1)[0]


def episode_of(env: SdkEnv, segment: object) -> Row | EpisodeSet:
    """The episode of a segment: a segment row or id gives its episode row, a set of segments
    (a search result) gives the distinct episodes as an :class:`EpisodeSet`.

    An episode that is not in the run's snapshot gives a row of nulls with the id (never an error).
    """
    begin(env, "episode_of")
    if isinstance(segment, str):
        eid = _episode_from_text(as_str("episode_of", "segment", segment))
        found = env.snapshot.row(eid)
        charge_rows(env, 1)
        return found if found is not None else _absent_row(EPISODE_FIELDS, eid)
    if isinstance(segment, Row):
        raw = episode_id_of(segment)
        if raw is None:
            raise SdkError(
                "WrongType",
                "episode_of: the row has no episode_id column",
                "pass a segment row (from a search or segments_of) or a segment id",
            )
        found = env.snapshot.row(raw)
        charge_rows(env, 1)
        return found if found is not None else _absent_row(EPISODE_FIELDS, raw)
    if isinstance(segment, SegmentSet | Table | EpisodeSet):
        ids = episode_ids_of("episode_of", "segment", segment)
        rows: list[Row] = []
        missing = 0
        for eid in ids:
            row = env.snapshot.row(eid)
            if row is None:
                missing += 1
            else:
                rows.append(row)
        prov = segment.provenance.then("episode_of")
        if missing:
            prov = prov.with_notes(f"{missing} episode(s) are not in the run's episode snapshot")
        charge_rows(env, len(rows))
        return EpisodeSet(tuple(rows), prov)
    raise wrong_type(
        "episode_of", "segment", "a segment row, a segment id or a segment set", segment
    )
