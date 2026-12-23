"""Deterministic verification: ``check`` and ``evidence`` (ADR-0024 D-8, D-13a).

Predicates are evaluated from stored facts only (the episode's outcome and failure mode, its
ordered event tokens): no model, no re-simulation. ``has_events`` has two readings:

* **without** ``max_gap`` (the episode-level reading): the tokens occur as an ordered subsequence
  of the concatenated ``event_phase`` tokens of the episode in ``start_sec`` order; other events
  may lie between them and **no time window is checked** (the stored tokens carry no times);
* **with** ``max_gap`` (the segment-level reading of ``EventQuery``): some stored segment of the
  episode (or the given segment) contains the tokens with at most ``max_gap`` intervening tokens
  between each adjacent pair; ``max_gap`` counts tokens, it has no time unit.

A check on something absent (an unknown episode) is simply false; it never raises.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from pydantic import JsonValue

from robosearch.schemas import (
    CHECK_PREDICATES,
    EPISODE_FIELDS,
    CellValue,
    Check,
    Evidence,
    EvidenceSubject,
    FailureMode,
    PhysicsEventType,
)

from ._common import (
    as_bool,
    as_int,
    as_items,
    as_str,
    begin,
    charge_rows,
    check_row_cap,
    episode_id_of,
    is_single,
    resolve_column,
    wrong_type,
)
from .env import SdkEnv
from .errors import SdkError, describe, unknown_name
from .values import CHECK_COLUMNS, EpisodeSet, Row, SegmentSet, Table, make_table

__all__ = ["check", "evidence", "ordered_subsequence", "phrase_match"]

_MAX_TOKENS: Final[int] = 12
_MAX_FACTS: Final[int] = 40
_I_SUCCESS: Final[int] = EPISODE_FIELDS.index("task_success")
_I_FAILURE: Final[int] = EPISODE_FIELDS.index("failure_mode")


# ------------------------------------------------------------------------- token matching
def ordered_subsequence(query: Sequence[str], doc: Sequence[str]) -> bool:
    """True if ``query`` occurs in ``doc`` in order, other tokens allowed in between."""
    if not query:
        return False
    position = 0
    for token in doc:
        if token == query[position]:
            position += 1
            if position == len(query):
                return True
    return False


def _ordered_phrase(query: Sequence[str], doc: Sequence[str], max_gap: int) -> bool:
    positions: dict[str, list[int]] = {}
    for p, token in enumerate(doc):
        positions.setdefault(token, []).append(p)
    reach = positions.get(query[0], [])
    for token in query[1:]:
        if not reach:
            return False
        reach = [
            p
            for p in positions.get(token, [])
            if (i := bisect_left(reach, p)) > 0 and p - reach[i - 1] <= max_gap + 1
        ]
    return bool(reach)


def _unordered_phrase(query: Sequence[str], doc: Sequence[str], max_gap: int) -> bool:
    vocab = sorted(set(query))
    index = {token: i for i, token in enumerate(vocab)}
    counts = Counter(query)
    need = tuple(counts[token] for token in vocab)
    doc_ids = [index.get(token, -1) for token in doc]
    frontier: set[tuple[int, tuple[int, ...]]] = set()
    for p, i in enumerate(doc_ids):
        if i >= 0:
            frontier.add((p, (*need[:i], need[i] - 1, *need[i + 1 :])))
    last = len(doc) - 1
    for _ in range(len(query) - 1):
        nxt: set[tuple[int, tuple[int, ...]]] = set()
        for p, left in frontier:
            for q in range(p + 1, min(p + max_gap + 1, last) + 1):
                i = doc_ids[q]
                if i >= 0 and left[i] > 0:
                    nxt.add((q, (*left[:i], left[i] - 1, *left[i + 1 :])))
        if not nxt:
            return False
        frontier = nxt
    return bool(frontier)


def phrase_match(
    query: Sequence[str], doc: Sequence[str], max_gap: int, *, ordered: bool = True
) -> bool:
    """Phrase-with-slop (``EventQuery`` semantics, ADR-0010 A1/A2): matched positions are distinct
    and every adjacent matched pair has at most ``max_gap`` tokens between them; ``ordered``
    requires the query order, otherwise any permutation is accepted."""
    if not query or len(query) > len(doc):
        return False
    return (
        _ordered_phrase(query, doc, max_gap) if ordered else _unordered_phrase(query, doc, max_gap)
    )


# --------------------------------------------------------------------------- the predicates
def _predicate_args(
    predicate: str, value: object, max_gap: object, ordered: object
) -> dict[str, JsonValue]:
    if predicate == "outcome_is":
        outcome = as_str("check", "value", value)
        if outcome not in ("success", "failure"):
            raise unknown_name("outcome", outcome, ("success", "failure"), code="UnknownValue")
        return {"outcome": outcome}
    if predicate == "failure_mode_is":
        mode = as_str("check", "value", value)
        valid = [m.value for m in FailureMode]
        if mode not in valid:
            raise unknown_name("failure mode", mode, valid, code="UnknownValue")
        return {"failure_mode": mode}
    raw = [value] if isinstance(value, str) else as_items(value)
    if raw is None or not raw or len(raw) > _MAX_TOKENS:
        raise wrong_type("check", "value", f"a list of 1 to {_MAX_TOKENS} event tokens", value)
    known = [t.value for t in PhysicsEventType]
    tokens: list[JsonValue] = []
    for t in raw:
        name = as_str("check", "value", t)
        if name not in known:
            raise unknown_name("event token", name, known, code="UnknownValue")
        tokens.append(name)
    args: dict[str, JsonValue] = {"tokens": tokens, "ordered": as_bool("check", "ordered", ordered)}
    if max_gap is not None:
        args["max_gap"] = as_int("check", "max_gap", max_gap, minimum=0, maximum=1000)
    return args


@dataclass(frozen=True, slots=True)
class _Subject:
    subject_id: str
    episode_id: str
    segment_id: str | None
    segment_events: tuple[str, ...] | None


def _subject(value: object, column: str | None = None) -> _Subject:
    if isinstance(value, str):
        if not value:
            raise wrong_type("check", "x", "a non-empty id", value)
        if ":" in value:
            return _Subject(value, value.split(":", 1)[0], value, None)
        return _Subject(value, value, None, None)
    if isinstance(value, Row):
        name = column or ("segment_id" if value.has("segment_id") else "episode_id")
        raw = value.get(name) if value.has(name) else None
        if not isinstance(raw, str) or not raw:
            raise SdkError(
                "WrongType",
                f"check: the row has no usable {name!r} cell",
                "pass an episode or segment row, an id, or name the id column with column=",
            )
        if name == "segment_id":
            eid = episode_id_of(value) or raw.split(":", 1)[0]
            events = value.get("events") if value.has("events") else None
            tokens = tuple(events.split()) if isinstance(events, str) else None
            return _Subject(raw, eid, raw, tokens)
        if ":" in raw:
            return _Subject(raw, raw.split(":", 1)[0], raw, None)
        return _Subject(raw, raw, None, None)
    raise wrong_type("check", "x", "an episode or segment (row or id), a set or a table", value)


def _evaluate(env: SdkEnv, predicate: str, args: dict[str, JsonValue], subject: _Subject) -> bool:
    row = env.snapshot.row(subject.episode_id)
    if row is None:
        return False
    if predicate == "outcome_is":
        return row.values[_I_SUCCESS] is (args["outcome"] == "success")
    if predicate == "failure_mode_is":
        return row.values[_I_FAILURE] == args["failure_mode"]
    raw_tokens = args["tokens"]
    tokens = [str(t) for t in raw_tokens] if isinstance(raw_tokens, list) else []
    ordered = args.get("ordered") is True
    gap = args.get("max_gap")
    structure = env.structure.get(subject.episode_id)
    if gap is None:
        if ordered:
            return ordered_subsequence(tokens, structure.events)
        need, have = Counter(tokens), Counter(structure.events)
        return all(have[t] >= n for t, n in need.items())
    assert isinstance(gap, int)
    if subject.segment_id is not None:
        doc = subject.segment_events
        if doc is None:
            doc = structure.segment_events.get(subject.segment_id, ())
        return phrase_match(tokens, doc, gap, ordered=ordered)
    return any(
        phrase_match(tokens, doc, gap, ordered=ordered) for doc in structure.segment_events.values()
    )


def check(
    env: SdkEnv,
    x: object,
    predicate: object,
    value: object = None,
    max_gap: object = None,
    ordered: object = True,
    column: object = None,
) -> Check | Table:
    """Evaluate a closed predicate from stored facts: ``outcome_is`` (``"success"``/``"failure"``),
    ``failure_mode_is`` (a failure mode) or ``has_events`` (a list of event tokens, ``ordered``,
    optional ``max_gap`` = number of intervening tokens, no time unit; without ``max_gap`` an
    ordered subsequence of the episode's concatenated event_phase tokens in start_sec order).

    One episode or segment (row or id) gives a ``Check``; a set or a table gives a ``Table`` of
    ``subject_id, predicate, passed`` (``column`` names the id column of a table, for example
    ``twin_id``). An unknown episode simply fails the check.
    """
    begin(env, "check")
    name = as_str("check", "predicate", predicate)
    if name not in CHECK_PREDICATES:
        raise unknown_name("predicate", name, CHECK_PREDICATES, code="UnknownValue")
    args = _predicate_args(name, value, max_gap, ordered)
    id_column = None if column is None else as_str("check", "column", column)
    if is_single(x):
        subject = _subject(x, id_column)
        charge_rows(env, 1)
        return Check(
            predicate=name,  # pyright: ignore[reportArgumentType]
            subject_id=subject.subject_id,
            args=args,
            passed=_evaluate(env, name, args, subject),
        )
    if isinstance(x, EpisodeSet | SegmentSet):
        rows: list[Row] = list(x.rows)
        provenance = x.provenance
    elif isinstance(x, Table):
        rows = list(x.rows)
        provenance = x.provenance
        resolve_column("check", id_column or "episode_id", x.columns)
    else:
        raise wrong_type("check", "x", "an episode or segment (row or id), a set or a table", x)
    check_row_cap(len(rows), "check")
    data: list[tuple[CellValue, ...]] = []
    for row in rows:
        subject = _subject(row, id_column)
        data.append((subject.subject_id, name, _evaluate(env, name, args, subject)))
    charge_rows(env, len(data))
    return make_table(CHECK_COLUMNS, data, provenance.then("check"))


# ---------------------------------------------------------------------------------- evidence
def _json_cells(columns: Sequence[str], values: Sequence[CellValue]) -> dict[str, JsonValue]:
    return {c: v for c, v in zip(columns, values, strict=True)}


def evidence(env: SdkEnv, x: object, claim: object, checks: object = None) -> Evidence:
    """A claim about one episode or segment (row or id) with the stored facts it used (the row's
    cells) and the checks evaluated on it. A claim with a failed check is *contradicted*, never
    dropped: the ``Evidence`` is returned either way. The subject interval of a segment is its
    stored interval in seconds."""
    begin(env, "evidence")
    if not is_single(x):
        raise wrong_type("evidence", "x", "one episode or segment (a row or an id)", x)
    text = as_str("evidence", "claim", claim)
    if len(text) > 2000:
        raise SdkError("BadArgument", "evidence: the claim is longer than 2000 characters")
    raw_checks: list[object]
    if checks is None:
        raw_checks = []
    elif isinstance(checks, Check):
        raw_checks = [checks]
    elif isinstance(checks, list | tuple):
        raw_checks = list(checks)  # pyright: ignore[reportUnknownArgumentType]
    else:
        raise wrong_type("evidence", "checks", "a list of checks", checks)
    if len(raw_checks) > 20:
        raise SdkError("BadArgument", "evidence: at most 20 checks per claim")
    for c in raw_checks:
        if not isinstance(c, Check):
            raise SdkError(
                "WrongType",
                f"evidence: checks must come from check(), got {describe(c)}",
            )
    subject = _subject(x)
    base = env.snapshot.row(subject.episode_id)
    facts: dict[str, JsonValue]
    if isinstance(x, Row):
        facts = _json_cells(x.columns, x.values)
    elif base is not None:
        facts = _json_cells(base.columns, base.values)
    else:
        facts = {}
    if len(facts) > _MAX_FACTS:
        facts = dict(list(facts.items())[:_MAX_FACTS])
    start = end = None
    if isinstance(x, Row) and subject.segment_id is not None:
        s, e = (
            (x.get("start_sec"), x.get("end_sec"))
            if x.has("start_sec") and x.has("end_sec")
            else (None, None)
        )
        if isinstance(s, int | float) and isinstance(e, int | float) and not isinstance(s, bool):
            start, end = float(s), float(e)
    if start is not None and end is not None and subject.segment_id is not None:
        ev_subject = EvidenceSubject(
            episode_id=subject.episode_id,
            segment_id=subject.segment_id,
            start_sec=start,
            end_sec=end,
        )
    else:
        ev_subject = EvidenceSubject(episode_id=subject.episode_id)
    charge_rows(env, 1)
    return Evidence.build(
        claim=text,
        subject=ev_subject,
        facts=facts,
        checks=tuple(c for c in raw_checks if isinstance(c, Check)),
        pins=env.pins,
        trace_id=env.trace_id,
    )
