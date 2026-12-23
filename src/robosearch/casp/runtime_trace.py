"""The trace of a CaSP task: recorder, append-only fsynced journal, argument fingerprints.

* :class:`TraceRecorder` builds :class:`~robosearch.schemas.TraceEvent` records (``seq``, monotonic
  ``t_sec`` since the task started, ids) and hands them to a ``TraceSink``.
* :class:`JsonlTraceSink` is the sink of a run directory: ``traces/<task_id>.jsonl``, one event per
  line, flushed and fsynced before ``emit`` returns. A kill in the middle of a write leaves a torn
  last line: it is cut before the next append and ignored by :func:`read_trace` (the convention of
  ``agentic/journal.py``). A corrupt line that is not the last one raises ``TraceCorruptError``.
* :func:`args_fingerprint` is the argument digest of a ``primitive`` event: a canonical,
  hash-seed independent rendering of the arguments (handles are rendered by their ids and sizes,
  never by object identity), so two runs of the same policy give the same digests.

Records hold no absolute paths and no secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, cast

from pydantic import JsonValue, ValidationError

from robosearch.casp.base import TraceSink
from robosearch.casp.lang import canonical_value_bytes
from robosearch.casp.sdk import (
    Aggregate,
    CoverageReport,
    EpisodeSet,
    Groups,
    Row,
    SegmentSet,
    Table,
)
from robosearch.schemas import Check, Evidence, TraceEvent, TraceEventKind

__all__ = [
    "JsonlTraceSink",
    "MemoryTraceSink",
    "TraceCorruptError",
    "TraceRecorder",
    "args_fingerprint",
    "read_trace",
    "value_rows",
]

_EDGE: Final[int] = 25
_MAX_ELEMENTS: Final[int] = 200
_MAX_DEPTH: Final[int] = 6


class TraceCorruptError(RuntimeError):
    """A trace journal holds a corrupt line before its end (a torn last line is not corruption)."""


# ---------------------------------------------------------------------------------- fingerprints
def _edge_ids(ids: Sequence[str]) -> list[JsonValue]:
    if len(ids) <= 2 * _EDGE:
        return list(ids)
    return [*ids[:_EDGE], "...", *ids[-_EDGE:]]


def _render(value: object, depth: int = 0) -> object:
    """A plain value (atoms, strings, lists, dicts) standing for ``value``."""
    if depth > _MAX_DEPTH:
        return "..."
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else "nonfinite"
    if isinstance(value, list | tuple):
        items = cast("list[object]", list(value))  # pyright: ignore[reportUnknownArgumentType]
        out: list[object] = [_render(v, depth + 1) for v in items[:_MAX_ELEMENTS]]
        if len(items) > _MAX_ELEMENTS:
            out.append(["more", len(items)])
        return out
    if isinstance(value, set | frozenset):
        members = sorted(canonical_value_bytes(_render(v, depth + 1)).hex() for v in value)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        return ["set", len(members), members[:_MAX_ELEMENTS]]
    if isinstance(value, dict):
        return {
            str(k): _render(v, depth + 1)  # pyright: ignore[reportUnknownArgumentType]
            for k, v in list(value.items())[:_MAX_ELEMENTS]  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        }
    if isinstance(value, EpisodeSet):
        return ["EpisodeSet", len(value), _edge_ids(value.ids)]
    if isinstance(value, SegmentSet):
        return ["SegmentSet", len(value), value.nms_clean, _edge_ids(value.ids)]
    if isinstance(value, Table):
        head = [list(r) for r in value.data[:_EDGE]]
        tail = [list(r) for r in value.data[-_EDGE:]] if len(value) > _EDGE else []
        return ["Table", list(value.columns), len(value), head, tail]
    if isinstance(value, Row):
        return ["Row", list(value.columns), list(value.values)]
    if isinstance(value, Groups):
        return ["Groups", list(value.key_names), len(value.members)]
    if isinstance(value, Aggregate):
        return ["Aggregate", value.kind, value.field, value.value]
    if isinstance(value, Check):
        return ["Check", value.predicate, value.subject_id, value.passed]
    if isinstance(value, Evidence):
        return ["Evidence", value.evidence_id]
    if isinstance(value, CoverageReport):
        return ["CoverageReport", value.total, value.satisfied, list(value.missing)]
    return ["other", type(value).__name__]


def args_fingerprint(args: Sequence[object], kwargs: Mapping[str, object]) -> str:
    """sha256 (hex) of the canonical rendering of a call's arguments (stable across processes)."""
    plain = {
        "args": [_render(a) for a in args],
        "kwargs": {k: _render(v) for k, v in sorted(kwargs.items())},
    }
    try:
        raw = canonical_value_bytes(plain)
    except TypeError:
        raw = json.dumps(
            {"args": [type(a).__name__ for a in args], "kwargs": sorted(kwargs)},
            sort_keys=True,
        ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def value_rows(value: object) -> int:
    """Rows in a set or table value (0 for anything else): the ``rows_in``/``rows_out`` count."""
    if isinstance(value, EpisodeSet | SegmentSet | Table):
        return len(value)
    return 0


# ---------------------------------------------------------------------------------------- sinks
class MemoryTraceSink:
    """An in-memory sink (tests, and runs that need no journal)."""

    def __init__(self) -> None:
        self.events: list[TraceEvent] = []
        self.closed = False

    @property
    def next_seq(self) -> int:
        return len(self.events)

    def emit(self, event: TraceEvent) -> None:
        if self.closed:
            raise ValueError("the trace sink is closed")
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


def _line(event: TraceEvent) -> bytes:
    text = json.dumps(
        event.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return text.encode("utf-8") + b"\n"


def _parse_complete_lines(data: bytes, name: str) -> tuple[list[TraceEvent], int]:
    """The events of the complete lines of ``data`` and the byte length of the valid prefix.

    An unterminated last piece is torn; a terminated last line that does not parse is torn too; an
    invalid line anywhere else is corruption.
    """
    events: list[TraceEvent] = []
    keep = 0
    pieces = data.splitlines(keepends=True)
    for index, raw in enumerate(pieces):
        if not raw.endswith(b"\n"):
            break  # no line end: torn
        text = raw.strip()
        if not text:
            keep += len(raw)
            continue
        try:
            event = TraceEvent.model_validate_json(text)
        except (ValidationError, ValueError):
            if index == len(pieces) - 1:
                break  # a complete-looking but invalid last line is torn too
            raise TraceCorruptError(f"trace {name} holds a corrupt line before its end") from None
        if event.seq != len(events):
            raise TraceCorruptError(f"trace {name} is not a run of events 0, 1, ...")
        events.append(event)
        keep += len(raw)
    return events, keep


def read_trace(path: Path) -> tuple[TraceEvent, ...]:
    """The events of a trace file; a torn last line is ignored; a missing file is empty."""
    if not path.is_file():
        return ()
    events, _ = _parse_complete_lines(path.read_bytes(), path.name)
    return tuple(events)


class JsonlTraceSink:
    """Append-only, fsynced JSON-lines journal of one task (``traces/<task_id>.jsonl``)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: object | None = None
        self._next = 0
        self._opened = False
        self._closed = False

    @property
    def next_seq(self) -> int:
        """The ``seq`` the next event must carry (counts the valid lines already in the file)."""
        self._open()
        return self._next

    def _open(self) -> None:
        if self._opened:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.is_file():
            data = self._path.read_bytes()
            events, keep = _parse_complete_lines(data, self._path.name)
            if keep < len(data):  # cut the torn tail so the next line starts on a fresh line
                with self._path.open("r+b") as handle:
                    handle.truncate(keep)
                    handle.flush()
                    os.fsync(handle.fileno())
            self._next = len(events)
        self._opened = True

    def emit(self, event: TraceEvent) -> None:
        if self._closed:
            raise ValueError("the trace sink is closed")
        self._open()
        if event.seq != self._next:
            raise ValueError(f"trace expects event {self._next}, got {event.seq}")
        with self._path.open("ab") as handle:
            handle.write(_line(event))
            handle.flush()
            os.fsync(handle.fileno())
        self._next += 1

    def close(self) -> None:
        self._closed = True


# ---------------------------------------------------------------------------------- the recorder
class TraceRecorder:
    """Builds the events of one task and hands them to a sink.

    ``t_sec`` is monotonic seconds since the recorder was created (no wall-clock time reaches a
    record). The recorder keeps the ``(name, args_sha256, rows_in, rows_out)`` tuples of the
    ``primitive`` events of each cell, which :meth:`cell_digest` hashes for the observation.
    """

    def __init__(
        self,
        sink: TraceSink | None,
        *,
        trace_id: str,
        clock: Callable[[], float],
        start_seq: int | None = None,
    ) -> None:
        self._sink = sink
        self._trace_id = trace_id
        self._clock = clock
        self._t0 = clock()
        if start_seq is not None:
            self._seq = start_seq
        else:
            seq = getattr(sink, "next_seq", 0)
            self._seq = seq if isinstance(seq, int) else 0
        self._primitives: dict[int, list[list[JsonValue]]] = {}

    @property
    def trace_id(self) -> str:
        return self._trace_id

    @property
    def seq(self) -> int:
        return self._seq

    @property
    def clock(self) -> Callable[[], float]:
        return self._clock

    def emit(
        self,
        event: TraceEventKind,
        data: Mapping[str, JsonValue] | None = None,
        *,
        cell: int | None = None,
    ) -> TraceEvent:
        """Build and write one event (``OSError`` from the sink propagates)."""
        built = TraceEvent(
            seq=self._seq,
            event=event,
            trace_id=self._trace_id,
            t_sec=round(max(0.0, self._clock() - self._t0), 6),
            cell=cell,
            data=dict(data or {}),
        )
        if event == "primitive":
            key = -1 if cell is None else cell
            d = built.data
            self._primitives.setdefault(key, []).append(
                [d["name"], d["args_sha256"], d["rows_in"], d["rows_out"]]
            )
        if self._sink is not None:
            self._sink.emit(built)
        self._seq += 1
        return built

    def cell_digest(self, cell: int | None) -> str:
        """sha256 of the primitive calls of ``cell`` (names, argument digests and row counts)."""
        key = -1 if cell is None else cell
        raw = json.dumps(self._primitives.get(key, []), separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
