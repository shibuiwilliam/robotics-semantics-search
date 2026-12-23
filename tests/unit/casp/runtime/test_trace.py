"""The trace: append-only fsynced journal, torn last line, argument fingerprints."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from robosearch.casp.base import TraceSink
from robosearch.casp.runtime_trace import (
    JsonlTraceSink,
    MemoryTraceSink,
    TraceCorruptError,
    TraceRecorder,
    args_fingerprint,
    read_trace,
)
from robosearch.casp.sdk import EpisodeSet, Provenance
from robosearch.schemas import TraceEvent

from ._support import FakeClock, make_world

pytestmark = pytest.mark.unit

PRIM = {
    "name": "episodes",
    "args_sha256": "a" * 64,
    "rows_in": 0,
    "rows_out": 3,
    "ms": 1.5,
    "cost_class": "cheap",
}


def _event(seq: int, kind: str = "validate") -> TraceEvent:
    data = PRIM if kind == "primitive" else {}
    return TraceEvent(seq=seq, event=kind, trace_id="t-1", t_sec=float(seq), cell=0, data=data)  # type: ignore[arg-type]


def test_sinks_satisfy_the_trace_sink_protocol(tmp_path: Path) -> None:
    assert isinstance(JsonlTraceSink(tmp_path / "t.jsonl"), TraceSink)
    assert isinstance(MemoryTraceSink(), TraceSink)


def test_every_event_is_flushed_and_fsynced_before_emit_returns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[int] = []
    real = os.fsync

    def counting_fsync(fd: int) -> None:
        synced.append(fd)
        real(fd)

    monkeypatch.setattr(os, "fsync", counting_fsync)
    path = tmp_path / "traces" / "t.jsonl"
    sink = JsonlTraceSink(path)
    for i in range(3):
        before = len(synced)
        sink.emit(_event(i))
        assert len(synced) > before  # durable before emit returned
        assert len(read_trace(path)) == i + 1
    lines = path.read_bytes().split(b"\n")
    assert len(lines) == 4 and lines[-1] == b""  # one line per event, newline-terminated


def test_events_are_append_only_and_seq_must_continue(tmp_path: Path) -> None:
    sink = JsonlTraceSink(tmp_path / "t.jsonl")
    sink.emit(_event(0))
    with pytest.raises(ValueError):
        sink.emit(_event(0))  # nothing is rewritten
    with pytest.raises(ValueError):
        sink.emit(_event(5))
    sink.close()
    with pytest.raises(ValueError):
        sink.emit(_event(1))
    sink.close()  # idempotent


def test_a_torn_last_line_is_cut_on_append_and_ignored_on_read(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    sink = JsonlTraceSink(path)
    sink.emit(_event(0))
    sink.emit(_event(1, "primitive"))
    good = path.read_bytes()
    path.write_bytes(good + b'{"seq":2,"event":"primi')  # killed in the middle of a write
    assert [e.seq for e in read_trace(path)] == [0, 1]  # ignored on read
    again = JsonlTraceSink(path)
    assert again.next_seq == 2  # counts the valid lines only
    again.emit(_event(2))
    assert path.read_bytes().startswith(good) and path.read_bytes().count(b"\n") == 3
    assert [e.seq for e in read_trace(path)] == [0, 1, 2]


def test_a_complete_but_invalid_last_line_is_torn_too(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    JsonlTraceSink(path).emit(_event(0))
    path.write_bytes(path.read_bytes() + b'{"seq":1,"event":"nope"}\n')
    assert [e.seq for e in read_trace(path)] == [0]
    sink = JsonlTraceSink(path)
    assert sink.next_seq == 1
    sink.emit(_event(1))
    assert [e.seq for e in read_trace(path)] == [0, 1]


def test_a_corrupt_line_before_the_end_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "t.jsonl"
    sink = JsonlTraceSink(path)
    sink.emit(_event(0))
    path.write_bytes(b"not json\n" + path.read_bytes())
    with pytest.raises(TraceCorruptError):
        read_trace(path)
    with pytest.raises(TraceCorruptError):
        JsonlTraceSink(path).emit(_event(1))


def test_a_primitive_event_data_is_validated_as_primitive_call_data() -> None:
    with pytest.raises(ValueError):
        TraceEvent(seq=0, event="primitive", trace_id="t", t_sec=0.0, data={"name": "episodes"})
    with pytest.raises(ValueError):
        TraceEvent(seq=0, event="primitive", trace_id="t", t_sec=0.0, data={**PRIM, "name": "ctx"})
    assert _event(0, "primitive").data["rows_out"] == 3


def test_the_recorder_numbers_events_and_uses_monotonic_seconds(tmp_path: Path) -> None:
    clock = FakeClock(50.0)
    sink = MemoryTraceSink()
    rec = TraceRecorder(sink, trace_id="t-1", clock=clock)
    clock.now += 2.5
    rec.emit("objective", {"question": "q"})
    clock.now += 1.0
    rec.emit("primitive", PRIM, cell=0)
    assert [(e.seq, e.t_sec) for e in sink.events] == [(0, 2.5), (1, 3.5)]
    assert rec.cell_digest(0) == rec.cell_digest(0) and rec.cell_digest(0) != rec.cell_digest(1)
    file_sink = JsonlTraceSink(tmp_path / "t.jsonl")
    file_sink.emit(_event(0))
    resumed = TraceRecorder(file_sink, trace_id="t-1", clock=clock)
    assert resumed.seq == 1  # a resume continues the numbering of the journal


def test_a_recorder_without_a_sink_still_counts() -> None:
    rec = TraceRecorder(None, trace_id="t-1", clock=FakeClock())
    assert rec.emit("route").seq == 0 and rec.emit("route").seq == 1


# ----------------------------------------------------------------------------- fingerprints
def test_the_fingerprint_is_stable_across_equal_values_and_distinguishes_arguments() -> None:
    a = make_world().env.snapshot.rows[:4]
    b = make_world().env.snapshot.rows[:4]
    set_a, set_b = EpisodeSet(a, Provenance(("x",))), EpisodeSet(b, Provenance(("x",)))
    assert set_a is not set_b
    assert args_fingerprint((set_a, "k"), {"n": 3}) == args_fingerprint((set_b, "k"), {"n": 3})
    assert args_fingerprint((set_a,), {}) != args_fingerprint(
        (EpisodeSet(a[:3], Provenance()),), {}
    )
    assert args_fingerprint((), {"a": 1, "b": 2}) == args_fingerprint((), {"b": 2, "a": 1})
    assert args_fingerprint((1,), {}) != args_fingerprint(("1",), {})
    assert args_fingerprint((object(),), {}) == args_fingerprint((object(),), {})  # no addresses
    assert len(args_fingerprint(([1, 2, {3, 4}], {"k": (None, True)}), {})) == 64
