"""The per-turn journal and the request recorder of an agent episode (ADR-0023 A-21 "Resumability").

Both are operational files under ``data/runs/er-agent-<run id>/`` (local-only, exempt from the URI
rule of invariant 14, and free of absolute paths and secrets):

* the **journal** ``journal/<task>__<arm>.jsonl`` holds one line per model turn that already
  returned: the response (text, calls, ``thought_signature``, usage, request keys). A crashed
  episode resumes by replaying those turns without a model call: the loop's reaction to a turn is
  deterministic, attempts come back from the attempt cache and tools are read-only. A line carries
  the ``content_sha256`` of the request it answered, so a history that diverges from the journal
  (changed frames, config or corpus) is refused instead of silently mixed.
* the **request recorder** ``requests/<task>__<arm>.jsonl`` holds the texts the loop wrote into the
  requests (system, user and tool-result text, frame labels with their digests), the stream that the
  post-run leakage audit greps (A-21 guard 6). It never holds an image or an outcome.

The loop sees these only through the small Protocols below, so tests inject in-memory versions.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol, cast, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from robosearch.providers.base import ERAgentRequest, ERAgentTurn, ERToolCall, Usage

__all__ = [
    "JournalEntry",
    "JournalMismatchError",
    "JsonlRequestRecorder",
    "JsonlTurnJournal",
    "MemoryRequestRecorder",
    "MemoryTurnJournal",
    "RequestRecorder",
    "TurnJournal",
    "entry_from_turn",
    "read_request_stream",
    "request_lines",
    "turn_from_entry",
]


class JournalMismatchError(RuntimeError):
    """A journaled turn answers a different request than the one the loop built now."""


class JournalEntry(BaseModel):
    """One journaled turn (the provider's answer, as returned)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    index: int = Field(ge=0)
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    text: str
    tool_calls: tuple[ERToolCall, ...]
    thought_signature: str | None
    usage: Usage | None
    request_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    response_text: str
    served_model_version: str | None
    invalid_reason: str | None


def entry_from_turn(index: int, content_sha256: str, turn: ERAgentTurn) -> JournalEntry:
    return JournalEntry(
        index=index,
        content_sha256=content_sha256,
        text=turn.text,
        tool_calls=turn.tool_calls,
        thought_signature=turn.thought_signature,
        usage=turn.usage,
        request_sha256=turn.request_sha256,
        response_text=turn.response_text,
        served_model_version=turn.served_model_version,
        invalid_reason=turn.invalid_reason,
    )


def turn_from_entry(entry: JournalEntry) -> ERAgentTurn:
    return ERAgentTurn(
        text=entry.text,
        tool_calls=entry.tool_calls,
        thought_signature=entry.thought_signature,
        usage=entry.usage,
        request_sha256=entry.request_sha256,
        response_text=entry.response_text,
        served_model_version=entry.served_model_version,
        invalid_reason=entry.invalid_reason,
    )


@runtime_checkable
class TurnJournal(Protocol):
    """Append-only journal of the turns of one ``(task, arm)`` episode."""

    def entries(self) -> Sequence[JournalEntry]: ...

    def append(self, entry: JournalEntry) -> None: ...


@runtime_checkable
class RequestRecorder(Protocol):
    """Receives the text of every request the loop builds (for the leakage audit)."""

    def begin(self) -> None:
        """Start a fresh stream (the episode is (re)run from its first turn)."""
        ...

    def record(self, turn_index: int, request: ERAgentRequest, new_from: int) -> None:
        """Record the system text (turn 0 only) and the messages ``request.messages[new_from:]``."""
        ...


class MemoryTurnJournal:
    """In-memory journal (tests, and episodes that need no resume)."""

    def __init__(self, entries: Sequence[JournalEntry] = ()) -> None:
        self._entries: list[JournalEntry] = list(entries)

    def entries(self) -> Sequence[JournalEntry]:
        return tuple(self._entries)

    def append(self, entry: JournalEntry) -> None:
        if entry.index != len(self._entries):
            raise ValueError(f"journal expects turn {len(self._entries)}, got {entry.index}")
        self._entries.append(entry)


class JsonlTurnJournal:
    """Journal in a JSON-lines file; every append is flushed and fsynced."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def entries(self) -> Sequence[JournalEntry]:
        if not self._path.is_file():
            return ()
        text = self._path.read_text(encoding="utf-8")
        parts = text.split("\n")
        complete = parts[:-1]  # the part after the last line end is torn or empty: never an entry
        lines = [ln for ln in complete if ln.strip()]
        out: list[JournalEntry] = []
        for number, line in enumerate(lines):
            try:
                out.append(JournalEntry.model_validate_json(line))
            except ValueError:
                if number == len(lines) - 1:  # a torn last line (killed mid-write) is dropped
                    break
                raise
        if [e.index for e in out] != list(range(len(out))):
            raise JournalMismatchError(f"journal {self._path.name} is not a run of turns 0, 1, ...")
        return tuple(out)

    def _repair(self) -> None:
        """Cut a torn final line (killed mid-write) so the next append starts on a fresh line.

        Without this, the new entry would be glued to the torn bytes and the journal would hold a
        corrupt line that is no longer the last one (unreadable after the NEXT resume).
        """
        if not self._path.is_file():
            return
        data = self._path.read_bytes()
        keep = 0
        for raw in data.splitlines(keepends=True):
            text = raw.strip()
            if not text:
                keep += len(raw)
                continue
            if not raw.endswith(b"\n"):
                break  # no line end: torn
            try:
                JournalEntry.model_validate_json(text)
            except ValueError:
                if keep + len(raw) == len(data):
                    break  # a complete-looking but invalid LAST line is torn too
                raise JournalMismatchError(
                    f"journal {self._path.name} holds a corrupt line before its end"
                ) from None
            keep += len(raw)
        if keep < len(data):
            with self._path.open("r+b") as handle:
                handle.truncate(keep)
                handle.flush()
                os.fsync(handle.fileno())

    def append(self, entry: JournalEntry) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._repair()
        existing = self.entries()
        if entry.index != len(existing):
            raise ValueError(f"journal expects turn {len(existing)}, got {entry.index}")
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(entry.model_dump_json() + "\n")
            handle.flush()
            os.fsync(handle.fileno())


# --------------------------------------------------------------------------- request recorder
_FRAME_FIELDS: Final = ("label", "t_sec", "image_sha256")


def request_lines(
    turn_index: int, request: ERAgentRequest, new_from: int
) -> list[dict[str, JsonValue]]:
    """JSON-able lines for the system text (turn 0) and the new messages of one request."""
    lines: list[dict[str, JsonValue]] = []
    if turn_index == 0:
        lines.append({"turn": 0, "role": "system", "text": request.system_instruction})
    for message in request.messages[new_from:]:
        results: list[JsonValue] = [
            {"name": r.name, "text": r.text, "is_error": r.is_error} for r in message.tool_results
        ]
        frames: list[JsonValue] = [
            {"label": f.label, "t_sec": f.t_sec, "image_sha256": f.image_sha256}
            for f in message.frames
        ]
        lines.append(
            {
                "turn": turn_index,
                "role": message.role,
                "text": message.text,
                "frames": frames,
                "tool_results": results,
            }
        )
    return lines


class MemoryRequestRecorder:
    """Keeps the recorded lines in memory (tests)."""

    def __init__(self) -> None:
        self.lines: list[dict[str, JsonValue]] = []

    def begin(self) -> None:
        self.lines = []

    def record(self, turn_index: int, request: ERAgentRequest, new_from: int) -> None:
        self.lines.extend(request_lines(turn_index, request, new_from))


class JsonlRequestRecorder:
    """Writes the request stream of one ``(task, arm)`` episode as JSON lines."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def begin(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text("", encoding="utf-8")

    def record(self, turn_index: int, request: ERAgentRequest, new_from: int) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            for line in request_lines(turn_index, request, new_from):
                handle.write(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n")


def read_request_stream(path: Path) -> list[Mapping[str, JsonValue]]:
    """The lines of a recorded stream (``[]`` if the file does not exist)."""
    if not path.is_file():
        return []
    out: list[Mapping[str, JsonValue]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(cast("Mapping[str, JsonValue]", json.loads(line)))
    return out
