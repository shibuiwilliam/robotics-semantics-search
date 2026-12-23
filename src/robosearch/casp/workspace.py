"""The CaSP workspace: handles, selective presentation, the observation (ADR-0024 D-4, 4.9.8).

Sets live in the runtime's memory and are referred to by **handles**. The generator never receives
raw rows unless the policy calls ``ctx.show``; after a cell it receives an
:class:`~robosearch.schemas.Observation`: the new handles with a summary (counts and distributions,
``sdk.present.summary``), a few sample rows marked as data (strings cut to 40 words,
``sdk.present.show``), the errors of the cell with line and hint, the remaining budget and a trace
digest, all under the token cap (``DEFAULT_OBSERVATION_TOKEN_CAP`` unless configured: the cap is
a setting so that the ablation A1 is a switch).

* **Handle ids are bound to ``(run, cell)``.** :meth:`Workspace.resolve` refuses an id of another
  run, of another cell or one the workspace never issued (``ForeignHandle``, ``UnknownHandle``,
  ``NotAHandle``); a cell cannot forge a handle by writing an id. In the lite iteration (one-shot
  policies plus repair rounds) ids are informational for the generator; a policy never holds one.
* **Untrusted text.** Captions and error texts reach the generator only inside ``samples``
  (``DataBlock``, ``is_data`` true) or ``errors``, scrubbed and cut; nothing here is interpreted.
* **Ablation A1** (``workspace_off=True``): no summaries; the sample blocks carry as many full rows
  as fit under the cap.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Final

from pydantic import JsonValue, ValidationError

from robosearch.casp.lang import scrub_text
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.sdk import EpisodeSet, NullMeter, SdkEnv, SdkError, SegmentSet, Table
from robosearch.casp.sdk.present import estimate_tokens, show, summary
from robosearch.schemas import (
    DEFAULT_OBSERVATION_TOKEN_CAP,
    Budget,
    CellValue,
    DataBlock,
    HandleKind,
    HandleSummary,
    Observation,
    ObservationError,
    ValidationErrorInfo,
)

__all__ = ["Workspace", "WorkspaceError"]

_ID_RE: Final[re.Pattern[str]] = re.compile(r"^h(?P<tag>[0-9a-f]{6})-c(?P<cell>\d+)-[est]\d+$")
_PREFIX: Final[Mapping[str, str]] = {"episode_set": "e", "segment_set": "s", "table": "t"}
_SEGMENT_FIELDS: Final[tuple[str, ...]] = (
    "segment_id",
    "start_sec",
    "end_sec",
    "phase_label",
    "caption_en",
)
_REGISTRY_CAP: Final[int] = 64
_CELL_CHARS: Final[int] = 1000
_REQUESTED_CAP: Final[int] = 3
_ATTEMPTS: Final[tuple[tuple[int, int, int, int], ...]] = (
    # (rows per sample, auto handles, auto samples, requested items)
    (5, 8, 3, 3),
    (3, 6, 2, 3),
    (2, 4, 1, 2),
    (1, 3, 1, 1),
    (0, 2, 0, 1),
    (0, 1, 0, 0),
    (0, 0, 0, 0),
)
_OFF_ROWS: Final[tuple[int, ...]] = (50, 25, 10, 5, 3, 1, 0)


class WorkspaceError(Exception):
    """A handle id was refused (``NotAHandle``, ``ForeignHandle`` or ``UnknownHandle``)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class _Entry:
    cell: int
    kind: HandleKind
    value: object


def _kind_of(value: object) -> HandleKind | None:
    if isinstance(value, EpisodeSet):
        return "episode_set"
    if isinstance(value, SegmentSet):
        return "segment_set"
    if isinstance(value, Table):
        return "table"
    return None


def _clean(value: JsonValue, depth: int = 0) -> JsonValue:
    """``value`` with every string scrubbed of paths, URLs, key-shaped tokens and addresses.

    Presentation text echoes values the policy chose (a filter value, a caption): the runtime
    scrubs it again before it reaches a generator or a record (invariant 14).
    """
    if isinstance(value, str):
        return scrub_text(value, _CELL_CHARS)
    if depth > 8:
        return None
    if isinstance(value, list):
        return [_clean(v, depth + 1) for v in value]
    if isinstance(value, dict):
        return {scrub_text(k, 80): _clean(v, depth + 1) for k, v in value.items()}
    return value


def _clean_dict(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    cleaned = _clean(payload)
    return cleaned if isinstance(cleaned, dict) else {}


def _json_dict(text: str) -> dict[str, JsonValue] | None:
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None  # pyright: ignore[reportUnknownVariableType]


def _block(handle: str, payload: Mapping[str, JsonValue], rows: int) -> DataBlock | None:
    """A ``DataBlock`` from the JSON of ``sdk.present.show`` (at most ``rows`` rows)."""
    columns = payload.get("columns")
    raw_rows = payload.get("rows")
    if not isinstance(columns, list) or not isinstance(raw_rows, list) or not columns:
        return None
    if not all(isinstance(c, str) for c in columns):
        return None
    kept: list[tuple[CellValue, ...]] = []
    for raw in raw_rows[:rows]:
        if not isinstance(raw, list):
            return None
        cells: list[CellValue] = []
        for cell in raw:
            if cell is not None and not isinstance(cell, str | bool | int | float):
                return None
            cells.append(scrub_text(cell, _CELL_CHARS) if isinstance(cell, str) else cell)
        kept.append(tuple(cells))
    try:
        return DataBlock(handle=handle, columns=tuple(str(c) for c in columns), rows=tuple(kept))
    except ValidationError:
        return None


class Workspace:
    """The handle registry and the observation builder of one task run."""

    def __init__(
        self,
        run_id: str,
        *,
        token_cap: int = DEFAULT_OBSERVATION_TOKEN_CAP,
        workspace_off: bool = False,
        max_handles: int = 8,
    ) -> None:
        if token_cap < 1:
            raise ValueError("token_cap must be positive")
        self._run_id = run_id
        self._tag = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:6]
        self._token_cap = token_cap
        self._off = workspace_off
        self._max_handles = max_handles
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._counter: dict[int, int] = {}
        self._cell: int | None = None

    # ------------------------------------------------------------------ registry
    @property
    def token_cap(self) -> int:
        return self._token_cap

    @property
    def workspace_off(self) -> bool:
        return self._off

    def begin_cell(self, cell: int) -> None:
        self._cell = cell
        self._counter.setdefault(cell, 0)

    def register(self, value: object, *, cell: int) -> str | None:
        """Issue a handle id for a set or table (``None`` for any other value)."""
        kind = _kind_of(value)
        if kind is None:
            return None
        if self._cell is not None and cell != self._cell:
            raise WorkspaceError("ForeignHandle", "a handle can only be issued in the running cell")
        n = self._counter.get(cell, 0) + 1
        self._counter[cell] = n
        handle_id = f"h{self._tag}-c{cell}-{_PREFIX[kind]}{n}"
        self._entries[handle_id] = _Entry(cell, kind, value)
        while len(self._entries) > _REGISTRY_CAP:
            self._entries.popitem(last=False)
        return handle_id

    def resolve(self, handle_id: str, *, cell: int) -> object:
        """The value behind ``handle_id`` in ``cell``; ids of other runs or cells are refused."""
        match = _ID_RE.match(handle_id) if isinstance(handle_id, str) else None  # pyright: ignore[reportUnnecessaryIsInstance]
        if match is None:
            raise WorkspaceError("NotAHandle", "this is not a handle id")
        if match.group("tag") != self._tag:
            raise WorkspaceError("ForeignHandle", "this handle belongs to another run")
        if int(match.group("cell")) != cell:
            raise WorkspaceError("ForeignHandle", "this handle belongs to another cell")
        entry = self._entries.get(handle_id)
        if entry is None:
            raise WorkspaceError("UnknownHandle", "this workspace never issued this handle")
        return entry.value

    def handles(self, cell: int) -> tuple[str, ...]:
        """The ids issued in ``cell`` that are still held, oldest first."""
        return tuple(i for i, e in self._entries.items() if e.cell == cell)

    # ------------------------------------------------------------------ the observation
    def _quiet(self, env: SdkEnv) -> SdkEnv:
        """An env that charges nothing and records nothing (presenting is free of budget)."""
        return replace(
            env, meter=NullMeter(), observations=[], observation_token_cap=self._token_cap
        )

    def _summary_of(self, quiet: SdkEnv, value: object, kind: HandleKind) -> dict[str, JsonValue]:
        if self._off:
            return {}
        try:
            payload = _json_dict(summary(quiet, value))
        except SdkError:
            payload = None
        return {} if payload is None else _clean_dict(payload)

    def _handle_of(self, quiet: SdkEnv, handle_id: str, entry: _Entry) -> HandleSummary:
        value = entry.value
        assert isinstance(value, EpisodeSet | SegmentSet | Table)
        return HandleSummary(
            handle=handle_id,
            kind=entry.kind,
            count=len(value),
            exhaustive=value.provenance.exhaustive,
            nms_clean=value.nms_clean if isinstance(value, SegmentSet) else None,
            summary=self._summary_of(quiet, value, entry.kind),
        )

    def _sample_of(
        self, quiet: SdkEnv, handle_id: str, entry: _Entry, rows: int
    ) -> DataBlock | None:
        if rows < 1:
            return None
        fields = list(_SEGMENT_FIELDS) if entry.kind == "segment_set" else None
        try:
            text = show(quiet, entry.value, rows, fields)
        except SdkError:
            return None
        payload = _json_dict(text)
        return None if payload is None else _block(handle_id, payload, rows)

    def _requested(self, env: SdkEnv) -> tuple[list[HandleSummary], list[DataBlock]]:
        """What the policy asked to see (``ctx.summary`` and ``ctx.show`` texts of this cell)."""
        handles: list[HandleSummary] = []
        blocks: list[DataBlock] = []
        for i, text in enumerate(env.observations):
            payload = _json_dict(text)
            if payload is None:
                continue
            if "rows" in payload:
                block = _block(f"show{i + 1}", payload, 50)
                if block is not None:
                    blocks.append(block)
                continue
            kind = payload.get("kind")
            count = payload.get("count")
            if kind in ("episode_set", "segment_set", "table") and isinstance(count, int):
                exhaustive = payload.get("exhaustive")
                nms = payload.get("nms_clean")
                handles.append(
                    HandleSummary(
                        handle=f"sum{i + 1}",
                        kind=kind,
                        count=count,
                        exhaustive=exhaustive if isinstance(exhaustive, bool) else True,
                        nms_clean=(nms if isinstance(nms, bool) else False)
                        if kind == "segment_set"
                        else None,
                        summary=_clean_dict(payload),
                    )
                )
        return handles, blocks

    def observe(
        self,
        *,
        env: SdkEnv,
        meter: BudgetMeter,
        cell: int,
        errors: Sequence[ObservationError],
        trace_digest: str | None,
    ) -> Observation:
        """The observation of ``cell``, shrunk until it fits the token cap."""
        quiet = self._quiet(env)
        req_handles, req_blocks = self._requested(env)
        issued = [(i, self._entries[i]) for i in self.handles(cell)]
        remaining = meter.remaining()
        attempts = tuple((rows, 8, 0, 0) for rows in _OFF_ROWS) if self._off else _ATTEMPTS
        last_error: ValueError | None = None
        for rows, n_handles, n_samples, n_requested in attempts:
            chosen = issued[-n_handles:] if n_handles else []
            handles: list[HandleSummary] = list(req_handles[-n_requested:]) if n_requested else []
            blocks: list[DataBlock] = (
                [_trim(b, rows) for b in req_blocks[-n_requested:]] if n_requested else []
            )
            for handle_id, entry in chosen:
                handles.append(self._handle_of(quiet, handle_id, entry))
            sampled = chosen if self._off else chosen[-n_samples:] if n_samples else []
            for handle_id, entry in sampled:
                block = self._sample_of(quiet, handle_id, entry, rows)
                if block is not None:
                    blocks.append(block)
            observation = self._build(
                env, cell, handles, blocks, tuple(errors), remaining, trace_digest
            )
            if observation is not None:
                return observation
            last_error = ValueError("over the cap")
        short = tuple(_shorten(e) for e in errors)
        final = self._build(env, cell, [], [], short, remaining, trace_digest)
        if final is None:
            raise ValueError(
                f"the observation token cap of {self._token_cap} is too small"
            ) from last_error
        return final

    def _build(
        self,
        env: SdkEnv,
        cell: int,
        handles: list[HandleSummary],
        blocks: list[DataBlock],
        errors: tuple[ObservationError, ...],
        remaining: Budget,
        trace_digest: str | None,
    ) -> Observation | None:
        try:
            draft = Observation(
                trace_id=env.trace_id,
                cell=cell,
                handles=tuple(handles),
                samples=tuple(blocks),
                errors=errors,
                remaining=remaining,
                size_cap_tokens=self._token_cap,
                estimated_tokens=0,
                trace_digest=trace_digest,
            )
        except ValidationError:
            return None
        estimate = estimate_tokens(draft.model_dump_json()) + 2
        if estimate > self._token_cap:
            return None
        return draft.model_copy(update={"estimated_tokens": estimate})


def _trim(block: DataBlock, rows: int) -> DataBlock:
    return DataBlock(handle=block.handle, columns=block.columns, rows=block.rows[:rows])


def _shorten(error: ObservationError) -> ObservationError:
    info = error.error
    return ObservationError(
        error_class=error.error_class,
        error=ValidationErrorInfo(
            code=info.code, line=info.line, message=info.message[:160], hint=None
        ),
    )
