"""``ctx.result(...)``: the runtime primitive that assembles a ``PolicyResult`` (ADR-0024 D-4, D-5).

What the runtime enforces here, whatever the policy writes:

* **Items.** ``items`` is a set (an episode set or a segment set), an ``Evidence``, an id string or
  a row, or a list of those. A string is an episode id of THIS run's snapshot (an unknown id is a
  ``PrimitiveError``: no invented item); a segment item can only be a segment that a search of
  this run returned (the structure rows of ``segments_of`` are not rankable), its interval is the
  stored one. An ``Evidence`` whose checks failed is *contradicted*: it goes to
  ``contradictions`` and not to ``items``, never silently dropped.
* **Temporal IoU NMS (invariant 7).** Segment items pass NMS before the output cap: a segment set
  goes through ``env.ensure_clean``; a list of segment items is clean when all its segments lie
  in ONE NMS-clean search result (a subset of a clean set is clean), otherwise it is NMS-cleaned
  (``ensure_clean`` runs the hook or refuses).
* **Caveats cannot be removed.** The run-level caveats of ``env.provenance`` are merged into
  ``unresolved`` when the run ends; the declared ``unresolved`` is merged, never a replacement.
* **Stop.** The policy may declare only ``objective_satisfied``, ``diminishing_returns`` and
  ``no_results``; the runtime sets ``budget_exhausted``, ``error`` and ``stopped``.
* **Output cap.** At most ``Budget.output_rows`` rows and ``Budget.output_bytes`` bytes; the rest
  is cut and the ``output_truncated`` caveat is noted. A list longer than the SDK row cap is a
  ``BudgetExceeded("output_rows")``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Final

from pydantic import ValidationError

from robosearch.casp.lang import BudgetExceeded, PrimitiveFailure, scrub_text
from robosearch.casp.runtime_meter import BudgetMeter
from robosearch.casp.sdk import EpisodeSet, Provenance, Row, SdkEnv, SegmentSet, Table
from robosearch.casp.sdk.errors import SdkError
from robosearch.casp.sdk.values import MAX_ROWS
from robosearch.schemas import (
    POLICY_DECLARED_TERMINATIONS,
    AbandonedCall,
    CandidatePayload,
    Caveat,
    Evidence,
    PolicyResult,
    ResultItem,
    ResultTable,
    TerminationReason,
)

__all__ = [
    "MAX_UNRESOLVED",
    "ResultDraft",
    "ResultHandle",
    "SegmentLedger",
    "failure_result",
    "finalize_result",
    "make_result_primitive",
]

MAX_UNRESOLVED: Final[int] = 50
_MAX_TEXT: Final[int] = 2000
_NMS_NOTE: Final[str] = (
    "{n} segment items overlapped a better-ranked item of the same episode and were removed "
    "by Temporal IoU NMS"
)
_STOP_HINT: Final[str] = (
    "declare one of " + ", ".join(POLICY_DECLARED_TERMINATIONS) + "; the runtime sets the others"
)


# --------------------------------------------------------------------------------- the ledger
class SegmentLedger:
    """The segments a search of THIS run returned, and which sets came out of NMS clean.

    Every value a primitive returns is :meth:`harvest`-ed; only a :class:`SegmentSet` adds
    anything. Segment items of a result must come from here.
    """

    def __init__(self) -> None:
        self.payloads: dict[str, CandidatePayload] = {}
        self._clean_sets: list[frozenset[str]] = []

    def harvest(self, value: object) -> None:
        if not isinstance(value, SegmentSet):
            return
        for candidate in value.candidates:
            self.payloads.setdefault(candidate.segment_id, candidate)
        if value.nms_clean:
            self._clean_sets.append(frozenset(value.ids))

    def is_clean_subset(self, segment_ids: Iterable[str]) -> bool:
        """True when the ids are distinct and all lie inside ONE NMS-clean result (so the subset
        is clean too). A repeated id is never clean: NMS never emits a segment twice, and a set
        comparison alone would lose the multiplicity."""
        listed = list(segment_ids)
        wanted = frozenset(listed)
        if len(wanted) != len(listed):
            return False
        return any(wanted <= clean for clean in self._clean_sets)


# ------------------------------------------------------------------------------ result values
@dataclass(frozen=True, slots=True)
class ResultDraft:
    """What the policy asked ``ctx.result`` for, already checked, NMS-cleaned and size-capped."""

    items: tuple[ResultItem, ...]
    contradictions: tuple[Evidence, ...]
    table: ResultTable | None
    unresolved: tuple[str, ...]
    declared_stop: str | None


@dataclass(frozen=True, slots=True)
class ResultHandle:
    """The opaque value ``ctx.result`` returns; a policy returns it and cannot read it.

    ``owner`` is the run token: a handle of another run is refused.
    """

    draft: ResultDraft
    owner: object


@dataclass(frozen=True, slots=True)
class _Ref:
    episode_id: str
    candidate: CandidatePayload | None
    evidence: Evidence | None


# ----------------------------------------------------------------------------------- helpers
def _fail(code: str, message: str, hint: str | None = None) -> PrimitiveFailure:
    return PrimitiveFailure(code, scrub_text(message, 300), hint)


def _declared_stop(stop: object) -> str | None:
    if stop is None:
        return None
    if isinstance(stop, str) and stop in POLICY_DECLARED_TERMINATIONS:
        return stop
    shown = stop if isinstance(stop, str) else type(stop).__name__
    raise _fail(
        "BadStop", f"stop {scrub_text(str(shown), 40)!r} cannot be declared by a policy", _STOP_HINT
    )


def _declared_unresolved(value: object) -> list[str]:
    if value is None:
        return []
    raw: list[object]
    if isinstance(value, str):
        raw = [value]
    elif isinstance(value, list | tuple):
        raw = list(value)  # pyright: ignore[reportUnknownArgumentType]
    else:
        raise _fail("WrongType", "unresolved must be a text or a list of texts")
    out: list[str] = []
    for entry in raw:
        if not isinstance(entry, str):
            raise _fail("WrongType", "unresolved entries must be texts")
        text = scrub_text(" ".join(entry.split()), _MAX_TEXT)
        if text and text not in out:
            out.append(text)
    return out[:MAX_UNRESOLVED]


def _scrub_evidence(evidence: Evidence) -> Evidence:
    """The evidence with a scrubbed claim (the policy writes the claim text; invariant 14)."""
    claim = scrub_text(evidence.claim, _MAX_TEXT)
    if claim == evidence.claim or not claim:
        return evidence
    return Evidence.build(
        claim=claim,
        subject=evidence.subject,
        facts=evidence.facts,
        checks=evidence.checks,
        pins=evidence.pins,
        trace_id=evidence.trace_id,
    )


def _episode_ref(env: SdkEnv, episode_id: str, evidence: Evidence | None) -> _Ref:
    if env.snapshot.row(episode_id) is None:
        raise _fail(
            "UnknownItem",
            f"{scrub_text(episode_id, 60)!r} is not an episode of this corpus",
            "items are episode ids from episodes(), Evidence from evidence(), or a search result",
        )
    return _Ref(episode_id, None, evidence)


def _segment_ref(
    ledger: SegmentLedger, segment_id: str, evidence: Evidence | None, episode_id: str | None
) -> _Ref:
    candidate = ledger.payloads.get(segment_id)
    if candidate is None or (episode_id is not None and candidate.segment.episode_id != episode_id):
        raise _fail(
            "UnknownItem",
            f"segment {scrub_text(segment_id, 80)!r} was not returned by a search of this run",
            "a segment reaches the result only through search() or similar()",
        )
    return _Ref(candidate.segment.episode_id, candidate, evidence)


def _ref_of(env: SdkEnv, ledger: SegmentLedger, element: object) -> _Ref:
    if isinstance(element, Evidence):
        subject = element.subject
        if subject.segment_id is None:
            return _episode_ref(env, subject.episode_id, element)
        ref = _segment_ref(ledger, subject.segment_id, element, subject.episode_id)
        assert ref.candidate is not None
        seg = ref.candidate.segment
        if subject.start_sec != float(seg.start_sec) or subject.end_sec != float(seg.end_sec):
            raise _fail(
                "UnknownItem",
                "the evidence interval differs from the stored interval of its segment",
            )
        return ref
    if isinstance(element, Row):
        if element.has("segment_id"):
            sid = element.get("segment_id")
            if isinstance(sid, str) and sid:
                return _segment_ref(ledger, sid, None, None)
        if element.has("episode_id"):
            eid = element.get("episode_id")
            if isinstance(eid, str) and eid:
                return _episode_ref(env, eid, None)
        raise _fail("WrongType", "a row item needs an episode_id or segment_id cell")
    if isinstance(element, str):
        if not element:
            raise _fail("WrongType", "an item id must not be empty")
        if element in ledger.payloads:
            return _segment_ref(ledger, element, None, None)
        return _episode_ref(env, element, None)
    raise _fail(
        "WrongType",
        f"an item must be an episode id, a row, an Evidence or a set, got {type(element).__name__}",
    )


def _collect(env: SdkEnv, ledger: SegmentLedger, items: object) -> tuple[list[_Ref], bool]:
    """The item references and whether they are already NMS-clean (a segment set was cleaned)."""
    if items is None:
        return [], False
    if isinstance(items, SegmentSet):
        clean = env.ensure_clean(items)
        return [_Ref(c.segment.episode_id, c, None) for c in clean.candidates], True
    if isinstance(items, EpisodeSet):
        return [_episode_ref(env, str(row.values[0]), None) for row in items.rows], False
    if isinstance(items, Table):
        raise _fail("WrongType", "items cannot be a table; pass it as table=")
    elements: list[object]
    if isinstance(items, list | tuple):
        elements = list(items)  # pyright: ignore[reportUnknownArgumentType]
    elif isinstance(items, set | frozenset):
        elements = sorted(items, key=str)  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
    else:
        elements = [items]
    if len(elements) > MAX_ROWS:
        raise BudgetExceeded(
            "output_rows", f"{len(elements)} items exceed the row cap of {MAX_ROWS} of any set"
        )
    return [_ref_of(env, ledger, e) for e in elements], False


def _clean_segments(
    env: SdkEnv, ledger: SegmentLedger, refs: list[_Ref], already_clean: bool
) -> tuple[list[_Ref], int]:
    """``refs`` with the segment items NMS-cleaned; returns the refs and how many were removed.

    A segment that appears more than once is kept at its first position only (a policy can list
    the same row or id several times; NMS would drop the copies, and the result must not carry
    one segment at several ranks, invariants 7 and 17). Contradicting evidence takes no rank and
    is passed through.
    """
    total = len(refs)
    refs = _first_segment_occurrences(refs)
    segments = [r for r in refs if r.candidate is not None]
    if already_clean or not segments:
        return refs, total - len(refs)
    by_id: dict[str, CandidatePayload] = {}
    for r in segments:
        if r.candidate is not None:
            by_id.setdefault(r.candidate.segment_id, r.candidate)
    if ledger.is_clean_subset(by_id):
        return refs, total - len(refs)
    probe = SegmentSet.build(
        list(by_id.values()),
        nms_clean=False,
        provenance=Provenance(("result",)),
    )
    survivors = frozenset(env.ensure_clean(probe).ids)
    kept = [r for r in refs if r.candidate is None or r.candidate.segment_id in survivors]
    return kept, total - len(kept)


def _first_segment_occurrences(refs: list[_Ref]) -> list[_Ref]:
    seen: set[str] = set()
    unique: list[_Ref] = []
    for ref in refs:
        candidate = ref.candidate
        if candidate is not None and not (ref.evidence is not None and ref.evidence.contradicted):
            if candidate.segment_id in seen:
                continue
            seen.add(candidate.segment_id)
        unique.append(ref)
    return unique


def _items_of(refs: list[_Ref]) -> tuple[list[ResultItem], list[Evidence]]:
    items: list[ResultItem] = []
    contradictions: list[Evidence] = []
    rank = 0
    for ref in refs:
        if ref.evidence is not None and ref.evidence.contradicted:
            contradictions.append(_scrub_evidence(ref.evidence))
            continue
        evidence = None if ref.evidence is None else _scrub_evidence(ref.evidence)
        if ref.candidate is None:
            items.append(ResultItem(kind="episode", episode_id=ref.episode_id, evidence=evidence))
            continue
        rank += 1
        seg = ref.candidate.segment
        items.append(
            ResultItem(
                kind="segment",
                episode_id=seg.episode_id,
                segment_id=seg.segment_id,
                start_sec=float(seg.start_sec),
                end_sec=float(seg.end_sec),
                rank=rank,
                evidence=evidence,
            )
        )
    return items, contradictions


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _cap_items[T: (ResultItem, Evidence)](
    entries: list[T], rows_left: int, bytes_left: int
) -> tuple[list[T], int, int, bool]:
    kept: list[T] = []
    truncated = False
    for entry in entries:
        size = _size(entry.model_dump_json())
        if rows_left <= 0 or size > bytes_left:
            truncated = True
            break
        kept.append(entry)
        rows_left -= 1
        bytes_left -= size
    return kept, rows_left, bytes_left, truncated


def _cap_table(
    table: ResultTable, rows_left: int, bytes_left: int
) -> tuple[ResultTable, int, int, bool]:
    bytes_left -= _size(json.dumps(list(table.columns)))
    kept: list[tuple[object, ...]] = []
    for row in table.rows:
        size = _size(json.dumps(list(row), allow_nan=False))
        if rows_left <= 0 or size > bytes_left:
            break
        kept.append(tuple(row))
        rows_left -= 1
        bytes_left -= size
    truncated = len(kept) < len(table.rows)
    capped = ResultTable(columns=table.columns, rows=tuple(table.rows[: len(kept)]))
    return capped, rows_left, bytes_left, truncated


# --------------------------------------------------------------------------- the primitive
def make_result_primitive(
    env: SdkEnv, meter: BudgetMeter, ledger: SegmentLedger, owner: object
) -> Callable[..., ResultHandle]:
    """The ``ctx.result`` callable of one run (the runtime's own primitive, free of charge class
    ``free``)."""

    def result(
        items: object = None,
        table: object = None,
        unresolved: object = None,
        stop: object = None,
    ) -> ResultHandle:
        meter.check_deadline()
        meter.charge_call("free")
        declared = _declared_stop(stop)
        notes = _declared_unresolved(unresolved)
        try:
            refs, already_clean = _collect(env, ledger, items)
            refs, removed = _clean_segments(env, ledger, refs, already_clean)
            built_items, contradictions = _items_of(refs)
            result_table: ResultTable | None = None
            if table is not None:
                if not isinstance(table, Table):
                    raise _fail("WrongType", "table must come from table(), where(), sort() ...")
                result_table = table.to_result_table()
            max_rows, max_bytes = meter.output_limits()
            truncated = False
            kept_contra, rows_left, bytes_left, cut = _cap_items(
                contradictions, max_rows, max_bytes
            )
            truncated = truncated or cut
            kept_items, rows_left, bytes_left, cut = _cap_items(built_items, rows_left, bytes_left)
            truncated = truncated or cut
            if result_table is not None:
                result_table, rows_left, bytes_left, cut = _cap_table(
                    result_table, rows_left, bytes_left
                )
                truncated = truncated or cut
            if truncated and not (kept_items or kept_contra or result_table):
                raise BudgetExceeded(
                    "output_bytes", "not even the first output entry fits the output size cap"
                )
            if truncated:
                env.provenance.note_output_truncated()
            if removed:
                notes.append(_NMS_NOTE.format(n=removed))
            used_rows = (
                len(kept_items)
                + len(kept_contra)
                + (0 if result_table is None else len(result_table.rows))
            )
            meter.note_output(used_rows, max_bytes - bytes_left)
        except SdkError as exc:
            raise PrimitiveFailure(exc.code, exc.message, exc.hint) from None
        except ValidationError:
            raise _fail("BadResult", "the result could not be built from these values") from None
        return ResultHandle(
            ResultDraft(
                tuple(kept_items),
                tuple(kept_contra),
                result_table,
                tuple(notes[:MAX_UNRESOLVED]),
                declared,
            ),
            owner,
        )

    return result


# --------------------------------------------------------------------------------- finalising
def _merged_unresolved(declared: Iterable[str], caveats: Iterable[Caveat]) -> tuple[str, ...]:
    """The declared texts then every caveat text (caveats are never cut)."""
    texts = [c.text for c in caveats]
    kept = [t for t in declared if t not in texts][: max(0, MAX_UNRESOLVED - len(texts))]
    return (*kept, *texts)


def finalize_result(
    draft: ResultDraft,
    *,
    caveats: tuple[Caveat, ...],
    trace_id: str,
    policy_id: str,
    abandoned: tuple[AbandonedCall, ...] = (),
) -> PolicyResult:
    """The ``PolicyResult`` of a run that reached ``return ctx.result(...)``."""
    empty = not draft.items and (draft.table is None or not draft.table.rows)
    termination: TerminationReason
    if draft.declared_stop is None:
        termination = "no_results" if empty else "objective_satisfied"
    else:
        termination = draft.declared_stop  # type: ignore[assignment]
    return PolicyResult(
        items=draft.items,
        table=draft.table,
        satisfied=termination == "objective_satisfied",
        unresolved=_merged_unresolved(draft.unresolved, caveats),
        contradictions=draft.contradictions,
        termination_reason=termination,
        policy_id=policy_id,
        trace_id=trace_id,
        caveats=caveats,
        abandoned_calls=abandoned,
    )


def failure_result(
    *,
    termination: TerminationReason,
    reason: str,
    caveats: tuple[Caveat, ...],
    trace_id: str,
    policy_id: str | None,
    abandoned: tuple[AbandonedCall, ...] = (),
) -> PolicyResult:
    """The result of a run that did not finish: no items, an honest ``unresolved`` entry."""
    declared = [scrub_text(reason, _MAX_TEXT)] if reason else []
    return PolicyResult(
        satisfied=False,
        unresolved=_merged_unresolved(declared, caveats),
        termination_reason=termination,
        policy_id=policy_id,
        trace_id=trace_id,
        caveats=caveats,
        abandoned_calls=abandoned,
    )
