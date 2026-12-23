"""System B1: the existing search path (ADR-0024 D-9, D-13; task P8-B3a).

B1 answers a question with what the product does today: the query text goes through the injected
orchestrator (the rule router, with the same reranker, embedders and NMS as every other system:
one shared orchestrator configuration, D-13) and the displayed segments, already Temporal-IoU-NMS
cleaned (invariant 7), become the result items. It never writes a table and never aggregates: on
the compositional classes it is expected to fail, and that is the point of the baseline.

:func:`b1_answer` is also the **fallback** of system P (``fell_back=True``): when the generator
loop ends without a usable result the harness answers with B1 and marks it.

The result carries the run-level caveat of a non-exhaustive search (the same text and code as
``ctx.search``), ``policy_id=None`` and ``trace_id`` of the task; ``satisfied`` follows
``termination_reason`` (``objective_satisfied`` with items, ``no_results`` without). A failing
search (an exception of the orchestrator) is an honest ``error`` result with a scrubbed reason,
never a raise.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import ValidationError

from robosearch.casp.lang import scrub_text
from robosearch.casp.runtime_result import failure_result
from robosearch.casp.sdk import RunProvenance
from robosearch.schemas import (
    CASP_SEARCH_MAX_TOP_K,
    CandidatePayload,
    PolicyResult,
    ResultItem,
    TaskRecord,
)

__all__ = ["B1_NOTE", "B1Search", "b1_answer"]

B1_NOTE = "answered by the existing search path (B1): segments only, no aggregation"
"""The honest ``unresolved`` line of a B1 answer."""


class B1Search(Protocol):
    """The part of ``SearchOrchestrator`` that B1 uses (the real class satisfies it)."""

    def search(self, text: str | None = None, *, top_k: int | None = None) -> _Response: ...


class _Response(Protocol):
    @property
    def candidates(self) -> tuple[CandidatePayload, ...]: ...


def _items(candidates: tuple[CandidatePayload, ...]) -> tuple[ResultItem, ...]:
    items: list[ResultItem] = []
    for rank, candidate in enumerate(candidates, 1):
        segment = candidate.segment
        try:
            items.append(
                ResultItem(
                    kind="segment",
                    episode_id=segment.episode_id,
                    segment_id=segment.segment_id,
                    start_sec=float(segment.start_sec),
                    end_sec=float(segment.end_sec),
                    rank=rank,
                )
            )
        except ValidationError:
            continue  # a stored interval that is not a valid result item is left out, not invented
    return tuple(items)


def b1_answer(
    orchestrator: B1Search,
    task: TaskRecord,
    *,
    language: str = "en",
    trace_id: str,
    top_k: int = CASP_SEARCH_MAX_TOP_K,
    fell_back: bool = False,
) -> PolicyResult:
    """The B1 answer to ``task`` (see the module docstring); never raises for a failed search."""
    text = task.text_en if language == "en" else task.text_ja
    provenance = RunProvenance()
    provenance.note_call("search", exhaustive=False)
    caveats = provenance.caveats()
    try:
        response = orchestrator.search(text, top_k=top_k)
        items = _items(response.candidates)
    except Exception as exc:  # the baseline must report a failing search, not abort the run
        reason = scrub_text(f"B1 search failed: {type(exc).__name__}", 200)
        failed = failure_result(
            termination="error", reason=reason, caveats=caveats, trace_id=trace_id, policy_id=None
        )
        return failed.model_copy(update={"fell_back": fell_back})
    termination = "objective_satisfied" if items else "no_results"
    return PolicyResult(
        items=items,
        satisfied=bool(items),
        unresolved=(B1_NOTE, *(c.text for c in caveats)),
        termination_reason=termination,
        policy_id=None,
        trace_id=trace_id,
        fell_back=fell_back,
        caveats=caveats,
    )
