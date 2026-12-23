"""The answer of a run as a scorer sees it (task P8-B3a; frozen tasks README "Scorers").

:func:`extract_answer` flattens a stored :class:`~robosearch.schemas.PolicyResult` into an
:class:`Answer`: plain tuples and strings, no handles. The scorers (``scorers.py``) read only this
view, so a scorer test can build an answer by hand and the scorers never touch a result object, a
file or the gold directory.

Extraction rules (the frozen README, section "Scorers"):

* ``item_ids`` is the **raw list**, one entry per result item in order: the ``episode_id`` of the
  item (a segment item is mapped to the episode of its segment). Duplicates are kept here; the
  set-based scorers ignore them (README: "Duplicates are ignored (sets)") and the T5 verifier reads
  the raw list for its explicit ``unique_ids`` constraint (see ``scorers.constraint_sat``).
* ``item_pairs`` are ``<episode_id>><twin_id>`` strings of the items whose ``Evidence`` names a
  twin (``facts["twin_id"]``); the episode is the evidence subject. ``table_pairs`` are the same
  strings of the rows of a table that has the columns ``episode_id`` and ``twin_id`` (gap G-1 of
  ``casp-dev-07``, D-095: a pair table is as good as one ``Evidence`` per pair).
* the table is a list of ``column -> cell`` mappings; the column names are those the policy chose.
* ``own_unresolved`` is ``unresolved`` without the runtime's automatic caveat texts: only an entry
  the policy wrote itself (or a failure reason the runtime wrote) counts as "states why".
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from robosearch.schemas import CellValue, PolicyResult

__all__ = ["PAIR_SEPARATOR", "Answer", "extract_answer", "missing_answer"]

PAIR_SEPARATOR = ">"
"""Between the episode id and the twin id of a pair (``<episode_id>><twin_id>``)."""

_RUNTIME_ENDS: frozenset[str] = frozenset({"error", "budget_exhausted", "stopped"})


@dataclass(frozen=True, slots=True)
class Answer:
    """What a result says, as plain values (see the module docstring)."""

    item_ids: tuple[str, ...]
    item_pairs: tuple[str, ...]
    columns: tuple[str, ...]
    rows: tuple[Mapping[str, CellValue], ...]
    unresolved: tuple[str, ...]
    own_unresolved: tuple[str, ...]
    termination_reason: str
    fell_back: bool = False
    caveat_codes: tuple[str, ...] = ()
    has_result: bool = True

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    @property
    def n_rows(self) -> int:
        return len(self.rows)

    @property
    def table_pairs(self) -> tuple[str, ...]:
        """Pairs from ``episode_id`` and ``twin_id`` cells of the table rows (strings only)."""
        pairs: list[str] = []
        for row in self.rows:
            episode, twin = row.get("episode_id"), row.get("twin_id")
            if isinstance(episode, str) and isinstance(twin, str) and episode and twin:
                pairs.append(f"{episode}{PAIR_SEPARATOR}{twin}")
        return tuple(pairs)

    @property
    def all_pairs(self) -> tuple[str, ...]:
        """Pairs from Evidence items first, then from the table (duplicates kept)."""
        return (*self.item_pairs, *self.table_pairs)

    @property
    def ended_by_return(self) -> bool:
        """True when the answer came from the run's own ``return ctx.result(...)``: not a failure
        written by the runtime (``error``, ``budget_exhausted``, ``stopped``) and not a fallback."""
        return (
            self.has_result and not self.fell_back and self.termination_reason not in _RUNTIME_ENDS
        )


def missing_answer() -> Answer:
    """The answer of a task that has no stored result: empty, ended by nothing."""
    return Answer(
        item_ids=(),
        item_pairs=(),
        columns=(),
        rows=(),
        unresolved=(),
        own_unresolved=(),
        termination_reason="missing",
        has_result=False,
    )


def extract_answer(result: PolicyResult | None) -> Answer:
    """The :class:`Answer` of a stored result (``None``: a task without a result)."""
    if result is None:
        return missing_answer()
    ids: list[str] = []
    pairs: list[str] = []
    for item in result.items:
        ids.append(item.episode_id)
        evidence = item.evidence
        if evidence is None:
            continue
        twin = evidence.facts.get("twin_id")
        if isinstance(twin, str) and twin:
            pairs.append(f"{evidence.subject.episode_id}{PAIR_SEPARATOR}{twin}")
    columns: tuple[str, ...] = ()
    rows: list[Mapping[str, CellValue]] = []
    if result.table is not None:
        columns = tuple(result.table.columns)
        rows = [dict(zip(columns, row, strict=True)) for row in result.table.rows]
    caveat_texts = {c.text for c in result.caveats}
    return Answer(
        item_ids=tuple(ids),
        item_pairs=tuple(pairs),
        columns=columns,
        rows=tuple(rows),
        unresolved=tuple(result.unresolved),
        own_unresolved=tuple(u for u in result.unresolved if u not in caveat_texts),
        termination_reason=result.termination_reason,
        fell_back=result.fell_back,
        caveat_codes=tuple(c.code for c in result.caveats),
    )
