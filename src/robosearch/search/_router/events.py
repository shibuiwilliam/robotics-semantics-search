"""Event phrases -> ``EventQuery``: tokens, order (``onear``/``near``) and slop (``max_gap``).

A mention is *event-like* when it is an ``event`` glossary entry or a ``failure_mode`` entry that
has a linked event (``slip`` -> ``TANGENTIAL_SLIP``). Consecutive event-like mentions joined by a
connector (``then``, ``followed by``, ``right after``, ``直後に``, ``と``) form a chain; the first
chain of two or more becomes the query. Direction is language dependent: English ``B after A``
and Japanese ``AのあとにB`` both mean A then B, English ``A before B`` is A then B but Japanese
``AのまえにB`` is B then A. A lone event-like mention gives a single-token query (``max_gap=0``).
"""

from __future__ import annotations

import dataclasses
import itertools
import re
from dataclasses import dataclass, field
from typing import Final

from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.search import EventQuery

from .config import EventsConfig
from .lexicon import Mention
from .notes import RouterNote
from .text import find_literal, parse_kanji_number


@dataclass(frozen=True, slots=True)
class EventLike:
    """An event-like mention with its event token (``index`` is into the mention tuple)."""

    index: int
    mention: Mention
    token: PhysicsEventType
    from_failure: bool
    promoted: bool = False  # a generic word that is an event only inside an explicit sequence


@dataclass(frozen=True, slots=True)
class _Connector:
    start: int  # absolute offsets of the matched surface
    end: int
    direction: str
    immediate: bool


@dataclass(slots=True)
class EventParse:
    query: EventQuery | None = None
    chain: tuple[EventLike, ...] = ()  # event-like mentions consumed by the query, text order
    consumed: list[tuple[int, int]] = field(default_factory=lambda: [])  # connector surfaces
    notes: list[RouterNote] = field(default_factory=lambda: [])


class EventRules:
    """Compiled event rules of an :class:`EventsConfig` (immutable, thread-safe)."""

    def __init__(self, cfg: EventsConfig) -> None:
        self._cfg: Final = cfg
        items: list[tuple[str, int, str, bool]] = []
        for order, spec in enumerate(cfg.connectors):
            items.extend((s, order, spec.direction, spec.immediate) for s in spec.surfaces)
        items.sort(key=lambda it: (-len(it[0]), it[1]))
        self._connectors: Final = tuple(items)
        self._gap_patterns: Final = tuple(re.compile(p) for p in cfg.explicit_gap_patterns)
        self._leading: Final = tuple(re.compile(p) for p in cfg.leading_forward_patterns)
        self._markers: Final = tuple(sorted(cfg.order_markers, key=lambda m: -len(m)))
        self._axes: Final = tuple(
            (
                spec,
                tuple(re.compile(p) for p in spec.before),
                tuple(re.compile(p) for p in spec.after),
            )
            for spec in cfg.axis_refine
        )

    # ------------------------------------------------------------------------------- explicit
    def explicit_gap(self, text: str) -> tuple[int, tuple[int, int]] | None:
        """``within 2 events`` / ``2イベント以内`` -> (slop, span); first match wins."""
        for pattern in self._gap_patterns:
            m = pattern.search(text)
            if m is None:
                continue
            raw = m.group("n")
            value = float(raw) if raw.isdigit() else parse_kanji_number(raw)
            if value is None:
                continue
            return min(int(value), self._cfg.max_explicit_gap), (m.start(), m.end())
        return None

    def order_marker(self, text: str) -> tuple[int, int] | None:
        """Span of ``in that order`` and the like (the enumerated events happen in this order)."""
        for marker in self._markers:
            hits = find_literal(text, marker)
            if hits:
                return hits[0], hits[0] + len(marker)
        return None

    def refine(self, text: str, like: EventLike) -> tuple[EventLike, tuple[int, int] | None]:
        """Retarget a generic event to its axis variant (``force spiked sideways along x``)."""
        m = like.mention
        for spec, before, after in self._axes:
            if like.token is not spec.base:
                continue
            tail = text[m.end : m.end + 40]
            for pattern in after:
                hit = pattern.match(tail)
                token = spec.tokens.get(hit.group("axis")) if hit is not None else None
                if hit is not None and token is not None:
                    span = (m.end + hit.start(), m.end + hit.end())
                    return dataclasses.replace(like, token=token), span
            base = max(0, m.start - 30)
            head = text[base : m.start]
            for pattern in before:
                hit = pattern.search(head)
                token = spec.tokens.get(hit.group("axis")) if hit is not None else None
                if hit is not None and token is not None and hit.end() == len(head):
                    return dataclasses.replace(like, token=token), (base + hit.start(), m.start)
        return like, None

    # ----------------------------------------------------------------------------- connectors
    def _connector(self, text: str, left: Mention, right: Mention) -> _Connector | None:
        gap = text[left.end : right.start]
        if len(gap) > self._cfg.max_connector_chars:
            return None
        found: _Connector | None = None
        for surface, _order, direction, immediate in self._connectors:
            if direction == "unordered" and len(gap.strip()) > self._cfg.max_unordered_chars:
                continue
            offsets = find_literal(gap, surface)
            if offsets:
                start = left.end + offsets[0]
                found = _Connector(start, start + len(surface), direction, immediate)
                break  # longest surface first
        lead = text[max(0, left.start - 24) : left.start]
        weak = found is None or found.direction == "unordered"
        if weak and len(gap.strip()) <= 3 and any(p.search(lead) for p in self._leading):
            return _Connector(left.end, left.end, "forward", False)
        return found

    def _gap_for(self, links: list[_Connector], *, marker: bool = False) -> int:
        cfg = self._cfg
        unordered = cfg.sequence_gap if marker else cfg.unordered_gap
        gaps = [
            unordered
            if c.direction == "unordered"
            else (cfg.immediate_gap if c.immediate else cfg.sequence_gap)
            for c in links
        ]
        return max(gaps)

    # ------------------------------------------------------------------------------------ build
    def build(self, text: str, events: list[EventLike], explicit_gap: int | None) -> EventParse:
        """Choose the event query from the event-like mentions (text order)."""
        out = EventParse()
        events = self._without_loose_promotions(text, events)
        if not events:
            return out
        chains: list[tuple[list[EventLike], list[_Connector]]] = []
        current: list[EventLike] = [events[0]]
        links: list[_Connector] = []
        for prev, nxt in itertools.pairwise(events):
            connector = self._connector(text, prev.mention, nxt.mention)
            if connector is None:
                chains.append((current, links))
                current, links = [nxt], []
            else:
                current.append(nxt)
                links.append(connector)
        chains.append((current, links))
        for members, member_links in chains:
            if len(members) >= 2:
                marker = self.order_marker(text)
                if marker is not None:
                    out.consumed.append(marker)
                self._finish_chain(
                    out, members, member_links, explicit_gap, marker=marker is not None
                )
                return out
        single = next((e for e in events if not e.from_failure and not e.promoted), None)
        if single is not None:
            out.chain = (single,)
            out.query = EventQuery(
                tokens=(single.token,), max_gap=self._cfg.single_gap, ordered=True
            )
        return out

    def _without_loose_promotions(self, text: str, events: list[EventLike]) -> list[EventLike]:
        """Drop promoted mentions that no explicit (non-``and``) connector links to a neighbour."""
        if not any(e.promoted for e in events):
            return events
        keep: list[EventLike] = []
        for i, e in enumerate(events):
            if not e.promoted:
                keep.append(e)
                continue
            neighbours = [events[j] for j in (i - 1, i + 1) if 0 <= j < len(events)]
            for n in neighbours:
                left, right = (n, e) if n.mention.start < e.mention.start else (e, n)
                connector = self._connector(text, left.mention, right.mention)
                if connector is not None and connector.direction != "unordered":
                    keep.append(e)
                    break
        return keep

    def _finish_chain(
        self,
        out: EventParse,
        members: list[EventLike],
        links: list[_Connector],
        explicit_gap: int | None,
        *,
        marker: bool = False,
    ) -> None:
        directions = {c.direction for c in links}
        tokens = [m.token for m in members]
        ordered = True
        if directions == {"backward"}:
            tokens.reverse()
        elif directions != {"forward"}:
            resolved = _resolve_order(members, links, unordered_forward=marker)
            if resolved is not None:
                tokens = resolved
            else:
                ordered = False
                if "unordered" not in directions:
                    out.notes.append(
                        RouterNote("mixed_event_direction", " ".join(sorted(directions)))
                    )
        gap = explicit_gap if explicit_gap is not None else self._gap_for(links, marker=marker)
        out.chain = tuple(members)
        out.consumed = [(c.start, c.end) for c in links if c.end > c.start]
        out.query = EventQuery(tokens=tuple(tokens), max_gap=gap, ordered=ordered)


def _resolve_order(
    members: list[EventLike], links: list[_Connector], *, unordered_forward: bool
) -> list[PhysicsEventType] | None:
    """The single event order implied by mixed-direction links, or None if it is not unique.

    Mentions of the same token are one node (``A before B, ... A then C`` -> ``B A C``), a
    ``backward`` link reverses its pair and an ``unordered`` link constrains nothing (unless an
    order marker such as ``in that order`` makes it forward). Cycles and partial orders give None.
    """
    nodes: list[PhysicsEventType] = list(dict.fromkeys(m.token for m in members))
    if len(nodes) < 2:
        return None
    after: dict[PhysicsEventType, set[PhysicsEventType]] = {n: set() for n in nodes}
    for left, right, link in zip(members, members[1:], links, strict=False):
        first, second = left.token, right.token
        if link.direction == "backward":
            first, second = second, first
        elif link.direction == "unordered" and not unordered_forward:
            continue
        if first is not second:
            after[first].add(second)
    indegree = {n: 0 for n in nodes}
    for successors in after.values():
        for n in successors:
            indegree[n] += 1
    order: list[PhysicsEventType] = []
    ready: list[PhysicsEventType] = [n for n in nodes if indegree[n] == 0]
    while ready:
        if len(ready) != 1:
            return None
        (current,) = ready
        order.append(current)
        ready = []
        for n in after[current]:
            indegree[n] -= 1
            if indegree[n] == 0:
                ready.append(n)
    return order if len(order) == len(nodes) else None
