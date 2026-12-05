"""Brute-force expected hits, derived from the planted FACTS only (never from a backend).

``expected_hits(scenario_id, semantics)`` scans the planted documents and applies the NORMATIVE
backend semantics of ADR-0010 (addendum A1-A13) written out here independently of every backend
(``itertools.combinations`` over token positions instead of the reference backend's recursion;
explicit word-set intersection instead of BM25; tag lookup instead of cosine).

:class:`BackendSemantics` names the knobs on which a backend may legitimately differ from the
normative text, and each knob flips an expectation, so a wrong oracle assumption is detectable:

* ``event_gap``: ``per_gap`` (A1, normative) vs ``total_budget`` (Lucene-style slop);
* ``event_scores``: ``inverse_gap`` (A1: ``1 / (1 + minimum total gap)``) vs ``flat`` (every match
  scores 1.0, ties by id: the deliberately conservative reading of the reference backend);
* ``nms_*``: the Temporal-IoU threshold and whether IoU == threshold suppresses (it must not);
* ``strict_lexical_membership``: bm25f returns EXACTLY the documents sharing a query word (A3,
  A5). A backend with a stemming analyzer may set it False.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final, Literal, cast

from robosearch.schemas import (
    ALL_FILTERABLE_FIELDS,
    VECTOR_KEY_TARGET_FIELD,
    FilterKind,
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    SegmentDocument,
)
from tests.integration.scenarios.corpus import PlantedCorpus, build_planted_corpus
from tests.integration.scenarios.specs import (
    CheckSpec,
    ScenarioSpec,
    get_scenario,
    intended_plan,
)
from tests.p6_fixtures import list_filter_matches

ORDERED_LEGS: Final[frozenset[str]] = frozenset({"param_only", "event_phrase"})
_WORD: Final = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class BackendSemantics:
    event_gap: Literal["per_gap", "total_budget"] = "per_gap"
    event_scores: Literal["inverse_gap", "flat"] = "inverse_gap"
    nms_iou_threshold: float = 0.3
    nms_suppress_on_equal: bool = False
    strict_lexical_membership: bool = True


NORMATIVE: Final = BackendSemantics()
REFERENCE_BACKEND: Final = BackendSemantics(event_scores="flat")


@dataclass(frozen=True)
class ExpectedHits:
    """What one check must return, derived from the facts."""

    check_id: str
    leg: str
    mode: Literal["exact", "top", "filtered"]
    ids: tuple[str, ...]  # oracle order when ``ordered`` else sorted ids
    ordered: bool
    scores: tuple[float, ...] | None  # oracle scores aligned with ``ids`` (exact checks)
    absent: frozenset[str]  # must not appear anywhere in the returned list
    outranked: frozenset[str]  # must not appear within the first ``len(ids)`` results
    allowed: frozenset[str] | None  # when set, every returned id must be inside


# ------------------------------------------------------------------------------ primitives
def _value(doc: SegmentDocument, dotted: str) -> object:
    node: object = doc
    for part in dotted.split("."):
        node = getattr(node, part)
    return node


def passes_filter(doc: SegmentDocument, rf: RangeFilter) -> bool:
    """Independent exact filter semantics (``gte`` / ``lte`` inclusive; the list field
    ``mjcf_entities``: contains / contains any, ADR-0021 D-8)."""
    value = _value(doc, rf.field)
    if value is None:
        return False
    kind = ALL_FILTERABLE_FIELDS[rf.field]
    if kind is FilterKind.string_list:
        assert isinstance(value, tuple)
        return list_filter_matches(cast("tuple[str, ...]", value), rf)
    if kind is FilterKind.numeric:
        assert isinstance(value, (int, float)) and not isinstance(value, bool)
        x = float(value)
        if rf.gte is not None and not x >= rf.gte:
            return False
        if rf.lte is not None and not x <= rf.lte:
            return False
        if rf.eq is not None and x != float(rf.eq):
            return False
        return rf.in_ is None or any(x == float(v) for v in rf.in_)
    plain: object = value.value if isinstance(value, Enum) else value
    if rf.eq is not None:
        return plain == rf.eq
    assert rf.in_ is not None
    return any(plain == v for v in rf.in_)


def passes_all(doc: SegmentDocument, filters: Iterable[RangeFilter]) -> bool:
    return all(passes_filter(doc, f) for f in filters)


def event_min_gap(
    tokens: Sequence[str],
    query: Sequence[str],
    max_gap: int,
    *,
    ordered: bool,
    gap_mode: Literal["per_gap", "total_budget"] = "per_gap",
) -> int | None:
    """Minimum total gap over all valid matches of ``query`` in ``tokens`` (None: no match).

    A match is a set of distinct increasing positions carrying the tokens (in query order when
    ``ordered``, in some permutation otherwise). ``per_gap``: each adjacent pair has at most
    ``max_gap`` tokens between; ``total_budget``: all gaps together have at most ``max_gap``.
    """
    orders = [tuple(query)] if ordered else sorted(set(itertools.permutations(query)))
    best: int | None = None
    for order in orders:
        for pos in itertools.combinations(range(len(tokens)), len(order)):
            if any(tokens[p] != q for p, q in zip(pos, order, strict=True)):
                continue
            gaps = [pos[i + 1] - pos[i] - 1 for i in range(len(pos) - 1)]
            ok = all(g <= max_gap for g in gaps) if gap_mode == "per_gap" else sum(gaps) <= max_gap
            if ok and (best is None or sum(gaps) < best):
                best = sum(gaps)
    return best


def words_of(text: str) -> frozenset[str]:
    return frozenset(_WORD.findall(text.lower()))


def doc_words(doc: SegmentDocument) -> frozenset[str]:
    """Words of the four bm25f fields (A5): task, events, both captions, entities."""
    return words_of(
        " ".join(
            [
                doc.params.task_type,
                doc.event_sequence_tokens,
                doc.auto_caption_en,
                doc.auto_caption_ja,
                " ".join(doc.mjcf_entities),
            ]
        )
    )


def temporal_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def nms_survivors(
    ranked: Sequence[SegmentDocument], threshold: float, *, suppress_on_equal: bool
) -> list[SegmentDocument]:
    """Greedy per-episode Temporal IoU NMS in rank order (suppress only IoU > threshold)."""
    kept: list[SegmentDocument] = []
    for doc in ranked:
        suppressed = False
        for other in kept:
            if other.episode_id != doc.episode_id:
                continue
            iou = temporal_iou((doc.start_sec, doc.end_sec), (other.start_sec, other.end_sec))
            if iou > threshold or (suppress_on_equal and iou == threshold):
                suppressed = True
                break
        if not suppressed:
            kept.append(doc)
    return kept


def boost_score(doc: SegmentDocument, plan: ParsedSearchPlan) -> float:
    return sum(b.weight for b in plan.soft_boosts if passes_filter(doc, b.filter))


# ------------------------------------------------------------------------------ oracle core
def _sorted_ids(docs: Iterable[SegmentDocument]) -> tuple[str, ...]:
    return tuple(sorted(d.segment_id for d in docs))


def _ranked(
    leg: str,
    check: CheckSpec,
    plan: ParsedSearchPlan,
    pool: Sequence[SegmentDocument],
    sem: BackendSemantics,
) -> tuple[list[tuple[SegmentDocument, float]], bool]:
    """Exact membership of one leg with the normative order where one exists."""
    channel, _, key = leg.partition(":")
    if channel == "param_only":
        rows = [(d, boost_score(d, plan)) for d in pool]
        rows.sort(key=lambda r: (-r[1], r[0].segment_id))
        return rows, True
    if channel == "event_phrase":
        query = plan.event_query
        assert query is not None
        wanted = [str(t) for t in query.tokens]
        rows: list[tuple[SegmentDocument, float]] = []
        for d in pool:
            gap = event_min_gap(
                d.event_sequence_tokens.split(),
                wanted,
                query.max_gap,
                ordered=query.ordered,
                gap_mode=sem.event_gap,
            )
            if gap is not None:
                rows.append((d, 1.0 / (1.0 + gap) if sem.event_scores == "inverse_gap" else 1.0))
        rows.sort(key=lambda r: (-r[1], r[0].segment_id))
        return rows, True
    if channel == "sax_ngram":
        wanted_tokens = {f: set(t.split()) for f, t in check.sax.items()}
        out = [
            (d, 1.0)
            for d in pool
            if any(
                wanted_tokens[f] & set(str(getattr(d, f"sax_tokens_{f}")).split())
                for f in wanted_tokens
            )
        ]
        return sorted(out, key=lambda r: r[0].segment_id), False
    if channel == "bm25f":
        terms = words_of(plan.lexical_query or "")
        return sorted(
            [(d, 1.0) for d in pool if terms & doc_words(d)], key=lambda r: r[0].segment_id
        ), False
    field = VECTOR_KEY_TARGET_FIELD[QueryVectorKey(key)]
    have = [(d, 1.0) for d in pool if getattr(d.vectors, field) is not None]
    return sorted(have, key=lambda r: r[0].segment_id), False


def expected_for_check(
    scenario: ScenarioSpec, check: CheckSpec, corpus: PlantedCorpus, sem: BackendSemantics
) -> ExpectedHits:
    plan = intended_plan(scenario, check.patch)
    pool = [d for d in corpus.docs if passes_all(d, plan.hard_filters)]
    absent = frozenset(corpus.resolve_all(check.absent))
    outranked = frozenset(corpus.resolve_all(check.outranked))
    leg = check.leg
    if leg.startswith("nms:"):
        rows, _ = _ranked(leg[4:], check, plan, pool, sem)
        kept = nms_survivors(
            [d for d, _ in rows], sem.nms_iou_threshold, suppress_on_equal=sem.nms_suppress_on_equal
        )
        ids = tuple(d.segment_id for d in kept)
        return ExpectedHits(check.id, leg, "exact", ids, True, None, absent, outranked, None)

    rows, ordered = _ranked(leg, check, plan, pool, sem)
    channel, _, key = leg.partition(":")
    allowed: frozenset[str] | None = None
    if channel == "bm25f" and sem.strict_lexical_membership:
        allowed = frozenset(d.segment_id for d, _ in rows)
    if check.mode == "top":
        if channel == "param_only":
            rows = [r for r in rows if r[1] > 0.0]
        elif channel == "bm25f":
            terms = words_of(plan.lexical_query or "")
            rows = [r for r in rows if terms <= doc_words(r[0])]
        elif channel.startswith("ann_"):
            field = VECTOR_KEY_TARGET_FIELD[QueryVectorKey(key)]
            assert check.concept is not None, f"{check.id}: top-mode ANN needs a concept"
            tagged = corpus.concept_ids(field, check.concept)
            rows = [r for r in rows if r[0].segment_id in tagged]
        else:
            raise ValueError(f"{check.id}: mode 'top' is not defined for {channel}")
        ordered = ordered and channel == "param_only"
    if check.mode == "filtered":
        ordered = False  # a pool-membership check: order is covered by the other checks
    ids = tuple(d.segment_id for d, _ in rows) if ordered else _sorted_ids(d for d, _ in rows)
    scores = tuple(s for _, s in rows) if ordered and check.mode == "exact" else None
    return ExpectedHits(check.id, leg, check.mode, ids, ordered, scores, absent, outranked, allowed)


def expected_hits(
    scenario_id: str,
    semantics: BackendSemantics = NORMATIVE,
    *,
    corpus: PlantedCorpus | None = None,
) -> dict[str, ExpectedHits]:
    """Expected hits of every check of a scenario, by brute force over the planted facts.

    Pure function of the corpus and the scenario spec: no backend, no router, no embedder.
    """
    if corpus is None:
        from tests.integration.contract_support import dims_of

        corpus = build_planted_corpus(dims_of())
    scenario = get_scenario(scenario_id)
    return {c.id: expected_for_check(scenario, c, corpus, semantics) for c in scenario.checks}
