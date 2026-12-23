"""A hermetic ``SearchPrimitiveHost`` for the S2 tests: fake segments, hard filters, NMS, shaping.

``FakeSearchHost`` records every call, applies the hard filters of a request over in-memory
``SegmentDocument`` objects, honours ``within_*`` through the same rule the real host imports
(:func:`~robosearch.casp.sdk.retrieval.within_mode_for`: hard filter up to the cap, else a
post-filter of the fused top ``fused_limit``), and runs the real Temporal IoU NMS
(``search.postprocess.nms_per_episode``) and the per-episode cap before the top-K cut, as the
orchestrator does. It ranks by caption word overlap and then ``segment_id``: it tests the plumbing,
not retrieval quality. The file also tests the fake itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pytest

from robosearch.casp.base import HostSearchResult, SearchPrimitiveHost, WithinMode
from robosearch.casp.sdk.retrieval import WITHIN_HARD_FILTER_MAX_IDS, within_mode_for
from robosearch.schemas import (
    CandidatePayload,
    EpisodeRecord,
    EventQuery,
    EvidencePins,
    OutcomeRelation,
    PhysicsEventType,
    RangeFilter,
    RankingProfile,
    SegmentDocument,
    VariationAxis,
    VariationRequest,
)
from robosearch.search.postprocess import nms_per_episode
from robosearch.search.variation import SeedHasNoObjectError, axis_value

from ._fakes import EVENTS, build_family_corpus, default_structure, eid

pytestmark = pytest.mark.unit

GL = PhysicsEventType.GRASP_LOSS
OD = PhysicsEventType.OBJECT_DROP


def _value(doc: SegmentDocument, path: str) -> Any:
    obj: Any = doc
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj.value if isinstance(obj, Enum) else obj


def matches_filter(doc: SegmentDocument, flt: RangeFilter) -> bool:
    """Exact filter semantics of the index backends (list field: contains / contains any)."""
    value = _value(doc, flt.field)
    if isinstance(value, list):
        wanted = [flt.eq] if flt.eq is not None else list(flt.in_ or ())
        return any(w in value for w in wanted)
    if flt.eq is not None:
        return bool(value == flt.eq)
    if flt.in_ is not None:
        return value in flt.in_
    ok = True
    if flt.gte is not None:
        ok = ok and value >= flt.gte
    if flt.lte is not None:
        ok = ok and value <= flt.lte
    return ok


def event_matches(tokens: Sequence[str], query: EventQuery) -> bool:
    """Phrase with a per-gap bound (ordered), or all tokens present (unordered)."""
    wanted = [t.value for t in query.tokens]
    if not query.ordered:
        return all(t in tokens for t in wanted)

    def walk(index: int, last: int) -> bool:
        if index == len(wanted):
            return True
        start = 0 if last < 0 else last + 1
        stop = len(tokens) if last < 0 else min(len(tokens), last + 2 + query.max_gap)
        return any(tokens[p] == wanted[index] and walk(index + 1, p) for p in range(start, stop))

    return walk(0, -1)


@dataclass
class FakeSearchHost:
    """Satisfies ``SearchPrimitiveHost`` over ``docs``; ``calls`` records every request."""

    docs: Sequence[SegmentDocument]
    embedders_available: bool = True
    fused_limit: int = 300
    fail_with: BaseException | None = None
    calls: list[dict[str, Any]] = field(default_factory=lambda: [])
    index_name: str = "fake-index"

    def pins(self) -> EvidencePins:
        return EvidencePins(
            index_manifest_hash="a" * 64,
            catalog_run_id="synthetic-run",
            corpus_fingerprint="fake",
        )

    # ---------------------------------------------------------------- shared tail of a request
    def _finish(
        self,
        ranked: list[SegmentDocument],
        *,
        top_k: int,
        max_per_episode: int | None,
        within_ids: Sequence[str] | None,
        within_kind: str,
        extra: Callable[[CandidatePayload], bool] | None = None,
    ) -> HostSearchResult:
        mode: WithinMode = within_mode_for(None if within_ids is None else len(within_ids))
        fused = ranked
        if within_ids is not None:
            keep = set(within_ids)

            def inside(d: SegmentDocument) -> bool:
                return (d.episode_id if within_kind == "episode" else d.segment_id) in keep

            if mode == "hard_filter":
                fused = [d for d in fused if inside(d)]
                fused = fused[: self.fused_limit]
                before = len(fused)
            else:
                fused = fused[: self.fused_limit]
                before = len(fused)
                fused = [d for d in fused if inside(d)]
        else:
            fused = fused[: self.fused_limit]
            before = len(fused)
        payloads = [
            CandidatePayload(segment=d, rrf_score=1.0 / (i + 1)) for i, d in enumerate(fused)
        ]
        survivors = nms_per_episode(payloads)
        if extra is not None:
            survivors = [c for c in survivors if extra(c)]
        if max_per_episode is not None:
            seen: dict[str, int] = {}
            capped: list[CandidatePayload] = []
            for c in survivors:
                n = seen.get(c.segment.episode_id, 0)
                if n < max_per_episode:
                    capped.append(c)
                    seen[c.segment.episode_id] = n + 1
            survivors = capped
        shown = survivors[:top_k]
        return HostSearchResult(
            query_id="q-fake",
            candidates=tuple(shown),
            scores=tuple(c.rrf_score for c in shown),
            n_fused=len(fused),
            n_fused_before_filter=before,
            within_mode=mode,
        )

    # ------------------------------------------------------------------------------- search
    def search(
        self,
        *,
        text: str | None = None,
        filters: Sequence[RangeFilter] = (),
        event: EventQuery | None = None,
        profile: RankingProfile | None = None,
        usecase: str | None = None,
        top_k: int = 20,
        max_per_episode: int | None = None,
        within_episode_ids: Sequence[str] | None = None,
        within_segment_ids: Sequence[str] | None = None,
    ) -> HostSearchResult:
        self.calls.append(
            {
                "method": "search",
                "text": text,
                "filters": tuple(filters),
                "event": event,
                "profile": profile,
                "usecase": usecase,
                "top_k": top_k,
                "max_per_episode": max_per_episode,
                "within_episode_ids": within_episode_ids,
                "within_segment_ids": within_segment_ids,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        assert within_episode_ids is None or within_segment_ids is None
        docs = [d for d in self.docs if all(matches_filter(d, f) for f in filters)]
        if event is not None:
            docs = [d for d in docs if event_matches(d.event_sequence_tokens.split(), event)]
        words = [] if text is None else text.lower().split()
        ranked = sorted(
            docs,
            key=lambda d: (-sum(w in d.auto_caption_en.lower() for w in words), d.segment_id),
        )
        within = within_episode_ids if within_episode_ids is not None else within_segment_ids
        return self._finish(
            ranked,
            top_k=top_k,
            max_per_episode=max_per_episode,
            within_ids=within,
            within_kind="episode" if within_episode_ids is not None else "segment",
        )

    # ------------------------------------------------------------------------------ similar
    def similar(
        self,
        segment_id: str,
        *,
        top_k: int = 20,
        filters: Sequence[RangeFilter] = (),
        variation: VariationRequest | None = None,
        usecase: str | None = None,
        max_per_episode: int | None = None,
    ) -> HostSearchResult:
        self.calls.append(
            {
                "method": "similar",
                "segment_id": segment_id,
                "top_k": top_k,
                "filters": tuple(filters),
                "variation": variation,
                "usecase": usecase,
                "max_per_episode": max_per_episode,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        seed = next((d for d in self.docs if d.segment_id == segment_id), None)
        if seed is None:
            raise LookupError(f"example segment {segment_id!r} is not in the index")
        plan = variation or VariationRequest()
        for axis in (*plan.effective_keep, *plan.effective_vary):
            if axis is VariationAxis.object_entity and axis_value(seed, axis) is None:
                raise SeedHasNoObjectError(segment_id)
        docs = [
            d
            for d in self.docs
            if d.segment_id != segment_id
            and all(matches_filter(d, f) for f in filters)
            and all(axis_value(d, a) == axis_value(seed, a) for a in plan.effective_keep)
            and all(axis_value(d, a) != axis_value(seed, a) for a in plan.effective_vary)
        ]
        ranked = sorted(docs, key=lambda d: d.segment_id)
        return self._finish(
            ranked,
            top_k=top_k,
            max_per_episode=max_per_episode,
            within_ids=None,
            within_kind="episode",
        )


# ---------------------------------------------------------------------------------- documents
def docs_for(records: Sequence[EpisodeRecord]) -> list[SegmentDocument]:
    """Segment documents of ``records`` (event-phase tiling plus one sliding window each), with
    the episode's own parameters, a target-object entity and the success flag copied in."""
    out: list[SegmentDocument] = []
    for rec in records:
        index = int(rec.episode_id[-4:])
        tokens = EVENTS.get(index, ["CONTACT_START", "GRASP_ACQUIRED", ""])
        shape = rec.controller_params.get("target_object", "box")
        for doc in default_structure(rec.episode_id, tokens):
            params = doc.params.model_copy(
                update={
                    "robot_model": rec.robot_model,
                    "task_type": rec.task_type,
                    "task_success": rec.task_success,
                    "surface_friction": rec.surface_friction,
                    "object_mass_kg": rec.object_mass_kg,
                }
            )
            out.append(
                doc.model_copy(
                    update={
                        "params": params,
                        "mjcf_entities": [rec.robot_model, f"object_{shape}", "table"],
                        "auto_caption_en": f"{rec.robot_model} {rec.task_type} {shape} "
                        f"{doc.segment_type.value}",
                    }
                )
            )
    return out


def build_docs() -> list[SegmentDocument]:
    return docs_for(build_family_corpus())


# ------------------------------------------------------------------------- tests of the fake
def test_the_fake_satisfies_the_host_protocol_and_has_no_recall() -> None:
    host = FakeSearchHost(build_docs())
    assert isinstance(host, SearchPrimitiveHost)
    assert not hasattr(host, "recall") and not hasattr(host, "feed")


def test_the_fake_applies_hard_filters_event_nms_cap_and_top_k() -> None:
    host = FakeSearchHost(build_docs())
    flt = RangeFilter(field="params.task_type", eq="stack")
    out = host.search(filters=(flt,), top_k=1000)
    assert out.candidates and all(c.segment.params.task_type == "stack" for c in out.candidates)
    # NMS: within one episode the 2 s window [1, 3] and the phase [0, 3] overlap with IoU 2/3
    per_episode: dict[str, list[tuple[float, float]]] = {}
    for c in out.candidates:
        per_episode.setdefault(c.segment.episode_id, []).append(
            (c.segment.start_sec, c.segment.end_sec)
        )
    assert all(len(v) <= 3 for v in per_episode.values())
    capped = host.search(filters=(flt,), top_k=1000, max_per_episode=1)
    assert len(capped.candidates) == len(per_episode)
    assert len(host.search(filters=(flt,), top_k=2).candidates) == 2
    event = EventQuery(tokens=(GL, OD), max_gap=2)
    hits = host.search(event=event, top_k=50)
    assert hits.candidates and all(
        "GRASP_LOSS" in c.segment.event_sequence_tokens for c in hits.candidates
    )


def test_the_fake_applies_within_as_hard_filter_or_post_filter() -> None:
    docs = build_docs()
    host = FakeSearchHost(docs, fused_limit=10)
    episodes = sorted({d.episode_id for d in docs})
    few = host.search(text="franka", within_episode_ids=episodes[:3], top_k=200)
    assert few.within_mode == "hard_filter"
    assert {c.segment.episode_id for c in few.candidates} <= set(episodes[:3])
    padded = [*episodes[:3], *(eid(5000 + i) for i in range(WITHIN_HARD_FILTER_MAX_IDS))]
    many = host.search(text="franka", within_episode_ids=padded, top_k=200)
    assert many.within_mode == "post_filter"
    assert many.n_fused <= many.n_fused_before_filter == 10


def test_the_fake_similar_excludes_the_seed_and_honours_variation() -> None:
    docs = build_docs()
    host = FakeSearchHost(docs)
    seed = docs[0]
    keep_robot = host.similar(
        seed.segment_id, top_k=200, variation=VariationRequest(keep=(VariationAxis.robot_model,))
    )
    assert keep_robot.candidates
    assert all(c.segment_id != seed.segment_id for c in keep_robot.candidates)
    assert all(
        c.segment.params.robot_model == seed.params.robot_model for c in keep_robot.candidates
    )
    opposite = host.similar(
        seed.segment_id, top_k=200, variation=VariationRequest(outcome=OutcomeRelation.opposite)
    )
    assert all(
        c.segment.params.task_success != seed.params.task_success for c in opposite.candidates
    )
    with pytest.raises(LookupError):
        host.similar("nope:event_phase:000")


def test_fake_events_reject_a_gap_that_is_too_wide() -> None:
    tokens = ["GRASP_LOSS", "CONTACT_END", "CONTACT_END", "CONTACT_END", "OBJECT_DROP"]
    wide = EventQuery(tokens=(GL, OD), max_gap=2)
    assert not event_matches(tokens, wide)
    assert event_matches(tokens, EventQuery(tokens=(GL, OD), max_gap=3))
    unordered = EventQuery(tokens=(OD, GL), ordered=False)
    assert event_matches(tokens, unordered)
