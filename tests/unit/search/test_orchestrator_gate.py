"""The event gate (``event_gate: true``) builds its membership from an UNCAPPED event query.

Review finding B-M3: the gate used to be the hits of the ``k``-limited ``event_phrase`` leg, so with
more than ``k`` matching documents the ones after the cut (backends order hits by score, then
``segment_id``, i.e. by ULID) were dropped from fusion no matter how good the other legs rated them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from robosearch.schemas import (
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    RecallRequest,
    ScoredId,
)
from tests.unit.search.test_orchestrator_support import (
    FakeBackend,
    doc,
    hits,
    make_backend,
    make_orchestrator,
    profiles_with,
)

PLAN = ParsedSearchPlan(
    lexical_query="alpha",
    event_query=EventQuery(tokens=(PhysicsEventType.OBJECT_DROP,), max_gap=0),
)


def _ids(n: int) -> list[str]:
    return [doc(i, episode=i).segment_id for i in range(n)]


def _backend(n: int, *, events: int, lexical: slice) -> tuple[FakeBackend, list[str]]:
    ids = _ids(n)
    backend = make_backend(
        [doc(i, episode=i) for i in range(n)],
        script={"event_phrase": hits(*ids[:events]), "bm25f": hits(*ids[lexical])},
    )
    return backend, ids


def test_documents_after_the_k_cut_of_the_event_leg_still_pass_the_gate() -> None:
    # 12 documents match the event phrase, the leg only keeps k=5; bm25f likes ids 8..11
    backend, ids = _backend(12, events=12, lexical=slice(8, 12))
    with make_orchestrator(backend, profiles=profiles_with(recall_k=5, event_gate=True)) as o:
        response = o.search(plan=PLAN, top_k=20)
    shown = set(response.displayed_ids)
    assert set(ids[8:12]) <= shown  # event matches AND lexical hits: they pass the gate
    assert set(ids[:5]) <= shown
    # the displayed leg is unchanged: 5 hits, ranks 1..5 and no event_phrase rank past the cut
    diag = {d.leg_id: d for d in response.legs}
    assert diag["event_phrase"].n_hits == 5
    by_id = {c.segment_id: c for c in response.candidates}
    assert [by_id[i].channel_ranks["event_phrase"] for i in ids[:5]] == [1, 2, 3, 4, 5]
    assert all("event_phrase" not in by_id[i].channel_ranks for i in ids[8:12])
    # one extra, uncapped membership query: same plan and channel, k = number of documents
    event_requests = [r for r in backend.requests if r.leg_id == "event_phrase"]
    assert sorted(r.k for r in event_requests) == [5, 12]
    assert all(r.plan == PLAN for r in event_requests)
    assert not response.notes


def test_312_event_matches_with_the_default_k_keep_every_lexical_hit() -> None:
    backend, ids = _backend(312, events=312, lexical=slice(250, 260))
    with make_orchestrator(backend, profiles=profiles_with(event_gate=True)) as o:
        response = o.search(plan=PLAN, top_k=300)
    assert set(ids[250:260]) <= set(response.displayed_ids)
    assert max(r.k for r in backend.requests if r.leg_id == "event_phrase") == 312


def test_a_complete_event_leg_costs_no_extra_query() -> None:
    backend, ids = _backend(6, events=3, lexical=slice(0, 6))
    with make_orchestrator(backend, profiles=profiles_with(recall_k=5, event_gate=True)) as o:
        response = o.search(plan=PLAN, top_k=20)
    assert [r.leg_id for r in backend.requests].count("event_phrase") == 1  # 3 hits < k=5
    assert set(response.displayed_ids) == set(ids[:3])  # gated to the event matches


def test_a_saturated_leg_that_is_in_fact_complete_gives_the_same_result() -> None:
    backend, ids = _backend(6, events=3, lexical=slice(0, 6))
    with make_orchestrator(backend, profiles=profiles_with(recall_k=3, event_gate=True)) as o:
        response = o.search(plan=PLAN, top_k=20)
    assert set(response.displayed_ids) == set(ids[:3])


@dataclass
class _SecondEventQueryFails(FakeBackend):
    calls: list[int] = field(default_factory=lambda: [])

    def recall(self, request: RecallRequest) -> list[ScoredId]:
        if request.leg_id == "event_phrase":
            self.calls.append(request.k)
            if len(self.calls) > 1:
                raise RuntimeError("boom")
        return super().recall(request)


def test_a_failing_membership_query_falls_back_to_the_capped_leg_with_a_note() -> None:
    ids = _ids(12)
    backend = _SecondEventQueryFails(
        docs={d.segment_id: d for d in (doc(i, episode=i) for i in range(12))},
        script={"event_phrase": hits(*ids), "bm25f": hits(*ids[8:12])},
    )
    with make_orchestrator(backend, profiles=profiles_with(recall_k=5, event_gate=True)) as o:
        response = o.search(plan=PLAN, top_k=20)
    assert set(response.displayed_ids) == set(ids[:5])  # the capped membership, as before
    assert any("membership query failed" in n and "RuntimeError" in n for n in response.notes)
    assert backend.calls == [5, 12]


def test_no_extra_query_when_the_gate_is_off() -> None:
    backend, _ = _backend(12, events=12, lexical=slice(8, 12))
    with make_orchestrator(backend, profiles=profiles_with(recall_k=5, event_gate=False)) as o:
        o.search(plan=PLAN, top_k=20)
    assert [r.leg_id for r in backend.requests].count("event_phrase") == 1
