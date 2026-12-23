"""The ``IndexStructureReader``: one recall (``param_only``, only ``episode_id``) plus one fetch."""

from __future__ import annotations

import pytest

from robosearch.casp.base import StructureReader
from robosearch.casp.structure import MAX_SEGMENTS_PER_EPISODE, IndexStructureReader

from ._fakes import FakeBackend, default_structure, eid, make_segment_doc

pytestmark = pytest.mark.unit


def backend() -> FakeBackend:
    docs = [
        *default_structure(eid(1), ["CONTACT_START", "GRASP_ACQUIRED", "GRASP_LOSS"]),
        *default_structure(eid(2), ["CONTACT_END"]),
    ]
    return FakeBackend(docs)


def test_one_recall_with_only_the_episode_filter_then_one_fetch() -> None:
    b = backend()
    reader = IndexStructureReader(b)
    assert isinstance(reader, StructureReader)
    docs = reader.segments_of(eid(1))
    assert len(b.recalls) == 1 and len(b.fetches) == 1
    request = b.recalls[0]
    assert str(request.channel) == "param_only" and request.k == MAX_SEGMENTS_PER_EPISODE == 512
    (flt,) = request.plan.hard_filters
    assert flt.field == "episode_id" and flt.eq == eid(1)
    assert request.plan.lexical_query is None and request.plan.event_query is None
    assert [d.segment_id for d in docs] == [
        d.segment_id for d in sorted(docs, key=lambda d: (d.start_sec, d.segment_id))
    ]
    assert docs[0].start_sec == 0.0 and all(d.episode_id == eid(1) for d in docs)
    assert len(docs) == 4


def test_unknown_episode_gives_nothing_and_foreign_documents_are_dropped() -> None:
    b = backend()
    reader = IndexStructureReader(b)
    assert reader.segments_of(eid(99)) == ()

    class Leaky(FakeBackend):
        def fetch(self, segment_ids):  # type: ignore[no-untyped-def]
            return [
                *super().fetch(segment_ids),
                make_segment_doc(eid(2), "event_phase", 9, 0.0, 1.0, "CONTACT_END", "APPROACH"),
            ]

    docs = IndexStructureReader(Leaky(b.docs)).segments_of(eid(1))
    assert all(d.episode_id == eid(1) for d in docs)


def test_a_full_recall_is_flagged_as_possibly_truncated() -> None:
    b = backend()
    reader = IndexStructureReader(b, max_segments=2)
    assert len(reader.segments_of(eid(1))) == 2
    assert reader.truncated_episodes == {eid(1)}
    assert len(reader.segments_of(eid(2))) == 2  # 2 documents, cap 2
    with pytest.raises(ValueError):
        IndexStructureReader(b, max_segments=0)
