"""Exact ``mjcf_entities`` membership of the local backend (ADR-0021 D-8).

The contract (every channel, every backend) is in ``tests/integration/test_backend_contract.py``
section 12; this file covers the local internals: the derived ``entity -> ordinals`` store and its
snapshot views, the mask / term-set agreement, the read-back from ``doc_z`` at open (also after a
compaction), and that opening and filtering an index writes nothing (legacy indexes, D-1).
"""

from __future__ import annotations

import hashlib
import zlib
from pathlib import Path

import numpy as np
import pytest
from tantivy import Occur, Query

from robosearch.index._local import duck_store, tantivy_store
from robosearch.index._local.columns import (
    ColumnStore,
    check_filter,
    check_hard_filter,
    combine_filters,
    extract_row,
    filter_mask,
)
from robosearch.index._local.entities import (
    EntityStore,
    entities_of_blob,
    entity_mask,
    entity_ordinals,
)
from robosearch.index._local.errors import IndexCorruptedError
from robosearch.index._local.text import TextFields
from robosearch.index.local_backend import LocalBackendConfig
from robosearch.schemas import RangeFilter, SegmentDocument
from tests.integration.contract_support import clone_with, make_request, oracle_passes
from tests.p6_fixtures import confusable_segments, p6_corpus
from tests.unit.index.support import ids_of, open_index

pytestmark = pytest.mark.unit

E = "mjcf_entities"


def corpus() -> tuple[SegmentDocument, ...]:
    return (*p6_corpus(), *confusable_segments())


def f_eq(value: object) -> RangeFilter:
    return RangeFilter.model_validate({"field": E, "eq": value})


def f_in(*values: object) -> RangeFilter:
    return RangeFilter.model_validate({"field": E, "in": list(values)})


def column_store(docs: tuple[SegmentDocument, ...]) -> ColumnStore:
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs], [d.mjcf_entities for d in docs])
    return store


FILTERS = [
    f_eq("object_box"),
    f_eq("table_top"),
    f_eq("Object_box"),
    f_eq("object_box_2"),
    f_eq("object_torus"),
    f_in("bin", "shelf_board"),
    f_in("object_sphere", "no_such_part"),
    f_in("distractor_5", "stack_base_2", "obstacle_2"),
]


# ------------------------------------------------------------------------------ store and view
def test_store_append_view_and_members() -> None:
    store = EntityStore()
    store.append([("a", "b"), ("b",), (), ("a", "a", "c")])
    view = store.view(4)
    assert view.members("a").tolist() == [0, 3]
    assert view.members("b").tolist() == [0, 1]
    assert view.members("c").tolist() == [3]
    assert view.members("zz").tolist() == []
    assert store.size == 4


def test_snapshot_view_is_not_affected_by_later_rows() -> None:
    """A published view keeps its prefix: later appends (and growth of the backing array) never
    change what an older snapshot sees, and ordinals >= n are cut off."""
    store = EntityStore()
    store.append([("a",)] * 3)
    old = store.view(3)
    store.append([("a",)] * 5000)  # forces several reallocations of the backing array
    assert old.members("a").tolist() == [0, 1, 2]
    assert store.view(4).members("a").tolist() == [0, 1, 2, 3]
    assert store.view(5003).members("a").shape == (5003,)


def test_load_requires_ascending_ordinals_below_n() -> None:
    EntityStore().load(3, {"a": [0, 2], "b": [1]})
    with pytest.raises(IndexCorruptedError):
        EntityStore().load(3, {"a": [2, 1]})
    with pytest.raises(IndexCorruptedError):
        EntityStore().load(3, {"a": [0, 3]})


def test_column_store_needs_one_entity_list_per_row() -> None:
    docs = p6_corpus()[:3]
    with pytest.raises(ValueError):
        ColumnStore().append_rows(
            [extract_row(d) for d in docs], [d.mjcf_entities for d in docs[:2]]
        )
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs])  # no entities given: nobody holds any
    assert not filter_mask(store.view(3), f_eq("table_top")).any()


# ------------------------------------------------------------------------------ semantics
@pytest.mark.parametrize("rf", FILTERS, ids=lambda f: f"{f.eq or f.in_}")
def test_masks_and_ordinals_equal_the_oracle(rf: RangeFilter) -> None:
    docs = corpus()
    view = column_store(docs).view(len(docs))
    expected = [oracle_passes(d, [rf]) for d in docs]
    assert entity_mask(view.entities, rf).tolist() == expected
    assert filter_mask(view, rf).tolist() == expected
    assert entity_ordinals(view.entities, rf).tolist() == np.flatnonzero(expected).tolist()


def test_conjunction_with_scalars_and_dead_rows() -> None:
    docs = corpus()
    view = column_store(docs).view(len(docs))
    alive = np.ones(len(docs), dtype=np.bool_)
    alive[::4] = False
    fs = [
        f_eq("table_top"),
        f_in("object_box", "object_cylinder"),
        RangeFilter(field="params.task_success", eq=True),
    ]
    mask = combine_filters(view, alive, fs)
    assert mask.tolist() == [bool(alive[i]) and oracle_passes(d, fs) for i, d in enumerate(docs)]
    assert mask.any()


def test_bypassed_filter_with_eq_and_in_is_their_conjunction() -> None:
    docs = corpus()
    view = column_store(docs).view(len(docs))
    both = RangeFilter.model_construct(field=E, eq="table_top", in_=("bin", "shelf_board"))
    want = [
        ("table_top" in d.mjcf_entities) and bool({"bin", "shelf_board"} & set(d.mjcf_entities))
        for d in docs
    ]
    assert filter_mask(view, both).tolist() == want
    assert entity_ordinals(view.entities, both).tolist() == np.flatnonzero(want).tolist()
    empty_in = RangeFilter.model_construct(field=E, in_=())
    assert not filter_mask(view, empty_in).any()
    assert entity_ordinals(view.entities, empty_in).tolist() == []


@pytest.mark.parametrize(
    "bad",
    [
        RangeFilter.model_construct(field=E, gte=1.0),
        RangeFilter.model_construct(field=E, lte=1.0, eq="bin"),
        RangeFilter.model_construct(field=E, eq=3),
        RangeFilter.model_construct(field=E, in_=("bin", True)),
        RangeFilter.model_construct(field=E),
    ],
)
def test_invalid_list_filters_raise_value_error(bad: RangeFilter) -> None:
    view = column_store(corpus()).view(len(corpus()))
    with pytest.raises(ValueError):
        check_hard_filter(bad)
    with pytest.raises(ValueError):
        combine_filters(view, np.ones(view.n, dtype=np.bool_), [bad])


def test_list_field_is_hard_filter_only() -> None:
    """``check_filter`` (scalar columns and soft boosts) refuses the list field; the hard-filter
    check accepts it without a mirrored column."""
    with pytest.raises(ValueError, match="list field"):
        check_filter(f_eq("bin"))
    assert check_hard_filter(f_eq("bin")) is None


# ------------------------------------------------------------------------------ tantivy clauses
def _empty_texts() -> TextFields:
    return TextFields(task="", events="", caption_en="", caption_ja="", entities="",
                      sax_force="", sax_slip="", sax_torque="", sax_ee_vel="")  # fmt: skip


@pytest.mark.parametrize("rf", FILTERS, ids=lambda f: f"{f.eq or f.in_}")
def test_tantivy_term_set_equals_the_mask(rf: RangeFilter, tmp_path: Path) -> None:
    docs = corpus()
    view = column_store(docs).view(len(docs))
    index = tantivy_store.TantivyStore(tmp_path / "t", 15_000_000)
    try:
        index.add_batch(
            list(range(len(docs))), [extract_row(d) for d in docs], [_empty_texts()] * len(docs)
        )
        index.commit()
        with pytest.raises(ValueError):
            index.filter_clauses([rf])  # list filters need the snapshot's entity membership
        clauses = index.filter_clauses([rf], view.entities)
        query = Query.boolean_query(
            [(Occur.Must, Query.all_query()), *[(Occur.Must, c) for c in clauses]]
        )
        searcher = index.searcher()
        hits = searcher.search(query, limit=1000, count=False).hits
        got = sorted(
            int(o)
            for o in searcher.fast_field_values("ordinal", [a for _, a in hits])
            if isinstance(o, int)
        )
        assert got == np.flatnonzero(filter_mask(view, rf)).tolist()
        assert all(score == 0.0 for score, _ in hits), "filters are const-score 0"
    finally:
        index.close()


@pytest.mark.parametrize(
    "rf",
    [
        *FILTERS,
        f_in("object_box", "object_cylinder", "object_sphere", "object_capsule"),  # complement
        f_in("table_top", "bin"),  # every alive document: no clause at all
    ],
    ids=lambda f: f"{f.eq or f.in_}",
)
def test_alive_aware_clause_is_exact_on_the_alive_documents(
    rf: RangeFilter, tmp_path: Path
) -> None:
    """With the snapshot's alive mask the clause is the cheaper exact form (no clause, alive
    members, or all but the alive non-members); the searcher holds only alive documents."""
    docs = corpus()
    view = column_store(docs).view(len(docs))
    alive = np.ones(len(docs), dtype=np.bool_)
    alive[1::5] = False
    index = tantivy_store.TantivyStore(tmp_path / "t", 15_000_000)
    try:
        index.add_batch(
            list(range(len(docs))), [extract_row(d) for d in docs], [_empty_texts()] * len(docs)
        )
        index.commit()
        index.delete_ordinals(np.flatnonzero(~alive).tolist())
        index.commit()
        clauses = index.filter_clauses([rf], view.entities, alive)
        want = np.flatnonzero(filter_mask(view, rf) & alive).tolist()
        if len(want) == int(alive.sum()):
            assert clauses == []
        everything = Query.const_score_query(Query.all_query(), 0.0)
        query = Query.boolean_query([(Occur.Must, everything), *[(Occur.Must, c) for c in clauses]])
        searcher = index.searcher()
        hits = searcher.search(query, limit=1000, count=False).hits
        got = sorted(
            int(o)
            for o in searcher.fast_field_values("ordinal", [a for _, a in hits])
            if isinstance(o, int)
        )
        assert got == want
        assert all(score == 0.0 for score, _ in hits), "filters are const-score 0"
    finally:
        index.close()


# ------------------------------------------------------------------------------ read-back
def test_entities_of_blob_reads_the_stored_document() -> None:
    doc = clone_with(
        p6_corpus()[0],
        {
            "auto_caption_en": 'a caption with "mjcf_entities":["fake"] inside',
            "mjcf_entities": ["object_box", "table_top", "x y"],
        },
    )
    blob = zlib.compress(doc.model_dump_json(exclude={"vectors"}).encode(), 1)
    assert entities_of_blob(blob) == ("object_box", "table_top", "x y")
    for broken in (
        b"not zlib",
        zlib.compress(b"{"),
        zlib.compress(b"[]"),
        zlib.compress(b'{"mjcf_entities": [1]}'),
    ):
        with pytest.raises(IndexCorruptedError):
            entities_of_blob(broken)


def _digests(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_open_filter_and_close_write_nothing(tmp_path: Path) -> None:
    """An index is opened, filtered on every leg and closed without a single file changing: the
    entity membership is derived in memory (legacy indexes open unchanged, ADR-0021 D-1/D-8)."""
    path = tmp_path / "idx"
    docs = corpus()
    with open_index(path) as backend:
        backend.feed(docs)
    before = _digests(path)
    assert "entities_set" not in duck_store._ddl()  # pyright: ignore[reportPrivateUsage]
    assert duck_store.LAYOUT_VERSION == 1
    with open_index(path, create=False) as backend:
        for leg in (
            "param_only",
            "bm25f",
            "sax_ngram",
            "event_phrase",
            "ann_text:text_to_text_emb",
        ):
            for rf in FILTERS:
                request = make_request(leg, hard_filters=[rf], lexical_query="episode box")
                hits = backend.recall(request)
                assert all(oracle_passes(d, [rf]) for d in backend.fetch(ids_of(hits)))
    assert _digests(path) == before


def test_membership_is_exact_after_replacements_and_compaction_at_open(tmp_path: Path) -> None:
    """Replaced documents leave tombstones; reopening with a low compaction threshold renumbers
    the ordinals, and the membership read back from ``doc_z`` follows the new ordinals."""
    path = tmp_path / "idx"
    docs = {d.segment_id: d for d in corpus()}
    swapped = {
        sid: clone_with(d, {"mjcf_entities": ["object_sphere", "bin"]})
        for sid, d in list(docs.items())[::3]
    }
    with open_index(path) as backend:
        backend.feed(docs.values())
        backend.feed(swapped.values())
    docs.update(swapped)
    config = LocalBackendConfig(compact_min_dead_rows=1, compact_dead_fraction=0.01)
    with open_index(path, create=False, config=config) as backend:
        assert backend.count() == len(docs)
        for rf in [*FILTERS, f_eq("bin"), f_eq("object_sphere")]:
            for leg in ("param_only", "bm25f"):
                hits = backend.recall(make_request(leg, hard_filters=[rf], lexical_query="episode"))
                assert set(ids_of(hits)) == {s for s, d in docs.items() if oracle_passes(d, [rf])}
