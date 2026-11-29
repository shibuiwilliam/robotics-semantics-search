"""Mirrored filter columns: parity with ``FILTERABLE_FIELDS`` and exact masks (ADR-0002 d.1)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pytest
from tantivy import Occur, Query

from robosearch.index._local import duck_store, tantivy_store
from robosearch.index._local.columns import (
    COLUMN_BY_PATH,
    FILTER_COLUMNS,
    ColumnStore,
    check_filter,
    combine_filters,
    extract_row,
)
from robosearch.index._local.text import TextFields
from robosearch.schemas import FILTERABLE_FIELDS, FilterKind, RangeFilter
from tests.integration.contract_support import doc_value, oracle_passes, standard_corpus


def _tantivy_with_corpus(path: Path) -> tantivy_store.TantivyStore:
    docs = standard_corpus()
    store = tantivy_store.TantivyStore(path, 15_000_000)
    empty = TextFields(task="", events="", caption_en="", caption_ja="", entities="",
                       sax_force="", sax_slip="", sax_torque="", sax_ee_vel="")  # fmt: skip
    store.add_batch(list(range(len(docs))), [extract_row(d) for d in docs], [empty] * len(docs))
    store.commit()
    return store


def _tantivy_matches(store: tantivy_store.TantivyStore, rf: RangeFilter) -> list[int]:
    searcher = store.searcher()
    query = Query.boolean_query(
        [(Occur.Must, Query.all_query()), *[(Occur.Must, c) for c in store.filter_clauses([rf])]]
    )
    hits = searcher.search(query, limit=1000, count=False).hits
    ordinals = searcher.fast_field_values("ordinal", [addr for _, addr in hits])
    return sorted(int(o) for o in ordinals if isinstance(o, int))


def test_every_filterable_field_is_mirrored_in_memory_duckdb_and_tantivy(tmp_path: Path) -> None:
    """Schema rule (CLAUDE.md 9.2, ADR-0002): a new filterable field must reach every store, and
    the three implementations of its filter must agree (one real filter per field)."""
    assert len(FILTERABLE_FIELDS) == 29
    assert {c.path for c in FILTER_COLUMNS} == set(FILTERABLE_FIELDS)
    docs = standard_corpus()
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs])
    view = store.view(len(docs))
    alive = np.ones(len(docs), dtype=np.bool_)
    index = _tantivy_with_corpus(tmp_path / "t")
    con = duckdb.connect(str(tmp_path / "d.duckdb"))
    con.execute(duck_store._ddl())  # pyright: ignore[reportPrivateUsage]
    columns = {r[0] for r in con.execute("DESCRIBE docs").fetchall()}
    for path, kind in FILTERABLE_FIELDS.items():
        col = COLUMN_BY_PATH[path]
        assert col.kind is kind and col.name in columns
        values = [v for v in (doc_value(d, path) for d in docs) if v is not None]
        pick = values[len(values) // 3]
        if kind is FilterKind.numeric:
            assert isinstance(pick, (int, float)) and not isinstance(pick, bool)
            lo = float(pick)
            rf = RangeFilter(field=path, gte=lo, lte=lo + 1.0)
        elif kind is FilterKind.boolean:
            rf = RangeFilter(field=path, eq=bool(pick))
        else:
            rf = RangeFilter.model_validate({"field": path, "in": [str(pick)]})
        expected = [i for i, d in enumerate(docs) if oracle_passes(d, [rf])]
        assert expected, path
        assert np.flatnonzero(combine_filters(view, alive, [rf])).tolist() == expected, path
        assert _tantivy_matches(index, rf) == expected, path
    index.close()
    con.close()


def _store() -> tuple[ColumnStore, tuple[object, ...]]:
    docs = standard_corpus()
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs])
    return store, docs


def _f(**kw: object) -> RangeFilter:
    return RangeFilter.model_validate(kw)


@pytest.mark.parametrize(
    "rf",
    [
        _f(field="params.object_mass_kg", gte=1.5, lte=3.25),
        _f(field="start_sec", **{"in": [0.0, 1.5]}),
        _f(field="params.task_success", eq=False),
        _f(field="params.ctrl_mode", **{"in": ["position", "torque"]}),
        _f(field="phase_label", eq="APPROACH"),
        _f(field="phase_label", **{"in": ["CONTACT", "GRASP_LIFT"]}),
        _f(field="params.task_type", eq="no-such-task"),
        _f(field="sensor_stats.sensor_snr_db", lte=-3.0),
        _f(field="segment_id", **{"in": ["x", standard_corpus()[3].segment_id]}),
    ],
)
def test_masks_equal_the_python_oracle(rf: RangeFilter) -> None:
    store, _ = _store()
    docs = standard_corpus()
    view = store.view(len(docs))
    alive = np.ones(len(docs), dtype=np.bool_)
    mask = combine_filters(view, alive, [rf])
    assert mask.tolist() == [oracle_passes(d, [rf]) for d in docs]


def test_conjunction_and_dead_rows() -> None:
    store, _ = _store()
    docs = standard_corpus()
    alive = np.ones(len(docs), dtype=np.bool_)
    alive[::5] = False
    fs = [_f(field="params.ctrl_mode", eq="velocity"), _f(field="params.object_mass_kg", gte=2.0)]
    mask = combine_filters(store.view(len(docs)), alive, fs)
    assert mask.tolist() == [bool(alive[i]) and oracle_passes(d, fs) for i, d in enumerate(docs)]
    assert combine_filters(store.view(len(docs)), alive, []) is alive


def test_prefix_view_is_not_affected_by_later_rows() -> None:
    docs = standard_corpus()
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs[:100]])
    view = store.view(100)
    store.append_rows([extract_row(d) for d in docs[100:]])
    rf = _f(field="params.task_type", eq="polishing")
    got = combine_filters(view, np.ones(100, dtype=np.bool_), [rf])
    assert len(got) == 100 and got.tolist() == [oracle_passes(d, [rf]) for d in docs[:100]]


def test_unknown_field_and_kind_mismatch_raise_value_error() -> None:
    for bad in (
        RangeFilter.model_construct(field="auto_caption_en", gte=1.0),
        RangeFilter.model_construct(field="params.nope", eq=1),
        RangeFilter.model_construct(field="params.ctrl_mode", gte=1.0),
        RangeFilter.model_construct(field="params.object_mass_kg"),  # no condition at all
        RangeFilter.model_construct(field="params.task_success", eq="yes"),
    ):
        with pytest.raises(ValueError):
            check_filter(bad)
            store, _ = _store()
            combine_filters(store.view(5), np.ones(5, np.bool_), [bad])


@pytest.mark.parametrize(
    "rf",
    [
        _f(field="params.object_mass_kg", gte=1.5, lte=3.25),
        _f(field="params.object_mass_kg", eq=standard_corpus()[7].params.object_mass_kg),
        _f(field="start_sec", **{"in": [0.0, 1.5]}),
        _f(field="params.task_success", eq=False),
        _f(field="params.task_success", **{"in": [True, False]}),
        _f(field="params.ctrl_mode", **{"in": ["position", "torque"]}),
        _f(field="phase_label", eq="APPROACH"),
        _f(field="phase_label", **{"in": ["CONTACT", "GRASP_LIFT"]}),
        _f(field="params.task_type", eq="no-such-task"),
        _f(field="sensor_stats.sensor_snr_db", lte=-3.0),
        _f(field="sensor_stats.sensor_snr_db", gte=40.0),
        _f(field="episode_id", eq=standard_corpus()[17].episode_id),
        _f(field="segment_id", **{"in": ["x", standard_corpus()[3].segment_id]}),
    ],
)
def test_tantivy_clauses_equal_numpy_masks(rf: RangeFilter, tmp_path: Path) -> None:
    docs = standard_corpus()
    store = ColumnStore()
    store.append_rows([extract_row(d) for d in docs])
    mask = combine_filters(store.view(len(docs)), np.ones(len(docs), dtype=np.bool_), [rf])
    index = _tantivy_with_corpus(tmp_path / "t")
    try:
        assert _tantivy_matches(index, rf) == np.flatnonzero(mask).tolist()
    finally:
        index.close()
