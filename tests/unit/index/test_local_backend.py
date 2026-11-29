"""LocalIndexBackend internals beyond the contract suite: layout, recovery, compaction, config."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from robosearch.index._local.layout import (
    DB_FILE,
    MANIFEST_FILE,
    SIDECAR_FILE,
    TANTIVY_DIR,
    read_sidecar,
)
from robosearch.index.local_backend import (
    IndexClosedError,
    IndexLockedError,
    LocalBackendConfig,
    LocalIndexBackend,
    make_local_backend,
)
from robosearch.schemas import (
    ManifestMismatchError,
    RecallChannel,
    RecallRequest,
    SaxField,
    SegmentDocument,
    SoftBoost,
    uri_from_local_path,
)
from tests.integration.contract_support import (
    ALL_LEGS,
    base_manifest,
    clone_with,
    dims_of,
    event_query,
    make_doc,
    make_plan,
    make_request,
    standard_corpus,
)
from tests.unit.index.support import bm25, docs_n, ids_of, open_index

LEXICAL_LEGS = ("bm25f", "sax_ngram")


def snapshot_of(backend: LocalIndexBackend) -> dict[str, list[tuple[str, float]]]:
    out = {
        leg: [(h.segment_id, h.score) for h in backend.recall(make_request(leg, k=40))]
        for leg in ALL_LEGS
    }
    for leg in LEXICAL_LEGS:  # the full member list too (membership never depends on statistics)
        out[leg + "#all"] = [(h.segment_id, 0.0) for h in backend.recall(make_request(leg))]
    return out


def assert_same_results(
    got: dict[str, list[tuple[str, float]]],
    want: dict[str, list[tuple[str, float]]],
    *,
    exact_lexical: bool,
) -> None:
    """Scores of tantivy channels depend on soft-deleted documents (BM25 statistics keep them
    until tantivy merges or the index is rebuilt), so after deletes only the ids of those legs
    are comparable; every other channel must match bit for bit."""
    assert got.keys() == want.keys()
    for leg in want:
        if leg.split("#")[0] in LEXICAL_LEGS and not exact_lexical:
            if leg.endswith("#all"):
                assert {i for i, _ in got[leg]} == {i for i, _ in want[leg]}, leg
        else:
            assert got[leg] == want[leg], leg


# ----------------------------------------------------------------------------- layout and open
def test_layout_manifest_written_last_and_matches(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    with open_index(index) as backend:
        backend.feed(docs_n(3))
        assert backend.manifest().vector_fields == base_manifest().vector_fields
    names = {p.name for p in index.iterdir()}
    assert {MANIFEST_FILE, DB_FILE, TANTIVY_DIR, SIDECAR_FILE, "writer.lock"} <= names
    stored = json.loads((index / MANIFEST_FILE).read_text())
    assert stored["corpus_name"] == base_manifest().corpus_name


def test_crashed_creation_without_manifest_is_recreated(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    index.mkdir()
    (index / DB_FILE).write_bytes(b"not a database")
    (index / TANTIVY_DIR).mkdir()
    (index / TANTIVY_DIR / "junk").write_text("x")
    with pytest.raises(FileNotFoundError):
        open_index(index, create=False)
    with open_index(index) as backend:  # no manifest => not an index => wiped and created
        assert backend.count() == 0
        backend.feed(docs_n(2))
    with open_index(index, create=False) as again:
        assert again.count() == 2


def test_non_file_uri_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        make_local_backend("s3://bucket/index", base_manifest(), create=True)


def test_mismatch_does_not_leave_the_index_locked(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    open_index(index).close()
    bad = base_manifest().model_copy(update={"schema_version": 99})
    with pytest.raises(ManifestMismatchError):
        make_local_backend(uri_from_local_path(index), bad)
    open_index(index, create=False).close()  # the lock was released by the failed open


# ----------------------------------------------------------------------------- locking
def test_second_writer_fails_fast_and_lock_is_released_on_close(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    first = open_index(index)
    with pytest.raises(IndexLockedError, match="single writer"):
        open_index(index, create=False)
    first.close()
    first.close()  # idempotent
    open_index(index, create=False).close()


def test_closed_backend_refuses_use(tmp_path: Path) -> None:
    backend = open_index(tmp_path / "idx")
    backend.close()
    for call in (
        lambda: backend.count(),
        lambda: backend.feed(docs_n(1)),
        lambda: backend.recall(make_request("param_only")),
        lambda: backend.fetch(["x"]),
        lambda: backend.delete(["x"]),
    ):
        with pytest.raises(IndexClosedError):
            call()


# ----------------------------------------------------------------------------- recovery
def _filled(path: Path, *, delete: bool = False) -> dict[str, list[tuple[str, float]]]:
    with open_index(path) as backend:
        backend.feed(standard_corpus())
        if delete:
            backend.delete_episode(standard_corpus()[8].episode_id)
        return snapshot_of(backend)


def test_stale_sidecar_triggers_a_tantivy_rebuild_with_identical_results(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    before = _filled(index)
    (index / SIDECAR_FILE).write_text("0")  # as after a crash between DuckDB and tantivy commits
    with open_index(index, create=False) as backend:
        assert_same_results(snapshot_of(backend), before, exact_lexical=True)
    assert read_sidecar(index) is not None and read_sidecar(index) != 0


def test_rebuild_after_deletes_drops_soft_deleted_documents_from_the_statistics(
    tmp_path: Path,
) -> None:
    index = tmp_path / "idx"
    before = _filled(index, delete=True)
    (index / SIDECAR_FILE).write_text("0")
    with open_index(index, create=False) as backend:
        after = snapshot_of(backend)
        corpus = standard_corpus()
        assert backend.count() == len(corpus) - 8
    assert_same_results(after, before, exact_lexical=False)


def test_missing_tantivy_directory_is_rebuilt(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    before = _filled(index)
    shutil.rmtree(index / TANTIVY_DIR)
    with open_index(index, create=False) as backend:
        assert_same_results(snapshot_of(backend), before, exact_lexical=True)


def test_reopen_without_changes_does_not_rebuild(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    _filled(index)
    marker = index / TANTIVY_DIR / "marker"
    marker.write_text("untouched")
    open_index(index, create=False).close()
    assert marker.exists()


def test_compaction_at_open_renumbers_without_changing_results(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    config = LocalBackendConfig(compact_min_dead_rows=10, compact_dead_fraction=0.2)
    corpus = standard_corpus()
    with open_index(index, config=config) as backend:
        backend.feed(corpus)
        backend.feed(
            [clone_with(d, {"auto_caption_en": "alpha omega gamma"}) for d in corpus[:150]]
        )
        backend.delete_episode(corpus[200].episode_id)
        before = snapshot_of(backend)
        n_alive = backend.count()
    import duckdb

    con = duckdb.connect(str(index / DB_FILE), read_only=True)
    assert con.execute("SELECT count(*) FROM docs").fetchall()[0][0] == len(corpus) + 150
    con.close()
    with open_index(index, create=False, config=config) as backend:
        assert backend.count() == n_alive
        assert_same_results(snapshot_of(backend), before, exact_lexical=False)
        assert len(backend.fetch([d.segment_id for d in corpus])) == n_alive
    con = duckdb.connect(str(index / DB_FILE), read_only=True)
    assert con.execute("SELECT count(*) FROM docs").fetchall()[0][0] == n_alive
    assert con.execute("SELECT count(*) FROM tombstones").fetchall()[0][0] == 0
    con.close()


def test_failed_write_after_the_duckdb_commit_poisons_and_reopen_recovers(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    backend = open_index(index)
    backend.feed(docs_n(5, caption="alpha beta gamma"))

    def boom(stage: str) -> None:
        if stage == "after_duckdb":
            raise OSError("disk went away")

    backend._fault_hook = boom  # pyright: ignore[reportPrivateUsage]
    with pytest.raises(OSError, match="disk went away"):
        backend.feed(docs_n(3, offset=100, caption="zorblax beta gamma"))
    with pytest.raises(IndexClosedError, match="reopen"):
        backend.count()
    backend.close()
    with open_index(index, create=False) as again:  # DuckDB had committed: all-new
        assert again.count() == 8
        assert len(ids_of(again.recall(bm25("zorblax")))) == 3


def test_failed_pre_commit_leaves_everything_untouched(tmp_path: Path) -> None:
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs_n(5))

        def boom(stage: str) -> None:
            if stage == "pre_commit":
                raise RuntimeError("nope")

        backend._fault_hook = boom  # pyright: ignore[reportPrivateUsage]
        with pytest.raises(RuntimeError, match="nope"):
            backend.feed(docs_n(3, offset=100))
        backend._fault_hook = None  # pyright: ignore[reportPrivateUsage]
        assert backend.count() == 5
        assert backend.feed(docs_n(3, offset=100)).n_docs == 3 and backend.count() == 8


# ----------------------------------------------------------------------------- semantics
def test_fetch_returns_vectors_as_fed_in_float16_never_renormalised(tmp_path: Path) -> None:
    raw = [float(x) for x in np.random.default_rng(5).normal(size=dims_of()["text_emb"]) * 9.0]
    with open_index(tmp_path / "idx") as backend:
        backend.feed([make_doc(1, overrides={"vectors.text_emb": raw})])
        (got,) = backend.fetch([make_doc(1).segment_id])
    expected = np.asarray(raw, dtype=np.float16).astype(np.float64).tolist()
    assert got.vectors.text_emb == expected
    assert float(np.linalg.norm(got.vectors.text_emb)) > 5.0  # not normalised


def test_float16_overflow_is_rejected_not_stored_as_inf(tmp_path: Path) -> None:
    huge = [1e6] + [0.0] * (dims_of()["text_emb"] - 1)
    with open_index(tmp_path / "idx") as backend:
        report = backend.feed([make_doc(1, overrides={"vectors.text_emb": huge}), make_doc(2)])
        assert (report.n_docs, report.n_failed) == (1, 1) and "float16" in report.errors[0]


def test_bm25f_score_is_the_boosted_sum_of_raw_components(tmp_path: Path) -> None:
    config = LocalBackendConfig(
        field_boosts={"task": 4.0, "events": 3.0, "caption": 0.5, "entities": 2.0}
    )
    with open_index(tmp_path / "idx", config=config) as backend:
        backend.feed(standard_corpus())
        hits = backend.recall(bm25("omega cylinder polishing slip spike", k=60))
    assert hits
    boosts = config.field_boosts
    for h in hits:
        assert h.score == sum(boosts[f] * h.components[f] for f in boosts)  # exact identity
        assert all(v >= 0.0 for v in h.components.values())


def test_boost_configuration_changes_the_order(tmp_path: Path) -> None:
    docs = [
        make_doc(1, overrides={"params.task_type": "omega", "auto_caption_en": "x y z"}),
        make_doc(2, overrides={"auto_caption_en": "omega y z"}),
        make_doc(3, overrides={"auto_caption_en": "alpha beta gamma"}),
        make_doc(4, overrides={"auto_caption_en": "alpha beta gamma"}),
    ]
    order = {}
    for name, boosts in (
        ("task_first", {"task": 3.0, "events": 2.0, "caption": 1.0, "entities": 1.0}),
        ("caption_first", {"task": 1.0, "events": 1.0, "caption": 5.0, "entities": 1.0}),
    ):
        config = LocalBackendConfig(field_boosts=boosts)
        with open_index(tmp_path / name, config=config) as backend:
            backend.feed(docs)
            order[name] = ids_of(backend.recall(bm25("omega")))
    assert order["task_first"] == [docs[0].segment_id, docs[1].segment_id]
    assert order["caption_first"] == [docs[1].segment_id, docs[0].segment_id]
    with pytest.raises(ValueError):
        LocalBackendConfig(field_boosts={"task": 1.0})
    with pytest.raises(ValueError):
        LocalBackendConfig(
            field_boosts={"task": 0.0, "events": 1.0, "caption": 1.0, "entities": 1.0}
        )


def test_filters_do_not_change_bm25_scores(tmp_path: Path) -> None:
    corpus = standard_corpus()
    with open_index(tmp_path / "idx") as backend:
        backend.feed(corpus)
        plain = {h.segment_id: h for h in backend.recall(bm25("omega theta", k=1000))}
        flt = make_plan(
            lexical_query="omega theta",
            hard_filters=[
                __import__("robosearch.schemas", fromlist=["RangeFilter"]).RangeFilter(
                    field="params.ctrl_mode", eq="torque"
                )
            ],
        )
        filtered = backend.recall(bm25("omega theta", k=1000, plan=flt))
    assert filtered and len(filtered) < len(plain)
    for h in filtered:
        assert (
            h.score == plain[h.segment_id].score and h.components == plain[h.segment_id].components
        )


def test_japanese_caption_is_searchable_through_the_caption_component(tmp_path: Path) -> None:
    docs = [
        make_doc(1, overrides={"auto_caption_ja": "力覚スパイクの直後に円柱が滑った"}),
        make_doc(2, overrides={"auto_caption_ja": "ロボットが箱を静かに運んだ"}),
        *docs_n(5, offset=10),
    ]
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        hits = backend.recall(bm25("円柱が滑る"))
        assert ids_of(hits) == [docs[0].segment_id]
        assert hits[0].components["caption"] > 0 and hits[0].components["task"] == 0.0
        assert ids_of(backend.recall(bm25("箱を運ぶ"))) == [docs[1].segment_id]
        assert backend.recall(bm25("存在しない単語")) == []


def test_queries_with_operators_are_plain_words(tmp_path: Path) -> None:
    """Raw text never reaches tantivy's query parser (operators, fields, regex, phrases)."""
    docs = [
        make_doc(1, overrides={"auto_caption_en": "slip drop beta"}),
        make_doc(2, overrides={"auto_caption_en": "slip alpha beta"}),
        make_doc(3, overrides={"auto_caption_en": "alpha beta gamma"}),
    ]
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        cases: list[tuple[str, set[int]]] = [
            ("slip OR drop", {0, 1}),
            ("-slip drop", {0, 1}),  # '-' is not MUST_NOT
            (
                "task:pickplace slip",
                set(range(3)),
            ),  # 'task:' is not a field prefix; pickplace matches
            ('"slip drop"~2', {0, 1}),
            ("slip* AND (", {0, 1}),
            ("*", set()),
            ("FORCE_SPIKE_Z", set()),
        ]
        for text, expected in cases:
            got = {
                docs.index(next(d for d in docs if d.segment_id == i))
                for i in ids_of(backend.recall(bm25(text)))
            }
            assert got == expected, text


def test_sax_scores_and_flat_zero(tmp_path: Path) -> None:
    over = {"sax_tokens_force": "FLAT_0", "sax_tokens_slip": "aab abb"}
    docs = [make_doc(i, overrides=over) for i in range(4)] + docs_n(4, offset=10)
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        req = RecallRequest(
            channel=RecallChannel.sax_ngram,
            k=2,
            plan=make_plan(lexical_query="x"),
            sax_tokens={SaxField.force: "FLAT_0", SaxField.slip: "abb"},
        )
        hits = backend.recall(req)
        assert ids_of(hits) == sorted(d.segment_id for d in docs[:4])[:2]
        for h in hits:
            assert h.score == sum(h.components.values()) and set(h.components) == {
                "sax_force",
                "sax_slip",
            }


def test_large_tie_groups_use_the_rank_path_and_agree(tmp_path: Path) -> None:
    corpus = [make_doc(i, overrides={"event_sequence_tokens": "FORCE_SPIKE_Z"}) for i in range(300)]
    config = LocalBackendConfig(large_tie_group=1)
    ref: list[str] | None = None
    for name, cfg in (("rank", config), ("heap", LocalBackendConfig(large_tie_group=10_000))):
        with open_index(tmp_path / name, config=cfg) as backend:
            backend.feed(reversed(corpus))
            for leg in ("event_phrase", "param_only"):
                plan = make_plan(event_query=event_query("FORCE_SPIKE_Z", max_gap=0))
                got = ids_of(backend.recall(make_request(leg, k=17, plan=plan)))
                assert got == sorted(d.segment_id for d in corpus)[:17]
            ref = ref or got
            assert got == ref


def test_param_only_boosts_use_hard_filters_and_report_zero_scores(tmp_path: Path) -> None:
    from robosearch.schemas import RangeFilter

    corpus = standard_corpus()
    with open_index(tmp_path / "idx") as backend:
        backend.feed(corpus)
        boosts = (SoftBoost(filter=RangeFilter(field="params.ctrl_mode", eq="torque"), weight=2.5),)
        hits = backend.recall(make_request("param_only", k=1000, soft_boosts=boosts))
    assert len(hits) == len(corpus) and {h.score for h in hits} == {0.0, 2.5}
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_upsert_with_changed_vectors_moves_the_document_in_the_ann_ranking(tmp_path: Path) -> None:
    d = dims_of()["text_emb"]
    east = [1.0] + [0.0] * (d - 1)
    north = [0.0, 1.0] + [0.0] * (d - 2)
    docs: list[SegmentDocument] = [
        make_doc(i, overrides={"vectors.text_emb": east}) for i in range(3)
    ]
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        q = make_request("ann_text:text_to_text_emb", k=3, vector=north)
        assert {h.score for h in backend.recall(q)} == {0.0}
        backend.feed([clone_with(docs[1], {"vectors.text_emb": north})])
        top = backend.recall(q)[0]
        assert top.segment_id == docs[1].segment_id and top.score == pytest.approx(1.0)
        assert backend.count() == 3


def test_corrupt_tantivy_files_are_rebuilt_from_duckdb(tmp_path: Path) -> None:
    index = tmp_path / "idx"
    before = _filled(index)
    (index / TANTIVY_DIR / "meta.json").write_text("{ not json")
    with open_index(index, create=False) as backend:
        assert_same_results(snapshot_of(backend), before, exact_lexical=True)


def test_local_backend_only_stores_float16(tmp_path: Path) -> None:
    from robosearch.schemas import VectorDType
    from tests.integration.contract_support import replace_vector_field

    bad = replace_vector_field(base_manifest(), "text_emb", dtype=VectorDType.float32)
    with pytest.raises(ValueError, match="float16"):
        make_local_backend(uri_from_local_path(tmp_path / "idx"), bad, create=True)
    assert not (tmp_path / "idx" / MANIFEST_FILE).exists()


def test_tiny_duckdb_memory_limit_still_builds_compacts_and_reopens(tmp_path: Path) -> None:
    """The buffer-pool cap only trades speed for memory: DuckDB spills instead of failing."""
    config = LocalBackendConfig(
        duckdb_memory_limit="32MB", compact_min_dead_rows=10, compact_dead_fraction=0.2
    )
    corpus = standard_corpus()
    index = tmp_path / "idx"
    with open_index(index, config=config) as backend:
        for _ in range(3):  # re-feeding leaves dead rows to compact
            backend.feed(corpus)
        before = ids_of(backend.recall(make_request("ann_text:text_to_text_emb", k=50)))
    with open_index(index, create=False, config=config) as backend:  # compacts at open
        assert backend.count() == len(corpus)
        assert ids_of(backend.recall(make_request("ann_text:text_to_text_emb", k=50))) == before
