"""Edge cases of the local backend found by mutation review: lexical deletes beyond the tantivy
over-fetch window, snapshot isolation, open without ``create``, compaction thresholds, caps."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

from robosearch.index._local.layout import DB_FILE
from robosearch.index.local_backend import LocalBackendConfig
from robosearch.schemas import RecallChannel, RecallRequest, SaxField, SegmentDocument
from tests.integration.contract_support import clone_with, event_query, make_doc, make_plan
from tests.integration.contract_support import make_request as make_leg_request
from tests.unit.index.support import bm25, docs_n, ids_of, open_index

NEVER_REBUILD = LocalBackendConfig(exact_stats_max_docs=0, stats_rebuild_dead_fraction=1.0)
CONFIGS = {"never_rebuild": NEVER_REBUILD, "default": LocalBackendConfig()}
N_BETTER = 30  # more than tantivy's initial over-fetch window (k + max(16, k // 4))


def sax_request(tokens: str, k: int = 1) -> RecallRequest:
    return RecallRequest(
        channel=RecallChannel.sax_ngram,
        k=k,
        plan=make_plan(lexical_query="x"),
        sax_tokens={SaxField.force: tokens},
    )


# ----------------------------------------------- retired documents never mask the best live one
@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("how", ["replace", "delete"])
def test_bm25f_top_k_after_retiring_many_better_documents(
    tmp_path: Path, config: str, how: str
) -> None:
    stale = [make_doc(i, overrides={"auto_caption_en": "zzz zzz zzz zzz"}) for i in range(N_BETTER)]
    keep = make_doc(100, overrides={"auto_caption_en": "zzz"})
    filler = docs_n(20, offset=200, caption="unrelated words")
    with open_index(tmp_path / "idx", config=CONFIGS[config]) as backend:
        backend.feed([*stale, keep, *filler])
        assert ids_of(backend.recall(bm25("zzz", k=1)))[0] in {d.segment_id for d in stale}
        if how == "replace":
            backend.feed([clone_with(d, {"auto_caption_en": "unrelated words"}) for d in stale])
        else:
            backend.delete([d.segment_id for d in stale])
        assert ids_of(backend.recall(bm25("zzz", k=1))) == [keep.segment_id]
        assert ids_of(backend.recall(bm25("zzz", k=5))) == [keep.segment_id]
    with open_index(tmp_path / "idx", create=False, config=CONFIGS[config]) as backend:
        assert ids_of(backend.recall(bm25("zzz", k=1))) == [keep.segment_id]


@pytest.mark.parametrize("config", sorted(CONFIGS))
@pytest.mark.parametrize("how", ["replace", "delete", "delete_episode"])
def test_sax_top_k_after_retiring_many_better_documents(
    tmp_path: Path, config: str, how: str
) -> None:
    def force(text: str, n: int, *, episode: int | None = None) -> SegmentDocument:
        return make_doc(n, episode=episode, overrides={"sax_tokens_force": text})

    stale = [force("abc abc abc abc", i, episode=900) for i in range(N_BETTER)]
    keep = force("abc bcd", 100)
    filler = docs_n(20, offset=200)
    with open_index(tmp_path / "idx", config=CONFIGS[config]) as backend:
        backend.feed([*stale, keep, *filler])
        assert ids_of(backend.recall(sax_request("abc")))[0] in {d.segment_id for d in stale}
        if how == "replace":
            backend.feed([clone_with(d, {"sax_tokens_force": "FLAT_0"}) for d in stale])
        elif how == "delete":
            backend.delete([d.segment_id for d in stale])
        else:
            backend.delete_episode(stale[0].episode_id)
        assert ids_of(backend.recall(sax_request("abc"))) == [keep.segment_id]
        assert ids_of(backend.recall(sax_request("abc", k=5))) == [keep.segment_id]


# ------------------------------------------------------------------ snapshot isolation
def test_a_published_snapshot_keeps_its_own_alive_mask(tmp_path: Path) -> None:
    docs = docs_n(6)
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        old = backend._snap  # pyright: ignore[reportPrivateUsage]
        assert old.alive.all() and old.n_alive == 6 and not old.alive.flags.writeable
        backend.delete([docs[2].segment_id])
        backend.feed([clone_with(docs[4], {"auto_caption_en": "other words"})])
        assert old.alive.all(), "the writer must never mutate the mask of a published snapshot"
        new = backend._snap  # pyright: ignore[reportPrivateUsage]
        assert new is not old and int(new.alive.sum()) == 5 and new.n == 7
        # a reader still holding the old snapshot sees the old, consistent state
        request = make_leg_request("param_only", k=100)
        old_hits = backend._recall_param(old, request)  # pyright: ignore[reportPrivateUsage]
        assert {h.segment_id for h in old_hits} == {d.segment_id for d in docs}
        assert docs[2].segment_id not in ids_of(backend.recall(request))


# ------------------------------------------------------------------ opening without create
def test_open_of_a_missing_index_creates_nothing(tmp_path: Path) -> None:
    target = tmp_path / "parent" / "idx"
    with pytest.raises(FileNotFoundError):
        open_index(target, create=False)
    assert not target.exists() and not target.parent.exists()
    target.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        open_index(target, create=False)
    assert list(target.iterdir()) == [], "no lock file or other litter without create=True"


# ------------------------------------------------------------------ compaction thresholds
def _rows(index: Path) -> tuple[int, int]:
    con = duckdb.connect(str(index / DB_FILE), read_only=True)
    try:
        docs = con.execute("SELECT count(*) FROM docs").fetchall()[0][0]
        dead = con.execute("SELECT count(*) FROM tombstones").fetchall()[0][0]
        return int(docs), int(dead)
    finally:
        con.close()


@pytest.mark.parametrize(
    ("min_dead", "fraction", "compacts"),
    [
        (4, 0.5, True),  # both thresholds met exactly (4 dead of 8 rows): inclusive
        (5, 0.5, False),  # enough fraction, too few dead rows
        (4, 0.51, False),  # enough dead rows, too small a fraction
        (1, 0.01, True),
    ],
)
def test_compaction_needs_both_thresholds_inclusive(
    tmp_path: Path, min_dead: int, fraction: float, compacts: bool
) -> None:
    config = LocalBackendConfig(compact_min_dead_rows=min_dead, compact_dead_fraction=fraction)
    docs = docs_n(8)
    index = tmp_path / "idx"
    with open_index(index, config=config) as backend:
        backend.feed(docs)
        assert backend.delete([d.segment_id for d in docs[:4]]) == 4
    assert _rows(index) == (8, 4)
    with open_index(index, create=False, config=config) as backend:
        assert backend.count() == 4
        assert len(backend.fetch([d.segment_id for d in docs])) == 4
    assert _rows(index) == ((4, 0) if compacts else (8, 4))


# ------------------------------------------------------------------ boundaries of caps
@pytest.mark.parametrize("n_tokens", [3, 4])
def test_unordered_event_query_cap_is_inclusive(tmp_path: Path, n_tokens: int) -> None:
    tokens = ["FORCE_SPIKE_Z", "TANGENTIAL_SLIP", "GRASP_LOSS", "CONTACT_START"][:n_tokens]
    doc = make_doc(1, overrides={"event_sequence_tokens": " ".join(reversed(tokens))})
    config = LocalBackendConfig(max_unordered_event_tokens=3)
    with open_index(tmp_path / "idx", config=config) as backend:
        backend.feed([doc, *docs_n(3, offset=10)])
        plan = make_plan(event_query=event_query(*tokens, max_gap=0, ordered=False))
        request = make_leg_request("event_phrase", plan=plan)
        if n_tokens <= 3:
            assert ids_of(backend.recall(request)) == [doc.segment_id]
        else:
            with pytest.raises(ValueError, match="at most 3 tokens"):
                backend.recall(request)


def test_bm25_and_fetch_still_work_when_every_document_is_retired(tmp_path: Path) -> None:
    docs = docs_n(5)
    with open_index(tmp_path / "idx") as backend:
        backend.feed(docs)
        assert backend.delete([d.segment_id for d in docs]) == 5
        assert backend.count() == 0 and backend.recall(bm25("alpha")) == []
        assert backend.feed(docs[:1]).n_docs == 1
        assert ids_of(backend.recall(bm25("alpha"))) == [docs[0].segment_id]
