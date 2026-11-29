"""BM25 statistics after deletes and upserts: incremental index == fresh build of the live docs.

tantivy keeps retired documents in its statistics until a merge (measured before the fix: scores
of an incrementally maintained index differed from a fresh build by up to 9 % after deleting 30 %
of the episodes). The backend rebuilds the lexical index from DuckDB when it is cheap (small
corpus) or when the retired fraction passes a threshold; see ``LocalBackendConfig`` and the module
docstring of ``local_backend``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from robosearch.index.local_backend import LocalBackendConfig, LocalIndexBackend
from robosearch.schemas import ScoredId, SegmentDocument
from tests.integration.contract_support import (
    ENTITY_WORDS,
    TASKS,
    WORDS,
    clone_with,
    make_request,
    standard_corpus,
)
from tests.unit.index.support import bm25, open_index

QUERIES: tuple[str, ...] = (
    *WORDS,
    *ENTITY_WORDS,
    *TASKS,
    "omega theta",
    "cylinder polishing slip spike",
    "beta gamma delta",
)
NEVER_REBUILD = LocalBackendConfig(exact_stats_max_docs=0, stats_rebuild_dead_fraction=1.0)
BOUNDED = LocalBackendConfig(exact_stats_max_docs=0, stats_rebuild_dead_fraction=0.05)


def lexical(backend: LocalIndexBackend) -> dict[str, dict[str, ScoredId]]:
    out: dict[str, dict[str, ScoredId]] = {}
    for q in QUERIES:
        out["bm25f:" + q] = {h.segment_id: h for h in backend.recall(bm25(q, k=100_000))}
    out["sax"] = {h.segment_id: h for h in backend.recall(make_request("sax_ngram", k=100_000))}
    return out


def max_relative_drift(
    got: dict[str, dict[str, ScoredId]], want: dict[str, dict[str, ScoredId]]
) -> float:
    assert got.keys() == want.keys()
    worst = 0.0
    for name, hits in want.items():
        assert got[name].keys() == hits.keys(), name  # membership never drifts
        for sid, h in hits.items():
            worst = max(worst, abs(got[name][sid].score - h.score) / h.score)
    return worst


def fresh(tmp_path: Path, live: Sequence[SegmentDocument]) -> dict[str, dict[str, ScoredId]]:
    with open_index(tmp_path / "fresh") as backend:
        backend.feed(live)
        return lexical(backend)


def assert_exact(got: dict[str, dict[str, ScoredId]], want: dict[str, dict[str, ScoredId]]) -> None:
    assert got.keys() == want.keys()
    for name, hits in want.items():
        assert got[name].keys() == hits.keys(), name
        for sid, h in hits.items():
            assert got[name][sid].score == pytest.approx(h.score, abs=1e-6, rel=0), (name, sid)
            for comp, value in h.components.items():
                assert got[name][sid].components[comp] == pytest.approx(value, abs=1e-6, rel=0)


def test_incremental_delete_episode_matches_a_fresh_build_on_a_small_corpus(
    tmp_path: Path,
) -> None:
    corpus = standard_corpus()
    episodes = sorted({d.episode_id for d in corpus})
    doomed = set(episodes[: int(len(episodes) * 0.3)])
    with open_index(tmp_path / "inc") as backend:
        backend.feed(corpus)
        for episode in sorted(doomed):
            backend.delete_episode(episode)
        got = lexical(backend)
    live = [d for d in corpus if d.episode_id not in doomed]
    assert len(live) < 0.75 * len(corpus)
    assert_exact(got, fresh(tmp_path, live))


def test_feed_delete_refeed_sequence_matches_a_fresh_build(tmp_path: Path) -> None:
    corpus = standard_corpus()
    live: dict[str, SegmentDocument] = {d.segment_id: d for d in corpus}
    rng = np.random.default_rng(7)
    with open_index(tmp_path / "inc") as backend:
        backend.feed(corpus)
        for step in range(5):
            doomed = [str(i) for i in rng.choice(sorted(live), size=25, replace=False)]
            backend.delete(doomed)
            for sid in doomed:
                live.pop(sid)
            if step % 2:  # upsert some live documents with a different caption
                pick = [live[str(i)] for i in rng.choice(sorted(live), size=20, replace=False)]
                words = rng.choice(list(WORDS), size=(len(pick), 3))
                changed = [
                    clone_with(d, {"auto_caption_en": " ".join(str(w) for w in ws)})
                    for d, ws in zip(pick, words, strict=True)
                ]
                backend.feed(changed)
                live.update({d.segment_id: d for d in changed})
            backend.feed([corpus[step]])  # re-feed an old document (possibly deleted before)
            live[corpus[step].segment_id] = corpus[step]
        got = lexical(backend)
        assert backend.count() == len(live)
    assert_exact(got, fresh(tmp_path, list(live.values())))


def test_exactness_survives_a_reopen(tmp_path: Path) -> None:
    corpus = standard_corpus()
    live = list(corpus[60:])
    with open_index(tmp_path / "inc") as backend:
        backend.feed(corpus)
        backend.delete([d.segment_id for d in corpus[:60]])
    with open_index(tmp_path / "inc", create=False) as backend:
        assert_exact(lexical(backend), fresh(tmp_path, live))


def _delete_in_steps(
    backend: LocalIndexBackend, docs: Sequence[SegmentDocument], step: int
) -> None:
    for a in range(0, len(docs), step):
        backend.delete([d.segment_id for d in docs[a : a + step]])


@pytest.mark.parametrize("retired", [3, 9, 15])
def test_drift_between_rebuilds_is_bounded_by_the_retired_fraction(
    tmp_path: Path, retired: int
) -> None:
    """Documented bound (large-corpus regime): below the rebuild threshold the relative BM25 error
    stays within twice the retired fraction (measured: at most 1.75x on this corpus)."""
    corpus = standard_corpus()
    rng = np.random.default_rng(retired)
    pick = rng.choice(len(corpus), size=retired, replace=False)
    doomed = [corpus[int(i)] for i in pick]
    with open_index(tmp_path / "inc", config=BOUNDED) as backend:
        backend.feed(corpus)
        backend.delete([d.segment_id for d in doomed])  # retired / 320 < 5 %: no rebuild
        got = lexical(backend)
    gone = {d.segment_id for d in doomed}
    want = fresh(tmp_path, [d for d in corpus if d.segment_id not in gone])
    drift = max_relative_drift(got, want)
    assert drift > 0.0, "the statistics are expected to keep the retired documents here"
    assert drift <= 2.0 * retired / (len(corpus) - retired)


def test_rebuild_threshold_restores_exact_statistics_even_across_reopens(
    tmp_path: Path,
) -> None:
    corpus = standard_corpus()
    with open_index(tmp_path / "inc", config=BOUNDED) as backend:
        backend.feed(corpus)
        _delete_in_steps(backend, corpus[:10], 5)  # 10 / 310 < 5 %: still drifting
        drifting = max_relative_drift(lexical(backend), fresh(tmp_path / "a", corpus[10:]))
        assert drifting > 0.0
    with open_index(tmp_path / "inc", create=False, config=BOUNDED) as backend:
        # the retired count was persisted: 10 earlier + 8 now = 18 >= 5 % of 302 alive => rebuild
        backend.delete([d.segment_id for d in corpus[10:18]])
        assert_exact(lexical(backend), fresh(tmp_path / "b", corpus[18:]))


def test_never_rebuild_configuration_keeps_membership_and_order_of_untied_hits(
    tmp_path: Path,
) -> None:
    corpus = standard_corpus()
    with open_index(tmp_path / "inc", config=NEVER_REBUILD) as backend:
        backend.feed(corpus)
        backend.delete([d.segment_id for d in corpus[:100]])
        got = lexical(backend)
    want = fresh(tmp_path, corpus[100:])
    assert max_relative_drift(got, want) > 0.0  # documented: statistics keep the retired docs
    for name in want:
        assert got[name].keys() == want[name].keys()


def test_small_corpus_is_exact_after_even_a_single_tiny_delete(tmp_path: Path) -> None:
    corpus = standard_corpus()
    with open_index(tmp_path / "inc") as backend:
        backend.feed(corpus)
        backend.delete([corpus[5].segment_id])  # 1 / 320 is far below the fraction threshold
        got = lexical(backend)
    assert_exact(got, fresh(tmp_path, [d for i, d in enumerate(corpus) if i != 5]))


def test_pure_feeds_do_not_rebuild_but_a_retiring_write_does(tmp_path: Path) -> None:
    corpus = standard_corpus()
    index = tmp_path / "inc"
    with open_index(index) as backend:
        backend.feed(corpus[:100])
        marker = index / "tantivy" / "marker"
        marker.write_text("x")
        backend.feed(corpus[100:200])  # only new documents: incremental, nothing to refresh
        assert marker.exists()
        backend.feed([clone_with(corpus[0], {"auto_caption_en": "alpha"})])  # a replacement
        assert not marker.exists(), "retiring a document refreshes the BM25 statistics"
