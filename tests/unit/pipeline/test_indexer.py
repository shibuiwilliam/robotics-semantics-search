"""Index stage on a tiny temporary lake with mock providers and the REAL ``LocalIndexBackend``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from robosearch.index.base import IndexBackend, IndexBackendFactory
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline._annotate.config import AnnotatorConfig, StatsConfig
from robosearch.pipeline._embed.config import EmbeddersConfig, VideoConfig
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import (
    IndexBuildError,
    IndexBuildMismatchError,
    IndexerConfig,
    IndexLedgerError,
    IndexReport,
    index_run,
    load_indexer_config,
)
from robosearch.providers.base import Provider
from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder
from robosearch.schemas import (
    FeedReport,
    ManifestMismatchError,
    ParsedSearchPlan,
    QueryVectorKey,
    RecallChannel,
    RecallRequest,
)
from robosearch.schemas.events import PhysicsEventType
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.search import EventQuery
from robosearch.schemas.segment import SegmentDocument, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.run_manifest import LATEST_NAME
from tests.unit.pipeline.test_annotator_support import RUN_ID, TinyLake, episode_id, make_lake

pytestmark = pytest.mark.unit

NAME = "unit-index"


def _providers(text: int = 48, ts: int = 32, img: int = 64) -> dict[str, Provider]:
    return {
        "text_embed": MockTextEmbedder(text),
        "ts_embed": MockTSEmbedder(ts),
        "video_embed": MockImageTextEmbedder(img),
    }


def _index(tiny: TinyLake, name: str = NAME, **kw: Any) -> IndexReport:
    kw.setdefault("providers", _providers())
    return index_run(RUN_ID, index_name=name, settings=tiny.settings, **kw)


@contextmanager
def _open(tiny: TinyLake, name: str = NAME) -> Generator[IndexBackend]:
    path = tiny.settings.index_dir / name
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)
    try:
        yield backend
    finally:
        backend.close()


def _recorder(into: list[tuple[str, str]]) -> Callable[[str, str], None]:
    def callback(episode_id: str, status: str) -> None:
        into.append((episode_id, status))

    return callback


def _dump(tiny: TinyLake, ids: list[str], name: str = NAME) -> list[dict[str, Any]]:
    with _open(tiny, name) as backend:
        return [d.model_dump(mode="json") for d in backend.fetch(ids)]


def _all_ids(tiny: TinyLake) -> list[str]:
    store = AnnotationStore(tiny.lake)
    return sorted(
        s.segment_id
        for eid in tiny.ids
        if (rec := store.read(eid)) is not None
        for s in rec.segments
    )


@pytest.fixture
def annotated(tmp_path: Path) -> TinyLake:
    tiny = make_lake(tmp_path, 5, rendered=(0,), diverged=(3,))
    annotate_run(RUN_ID, settings=tiny.settings)
    return tiny


# ------------------------------------------------------------------------------ basics
def test_indexes_annotated_episodes_with_vectors_and_manifest(annotated: TinyLake) -> None:
    report = _index(annotated)
    ids = _all_ids(annotated)
    assert report.ok and report.rejected == 0 and report.failed == {}
    assert (report.episodes_total, report.episodes_annotated, report.not_annotated) == (5, 4, 1)
    assert report.indexed == 4 and report.skipped_done == 0
    assert report.segments_fed == report.docs_in_index == len(ids) > 0
    assert report.rendered_episodes == 1 and report.unrendered_episodes == 3
    assert sum(report.segments_by_type.values()) == len(ids)
    # text and motion vectors for every segment; video only for the rendered episode
    assert report.vectors_by_field["text_emb"] == len(ids)
    assert report.vectors_by_field["motion_sensor_emb_canonical"] == len(ids)
    n_rendered_segments = sum(1 for i in ids if i.startswith(episode_id(0)))
    assert report.vectors_by_field["video_emb_wrist"] == n_rendered_segments
    assert report.vectors_by_field["video_emb_third_person"] == n_rendered_segments
    assert "motion_sensor_emb_robot" not in report.vectors_by_field  # ADR-0006: stays null
    assert report.index_bytes > 0 and report.peak_rss_mb > 0 and report.segments_per_sec

    manifest = IndexManifest.model_validate_json(
        (annotated.settings.index_dir / NAME / "index_manifest.json").read_text()
    )
    dims = {v.field: (v.provider, v.dims, v.dtype.value) for v in manifest.vector_fields}
    assert dims == {
        "text_emb": ("mock", 48, "float16"),
        "video_emb_wrist": ("mock", 64, "float16"),
        "video_emb_third_person": ("mock", 64, "float16"),
        "motion_sensor_emb_canonical": ("mock", 32, "float16"),
    }
    assert manifest.corpus_name == RUN_ID
    assert set(report.vector_fields) == set(dims)

    with _open(annotated) as backend:
        docs = backend.fetch(ids)
        assert [d.segment_id for d in docs] == ids and backend.count() == len(ids)
        by_ep: dict[str, list[SegmentDocument]] = {}
        for d in docs:
            by_ep.setdefault(d.episode_id, []).append(d)
        assert episode_id(3) not in by_ep  # the diverged episode was never annotated
        for d in by_ep[episode_id(0)]:
            assert d.vectors.video_emb_wrist is not None and d.uris.video_wrist_uri is not None
        for eid in (episode_id(1), episode_id(2), episode_id(4)):
            for d in by_ep[eid]:
                assert d.vectors.video_emb_wrist is None and d.uris.video_wrist_uri is None
                assert len(d.vectors.text_emb) == 48
        # the real backend answers every kind of leg over what was indexed
        plan = ParsedSearchPlan(
            lexical_query="pick_and_place",
            event_query=EventQuery(tokens=(PhysicsEventType.CONTACT_START,), max_gap=2),
        )
        for channel in (RecallChannel.bm25f, RecallChannel.event_phrase):
            hits = backend.recall(RecallRequest(channel=channel, k=1000, plan=plan))
            assert hits, channel
        probe = docs[3]
        assert probe.vectors.motion_sensor_emb_canonical
        ann = backend.recall(
            RecallRequest(
                channel=RecallChannel.ann_motion_canonical,
                k=3,
                plan=ParsedSearchPlan(),
                vector_key=QueryVectorKey.motion_to_canonical,
                vector=tuple(probe.vectors.motion_sensor_emb_canonical),
            )
        )
        assert ann[0].score == pytest.approx(1.0, abs=1e-3)


def test_dimension_of_every_vector_follows_the_providers(annotated: TinyLake) -> None:
    _index(annotated, providers=_providers(text=40, ts=24, img=16))
    with _open(annotated) as backend:
        doc = backend.fetch(_all_ids(annotated)[:1])[0]
    assert len(doc.vectors.text_emb) == 40
    assert len(doc.vectors.motion_sensor_emb_canonical) == 24


def test_progress_and_not_annotated_statuses(annotated: TinyLake) -> None:
    seen: list[tuple[str, str]] = []
    _index(annotated, progress=_recorder(seen))
    statuses = dict(seen)
    assert statuses[episode_id(3)] == "not_annotated"
    assert [s for _, s in seen].count("indexed") == 4
    again: list[tuple[str, str]] = []
    _index(annotated, progress=_recorder(again))
    assert [s for _, s in again].count("skipped_done") == 4


def test_stage_does_not_steal_the_latest_pointer(annotated: TinyLake) -> None:
    runs = annotated.settings.runs_dir
    (runs / LATEST_NAME).write_text(f"{RUN_ID}\n", encoding="utf-8")
    _index(annotated)
    assert (runs / LATEST_NAME).read_text(encoding="utf-8").strip() == RUN_ID
    assert (runs / f"index-{NAME}").is_dir()


def test_requires_annotations_and_valid_names(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 2, rendered=())
    with pytest.raises(IndexBuildError, match="run the annotate stage first"):
        _index(tiny)
    with pytest.raises(ValueError, match="invalid index name"):
        _index(tiny, name="../escape")
    with pytest.raises(ValueError, match="no episodes of run"):
        index_run("missing", index_name=NAME, settings=tiny.settings, providers=_providers())
    assert not (tiny.settings.index_dir / NAME).exists()  # nothing created on a refusal


def test_mixed_annotation_configurations_are_refused(annotated: TinyLake) -> None:
    cfg = AnnotatorConfig(stats=StatsConfig(snr_default_db=2.0))
    annotate_run(RUN_ID, settings=annotated.settings, config=cfg, episode_ids=[episode_id(1)])
    with pytest.raises(IndexBuildError, match="different annotation configurations"):
        _index(annotated)


# ------------------------------------------------------------------------- idempotence
def test_second_run_is_a_no_op(annotated: TinyLake) -> None:
    first = _index(annotated)
    before = _dump(annotated, _all_ids(annotated))
    second = _index(annotated)
    assert (second.indexed, second.skipped_done, second.segments_fed) == (0, 4, 0)
    assert second.docs_in_index == first.docs_in_index and second.ok
    assert _dump(annotated, _all_ids(annotated)) == before


def test_rebuild_from_the_lake_gives_an_identical_document_set(annotated: TinyLake) -> None:
    _index(annotated)
    ids = _all_ids(annotated)
    before = _dump(annotated, ids)
    # (a) delete the index directory by hand: the ledger is stale and dropped, not trusted
    shutil.rmtree(annotated.settings.index_dir / NAME)
    again = _index(annotated)
    assert again.indexed == 4 and again.skipped_done == 0
    assert _dump(annotated, ids) == before
    # (b) explicit rebuild
    rebuilt = _index(annotated, rebuild=True)
    assert rebuilt.rebuilt and rebuilt.indexed == 4
    assert _dump(annotated, ids) == before
    # (c) a second index with another name holds exactly the same documents
    _index(annotated, name="other")
    assert _dump(annotated, ids, "other") == before


def test_batch_size_does_not_change_the_documents(annotated: TinyLake) -> None:
    _index(annotated, name="b1", config=IndexerConfig(episodes_per_batch=1))
    _index(annotated, name="b8", config=IndexerConfig(episodes_per_batch=8))
    ids = _all_ids(annotated)
    assert _dump(annotated, ids, "b1") == _dump(annotated, ids, "b8")


# ------------------------------------------------------------------------ integrity
def test_manifest_mismatch_is_refused_and_nothing_changes(annotated: TinyLake) -> None:
    _index(annotated)
    ids = _all_ids(annotated)
    before = _dump(annotated, ids)
    with pytest.raises(ManifestMismatchError, match="dims"):
        _index(annotated, providers=_providers(text=40))  # another embedding space
    assert _dump(annotated, ids) == before
    # rebuild is the explicit way to change the space
    report = _index(annotated, providers=_providers(text=40), rebuild=True)
    assert report.ok and report.indexed == 4
    assert len(_dump(annotated, ids[:1])[0]["vectors"]["text_emb"]) == 40


def test_pooling_mode_change_is_refused_until_rebuild(annotated: TinyLake) -> None:
    _index(annotated)
    mean4 = EmbeddersConfig(video=VideoConfig(pooling="mean4"))
    with pytest.raises(IndexBuildMismatchError, match="rebuild=True"):
        _index(annotated, embedders_config=mean4)
    report = _index(annotated, embedders_config=mean4, rebuild=True)
    assert report.ok and report.indexed == 4


def test_video_off_is_a_different_build_and_needs_no_image_provider(annotated: TinyLake) -> None:
    _index(annotated)
    off = EmbeddersConfig(video=VideoConfig(enabled=False))
    with pytest.raises((IndexBuildMismatchError, ManifestMismatchError)):
        _index(annotated, embedders_config=off)  # the video fields vanish from the manifest
    providers = {k: v for k, v in _providers().items() if k != "video_embed"}
    report = _index(annotated, name="novideo", embedders_config=off, providers=providers)
    assert report.ok and "video_emb_wrist" not in report.vectors_by_field


def test_annotation_configuration_change_requires_a_rebuild(annotated: TinyLake) -> None:
    _index(annotated)
    cfg = AnnotatorConfig(stats=StatsConfig(snr_default_db=2.0))
    annotate_run(RUN_ID, settings=annotated.settings, config=cfg)  # e.g. VLM on / new stats
    with pytest.raises(IndexBuildMismatchError, match="rebuild=True"):
        _index(annotated)
    assert _index(annotated, rebuild=True).ok


def test_segment_type_filter_is_part_of_the_build(annotated: TinyLake) -> None:
    only_phases = IndexerConfig(segment_types=(SegmentType.event_phase,))
    report = _index(annotated, config=only_phases)
    assert set(report.segments_by_type) == {"event_phase"}
    with pytest.raises(IndexBuildMismatchError):
        _index(annotated)  # the default config would mix a different segment set into it


def test_stale_ledger_claiming_more_than_the_index_holds_is_refused(annotated: TinyLake) -> None:
    _index(annotated)
    with _open(annotated) as backend:
        assert backend.delete_episode(episode_id(1)) > 0  # someone damaged the index
    with pytest.raises(IndexLedgerError, match="rebuild=True"):
        _index(annotated)
    assert _index(annotated, rebuild=True).ok


def test_reannotated_episode_replaces_its_old_documents(annotated: TinyLake) -> None:
    first = _index(annotated)
    store = AnnotationStore(annotated.lake)
    record = store.read(episode_id(1))
    assert record is not None
    dropped = record.segments[-1].segment_id
    store.write(record.model_copy(update={"segments": record.segments[:-1]}))
    second = _index(annotated)
    assert second.indexed == 1 and second.skipped_done == 3
    assert second.docs_in_index == first.docs_in_index - 1
    with _open(annotated) as backend:
        assert backend.fetch([dropped]) == []  # replaced, not merged


def test_annotation_older_than_the_catalog_is_not_indexed(annotated: TinyLake) -> None:
    """Pass 2 rendered an episode after it was annotated: its pointers are stale."""
    catalog = Catalog(annotated.lake)
    ep = catalog.get_episode(episode_id(2))
    assert ep is not None
    catalog.append_episodes([ep.model_copy(update={"rendered": True})])
    report = _index(annotated)
    assert set(report.failed) == {episode_id(2)} and "rendered flag" in report.failed[episode_id(2)]
    assert report.indexed == 3 and not report.ok
    with _open(annotated) as backend:
        assert backend.fetch([i for i in _all_ids(annotated) if i.startswith(episode_id(2))]) == []
    annotate_run(RUN_ID, settings=annotated.settings)  # re-annotate, then it indexes
    fixed = _index(annotated)
    assert fixed.ok and fixed.indexed == 1


# --------------------------------------------------------------------------- failures
class _RejectingFactory:
    """Wraps the local factory; the backend it opens rejects every document of one episode."""

    def __init__(self, reject_episode: str) -> None:
        self._inner = LocalIndexBackendFactory()
        self._episode = reject_episode

    def __call__(self, location: str, manifest: IndexManifest, *, create: bool = False) -> Any:
        backend = self._inner(location, manifest, create=create)
        episode = self._episode
        real_feed = backend.feed

        def feed(docs: Any) -> FeedReport:
            docs = list(docs)
            keep = [d for d in docs if d.episode_id != episode]
            report = real_feed(keep)
            lost = len(docs) - len(keep)
            return FeedReport(
                n_docs=report.n_docs,
                n_failed=lost,
                errors=tuple(f"rejected {i}" for i in range(lost)),
            )

        backend.feed = feed  # type: ignore[method-assign]
        return backend


def test_rejected_documents_fail_their_batch_and_are_reported(annotated: TinyLake) -> None:
    factory: IndexBackendFactory = _RejectingFactory(episode_id(2))  # type: ignore[assignment]
    report = _index(annotated, backend_factory=factory, config=IndexerConfig(episodes_per_batch=1))
    assert not report.ok and report.rejected > 0
    assert set(report.failed) == {episode_id(2)}
    assert report.indexed == 3 and report.errors
    fixed = _index(annotated)  # the retry feeds it (attempt 2 of 3) with the real backend
    assert fixed.ok and fixed.indexed == 1 and fixed.skipped_done == 3


def test_provider_failure_marks_the_batch_failed_and_the_run_continues(
    annotated: TinyLake,
) -> None:
    class Boom(MockTSEmbedder):
        def embed_windows(self, windows: Any) -> Any:
            raise RuntimeError("provider down")

    providers = _providers()
    providers["ts_embed"] = Boom(32)
    report = _index(annotated, providers=providers, config=IndexerConfig(episodes_per_batch=2))
    assert not report.ok and len(report.failed) == 4 and report.indexed == 0
    assert all("RuntimeError" in msg for msg in report.failed.values())
    assert report.docs_in_index == 0
    ok = _index(annotated)  # retryable
    assert ok.ok and ok.indexed == 4


# ------------------------------------------------------------------------------ kill
KILL_SCRIPT = textwrap.dedent(
    """
    import time
    import robosearch.pipeline.indexer as ix
    from robosearch.providers.mock import MockImageTextEmbedder, MockTextEmbedder, MockTSEmbedder

    real = ix._Feeder._feed_batch
    calls = {"n": 0}

    def slow(self, batch):
        calls["n"] += 1
        if calls["n"] == 3:  # two episodes fed and ledgered, this batch claimed but not fed
            print("READY", flush=True)
            time.sleep(120)
        return real(self, batch)

    ix._Feeder._feed_batch = slow
    ix.index_run(
        "unit-run",
        index_name="victim",
        config=ix.IndexerConfig(episodes_per_batch=1),
        providers={
            "text_embed": MockTextEmbedder(48),
            "ts_embed": MockTSEmbedder(32),
            "video_embed": MockImageTextEmbedder(64),
        },
    )
    """
)


def test_killed_index_run_resumes_to_the_identical_document_set(tmp_path: Path) -> None:
    tiny = make_lake(tmp_path, 5, rendered=(0,))
    annotate_run(RUN_ID, settings=tiny.settings)
    _index(tiny, name="reference")
    ids = _all_ids(tiny)
    reference = _dump(tiny, ids, "reference")

    env = {**os.environ, "ROBOSEARCH_DATA_DIR": str(tiny.settings.data_dir)}
    proc = subprocess.Popen(
        [sys.executable, "-c", KILL_SCRIPT], stdout=subprocess.PIPE, text=True, env=env
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "READY"
        proc.kill()  # SIGKILL
    finally:
        proc.kill()
        proc.wait(timeout=30)

    resumed = _index(tiny, name="victim")
    assert resumed.skipped_done == 2 and resumed.indexed == 3 and resumed.ok
    assert resumed.docs_in_index == len(ids)
    assert _dump(tiny, ids, "victim") == reference


def test_shipped_config_mirrors_the_model_defaults(tmp_path: Path) -> None:
    assert load_indexer_config() == IndexerConfig()
    bad = tmp_path / "bad.yaml"
    bad.write_text("episodes_per_batch: 4\nmodel: some/model-id\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        load_indexer_config(bad)
