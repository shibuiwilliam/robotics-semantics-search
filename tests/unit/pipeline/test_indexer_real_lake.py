"""Annotate + index of the REAL ``bench-small`` lake with the pinned local models (P2-09 gate).

``@pytest.mark.integration`` + ``@pytest.mark.models``: excluded from the default run (it loads
e5-base and SigLIP2 weights and writes ``annotation.json`` beside every bench-small episode plus
``data/index/<name>/`` in the REAL repository ``data/``). Because it writes there, it additionally
needs the explicit opt-in ``ROBOSEARCH_REAL_LAKE_WRITE=1`` (a stray ``-m models`` run never touches
the lake); it is skipped without ``data/lake`` or the cached weights. Run it only as

    ROBOSEARCH_REAL_LAKE_WRITE=1 ROBOSEARCH_WORKERS=2 \
        uv run --no-sync python scripts/heavy_lock.py -- \
        uv run --no-sync pytest -m "models and integration" -s \
        tests/unit/pipeline/test_indexer_real_lake.py

Environment: ``ROBOSEARCH_REAL_INDEX_NAME`` (default ``bench-small``) names the index directory;
``ROBOSEARCH_REAL_REBUILD=1`` rebuilds it from scratch (otherwise the run resumes/no-ops, so a
re-run never destroys an index). ``-s`` prints the measured report. The conftest points
``ROBOSEARCH_DATA_DIR`` at a temporary directory; this test addresses the repository ``data/``
explicitly.
"""

from __future__ import annotations

import json
import os
from contextlib import closing
from pathlib import Path

import pytest

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline.annotator import annotate_run
from robosearch.pipeline.indexer import index_run
from robosearch.providers.base import TextEmbedder
from robosearch.providers.factory import build_provider
from robosearch.schemas import ParsedSearchPlan, QueryVectorKey, RecallChannel, RecallRequest
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Settings
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from tests.unit.providers.local_support import require_cached

E5_BASE = ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a")
SIGLIP2 = ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")

DATA = Path(__file__).resolve().parents[3] / "data"
CATALOG = DATA / "lake" / "catalog" / "episodes.parquet"
RUN_ID = "bench-small"
INDEX_NAME = os.environ.get("ROBOSEARCH_REAL_INDEX_NAME", "bench-small")
REBUILD = os.environ.get("ROBOSEARCH_REAL_REBUILD") == "1"
WRITE_OPT_IN = os.environ.get("ROBOSEARCH_REAL_LAKE_WRITE") == "1"
# (read at import time: the autouse fixture of tests/conftest.py strips ROBOSEARCH_* variables)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.models,
    pytest.mark.skipif(not CATALOG.is_file(), reason="data/lake is absent (no bench-small corpus)"),
    pytest.mark.skipif(
        not WRITE_OPT_IN,
        reason="writes annotation.json and data/index/ into the real lake: set "
        "ROBOSEARCH_REAL_LAKE_WRITE=1 to opt in",
    ),
    require_cached(*E5_BASE),
    require_cached(*SIGLIP2),
]


def test_annotate_then_index_bench_small() -> None:
    settings = Settings(data_dir=DATA)
    lake = LakePaths.from_settings(settings)
    episodes = Catalog(lake).query_episodes(run_id=RUN_ID)
    if not episodes:
        pytest.skip("no bench-small episodes in the catalog")
    rendered = {e.episode_id for e in episodes if e.rendered}

    annotated = annotate_run(RUN_ID, settings=settings)
    print("\nANNOTATE", json.dumps(annotated.to_dict(), indent=1, sort_keys=True))
    assert annotated.ok and annotated.episodes_total == len(episodes)
    assert annotated.annotated + annotated.recovered + len(annotated.skipped) == len(episodes)

    report = index_run(RUN_ID, index_name=INDEX_NAME, settings=settings, rebuild=REBUILD)
    print("INDEX", json.dumps(report.to_dict(), indent=1, sort_keys=True))
    assert report.ok and report.rejected == 0 and not report.failed
    assert report.docs_in_index == annotated.segments_total
    assert report.indexed + report.skipped_done == report.episodes_annotated
    assert report.vector_fields["text_emb"].endswith("(768d float16)")
    assert report.vector_fields["video_emb_wrist"].endswith("(768d float16)")
    assert report.vector_fields["motion_sensor_emb_canonical"].endswith("(80d float16)")

    path = DATA / "index" / INDEX_NAME
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    factory = LocalIndexBackendFactory()
    store = AnnotationStore(lake)
    with closing(factory(uri_from_local_path(path), manifest, create=False)) as backend:
        n_rendered_segments = sum(
            len(rec.segments) for e in rendered if (rec := store.read(e)) is not None
        )
        assert backend.count() == annotated.segments_total
        text_provider = build_provider("text_embed", settings.load_providers().get("text_embed"))
        assert isinstance(text_provider, TextEmbedder)
        try:
            query = text_provider.embed_texts(["the object slips out of the gripper"], role="query")
        finally:
            text_provider.close()
        hits = backend.recall(
            RecallRequest(
                channel=RecallChannel.ann_text,
                k=5,
                plan=ParsedSearchPlan(),
                vector_key=QueryVectorKey.text_to_text_emb,
                vector=tuple(float(x) for x in query[0]),
            )
        )
        docs = backend.fetch([h.segment_id for h in hits])
        assert hits and len(docs) == len(hits)
        for h, d in zip(hits, docs, strict=True):
            print(f"  {h.score:.3f} {d.segment_id} {d.auto_caption_en[:110]}")
    if report.indexed:  # only when this call did the work (a resume keeps no vector counters)
        assert report.vectors_by_field["text_emb"] == report.segments_fed
        assert report.vectors_by_field.get("video_emb_wrist", 0) <= n_rendered_segments
    print("index dir MB", round(report.index_bytes / 1e6, 1))
