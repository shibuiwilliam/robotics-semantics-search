"""Builders of the browser tests (no tests here): a planted corpus, a real server on 127.0.0.1 and
a reader of the feedback log.

The corpus has two episodes in a tmp lake: episode ``RENDERED`` with telemetry and a real H.264
wrist video, episode ``BARE`` with telemetry only. Their captions carry markup that must show up on
the page as text. Catalog rows, annotation records and frame timestamps are planted too, so a
segment can be exported.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import duckdb
import numpy as np
import uvicorn
from fastapi import FastAPI

from robosearch.api.app import create_app
from robosearch.api.config import ApiConfig, DtwServingConfig, LtrServingConfig
from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.schemas import (
    SCHEMA_VERSION,
    FeedbackEvent,
    SegmentDocument,
    uri_from_local_path,
)
from robosearch.settings import Settings
from robosearch.storage import zarr_store
from robosearch.storage.annotation_store import (
    ANNOTATION_LAYOUT_VERSION,
    AnnotationRecord,
    AnnotationStore,
    EpisodePointers,
    SegmentAnnotation,
)
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import VideoWriter
from tests.integration.contract_support import episode_id_of, make_doc
from tests.unit.api.phase3_support import PROVIDERS_YAML, mock_manifest
from tests.unit.api.support import episode_dir, write_telemetry
from tests.unit.storage.export_support import episode_record, nearest_steps

RENDERED: Final[str] = episode_id_of(0)
BARE: Final[str] = episode_id_of(1)
HOSTILE_EN: Final[str] = (
    'alpha grasp <img src=x onerror="window.injected=1"><script>window.injected=2</script>'
)
HOSTILE_JA: Final[str] = "ベータ <b>太字</b> &amp; <a href=javascript:window.injected=3>リンク</a>"
SEGMENT_VIDEO: Final[str] = f"{RENDERED}:sliding_2s:0001"
SEGMENT_BARE: Final[str] = f"{BARE}:sliding_2s:0002"


def write_video(path: Path, *, seconds: int = 4, fps: int = 30) -> None:
    """A real H.264 mp4 (64x48): a bar that moves one column per frame."""
    with VideoWriter(uri_from_local_path(path), 64, 48, float(fps)) as writer:
        for k in range(seconds * fps):
            frame = np.full((48, 64, 3), 40, dtype=np.uint8)
            frame[:, k % 64, :] = 220
            writer.write(frame)


def plant_corpus(tmp_path: Path) -> Settings:
    """``<tmp>/data`` with the two-episode lake and the ``default`` index over it."""
    providers = tmp_path / "providers.yaml"
    providers.write_text(PROVIDERS_YAML, encoding="utf-8")
    settings = Settings(data_dir=tmp_path / "data", providers_config_path=providers)
    (settings.lake_dir / "episodes").mkdir(parents=True)
    for seed, episode_id in enumerate((RENDERED, BARE)):
        write_telemetry(settings.lake_dir, episode_id, steps=2500, seed=seed)  # 5 s
    video = episode_dir(settings.lake_dir, RENDERED) / "wrist_cam.mp4"
    write_video(video)  # 4 s
    docs = [
        make_doc(
            1,
            episode=0,
            start_sec=1.0,  # a 2.0 s window inside the video
            overrides={
                "auto_caption_en": HOSTILE_EN,
                "auto_caption_ja": HOSTILE_JA,
                "uris.video_wrist_uri": uri_from_local_path(video),
            },
        ),
        make_doc(2, episode=1, start_sec=0.5, overrides={"auto_caption_en": "alpha slip"}),
    ]
    plant_export_records(settings, docs)
    backend = LocalIndexBackendFactory()(
        uri_from_local_path(settings.index_dir / "default"), mock_manifest(), create=True
    )
    try:
        report = backend.feed(docs)
        assert report.n_failed == 0, report.errors
    finally:
        backend.close()
    return settings


def plant_export_records(settings: Settings, docs: list[SegmentDocument]) -> None:
    """The lake records an export reads: catalog rows, annotations, wrist frame timestamps."""
    lake = LakePaths.from_settings(settings)
    with zarr_store.open_telemetry(lake.telemetry_zarr(RENDERED)) as reader:
        time_axis = reader.time.copy()
    frames = nearest_steps(time_axis)[:120]  # the 4 s video
    zarr_store.write_frame_timestamps(
        lake.telemetry_zarr(RENDERED), "wrist_cam", time_axis[frames], fps=30.0
    )
    Catalog(lake).append_episodes(
        [
            episode_record(RENDERED, steps=2500, rendered=True),
            episode_record(BARE, steps=2500, rendered=False),
        ]
    )
    for document in docs:
        AnnotationStore(lake).write(
            AnnotationRecord(
                layout_version=ANNOTATION_LAYOUT_VERSION,
                segment_schema_version=SCHEMA_VERSION,
                episode_id=document.episode_id,
                run_id="ui-test-run",
                annotation_config_sha256="d" * 64,
                rendered=document.episode_id == RENDERED,
                duration_sec=5.0,
                pointers=EpisodePointers(),
                segments=(SegmentAnnotation.from_document(document),),
            )
        )


def make_app(settings: Settings) -> FastAPI:
    """The default wiring (real feedback log) without the LTR models and the DTW cache."""
    config = ApiConfig(ltr=LtrServingConfig(enabled=False), dtw=DtwServingConfig(enabled=False))
    return create_app(settings, config=config)


@contextmanager
def running(app: FastAPI) -> Generator[int]:
    """Serve ``app`` with uvicorn on ``127.0.0.1`` (a free port, yielded) in a thread."""
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, lifespan="on")
    )
    thread = threading.Thread(target=server.run, name="ui-test-server", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 60.0
        while not server.started:
            assert thread.is_alive(), "the server thread ended during startup"
            assert time.monotonic() < deadline, "the server did not start in time"
            threading.Event().wait(0.02)
        yield int(server.servers[0].sockets[0].getsockname()[1])
    finally:
        server.should_exit = True
        thread.join(30.0)
        assert not thread.is_alive(), "the server did not stop"


def logged_events(settings: Settings) -> list[FeedbackEvent]:
    """Every event of the feedback log, in ``received_at`` order (layout: ``schemas.feedback``)."""
    root = settings.data_dir / "logs" / "feedback" / "events"
    if not any(root.glob("dt=*/part-*.parquet")):
        return []
    with duckdb.connect() as connection:
        rows = connection.execute(
            "SELECT record_json FROM read_parquet(?) ORDER BY timestamp, event_id",
            [str(root / "dt=*" / "part-*.parquet")],
        ).fetchall()
    return [FeedbackEvent.model_validate_json(str(row[0])) for row in rows]
