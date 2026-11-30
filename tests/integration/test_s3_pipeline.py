"""ADR-0015 end to end: bench-tiny on an ``s3://`` lake equals the same run on a local lake.

Pass 1 (20 episodes, spawned workers), Pass 2 (2 rendered, real renderer), annotate and index
(mock providers, local index) run twice, once per lake, with separate data directories. Needs the
server of ``docker-compose.yml``; renders, so run it under the heavy lock::

    uv run --no-sync python scripts/heavy_lock.py --timeout 3600 -- \\
        uv run --no-sync pytest tests/integration/test_s3_pipeline.py -m s3 -q -s
"""

from __future__ import annotations

import hashlib
import json
import os
import textwrap
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robosearch.index.local_backend import LocalIndexBackendFactory
from robosearch.pipeline.annotator import AnnotateReport, annotate_run
from robosearch.pipeline.indexer import IndexReport, index_run
from robosearch.schemas import IndexManifest, SegmentDocument
from robosearch.schemas.raw import ZARR_OPTIONAL_ARRAY_NAMES
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import Settings, clear_settings_cache, get_settings
from robosearch.sim.corpus import CorpusError, build_corpus, load_corpus_config
from robosearch.sim.pass1_physics import Pass1Summary, run_pass1
from robosearch.sim.pass2_render import Pass2Summary, run_pass2
from robosearch.storage.annotation_store import AnnotationStore
from robosearch.storage.catalog import Catalog
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.video_io import read_depth_mm, read_seg_ids, read_video_window
from robosearch.storage.zarr_store import open_telemetry
from tests.integration.test_s3_support import S3Bucket, s3_bucket

pytestmark = pytest.mark.s3

__all__ = ["s3_bucket"]

RUN = "bench-tiny"
_ARRAYS = (
    "time",
    "qpos",
    "qvel",
    "qacc",
    "ctrl",
    "act",
    "actuator_force",
    "sensordata",
    "canonical",
    "contact_summary",
    "canonical_50hz",
)
_PROVIDERS = textwrap.dedent(
    """
    text_embed:  {tier: mock, provider: mock, dims: 48}
    video_embed: {tier: mock, provider: mock, dims: 64}
    ts_embed:    {tier: mock, provider: mock, dims: 80}
    captioner:   {tier: mock, provider: mock}
    router_llm:  {tier: mock, provider: mock}
    judge:       {tier: mock, provider: mock}
    """
)


@dataclass
class Run:
    pass1: Pass1Summary
    pass2: Pass2Summary
    annotate: AnnotateReport
    index: IndexReport
    seconds: dict[str, float]


def _use_lake(monkeypatch: pytest.MonkeyPatch, data_dir: Path, lake_uri: str | None) -> Settings:
    monkeypatch.setenv("ROBOSEARCH_DATA_DIR", str(data_dir))
    if lake_uri is None:
        monkeypatch.delenv("ROBOSEARCH_LAKE_URI", raising=False)
    else:
        monkeypatch.setenv("ROBOSEARCH_LAKE_URI", lake_uri)
    clear_settings_cache()
    return get_settings()


def _pipeline() -> Run:
    corpus = load_corpus_config(RUN)
    seconds: dict[str, float] = {}

    def timed[T](name: str, call: Any) -> Any:
        started = time.perf_counter()
        result = call()
        seconds[name] = round(time.perf_counter() - started, 2)
        return result

    pass1 = timed("pass1", lambda: run_pass1(corpus.pass1, run_id=RUN))
    pass2 = timed("pass2", lambda: run_pass2(corpus.pass2, run_id=RUN))
    annotate = timed("annotate", lambda: annotate_run(RUN))
    index = timed("index", lambda: index_run(RUN, index_name=RUN))
    return Run(pass1, pass2, annotate, index, seconds)


def _documents(settings: Settings) -> list[SegmentDocument]:
    lake = LakePaths.from_settings(settings)
    store = AnnotationStore(lake)
    ids: list[str] = []
    for episode in Catalog(lake).query_episodes(run_id=RUN):
        record = store.read(episode.episode_id)
        if record is not None:
            ids += [s.segment_id for s in record.segments]
    path = settings.index_dir / RUN
    manifest = IndexManifest.model_validate_json((path / "index_manifest.json").read_text())
    backend = LocalIndexBackendFactory()(uri_from_local_path(path), manifest, create=False)
    try:
        assert backend.count() == len(ids)
        return backend.fetch(sorted(ids))
    finally:
        backend.close()


def _rebased(value: Any, old: str, new: str) -> Any:
    """``value`` with the lake root ``old`` replaced by ``new`` in every string."""
    if isinstance(value, str):
        return new + value[len(old) :] if value.startswith(old + "/") else value
    if isinstance(value, Mapping):
        return {k: _rebased(v, old, new) for k, v in value.items()}  # pyright: ignore[reportUnknownVariableType]
    if isinstance(value, list):
        return [_rebased(v, old, new) for v in value]  # pyright: ignore[reportUnknownVariableType]
    return value


def _digests(files: Mapping[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(data).hexdigest() for name, data in sorted(files.items())}


def _local_files(base: Path) -> dict[str, bytes]:
    return {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}


def _files_below(path: Path) -> list[str]:
    return sorted(str(p) for p in path.rglob("*") if p.is_file()) if path.exists() else []


@pytest.mark.timeout(600)
def test_bench_tiny_on_s3_equals_the_local_lake(
    s3_bucket: S3Bucket, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    providers = tmp_path / "providers.yaml"
    providers.write_text(_PROVIDERS, encoding="utf-8")
    monkeypatch.setenv("ROBOSEARCH_PROVIDERS_CONFIG_PATH", str(providers))

    local = _use_lake(monkeypatch, tmp_path / "local", None)
    local_run = _pipeline()
    local_lake = LakePaths.from_settings(local)
    local_rows = Catalog(local_lake).query_episodes(run_id=RUN)
    local_docs = _documents(local)

    remote = _use_lake(monkeypatch, tmp_path / "remote", s3_bucket.lake_uri)
    remote_run = _pipeline()
    remote_lake = LakePaths.from_settings(remote)
    assert remote_lake.root == s3_bucket.lake_uri
    remote_rows = Catalog(remote_lake).query_episodes(run_id=RUN)
    remote_docs = _documents(remote)

    # -- both runs did the whole job
    for run in (local_run, remote_run):
        assert run.pass1.episodes_done == run.pass1.episodes_run == 20
        assert run.pass1.failed_shards == [] and run.pass1.skipped_shards == []
        assert len(run.pass2.rendered) == 2 and not run.pass2.failed
        assert run.annotate.ok and run.annotate.annotated == 20 - len(run.annotate.skipped)
        assert run.index.ok and run.index.indexed == run.annotate.annotated
    assert local_run.index.segments_fed == remote_run.index.segments_fed > 0

    # -- nothing was written under the local lake of the remote run
    assert _files_below(remote.lake_dir) == []

    # -- catalog rows and documents are equal up to the lake root
    def dump(rows: Any) -> list[Any]:
        return [r.model_dump(mode="json") for r in rows]

    assert len(local_rows) == 20
    assert sum(r.rendered for r in remote_rows) == 2
    assert dump(local_rows) == _rebased(dump(remote_rows), remote_lake.root, local_lake.root)
    assert all(r.mjcf_uri.startswith("s3://") for r in remote_rows)
    for doc in remote_docs:
        uris = [u for u in doc.uris.model_dump().values() if u is not None]
        assert uris and all(str(u).startswith(remote_lake.root + "/") for u in uris), doc.uris
    assert len(local_docs) == len(remote_docs) == remote_run.index.segments_fed
    assert dump(local_docs) == _rebased(dump(remote_docs), remote_lake.root, local_lake.root)

    # -- every stored byte is equal (model.xml, ground truth, telemetry, mp4, depth, seg,
    #    annotation records); telemetry arrays and frame timestamps are compared through readers
    n_objects, n_bytes, n_arrays, n_stamps = 0, 0, 0, 0
    for row in local_rows:
        eid = row.episode_id
        here = _local_files(local.episodes_dir / eid)
        there = s3_bucket.tree(remote_lake.episode_dir(eid))
        assert _digests(there) == _digests(here), eid
        assert "telemetry.zarr/zarr.json" in there and "ground_truth.json" in there
        n_objects += len(there)
        n_bytes += sum(len(v) for v in there.values())
        with (
            open_telemetry(local_lake.telemetry_zarr(eid)) as a,
            open_telemetry(remote_lake.telemetry_zarr(eid)) as b,
        ):
            assert a.attrs == b.attrs
            names = [*_ARRAYS, *(n for n in ZARR_OPTIONAL_ARRAY_NAMES if a.has_array(n))]
            for name in names:
                np.testing.assert_array_equal(b.read_array(name), a.read_array(name), name)
                n_arrays += 1
            assert a.camera_names() == b.camera_names()
            assert bool(a.camera_names()) == row.rendered
            for camera in a.camera_names():
                stamps = b.read_frame_timestamps(camera)
                np.testing.assert_array_equal(stamps, a.read_frame_timestamps(camera))
                assert bool(np.isin(stamps, b.time).all())
                n_stamps += 1
    assert n_stamps == 4
    keys = set(s3_bucket.objects())
    assert "lake/catalog/episodes.parquet" in keys
    assert "lake/lake-id" in keys  # the identity the run ledgers are bound to
    assert all(k.startswith(("lake/episodes/", "lake/catalog/")) for k in keys - {"lake/lake-id"})
    assert not any(k.endswith((".lock", ".tmp")) or ".conditional-check-" in k for k in keys)

    # -- DTW-style reads, video and image windows over s3 documents
    by_id = {d.segment_id: d for d in local_docs}
    rendered = [d for d in remote_docs if d.uris.video_wrist_uri is not None]
    assert rendered
    sample = rendered[:2] + [d for d in remote_docs if d.uris.video_wrist_uri is None][:3]
    cold_ms: list[float] = []
    warm_ms: list[float] = []
    for doc in sample:
        twin = by_id[doc.segment_id]
        started = time.perf_counter()
        with open_telemetry(doc.uris.zarr_uri) as reader:
            window = reader.read_window_50hz(doc.start_sec, doc.end_sec)
            cold_ms.append(1000 * (time.perf_counter() - started))
            started = time.perf_counter()
            reader.read_window_50hz(doc.start_sec, doc.end_sec)
            warm_ms.append(1000 * (time.perf_counter() - started))
        with open_telemetry(twin.uris.zarr_uri) as reader:
            expected = reader.read_window_50hz(doc.start_sec, doc.end_sec)
        assert window.n_steps > 0
        np.testing.assert_array_equal(
            window.arrays["canonical_50hz"], expected.arrays["canonical_50hz"]
        )
    doc = rendered[0]
    twin = by_id[doc.segment_id]
    assert doc.uris.video_wrist_uri and doc.uris.video_depth_uri
    assert twin.uris.video_wrist_uri and twin.uris.video_depth_uri
    with open_telemetry(doc.uris.zarr_uri) as reader:
        stamps = reader.read_frame_timestamps("wrist_cam")
    got = read_video_window(doc.uris.video_wrist_uri, stamps, doc.start_sec, doc.end_sec)
    want = read_video_window(twin.uris.video_wrist_uri, stamps, doc.start_sec, doc.end_sec)
    assert got.frames.shape[0] > 0
    np.testing.assert_array_equal(got.frames, want.frames)
    np.testing.assert_array_equal(
        read_depth_mm(doc.uris.video_depth_uri, 0, 5),
        read_depth_mm(twin.uris.video_depth_uri, 0, 5),
    )
    seg_uri = remote_lake.video(doc.episode_id, "wrist_cam", "seg")
    seg_twin = local_lake.video(doc.episode_id, "wrist_cam", "seg")
    np.testing.assert_array_equal(read_seg_ids(seg_uri), read_seg_ids(seg_twin))

    # -- byte accounting: Pass 2 is equal; Pass 1 reports 0 on a remote lake (ADR-0015 limitation)
    for name in ("mp4_bytes", "depth_bytes", "seg_bytes", "frames"):
        assert getattr(remote_run.pass2, name) == getattr(local_run.pass2, name) > 0, name
    assert local_run.pass1.bytes_written > 0 and remote_run.pass1.bytes_written == 0

    # -- a second invocation does no work and writes no object
    before = s3_bucket.objects()
    again = _pipeline()
    assert again.pass1.episodes_run == again.pass1.episodes_recovered == 0
    assert again.pass1.episodes_done == 20
    assert again.pass2.rendered == () and again.pass2.n_shards == 0
    assert again.annotate.annotated == 0 and again.annotate.recovered == remote_run.index.indexed
    assert again.index.indexed == 0 and again.index.segments_fed == 0
    assert again.index.skipped_done == remote_run.index.indexed
    assert s3_bucket.objects() == before
    assert _files_below(remote.lake_dir) == []

    # -- operations without remote support refuse it and leave the local lake alone
    with pytest.raises(CorpusError, match="ADR-0015"):
        build_corpus(RUN)
    assert _files_below(remote.lake_dir) == []

    # -- no endpoint is persisted locally, and the guard saw the spawned workers
    for path in (remote.data_dir).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert s3_bucket.endpoint.encode() not in data, path.name
            assert s3_bucket.endpoint.split("//", 1)[1].encode() not in data, path.name
    assert s3_bucket.guard.violations() == []
    assert len(s3_bucket.guard.guarded_pids() - {str(os.getpid())}) >= 2

    print(
        "\n[s3-e2e] "
        + json.dumps(
            {
                "local_sec": local_run.seconds,
                "s3_sec": remote_run.seconds,
                "s3_resume_sec": again.seconds,
                "episodes": len(local_rows),
                "documents": len(remote_docs),
                "episode_objects": n_objects,
                "episode_bytes": n_bytes,
                "arrays_compared": n_arrays,
                "guarded_processes": len(s3_bucket.guard.guarded_pids()),
                "window50hz_open_plus_read_ms_median": round(float(np.median(cold_ms)), 1),
                "window50hz_warm_ms_median": round(float(np.median(warm_ms)), 1),
            }
        )
    )
