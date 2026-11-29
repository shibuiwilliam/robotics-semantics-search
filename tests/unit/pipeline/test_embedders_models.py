"""Embedding stage with the REAL pinned models over real ``bench-small`` lake segments.

``@pytest.mark.models`` (skipped without the cached weights or the lake). Heavy; run only as

    ROBOSEARCH_WORKERS=2 uv run --no-sync python scripts/heavy_lock.py -- \
        uv run --no-sync pytest -m models -s tests/unit/pipeline/test_embedders_models.py

One model is resident at a time (each phase closes its provider, CLAUDE.md 10.6). The TS encoder is
the mock (the real ``robosearch-ts-cnn`` arrives with P2-08), so ``motion`` is 256-d mock vectors.
``-s`` prints the measured dims and throughput.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import duckdb
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._embed.config import MotionConfig, TextConfig, VideoConfig
from robosearch.pipeline._embed.sources import LakeCanonicalSource, LakeMediaSource
from robosearch.pipeline.captioner_template import CaptionFacts, caption_segment
from robosearch.pipeline.embedders import (
    MotionEmbedStage,
    SegmentInput,
    TextEmbedStage,
    VideoEmbedStage,
    check_dims,
    vector_specs_from_providers,
)
from robosearch.pipeline.segmenter import segment_episode
from robosearch.providers.base import ImageTextEmbedder, ProviderInfo, TextEmbedder
from robosearch.providers.factory import build_provider
from robosearch.providers.mock import MockTSEmbedder
from robosearch.schemas.index import IndexManifest
from robosearch.schemas.segment import PhaseLabel, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.settings import DeviceChoice
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import open_telemetry
from tests.unit.providers.local_support import local_cfg, require_cached

E5_BASE = ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a")
SIGLIP2 = ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")

LAKE = Path(__file__).resolve().parents[3] / "data" / "lake"
CATALOG = LAKE / "catalog" / "episodes.parquet"
RUN_ID = "bench-small"
FP16_TOL = 2e-3  # padding/batch composition changes accelerator numerics slightly

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not CATALOG.is_file(), reason="data/lake is absent (no bench-small corpus)"),
    require_cached(*E5_BASE),
    require_cached(*SIGLIP2),
]


def _lake_segments() -> tuple[list[SegmentInput], list[SegmentInput]]:
    """``(20 segments: one per rendered episode, all sliding_2s segments of those episodes)``."""
    rows = (
        duckdb.connect()
        .execute(
            "select episode_id, robot_model, task_type from read_parquet(?) "
            "where run_id = ? and rendered order by episode_id",
            [str(CATALOG), RUN_ID],
        )
        .fetchall()
    )
    if len(rows) < 20:
        pytest.skip(f"only {len(rows)} rendered {RUN_ID} episodes")
    lake = LakePaths(root=uri_from_local_path(LAKE))
    twenty: list[SegmentInput] = []
    everything: list[SegmentInput] = []
    for episode_id, robot, task in rows[:20]:
        with open_telemetry(str(lake.telemetry_zarr(str(episode_id)))) as reader:
            time_axis = np.array(reader.time)
        specs = [s for s in segment_episode(time_axis) if s.segment_type is SegmentType.sliding_2s]
        batch: list[SegmentInput] = []
        for s in specs:
            facts = CaptionFacts(
                robot_model=str(robot), task_type=str(task), phase_label=PhaseLabel.APPROACH
            )
            batch.append(
                SegmentInput(
                    segment_id=f"{episode_id}:{s.ordinal}",
                    episode_id=str(episode_id),
                    start_sec=s.start_sec,
                    end_sec=s.end_sec,
                    robot_model=str(robot),
                    task_type=str(task),
                    auto_caption_en=caption_segment(facts, language="en") + f" Window {s.ordinal}.",
                )
            )
        twenty.append(batch[min(2, len(batch) - 1)])
        everything.extend(batch)
    return twenty, everything


def _max_abs_diff(
    a: list[NDArray[np.float16] | None], b: list[NDArray[np.float16] | None]
) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        assert x is not None and y is not None
        worst = max(worst, float(np.abs(x.astype(np.float32) - y.astype(np.float32)).max()))
    return worst


def test_real_models_over_20_lake_segments() -> None:
    twenty, everything = _lake_segments()
    lake = LakePaths(root=uri_from_local_path(LAKE))
    infos: dict[str, ProviderInfo] = {}

    # ---- text: multilingual-e5-base (768 d)
    text_cfg = local_cfg(
        "hf_local",
        E5_BASE[0],
        revision=E5_BASE[1],
        dims=768,
        extra={"query_prefix": "query: ", "document_prefix": "passage: ", "batch_size": 32},
    )
    provider = build_provider("text_embed", text_cfg, device=DeviceChoice.AUTO)
    assert isinstance(provider, TextEmbedder)
    try:
        infos["text_emb"] = provider.info
        results: dict[int, list[NDArray[np.float16] | None]] = {}
        for batch in (1, 32):
            stage = TextEmbedStage(provider, TextConfig(batch_size=batch))
            results[batch] = [r.vector for r in stage.embed(twenty)["text_emb"]]
        for vec in results[32]:
            assert vec is not None and vec.shape == (768,) and vec.dtype == np.float16
            assert np.isfinite(vec).all()
            assert abs(float(np.linalg.norm(vec.astype(np.float64))) - 1.0) < 2e-3
        text_diff = _max_abs_diff(results[1], results[32])
        assert text_diff < FP16_TOL
        stage = TextEmbedStage(provider, TextConfig(batch_size=32))
        stage.embed(everything[:32])  # warm-up
        t0 = time.perf_counter()
        stage.embed(everything)
        text_sec = time.perf_counter() - t0
        n_unique = len({stage.compose(s) for s in everything})
        print(
            f"\n[text] dims=768 n20 finite+fp16 ok; batch1-vs-32 max|diff|={text_diff:.2e}; "
            f"{len(everything)} segments ({n_unique} unique texts) in {text_sec:.2f}s = "
            f"{n_unique / text_sec:.0f} unique texts/s"
        )
    finally:
        provider.close()

    # ---- video: siglip2-base (768 d), both cameras, centre and mean4
    video_cfg = local_cfg(
        "hf_local", SIGLIP2[0], revision=SIGLIP2[1], dims=768, extra={"batch_size": 16}
    )
    provider = build_provider("video_embed", video_cfg, device=DeviceChoice.AUTO)
    assert isinstance(provider, ImageTextEmbedder)
    try:
        infos["video_emb_wrist"] = provider.info
        infos["video_emb_third_person"] = provider.info
        media = LakeMediaSource(lake)
        out: dict[str, dict[str, list[NDArray[np.float16] | None]]] = {}
        runs: tuple[tuple[Literal["centre", "mean4"], int], ...] = (
            ("centre", 1),
            ("centre", 16),
            ("mean4", 16),
        )
        for pooling, batch in runs:
            stage = VideoEmbedStage(
                provider,
                media,
                VideoConfig(pooling=pooling, batch_size=batch),
            )
            t0 = time.perf_counter()
            res = stage.embed(twenty)
            sec = time.perf_counter() - t0
            out[f"{pooling}{batch}"] = {f: [r.vector for r in rs] for f, rs in res.items()}
            reasons = [r.code for rs in res.values() for x in rs for r in x.reasons]
            n_vec = sum(v is not None for vs in out[f"{pooling}{batch}"].values() for v in vs)
            print(
                f"[video] {pooling} batch={batch}: {n_vec}/40 vectors, "
                f"reasons={sorted(set(reasons))}, {sec:.2f}s"
            )
            assert n_vec == 40, reasons  # every one of the 20 segments is rendered, both cameras
            for vs in out[f"{pooling}{batch}"].values():
                for vec in vs:
                    assert vec is not None and vec.shape == (768,) and vec.dtype == np.float16
                    assert np.isfinite(vec).all()
                    assert abs(float(np.linalg.norm(vec.astype(np.float64))) - 1.0) < 2e-3
        for fld in ("video_emb_wrist", "video_emb_third_person"):
            diff = _max_abs_diff(out["centre1"][fld], out["centre16"][fld])
            print(f"[video] {fld} centre batch1-vs-16 max|diff|={diff:.2e}")
            assert diff < FP16_TOL
            pool_vs_centre = float(
                np.mean(
                    [
                        float(a.astype(np.float32) @ b.astype(np.float32))
                        for a, b in zip(out["centre16"][fld], out["mean416"][fld], strict=True)
                        if a is not None and b is not None
                    ]
                )
            )
            print(f"[video] {fld} mean cosine(centre, mean4)={pool_vs_centre:.3f}")
            assert pool_vs_centre < 0.9999  # the pooling actually changes the vector
        stage = VideoEmbedStage(provider, media, VideoConfig())
        t0 = time.perf_counter()
        stage.embed(everything[:200])
        sec = time.perf_counter() - t0
        print(f"[video] centre, 200 segments x 2 cameras in {sec:.2f}s (decode + embed)")
    finally:
        provider.close()

    # ---- motion: mock 256-d TS encoder (the real one arrives with P2-08)
    ts_provider = MockTSEmbedder(256)
    infos["motion_sensor_emb_canonical"] = ts_provider.info
    with LakeCanonicalSource(lake) as canonical:
        motion = MotionEmbedStage(ts_provider, canonical, MotionConfig())
        res = motion.embed(twenty)["motion_sensor_emb_canonical"]
        assert all(r.vector is not None and r.vector.shape == (256,) for r in res)
        assert all(not r.reasons for r in res)

    manifest = IndexManifest.model_validate(
        {
            "schema_version": 1,
            "feature_spec_hash": "0" * 64,
            "vector_fields": [s.model_dump() for s in vector_specs_from_providers(infos)],
            "created_at": "2026-11-28T00:00:00+00:00",
            "corpus_name": RUN_ID,
        }
    )
    check_dims(infos, manifest)
    assert {v.field: v.dims for v in manifest.vector_fields} == {
        "text_emb": 768,
        "video_emb_wrist": 768,
        "video_emb_third_person": 768,
        "motion_sensor_emb_canonical": 256,
    }
