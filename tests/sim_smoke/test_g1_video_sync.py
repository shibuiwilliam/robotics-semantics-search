"""G1 bullet 4: video-physics sync SLA and the video/depth/segmentation artifacts.

CLAUDE.md 1.3: "every `frame_timestamps_sec[k]` is exactly a value of the stored `time` array,
and `abs(frame_timestamps_sec[k] - k/fps) <= timestep/2` (= 1 ms at 500 Hz). Test with `np.isin`
+ this bound, not with a bare `<= 1e-3` float compare." CLAUDE.md 4.1: RGB 30 fps H.264
(`libx264 -pix_fmt yuv420p -g 15 -keyint_min 15`), depth = 16-bit mm Zarr, default 320x240.
"""

from __future__ import annotations

import numpy as np
import pytest

from robosearch.sim.mjcf_builder import load_model
from robosearch.storage.video_io import read_depth_mm, read_seg_ids, read_video_window
from robosearch.storage.zarr_store import open_telemetry
from tests.sim_smoke._g1_corpus import (
    CAMERAS,
    FPS,
    GOP_FRAMES,
    RENDER_HEIGHT,
    RENDER_WIDTH,
    Corpus,
    local_path,
    probe_video,
)
from tests.sim_smoke._g1_corpus import g1_corpus as g1_corpus

pytestmark = pytest.mark.sim


def _rendered_ids(corpus: Corpus) -> tuple[str, ...]:
    ids = corpus.rendered_ids
    assert len(ids) >= 4, (
        f"expected >= 4 rendered episodes, got {len(ids)}; Pass 2 failures: {corpus.pass2.failed}"
    )
    return ids


def test_frame_timestamps_are_stored_time_values_within_half_a_step(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    worst = 0.0
    for eid in _rendered_ids(g1_corpus):
        model = load_model(local_path(g1_corpus.paths.mjcf(eid)).read_text(encoding="utf-8"))
        timestep = float(model.opt.timestep)
        assert abs(timestep - 0.002) < 1e-12
        with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
            time = reader.read_array("time")
            assert set(reader.camera_names()) == set(CAMERAS), reader.camera_names()
            for cam in CAMERAS:
                ts = reader.read_frame_timestamps(cam)
                tag = f"{eid}/{cam}"
                if ts.dtype != np.float64 or ts.ndim != 1 or len(ts) == 0:
                    problems.append(f"{tag}: timestamps dtype/shape {ts.dtype} {ts.shape}")
                    continue
                if not np.isin(ts, time).all():
                    n_bad = int((~np.isin(ts, time)).sum())
                    problems.append(f"{tag}: {n_bad} timestamps are not values of `time`")
                if not (np.diff(ts) > 0.0).all():
                    problems.append(f"{tag}: timestamps not strictly increasing")
                k = np.arange(len(ts), dtype=np.float64)
                dev = np.abs(ts - k / FPS)
                worst = max(worst, float(dev.max()))
                bad = np.flatnonzero(dev > timestep / 2.0)
                if bad.size:
                    problems.append(
                        f"{tag}: {bad.size} frames deviate more than timestep/2="
                        f"{timestep / 2.0} s from k/fps; first k={int(bad[0])} "
                        f"dev={float(dev[bad[0]])}"
                    )
                # coverage: frames span the whole episode (last frame within one frame period)
                if not (time[-1] - 1.0 / FPS - timestep <= ts[-1] <= time[-1]):
                    problems.append(f"{tag}: last frame at {ts[-1]} s, episode ends {time[-1]} s")
    assert not problems, f"max deviation {worst}\n" + "\n".join(problems)


def test_both_cameras_have_equal_frame_counts_and_timestamps(g1_corpus: Corpus) -> None:
    for eid in _rendered_ids(g1_corpus):
        with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
            a = reader.read_frame_timestamps(CAMERAS[0])
            b = reader.read_frame_timestamps(CAMERAS[1])
        assert a.shape == b.shape, f"{eid}: {a.shape} vs {b.shape}"
        assert np.array_equal(a, b), f"{eid}: cameras were sampled at different times"


def test_video_is_h264_yuv420p_with_a_keyframe_every_15_frames(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    for eid in _rendered_ids(g1_corpus):
        with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
            n_frames = {cam: len(reader.read_frame_timestamps(cam)) for cam in CAMERAS}
        for cam in CAMERAS:
            tag = f"{eid}/{cam}"
            mp4 = local_path(g1_corpus.paths.video(eid, cam, "rgb"))
            if not mp4.is_file():
                problems.append(f"{tag}: {mp4.name} missing")
                continue
            p = probe_video(mp4)
            if p.codec_name != "h264":
                problems.append(f"{tag}: codec {p.codec_name}")
            if p.pix_fmt != "yuv420p":
                problems.append(f"{tag}: pix_fmt {p.pix_fmt}")
            if (p.width, p.height) != (RENDER_WIDTH, RENDER_HEIGHT):
                problems.append(f"{tag}: size {p.width}x{p.height}")
            if p.avg_frame_rate not in ("30/1", "30"):
                problems.append(f"{tag}: avg_frame_rate {p.avg_frame_rate}")
            if p.n_packets != n_frames[cam]:
                problems.append(f"{tag}: {p.n_packets} video frames vs {n_frames[cam]} timestamps")
            expected_keys = tuple(range(0, p.n_packets, GOP_FRAMES))
            if p.keyframe_indices != expected_keys:
                problems.append(
                    f"{tag}: keyframes at {p.keyframe_indices[:8]}..., "
                    f"expected every {GOP_FRAMES} frames {expected_keys[:8]}..."
                )
    assert not problems, "\n".join(problems)


def test_video_decodes_to_non_trivial_frames(g1_corpus: Corpus) -> None:
    for eid in _rendered_ids(g1_corpus):
        with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
            for cam in CAMERAS:
                ts = reader.read_frame_timestamps(cam)
                t0, t1 = float(ts[0]), float(ts[min(9, len(ts) - 1)])
                frames = read_video_window(
                    g1_corpus.paths.video(eid, cam, "rgb"), ts, t0, t1, fps=FPS
                )
                n_expected = int(np.count_nonzero((ts >= t0) & (ts <= t1)))
                arr = np.asarray(frames.frames)
                assert arr.shape == (n_expected, RENDER_HEIGHT, RENDER_WIDTH, 3), (
                    f"{eid}/{cam}: {arr.shape}"
                )
                assert float(arr.std()) > 1.0, f"{eid}/{cam}: decoded frames are blank"


def test_depth_and_segmentation_arrays(g1_corpus: Corpus) -> None:
    problems: list[str] = []
    for eid in _rendered_ids(g1_corpus):
        with open_telemetry(g1_corpus.paths.telemetry_zarr(eid)) as reader:
            n_frames = {cam: len(reader.read_frame_timestamps(cam)) for cam in CAMERAS}
        for cam in CAMERAS:
            tag = f"{eid}/{cam}"
            depth = read_depth_mm(g1_corpus.paths.video(eid, cam, "depth"))
            seg = read_seg_ids(g1_corpus.paths.video(eid, cam, "seg"))
            shape = (n_frames[cam], RENDER_HEIGHT, RENDER_WIDTH)
            if depth.shape != shape:
                problems.append(f"{tag}: depth shape {depth.shape}, expected {shape}")
            if depth.dtype != np.uint16:
                problems.append(f"{tag}: depth dtype {depth.dtype}")
            if seg.shape != shape:
                problems.append(f"{tag}: seg shape {seg.shape}, expected {shape}")
            if seg.dtype != np.int32:
                problems.append(f"{tag}: seg dtype {seg.dtype}")
            if not (depth > 0).any():
                problems.append(f"{tag}: depth is all background (0)")
            if len(np.unique(seg[len(seg) // 2])) < 2:
                problems.append(f"{tag}: segmentation of the middle frame has a single id")
    assert not problems, "\n".join(problems)
