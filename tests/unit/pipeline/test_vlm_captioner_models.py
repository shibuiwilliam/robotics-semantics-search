"""VLM captioner with the REAL pinned Qwen2-VL-2B-4bit over real rendered ``bench-small`` segments.

``@pytest.mark.models`` (skipped without the cached weights or the lake; darwin only). Heavy; run
only as

    ROBOSEARCH_WORKERS=2 uv run --no-sync python scripts/heavy_lock.py -- \
        uv run --no-sync pytest -m models -s tests/unit/pipeline/test_vlm_captioner_models.py

``-s`` prints acceptance count, rejection reasons and seconds per caption. The lake is read-only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Final

import duckdb
import numpy as np
import pytest
from numpy.typing import NDArray

from robosearch.pipeline._vlm.checker import check_caption, facts_from_segment
from robosearch.pipeline.physics_events import detect_episode_events, events_in_window
from robosearch.pipeline.segmenter import segment_episode
from robosearch.pipeline.vlm_captioner import (
    LakeKeyframeMedia,
    VlmJob,
    caption_segments_with_vlm,
    default_vlm_config,
)
from robosearch.providers.mlx_local import MlxGenerator
from robosearch.schemas.events import TimedPhysicsEvent
from robosearch.schemas.segment import SegmentDocument, SegmentType
from robosearch.schemas.uri import uri_from_local_path
from robosearch.storage.lake_paths import LakePaths
from robosearch.storage.zarr_store import open_telemetry
from tests.unit.providers.local_support import local_cfg, require_cached

QWEN_VL: Final = (
    "mlx-community/Qwen2-VL-2B-Instruct-4bit",
    "01af461cdb9574acc09084a0ef94e216e142b085",
)
LAKE: Final = Path(__file__).resolve().parents[3] / "data" / "lake"
CATALOG: Final = LAKE / "catalog" / "episodes.parquet"
RUN_ID: Final = "bench-small"
N_SEGMENTS: Final = 10
MIN_WINDOW_SEC: Final = 0.5  # shorter phases can hold no persisted frame (template fallback)

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(sys.platform != "darwin", reason="mlx_local is darwin only"),
    pytest.mark.skipif(not CATALOG.is_file(), reason="data/lake is absent (no bench-small corpus)"),
    require_cached(*QWEN_VL),
]

F64 = NDArray[np.float64]


def _entities(lake: LakePaths, episode_id: str) -> tuple[str, ...]:
    import re

    xml = (LAKE / "episodes" / episode_id / "model.xml").read_text(encoding="utf-8")
    names = re.findall(r'<body name="(object_\w+)"', xml)
    return (*names, *(("table_top",) if 'name="table_top"' in xml else ()))


def _document(
    row: dict[str, Any],
    lake: LakePaths,
    ordinal: int,
    start: float,
    end: float,
    phase: str,
    events: list[TimedPhysicsEvent],
    canon: NDArray[np.float64],
) -> SegmentDocument:
    ep = str(row["episode_id"])
    force, slip, torque = canon[:, 9], canon[:, 11], canon[:, 12]
    pos = force[force > 0]
    return SegmentDocument.model_validate(
        {
            "segment_id": f"{ep}:event_phase:{ordinal:04d}",
            "episode_id": ep,
            "segment_type": "event_phase",
            "start_sec": start,
            "end_sec": end,
            "phase_label": phase,
            "params": {
                "robot_model": row["robot_model"],
                "task_type": row["task_type"],
                "object_mass_kg": float(row["object_mass_kg"]),
                "surface_friction": float(row["surface_friction"]),
                "gravity_mps2": float(row["gravity_mps2"]),
                "ctrl_mode": row["ctrl_mode"],
                "lighting_preset": row["lighting_preset"],
                "disturbance_force_n": float(row["disturbance_force_n"]),
                "task_success": bool(row["task_success"]),
                "failure_mode": row["failure_mode"],
                "physics_stability_score": float(row["physics_stability_score"]),
            },
            "sensor_stats": {
                "peak_contact_force_n": float(force.max()),
                "mean_contact_force_n": float(pos.mean()) if pos.size else 0.0,
                "max_joint_torque_ratio": float(torque.max()),
                "peak_slip_velocity_mps": float(slip.max()),
                "ee_path_length_m": 0.0,
                "jerk_rms_mps3": float(np.sqrt(np.mean(canon[:, 15] ** 2))),
                "power_mean_w": float(canon[:, 14].mean()),
                "sensor_snr_db": 0.0,
                "anomaly_score": 0.0,
                "torque_sat_ratio": float((torque >= 1.0).mean()),
                "segment_entropy": 0.0,
            },
            "auto_caption_en": "placeholder template caption",
            "auto_caption_ja": "プレースホルダ",
            "caption_source": "template",
            "mjcf_entities": list(_entities(lake, ep)),
            "event_sequence_tokens": " ".join(e.token.value for e in events),
            "sax_tokens_force": "FLAT_0",
            "sax_tokens_slip": "FLAT_0",
            "sax_tokens_torque": "FLAT_0",
            "sax_tokens_ee_vel": "FLAT_0",
            "vectors": {"text_emb": [0.0], "motion_sensor_emb_canonical": [0.0]},
            "uris": {
                "zarr_uri": str(lake.telemetry_zarr(ep)),
                "video_third_person_uri": str(lake.video(ep, "third_person_cam")),
            },
        }
    )


def _lake_jobs() -> list[VlmJob]:
    """One real rendered ``event_phase`` segment per episode (the one with the most events)."""
    con = duckdb.connect()
    cur = con.execute(
        "select * from read_parquet(?) where run_id = ? and rendered order by episode_id",
        [str(CATALOG), RUN_ID],
    )
    cols = [d[0] for d in cur.description or []]
    rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    if len(rows) < N_SEGMENTS:
        pytest.skip(f"only {len(rows)} rendered {RUN_ID} episodes")
    lake = LakePaths(root=uri_from_local_path(LAKE))
    jobs: list[VlmJob] = []
    for row in rows:
        if len(jobs) == N_SEGMENTS:
            break
        ep = str(row["episode_id"])
        with open_telemetry(str(lake.telemetry_zarr(ep))) as reader:
            time = np.asarray(reader.time, dtype=np.float64)
            events = detect_episode_events(reader)
            canon = reader.read_array("canonical").astype(np.float64)
        specs = [
            s
            for s in segment_episode(time, events, duration_sec=float(time[-1]))
            if s.segment_type is SegmentType.event_phase
            and s.phase_label is not None
            and s.end_sec - s.start_sec >= MIN_WINDOW_SEC
        ]
        if not specs:
            continue
        best: tuple[int, int] | None = None
        inside: dict[int, list[TimedPhysicsEvent]] = {}
        for i, sp in enumerate(specs):
            end = sp.end_sec if not sp.closed_end else float(time[-1]) + 1e-9
            inside[i] = events_in_window(events, sp.start_sec, end)
            if best is None or len(inside[i]) > best[0]:
                best = (len(inside[i]), i)
        assert best is not None
        sp = specs[best[1]]
        assert sp.phase_label is not None
        doc = _document(
            row, lake, sp.ordinal, sp.start_sec, sp.end_sec, sp.phase_label.value,
            inside[best[1]], canon[sp.index_slice],
        )  # fmt: skip
        jobs.append(VlmJob(doc, inside[best[1]], rendered=True))
    if len(jobs) < N_SEGMENTS:
        pytest.skip(f"only {len(jobs)} rendered segments of at least {MIN_WINDOW_SEC} s")
    return jobs


def test_qwen2_vl_on_ten_real_rendered_segments() -> None:
    jobs = _lake_jobs()
    lake = LakePaths(root=uri_from_local_path(LAKE))
    cfg = default_vlm_config().model_copy(update={"enabled": True})
    media = LakeKeyframeMedia(lake, fps=cfg.fps)
    provider_cfg = local_cfg(
        "mlx_local", QWEN_VL[0], revision=QWEN_VL[1], extra={"max_new_tokens": cfg.max_new_tokens}
    )
    with MlxGenerator(provider_cfg, task="captioner") as captioner:
        first = caption_segments_with_vlm(jobs, captioner, media, config=cfg)
        second = caption_segments_with_vlm(jobs, captioner, media, config=cfg)

    c = first.counters
    print(f"\n[vlm] counters: {c.to_dict()}")
    for job, res in zip(jobs, first.results, strict=True):
        events = job.segment.event_sequence_tokens or "none"
        print(
            f"[vlm] {job.segment.segment_id[-22:]} {res.status:8s} {list(res.reasons)} "
            f"{res.seconds:.3f}s soft={list(res.soft_flags)} events=[{events}] | {res.vlm_text}"
        )
    per_caption = c.caption_seconds / max(c.called, 1)
    warm = sorted(r.seconds for r in first.results[1:] if r.called)
    print(
        f"[vlm] first call (load + warm-up) {first.results[0].seconds:.2f} s; median of the rest "
        f"{warm[len(warm) // 2]:.3f} s, max {warm[-1]:.3f} s"
    )
    print(
        f"[vlm] accepted {c.accepted}/{c.called}, rejected {c.rejected} {c.rejected_by_rule}, "
        f"errors {c.errors} {c.errors_by_reason}; {per_caption:.3f} s/caption "
        f"({c.caption_seconds:.2f} s total, wall {c.wall_seconds:.2f} s incl. decode)"
    )

    assert c.segments == N_SEGMENTS and c.eligible == N_SEGMENTS and c.skipped == {}
    assert c.called == N_SEGMENTS and c.errors == 0, c.errors_by_reason
    assert c.accepted + c.rejected == c.called
    assert per_caption < cfg.timeout_sec
    # deterministic: greedy decoding gives the same text, status and caption on a second run
    assert [r.to_record() | {"seconds": 0} for r in first.results] == [
        r.to_record() | {"seconds": 0} for r in second.results
    ]
    # every accepted caption passes the check again and starts with the template caption
    for job, res in zip(jobs, first.results, strict=True):
        assert res.vlm_text is not None
        again = check_caption(
            res.vlm_text,
            facts_from_segment(job.segment, res.keyframe_times_sec, config=cfg.check),
            config=cfg.check,
        )
        assert again.accepted is (res.status == "accepted")
        if res.status == "accepted":
            assert res.caption_en.endswith(res.vlm_text) and len(res.caption_en) > len(res.vlm_text)
