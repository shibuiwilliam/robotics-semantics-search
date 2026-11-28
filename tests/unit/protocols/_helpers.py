"""Shared builders for the protocol tests."""

from __future__ import annotations

import copy
from typing import Any

from robosearch.schemas import CandidatePayload, SegmentDocument, TsMatch

from ..schemas._examples import segment_data


def make_segment(
    segment_id: str | None = None,
    *,
    video_wrist: bool = False,
    video_third: bool = False,
    robot_emb: bool = False,
) -> SegmentDocument:
    data: dict[str, Any] = copy.deepcopy(segment_data())
    if segment_id is not None:
        data["segment_id"] = segment_id
    if video_wrist:
        data["vectors"]["video_emb_wrist"] = [0.1, 0.2]
        data["uris"]["video_wrist_uri"] = "file:///data/lake/video/wrist.mp4"
    if video_third:
        data["vectors"]["video_emb_third_person"] = [0.3, 0.4]
        data["uris"]["video_third_person_uri"] = "file:///data/lake/video/third.mp4"
    if robot_emb:
        data["vectors"]["motion_sensor_emb_robot"] = [0.5, 0.6]
    return SegmentDocument.model_validate(data)


def make_candidate(
    segment_id: str,
    rrf_score: float = 0.0,
    *,
    channels: dict[str, tuple[float, int]] | None = None,
    ts_match: TsMatch | None = None,
    video_wrist: bool = False,
    video_third: bool = False,
    robot_emb: bool = False,
) -> CandidatePayload:
    chans = channels or {}
    return CandidatePayload(
        segment=make_segment(
            segment_id, video_wrist=video_wrist, video_third=video_third, robot_emb=robot_emb
        ),
        channel_scores={c: s for c, (s, _) in chans.items()},
        channel_ranks={c: r for c, (_, r) in chans.items()},
        rrf_score=rrf_score,
        ts_match=ts_match,
    )
