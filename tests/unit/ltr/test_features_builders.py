"""Shared builders for the `ltr/features.py` tests (no tests live here)."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robosearch.schemas import (
    C_CANON,
    CandidatePayload,
    EventQuery,
    ParsedSearchPlan,
    PhysicsEventType,
    QueryVectorKey,
    SegmentDocument,
    TsMatch,
)
from robosearch.search.ranker import QueryContext

from ..schemas._examples import segment_data

K = QueryVectorKey
FORCE = "total_normal_force_n"


def make_segment(
    segment_id: str = "SEG-0",
    *,
    text_emb: Sequence[float] | None = None,
    wrist: Sequence[float] | None = None,
    third: Sequence[float] | None = None,
    motion: Sequence[float] | None = None,
    robot: Sequence[float] | None = None,
    events: str | None = None,
    params: Mapping[str, Any] | None = None,
    stats: Mapping[str, float] | None = None,
) -> SegmentDocument:
    """The shared example segment with selected overrides (video/robot absent unless given)."""
    data: dict[str, Any] = copy.deepcopy(segment_data())
    data["segment_id"] = segment_id
    vec = data["vectors"]
    if text_emb is not None:
        vec["text_emb"] = list(text_emb)
    if motion is not None:
        vec["motion_sensor_emb_canonical"] = list(motion)
    if wrist is not None:
        vec["video_emb_wrist"] = list(wrist)
        data["uris"]["video_wrist_uri"] = "file:///data/lake/video/wrist.mp4"
    if third is not None:
        vec["video_emb_third_person"] = list(third)
        data["uris"]["video_third_person_uri"] = "file:///data/lake/video/third.mp4"
    if robot is not None:
        vec["motion_sensor_emb_robot"] = list(robot)
    if events is not None:
        data["event_sequence_tokens"] = events
    if params:
        data["params"].update(params)
    if stats:
        data["sensor_stats"].update(stats)
    return SegmentDocument.model_validate(data)


def make_candidate(
    segment: SegmentDocument,
    *,
    components: Mapping[str, Mapping[str, float]] | None = None,
    ranks: Mapping[str, int] | None = None,
    rrf: float = 0.0,
    ts: TsMatch | None = None,
) -> CandidatePayload:
    """A payload whose legs are ``components`` keys plus ``ranks`` (ranks default to 1)."""
    legs = dict(ranks or {})
    for leg in components or {}:
        legs.setdefault(leg, 1)
    return CandidatePayload(
        segment=segment,
        channel_scores={leg: 1.0 for leg in legs},
        channel_ranks=legs,
        channel_components={k: dict(v) for k, v in (components or {}).items()},
        rrf_score=rrf,
        ts_match=ts,
    )


def make_ctx(
    vectors: Mapping[QueryVectorKey, Sequence[float] | NDArray[np.floating]] | None = None,
    *,
    event_query: EventQuery | None = None,
    waveform_rows: int | None = None,
    targets: Mapping[str, float | str] | None = None,
) -> QueryContext:
    wave = None
    if waveform_rows is not None:
        wave = np.ones((waveform_rows, C_CANON), dtype=np.float32).tolist()
    plan = ParsedSearchPlan(event_query=event_query, ts_query_waveform=wave)
    return QueryContext(
        query_id="Q-1",
        plan=plan,
        query_vectors={k: np.asarray(v, dtype=np.float32) for k, v in (vectors or {}).items()},
        param_targets=dict(targets or {}),
    )


def event_query(*tokens: str, max_gap: int = 2, ordered: bool = True) -> EventQuery:
    return EventQuery(
        tokens=tuple(PhysicsEventType(t) for t in tokens), max_gap=max_gap, ordered=ordered
    )


def ts_match(
    distance: float = 1.0,
    start: float = 1.0,
    end: float = 2.0,
    force_distance: float | None = None,
    force_xcorr: float | None = None,
) -> TsMatch:
    cd = {} if force_distance is None else {FORCE: force_distance}
    xc = {} if force_xcorr is None else {FORCE: force_xcorr}
    return TsMatch(
        distance=distance,
        match_start_sec=start,
        match_end_sec=end,
        channel_distances=cd,
        xcorr_peak=xc,
    )
