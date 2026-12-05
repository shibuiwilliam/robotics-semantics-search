"""Builders for candidate-related tests (adapted from the former protocol test helpers)."""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel

from robosearch.schemas import CandidatePayload, SegmentDocument, TsMatch

from ._examples import segment_data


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


def all_model_instances() -> dict[type[BaseModel], BaseModel]:
    """One valid instance of EVERY exported pydantic model (keyed by class)."""
    from datetime import UTC, datetime

    from robosearch.schemas import (
        AssignmentArm,
        AssignmentRecord,
        CandidateInputs,
        DomainRandParams,
        EntryPoint,
        EpisodeRecord,
        EventQuery,
        FeatureLog,
        FeedbackAction,
        FeedbackEvent,
        FeedbackOutcome,
        FeedbackStatus,
        FeedbackSubmission,
        FeedReport,
        ImpressionItem,
        ImpressionRecord,
        IndexManifest,
        LogPosition,
        LTRFeatureVector,
        OutcomeRelation,
        ParsedSearchPlan,
        PhysicsBackend,
        PhysicsEventType,
        PhysicsProvenance,
        QueryLogRecord,
        QueryVectorKey,
        RangeFilter,
        RankingProfile,
        RecallChannel,
        RecallRequest,
        ResultShaping,
        ScoredId,
        SearchHit,
        SearchRequest,
        SearchResult,
        SegmentParams,
        SegmentVectors,
        SensorStats,
        SimConfig,
        SoftBoost,
        StorageURIs,
        TimedPhysicsEvent,
        TimeInterval,
        UseCaseExample,
        UseCasePreset,
        VariationAxis,
        VariationRequest,
        VectorFieldManifest,
        VectorQuery,
        assignment_bucket,
        feature_names,
        feature_spec_hash,
        query_hash_of,
    )
    from robosearch.schemas.ltr import FEATURE_SPEC

    from ._examples import EPISODE_ID, episode_data, segment_data, sim_config_data

    when = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
    seg = segment_data()
    ts = TsMatch(
        distance=0.2,
        match_start_sec=1.0,
        match_end_sec=2.0,
        channel_distances={"total_normal_force_n": 0.1},
        xcorr_peak={"total_normal_force_n": 0.9},
    )
    candidate = make_candidate(
        "seg-9",
        0.031,
        channels={"bm25f": (2.5, 1), "ann_text:text_to_text_emb": (0.8, 4)},
        ts_match=ts,
        video_wrist=True,
        robot_emb=True,
    )
    inputs = candidate.inputs()
    inputs = CandidateInputs.model_validate(
        inputs.model_dump() | {"channel_components": {"bm25f": {"task": 1.0}}}
    )
    wave = [[0.1 * (r + c) for c in range(16)] for r in range(3)]
    plan = ParsedSearchPlan(
        hard_filters=(RangeFilter(field="params.object_mass_kg", gte=0.1, lte=1.0),),
        soft_boosts=(SoftBoost(filter=RangeFilter(field="params.task_success", eq=True)),),
        lexical_query="franka slip",
        event_query=EventQuery(tokens=(PhysicsEventType.FORCE_SPIKE_Z,)),
        vector_queries=(
            VectorQuery(key=QueryVectorKey.text_to_text_emb, embed_text="franka slip"),
            VectorQuery(key=QueryVectorKey.motion_to_canonical, vector=[0.1, 0.2]),
        ),
        ts_query_waveform=wave,
        ranking_profile=RankingProfile.sim_config_match,
    )
    features: dict[str, float] = {
        n: (1.0 if n.startswith("has_") or n.endswith(("_exact", "_flag")) else 0.5)
        for n in feature_names()
    }
    features |= {"channel_hit_count": 2.0, "rrf_rank_score": 0.031}
    event_id = "0123456789abcdef0123456789abcdef"
    shown = ImpressionItem(segment_id="seg-1", episode_id=EPISODE_ID, rank=1)
    bucket = assignment_bucket("0123456789ab", "q-1")
    example_query = UseCaseExample(en="UR5e stacking boxes", ja="UR5eで箱を積む")
    instances: list[BaseModel] = [
        FeedbackSubmission(
            event_id=event_id,
            query_id="q-1",
            segment_id="seg-1",
            action=FeedbackAction.play,
            watched_sec=2.5,
            client_timestamp=when,
        ),
        FeedbackEvent(
            event_id=event_id,
            query_id="q-1",
            segment_id="seg-1",
            action=FeedbackAction.export,
            received_at=when,
        ),
        FeedbackOutcome(event_id=event_id, status=FeedbackStatus.accepted),
        shown,
        ImpressionRecord(
            query_id="q-1",
            timestamp=when,
            entry_point=EntryPoint.search,
            ranking_profile=RankingProfile.scene_discovery,
            model_version=None,
            corpus_name="bench",
            items=(shown,),
        ),
        AssignmentRecord(
            query_id="q-1",
            timestamp=when,
            ranking_profile=RankingProfile.scene_discovery,
            experiment_id="0123456789ab",
            treatment_share_bp=5000,
            bucket=bucket,
            arm=AssignmentArm.treatment if bucket < 5000 else AssignmentArm.control,
            control_model_version=None,
            treatment_model_version="model-t",
        ),
        EpisodeRecord.model_validate(episode_data()),
        SimConfig.model_validate(sim_config_data()),
        DomainRandParams.model_validate(sim_config_data()["params"]),
        make_segment("seg-1", video_wrist=True, video_third=True, robot_emb=True),
        SegmentParams.model_validate(seg["params"]),
        SensorStats.model_validate(seg["sensor_stats"]),
        StorageURIs.model_validate(seg["uris"]),
        SegmentVectors.model_validate(seg["vectors"]),
        TimedPhysicsEvent(t_sec=1.0, token=PhysicsEventType.OBJECT_DROP, magnitude=2.0),
        RangeFilter.model_validate({"field": "params.ctrl_mode", "in": ["torque", "position"]}),
        SoftBoost(filter=RangeFilter(field="params.task_success", eq=True), weight=2.0),
        EventQuery(tokens=(PhysicsEventType.CONTACT_START, PhysicsEventType.GRASP_ACQUIRED)),
        VectorQuery(key=QueryVectorKey.motion_to_robot, vector=[0.5]),
        SearchRequest(
            text="franka slip", filters=(RangeFilter(field="params.task_success", eq=True),)
        ),
        plan,
        TimeInterval(start_sec=0.0, end_sec=1.0),
        SearchHit(
            segment_id="seg-1",
            episode_id=EPISODE_ID,
            start_sec=1.0,
            end_sec=3.0,
            score=0.5,
            rank=1,
            channel_ranks={"bm25f": 1},
            matched_interval=TimeInterval(start_sec=1.0, end_sec=2.0),
            explain={"a": [1, 2.5, {"b": None}]},
        ),
        SearchResult(query_id="q", ranking_profile=RankingProfile.scene_discovery, plan=plan),
        FEATURE_SPEC[0],
        LTRFeatureVector.model_validate(
            {
                "profile": "scene_discovery",
                "query_id": "q",
                "candidate_id": "c",
                "features": features,
            }
        ),
        FeatureLog.model_validate(
            {
                "query_id": "q-1",
                "ranking_profile": "scene_discovery",
                "candidate_id": "seg-9",
                "features": features,
                "rank_pre_postprocess": 3,
                "rank_displayed": 2,
                "candidate": inputs,
                "timestamp": when,
            }
        ),
        QueryLogRecord(
            query_id="q-1",
            timestamp=when,
            ranking_profile=RankingProfile.sim_config_match,
            plan=plan,
            vector_keys=(QueryVectorKey.text_to_text_emb,),
            query_vectors_ref="file:///data/logs/q-1.npz",
            param_targets={"object_mass_kg": 0.35, "ctrl_mode": "torque"},
            query_text="franka slip",
            query_hash=query_hash_of("franka slip"),
            manifest_feature_spec_hash=feature_spec_hash(),
        ),
        VectorFieldManifest(field="text_emb", provider="mock", model="fake", revision="r1", dims=4),
        IndexManifest(
            schema_version=1,
            feature_spec_hash=feature_spec_hash(),
            vector_fields=(
                VectorFieldManifest(
                    field="text_emb", provider="mock", model="fake", revision="r1", dims=4
                ),
            ),
            created_at=when,
            corpus_name="bench",
        ),
        ScoredId(segment_id="seg-1", score=1.0, components={"task": 0.5}),
        ts,
        candidate,
        inputs,
        FeedReport(n_docs=2),
        LogPosition(dt="2026-11-27", file=f"part-000001-{'a' * 32}.parquet", row=0),
        PhysicsProvenance(
            backend=PhysicsBackend.mjx,
            engine_version="mujoco-mjx 4.0.1",
            device="cpu",
            precision="float32",
            host_computed=("time",),
        ),
        RecallRequest(
            channel=RecallChannel.ann_text,
            k=5,
            plan=plan,
            vector_key=QueryVectorKey.text_to_text_emb,
            vector=(0.1, 0.2),
        ),
        VariationRequest(
            keep=(VariationAxis.robot_model, VariationAxis.task_type),
            vary=(VariationAxis.object_entity,),
            outcome=OutcomeRelation.opposite,
        ),
        ResultShaping(max_per_episode=2, exclude_same_episode=True),
        example_query,
        UseCasePreset(
            name="device_recall",
            description="a robot recalls past cases like its current segment",
            ranking_profile=RankingProfile.sim_config_match,
            default_filters=(RangeFilter(field="mjcf_entities", eq="object_box"),),
            top_k=10,
            mmr_lambda=0.6,
            max_per_episode=1,
            exclude_same_episode=True,
            keep=(VariationAxis.robot_model, VariationAxis.task_type),
            outcome=OutcomeRelation.same,
            example_queries=(
                example_query,
                UseCaseExample(en="Franka push and slide", ja="Frankaで押して滑らせる"),
            ),
        ),
    ]
    return {type(m): m for m in instances}
