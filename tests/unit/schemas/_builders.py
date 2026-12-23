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
        ERAgentAttemptRecord,
        ERAgentFinal,
        ERAgentReveal,
        ERAgentToolCallRecord,
        ERAgentTraceRecord,
        ERAgentTurnRecord,
        ERAttemptOutcome,
        ERBox,
        ERBoxList,
        ERCaptionAnswer,
        ERCount,
        ERCounterfactualAnswer,
        ERFrameRef,
        ERJudgeAnswer,
        ERMoment,
        EROutcome,
        ERPartition,
        ERPlanCheck,
        ERPlanDiagnostics,
        ERPlanExec,
        ERPlanRecord,
        ERPlanWaypoint,
        ERPoint,
        ERPointList,
        ERProgress,
        ERProgressAnswer,
        ERRecord,
        ERRecordItem,
        ERTemporalAnswer,
        ERTrajectory,
        ERTrajectoryStep,
        ERUsage,
        EventQuery,
        FailureMode,
        FeatureLog,
        FeedbackAction,
        FeedbackEvent,
        FeedbackOutcome,
        FeedbackStatus,
        FeedbackSubmission,
        FeedReport,
        FinishArgs,
        GetEpisodeFactsArgs,
        ImpressionItem,
        ImpressionRecord,
        IndexManifest,
        LogPosition,
        LTRFeatureVector,
        MediaObject,
        MediaQueryParse,
        OutcomeRelation,
        OutcomeStatsArgs,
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
        RunAttemptArgs,
        ScoredId,
        SearchHit,
        SearchPastCasesArgs,
        SearchRequest,
        SearchResult,
        SegmentParams,
        SegmentVectors,
        SensorStats,
        SimConfig,
        SimilarToCurrentArgs,
        SoftBoost,
        StorageURIs,
        TimedPhysicsEvent,
        TimeInterval,
        TrustCapability,
        TrustCell,
        TrustPolicy,
        TrustStratum,
        TrustThresholds,
        TrustUse,
        UseCaseExample,
        UseCasePreset,
        VariationAxis,
        VariationRequest,
        VectorFieldManifest,
        VectorQuery,
        assignment_bucket,
        canonical_json_bytes,
        er_options,
        er_schemas_sha256,
        feature_names,
        feature_spec_hash,
        query_hash_of,
        wilson_lower,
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
    er_point = ERPoint(y=512, x=340, label="red cube")
    er_partition = ERPartition.build(
        provider="gemini_api",
        model="gemini-robotics-er-2-preview",
        prompt_version="erb-v1",
        options=er_options(
            thinking_level="low",
            caps={"erb-point-named-v1": 1024},
            keyframe_rule="kf2fps-v1",
            resolution=(320, 240),
            views=("third_person_cam",),
            schema_sha256=er_schemas_sha256([ERPointList]),
        ),
    )
    er_point_list = ERPointList(items=(er_point,))
    er_item = ERRecordItem.ok(
        item_id="erb-point-named-v1/K1",
        request_sha256="a" * 64,
        response_text='[{"point": [512, 340], "label": "red cube"}]',
        parsed=er_point_list,
        frames=(ERFrameRef(label="F00", frame_index=0, t_sec=0.0),),
        usage=ERUsage(input_tokens=312, output_tokens=41, thought_tokens=18),
    )
    agent_knobs = RunAttemptArgs(
        grasp_strength=0.9, approach_speed_mps=0.25, lift_speed_mps=0.15, ik_gain_per_sec=8.0
    )
    agent_partition = ERPartition.build(
        provider="gemini_api",
        model="gemini-robotics-er-2-preview",
        prompt_version="er-agent-v1",
        options=er_options(
            thinking_level="low",
            caps={"er-agent": 2048},
            keyframe_rule="er-attempt-4f-v1",
            resolution=(320, 240),
            views=("third_person_cam",),
            tools=("finish", "run_attempt"),
            schema_sha256="b" * 64,
        ),
    )
    agent_call = ERAgentToolCallRecord(
        name="run_attempt", arguments_json=canonical_json_bytes(agent_knobs.model_dump()).decode()
    )
    agent_turn = ERAgentTurnRecord(
        index=0,
        request_sha256="c" * 64,
        thought_signature="c2ln",
        tool_call=agent_call,
        tool_result_text="Attempt 1 ran.",
        status="ok",
        usage=ERUsage(input_tokens=10, output_tokens=5),
    )
    agent_attempt = ERAgentAttemptRecord(
        index=1,
        args=agent_knobs,
        attempt_key="d" * 64,
        frame_times_sec=(0.0, 5.0),
        frame_sha256s=("e" * 64, "f" * 64),
    )
    agent_reveal = ERAgentReveal(
        attempt_index=1, task_success=True, failure_mode=FailureMode.none, duration_sec=10.0
    )
    plan_exec = ERPlanExec(pick_xy_m=(0.4, -0.1), place_xy_m=(0.3, 0.2), via_xy_m=((0.4, 0.0),))
    plan_waypoints = (
        ERPlanWaypoint(
            index=0,
            kind="pick",
            source="point_named",
            pixel=(171.0, 150.0),
            depth_mm=612.0,
            xyz_world_m=(0.4, -0.1, 0.02),
        ),
        ERPlanWaypoint(
            index=1,
            kind="place",
            source="traj_step:2",
            pixel=(150.0, 96.0),
            depth_mm=587.0,
            xyz_world_m=(0.3, 0.2, 0.02),
        ),
    )
    plan_check = ERPlanCheck(name="depth_valid", passed=True, value=2.0)
    plan_diagnostics = ERPlanDiagnostics(pick_on_target=True, pick_xy_error_m=0.01)
    trust_n, trust_k = 28, 28
    trust_cell = TrustCell(
        n=trust_n,
        successes=trust_k,
        wilson_lower=round(wilson_lower(trust_k, trust_n), 4),
        allowed_uses=TrustUse.pseudo_label.allowed_uses(),
    )
    trust_stratum = TrustStratum(dimension="scenario", value="stack", **trust_cell.model_dump())
    instances: list[BaseModel] = [
        er_point,
        ERBox(y=100, x=200, y2=300, x2=400, label="cube"),
        ERTrajectoryStep(step=1, y=500, x=300, action="approach"),
        er_point_list,
        ERBoxList(items=(ERBox(y=1, x=2, y2=3, x2=4, label="cube"),)),
        ERTrajectory(steps=(ERTrajectoryStep(step=1, y=5, x=6, action="grasp"),)),
        ERCount(count=3, labels=("box", "sphere")),
        ERMoment(completion_time_seconds=None),
        ERTemporalAnswer(completion_frame="F07", failure_frame=None, outcome=EROutcome.success),
        ERProgressAnswer(progress=ERProgress.b40_60),
        ERCounterfactualAnswer(choice="A"),
        ERJudgeAnswer(grade=3, rationale="wrist view matches the grasp"),
        MediaObject(shape="cylinder", material="metal"),
        MediaQueryParse(
            robot_model="franka_panda",
            task_type="bin_place",
            objects=(MediaObject(shape="box"),),
            environment_parts=("bin",),
            outcome="failure",
            failure_kind="drop",
            visible_events=("CONTACT_START", "OBJECT_DROP"),
            failure_frame="F03",
            confidence=0.8,
        ),
        er_partition,
        ERFrameRef(label="F01", frame_index=15, t_sec=0.5),
        ERUsage(input_tokens=1, output_tokens=2),
        er_item,
        ERRecord(episode_id=EPISODE_ID, partition=er_partition, items=(er_item,)),
        ERCaptionAnswer(caption="The arm lifts the box."),
        plan_exec,
        plan_waypoints[0],
        plan_check,
        plan_diagnostics,
        ERPlanRecord(
            episode_id=EPISODE_ID,
            slot_key_sha256="1" * 64,
            mjcf_sha256="2" * 64,
            robot_model="franka_panda",
            task_type="pick_and_place",
            target_shape="cylinder",
            camera="third_person_cam",
            image_size=(320, 240),
            status="accepted",
            waypoints=plan_waypoints,
            checks=(plan_check,),
            diagnostics=plan_diagnostics,
            exec=plan_exec,
            er_partition_id=er_partition.partition_id,
            er_item_ids=("er-plan-point/K0",),
            er_request_sha256s=("a" * 64,),
        ),
        SearchPastCasesArgs(text="slip on a cylinder", outcome="slip"),
        SimilarToCurrentArgs(
            reference="seg-1",
            keep=(VariationAxis.robot_model,),
            outcome=OutcomeRelation.opposite,
        ),
        OutcomeStatsArgs(material_class="metal"),
        GetEpisodeFactsArgs(episode_id=EPISODE_ID),
        agent_knobs,
        FinishArgs(attempt_index=1),
        agent_call,
        agent_turn,
        agent_attempt,
        ERAgentFinal(finish_attempt_index=1, ended_by="step_cap"),
        ERAttemptOutcome(task_success=False, failure_mode=FailureMode.slip, duration_sec=4.0),
        agent_reveal,
        ERAgentTraceRecord(
            task_id="e1-001",
            arm="n",
            partition=agent_partition,
            turns=(agent_turn,),
            attempts=(agent_attempt,),
            final=ERAgentFinal(finish_attempt_index=1, ended_by="step_cap"),
            reveal=(agent_reveal,),
        ),
        TrustThresholds(),
        trust_cell,
        trust_stratum,
        TrustCapability(metric="hit_rate", default=trust_cell, strata=(trust_stratum,)),
        TrustPolicy(
            version=1,
            model="gemini-robotics-er-2-preview",
            partitions=(er_partition.partition_id,),
            thresholds=TrustThresholds(),
            capabilities={
                "point_named": TrustCapability(
                    metric="hit_rate", default=trust_cell, strata=(trust_stratum,)
                )
            },
        ),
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
    return {type(m): m for m in [*instances, *casp_instances()]}


def casp_instances() -> list[BaseModel]:
    """One valid instance of every CaSP model (ADR-0024, ``schemas/casp.py``)."""
    from robosearch.schemas import (
        AbandonedCall,
        Budget,
        CallLimits,
        CapabilityEntry,
        CapabilityRegistry,
        Caveat,
        Check,
        DataBlock,
        Evidence,
        EvidencePins,
        EvidenceSubject,
        HandleSummary,
        ManifestPins,
        Observation,
        ObservationError,
        ParamSpec,
        PolicyCell,
        PolicyResult,
        PrimitiveCallData,
        PrimitiveCaps,
        ResultItem,
        ResultTable,
        SearchObjective,
        TaskRecord,
        TraceEvent,
        ValidationErrorInfo,
    )

    sha_a, sha_b = "a" * 64, "b" * 64
    ep, seg = "01JDK3M9Q2R7T5V8X1ZB4C6D0A", "01JDK3M9Q2R7T5V8X1ZB4C6D0A:sliding_2s:0000"
    budget = Budget(
        wall_sec=120.0,
        steps=200_000,
        calls=CallLimits(free=500, cheap=200, moderate=40, expensive=8),
        rows=20_000,
        output_rows=500,
        output_bytes=200_000,
        generation_attempts=3,
        generated_tokens=4096,
    )
    pins = EvidencePins(
        index_manifest_hash=sha_a, catalog_run_id="bench-tiny", corpus_fingerprint="fp-1"
    )
    check = Check(predicate="outcome_is", subject_id=ep, args={"outcome": "failure"}, passed=True)
    evidence = Evidence.build(
        claim="failed at lower friction",
        subject=EvidenceSubject(episode_id=ep, segment_id=seg, start_sec=0.5, end_sec=2.5),
        facts={"surface_friction": 0.45},
        checks=(check,),
        pins=pins,
        trace_id="casp-test/t1",
    )
    cap_text = "search is capped at 200 hits per leg and 300 fused"
    error = ValidationErrorInfo(code="UnknownPrimitive", line=3, message="m", hint="h")
    entry = CapabilityEntry(
        name="search",
        signature=(ParamSpec(name="top_k", value_type="int", required=False, default=20),),
        returns="segment_set",
        read_only=True,
        deterministic=False,
        exhaustive=False,
        caps=PrimitiveCaps(max_top_k=200),
        cost_class="expensive",
        needs=("orchestrator",),
        semantics="Ranked search; non-exhaustive.",
        example="ctx.search(text='slip')",
    )
    return [
        AbandonedCall(primitive="search", args_sha256=sha_a, elapsed_ms=12.0),
        budget,
        budget.calls,
        entry,
        CapabilityRegistry(registry_version="1", entries=(entry,)),
        Caveat(code="non_exhaustive_search", text=cap_text, primitives=("search",)),
        check,
        DataBlock(handle="eps1", columns=("episode_id", "caption"), rows=((ep, "slip then drop"),)),
        evidence,
        pins,
        evidence.subject,
        HandleSummary(handle="seg1", kind="segment_set", count=3, exhaustive=False, nms_clean=True),
        ManifestPins(
            index_manifest_hash=sha_a,
            catalog_run_id="bench-tiny",
            corpus_fingerprint="fp-1",
            episode_snapshot_count=20,
            episode_snapshot_sha256=sha_b,
            registry_sha256=sha_a,
            interpreter_version="policypy-1",
            prompt_version="casp-gen-v1",
            model_id="mock-casp",
            options_sha256=sha_b,
            embedder_device="cpu",
            seed=7,
            partition_id="mock-casp__casp-gen-v1__0123abcd__89abcdef",
        ),
        Observation(
            trace_id="casp-test/t1",
            cell=0,
            remaining=budget,
            errors=(ObservationError(error_class="ValidationError", error=error),),
        ),
        ObservationError(error_class="RuntimeError", error=error),
        entry.signature[0],
        PolicyCell(cell=0, policy_id=sha_a, origin="generated", source_bytes=42),
        PolicyResult(
            items=(
                ResultItem(
                    kind="segment",
                    episode_id=ep,
                    segment_id=seg,
                    start_sec=0.5,
                    end_sec=2.5,
                    rank=1,
                    evidence=evidence,
                ),
            ),
            table=ResultTable(columns=("n",), rows=((3,),)),
            satisfied=True,
            unresolved=(cap_text,),
            termination_reason="objective_satisfied",
            policy_id=sha_b,
            trace_id="casp-test/t1",
            caveats=(Caveat(code="non_exhaustive_search", text=cap_text, primitives=("search",)),),
        ),
        PrimitiveCallData(
            name="search", args_sha256=sha_a, rows_in=0, rows_out=5, ms=3.5, cost_class="expensive"
        ),
        entry.caps,
        ResultItem(kind="episode", episode_id=ep),
        ResultTable(columns=("a", "b"), rows=((1, "x"), (None, False))),
        SearchObjective(question="worst cell?", intent="aggregate", params={"min_runs": 20}),
        TaskRecord(
            task_id="dev-001",
            template_id="agg-lowest-rate-cell",
            task_class="T2",
            text_en="Which shape fails most?",
            text_ja="最も失敗する形状はどれですか。",
            params={"min_runs": 20},
            gold_ref=sha_b,
            scorer="exact_identity",
            budget=budget,
        ),
        TraceEvent(seq=0, event="objective", trace_id="casp-test/t1", t_sec=0.0),
        error,
    ]
