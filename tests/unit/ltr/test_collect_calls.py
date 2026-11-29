"""Tier 1 query -> orchestrator call mapping per kind (P3-16)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from robosearch.ltr._collect.calls import (
    CollectCallError,
    WaveformMaker,
    plan_call,
    run_call,
    soft_boosts_from_targets,
)
from robosearch.ltr._labels.queries import EventPhrase, LabeledQuery, QueryIntent, WaveformSpec
from robosearch.schemas import QueryVectorKey, RangeFilter, RankingProfile
from robosearch.search._orchestrator.params import derive_param_targets

from .test_collect_support import (
    LIMITS,
    SIMILAR,
    FakeRouter,
    make_stack,
    make_tier1,
    source_reader,
    waveform_maker,
)

P = RankingProfile
SEED = "01" + "0" * 24
SEG = f"{SEED}:event_phase:000"


def _query(profile: RankingProfile, kind: str, **kw: object) -> LabeledQuery:
    return LabeledQuery.build(
        profile=profile,
        kind=kind,
        intent=QueryIntent(),
        seed_episode_id=SEED,
        seed_segment_id=SEG,
        split="train",
        fold=0,
        ordinal=0,
        **kw,  # type: ignore[arg-type]
    )


def _wave(**kw: float) -> WaveformSpec:
    args: dict[str, object] = {
        "episode_id": SEED,
        "segment_id": SEG,
        "start_sec": 1.0,
        "end_sec": 3.0,
        "time_warp": 1.0,
        "noise_rel": 0.05,
        "amp_scale": 1.0,
        "seed": 3,
    }
    args.update(kw)
    return WaveformSpec.model_validate(args)


def _call(q: LabeledQuery, rows: int = 100):
    return plan_call(q, router=FakeRouter(), similar=SIMILAR, waveform_maker=waveform_maker(rows))


def test_mining_text_kind_uses_the_router_with_the_profile_forced() -> None:
    q = _query(P.training_data_mining, "demo", text="clean successful demonstrations", lang="en")
    call = _call(q)
    assert call.route == "text"
    assert call.text == q.text and call.plan is None and call.waveform is None
    assert call.profile is P.training_data_mining and call.query_id == q.query_id


def test_scene_text_kind_gets_the_video_legs_on_the_routers_plan() -> None:
    q = _query(P.scene_discovery, "text", text="clean successful demonstrations", lang="en")
    call = _call(q)
    assert call.route == "text" and call.text == q.text and call.waveform is None
    assert call.profile is P.scene_discovery and call.query_id == q.query_id
    plan = call.plan
    assert plan is not None and plan.ranking_profile is P.scene_discovery
    # the router's own plan (lexical query) plus the two text_to_video vectors, nothing else
    assert plan.lexical_query == q.text
    assert {v.key: v.embed_text for v in plan.vector_queries} == {
        QueryVectorKey.text_to_video_wrist: q.text,
        QueryVectorKey.text_to_video_third: q.text,
    }
    assert "text_to_video legs added" in call.notes


def test_video_legs_off_keeps_the_plain_text_call() -> None:
    q = _query(P.scene_discovery, "text", text="clean successful demonstrations", lang="en")
    call = plan_call(q, router=FakeRouter(), similar=SIMILAR, waveform_maker=None, video_legs=None)
    assert call.route == "text" and call.plan is None and call.notes == ()


def test_waveform_kind_uses_search_waveform_and_fills_the_plan_waveform() -> None:
    q = _query(P.sensor_anomaly_debug, "waveform", waveform=_wave())
    call = _call(q)
    assert call.route == "waveform"
    assert call.text is None and call.plan is None
    assert call.waveform is not None and len(call.waveform) == 100
    assert all(len(r) == 16 for r in call.waveform)
    assert call.profile is P.sensor_anomaly_debug


def test_event_kind_builds_a_plan_with_the_exposed_event_phrase() -> None:
    phrase = EventPhrase(tokens=("FORCE_SPIKE_Z", "TANGENTIAL_SLIP"), max_gap=1, ordered=True)
    q = _query(
        P.sensor_anomaly_debug, "event", text="force spike then slip", event_query=phrase, lang="en"
    )
    call = _call(q)
    assert call.route == "structured" and call.text == q.text
    plan = call.plan
    assert plan is not None
    assert [t.value for t in plan.event_query.tokens] == ["FORCE_SPIKE_Z", "TANGENTIAL_SLIP"]  # type: ignore[union-attr]
    assert plan.event_query.max_gap == 1 and plan.event_query.ordered  # type: ignore[union-attr]
    assert plan.lexical_query == "force spike then slip"  # from the router
    assert plan.ranking_profile is P.sensor_anomaly_debug
    assert plan.ts_query_waveform is None and call.waveform is None


def test_event_waveform_kind_puts_the_waveform_into_the_plan_only() -> None:
    phrase = EventPhrase(tokens=("TANGENTIAL_SLIP",), max_gap=0, ordered=True)
    q = _query(
        P.sensor_anomaly_debug,
        "event_waveform",
        text="slip",
        event_query=phrase,
        waveform=_wave(),
        lang="en",
    )
    call = _call(q)
    assert call.route == "structured" and call.waveform is None  # no second copy
    assert call.plan is not None and call.plan.ts_query_waveform is not None
    assert len(call.plan.ts_query_waveform) == 100
    assert call.plan.event_query is not None


def test_params_kind_replaces_router_filters_with_hard_filters_and_target_boosts() -> None:
    targets: dict[str, float | str] = {
        "object_mass_kg": 0.4,
        "surface_friction": 0.7,
        "robot_model": "franka_panda",
        "task_type": "pick_and_place",
    }
    hard = (RangeFilter(field="params.robot_model", eq="franka_panda"),)
    q = _query(
        P.sim_config_match,
        "params",
        text="setup with object mass about 0.40 kg",
        lang="en",
        param_targets=targets,
        hard_filters=hard,
    )
    call = _call(q)
    plan = call.plan
    assert call.route == "structured" and plan is not None
    assert plan.hard_filters == hard  # the router's mass filter was dropped
    assert any("replaced" in n for n in call.notes)
    assert {b.filter.field for b in plan.soft_boosts} == {
        "params.object_mass_kg",
        "params.surface_friction",
        "params.robot_model",
        "params.task_type",
    }
    got = derive_param_targets(plan)
    assert got["object_mass_kg"] == pytest.approx(0.4)
    assert got["surface_friction"] == pytest.approx(0.7)
    assert got["robot_model"] == "franka_panda" and got["task_type"] == "pick_and_place"
    assert plan.ranking_profile is P.sim_config_match


def test_params_kind_without_text_and_filters_still_gets_a_plan() -> None:
    q = _query(P.sim_config_match, "params", param_targets={"object_mass_kg": 0.5})
    call = _call(q)
    assert call.text is None and call.plan is not None and call.route == "structured"
    assert len(call.plan.soft_boosts) == 1 and call.plan.hard_filters == ()


def test_soft_boost_weights_and_bands_follow_the_similar_config() -> None:
    boosts = soft_boosts_from_targets({"object_mass_kg": 1.0, "ctrl_mode": "impedance"}, SIMILAR)
    by_field = {b.filter.field: b for b in boosts}
    mass = by_field["params.object_mass_kg"]
    assert mass.weight == SIMILAR.mass_weight
    assert mass.filter.gte == pytest.approx(0.9) and mass.filter.lte == pytest.approx(1.1)
    assert by_field["params.ctrl_mode"].filter.eq == "impedance"
    assert by_field["params.ctrl_mode"].weight == SIMILAR.ctrl_weight


def test_long_waveform_is_cropped_and_short_one_dropped() -> None:
    long_q = _query(P.sensor_anomaly_debug, "waveform", waveform=_wave())
    call = _call(long_q, rows=260)  # > 200 samples: centre-cropped
    assert call.waveform is not None and len(call.waveform) == LIMITS.max_waveform_samples
    assert any("cropped" in n for n in call.notes)

    with pytest.raises(CollectCallError):  # too short and nothing else to search with
        _call(long_q, rows=5)

    phrase = EventPhrase(tokens=("TANGENTIAL_SLIP",), max_gap=0, ordered=True)
    both = _query(
        P.sensor_anomaly_debug,
        "event_waveform",
        text="slip",
        event_query=phrase,
        waveform=_wave(),
        lang="en",
    )
    call = _call(both, rows=5)  # still an event query without its waveform
    assert call.plan is not None and call.plan.ts_query_waveform is None
    assert "waveform dropped" in call.notes


def test_waveform_query_without_a_maker_is_an_error() -> None:
    q = _query(P.sensor_anomaly_debug, "waveform", waveform=_wave())
    with pytest.raises(CollectCallError):
        plan_call(q, router=FakeRouter(), similar=SIMILAR, waveform_maker=None)


def test_waveform_is_the_materialised_spec_deterministically() -> None:
    q = _query(P.sensor_anomaly_debug, "waveform", waveform=_wave(time_warp=1.25))
    a = _call(q).waveform
    b = plan_call(
        q,
        router=FakeRouter(),
        similar=SIMILAR,
        waveform_maker=WaveformMaker(source_reader(100), LIMITS),  # type: ignore[arg-type]
    ).waveform
    assert a is not None and a == b
    assert len(a) == 125  # 100 rows time-warped by 1.25
    assert np.isfinite(np.asarray(a)).all()


def test_run_call_forces_the_profile_and_query_id(tmp_path: Path) -> None:
    tier1, table = make_tier1(tmp_path / "labels")
    stack = make_stack(tier1, table, tmp_path / "logs")
    try:
        for q in tier1.qrels.queries:
            call = plan_call(
                q, router=stack.router, similar=SIMILAR, waveform_maker=waveform_maker()
            )
            resp = run_call(stack.orchestrator, call)
            seen = stack.orchestrator.calls[-1]
            assert seen["profile"] is q.profile and seen["query_id"] == q.query_id
            assert resp.ranking_profile is q.profile
    finally:
        stack.close()


def test_every_generated_query_maps_to_exactly_one_route(tmp_path: Path) -> None:
    tier1, _ = make_tier1(tmp_path / "labels", per_profile=24)
    routes: dict[str, set[str]] = {}
    for q in tier1.qrels.queries:
        call = plan_call(q, router=FakeRouter(), similar=SIMILAR, waveform_maker=waveform_maker())
        routes.setdefault(f"{q.profile.value}/{q.kind}", set()).add(call.route)
        assert call.profile is q.profile
    assert routes == {
        "scene_discovery/text": {"text"},
        "sensor_anomaly_debug/event": {"structured"},
        "sensor_anomaly_debug/waveform": {"waveform"},
        "sensor_anomaly_debug/event_waveform": {"structured"},
        "training_data_mining/demo": {"text"},
        "sim_config_match/params": {"structured"},
    }
