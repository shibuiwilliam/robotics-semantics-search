"""Media-query planner and service (L4; ADR-0023 D-9, D-11; task P7-D1).

Covers the deterministic parse-to-plan mapping at each trust tier, the confidence cap, filter
precedence, the fallback (safe) plan on every failure of the ER leg, the service limits and 422
classes, the visual legs, and the layering / hermeticity guarantees. ER is the mock reasoner
(``providers/mock_er.py``) with an oracle; the image embedder is the aligned mock; no network.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ValidationError

from robosearch.providers.base import (
    ApiNotAllowedError,
    BudgetExceededError,
    ERRequest,
    ProviderError,
    ProviderInfo,
    ProviderUnavailableError,
    StructuredOutputError,
    StructuredResult,
)
from robosearch.providers.mock_er import MockEmbodiedReasoner, NoiseSpec
from robosearch.schemas import (
    ER_MODEL_ID,
    MediaQueryParse,
    ParsedSearchPlan,
    QueryVectorKey,
    RangeFilter,
    RankingProfile,
    TrustCapability,
    TrustCell,
    TrustPolicy,
    TrustThresholds,
    VectorQuery,
    default_trust_tier,
    wilson_lower,
)
from robosearch.schemas.uri import uri_from_local_path
from robosearch.schemas.usecase import UseCasePreset
from robosearch.search import media_query as mq
from robosearch.search.media_query import (
    DecodedClip,
    FfmpegMediaDecoder,
    MediaAmbiguousError,
    MediaInput,
    MediaMissingError,
    MediaPlan,
    MediaQueryService,
    MediaTooLargeError,
    MediaTooLongError,
    MediaUndecodableError,
    MediaUnsupportedTypeError,
    UnknownProfileError,
    check_media_dimensions,
    declared_dimensions,
    load_media_config,
    plan_from_media_parse,
    safe_media_plan,
    sniff_media_type,
)
from robosearch.search.query_router import QueryRouter
from robosearch.search.usecases import UnknownUseCaseError, default_usecases
from robosearch.storage.video_io import VideoWriter, find_ffmpeg
from tests.unit.schemas.test_sweep import (
    PINNED_PARSED_SEARCH_PLAN_SCHEMA_SHA256,
    _schema_hash,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.search.test_orchestrator_support import (
    AlignedImageText,
    AlignedText,
    doc,
    hits,
    make_backend,
    make_orchestrator,
)

THIRD = QueryVectorKey.example_video_to_video_third
WRIST = QueryVectorKey.example_video_to_video_wrist
REPO = Path(__file__).resolve().parents[3]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MP4_MAGIC = b"\x00\x00\x00\x18ftypmp42"
CONFIG = load_media_config()

# ----------------------------------------------------------------------------- policies
_CAPABILITIES = (
    "robot_model",
    "task_type",
    "shape",
    "environment_part",
    "outcome",
    "failure_kind",
    "visible_events",
    "material",
)
HARD = (200, 200)  # Wilson lower bound 0.981: hard_filter
SOFT = (200, 172)  # 0.80: soft_boost
AUDIT = (200, 100)


def _cell(n: int, k: int) -> TrustCell:
    thresholds = TrustThresholds()
    tier = default_trust_tier(n, k, (), thresholds)
    return TrustCell(
        n=n,
        successes=k,
        wilson_lower=round(wilson_lower(k, n), 4),
        allowed_uses=tier.allowed_uses(),
    )


def policy_of(default: tuple[int, int] = AUDIT, **per: tuple[int, int]) -> TrustPolicy:
    """A valid version-1 policy: each ``media_parse.*`` capability at ``default`` or ``per``."""
    caps = {
        f"media_parse.{c}": TrustCapability(metric="exact", default=_cell(*per.get(c, default)))
        for c in _CAPABILITIES
    }
    return TrustPolicy(
        version=1,
        model=ER_MODEL_ID,
        partitions=(),
        thresholds=TrustThresholds(),
        capabilities=caps,
    )


ALL_HARD = policy_of(HARD)
ALL_SOFT = policy_of(SOFT)
FAIL_CLOSED = TrustPolicy.fail_closed()


def parse_of(**kw: Any) -> MediaQueryParse:
    base: dict[str, Any] = {"outcome": "unknown", "failure_kind": "unknown", "confidence": 0.9}
    return MediaQueryParse.model_validate({**base, **kw})


RICH = parse_of(
    robot_model="franka_panda",
    task_type="bin_place",
    objects=[{"shape": "cylinder", "material": "metal"}],
    environment_parts=["bin"],
    outcome="failure",
    failure_kind="drop",
    visible_events=["CONTACT_START", "GRASP_ACQUIRED", "OBJECT_DROP"],
    failure_frame="F03",
)


def vec(seed: int, dim: int = 8) -> NDArray[np.float32]:
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def eq(field: str, value: str | bool) -> RangeFilter:
    return RangeFilter.model_validate({"field": field, "eq": value})


def filters_of(mp: MediaPlan) -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    for f in mp.plan.hard_filters:
        out.append((f.field, f.eq if f.eq is not None else f.in_))
    return out


def boosts_of(mp: MediaPlan) -> list[tuple[str, object, float]]:
    return [(b.filter.field, b.filter.eq, b.weight) for b in mp.plan.soft_boosts]


# ----------------------------------------------------------------------------- default policy
def test_default_policy_yields_no_hard_filter_soft_boost_lexical_or_event() -> None:
    for policy in (FAIL_CLOSED, None, policy_of(AUDIT)):
        mp = plan_from_media_parse(RICH, policy)
        assert mp.plan.hard_filters == ()
        assert mp.plan.soft_boosts == ()
        assert mp.plan.lexical_query is None
        assert mp.plan.event_query is None
        assert mp.parse is RICH and mp.parse_status == "ok" and mp.fallback_reason is None
        assert {d.route for d in mp.decisions} == {"echo"}


def test_an_audit_only_parse_gives_exactly_the_safe_plan(router: QueryRouter) -> None:
    vectors = {THIRD: vec(1)}
    for text in (None, "franka pick and place failure", "grasp a cylinder near the bin"):
        mapped = plan_from_media_parse(
            RICH, FAIL_CLOSED, text=text, image_vectors=vectors, router=router
        )
        safe = safe_media_plan(
            reason="api_not_allowed", text=text, image_vectors=vectors, router=router
        )
        assert mapped.plan == safe.plan


# ----------------------------------------------------------------------------- the D-11 table
def test_hard_filter_tier_maps_every_row() -> None:
    parse = parse_of(
        robot_model="ur5e_2f85",
        task_type="stack",
        objects=[{"shape": "capsule", "material": "rubber"}],
        environment_parts=["bin", "shelf", "obstacle", "distractor", "stack"],
        outcome="failure",
        failure_kind="collision",
        visible_events=["CONTACT_START", "COLLISION_UNEXPECTED"],
    )
    mp = plan_from_media_parse(parse, ALL_HARD)
    assert filters_of(mp) == [
        ("params.robot_model", "ur5e_2f85"),
        ("params.task_type", "stack"),
        ("params.task_success", False),
        ("params.failure_mode", "collision"),
        ("mjcf_entities", "object_capsule"),
        ("mjcf_entities", "bin"),
        ("mjcf_entities", "shelf_board"),
        ("mjcf_entities", ("obstacle_1", "obstacle_2")),
        ("mjcf_entities", tuple(f"distractor_{i}" for i in range(1, 6))),
        ("mjcf_entities", "stack_base_1"),
    ]
    assert mp.plan.soft_boosts == ()
    assert mp.plan.lexical_query == "rubber"  # a material is lexical at every tier
    event = mp.plan.event_query
    assert event is not None
    assert [t.value for t in event.tokens] == ["CONTACT_START", "COLLISION_UNEXPECTED"]
    assert event.ordered is False and event.max_gap == 2


def test_several_shapes_become_one_in_filter() -> None:
    parse = parse_of(objects=[{"shape": "box"}, {"shape": "sphere"}, {"shape": "box"}])
    mp = plan_from_media_parse(parse, ALL_HARD)
    assert filters_of(mp) == [("mjcf_entities", ("object_box", "object_sphere"))]


def test_outcome_success_is_a_task_success_filter() -> None:
    mp = plan_from_media_parse(parse_of(outcome="success", failure_kind="none"), ALL_HARD)
    assert filters_of(mp) == [("params.task_success", True)]
    assert [d.route for d in mp.decisions if d.element == "failure_kind"] == ["dropped"]


def test_soft_tier_uses_boosts_for_scalars_and_lexical_words_for_list_fields() -> None:
    mp = plan_from_media_parse(RICH, ALL_SOFT)
    assert mp.plan.hard_filters == ()
    assert boosts_of(mp) == [
        ("params.robot_model", "franka_panda", 1.0),
        ("params.task_type", "bin_place", 1.0),
        ("params.task_success", False, 1.0),
        ("params.failure_mode", "drop", 1.0),
    ]
    assert all(b.filter.field != "mjcf_entities" for b in mp.plan.soft_boosts)
    assert mp.plan.lexical_query == "cylinder bin metal"
    event = mp.plan.event_query
    assert event is not None and event.ordered is False
    routes = {(d.element, d.route) for d in mp.decisions}
    assert ("shape", "lexical") in routes and ("environment_part", "lexical") in routes
    assert ("material", "lexical") in routes and ("visible_events", "event_query") in routes


def test_a_mixed_policy_applies_each_capability_at_its_own_tier() -> None:
    policy = policy_of(AUDIT, shape=HARD, robot_model=SOFT, outcome=HARD)
    mp = plan_from_media_parse(RICH, policy)
    assert filters_of(mp) == [
        ("params.task_success", False),
        ("mjcf_entities", "object_cylinder"),
    ]
    assert boosts_of(mp) == [("params.robot_model", "franka_panda", 1.0)]
    assert mp.plan.lexical_query is None  # bin / material are audit_only here
    assert mp.plan.event_query is None


def test_pseudo_label_tier_counts_as_soft_boost() -> None:
    pseudo = (200, 185)  # 0.85 <= lower bound < 0.95
    mp = plan_from_media_parse(RICH, policy_of(AUDIT, robot_model=pseudo))
    assert filters_of(mp) == []
    assert boosts_of(mp) == [("params.robot_model", "franka_panda", 1.0)]


def test_the_policy_is_asked_with_the_media_parse_capability_names() -> None:
    asked: list[tuple[str, str]] = []

    class Spy(TrustPolicy):
        def allows(  # pyright: ignore[reportIncompatibleMethodOverride]
            self,
            use: Any,
            capability: str,
            *,
            dimension: str | None = None,
            value: str | None = None,
        ) -> bool:
            asked.append((str(use), capability))
            return super().allows(use, capability, dimension=dimension, value=value)

    base = FAIL_CLOSED
    spy = Spy.model_validate(base.model_dump())
    plan_from_media_parse(RICH, spy)
    assert {c for _, c in asked} == {f"media_parse.{c}" for c in _CAPABILITIES}


# ----------------------------------------------------------------------------- unknown values
def test_unknown_other_and_null_values_are_dropped_with_notes() -> None:
    parse = parse_of(
        robot_model="other",
        task_type=None,
        objects=[{"shape": "other"}],
        outcome="unknown",
        failure_kind="unknown",
    )
    mp = plan_from_media_parse(parse, ALL_HARD)
    assert mp.plan == ParsedSearchPlan(ranking_profile=RankingProfile.scene_discovery)
    dropped = {(d.element, d.value) for d in mp.decisions if d.route == "dropped"}
    assert ("robot_model", "other") in dropped and ("shape", "other") in dropped
    assert ("outcome", "unknown") in dropped and ("failure_kind", "unknown") in dropped
    assert any("robot_model" in n and "other" in n for n in mp.notes)


def test_a_contradictory_outcome_and_failure_kind_are_both_dropped() -> None:
    parse = parse_of(outcome="success", failure_kind="slip")
    mp = plan_from_media_parse(parse, ALL_HARD)
    assert mp.plan.hard_filters == ()
    assert any("contradict" in n for n in mp.notes)


# ----------------------------------------------------------------------------- confidence cap
@pytest.mark.parametrize(
    ("confidence", "policy", "hard", "soft"),
    [
        (0.49, ALL_HARD, 0, 4),  # capped at soft_boost: hard -> soft
        (0.5, ALL_HARD, 4, 0),  # the cap is strictly below 0.5
        (0.49, ALL_SOFT, 0, 4),  # soft stays soft
        (0.0, FAIL_CLOSED, 0, 0),  # the cap never raises a tier
    ],
)
def test_low_confidence_caps_every_value_at_soft_boost(
    confidence: float, policy: TrustPolicy, hard: int, soft: int
) -> None:
    parse = parse_of(
        robot_model="franka_panda",
        task_type="stack",
        outcome="failure",
        failure_kind="slip",
        confidence=confidence,
    )
    mp = plan_from_media_parse(parse, policy)
    assert (len(mp.plan.hard_filters), len(mp.plan.soft_boosts)) == (hard, soft)


def test_low_confidence_caps_list_fields_to_the_lexical_route() -> None:
    parse = parse_of(objects=[{"shape": "sphere"}], environment_parts=["shelf"], confidence=0.1)
    mp = plan_from_media_parse(parse, ALL_HARD)
    assert mp.plan.hard_filters == () and mp.plan.lexical_query == "sphere shelf"


def test_the_confidence_threshold_comes_from_the_configuration() -> None:
    assert CONFIG.confidence.low_threshold == 0.5 and CONFIG.confidence.cap == "soft_boost"


# ----------------------------------------------------------------------------- precedence
def test_router_filters_on_the_same_scalar_field_win_over_the_parse(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(robot_model="ur5e_2f85", task_type="stack"),
        ALL_HARD,
        text="franka pick and place",
        router=router,
    )
    by_field = {f.field: f.eq for f in mp.plan.hard_filters}
    assert by_field["params.robot_model"] == "franka_panda"
    assert by_field["params.task_type"] == "pick_and_place"
    assert len([f for f in mp.plan.hard_filters if f.field == "params.robot_model"]) == 1
    assert any("params.robot_model" in n and "wins" in n for n in mp.notes)


def test_a_router_filter_also_displaces_a_parse_soft_boost(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(robot_model="ur5e_2f85"), ALL_SOFT, text="franka pick", router=router
    )
    assert mp.plan.soft_boosts == ()
    assert ("params.robot_model", "franka_panda") in filters_of(mp)


def test_mjcf_entity_filters_are_anded_with_the_routers(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(objects=[{"shape": "sphere"}]),
        ALL_HARD,
        text="grasp a cylinder near the bin",
        router=router,
    )
    entity = [f.eq for f in mp.plan.hard_filters if f.field == "mjcf_entities"]
    assert entity == ["object_cylinder", "bin", "object_sphere"]


def test_an_identical_entity_filter_is_not_repeated(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(objects=[{"shape": "cylinder"}]),
        ALL_HARD,
        text="grasp a cylinder",
        router=router,
    )
    entity = [f.eq for f in mp.plan.hard_filters if f.field == "mjcf_entities"]
    assert entity == ["object_cylinder"]


def test_a_router_event_query_wins_over_the_visible_events(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(visible_events=["CONTACT_START", "GRASP_LOSS"]),
        ALL_SOFT,
        text="wooden box slipped",
        router=router,
    )
    event = mp.plan.event_query
    assert event is not None and [t.value for t in event.tokens] == ["TANGENTIAL_SLIP"]
    assert any("event" in n and "wins" in n for n in mp.notes)


def test_lexical_words_are_appended_to_the_routers_lexical_query(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        parse_of(objects=[{"shape": "sphere", "material": "wood"}]),
        ALL_SOFT,
        text="show me videos",
        router=router,
    )
    assert mp.plan.lexical_query == "show me videos sphere wooden"
    again = plan_from_media_parse(
        parse_of(objects=[{"shape": "sphere"}]), ALL_SOFT, text="the sphere", router=router
    )
    assert again.plan.lexical_query is not None
    assert again.plan.lexical_query.split().count("sphere") == 1  # no repeated word


# ----------------------------------------------------------------------------- visual legs
def test_image_vectors_become_example_video_vector_queries() -> None:
    mp = plan_from_media_parse(RICH, FAIL_CLOSED, image_vectors={THIRD: vec(1), WRIST: vec(2)})
    keys = {q.key: q.vector for q in mp.plan.vector_queries}
    assert set(keys) == {THIRD, WRIST}
    assert keys[THIRD] == pytest.approx(vec(1).tolist())


def test_a_zero_or_non_finite_image_vector_is_skipped_with_a_note() -> None:
    bad = {THIRD: np.zeros(8, dtype=np.float32), WRIST: np.full(8, np.nan, dtype=np.float32)}
    mp = plan_from_media_parse(RICH, FAIL_CLOSED, image_vectors=bad)
    assert mp.plan.vector_queries == ()
    assert sum("vector" in n for n in mp.notes) == 2


def test_only_example_video_keys_are_accepted_as_image_vectors() -> None:
    with pytest.raises(ValueError, match="example_video_to_video"):
        plan_from_media_parse(
            RICH, FAIL_CLOSED, image_vectors={QueryVectorKey.text_to_text_emb: vec(1)}
        )


def test_the_text_vector_queries_come_with_the_image_ones(router: QueryRouter) -> None:
    mp = plan_from_media_parse(
        RICH, FAIL_CLOSED, text="show me videos", image_vectors={THIRD: vec(1)}, router=router
    )
    assert {q.key for q in mp.plan.vector_queries} == {QueryVectorKey.text_to_text_emb, THIRD}


# ----------------------------------------------------------------------------- profile, preset
def _preset(name: str) -> UseCasePreset:
    return default_usecases().get(name)


def test_the_preset_profile_wins_and_the_default_is_scene_discovery() -> None:
    assert plan_from_media_parse(RICH, FAIL_CLOSED).plan.ranking_profile is (
        RankingProfile.scene_discovery
    )
    preset = _preset("dataset_curation")
    assert preset.ranking_profile is not None
    mp = plan_from_media_parse(RICH, FAIL_CLOSED, usecase=preset)
    assert mp.plan.ranking_profile is preset.ranking_profile
    safe = safe_media_plan(reason="no_parser", usecase=preset)
    assert safe.plan.ranking_profile is preset.ranking_profile


def test_the_routers_profile_is_used_when_no_preset_names_one(router: QueryRouter) -> None:
    routed = router.route("force spike oscillation").ranking_profile
    mp = plan_from_media_parse(RICH, FAIL_CLOSED, text="force spike oscillation", router=router)
    assert mp.plan.ranking_profile is routed


@pytest.mark.parametrize("forced", list(RankingProfile))
def test_a_forced_profile_changes_only_the_ranking_profile_of_the_plan(
    forced: RankingProfile, router: QueryRouter
) -> None:
    kw: dict[str, Any] = {
        "text": "gripper slip failure",
        "image_vectors": {THIRD: vec(1)},
        "router": router,
    }
    plain = plan_from_media_parse(RICH, ALL_HARD, **kw)
    mp = plan_from_media_parse(RICH, ALL_HARD, profile=forced, **kw)
    assert mp.plan.ranking_profile is forced
    assert mp.plan.hard_filters == plain.plan.hard_filters
    assert mp.plan.soft_boosts == plain.plan.soft_boosts
    assert mp.plan.lexical_query == plain.plan.lexical_query
    assert mp.plan.event_query == plain.plan.event_query
    assert mp.plan.vector_queries == plain.plan.vector_queries
    assert mp.decisions == plain.decisions and mp.notes == plain.notes
    safe_plain = safe_media_plan(reason="no_parser", **kw)
    safe = safe_media_plan(reason="no_parser", profile=forced, **kw)
    assert safe.plan.ranking_profile is forced
    assert safe.plan == safe_plain.plan.model_copy(update={"ranking_profile": forced})
    assert safe.notes == safe_plain.notes


def _same_plan(a: MediaPlan, b: MediaPlan) -> bool:
    return (a.plan, a.decisions, a.notes, a.parse_status) == (
        b.plan,
        b.decisions,
        b.notes,
        b.parse_status,
    )


def test_no_forced_profile_is_the_unchanged_plan(router: QueryRouter) -> None:
    kw: dict[str, Any] = {"text": "force spike oscillation", "router": router}
    preset = _preset("dataset_curation")
    assert _same_plan(
        plan_from_media_parse(RICH, ALL_SOFT, profile=None, **kw),
        plan_from_media_parse(RICH, ALL_SOFT, **kw),
    )
    assert _same_plan(
        plan_from_media_parse(RICH, ALL_SOFT, usecase=preset, profile=None, **kw),
        plan_from_media_parse(RICH, ALL_SOFT, usecase=preset, **kw),
    )
    assert _same_plan(
        safe_media_plan(reason="x", usecase=preset, profile=None, **kw),
        safe_media_plan(reason="x", usecase=preset, **kw),
    )


def test_a_forced_profile_wins_over_the_preset_and_the_router(router: QueryRouter) -> None:
    preset = _preset("dataset_curation")
    assert preset.ranking_profile is RankingProfile.training_data_mining
    routed = router.route("force spike oscillation").ranking_profile
    forced = RankingProfile.sim_config_match
    assert routed is not forced
    mp = plan_from_media_parse(
        RICH, FAIL_CLOSED, text="force spike oscillation", usecase=preset, router=router,
        profile=forced,
    )  # fmt: skip
    assert mp.plan.ranking_profile is forced
    assert safe_media_plan(reason="x", usecase=preset, profile=forced).plan.ranking_profile is (
        forced
    )


# ----------------------------------------------------------------------------- safe plan
def test_the_safe_plan_is_the_siglip_legs_with_an_optional_text_plan(router: QueryRouter) -> None:
    only_legs = safe_media_plan(reason="no_parser", image_vectors={THIRD: vec(1)})
    assert only_legs.plan == ParsedSearchPlan(
        ranking_profile=RankingProfile.scene_discovery,
        vector_queries=(VectorQuery(key=THIRD, vector=[float(x) for x in vec(1)]),),
    )
    assert only_legs.parse is None and only_legs.parse_status == "unavailable"
    assert only_legs.fallback_reason == "no_parser"
    assert "parse: unavailable (no_parser)" in only_legs.notes
    with_text = safe_media_plan(
        reason="timeout", text="show me videos", image_vectors={THIRD: vec(1)}, router=router
    )
    routed = router.route("show me videos")
    assert with_text.plan.lexical_query == routed.lexical_query
    assert with_text.plan.hard_filters == routed.hard_filters
    assert {q.key for q in with_text.plan.vector_queries} == {
        THIRD,
        QueryVectorKey.text_to_text_emb,
    }


def test_the_plan_schema_is_unchanged() -> None:
    assert _schema_hash(ParsedSearchPlan) == PINNED_PARSED_SEARCH_PLAN_SCHEMA_SHA256
    assert set(ParsedSearchPlan.model_fields) == {
        "hard_filters",
        "soft_boosts",
        "lexical_query",
        "event_query",
        "vector_queries",
        "ts_query_waveform",
        "ranking_profile",
    }
    for name in dir(mq):
        obj = getattr(mq, name)
        if isinstance(obj, type) and issubclass(obj, BaseModel) and obj.__module__ == mq.__name__:
            assert not issubclass(obj, ParsedSearchPlan)


# ----------------------------------------------------------------------------- hermeticity
def test_the_module_imports_no_google_api_ltr_pipeline_or_provider_factory() -> None:
    source = Path(mq.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.append(node.module)
    forbidden = (
        "google",
        "robosearch.api",
        "robosearch.ltr",
        "robosearch.pipeline",
        "robosearch.cli",
    )
    assert [m for m in imported if m.startswith(forbidden)] == []
    assert "robosearch.providers.factory" not in imported
    assert "robosearch.providers.gemini_robotics" not in imported


def test_importing_the_module_loads_no_google_package() -> None:
    code = (
        "import sys, robosearch.search.media_query;"
        "assert not any(m == 'google' or m.startswith('google.') for m in sys.modules)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, cwd=REPO
    )
    assert proc.returncode == 0, proc.stderr[-500:]


# ----------------------------------------------------------------------------- configuration
def test_the_limits_are_the_d11_values_and_the_pooling_matches_the_index() -> None:
    lim = CONFIG.limits
    assert lim.max_image_bytes == 10 * 1024 * 1024
    assert lim.max_video_bytes == 20 * 1024 * 1024
    assert lim.max_video_sec == 30.0
    assert lim.long_side_px == 640 and lim.video_frames == 6
    embedders = yaml.safe_load((REPO / "configs/pipeline/embedders.yaml").read_text("utf-8"))
    assert CONFIG.video_pooling == embedders["video"]["pooling"]
    assert CONFIG.parse.prompt_version == "media-parse-v1"
    assert CONFIG.parse.max_output_tokens == 2048 and CONFIG.parse.thinking_level == "low"


# ----------------------------------------------------------------------------- the service
def png_bytes(w: int = 16, h: int = 12, seed: int = 0) -> bytes:
    """A valid RGB PNG built by hand (no imaging library)."""
    pixels = np.random.default_rng(seed).integers(0, 255, size=(h, w, 3), dtype=np.uint8)
    raw = b"".join(b"\x00" + pixels[r].tobytes() for r in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        PNG_MAGIC
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


class FakeDecoder:
    """Decoder double: frames derive from the bytes; records its calls."""

    def __init__(self, duration_sec: float = 5.0) -> None:
        self.duration_sec = duration_sec
        self.calls: list[str] = []

    @staticmethod
    def _seed(data: bytes) -> int:
        return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")

    def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
        self.calls.append("image")
        rng = np.random.default_rng(self._seed(data))
        return rng.integers(1, 255, size=(12, 16, 3), dtype=np.uint8)

    def decode_clip(
        self, data: bytes, *, n_frames: int, long_side_px: int, max_duration_sec: float
    ) -> DecodedClip:
        self.calls.append("clip")
        if self.duration_sec > max_duration_sec:
            raise MediaTooLongError(f"{self.duration_sec:.1f} s > {max_duration_sec:.0f} s")
        rng = np.random.default_rng(self._seed(data))
        frames = rng.integers(1, 255, size=(n_frames, 12, 16, 3), dtype=np.uint8)
        times = np.linspace(0.0, self.duration_sec, n_frames)
        return DecodedClip(frames=frames, times_sec=times, duration_sec=self.duration_sec)


class Spy:
    """An ``EmbodiedReasoner`` wrapper that records requests and tracks concurrency."""

    def __init__(self, inner: MockEmbodiedReasoner, delay: float = 0.0) -> None:
        self.inner = inner
        self.delay = delay
        self.requests: list[ERRequest] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    @property
    def info(self) -> ProviderInfo:
        return self.inner.info

    def close(self) -> None:
        return None

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        with self._lock:
            self.requests.append(request)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            return self.inner.reason_json(
                request, schema, max_retries=max_retries, timeout_sec=timeout_sec
            )
        finally:
            with self._lock:
                self.active -= 1


class Raising:
    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0
        self.info: ProviderInfo = MockEmbodiedReasoner().info

    def close(self) -> None:
        return None

    def reason_json[T: BaseModel](
        self,
        request: ERRequest,
        schema: type[T],
        *,
        max_retries: int = 2,
        timeout_sec: float | None = None,
    ) -> StructuredResult[T]:
        del request, schema, max_retries, timeout_sec
        self.calls += 1
        raise self.exc


def oracle_of(parse: MediaQueryParse, *, faithful: bool = True) -> MockEmbodiedReasoner:
    """A mock reasoner that answers ``parse``; ``faithful`` nulls ``failure_frame`` for an image
    (a single frame), as a correct reasoner must."""

    def answer(request: ERRequest, schema: type[BaseModel]) -> BaseModel:
        del schema
        if faithful and len(request.frames) <= 1 and parse.failure_frame is not None:
            return parse.model_copy(update={"failure_frame": None})
        return parse

    return MockEmbodiedReasoner(answer, task="media_query")


def make_service(decoder: FakeDecoder | None = None) -> MediaQueryService:
    return MediaQueryService(decoder=decoder or FakeDecoder())


def setup_search(n: int = 4) -> tuple[Any, Any]:
    docs = [doc(i, episode=i) for i in range(n)]
    script = {
        "ann_video_third:example_video_to_video_third": hits(*(d.segment_id for d in docs)),
        "ann_video_wrist:example_video_to_video_wrist": hits(*(d.segment_id for d in docs)),
        "bm25f": hits(*(d.segment_id for d in docs)),
    }
    backend = make_backend(docs, script=script)
    orchestrator = make_orchestrator(
        backend, image_embedder=AlignedImageText(), text_embedder=AlignedText()
    )
    return backend, orchestrator


def third_vec_of(result: Any) -> NDArray[np.float32]:
    """The ``example_video_to_video_third`` vector of a result's plan."""
    (query,) = [q for q in result.media_plan.plan.vector_queries if q.key is THIRD]
    return np.asarray(query.vector, dtype=np.float32)


def third_vector(backend: Any) -> NDArray[np.float32]:
    """The query vector of the ``example_video_to_video_third`` leg the backend received."""
    sent = [r for r in backend.requests if r.vector_key is THIRD]
    assert len(sent) == 1, "exactly one third-camera leg"
    return np.asarray(sent[0].vector, dtype=np.float32)


def run(
    media: MediaInput,
    *,
    parser: Any = None,
    policy: TrustPolicy | None = None,
    text: str | None = None,
    usecase: str | None = None,
    top_k: int | None = None,
    camera: str = "third",
    service: MediaQueryService | None = None,
    router: QueryRouter | None = None,
    n: int = 4,
    profile: Any = None,
) -> tuple[Any, Any, Any]:
    backend, orchestrator = setup_search(n)
    svc = service or make_service()
    with orchestrator:
        result = svc.search_media(
            media,
            text=text,
            usecase=usecase,
            top_k=top_k,
            camera=cast("Any", camera),
            parser=parser,
            image_embedder=AlignedImageText(),
            policy=policy,
            orchestrator=orchestrator,
            router=router,
            profile=profile,
        )
    return result, backend, svc


IMAGE = MediaInput(image=png_bytes())
VIDEO = MediaInput(video=MP4_MAGIC + b"clip-payload")


def test_an_image_is_parsed_embedded_and_searched(router: QueryRouter) -> None:
    spy = Spy(oracle_of(RICH))
    result, backend, _ = run(IMAGE, parser=spy, policy=ALL_HARD, router=router)
    assert result.media_plan.parse_status == "ok"
    assert result.media_plan.parse == RICH.model_copy(update={"failure_frame": None})
    assert len(spy.requests) == 1
    request = spy.requests[0]
    assert [f.label for f in request.frames] == ["F00"] and request.video is None
    assert request.thinking_level == "low" and request.max_output_tokens == 2048
    assert request.frames[0].camera == "upload"
    legs = backend.legs_requested()
    assert "ann_video_third:example_video_to_video_third" in legs
    hard = {(f.field, f.eq) for f in backend.requests[0].plan.hard_filters}
    assert ("params.robot_model", "franka_panda") in hard
    assert ("mjcf_entities", "object_cylinder") in hard
    assert len(result.response.candidates) > 0
    assert result.media.kind == "image" and result.media.n_frames == 1


def test_a_video_sends_six_labelled_frames_and_pools_them() -> None:
    spy = Spy(oracle_of(RICH))
    result, backend, _ = run(VIDEO, parser=spy, policy=FAIL_CLOSED)
    request = spy.requests[0]
    assert [f.label for f in request.frames] == [f"F0{i}" for i in range(6)]
    assert [f.t_sec for f in request.frames] == pytest.approx(list(np.linspace(0, 5.0, 6)))
    assert result.media.kind == "video" and result.media.n_frames == 6
    sent = [f.image for f in request.frames]
    embedder = AlignedImageText()
    rows = embedder.embed_images(sent).astype(np.float64)
    if CONFIG.video_pooling == "centre":
        expected = rows[(len(sent) - 1) // 2]
    else:
        unit = rows / np.linalg.norm(rows, axis=1, keepdims=True)
        expected = unit.mean(axis=0)
    expected = expected / np.linalg.norm(expected)
    assert np.allclose(third_vector(backend), expected, atol=1e-6)


def test_the_camera_argument_selects_the_example_video_keys() -> None:
    parser = oracle_of(RICH)
    for camera, keys in (
        ("third", {THIRD}),
        ("wrist", {WRIST}),
        ("both", {THIRD, WRIST}),
    ):
        result, _, _ = run(IMAGE, parser=parser, policy=FAIL_CLOSED, camera=camera)
        assert {q.key for q in result.media_plan.plan.vector_queries} == keys


def test_the_user_text_goes_to_the_router_not_to_er(router: QueryRouter) -> None:
    spy = Spy(oracle_of(RICH))
    result, backend, _ = run(
        IMAGE, parser=spy, policy=FAIL_CLOSED, text="franka failure", router=router
    )
    request = spy.requests[0]
    assert "franka failure" not in request.prompt
    assert request.system_instruction is None or "franka failure" not in request.system_instruction
    hard = {(f.field, f.eq) for f in result.media_plan.plan.hard_filters}
    assert ("params.robot_model", "franka_panda") in hard
    assert any(r.plan.hard_filters for r in backend.requests)


def test_identical_media_gives_identical_frame_hashes_and_distinct_media_do_not() -> None:
    spy = Spy(oracle_of(RICH))
    a1, _, _ = run(MediaInput(image=png_bytes(seed=1)), parser=spy)
    a2, _, _ = run(MediaInput(image=png_bytes(seed=1)), parser=spy)
    b, _, _ = run(MediaInput(image=png_bytes(seed=2)), parser=spy)
    hashes = [r.frames[0].image_sha256 for r in spy.requests]
    assert hashes[0] == hashes[1] != hashes[2]
    assert a1.media.sha256 == a2.media.sha256 != b.media.sha256
    assert a1.media.sha256 == hashlib.sha256(png_bytes(seed=1)).hexdigest()
    assert a1.media.frame_sha256s == (hashes[0],)


# ----------------------------------------------------------------------------- failure modes
FAILURES: list[tuple[str, Any]] = [
    ("no_parser", None),
    ("api_not_allowed", Raising(ApiNotAllowedError("API not allowed"))),
    ("budget_exceeded", Raising(BudgetExceededError("budget"))),
    ("invalid_parse", Raising(StructuredOutputError("bad", attempts=3))),
    ("timeout", Raising(ProviderUnavailableError("request timed out after 120 s"))),
    ("provider_unavailable", Raising(ProviderUnavailableError("ledger cannot be written"))),
    ("provider_error", Raising(ProviderError("blocked"))),
    ("parser_error", Raising(RuntimeError("boom"))),
    ("timeout", Raising(TimeoutError("slow"))),
]


@pytest.mark.parametrize(("reason", "parser"), FAILURES)
def test_every_failure_of_the_er_leg_falls_back_to_the_safe_plan(
    reason: str, parser: Any, router: QueryRouter
) -> None:
    result, backend, _ = run(
        IMAGE, parser=parser, policy=ALL_HARD, text="show me videos", router=router
    )
    mp = result.media_plan
    assert mp.parse_status == "unavailable" and mp.fallback_reason == reason
    assert mp.parse is None
    expected = safe_media_plan(
        reason=reason,
        text="show me videos",
        image_vectors={THIRD: third_vector(backend)},
        router=router,
    )
    assert mp.plan == expected.plan
    assert f"parse: unavailable ({reason})" in mp.notes
    assert len(result.response.candidates) > 0  # the search still runs
    assert backend.requests, "the recall legs ran"


def test_an_invalid_parse_from_the_mock_noise_is_a_fallback() -> None:
    parser = MockEmbodiedReasoner(
        lambda r, s: RICH, noise=NoiseSpec(fail_prob=1.0), task="media_query"
    )
    result, _, _ = run(IMAGE, parser=parser, policy=ALL_HARD)
    assert result.media_plan.fallback_reason == "invalid_parse"


@pytest.mark.parametrize("media", [IMAGE, VIDEO])
def test_a_frame_label_that_was_not_sent_is_an_invalid_parse(media: MediaInput) -> None:
    bad = parse_of(failure_frame="F09")
    result, _, _ = run(media, parser=oracle_of(bad, faithful=False), policy=ALL_HARD)
    assert result.media_plan.fallback_reason == "invalid_parse"
    assert result.media_plan.plan.hard_filters == ()


def test_a_failure_frame_for_an_image_is_an_invalid_parse() -> None:
    result, _, _ = run(
        IMAGE, parser=oracle_of(parse_of(failure_frame="F00"), faithful=False), policy=ALL_HARD
    )
    assert result.media_plan.fallback_reason == "invalid_parse"


def test_without_a_parser_er_is_never_called_and_the_fallback_still_searches() -> None:
    result, backend, _ = run(IMAGE, parser=None, policy=ALL_HARD)
    assert result.media_plan.fallback_reason == "no_parser"
    assert result.timings.parse_ms == 0.0
    assert backend.requests


def test_one_parse_is_in_flight_at_a_time() -> None:
    spy = Spy(oracle_of(RICH), delay=0.05)
    service = make_service()
    errors: list[BaseException] = []

    def worker(seed: int) -> None:
        try:
            run(MediaInput(image=png_bytes(seed=seed)), parser=spy, service=service)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and len(spy.requests) == 4 and spy.max_active == 1


# ----------------------------------------------------------------------------- 422 classes
def test_media_missing_and_ambiguous() -> None:
    with pytest.raises(MediaMissingError) as missing:
        run(MediaInput())
    assert missing.value.code == "media_missing"
    with pytest.raises(MediaAmbiguousError) as both:
        run(MediaInput(image=png_bytes(), video=MP4_MAGIC))
    assert both.value.code == "media_ambiguous"


def test_media_too_large_for_each_kind_and_no_er_call() -> None:
    spy = Spy(oracle_of(RICH))
    lim = CONFIG.limits
    big_image = MediaInput(image=PNG_MAGIC + b"\x00" * lim.max_image_bytes)
    with pytest.raises(MediaTooLargeError) as err:
        run(big_image, parser=spy)
    assert err.value.code == "media_too_large"
    big_video = MediaInput(video=MP4_MAGIC + b"\x00" * lim.max_video_bytes)
    with pytest.raises(MediaTooLargeError):
        run(big_video, parser=spy)
    exactly = MediaInput(image=png_bytes() + b"\x00" * (lim.max_image_bytes - len(png_bytes())))
    run(exactly, parser=spy)  # exactly at the limit is accepted
    assert len(spy.requests) == 1


def test_a_clip_longer_than_the_limit_is_too_long() -> None:
    spy = Spy(oracle_of(RICH))
    service = make_service(FakeDecoder(duration_sec=30.5))
    with pytest.raises(MediaTooLongError) as err:
        run(VIDEO, parser=spy, service=service)
    assert err.value.code == "media_too_long" and spy.requests == []
    ok = make_service(FakeDecoder(duration_sec=30.0))
    run(VIDEO, parser=spy, service=ok)


@pytest.mark.parametrize(
    "media",
    [
        MediaInput(image=b"GIF89a" + b"\x00" * 40),
        MediaInput(image=b"not an image at all"),
        MediaInput(image=MP4_MAGIC + b"x"),  # a clip sent as an image
        MediaInput(video=png_bytes()),  # an image sent as a clip
        MediaInput(video=b"\x1a\x45\xdf\xa3" + b"\x00" * 40),  # Matroska / WebM
    ],
)
def test_unsupported_types_are_refused_before_any_decode_or_er_call(media: MediaInput) -> None:
    spy = Spy(oracle_of(RICH))
    decoder = FakeDecoder()
    with pytest.raises(MediaUnsupportedTypeError) as err:
        run(media, parser=spy, service=make_service(decoder))
    assert err.value.code == "media_unsupported_type"
    assert decoder.calls == [] and spy.requests == []


def test_an_undecodable_file_is_refused() -> None:
    class Broken(FakeDecoder):
        def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
            raise MediaUndecodableError("truncated")

    spy = Spy(oracle_of(RICH))
    with pytest.raises(MediaUndecodableError) as err:
        run(IMAGE, parser=spy, service=make_service(Broken()))
    assert err.value.code == "media_undecodable" and spy.requests == []


def test_an_unknown_usecase_is_refused_before_the_paid_call() -> None:
    spy = Spy(oracle_of(RICH))
    with pytest.raises(UnknownUseCaseError):
        run(IMAGE, parser=spy, usecase="no_such_preset")
    assert spy.requests == []


def test_an_embedder_failure_is_media_embed_unavailable_and_er_is_not_called() -> None:
    class Broken(AlignedImageText):
        def embed_images(self, frames: Any) -> Any:
            raise RuntimeError("mps out of memory")

    spy = Spy(oracle_of(RICH))
    _, orchestrator = setup_search()
    with orchestrator, pytest.raises(mq.MediaEmbedUnavailableError) as err:
        make_service().search_media(
            IMAGE,
            text=None,
            usecase=None,
            top_k=None,
            parser=spy,
            image_embedder=Broken(),
            policy=None,
            orchestrator=orchestrator,
        )
    assert err.value.code == "media_embed_unavailable" and spy.requests == []


def test_black_frames_are_media_embed_unavailable() -> None:
    class Black(FakeDecoder):
        def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
            return np.zeros((12, 16, 3), dtype=np.uint8)

    with pytest.raises(mq.MediaEmbedUnavailableError):
        run(IMAGE, parser=oracle_of(RICH), service=make_service(Black()))


# ----------------------------------------------------------------------------- presets
def test_a_preset_supplies_profile_top_k_and_shaping() -> None:
    preset = _preset("dataset_curation")
    assert preset.ranking_profile is not None
    result, _, _ = run(IMAGE, parser=None, usecase="dataset_curation", n=8)
    assert result.response.ranking_profile is preset.ranking_profile
    assert any("usecase applied: dataset_curation" in n for n in result.response.notes)
    given, _, _ = run(IMAGE, parser=None, usecase="dataset_curation", top_k=2, n=8)
    assert len(given.response.candidates) <= 2


# ----------------------------------------------------------------------------- forced profile
def _plan_dump(result: Any) -> dict[str, Any]:
    plan = cast("ParsedSearchPlan", result.media_plan.plan)
    return plan.model_copy(update={"ranking_profile": RankingProfile.scene_discovery}).model_dump(
        mode="json"
    )


@pytest.mark.parametrize("forced", [RankingProfile.sensor_anomaly_debug, "sim_config_match"])
def test_a_known_profile_is_forced_on_the_plan_and_the_search(
    forced: RankingProfile | str, router: QueryRouter
) -> None:
    plain, _, _ = run(IMAGE, parser=oracle_of(RICH), policy=ALL_HARD, router=router)
    result, _, _ = run(
        IMAGE, parser=oracle_of(RICH), policy=ALL_HARD, router=router, profile=forced
    )
    assert result.media_plan.plan.ranking_profile is RankingProfile(forced)
    assert result.response.ranking_profile is RankingProfile(forced)
    assert plain.response.ranking_profile is RankingProfile.scene_discovery
    # nothing but the ranking profile moved: the hard filters are the parse's, none loosened
    assert _plan_dump(result) == _plan_dump(plain)
    assert result.media_plan.plan.hard_filters == plain.media_plan.plan.hard_filters
    assert result.media_plan.plan.hard_filters != ()


def test_the_profile_none_is_byte_identical_to_not_passing_it(router: QueryRouter) -> None:
    for parser_policy in ((oracle_of(RICH), ALL_HARD), (None, None)):
        parser, policy = parser_policy
        a, _, _ = run(IMAGE, parser=parser, policy=policy, router=router, usecase="scene_browse")
        b, _, _ = run(
            IMAGE, parser=parser, policy=policy, router=router, usecase="scene_browse", profile=None
        )
        assert a.media_plan.plan.model_dump_json() == b.media_plan.plan.model_dump_json()
        assert a.media_plan.notes == b.media_plan.notes
        assert [c.segment_id for c in a.response.candidates] == [
            c.segment_id for c in b.response.candidates
        ]
        assert a.response.ranking_profile is b.response.ranking_profile


@pytest.mark.parametrize("bad", ["no_such_profile", "", "Scene_Discovery", "scene_discovery "])
def test_an_unknown_profile_is_a_422_class_error_before_any_paid_call(bad: str) -> None:
    spy = Spy(oracle_of(RICH))
    with pytest.raises(UnknownProfileError) as err:
        run(IMAGE, parser=spy, policy=ALL_HARD, profile=bad)
    assert err.value.code == "unknown_profile" and err.value.name == bad
    assert isinstance(err.value, mq.MediaInputError) and isinstance(err.value, ValueError)
    assert set(err.value.known) == {p.value for p in RankingProfile}
    assert spy.requests == []


def test_an_unknown_profile_does_not_hide_an_input_error() -> None:
    with pytest.raises(MediaMissingError):
        run(MediaInput(), profile="no_such_profile")


def test_a_forced_profile_wins_over_the_preset_but_the_preset_still_shapes() -> None:
    preset = _preset("dataset_curation")
    assert preset.ranking_profile is RankingProfile.training_data_mining
    forced = RankingProfile.sensor_anomaly_debug
    preset_run, _, _ = run(IMAGE, parser=None, usecase="dataset_curation", n=8)
    result, _, _ = run(IMAGE, parser=None, usecase="dataset_curation", profile=forced, n=8)
    assert preset_run.response.ranking_profile is preset.ranking_profile
    assert result.response.ranking_profile is forced
    assert any("usecase applied: dataset_curation" in n for n in result.response.notes)
    given, _, _ = run(IMAGE, parser=None, usecase="dataset_curation", profile=forced, top_k=2, n=8)
    assert len(given.response.candidates) <= 2
    assert _plan_dump(result) == _plan_dump(preset_run)


@pytest.mark.parametrize(
    "parser",
    [None, Raising(ApiNotAllowedError("API tier is off"))],
    ids=["no_parser", "api_not_allowed"],
)
def test_a_forced_profile_applies_to_the_safe_plan_fallback(parser: Any) -> None:
    forced = RankingProfile.training_data_mining
    plain, _, _ = run(IMAGE, parser=parser)
    result, _, _ = run(IMAGE, parser=parser, profile=forced)
    assert result.media_plan.parse_status == "unavailable"
    assert result.media_plan.fallback_reason == plain.media_plan.fallback_reason
    assert (
        result.media_plan.plan
        == safe_media_plan(
            reason="x", image_vectors={THIRD: third_vec_of(result)}, profile=forced
        ).plan
    )
    assert result.response.ranking_profile is forced
    assert plain.response.ranking_profile is RankingProfile.scene_discovery


def test_the_response_carries_media_info_and_timings() -> None:
    result, _, _ = run(IMAGE, parser=oracle_of(RICH), policy=ALL_SOFT)
    assert result.media.sha256 == hashlib.sha256(png_bytes()).hexdigest()
    assert result.timings.embed_ms >= 0.0 and result.timings.total_ms >= result.timings.parse_ms
    assert result.media.frame_labels == ("F00",) and result.media.frame_times_sec == (0.0,)


# ----------------------------------------------------------------------------- the real decoder
def test_sniffing_by_magic_bytes() -> None:
    assert sniff_media_type(png_bytes()) == "png"
    assert sniff_media_type(b"\xff\xd8\xff\xe0" + b"\x00" * 8) == "jpeg"
    assert sniff_media_type(b"RIFF\x24\x00\x00\x00WEBPVP8 ") == "webp"
    assert sniff_media_type(MP4_MAGIC) == "mp4"
    assert sniff_media_type(b"") is None and sniff_media_type(b"\x00" * 3) is None
    assert sniff_media_type(b"GIF89a") is None


def _have_ffmpeg() -> bool:
    try:
        find_ffmpeg()
    except Exception:
        return False
    return True


needs_ffmpeg = pytest.mark.skipif(not _have_ffmpeg(), reason="ffmpeg not available")


@needs_ffmpeg
def test_ffmpeg_decoder_decodes_a_png_and_never_upscales() -> None:
    decoder = FfmpegMediaDecoder()
    small = decoder.decode_image(png_bytes(16, 12, seed=3), long_side_px=640)
    assert small.shape == (12, 16, 3) and small.dtype == np.uint8
    source = np.random.default_rng(3).integers(0, 255, size=(12, 16, 3), dtype=np.uint8)
    assert np.array_equal(small, source)  # lossless PNG, unchanged


@needs_ffmpeg
def test_ffmpeg_decoder_resizes_the_long_side_to_the_limit() -> None:
    decoder = FfmpegMediaDecoder()
    landscape = decoder.decode_image(png_bytes(1280, 960), long_side_px=640)
    assert landscape.shape == (480, 640, 3)
    portrait = decoder.decode_image(png_bytes(480, 800), long_side_px=640)
    assert portrait.shape[:2] == (640, 384)


@needs_ffmpeg
def test_ffmpeg_decoder_refuses_a_truncated_file() -> None:
    decoder = FfmpegMediaDecoder()
    with pytest.raises(MediaUndecodableError):
        decoder.decode_image(png_bytes(64, 64)[:30], long_side_px=640)


@needs_ffmpeg
def test_ffmpeg_decoder_jpeg_round_trip(tmp_path: Path) -> None:
    import subprocess as sp

    png = tmp_path / "a.png"
    jpg = tmp_path / "a.jpg"
    png.write_bytes(png_bytes(64, 48, seed=5))
    done = sp.run(
        [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(png), str(jpg)],
        capture_output=True,
        check=False,
    )
    assert done.returncode == 0
    frame = FfmpegMediaDecoder().decode_image(jpg.read_bytes(), long_side_px=640)
    assert frame.shape == (48, 64, 3)


def _write_mp4(path: Path, n_frames: int, fps: float, w: int = 64, h: int = 48) -> None:
    rng = np.random.default_rng(0)
    with VideoWriter(uri_from_local_path(path), w, h, fps) as writer:
        for k in range(n_frames):
            frame = np.full((h, w, 3), (k * 7) % 255, dtype=np.uint8)
            frame[: h // 2] = rng.integers(0, 255, size=(h // 2, w, 3), dtype=np.uint8)
            writer.write(frame)


@needs_ffmpeg
def test_ffmpeg_decoder_picks_six_evenly_spaced_frames_including_first_and_last(
    tmp_path: Path,
) -> None:
    path = tmp_path / "clip.mp4"
    _write_mp4(path, n_frames=60, fps=30.0)  # a 2 s clip
    clip = FfmpegMediaDecoder().decode_clip(
        path.read_bytes(), n_frames=6, long_side_px=640, max_duration_sec=30.0
    )
    assert clip.frames.shape == (6, 48, 64, 3)
    assert clip.duration_sec == pytest.approx(2.0, abs=0.1)
    times = clip.times_sec
    assert times[0] == pytest.approx(0.0, abs=1e-6)
    assert times[-1] == pytest.approx(59 / 30.0, abs=1e-3)  # the last frame, not the duration
    assert np.all(np.diff(times) > 0)
    expected = [round(j * 59 / 5) / 30.0 for j in range(6)]
    assert times == pytest.approx(expected, abs=1e-3)


@needs_ffmpeg
def test_ffmpeg_decoder_enforces_the_duration_limit_and_refuses_garbage(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    _write_mp4(path, n_frames=60, fps=30.0)
    decoder = FfmpegMediaDecoder()
    with pytest.raises(MediaTooLongError):
        decoder.decode_clip(path.read_bytes(), n_frames=6, long_side_px=640, max_duration_sec=1.0)
    with pytest.raises(MediaUndecodableError):
        decoder.decode_clip(
            MP4_MAGIC + b"\x00" * 64, n_frames=6, long_side_px=640, max_duration_sec=30.0
        )


@needs_ffmpeg
def test_the_default_service_decodes_a_real_clip_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "clip.mp4"
    _write_mp4(path, n_frames=45, fps=30.0)
    spy = Spy(oracle_of(RICH))
    result, _, _ = run(
        MediaInput(video=path.read_bytes()),
        parser=spy,
        policy=ALL_SOFT,
        service=MediaQueryService(),
    )
    assert [f.label for f in spy.requests[0].frames] == [f"F0{i}" for i in range(6)]
    assert result.media_plan.parse_status == "ok"


def test_the_config_file_is_the_one_the_module_loads() -> None:
    raw = yaml.safe_load((REPO / "configs/search/media_query.yaml").read_text("utf-8"))
    assert raw["version"] == 1
    assert load_media_config() == CONFIG
    assert isinstance(raw, Mapping)


# ----------------------------------------------------------------------------- declared size
# Minimal headers with huge declared dimensions and NO pixel data: nothing here may reach ffmpeg.
def png_header(w: int, h: int) -> bytes:
    """PNG signature and an IHDR chunk only (no IDAT)."""
    body = b"IHDR" + struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        PNG_MAGIC + struct.pack(">I", 13) + body + struct.pack(">I", zlib.crc32(body)) + b"\x00" * 8
    )


def jpeg_header(w: int, h: int, *, sof: int = 0xC0, app: int = 40) -> bytes:
    """SOI, one APP0 segment, and an SOF segment."""
    app0 = b"\xff\xe0" + struct.pack(">H", app + 2) + b"\x00" * app
    frame = b"\xff" + bytes([sof]) + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + frame + b"\xff\xd9"


def webp_header(w: int, h: int, kind: str) -> bytes:
    if kind == "VP8X":
        payload = b"\x00" * 4 + (w - 1).to_bytes(3, "little") + (h - 1).to_bytes(3, "little")
    elif kind == "VP8 ":
        payload = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", w, h)
    else:  # VP8L
        payload = b"\x2f" + (((h - 1) << 14) | (w - 1)).to_bytes(4, "little")
    body = kind.encode("ascii") + struct.pack("<I", len(payload)) + payload
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WEBP" + body


def mp4_box(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", 8 + len(payload)) + kind + payload


def mp4_header(w: int, h: int, *, handler: bytes = b"vide", tkhd_w: int | None = None) -> bytes:
    """ftyp + moov(trak(tkhd, mdia(hdlr, minf(stbl(stsd(avc1))))))."""
    tkhd_w = w if tkhd_w is None else tkhd_w
    tkhd = mp4_box(b"tkhd", b"\x00" * 4 + b"\x00" * 72 + struct.pack(">II", tkhd_w << 16, h << 16))
    hdlr = mp4_box(b"hdlr", b"\x00" * 8 + handler + b"\x00" * 12)
    entry = mp4_box(b"avc1", b"\x00" * 24 + struct.pack(">HH", w, h) + b"\x00" * 50)
    stsd = mp4_box(b"stsd", b"\x00\x00\x00\x00" + struct.pack(">I", 1) + entry)
    minf = mp4_box(b"minf", mp4_box(b"stbl", stsd))
    trak = mp4_box(b"trak", tkhd + mp4_box(b"mdia", hdlr + minf))
    return mp4_box(b"ftyp", b"mp42\x00\x00\x00\x00mp42") + mp4_box(b"moov", trak)


def _crafted(kind: str, w: int, h: int) -> bytes:
    if kind == "png":
        return png_header(w, h)
    if kind == "jpeg":
        return jpeg_header(w, h)
    if kind.startswith("webp"):
        return webp_header(w, h, kind.removeprefix("webp:"))
    return mp4_header(w, h)


KINDS = ["png", "jpeg", "webp:VP8X", "webp:VP8 ", "webp:VP8L", "mp4"]
WEBP_LIMITED = ("webp:VP8 ", "webp:VP8L")  # 14 bit dimensions: at most 16383


class NoSpawn:
    """Stands in for ``subprocess.run`` and fails the test if ffmpeg would be spawned."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], **_: Any) -> Any:
        self.calls.append(cmd)
        raise AssertionError(f"ffmpeg must not be spawned: {cmd[:1]}")


@pytest.mark.parametrize("kind", KINDS)
def test_the_declared_size_is_read_from_each_header(kind: str) -> None:
    assert declared_dimensions(_crafted(kind, 1234, 567)) == (1234, 567)
    assert declared_dimensions(png_bytes(16, 12)) == (16, 12)  # a real PNG, too
    assert declared_dimensions(b"") is None and declared_dimensions(b"GIF89a") is None


def test_the_jpeg_reader_skips_segments_fill_bytes_and_non_frame_markers() -> None:
    data = b"\xff\xd8\xff\xff\xe1" + struct.pack(">H", 6) + b"abcd"  # fill byte, APP1
    data += b"\xff\xc4" + struct.pack(">H", 4) + b"zz"  # DHT is not a frame header
    data += b"\xff\xc2" + struct.pack(">HBHHB", 11, 8, 70, 90, 1) + b"\x00" * 3  # progressive SOF2
    assert declared_dimensions(data) == (90, 70)
    assert declared_dimensions(b"\xff\xd8\xff\xda\x00\x02") is None  # SOS before any SOF


def test_the_mp4_reader_uses_the_larger_of_tkhd_and_the_sample_entry_and_skips_audio() -> None:
    assert declared_dimensions(mp4_header(64, 48, tkhd_w=9000)) == (9000, 48)
    assert declared_dimensions(mp4_header(9000, 48, tkhd_w=64)) == (9000, 48)
    assert declared_dimensions(mp4_header(9000, 9000, handler=b"soun")) == (9000, 9000)  # tkhd
    audio_only = mp4_header(0, 0, handler=b"soun")
    assert declared_dimensions(audio_only) is None


@pytest.mark.parametrize("kind", KINDS)
def test_an_oversize_header_is_refused_without_spawning_ffmpeg(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spawn = NoSpawn()
    monkeypatch.setattr(mq.subprocess, "run", spawn)
    decoder = FfmpegMediaDecoder(ffmpeg_exe="ffmpeg-not-installed")
    lim = CONFIG.limits
    side = 16383 if kind in WEBP_LIMITED else 60000  # 60000 x 1 and 16383 x 16383 are both refused
    for w, h in ((side, 1), (1, side), (side, side)):
        data = _crafted(kind, w, h)
        with pytest.raises(MediaTooLargeError) as err:
            if kind == "mp4":
                decoder.decode_clip(data, n_frames=6, long_side_px=640, max_duration_sec=30.0)
            else:
                decoder.decode_image(data, long_side_px=640)
        assert err.value.code == "media_too_large" and "px" in str(err.value)
    assert spawn.calls == []
    assert lim.max_side_px == 8192 and lim.max_pixels == 40_000_000


def test_the_pixel_limit_refuses_a_header_whose_sides_are_each_within_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = NoSpawn()
    monkeypatch.setattr(mq.subprocess, "run", spawn)
    decoder = FfmpegMediaDecoder(ffmpeg_exe="x", max_side_px=8192, max_pixels=1_000_000)
    with pytest.raises(MediaTooLargeError):
        decoder.decode_image(png_header(1001, 1000), long_side_px=640)
    assert spawn.calls == []


@pytest.mark.parametrize("kind", ["png", "jpeg", "webp:VP8X", "mp4"])
def test_the_limits_are_inclusive_at_the_boundary(kind: str) -> None:
    check = {"max_side_px": 1000, "max_pixels": 500_000}
    assert check_media_dimensions(_crafted(kind, 1000, 500), **check) is True  # both exactly at
    assert check_media_dimensions(_crafted(kind, 500, 1000), **check) is True
    with pytest.raises(MediaTooLargeError):
        check_media_dimensions(_crafted(kind, 1001, 10), **check)  # one over the side limit
    with pytest.raises(MediaTooLargeError):
        check_media_dimensions(_crafted(kind, 1000, 501), **check)  # one over the pixel limit


def test_an_unparsable_header_checks_nothing_and_a_valid_small_media_is_untouched() -> None:
    check = {"max_side_px": 100, "max_pixels": 10_000}
    assert check_media_dimensions(PNG_MAGIC + b"\x00" * 40, **check) is False
    assert check_media_dimensions(png_bytes(100, 100), **check) is True
    assert check_media_dimensions(png_bytes(16, 12), **check) is True
    assert check_media_dimensions(MP4_MAGIC + b"\x00" * 16, **check) is False


def test_the_service_refuses_an_oversize_header_before_decode_embedding_or_er() -> None:
    spy = Spy(oracle_of(RICH))
    decoder = FakeDecoder()
    service = make_service(decoder)
    lim = CONFIG.limits
    for media in (
        MediaInput(image=png_header(lim.max_side_px + 1, 8)),
        MediaInput(image=jpeg_header(7000, 7000)),  # 49 M pixels, each side within the limit
        MediaInput(image=webp_header(9000, 9000, "VP8X")),
        MediaInput(video=mp4_header(20000, 64)),
    ):
        with pytest.raises(MediaTooLargeError) as err:
            run(media, parser=spy, service=service)
        assert err.value.code == "media_too_large"
    assert decoder.calls == [] and spy.requests == []
    at_limit = MediaInput(image=png_header(lim.max_side_px, 4000))  # 32.8 M pixels, side exactly
    with pytest.raises(MediaUndecodableError):  # accepted by the check, then the decoder balks

        class Balk(FakeDecoder):
            def decode_image(self, data: bytes, *, long_side_px: int) -> NDArray[np.uint8]:
                raise MediaUndecodableError("no pixel data")

        run(at_limit, parser=spy, service=make_service(Balk()))


def test_the_default_service_builds_the_decoder_with_the_configured_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawn = NoSpawn()
    monkeypatch.setattr(mq.subprocess, "run", spawn)
    service = MediaQueryService()
    with pytest.raises(MediaTooLargeError):
        run(MediaInput(image=png_header(9000, 9000)), service=service)
    assert spawn.calls == []


class _Proc:
    def __init__(self, stderr: str, returncode: int = 1) -> None:
        self.stderr = stderr.encode()
        self.stdout = b""
        self.returncode = returncode


def test_a_corrupt_header_falls_through_to_the_undecodable_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> _Proc:
        calls.append(cmd)
        return _Proc("Invalid data found when processing input", returncode=1)

    monkeypatch.setattr(mq.subprocess, "run", fake_run)
    decoder = FfmpegMediaDecoder(ffmpeg_exe="ffmpeg")
    corrupt = (
        PNG_MAGIC + b"\x00" * 40,  # no IHDR
        png_header(0, 0),  # zero declared size
        b"\xff\xd8\xff" + b"\x00" * 40,  # no segment structure
        b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 40,  # no known chunk
    )
    for data in corrupt:
        calls.clear()
        with pytest.raises(MediaUndecodableError) as err:
            decoder.decode_image(data, long_side_px=640)
        assert err.value.code == "media_undecodable"
        assert 1 <= len(calls) <= 2  # the probe and the first decode pass; nothing scaled
    with pytest.raises(MediaUndecodableError):
        decoder.decode_clip(
            MP4_MAGIC + b"\x00" * 16, n_frames=6, long_side_px=640, max_duration_sec=30.0
        )


def test_an_unparsable_header_is_probed_by_ffmpeg_and_refused_before_any_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> _Proc:
        calls.append(cmd)
        return _Proc(
            "Input #0, png_pipe\n  Stream #0:0: Video: png, rgb24(pc), 65000x65000, 25 fps\n"
            "At least one output file must be specified\n"
        )

    monkeypatch.setattr(mq.subprocess, "run", fake_run)
    decoder = FfmpegMediaDecoder(ffmpeg_exe="ffmpeg")
    odd = PNG_MAGIC + b"\x00" * 40  # a header this module cannot read
    with pytest.raises(MediaTooLargeError):
        decoder.decode_image(odd, long_side_px=640)
    assert (
        len(calls) == 1 and "-f" not in calls[0] and "null" not in calls[0]
    )  # the no-output probe


def test_the_size_ffmpeg_reports_is_checked_again_before_the_scaled_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_: Any) -> _Proc:
        calls.append(cmd)
        if "null" in cmd:  # the first decode pass reports a huge frame
            return _Proc("Stream #0:0: Video: png, rgb24, 20000x20000\n", returncode=0)
        return _Proc("Stream #0:0: Video: png, rgb24, 100x100\n", returncode=1)  # the probe lies

    monkeypatch.setattr(mq.subprocess, "run", fake_run)
    with pytest.raises(MediaTooLargeError):
        FfmpegMediaDecoder(ffmpeg_exe="ffmpeg").decode_image(
            PNG_MAGIC + b"\x00" * 40, long_side_px=640
        )
    assert all("rawvideo" not in c for c in calls)  # never reached the scaled decode


@needs_ffmpeg
def test_ffmpeg_decoder_still_decodes_valid_small_media_with_the_limits_in_place(
    tmp_path: Path,
) -> None:
    decoder = FfmpegMediaDecoder()
    assert decoder.decode_image(png_bytes(16, 12, seed=1), long_side_px=640).shape == (12, 16, 3)
    path = tmp_path / "clip.mp4"
    _write_mp4(path, n_frames=30, fps=30.0)
    assert declared_dimensions(path.read_bytes()) == (64, 48)  # a real libx264 MP4
    clip = decoder.decode_clip(
        path.read_bytes(), n_frames=6, long_side_px=640, max_duration_sec=30.0
    )
    assert clip.frames.shape == (6, 48, 64, 3)
    tight = FfmpegMediaDecoder(max_side_px=32)
    with pytest.raises(MediaTooLargeError):
        tight.decode_clip(path.read_bytes(), n_frames=6, long_side_px=640, max_duration_sec=30.0)


@needs_ffmpeg
def test_a_real_corrupt_png_header_is_undecodable_with_real_ffmpeg() -> None:
    with pytest.raises(MediaUndecodableError):
        FfmpegMediaDecoder().decode_image(PNG_MAGIC + b"\x00" * 64, long_side_px=640)


def test_the_dimension_limits_are_configured_and_validated() -> None:
    lim = CONFIG.limits
    assert lim.max_side_px == 8192 and lim.max_pixels == 40_000_000
    assert lim.max_side_px >= lim.long_side_px
    raw = yaml.safe_load((REPO / "configs/search/media_query.yaml").read_text("utf-8"))
    for key, bad in (("max_side_px", 100), ("max_side_px", 0), ("max_pixels", 0)):
        broken = copy.deepcopy(raw)
        broken["limits"][key] = bad
        with pytest.raises(ValidationError):
            mq.MediaConfig.model_validate(broken)
    with pytest.raises(ValidationError):  # unknown keys stay refused
        mq.MediaConfig.model_validate({**raw, "limits": {**raw["limits"], "max_side": 1}})
    with pytest.raises(ValueError):
        FfmpegMediaDecoder(max_pixels=0)
